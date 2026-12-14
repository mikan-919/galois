//! Galois Unified Flagship (`ICENet v2 × MES-MoE` — `galois flagship` & `galois chat`)
//!
//! Unifies Project Galois's three published architectural pillars into a single,
//! checkpoint-persistent, conversational $O(1)$-memory foundation model scalable
//! from `255M` (`d_trk = 1024`) to `500M` (`d_trk = 1536`) on a single 16 GB GPU:
//!
//! 1. **Tokenizer-Free Byte Outer Shell (`ICENet v2`, DOI: `10.5281/zenodo.25142663`)**:
//!    - 8-State RFC-3629 `Utf8Dfa` (`0..=255` UTF-8 bytes + `256 = EOS_TOKEN`, `272`-way
//!      Tensor-Core aligned output head) enforcing codepoint-aligned chunk boundaries
//!      ($\sigma_t = 0$, zero mid-character fractures) and `0% U+FFFD` generation.
//!    - Credits SummerAIO Research (`Summer110622/Pixel` & `PixelOmni`, MIT License) for
//!      the 8-state UTF-8 transition table & logit masking design, extended here with
//!      `EOS = 256` codepoint-boundary gating and MDL dynamic chunking.
//!    - MDL Uniform-Capped `ICENet-Toll` ($H_0 = 5.6\text{ bits}$) + Decoupled Router Aux
//!      Optimizer + `4-Slot Sub-Chunk Dechunking` (`w_down: d_trk -> 4 * 384`) + `1 Enc + 2 Dec`
//!      `LocalBlock`s (`Canon-4 + LocalSWA64 + Key-Shift + 4-Head Byte Engram`).
//! 2. **Heterogeneous $O(1)$ Memory Trunk (`MES-MoE` + `MES-KV`, DOIs: `10.5281/zenodo.25129971`,
//!    `10.5281/zenodo.25060605`)**:
//!    - Hybrid `SWA(256)` local chunk-syntax layers interleaved with Bank-Free 4-Expert
//!      `MesMoe` blocks (`Router -> [Pure-NoPE MES-KV #0, #1, Bank-Free QAKS DTPR-H #0, #1]`).
//!    - Credits Altena (2026, *DeltaStream v1.1*, DOI: `10.5281/zenodo.25110505`) for
//!      unit-sphere `QAKS` (applied strictly to Role-1 in `DTPR-H`).
//!    - Batched `NorMuon` orthogonalized momentum on 2D projection matrices + Bit-Exact
//!      Layer-wise Trunk Activation Checkpointing (`grad_ckpt`), fitting both `255M` and
//!      `500M` full training comfortably inside 16 GB VRAM.
//! 3. **Self-Describing `.galois` Checkpoints & True $O(1)$ Incremental Streaming (`galois chat`)**:
//!    - Atomic `GALFLAG1` binary weights format (zero optimizer VRAM on inference load).
//!    - `FlagshipStreamState`: strictly $O(1)$-memory, $O(1)$-compute-per-byte incremental
//!      state machine with ~72-78% Trunk-skipping and zero-retraining post-hoc elastic
//!      `MES-KV` slot capacity expansion (`cap_kv = 64 -> 256+`).

#![allow(dead_code)]

use std::cell::Cell;
use std::fs::{self, File, OpenOptions};
use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::time::Instant;

use crate::backend::{self, Buf, MesKvTape};
use crate::bpe::BpeTokenizer;
use crate::model::Rng;

pub const EOS_TOKEN: usize = 256;
pub const IN_VOCAB: usize = 257;
pub const VOCAB_PAD: usize = 272; // 16-aligned (17 * 16) for Blackwell Tensor Cores

const CKPT_MAGIC: &[u8; 8] = b"GALFLAG1";
const CKPT_VERSION: u32 = 1;
const CKPT_VERSION_V2: u32 = 2;
const LN2_F32: f32 = std::f32::consts::LN_2;
const AUX_LOSS_WEIGHT: f32 = 0.03;
const MAX_S1_CHUNK: usize = 64;
const MAX_S2_CHUNK: usize = 16;
const MAX_S2_RUN: usize = 8;
const MDL_UNIF_CAP_BITS: f32 = 5.6;

fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

#[inline]
fn f32_to_bf16_bits(v: f32) -> u16 {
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
fn bf16_round(v: f32) -> f32 {
    f32::from_bits((f32_to_bf16_bits(v) as u32) << 16)
}

// =============================================================================
// 1. 8-State RFC-3629 UTF-8 DFA + Codepoint-Aligned EOS=256 (`VOCAB_PAD = 272`)
// =============================================================================

pub struct Utf8Dfa257 {
    table: [[i8; 257]; 8],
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
            if retry >= 0 { retry as u8 } else { 0 }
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
}

impl FlagshipConfig {
    #[inline]
    pub fn is_multiscale(&self) -> bool {
        self.d_mid > 0
    }

    #[inline]
    pub fn d_stage1(&self) -> usize {
        if self.d_mid > 0 { self.d_mid } else { self.d_trunk }
    }

    pub fn from_tier(tier: &str) -> Self {
        match tier.to_ascii_lowercase().as_str() {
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
            },
            "2stage_tiny" | "2stage" => Self {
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
        }
    }

    /// Strict O(1) runtime KV + recurrent state footprint in bytes (independent of sequence length!).
    pub fn constant_state_bytes(&self) -> usize {
        let enc_b = (3 * self.d_local + 2 * self.enc_swa * self.d_local) * 2;
        let dec_b = self.n_dec * (3 * self.d_local + 2 * self.dec_swa * self.d_local) * 2;
        let layer_bytes = |is_moe: bool, d: usize, swa_w: usize, ckv: usize, cap: usize| -> usize {
            if !is_moe {
                2 * swa_w * d * 2
            } else {
                let hd_kv = if d >= 256 && d % 64 == 0 { 64 } else { 32 };
                let h_kv = d / hd_kv;
                let d_tpr = d / 2;
                let h_tpr = d_tpr / 16;
                let kv_b = (2 * ckv * d + 2 * cap * d) * 2 + 2 * h_kv * cap * 4;
                let tpr_b = h_tpr * 16 * 16 * 16 * 2;
                kv_b + tpr_b
            }
        };
        let mut mid_b = 0usize;
        if self.d_mid > 0 {
            for &m in self.mid_enc_is_moe.iter().chain(self.mid_dec_is_moe.iter()) {
                mid_b += layer_bytes(m, self.d_mid, self.mid_swa_win, self.mid_chunk_kv.max(16), self.cap_kv);
            }
        }
        let mut trunk_b = 0usize;
        for &is_moe in &self.layer_is_moe {
            trunk_b += layer_bytes(is_moe, self.d_trunk, self.swa_trunk_win, self.chunk_kv, self.cap_kv);
        }
        enc_b + dec_b + mid_b + trunk_b
    }
}

// =============================================================================
// 3. N-Gram & Span Hashers + Optimizers (`NorMuon` + `AdamW` + `TollMlp`)
// =============================================================================

fn hash_byte_engram_flat(tokens: &[usize], batch: usize, seq_len: usize, n_slots: usize) -> Vec<i32> {
    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    let mut idx4 = vec![0i32; 4 * rows];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            let r = base + t;
            let [h0, h1, h2, h3] = hash_byte_engram_step(
                tokens[r],
                if t >= 1 { Some(tokens[r - 1]) } else { None },
                if t >= 2 { Some(tokens[r - 2]) } else { None },
                if t >= 3 { Some(tokens[r - 3]) } else { None },
                if t >= 4 { Some(tokens[r - 4]) } else { None },
                if t >= 5 { Some(tokens[r - 5]) } else { None },
                mask,
            );
            idx4[r] = h0;
            idx4[rows + r] = h1;
            idx4[2 * rows + r] = h2;
            idx4[3 * rows + r] = h3;
        }
    }
    idx4
}

#[inline]
fn hash_byte_engram_step(
    t0: usize,
    t1: Option<usize>,
    t2: Option<usize>,
    t3: Option<usize>,
    t4: Option<usize>,
    t5: Option<usize>,
    mask: u64,
) -> [i32; 4] {
    let b0 = t0 as u64;
    let b1 = t1.map(|x| x as u64).unwrap_or(256);
    let b2 = t2.map(|x| x as u64).unwrap_or(257);
    let b3 = t3.map(|x| x as u64).unwrap_or(258);
    let b4 = t4.map(|x| x as u64).unwrap_or(259);
    let b5 = t5.map(|x| x as u64).unwrap_or(260);

    let v2 = ((b1 & 0xFF) << 8) | (b0 & 0xFF);
    let v3 = (b2.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ b1.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ b0.wrapping_mul(0x94D0_49BB_1331_11EB))
        .wrapping_mul(0xD6E8_FEB8_6659_FD93);
    let v4 = ((b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
        .wrapping_mul(0x9E37_79B9_7F4A_7C15)
        .wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let v6 = (((b5 << 40) | (b4 << 32) | (b3 << 24) | (b2 << 16) | (b1 << 8) | b0)
        .wrapping_mul(0x94D0_49BB_1331_11EB)
        ^ 0xA076_1D64_78BD_642F)
        .wrapping_mul(0xE703_7ED1_A0B4_28DB);

    [
        (v2 & mask) as i32,
        ((v3 >> 16) & mask) as i32,
        ((v4 >> 16) & mask) as i32,
        ((v6 >> 16) & mask) as i32,
    ]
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

fn hash_super_span_2head(pairs: &[(i32, i32)], n_slots: usize) -> (i32, i32) {
    let mask = (n_slots - 1) as u64;
    let mut h1: u64 = 0xcbf2_9ce4_8422_2325;
    let mut h2: u64 = 0x9e37_79b9_7f4a_7c15;
    for &(a, b) in pairs.iter().take(16) {
        let u = ((a as u32 as u64) << 32) | (b as u32 as u64);
        h1 = (h1 ^ u).wrapping_mul(0x1000_0000_01b3);
        h2 = (h2.wrapping_mul(0xBF58_476D_1CE4_E5B9)) ^ u.wrapping_mul(0x94D0_49BB_1331_11EB);
    }
    h1 ^= (pairs.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h2 ^= (pairs.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((h1 >> 16) & mask) as i32, ((h2 >> 16) & mask) as i32)
}

struct Opt2D {
    m: Buf,
    v: Buf,
    rows: usize,
    cols: usize,
    use_normuon: bool,
    m_is_bf16: bool,
}
impl Opt2D {
    fn new(rows: usize, cols: usize, use_normuon: bool) -> Self {
        let m_is_bf16 = use_normuon && cfg!(feature = "cuda") && backend::is_fast_gemm();
        let m_words = if m_is_bf16 { (rows * cols + 1) / 2 } else { rows * cols };
        Self {
            m: Buf::zeros(m_words),
            v: Buf::zeros(if use_normuon { rows + 2 } else { rows * cols }),
            rows,
            cols,
            use_normuon,
            m_is_bf16,
        }
    }
    #[allow(dead_code)]
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        if self.use_normuon {
            backend::normuon_step(p, g, &mut self.m, &mut self.v, self.rows, self.cols, lr * 6.0, wd, s, eff);
        } else {
            backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff);
        }
    }
}

struct Opt1D {
    m: Buf,
    v: Buf,
}
impl Opt1D {
    fn new(len: usize) -> Self {
        Self { m: Buf::zeros(len), v: Buf::zeros(len) }
    }
    #[allow(dead_code)]
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff);
    }
}

#[derive(Clone)]
pub struct TollMlp {
    pub w1: [f32; 16 * 7],
    pub b1: [f32; 16],
    pub w2: [f32; 16],
    pub b2: f32,
    m_w1: [f32; 16 * 7],
    v_w1: [f32; 16 * 7],
    m_b1: [f32; 16],
    v_b1: [f32; 16],
    m_w2: [f32; 16],
    v_w2: [f32; 16],
    m_b2: f32,
    v_b2: f32,
}

impl TollMlp {
    fn new(rng: &mut Rng) -> Self {
        let mut w1 = [0.0f32; 16 * 7];
        for v in &mut w1 {
            *v = (rng.uniform_f32() - 0.5) * 0.4;
        }
        let mut w2 = [0.0f32; 16];
        for v in &mut w2 {
            *v = (rng.uniform_f32() - 0.5) * 0.3;
        }
        Self {
            w1,
            b1: [0.0; 16],
            w2,
            b2: -0.25,
            m_w1: [0.0; 16 * 7],
            v_w1: [0.0; 16 * 7],
            m_b1: [0.0; 16],
            v_b1: [0.0; 16],
            m_w2: [0.0; 16],
            v_w2: [0.0; 16],
            m_b2: 0.0,
            v_b2: 0.0,
        }
    }

    #[inline]
    fn num_params() -> usize {
        16 * 7 + 16 + 16 + 1
    }

    #[inline]
    pub fn eval(&self, proj4: &[f32], s_bits: f32, s_ema4: f32, staleness_norm: f32) -> ([f32; 7], [f32; 16], f32) {
        let feat = [
            proj4[0],
            proj4[1],
            proj4[2],
            proj4[3],
            s_bits * 0.125,
            s_ema4 * 0.125,
            staleness_norm,
        ];
        let mut h = [0.0f32; 16];
        let mut logit = self.b2;
        for j in 0..16 {
            let mut z = self.b1[j];
            let base = j * 7;
            for k in 0..7 {
                z += self.w1[base + k] * feat[k];
            }
            let a = z.tanh();
            h[j] = a;
            logit += self.w2[j] * a;
        }
        let u = 1.0 / (1.0 + (-logit).exp());
        (feat, h, u)
    }

    fn adam_step(&mut self, gw1: &[f32; 16 * 7], gb1: &[f32; 16], gw2: &[f32; 16], gb2: f32, inv_n: f32, step: usize) {
        let s_adam = (step + 1) as i32;
        let bc1 = 1.0 - 0.9f32.powi(s_adam);
        let bc2 = 1.0 - 0.98f32.powi(s_adam);
        let r_lr = 1.5e-3f32;
        for i in 0..(16 * 7) {
            let g = gw1[i] * inv_n;
            self.m_w1[i] = 0.9 * self.m_w1[i] + 0.1 * g;
            self.v_w1[i] = 0.98 * self.v_w1[i] + 0.02 * g * g;
            self.w1[i] -= r_lr * ((self.m_w1[i] / bc1) / ((self.v_w1[i] / bc2).sqrt() + 1e-8) + 0.01 * self.w1[i]);
        }
        for j in 0..16 {
            let g1 = gb1[j] * inv_n;
            self.m_b1[j] = 0.9 * self.m_b1[j] + 0.1 * g1;
            self.v_b1[j] = 0.98 * self.v_b1[j] + 0.02 * g1 * g1;
            self.b1[j] -= r_lr * (self.m_b1[j] / bc1) / ((self.v_b1[j] / bc2).sqrt() + 1e-8);

            let g2 = gw2[j] * inv_n;
            self.m_w2[j] = 0.9 * self.m_w2[j] + 0.1 * g2;
            self.v_w2[j] = 0.98 * self.v_w2[j] + 0.02 * g2 * g2;
            self.w2[j] -= r_lr * (self.m_w2[j] / bc1) / ((self.v_w2[j] / bc2).sqrt() + 1e-8);
        }
        let gb = gb2 * inv_n;
        self.m_b2 = 0.9 * self.m_b2 + 0.1 * gb;
        self.v_b2 = 0.98 * self.v_b2 + 0.02 * gb * gb;
        self.b2 -= r_lr * (self.m_b2 / bc1) / ((self.v_b2 / bc2).sqrt() + 1e-8);
    }

    pub fn pack_state(&self) -> [f32; 435] {
        let mut s = [0.0f32; 435];
        s[0..112].copy_from_slice(&self.w1);
        s[112..128].copy_from_slice(&self.b1);
        s[128..144].copy_from_slice(&self.w2);
        s[144] = self.b2;
        s[145..257].copy_from_slice(&self.m_w1);
        s[257..273].copy_from_slice(&self.m_b1);
        s[273..289].copy_from_slice(&self.m_w2);
        s[289] = self.m_b2;
        s[290..402].copy_from_slice(&self.v_w1);
        s[402..418].copy_from_slice(&self.v_b1);
        s[418..434].copy_from_slice(&self.v_w2);
        s[434] = self.v_b2;
        s
    }

    pub fn unpack_state(&mut self, s: &[f32]) {
        if s.len() < 435 {
            return;
        }
        self.w1.copy_from_slice(&s[0..112]);
        self.b1.copy_from_slice(&s[112..128]);
        self.w2.copy_from_slice(&s[128..144]);
        self.b2 = s[144];
        self.m_w1.copy_from_slice(&s[145..257]);
        self.m_b1.copy_from_slice(&s[257..273]);
        self.m_w2.copy_from_slice(&s[273..289]);
        self.m_b2 = s[289];
        self.v_w1.copy_from_slice(&s[290..402]);
        self.v_b1.copy_from_slice(&s[402..418]);
        self.v_w2.copy_from_slice(&s[418..434]);
        self.v_b2 = s[434];
    }
}

// =============================================================================
// 4. Local Byte Shell Block (`Canon-4` + `LocalSWA64 + Key-Shift` + `2d ReLU^2`)
// =============================================================================

pub struct LocalBlock {
    pub dim: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub swa_window: usize,
    pub eg_in: usize,
    pub norm1: Buf,
    pub qkv_w: Buf,
    pub q_norm: Buf,
    pub k_norm: Buf,
    pub ks_w: Buf,
    pub gate_w: Buf,
    pub out_proj_w: Buf,
    pub canon_w: Buf,
    pub norm2: Buf,
    pub w1: Buf,
    pub w2: Buf,
    pub engram_proj: Buf,
    pub engram_gate: Buf,
}

impl LocalBlock {
    fn new(dim: usize, n_heads: usize, swa_window: usize, eg_in: usize, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let mut canon_init = vec![0.0f32; 4 * dim];
        for d in 0..dim {
            canon_init[d] = 0.25;
            canon_init[dim + d] = 0.10;
        }
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        Self {
            dim,
            n_heads,
            head_dim: hd,
            swa_window,
            eg_in,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            qkv_w: rng.normal_buf(3 * dim * dim, s),
            q_norm: Buf::from_slice(&vec![1.0; hd]),
            k_norm: Buf::from_slice(&vec![1.0; hd]),
            ks_w: rng.normal_buf(n_heads * dim, 0.02),
            gate_w: rng.normal_buf(n_heads * dim, 0.02),
            out_proj_w: rng.normal_buf(dim * dim, s * 0.5),
            canon_w: Buf::from_slice(&canon_init),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(2 * dim * dim, s),
            w2: rng.normal_buf(dim * 2 * dim, s * 0.5),
            engram_proj: rng.normal_buf(dim * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5),
            engram_gate: Buf::from_slice(&vec![0.50; dim]),
        }
    }

    pub fn num_params(&self) -> usize {
        self.norm1.len() + self.qkv_w.len() + self.q_norm.len() + self.k_norm.len()
            + self.ks_w.len() + self.gate_w.len() + self.out_proj_w.len()
            + self.canon_w.len() + self.norm2.len() + self.w1.len() + self.w2.len()
            + self.engram_proj.len() + self.engram_gate.len()
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.extend([
            &self.norm1, &self.qkv_w, &self.q_norm, &self.k_norm,
            &self.ks_w, &self.gate_w, &self.out_proj_w, &self.canon_w,
            &self.norm2, &self.w1, &self.w2, &self.engram_proj, &self.engram_gate,
        ]);
    }

    fn collect_weights_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.extend([
            &mut self.norm1, &mut self.qkv_w, &mut self.q_norm, &mut self.k_norm,
            &mut self.ks_w, &mut self.gate_w, &mut self.out_proj_w, &mut self.canon_w,
            &mut self.norm2, &mut self.w1, &mut self.w2, &mut self.engram_proj, &mut self.engram_gate,
        ]);
    }
}

struct LocalGrads {
    norm1: Buf, qkv_w: Buf, q_norm: Buf, k_norm: Buf, ks_w: Buf, gate_w: Buf, out_proj_w: Buf,
    canon_w: Buf, norm2: Buf, w1: Buf, w2: Buf, engram_proj: Buf, engram_gate: Buf,
}
impl LocalGrads {
    fn new(b: &LocalBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            qkv_w: Buf::zeros(b.qkv_w.len()),
            q_norm: Buf::zeros(b.q_norm.len()),
            k_norm: Buf::zeros(b.k_norm.len()),
            ks_w: Buf::zeros(b.ks_w.len()),
            gate_w: Buf::zeros(b.gate_w.len()),
            out_proj_w: Buf::zeros(b.out_proj_w.len()),
            canon_w: Buf::zeros(b.canon_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()),
            engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    #[allow(dead_code)]
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.qkv_w.zero_fill(); self.q_norm.zero_fill(); self.k_norm.zero_fill();
        self.ks_w.zero_fill(); self.gate_w.zero_fill(); self.out_proj_w.zero_fill();
        self.canon_w.zero_fill(); self.norm2.zero_fill();
        self.w1.zero_fill(); self.w2.zero_fill(); self.engram_proj.zero_fill(); self.engram_gate.zero_fill();
    }
    fn collect<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.extend([
            &self.norm1, &self.qkv_w, &self.q_norm, &self.k_norm,
            &self.ks_w, &self.gate_w, &self.out_proj_w, &self.canon_w,
            &self.norm2, &self.w1, &self.w2, &self.engram_proj, &self.engram_gate,
        ]);
    }
    #[cfg(feature = "cuda")]
    fn collect_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.extend([
            &mut self.norm1, &mut self.qkv_w, &mut self.q_norm, &mut self.k_norm,
            &mut self.ks_w, &mut self.gate_w, &mut self.out_proj_w, &mut self.canon_w,
            &mut self.norm2, &mut self.w1, &mut self.w2, &mut self.engram_proj, &mut self.engram_gate,
        ]);
    }
}

struct LocalOpt {
    norm1: Opt1D, qkv_w: Opt2D, q_norm: Opt1D, k_norm: Opt1D, ks_w: Opt2D, gate_w: Opt2D, out_proj_w: Opt2D,
    canon_w: Opt1D, norm2: Opt1D, w1: Opt2D, w2: Opt2D, engram_proj: Opt2D, engram_gate: Opt1D,
}
impl LocalOpt {
    fn new(b: &LocalBlock, use_nm: bool) -> Self {
        let d = b.dim;
        Self {
            norm1: Opt1D::new(d),
            qkv_w: Opt2D::new(3 * d, d, false),
            q_norm: Opt1D::new(b.head_dim),
            k_norm: Opt1D::new(b.head_dim),
            ks_w: Opt2D::new(b.n_heads, d, false),
            gate_w: Opt2D::new(b.n_heads, d, false),
            out_proj_w: Opt2D::new(d, d, false),
            canon_w: Opt1D::new(4 * d),
            norm2: Opt1D::new(d),
            w1: Opt2D::new(2 * d, d, use_nm),
            w2: Opt2D::new(d, 2 * d, use_nm),
            engram_proj: Opt2D::new(d, b.eg_in, use_nm),
            engram_gate: Opt1D::new(d),
        }
    }
    #[allow(dead_code)]
    fn step(&mut self, b: &mut LocalBlock, g: &LocalGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        let swa_lr = lr * 2.0;
        self.qkv_w.step(&mut b.qkv_w, &g.qkv_w, swa_lr, wd, s, eff);
        self.q_norm.step(&mut b.q_norm, &g.q_norm, lr, 0.0, s, eff);
        self.k_norm.step(&mut b.k_norm, &g.k_norm, lr, 0.0, s, eff);
        self.ks_w.step(&mut b.ks_w, &g.ks_w, swa_lr, wd, s, eff);
        self.gate_w.step(&mut b.gate_w, &g.gate_w, swa_lr, wd, s, eff);
        self.out_proj_w.step(&mut b.out_proj_w, &g.out_proj_w, swa_lr, wd, s, eff);
        self.canon_w.step(&mut b.canon_w, &g.canon_w, lr * 2.0, 0.0, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
        self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
        self.engram_proj.step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff);
        self.engram_gate.step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

struct LocalTape {
    x_in: Buf,
    h1: Buf,
    q_raw: Buf,
    k_raw: Buf,
    v: Buf,
    q_n: Buf,
    k_n: Buf,
    ks_logit: Buf,
    k_ks: Buf,
    q_rope: Buf,
    k_rope: Buf,
    o_swa: Buf,
    lse_swa: Buf,
    g_swa: Buf,
    attn_comb: Buf,
    x1: Buf,
    h2: Buf,
    ffn_u: Buf,
    ffn_a: Option<Buf>,
    ffn_bf16: bool,
    e_proj: Buf,
    batch: usize,
    seq_len: usize,
}

// =============================================================================
// 5. Trunk Block (`SWA(256)` or Bank-Free 4-Expert `MES-MoE`)
// =============================================================================

fn make_dyn_qaks_w(dim: usize, n_heads: usize, std_d: f32, rng: &mut Rng) -> Buf {
    let mut w = rng.normal_buf((2 * n_heads) * dim, 0.25 * std_d).to_vec();
    // Row-major [2 * n_heads, dim]: even rows are SwiGLU gate `g`, scaled 0.2x -> ~0 deg init
    for hi in 0..n_heads {
        let g_row = hi * 2;
        for col in 0..dim {
            w[g_row * dim + col] *= 0.2;
        }
    }
    Buf::from_slice(&w)
}

pub struct FlagshipTrunkBlock {
    pub is_moe: bool,
    pub dim: usize,
    pub n_heads: usize,
    pub ffn_d: usize,
    pub swa_win: usize,
    pub chunk_kv: usize,
    pub cap_kv: usize,
    pub tau_kv: f32,

    pub norm1: Buf,
    pub post_norm1: Buf,
    pub norm2: Buf,
    pub post_norm2: Buf,

    // SWA-only fields
    pub swa_qkv: Option<Buf>,
    pub swa_qn: Option<Buf>,
    pub swa_kn: Option<Buf>,

    // 4-Expert Bank-Free MES-MoE fields: [Pure-NoPE MES-KV #0/#1, Bank-Free QAKS DTPR-H #0/#1]
    pub kv_qkv: Option<Buf>,
    pub kv_qn: Option<Buf>,
    pub kv_kn: Option<Buf>,
    pub kv_beta: Option<Buf>,
    pub kv_gloc: Option<Buf>,
    pub kv_gglb: Option<Buf>,

    pub tpr_main: Option<Buf>,
    pub tpr_gates: Option<Buf>,
    pub tpr_qaks: Option<Buf>,

    pub r_wfam: Option<Buf>,
    pub r_bfam: Option<Buf>,
    pub r_wkv_sh: Option<Buf>,
    pub r_wtpr_sh: Option<Buf>,

    pub bal_fam: Cell<f32>,
    pub bal_kv: Cell<f32>,
    pub bal_tpr: Cell<f32>,
    pub fwd_tick: Cell<usize>,
    pub last_gates: Cell<[f32; 4]>,

    pub o_w: Buf,
    pub ffn_w1: Buf,
    pub ffn_w2: Buf,
}

impl FlagshipTrunkBlock {
    fn new(
        is_moe: bool,
        dim: usize,
        n_heads: usize,
        n_layers: usize,
        ffn_d: usize,
        swa_win: usize,
        chunk_kv: usize,
        cap_kv: usize,
        tau_kv: f32,
        rng: &mut Rng,
    ) -> Self {
        let hd = dim / n_heads;
        let std_d = 1.0 / (dim as f32).sqrt();
        let o_in_d = if is_moe { dim + dim / 2 } else { dim };
        let std_o = 1.0 / ((2.0 * n_layers as f32) * (o_in_d as f32)).sqrt();

        if !is_moe {
            return Self {
                is_moe: false,
                dim,
                n_heads,
                ffn_d,
                swa_win,
                chunk_kv,
                cap_kv,
                tau_kv,
                norm1: Buf::from_slice(&vec![1.0; dim]),
                post_norm1: Buf::from_slice(&vec![1.0; dim]),
                norm2: Buf::from_slice(&vec![1.0; dim]),
                post_norm2: Buf::from_slice(&vec![1.0; dim]),
                swa_qkv: Some(rng.normal_buf(3 * dim * dim, std_d)),
                swa_qn: Some(Buf::from_slice(&vec![1.0; hd])),
                swa_kn: Some(Buf::from_slice(&vec![1.0; hd])),
                kv_qkv: None, kv_qn: None, kv_kn: None, kv_beta: None, kv_gloc: None, kv_gglb: None,
                tpr_main: None, tpr_gates: None, tpr_qaks: None,
                r_wfam: None, r_bfam: None, r_wkv_sh: None, r_wtpr_sh: None,
                bal_fam: Cell::new(0.0),
                bal_kv: Cell::new(0.0),
                bal_tpr: Cell::new(0.0),
                fwd_tick: Cell::new(0),
                last_gates: Cell::new([0.25; 4]),
                o_w: rng.normal_buf(dim * o_in_d, std_o),
                ffn_w1: rng.normal_buf(ffn_d * dim, std_d),
                ffn_w2: rng.normal_buf(dim * ffn_d, 1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt()),
            };
        }

        let d_kv = dim;
        let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
        let h_kv = d_kv / hd_kv;
        let d_tpr = dim / 2;
        let h_tpr = d_tpr / 16;
        let std_ke = 1.0 / ((d_kv / 2) as f32).sqrt();
        let std_te = 1.0 / ((d_tpr / 2) as f32).sqrt();

        Self {
            is_moe: true,
            dim,
            n_heads,
            ffn_d,
            swa_win,
            chunk_kv,
            cap_kv,
            tau_kv,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            post_norm1: Buf::from_slice(&vec![1.0; dim]),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            post_norm2: Buf::from_slice(&vec![1.0; dim]),
            swa_qkv: None, swa_qn: None, swa_kn: None,
            kv_qkv: Some(rng.normal_buf(3 * d_kv * dim, std_d)),
            kv_qn: Some(Buf::from_slice(&vec![1.0; hd_kv])),
            kv_kn: Some(Buf::from_slice(&vec![1.0; hd_kv])),
            kv_beta: Some(rng.normal_buf(h_kv * dim, 0.1 * std_d)),
            kv_gloc: Some(rng.normal_buf(h_kv * dim, 0.1 * std_d)),
            kv_gglb: Some(rng.normal_buf(h_kv * dim, 0.1 * std_d)),
            tpr_main: Some(rng.normal_buf(5 * d_tpr * dim, std_d)),
            tpr_gates: Some(rng.normal_buf(2 * h_tpr * dim, 0.1 * std_d)),
            tpr_qaks: Some(make_dyn_qaks_w(dim, h_tpr, std_d, rng)),
            r_wfam: Some(rng.normal_buf(dim, 0.2 * std_d)),
            r_bfam: Some(Buf::from_slice(&[0.0f32])),
            r_wkv_sh: Some(rng.normal_buf(d_kv / 2, 0.5 * std_ke)),
            r_wtpr_sh: Some(rng.normal_buf(d_tpr / 2, 0.5 * std_te)),
            bal_fam: Cell::new(0.0),
            bal_kv: Cell::new(0.0),
            bal_tpr: Cell::new(0.0),
            fwd_tick: Cell::new(0),
            last_gates: Cell::new([0.25; 4]),
            o_w: rng.normal_buf(dim * o_in_d, std_o),
            ffn_w1: rng.normal_buf(ffn_d * dim, std_d),
            ffn_w2: rng.normal_buf(dim * ffn_d, 1.0 / (ffn_d as f32 * 2.0 * n_layers as f32).sqrt()),
        }
    }

    pub fn num_params(&self) -> usize {
        let mut ws = Vec::new();
        self.collect_weights(&mut ws);
        ws.into_iter().map(|b| b.len()).sum()
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.extend([&self.norm1, &self.post_norm1, &self.norm2, &self.post_norm2]);
        for opt in [
            &self.swa_qkv, &self.swa_qn, &self.swa_kn,
            &self.kv_qkv, &self.kv_qn, &self.kv_kn, &self.kv_beta, &self.kv_gloc, &self.kv_gglb,
            &self.tpr_main, &self.tpr_gates, &self.tpr_qaks,
            &self.r_wfam, &self.r_bfam, &self.r_wkv_sh, &self.r_wtpr_sh,
        ] {
            if let Some(ref b) = opt {
                out.push(b);
            }
        }
        out.extend([&self.o_w, &self.ffn_w1, &self.ffn_w2]);
    }

    fn collect_weights_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.extend([&mut self.norm1, &mut self.post_norm1, &mut self.norm2, &mut self.post_norm2]);
        for opt in [
            &mut self.swa_qkv, &mut self.swa_qn, &mut self.swa_kn,
            &mut self.kv_qkv, &mut self.kv_qn, &mut self.kv_kn, &mut self.kv_beta, &mut self.kv_gloc, &mut self.kv_gglb,
            &mut self.tpr_main, &mut self.tpr_gates, &mut self.tpr_qaks,
            &mut self.r_wfam, &mut self.r_bfam, &mut self.r_wkv_sh, &mut self.r_wtpr_sh,
        ] {
            if let Some(ref mut b) = opt {
                out.push(b);
            }
        }
        out.extend([&mut self.o_w, &mut self.ffn_w1, &mut self.ffn_w2]);
    }

    fn apply_moe_balance_means(&self, mg: [f32; 4]) {
        self.last_gates.set(mg);
        let pk_mean = mg[0] + mg[1];
        let pt_mean = mg[2] + mg[3];
        let kv0_frac = mg[0] / pk_mean.max(1e-4);
        let tpr0_frac = mg[2] / pt_mean.max(1e-4);
        let bf_cur = self.bal_fam.get();
        let bf_next = if pk_mean < 0.05 {
            (bf_cur + 0.15 * (0.05 - pk_mean)).clamp(-2.5, 2.5)
        } else if pk_mean > 0.95 {
            (bf_cur + 0.15 * (0.95 - pk_mean)).clamp(-2.5, 2.5)
        } else {
            bf_cur * 0.98
        };
        self.bal_fam.set(bf_next);
        if pk_mean > 0.04 {
            self.bal_kv.set((self.bal_kv.get() + 0.12 * (0.5 - kv0_frac)).clamp(-2.0, 2.0));
        }
        if pt_mean > 0.04 {
            self.bal_tpr.set((self.bal_tpr.get() + 0.12 * (0.5 - tpr0_frac)).clamp(-2.0, 2.0));
        }
    }

    fn forward(
        &self,
        x_in: &Buf,
        batch: usize,
        seq_len: usize,
        keep_tape: bool,
        update_balance_slot: Option<usize>,
    ) -> (Buf, Option<TrunkBlockTape>) {
        let rows = batch * seq_len;
        let d = self.dim;
        let nh = self.n_heads;
        let hd = d / nh;
        let h1 = backend::rmsnorm(x_in, &self.norm1, rows, d, 1e-6);

        let (y_comb, mixer_tape) = if !self.is_moe {
            let qkv = backend::linear(&h1, self.swa_qkv.as_ref().unwrap(), rows, d, 3 * d);
            let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, rows, d);
            let mut q_attn = backend::rmsnorm(&q_pre, self.swa_qn.as_ref().unwrap(), rows * nh, hd, 1e-6);
            let mut k_attn = backend::rmsnorm(&k_pre, self.swa_kn.as_ref().unwrap(), rows * nh, hd, 1e-6);
            backend::rope_qk_inplace_batched(&mut q_attn, &mut k_attn, batch, seq_len, nh, hd, 0, 10000.0);
            let (o_attn, lse) = backend::online_sdpa_fwd_lse_batched(
                &q_attn, &k_attn, &v_pre, batch, seq_len, nh, hd, Some(self.swa_win),
            );
            let yc = clone_buf(&o_attn);
            let mt = if keep_tape {
                Some(TrunkMixerTape::Swa { q_pre, k_pre, v_pre, q_attn, k_attn, o_attn, lse })
            } else {
                None
            };
            (yc, mt)
        } else {
            let d_kv = d;
            let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
            let h_kv = d_kv / hd_kv;
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;

            // 1 & 2. Fused 8-in-1 BF16 Super-GEMM across all Pure-NoPE MES-KV + QAKS DTPR-H + Router projections
            let (q_pre_kv, k_pre_kv, v_pre_kv, beta_kv_raw, gloc_kv, gglb_kv, proj_tpr, gates_tpr, gv_tpr, z_fam_raw) =
                if backend::is_fast_gemm() {
                    let (mut qp, mut kp, mut vp) = (Buf::uninit(rows * d_kv), Buf::uninit(rows * d_kv), Buf::uninit(rows * d_kv));
                    let (mut bk, mut gl, mut gg) = (Buf::uninit(rows * h_kv), Buf::uninit(rows * h_kv), Buf::uninit(rows * h_kv));
                    let (mut pt, mut gt, mut gv, mut zf) = (
                        Buf::uninit(rows * 5 * d_tpr),
                        Buf::uninit(rows * 2 * h_tpr),
                        Buf::uninit(rows * 2 * h_tpr),
                        Buf::uninit(rows),
                    );
                    let ws = [
                        (self.kv_qkv.as_ref().unwrap(), 3 * d_kv),
                        (self.kv_beta.as_ref().unwrap(), h_kv),
                        (self.kv_gloc.as_ref().unwrap(), h_kv),
                        (self.kv_gglb.as_ref().unwrap(), h_kv),
                        (self.tpr_main.as_ref().unwrap(), 5 * d_tpr),
                        (self.tpr_gates.as_ref().unwrap(), 2 * h_tpr),
                        (self.tpr_qaks.as_ref().unwrap(), 2 * h_tpr),
                        (self.r_wfam.as_ref().unwrap(), 1),
                    ];
                    let mut os = [
                        (&mut qp, d_kv), (&mut kp, d_kv), (&mut vp, d_kv),
                        (&mut bk, h_kv), (&mut gl, h_kv), (&mut gg, h_kv),
                        (&mut pt, 5 * d_tpr), (&mut gt, 2 * h_tpr), (&mut gv, 2 * h_tpr), (&mut zf, 1),
                    ];
                    backend::multi_linear_fwd_bf16(&h1, &ws, &mut os, rows, d);
                    (qp, kp, vp, bk, gl, gg, pt, gt, gv, zf)
                } else {
                    let qkv_kv = backend::linear(&h1, self.kv_qkv.as_ref().unwrap(), rows, d, 3 * d_kv);
                    let (qp, kp, vp) = backend::qkv_split(&qkv_kv, rows, d_kv);
                    let bk = backend::linear(&h1, self.kv_beta.as_ref().unwrap(), rows, d, h_kv);
                    let gl = backend::linear(&h1, self.kv_gloc.as_ref().unwrap(), rows, d, h_kv);
                    let gg = backend::linear(&h1, self.kv_gglb.as_ref().unwrap(), rows, d, h_kv);
                    let pt = backend::linear(&h1, self.tpr_main.as_ref().unwrap(), rows, d, 5 * d_tpr);
                    let gt = backend::linear(&h1, self.tpr_gates.as_ref().unwrap(), rows, d, 2 * h_tpr);
                    let gv = backend::linear(&h1, self.tpr_qaks.as_ref().unwrap(), rows, d, 2 * h_tpr);
                    let zf = backend::linear(&h1, self.r_wfam.as_ref().unwrap(), rows, d, 1);
                    (qp, kp, vp, bk, gl, gg, pt, gt, gv, zf)
                };

            let q_norm_kv = backend::rmsnorm(&q_pre_kv, self.kv_qn.as_ref().unwrap(), rows * h_kv, hd_kv, 1e-6);
            let k_norm_kv = backend::rmsnorm(&k_pre_kv, self.kv_kn.as_ref().unwrap(), rows * h_kv, hd_kv, 1e-6);
            let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta_tpr_raw) =
                backend::tpr_prep_fwd(&proj_tpr, &gates_tpr, rows, h_tpr, 1, 0);
            let (r1_sh, r1_sh_inv) = backend::qaks_swiglu_fwd(&r1, &q1, &gv_tpr, None, batch, seq_len, h_tpr);

            // 3. Key-Query Aligned 4-Expert CUDA Router (zero-sync async device gate accumulation)
            let sample_slot = if let Some(slot) = update_balance_slot {
                let tick = self.fwd_tick.get();
                self.fwd_tick.set(tick + 1);
                if tick % 4 == 0 { Some(slot) } else { None }
            } else {
                None
            };
            let (probs4, beta_kv_routed, _) = backend::moe4_prep_fwd(
                &z_fam_raw,
                self.r_bfam.as_ref().unwrap(),
                &k_norm_kv,
                &q_norm_kv,
                &beta_kv_raw,
                &q1,
                self.r_wkv_sh.as_ref().unwrap(),
                self.r_wtpr_sh.as_ref().unwrap(),
                self.bal_fam.get(),
                self.bal_kv.get(),
                self.bal_tpr.get(),
                false,
                rows,
                d_kv,
                h_kv,
                d_tpr,
            );
            if let Some(slot) = sample_slot {
                #[cfg(feature = "cuda")]
                backend::moe4_gates_accum_async(&probs4, rows, slot);
                #[cfg(not(feature = "cuda"))]
                {
                    let _ = slot;
                    let pv = probs4.to_vec();
                    let mut sums = [0.0f32; 4];
                    for r in 0..rows {
                        for k in 0..4 { sums[k] += pv[r * 4 + k]; }
                    }
                    let inv = 1.0 / (rows.max(1) as f32);
                    self.apply_moe_balance_means([sums[0] * inv, sums[1] * inv, sums[2] * inv, sums[3] * inv]);
                }
            }

            // 4. Fused MES-KV #0 + #1
            let (o_swa_kv, lse_swa_kv) = backend::online_sdpa_fwd_lse_batched(
                &q_norm_kv, &k_norm_kv, &v_pre_kv, batch, seq_len, h_kv, hd_kv, Some(self.chunk_kv),
            );
            let (mes_tape, o_lm_kv, lse_lm_kv) = backend::mes_kv_fwd(
                &q_norm_kv, &k_norm_kv, &v_pre_kv, &beta_kv_routed,
                batch, seq_len, h_kv, hd_kv, self.chunk_kv, self.cap_kv, self.tau_kv,
            );
            let y_kv = backend::mes_lse_merge_fwd(
                &o_swa_kv, &lse_swa_kv, &o_lm_kv, &lse_lm_kv, &gloc_kv, &gglb_kv,
                batch, seq_len, h_kv, hd_kv,
            );

            // 5. Fused Bank-Free DTPR-H #0 + #1
            let (y_tpr, s_ckpt_tpr) = backend::tri_delta_tpr_fwd(
                &r1_sh, &r2, &q1, &q2, &f, &gamma, &beta_tpr_raw, batch, seq_len, h_tpr,
            );

            // 6. Router-Weighted 4-Expert Readout Combination -> [rows, d_kv + d_tpr]
            let yc = backend::moe4_combine_fwd(&y_kv, &y_tpr, &probs4, rows, d_kv, h_kv, d_tpr);
            let mt = if keep_tape {
                Some(TrunkMixerTape::MesMoe {
                    d_kv, h_kv, hd_kv, d_tpr, h_tpr,
                    q_pre_kv, k_pre_kv, v_pre_kv, q_norm_kv, k_norm_kv,
                    gloc_kv, gglb_kv, o_swa_kv, lse_swa_kv, o_lm_kv, lse_lm_kv, mes_tape, y_kv,
                    r1, r1_inv, r2, r2_inv, r1_sh, r1_sh_inv, gv_tpr, q1, q1_inv, q2, q2_inv,
                    f, gamma, beta_tpr_raw, s_ckpt_tpr, y_tpr, probs4, beta_kv_routed,
                })
            } else {
                None
            };
            (yc, mt)
        };

        let o_in_d = if self.is_moe { d + d / 2 } else { d };
        let o_proj = backend::linear(&y_comb, &self.o_w, rows, o_in_d, d);
        let x_mid = backend::rmsnorm_add(&o_proj, &self.post_norm1, x_in, rows, d, 1e-6);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2, rows, d, 1e-6);
        let (f2, u_bf16, f1, f_act) = if backend::is_fast_gemm() {
            let (f2_b, u_b) = backend::ffn_relu2_nores_fwd_bf16(&h2, &self.ffn_w1, &self.ffn_w2, rows, d, self.ffn_d);
            (f2_b, if keep_tape { Some(u_b) } else { None }, None, None)
        } else {
            let f1_b = backend::linear(&h2, &self.ffn_w1, rows, d, self.ffn_d);
            let fa_b = backend::relu2(&f1_b);
            let f2_b = backend::linear(&fa_b, &self.ffn_w2, rows, self.ffn_d, d);
            if keep_tape {
                (f2_b, None, Some(f1_b), Some(fa_b))
            } else {
                (f2_b, None, None, None)
            }
        };
        let x_out = backend::rmsnorm_add(&f2, &self.post_norm2, &x_mid, rows, d, 1e-6);

        let tape = if keep_tape {
            Some(TrunkBlockTape {
                rows,
                batch,
                seq_len,
                x_in: clone_buf(x_in),
                h1,
                mixer_tape: mixer_tape.unwrap(),
                y_comb,
                o_proj,
                x_mid,
                h2,
                u_bf16,
                f1,
                f_act,
                f2,
            })
        } else {
            None
        };
        (x_out, tape)
    }

    fn backward(&self, dx_out: &Buf, tp: &TrunkBlockTape, g: &mut TrunkBlockGrads) -> Buf {
        let rows = tp.rows;
        let batch = tp.batch;
        let seq_len = tp.seq_len;
        let d = self.dim;
        let nh = self.n_heads;
        let hd = d / nh;

        let df2 = backend::rmsnorm_backward(&tp.f2, &self.post_norm2, dx_out, &mut g.post_norm2, rows, d, 1e-6);
        let dh2 = if let Some(ref u_b) = tp.u_bf16 {
            backend::ffn_relu2_nores_bwd_bf16_ex(
                &df2, &tp.h2, u_b, &self.ffn_w1, &self.ffn_w2,
                &mut g.ffn_w1, &mut g.ffn_w2, rows, d, self.ffn_d, g.bf16_heavy,
            )
        } else {
            let df_act = backend::linear_backward_opt_bf16g(
                &df2, tp.f_act.as_ref().unwrap(), &self.ffn_w2, &mut g.ffn_w2, rows, self.ffn_d, d, g.bf16_heavy,
            );
            let df1 = backend::relu2_backward(tp.f1.as_ref().unwrap(), &df_act);
            backend::linear_backward_opt_bf16g(&df1, &tp.h2, &self.ffn_w1, &mut g.ffn_w1, rows, d, self.ffn_d, g.bf16_heavy)
        };
        let dx_mid_n = backend::rmsnorm_backward(&tp.x_mid, &self.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx_mid = backend::axpy(dx_out, &dx_mid_n, 1.0);

        let o_in_d = if self.is_moe { d + d / 2 } else { d };
        let do_proj = backend::rmsnorm_backward(&tp.o_proj, &self.post_norm1, &dx_mid, &mut g.post_norm1, rows, d, 1e-6);
        let dy_comb = backend::linear_backward_opt_bf16g(
            &do_proj, &tp.y_comb, &self.o_w, &mut g.o_w, rows, o_in_d, d, g.bf16_heavy,
        );

        let dh1 = match &tp.mixer_tape {
            TrunkMixerTape::Swa { q_pre, k_pre, v_pre, q_attn, k_attn, o_attn, lse } => {
                let (mut dq, mut dk, dv) = backend::online_sdpa_backward_batched(
                    q_attn, k_attn, v_pre, o_attn, &dy_comb, lse, batch, seq_len, nh, hd, Some(self.swa_win),
                );
                backend::rope_qk_backward_inplace_batched(&mut dq, &mut dk, batch, seq_len, nh, hd, 0, 10000.0);
                let dq_pre = backend::rmsnorm_backward(
                    q_pre, self.swa_qn.as_ref().unwrap(), &dq, g.swa_qn.as_mut().unwrap(), rows * nh, hd, 1e-6,
                );
                let dk_pre = backend::rmsnorm_backward(
                    k_pre, self.swa_kn.as_ref().unwrap(), &dk, g.swa_kn.as_mut().unwrap(), rows * nh, hd, 1e-6,
                );
                let dqkv = backend::qkv_merge(&dq_pre, &dk_pre, &dv, rows, d);
                backend::linear_backward_opt_bf16g(
                    &dqkv, &tp.h1, self.swa_qkv.as_ref().unwrap(), g.swa_qkv.as_mut().unwrap(), rows, d, 3 * d, g.bf16_heavy,
                )
            }
            TrunkMixerTape::MesMoe {
                d_kv, h_kv, hd_kv, d_tpr, h_tpr,
                q_pre_kv, k_pre_kv, v_pre_kv, q_norm_kv, k_norm_kv,
                gloc_kv, gglb_kv, o_swa_kv, lse_swa_kv, o_lm_kv, lse_lm_kv, mes_tape, y_kv,
                r1, r1_inv, r2, r2_inv, r1_sh, r1_sh_inv, gv_tpr, q1, q1_inv, q2, q2_inv,
                f, gamma, beta_tpr_raw, s_ckpt_tpr, y_tpr, probs4, beta_kv_routed,
            } => {
                let (dy_kv_buf, dy_tpr_buf) = backend::moe4_split_dy(&dy_comb, probs4, rows, *d_kv, *h_kv, *d_tpr);

                let (o_union, do_swa, do_lm, dgloc, dgglb) = backend::mes_lse_merge_bwd(
                    o_swa_kv, lse_swa_kv, o_lm_kv, lse_lm_kv, gloc_kv, gglb_kv, &dy_kv_buf,
                    batch, seq_len, *h_kv, *hd_kv,
                );
                let (dq_swa, mut dk_norm_kv_g, mut dv_kv_g) = backend::online_sdpa_backward_batched(
                    q_norm_kv, k_norm_kv, v_pre_kv, &o_union, &do_swa, lse_swa_kv,
                    batch, seq_len, *h_kv, *hd_kv, Some(self.chunk_kv),
                );
                let (dq_mes, dbeta_kv_routed) = backend::mes_kv_bwd(
                    q_norm_kv, k_norm_kv, v_pre_kv, beta_kv_routed, mes_tape,
                    &o_union, &do_lm, lse_lm_kv, &mut dk_norm_kv_g, &mut dv_kv_g,
                    batch, seq_len, *h_kv, *hd_kv,
                );
                let mut dq_norm_kv_g = backend::axpy(&dq_swa, &dq_mes, 1.0);

                let (dr1_eff_g, dr2_g, mut dq1_g, dq2_g, df_g, dgam_g, dbeta_tpr_raw) =
                    backend::tri_delta_tpr_bwd(
                        r1_sh, r2, q1, q2, f, gamma, beta_tpr_raw, s_ckpt_tpr,
                        &dy_tpr_buf, batch, seq_len, *h_tpr,
                    );

                let dz_fam = backend::moe4_router_bwd(
                    &dy_comb,
                    y_kv,
                    y_tpr,
                    probs4,
                    k_norm_kv,
                    q_norm_kv,
                    q1,
                    &dbeta_kv_routed,
                    self.r_wkv_sh.as_ref().unwrap(),
                    self.r_wtpr_sh.as_ref().unwrap(),
                    g.r_bfam.as_mut().unwrap(),
                    g.r_wkv_sh.as_mut().unwrap(),
                    g.r_wtpr_sh.as_mut().unwrap(),
                    &mut dq_norm_kv_g,
                    &mut dk_norm_kv_g,
                    &mut dq1_g,
                    rows,
                    *d_kv,
                    *h_kv,
                    *d_tpr,
                );

                let dq_pre_kv_g = backend::rmsnorm_backward(
                    q_pre_kv, self.kv_qn.as_ref().unwrap(), &dq_norm_kv_g, g.kv_qn.as_mut().unwrap(), rows * *h_kv, *hd_kv, 1e-6,
                );
                let dk_pre_kv_g = backend::rmsnorm_backward(
                    k_pre_kv, self.kv_kn.as_ref().unwrap(), &dk_norm_kv_g, g.kv_kn.as_mut().unwrap(), rows * *h_kv, *hd_kv, 1e-6,
                );
                let (dr1_n, dgv_tpr) = backend::qaks_swiglu_bwd_accum(
                    r1, q1, r1_sh, r1_sh_inv, gv_tpr, None, &dr1_eff_g, &mut dq1_g, None, batch, seq_len, *h_tpr,
                );
                let (dproj_tpr, dgates_tpr) = backend::tpr_prep_bwd(
                    r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, gamma, beta_tpr_raw,
                    &dr1_n, &dr2_g, &dq1_g, &dq2_g, &df_g, &dgam_g, &dbeta_tpr_raw,
                    rows, *h_tpr, 1, 0,
                );

                if backend::is_fast_gemm() {
                    let mut dh = Buf::uninit(rows * d);
                    let mut wg = [
                        (self.kv_qkv.as_ref().unwrap(), g.kv_qkv.as_mut().unwrap(), 3 * *d_kv),
                        (self.kv_beta.as_ref().unwrap(), g.kv_beta.as_mut().unwrap(), *h_kv),
                        (self.kv_gloc.as_ref().unwrap(), g.kv_gloc.as_mut().unwrap(), *h_kv),
                        (self.kv_gglb.as_ref().unwrap(), g.kv_gglb.as_mut().unwrap(), *h_kv),
                        (self.tpr_main.as_ref().unwrap(), g.tpr_main.as_mut().unwrap(), 5 * *d_tpr),
                        (self.tpr_gates.as_ref().unwrap(), g.tpr_gates.as_mut().unwrap(), 2 * *h_tpr),
                        (self.tpr_qaks.as_ref().unwrap(), g.tpr_qaks.as_mut().unwrap(), 2 * *h_tpr),
                        (self.r_wfam.as_ref().unwrap(), g.r_wfam.as_mut().unwrap(), 1),
                    ];
                    let douts = [
                        (&dq_pre_kv_g, *d_kv), (&dk_pre_kv_g, *d_kv), (&dv_kv_g, *d_kv),
                        (&dbeta_kv_routed, *h_kv), (&dgloc, *h_kv), (&dgglb, *h_kv),
                        (&dproj_tpr, 5 * *d_tpr), (&dgates_tpr, 2 * *h_tpr), (&dgv_tpr, 2 * *h_tpr), (&dz_fam, 1),
                    ];
                    let dw_mask = if g.bf16_heavy { (1u32 << 0) | (1u32 << 4) } else { 0u32 };
                    backend::multi_linear_bwd_bf16_ex(&tp.h1, &mut wg, &douts, &mut dh, 0.0, rows, d, dw_mask);
                    dh
                } else {
                    let dqkv_kv_g = backend::qkv_merge(&dq_pre_kv_g, &dk_pre_kv_g, &dv_kv_g, rows, *d_kv);
                    let mut dh1_acc = backend::linear_backward(
                        &dqkv_kv_g, &tp.h1, self.kv_qkv.as_ref().unwrap(), g.kv_qkv.as_mut().unwrap(), rows, d, 3 * *d_kv,
                    );
                    for tmp in [
                        backend::linear_backward(&dbeta_kv_routed, &tp.h1, self.kv_beta.as_ref().unwrap(), g.kv_beta.as_mut().unwrap(), rows, d, *h_kv),
                        backend::linear_backward(&dgloc, &tp.h1, self.kv_gloc.as_ref().unwrap(), g.kv_gloc.as_mut().unwrap(), rows, d, *h_kv),
                        backend::linear_backward(&dgglb, &tp.h1, self.kv_gglb.as_ref().unwrap(), g.kv_gglb.as_mut().unwrap(), rows, d, *h_kv),
                        backend::linear_backward(&dproj_tpr, &tp.h1, self.tpr_main.as_ref().unwrap(), g.tpr_main.as_mut().unwrap(), rows, d, 5 * *d_tpr),
                        backend::linear_backward(&dgates_tpr, &tp.h1, self.tpr_gates.as_ref().unwrap(), g.tpr_gates.as_mut().unwrap(), rows, d, 2 * *h_tpr),
                        backend::linear_backward(&dgv_tpr, &tp.h1, self.tpr_qaks.as_ref().unwrap(), g.tpr_qaks.as_mut().unwrap(), rows, d, 2 * *h_tpr),
                        backend::linear_backward(&dz_fam, &tp.h1, self.r_wfam.as_ref().unwrap(), g.r_wfam.as_mut().unwrap(), rows, d, 1),
                    ] {
                        dh1_acc = backend::axpy(&dh1_acc, &tmp, 1.0);
                    }
                    dh1_acc
                }
            }
        };

        let dx_in_n = backend::rmsnorm_backward(&tp.x_in, &self.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx_mid, &dx_in_n, 1.0)
    }
}

enum TrunkMixerTape {
    Swa {
        q_pre: Buf, k_pre: Buf, v_pre: Buf, q_attn: Buf, k_attn: Buf, o_attn: Buf, lse: Buf,
    },
    MesMoe {
        d_kv: usize, h_kv: usize, hd_kv: usize, d_tpr: usize, h_tpr: usize,
        q_pre_kv: Buf, k_pre_kv: Buf, v_pre_kv: Buf, q_norm_kv: Buf, k_norm_kv: Buf,
        gloc_kv: Buf, gglb_kv: Buf, o_swa_kv: Buf, lse_swa_kv: Buf, o_lm_kv: Buf, lse_lm_kv: Buf,
        mes_tape: MesKvTape, y_kv: Buf,
        r1: Buf, r1_inv: Buf, r2: Buf, r2_inv: Buf, r1_sh: Buf, r1_sh_inv: Buf, gv_tpr: Buf,
        q1: Buf, q1_inv: Buf, q2: Buf, q2_inv: Buf, f: Buf, gamma: Buf, beta_tpr_raw: Buf,
        s_ckpt_tpr: Buf, y_tpr: Buf, probs4: Buf, beta_kv_routed: Buf,
    },
}

struct TrunkBlockTape {
    rows: usize,
    batch: usize,
    seq_len: usize,
    x_in: Buf,
    h1: Buf,
    mixer_tape: TrunkMixerTape,
    y_comb: Buf,
    o_proj: Buf,
    x_mid: Buf,
    h2: Buf,
    u_bf16: Option<Buf>,
    f1: Option<Buf>,
    f_act: Option<Buf>,
    f2: Buf,
}

struct TrunkBlockGrads {
    bf16_heavy: bool,
    norm1: Buf, post_norm1: Buf, norm2: Buf, post_norm2: Buf,
    swa_qkv: Option<Buf>, swa_qn: Option<Buf>, swa_kn: Option<Buf>,
    kv_qkv: Option<Buf>, kv_qn: Option<Buf>, kv_kn: Option<Buf>,
    kv_beta: Option<Buf>, kv_gloc: Option<Buf>, kv_gglb: Option<Buf>,
    tpr_main: Option<Buf>, tpr_gates: Option<Buf>, tpr_qaks: Option<Buf>,
    r_wfam: Option<Buf>, r_bfam: Option<Buf>, r_wkv_sh: Option<Buf>, r_wtpr_sh: Option<Buf>,
    o_w: Buf, ffn_w1: Buf, ffn_w2: Buf,
}

impl TrunkBlockGrads {
    fn new_ex(b: &FlagshipTrunkBlock, bf16_heavy: bool) -> Self {
        let zb = |opt: &Option<Buf>| opt.as_ref().map(|x| Buf::zeros(x.len()));
        let zb_h = |opt: &Option<Buf>| {
            opt.as_ref().map(|x| Buf::zeros(if bf16_heavy { (x.len() + 1) / 2 } else { x.len() }))
        };
        let z_h = |n: usize| Buf::zeros(if bf16_heavy { (n + 1) / 2 } else { n });
        Self {
            bf16_heavy,
            norm1: Buf::zeros(b.norm1.len()),
            post_norm1: Buf::zeros(b.post_norm1.len()),
            norm2: Buf::zeros(b.norm2.len()),
            post_norm2: Buf::zeros(b.post_norm2.len()),
            swa_qkv: zb_h(&b.swa_qkv), swa_qn: zb(&b.swa_qn), swa_kn: zb(&b.swa_kn),
            kv_qkv: zb_h(&b.kv_qkv), kv_qn: zb(&b.kv_qn), kv_kn: zb(&b.kv_kn),
            kv_beta: zb(&b.kv_beta), kv_gloc: zb(&b.kv_gloc), kv_gglb: zb(&b.kv_gglb),
            tpr_main: zb_h(&b.tpr_main), tpr_gates: zb(&b.tpr_gates), tpr_qaks: zb(&b.tpr_qaks),
            r_wfam: zb(&b.r_wfam), r_bfam: zb(&b.r_bfam), r_wkv_sh: zb(&b.r_wkv_sh), r_wtpr_sh: zb(&b.r_wtpr_sh),
            o_w: z_h(b.o_w.len()),
            ffn_w1: z_h(b.ffn_w1.len()),
            ffn_w2: z_h(b.ffn_w2.len()),
        }
    }

    #[cfg(feature = "cuda")]
    fn push_norm_descs(&self, b: &FlagshipTrunkBlock, ptrs: &mut Vec<*const f32>, lens: &mut Vec<i32>) {
        let p_f32 = |buf: &Buf, ptrs: &mut Vec<*const f32>, lens: &mut Vec<i32>| {
            ptrs.push(buf.as_ptr());
            lens.push(buf.len() as i32);
        };
        let p_h = |buf: &Buf, true_n: usize, ptrs: &mut Vec<*const f32>, lens: &mut Vec<i32>| {
            ptrs.push(buf.as_ptr());
            lens.push(if self.bf16_heavy { -(true_n as i32) } else { buf.len() as i32 });
        };
        for x in [&self.norm1, &self.post_norm1, &self.norm2, &self.post_norm2] {
            p_f32(x, ptrs, lens);
        }
        if let (Some(g), Some(w)) = (&self.swa_qkv, &b.swa_qkv) { p_h(g, w.len(), ptrs, lens); }
        for opt in [
            &self.swa_qn, &self.swa_kn, &self.kv_qn, &self.kv_kn,
            &self.kv_beta, &self.kv_gloc, &self.kv_gglb,
            &self.tpr_gates, &self.tpr_qaks,
            &self.r_wfam, &self.r_bfam, &self.r_wkv_sh, &self.r_wtpr_sh,
        ] {
            if let Some(ref x) = opt { p_f32(x, ptrs, lens); }
        }
        if let (Some(g), Some(w)) = (&self.kv_qkv, &b.kv_qkv) { p_h(g, w.len(), ptrs, lens); }
        if let (Some(g), Some(w)) = (&self.tpr_main, &b.tpr_main) { p_h(g, w.len(), ptrs, lens); }
        p_h(&self.o_w, b.o_w.len(), ptrs, lens);
        p_h(&self.ffn_w1, b.ffn_w1.len(), ptrs, lens);
        p_h(&self.ffn_w2, b.ffn_w2.len(), ptrs, lens);
    }

    #[allow(dead_code)]
    fn zero_fill(&mut self) {
        self.norm1.zero_fill(); self.post_norm1.zero_fill();
        self.norm2.zero_fill(); self.post_norm2.zero_fill();
        for opt in [
            &mut self.swa_qkv, &mut self.swa_qn, &mut self.swa_kn,
            &mut self.kv_qkv, &mut self.kv_qn, &mut self.kv_kn,
            &mut self.kv_beta, &mut self.kv_gloc, &mut self.kv_gglb,
            &mut self.tpr_main, &mut self.tpr_gates, &mut self.tpr_qaks,
            &mut self.r_wfam, &mut self.r_bfam, &mut self.r_wkv_sh, &mut self.r_wtpr_sh,
        ] {
            if let Some(ref mut x) = opt { x.zero_fill(); }
        }
        self.o_w.zero_fill(); self.ffn_w1.zero_fill(); self.ffn_w2.zero_fill();
    }

    fn collect<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.extend([&self.norm1, &self.post_norm1, &self.norm2, &self.post_norm2]);
        for opt in [
            &self.swa_qkv, &self.swa_qn, &self.swa_kn,
            &self.kv_qkv, &self.kv_qn, &self.kv_kn,
            &self.kv_beta, &self.kv_gloc, &self.kv_gglb,
            &self.tpr_main, &self.tpr_gates, &self.tpr_qaks,
            &self.r_wfam, &self.r_bfam, &self.r_wkv_sh, &self.r_wtpr_sh,
        ] {
            if let Some(ref x) = opt { out.push(x); }
        }
        out.extend([&self.o_w, &self.ffn_w1, &self.ffn_w2]);
    }

    #[cfg(feature = "cuda")]
    fn collect_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.extend([&mut self.norm1, &mut self.post_norm1, &mut self.norm2, &mut self.post_norm2]);
        for opt in [
            &mut self.swa_qkv, &mut self.swa_qn, &mut self.swa_kn,
            &mut self.kv_qkv, &mut self.kv_qn, &mut self.kv_kn,
            &mut self.kv_beta, &mut self.kv_gloc, &mut self.kv_gglb,
            &mut self.tpr_main, &mut self.tpr_gates, &mut self.tpr_qaks,
            &mut self.r_wfam, &mut self.r_bfam, &mut self.r_wkv_sh, &mut self.r_wtpr_sh,
        ] {
            if let Some(ref mut x) = opt { out.push(x); }
        }
        out.extend([&mut self.o_w, &mut self.ffn_w1, &mut self.ffn_w2]);
    }
}

struct TrunkBlockOpt {
    norm1: Opt1D, post_norm1: Opt1D, norm2: Opt1D, post_norm2: Opt1D,
    swa_qkv: Option<Opt2D>, swa_qn: Option<Opt1D>, swa_kn: Option<Opt1D>,
    kv_qkv: Option<Opt2D>, kv_qn: Option<Opt1D>, kv_kn: Option<Opt1D>,
    kv_beta: Option<Opt2D>, kv_gloc: Option<Opt2D>, kv_gglb: Option<Opt2D>,
    tpr_main: Option<Opt2D>, tpr_gates: Option<Opt2D>, tpr_qaks: Option<Opt2D>,
    r_wfam: Option<Opt1D>, r_bfam: Option<Opt1D>, r_wkv_sh: Option<Opt1D>, r_wtpr_sh: Option<Opt1D>,
    o_w: Opt2D, ffn_w1: Opt2D, ffn_w2: Opt2D,
}

impl TrunkBlockOpt {
    fn new(b: &FlagshipTrunkBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let hd = d / b.n_heads;
        let o_in_d = if b.is_moe { d + d / 2 } else { d };
        if !b.is_moe {
            return Self {
                norm1: Opt1D::new(d), post_norm1: Opt1D::new(d),
                norm2: Opt1D::new(d), post_norm2: Opt1D::new(d),
                swa_qkv: Some(Opt2D::new(3 * d, d, use_nm)),
                swa_qn: Some(Opt1D::new(hd)),
                swa_kn: Some(Opt1D::new(hd)),
                kv_qkv: None, kv_qn: None, kv_kn: None, kv_beta: None, kv_gloc: None, kv_gglb: None,
                tpr_main: None, tpr_gates: None, tpr_qaks: None,
                r_wfam: None, r_bfam: None, r_wkv_sh: None, r_wtpr_sh: None,
                o_w: Opt2D::new(d, o_in_d, use_nm),
                ffn_w1: Opt2D::new(b.ffn_d, d, use_nm),
                ffn_w2: Opt2D::new(d, b.ffn_d, use_nm),
            };
        }
        let d_kv = d;
        let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
        let h_kv = d_kv / hd_kv;
        let d_tpr = d / 2;
        let h_tpr = d_tpr / 16;
        Self {
            norm1: Opt1D::new(d), post_norm1: Opt1D::new(d),
            norm2: Opt1D::new(d), post_norm2: Opt1D::new(d),
            swa_qkv: None, swa_qn: None, swa_kn: None,
            kv_qkv: Some(Opt2D::new(3 * d_kv, d, use_nm)),
            kv_qn: Some(Opt1D::new(hd_kv)),
            kv_kn: Some(Opt1D::new(hd_kv)),
            kv_beta: Some(Opt2D::new(h_kv, d, false)),
            kv_gloc: Some(Opt2D::new(h_kv, d, false)),
            kv_gglb: Some(Opt2D::new(h_kv, d, false)),
            tpr_main: Some(Opt2D::new(5 * d_tpr, d, use_nm)),
            tpr_gates: Some(Opt2D::new(2 * h_tpr, d, false)),
            tpr_qaks: Some(Opt2D::new(2 * h_tpr, d, false)),
            r_wfam: Some(Opt1D::new(d)),
            r_bfam: Some(Opt1D::new(1)),
            r_wkv_sh: Some(Opt1D::new(d_kv / 2)),
            r_wtpr_sh: Some(Opt1D::new(d_tpr / 2)),
            o_w: Opt2D::new(d, o_in_d, use_nm),
            ffn_w1: Opt2D::new(b.ffn_d, d, use_nm),
            ffn_w2: Opt2D::new(d, b.ffn_d, use_nm),
        }
    }

    #[allow(dead_code)]
    fn step_non_batched(&mut self, b: &mut FlagshipTrunkBlock, g: &TrunkBlockGrads, lr: f32, wd: f32, s: usize, eff: f32, skip_batched_nm: bool) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        self.post_norm1.step(&mut b.post_norm1, &g.post_norm1, lr, 0.0, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        self.post_norm2.step(&mut b.post_norm2, &g.post_norm2, lr, 0.0, s, eff);

        if !b.is_moe {
            if !skip_batched_nm {
                self.swa_qkv.as_mut().unwrap().step(b.swa_qkv.as_mut().unwrap(), g.swa_qkv.as_ref().unwrap(), lr, wd, s, eff);
                self.o_w.step(&mut b.o_w, &g.o_w, lr, wd, s, eff);
            }
            self.swa_qn.as_mut().unwrap().step(b.swa_qn.as_mut().unwrap(), g.swa_qn.as_ref().unwrap(), lr, 0.0, s, eff);
            self.swa_kn.as_mut().unwrap().step(b.swa_kn.as_mut().unwrap(), g.swa_kn.as_ref().unwrap(), lr, 0.0, s, eff);
        } else {
            if !skip_batched_nm {
                self.kv_qkv.as_mut().unwrap().step(b.kv_qkv.as_mut().unwrap(), g.kv_qkv.as_ref().unwrap(), lr, wd, s, eff);
                self.tpr_main.as_mut().unwrap().step(b.tpr_main.as_mut().unwrap(), g.tpr_main.as_ref().unwrap(), lr, wd, s, eff);
                self.o_w.step(&mut b.o_w, &g.o_w, lr, wd, s, eff);
            }
            self.kv_qn.as_mut().unwrap().step(b.kv_qn.as_mut().unwrap(), g.kv_qn.as_ref().unwrap(), lr, 0.0, s, eff);
            self.kv_kn.as_mut().unwrap().step(b.kv_kn.as_mut().unwrap(), g.kv_kn.as_ref().unwrap(), lr, 0.0, s, eff);
            self.kv_beta.as_mut().unwrap().step(b.kv_beta.as_mut().unwrap(), g.kv_beta.as_ref().unwrap(), lr, wd, s, eff);
            self.kv_gloc.as_mut().unwrap().step(b.kv_gloc.as_mut().unwrap(), g.kv_gloc.as_ref().unwrap(), lr, wd, s, eff);
            self.kv_gglb.as_mut().unwrap().step(b.kv_gglb.as_mut().unwrap(), g.kv_gglb.as_ref().unwrap(), lr, wd, s, eff);
            self.tpr_gates.as_mut().unwrap().step(b.tpr_gates.as_mut().unwrap(), g.tpr_gates.as_ref().unwrap(), lr, wd, s, eff);
            self.tpr_qaks.as_mut().unwrap().step(b.tpr_qaks.as_mut().unwrap(), g.tpr_qaks.as_ref().unwrap(), lr, wd, s, eff);
            self.r_wfam.as_mut().unwrap().step(b.r_wfam.as_mut().unwrap(), g.r_wfam.as_ref().unwrap(), lr * 4.0, 0.0, s, eff);
            self.r_bfam.as_mut().unwrap().step(b.r_bfam.as_mut().unwrap(), g.r_bfam.as_ref().unwrap(), lr * 4.0, 0.0, s, eff);
            self.r_wkv_sh.as_mut().unwrap().step(b.r_wkv_sh.as_mut().unwrap(), g.r_wkv_sh.as_ref().unwrap(), lr * 2.0, 0.0, s, eff);
            self.r_wtpr_sh.as_mut().unwrap().step(b.r_wtpr_sh.as_mut().unwrap(), g.r_wtpr_sh.as_ref().unwrap(), lr * 2.0, 0.0, s, eff);
        }

        if !skip_batched_nm {
            self.ffn_w1.step(&mut b.ffn_w1, &g.ffn_w1, lr, wd, s, eff);
            self.ffn_w2.step(&mut b.ffn_w2, &g.ffn_w2, lr, wd, s, eff);
        }
    }
}

// =============================================================================
// 6. Inference-Clean `FlagshipModel` + `.galois` (`GALFLAG1`) Checkpoint Save/Load
// =============================================================================

pub struct Stage1Route {
    pub m1_step: usize,
    pub n_active: Vec<usize>,
    pub sel_idx: Vec<i32>,
    pub p_sel: Vec<f32>,
    pub ev_s_bits: Vec<f32>,
    pub chunk_of_tok: Vec<i32>,
    pub chunk_pos: Vec<usize>,
    pub pool_dst: Vec<i32>,
    pub seq_offs: Vec<i32>,
    pub span_h0: Vec<i32>,
    pub span_h1: Vec<i32>,
    pub fired_mask: Vec<bool>,
    pub uncapped_rate: f32,
}

pub struct Stage2Route {
    pub m2_step: usize,
    pub n_active2: Vec<usize>,
    pub sel2_idx: Vec<i32>,
    pub p2_sel: Vec<f32>,
    pub chunk2_of_c1: Vec<i32>,
    pub chunk2_pos: Vec<usize>,
    pub pool2_dst: Vec<i32>,
    pub seq2_offs: Vec<i32>,
    pub span2_h0: Vec<i32>,
    pub span2_h1: Vec<i32>,
    pub fired2_mask: Vec<bool>,
    pub s2_bits_trace: Vec<f32>,
    pub dcos_trace: Vec<f32>,
    pub uncapped_rate2: f32,
}

pub struct FlagshipModel {
    pub cfg: FlagshipConfig,
    pub tok_emb: Buf,
    pub engram_tables: Vec<Buf>,
    pub enc_block: LocalBlock,
    pub aux_norm: Buf,
    pub w_aux: Buf,
    pub w_route1: Buf,
    pub mlp1: TollMlp,
    pub span_tables: Vec<Buf>,
    pub w_span_proj: Buf,
    pub span_gate: Buf,
    pub pool_norm: Buf,
    pub pool_scale: Buf,
    pub w_up: Buf,
    // Stage-1 Asymmetric Mid-Scale Word/Phrase Bridge (`Some` / non-empty iff `cfg.d_mid > 0`)
    pub mid_enc_blocks: Vec<FlagshipTrunkBlock>,
    pub route2_norm: Option<Buf>,
    pub w_route2: Option<Buf>,
    pub mlp2: Option<TollMlp>,
    pub span2_tables: Vec<Buf>,
    pub w_span2_proj: Option<Buf>,
    pub span2_gate: Option<Buf>,
    pub pool2_norm: Option<Buf>,
    pub pool2_scale: Option<Buf>,
    pub w_up2: Option<Buf>,
    // Stage-2 Deep Core O(1) MES-MoE Trunk (or Stage-1 Trunk when `cfg.d_mid == 0`)
    pub trunk_blocks: Vec<FlagshipTrunkBlock>,
    // Stage-2 -> Stage-1 Super-Chunk 4-Slot Dechunking & Thick Mid-Decoder (`Some` / non-empty iff `cfg.d_mid > 0`)
    pub w_down2: Option<Buf>,
    pub coarse_scale2: Option<Buf>,
    pub chunk2_pos_emb: Option<Buf>,
    pub mid_dec_blocks: Vec<FlagshipTrunkBlock>,
    // Stage-1 -> Stage-0 Sub-Chunk 4-Slot Dechunking & Raw Byte Decoder
    pub w_down: Buf,
    pub coarse_scale: Buf,
    pub chunk_pos_emb: Buf,
    pub dec_blocks: Vec<LocalBlock>,
    pub out_engram_proj: Buf,
    pub out_engram_gate: Buf,
    pub norm_f: Buf,
    pub lm_head: Buf,
}

impl FlagshipModel {
    pub fn new(cfg: FlagshipConfig, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let dl = cfg.d_local;
        let ds1 = cfg.d_stage1();
        let dt = cfg.d_trunk;
        let eg_in = 4 * cfg.engram_hd;
        let span_in = 2 * cfg.span_hd;
        let n_trunk = cfg.layer_is_moe.len();
        let n_mid_tot = cfg.mid_enc_is_moe.len() + cfg.mid_dec_is_moe.len();

        let tok_emb = rng.normal_buf(IN_VOCAB * dl, 0.02);
        let engram_tables: Vec<Buf> = (0..4)
            .map(|_| rng.normal_buf(cfg.engram_slots * cfg.engram_hd, 0.02))
            .collect();
        let enc_block = LocalBlock::new(dl, cfg.local_heads, cfg.enc_swa, eg_in, &mut rng);
        let aux_norm = Buf::from_slice(&vec![1.0; dl]);
        let w_aux = rng.normal_buf(256 * dl, 0.02);
        let w_route1 = rng.normal_buf(4 * dl, (1.0 / dl as f32).sqrt() * 0.25);
        let mlp1 = TollMlp::new(&mut rng);

        let span_tables: Vec<Buf> = (0..2)
            .map(|_| rng.normal_buf(cfg.span_slots * cfg.span_hd, 0.02))
            .collect();
        let w_span_proj = rng.normal_buf(ds1 * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.50; ds1]);
        let pool_norm = Buf::from_slice(&vec![1.0; dl]);
        let pool_scale = Buf::from_slice(&vec![0.50; dl]);
        let w_up = rng.normal_buf(ds1 * dl, (1.0 / dl as f32).sqrt() * 0.5);

        let (
            mid_enc_blocks,
            route2_norm,
            w_route2,
            mlp2,
            span2_tables,
            w_span2_proj,
            span2_gate,
            pool2_norm,
            pool2_scale,
            w_up2,
        ) = if cfg.is_multiscale() {
            let dm = cfg.d_mid;
            let ckv_m = cfg.mid_chunk_kv.max(16);
            let menc: Vec<FlagshipTrunkBlock> = cfg
                .mid_enc_is_moe
                .iter()
                .map(|&is_moe| {
                    FlagshipTrunkBlock::new(
                        is_moe, dm, cfg.mid_heads, n_mid_tot.max(1), cfg.mid_ffn_d,
                        cfg.mid_swa_win, ckv_m, cfg.cap_kv, cfg.tau_kv, &mut rng,
                    )
                })
                .collect();
            let r2n = Some(Buf::from_slice(&vec![1.0; dm]));
            let wr2 = Some(rng.normal_buf(8 * dm, (1.0 / dm as f32).sqrt() * 0.25));
            let m2 = Some(TollMlp::new(&mut rng));
            let s2t: Vec<Buf> = (0..2)
                .map(|_| rng.normal_buf(cfg.span_slots * cfg.span_hd, 0.02))
                .collect();
            let ws2 = Some(rng.normal_buf(dt * span_in, (1.0 / span_in as f32).sqrt() * 0.5));
            let sg2 = Some(Buf::from_slice(&vec![0.50; dt]));
            let p2n = Some(Buf::from_slice(&vec![1.0; dm]));
            let p2s = Some(Buf::from_slice(&vec![0.50; dm]));
            let wu2 = Some(rng.normal_buf(dt * dm, (1.0 / dm as f32).sqrt() * 0.5));
            (menc, r2n, wr2, m2, s2t, ws2, sg2, p2n, p2s, wu2)
        } else {
            (Vec::new(), None, None, None, Vec::new(), None, None, None, None, None)
        };

        let trunk_blocks: Vec<FlagshipTrunkBlock> = cfg
            .layer_is_moe
            .iter()
            .map(|&is_moe| {
                FlagshipTrunkBlock::new(
                    is_moe, dt, cfg.trunk_heads, n_trunk, cfg.ffn_d,
                    cfg.swa_trunk_win, cfg.chunk_kv, cfg.cap_kv, cfg.tau_kv, &mut rng,
                )
            })
            .collect();

        let (w_down2, coarse_scale2, chunk2_pos_emb, mid_dec_blocks) = if cfg.is_multiscale() {
            let dm = cfg.d_mid;
            let ks2 = cfg.dechunk2_slots.max(1);
            let ckv_m = cfg.mid_chunk_kv.max(16);
            let wd2 = Some(rng.normal_buf(ks2 * dm * dt, (1.0 / dt as f32).sqrt() * 0.5));
            let cs2 = Some(Buf::from_slice(&vec![0.50; dm]));
            let cp2 = Some(rng.normal_buf(MAX_S2_CHUNK * dm, 0.02));
            let mdec: Vec<FlagshipTrunkBlock> = cfg
                .mid_dec_is_moe
                .iter()
                .map(|&is_moe| {
                    FlagshipTrunkBlock::new(
                        is_moe, dm, cfg.mid_heads, n_mid_tot.max(1), cfg.mid_ffn_d,
                        cfg.mid_swa_win, ckv_m, cfg.cap_kv, cfg.tau_kv, &mut rng,
                    )
                })
                .collect();
            (wd2, cs2, cp2, mdec)
        } else {
            (None, None, None, Vec::new())
        };

        let w_down = rng.normal_buf(cfg.dechunk_slots * dl * ds1, (1.0 / ds1 as f32).sqrt() * 0.5);
        let coarse_scale = Buf::from_slice(&vec![0.50; dl]);
        let chunk_pos_emb = rng.normal_buf(MAX_S1_CHUNK * dl, 0.02);
        let dec_blocks: Vec<LocalBlock> = (0..cfg.n_dec)
            .map(|_| LocalBlock::new(dl, cfg.local_heads, cfg.dec_swa, eg_in, &mut rng))
            .collect();
        let out_engram_proj = rng.normal_buf(dl * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5);
        let out_engram_gate = Buf::from_slice(&vec![0.50; dl]);
        let norm_f = Buf::from_slice(&vec![1.0; dl]);
        let lm_head = rng.normal_buf(VOCAB_PAD * dl, 0.02);

        Self {
            cfg,
            tok_emb,
            engram_tables,
            enc_block,
            aux_norm,
            w_aux,
            w_route1,
            mlp1,
            span_tables,
            w_span_proj,
            span_gate,
            pool_norm,
            pool_scale,
            w_up,
            mid_enc_blocks,
            route2_norm,
            w_route2,
            mlp2,
            span2_tables,
            w_span2_proj,
            span2_gate,
            pool2_norm,
            pool2_scale,
            w_up2,
            trunk_blocks,
            w_down2,
            coarse_scale2,
            chunk2_pos_emb,
            mid_dec_blocks,
            w_down,
            coarse_scale,
            chunk_pos_emb,
            dec_blocks,
            out_engram_proj,
            out_engram_gate,
            norm_f,
            lm_head,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut ws = Vec::new();
        self.collect_weights(&mut ws);
        let n_mlp = if self.cfg.use_toll {
            TollMlp::num_params() * if self.cfg.is_multiscale() { 2 } else { 1 }
        } else {
            0
        };
        ws.into_iter().map(|b| b.len()).sum::<usize>() + n_mlp
    }

    pub fn trunk_params(&self) -> usize {
        self.trunk_blocks.iter().map(|b| b.num_params()).sum()
    }

    pub fn mid_params(&self) -> usize {
        self.mid_enc_blocks.iter().chain(self.mid_dec_blocks.iter()).map(|b| b.num_params()).sum()
    }

    /// Zero-retraining post-hoc elastic MES-KV bank capacity expansion across all MoE Mid & Core Trunk layers!
    pub fn set_elastic_kv_cap(&mut self, new_cap: usize) {
        self.cfg.cap_kv = new_cap;
        for b in self.mid_enc_blocks.iter_mut().chain(self.trunk_blocks.iter_mut()).chain(self.mid_dec_blocks.iter_mut()) {
            if b.is_moe {
                b.cap_kv = new_cap;
            }
        }
    }

    pub fn avg_expert_gates(&self) -> [f32; 4] {
        let mut sum = [0.0f32; 4];
        let mut cnt = 0usize;
        for b in self.mid_enc_blocks.iter().chain(self.trunk_blocks.iter()).chain(self.mid_dec_blocks.iter()) {
            if b.is_moe {
                let g = b.last_gates.get();
                for i in 0..4 { sum[i] += g[i]; }
                cnt += 1;
            }
        }
        if cnt == 0 {
            return [0.25; 4];
        }
        let inv = 1.0 / (cnt as f32);
        [sum[0] * inv, sum[1] * inv, sum[2] * inv, sum[3] * inv]
    }

    fn collect_weights<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.tok_emb);
        for t in &self.engram_tables { out.push(t); }
        self.enc_block.collect_weights(out);
        out.extend([&self.aux_norm, &self.w_aux, &self.w_route1]);
        for t in &self.span_tables { out.push(t); }
        out.extend([&self.w_span_proj, &self.span_gate, &self.pool_norm, &self.pool_scale, &self.w_up]);
        for mb in &self.mid_enc_blocks { mb.collect_weights(out); }
        for opt in [&self.route2_norm, &self.w_route2] {
            if let Some(ref b) = opt { out.push(b); }
        }
        for t in &self.span2_tables { out.push(t); }
        for opt in [&self.w_span2_proj, &self.span2_gate, &self.pool2_norm, &self.pool2_scale, &self.w_up2] {
            if let Some(ref b) = opt { out.push(b); }
        }
        for tb in &self.trunk_blocks { tb.collect_weights(out); }
        for opt in [&self.w_down2, &self.coarse_scale2, &self.chunk2_pos_emb] {
            if let Some(ref b) = opt { out.push(b); }
        }
        for mb in &self.mid_dec_blocks { mb.collect_weights(out); }
        out.extend([&self.w_down, &self.coarse_scale, &self.chunk_pos_emb]);
        for db in &self.dec_blocks { db.collect_weights(out); }
        out.extend([&self.out_engram_proj, &self.out_engram_gate, &self.norm_f, &self.lm_head]);
    }

    fn collect_weights_mut<'a>(&'a mut self, out: &mut Vec<&'a mut Buf>) {
        out.push(&mut self.tok_emb);
        for t in &mut self.engram_tables { out.push(t); }
        self.enc_block.collect_weights_mut(out);
        out.extend([&mut self.aux_norm, &mut self.w_aux, &mut self.w_route1]);
        for t in &mut self.span_tables { out.push(t); }
        out.extend([&mut self.w_span_proj, &mut self.span_gate, &mut self.pool_norm, &mut self.pool_scale, &mut self.w_up]);
        for mb in &mut self.mid_enc_blocks { mb.collect_weights_mut(out); }
        for opt in [&mut self.route2_norm, &mut self.w_route2] {
            if let Some(ref mut b) = opt { out.push(b); }
        }
        for t in &mut self.span2_tables { out.push(t); }
        for opt in [&mut self.w_span2_proj, &mut self.span2_gate, &mut self.pool2_norm, &mut self.pool2_scale, &mut self.w_up2] {
            if let Some(ref mut b) = opt { out.push(b); }
        }
        for tb in &mut self.trunk_blocks { tb.collect_weights_mut(out); }
        for opt in [&mut self.w_down2, &mut self.coarse_scale2, &mut self.chunk2_pos_emb] {
            if let Some(ref mut b) = opt { out.push(b); }
        }
        for mb in &mut self.mid_dec_blocks { mb.collect_weights_mut(out); }
        out.extend([&mut self.w_down, &mut self.coarse_scale, &mut self.chunk_pos_emb]);
        for db in &mut self.dec_blocks { db.collect_weights_mut(out); }
        out.extend([&mut self.out_engram_proj, &mut self.out_engram_gate, &mut self.norm_f, &mut self.lm_head]);
    }

    pub fn save_weights<P: AsRef<Path>>(&self, path: P, step: usize, val_bpb: f64) -> io::Result<()> {
        let path = path.as_ref();
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        let is_v2 = self.cfg.is_multiscale();
        let ver = if is_v2 { CKPT_VERSION_V2 } else { CKPT_VERSION };
        let tmp_path = path.with_extension("galois.tmp");
        {
            let file = File::create(&tmp_path)?;
            let mut f = BufWriter::with_capacity(8 * 1024 * 1024, file);
            f.write_all(CKPT_MAGIC)?;
            f.write_all(&ver.to_le_bytes())?;
            f.write_all(&(step as u64).to_le_bytes())?;
            f.write_all(&val_bpb.to_le_bytes())?;

            let tn = self.cfg.tier_name.as_bytes();
            f.write_all(&(tn.len() as u32).to_le_bytes())?;
            f.write_all(tn)?;

            for &u in &[
                self.cfg.d_local, self.cfg.local_heads, self.cfg.enc_swa, self.cfg.dec_swa,
                self.cfg.n_dec, self.cfg.dechunk_slots, self.cfg.engram_slots, self.cfg.engram_hd,
                self.cfg.span_slots, self.cfg.span_hd, self.cfg.d_trunk, self.cfg.trunk_heads,
                self.cfg.ffn_d, self.cfg.swa_trunk_win, self.cfg.chunk_kv, self.cfg.cap_kv,
                self.cfg.layer_is_moe.len(),
            ] {
                f.write_all(&(u as u32).to_le_bytes())?;
            }
            f.write_all(&self.cfg.tau_kv.to_le_bytes())?;
            f.write_all(&self.cfg.h1_bits.to_le_bytes())?;
            f.write_all(&self.cfg.toll_bits.to_le_bytes())?;
            f.write_all(&[if self.cfg.use_toll { 1u8 } else { 0u8 }])?;
            for &m in &self.cfg.layer_is_moe {
                f.write_all(&[if m { 1u8 } else { 0u8 }])?;
            }

            if is_v2 {
                for &u in &[
                    self.cfg.d_mid, self.cfg.mid_heads, self.cfg.mid_ffn_d, self.cfg.mid_swa_win,
                    self.cfg.mid_chunk_kv, self.cfg.dechunk2_slots,
                    self.cfg.mid_enc_is_moe.len(), self.cfg.mid_dec_is_moe.len(),
                ] {
                    f.write_all(&(u as u32).to_le_bytes())?;
                }
                f.write_all(&self.cfg.h2_bits.to_le_bytes())?;
                f.write_all(&self.cfg.toll2_bits.to_le_bytes())?;
                for &m in &self.cfg.mid_enc_is_moe {
                    f.write_all(&[if m { 1u8 } else { 0u8 }])?;
                }
                for &m in &self.cfg.mid_dec_is_moe {
                    f.write_all(&[if m { 1u8 } else { 0u8 }])?;
                }
            }

            // TollMlp weights + running MoE router balance biases
            for &v in &self.mlp1.w1 { f.write_all(&v.to_le_bytes())?; }
            for &v in &self.mlp1.b1 { f.write_all(&v.to_le_bytes())?; }
            for &v in &self.mlp1.w2 { f.write_all(&v.to_le_bytes())?; }
            f.write_all(&self.mlp1.b2.to_le_bytes())?;

            if is_v2 {
                let m2 = self.mlp2.as_ref().unwrap();
                for &v in &m2.w1 { f.write_all(&v.to_le_bytes())?; }
                for &v in &m2.b1 { f.write_all(&v.to_le_bytes())?; }
                for &v in &m2.w2 { f.write_all(&v.to_le_bytes())?; }
                f.write_all(&m2.b2.to_le_bytes())?;
            }

            for tb in self.mid_enc_blocks.iter().chain(self.trunk_blocks.iter()).chain(self.mid_dec_blocks.iter()) {
                f.write_all(&tb.bal_fam.get().to_le_bytes())?;
                f.write_all(&tb.bal_kv.get().to_le_bytes())?;
                f.write_all(&tb.bal_tpr.get().to_le_bytes())?;
            }

            let mut ws = Vec::new();
            self.collect_weights(&mut ws);
            f.write_all(&(ws.len() as u32).to_le_bytes())?;
            for t in ws {
                let host = t.to_vec();
                f.write_all(&(host.len() as u64).to_le_bytes())?;
                let raw: &[u8] = unsafe {
                    std::slice::from_raw_parts(host.as_ptr() as *const u8, host.len() * 4)
                };
                f.write_all(raw)?;
            }
            f.flush()?;
        }
        fs::rename(&tmp_path, path)?;
        Ok(())
    }

    pub fn load_weights<P: AsRef<Path>>(path: P) -> io::Result<(Self, usize, f64)> {
        let file = File::open(path)?;
        let mut f = BufReader::with_capacity(8 * 1024 * 1024, file);
        let mut magic = [0u8; 8];
        f.read_exact(&mut magic)?;
        if &magic != CKPT_MAGIC {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Invalid GALFLAG1 checkpoint magic"));
        }

        let rd_u32 = |r: &mut BufReader<File>| -> io::Result<u32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(u32::from_le_bytes(b))
        };
        let rd_u64 = |r: &mut BufReader<File>| -> io::Result<u64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(u64::from_le_bytes(b))
        };
        let rd_f32 = |r: &mut BufReader<File>| -> io::Result<f32> {
            let mut b = [0u8; 4];
            r.read_exact(&mut b)?;
            Ok(f32::from_le_bytes(b))
        };
        let rd_f64 = |r: &mut BufReader<File>| -> io::Result<f64> {
            let mut b = [0u8; 8];
            r.read_exact(&mut b)?;
            Ok(f64::from_le_bytes(b))
        };

        let ver = rd_u32(&mut f)?;
        if ver != CKPT_VERSION && ver != CKPT_VERSION_V2 {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Unsupported GALFLAG1 version"));
        }
        let step = rd_u64(&mut f)? as usize;
        let val_bpb = rd_f64(&mut f)?;

        let tn_len = rd_u32(&mut f)? as usize;
        let mut tn_buf = vec![0u8; tn_len];
        f.read_exact(&mut tn_buf)?;
        let tier_name = String::from_utf8_lossy(&tn_buf).into_owned();

        let d_local = rd_u32(&mut f)? as usize;
        let local_heads = rd_u32(&mut f)? as usize;
        let enc_swa = rd_u32(&mut f)? as usize;
        let dec_swa = rd_u32(&mut f)? as usize;
        let n_dec = rd_u32(&mut f)? as usize;
        let dechunk_slots = rd_u32(&mut f)? as usize;
        let engram_slots = rd_u32(&mut f)? as usize;
        let engram_hd = rd_u32(&mut f)? as usize;
        let span_slots = rd_u32(&mut f)? as usize;
        let span_hd = rd_u32(&mut f)? as usize;
        let d_trunk = rd_u32(&mut f)? as usize;
        let trunk_heads = rd_u32(&mut f)? as usize;
        let ffn_d = rd_u32(&mut f)? as usize;
        let swa_trunk_win = rd_u32(&mut f)? as usize;
        let chunk_kv = rd_u32(&mut f)? as usize;
        let cap_kv = rd_u32(&mut f)? as usize;
        let n_trunk = rd_u32(&mut f)? as usize;
        let tau_kv = rd_f32(&mut f)?;
        let h1_bits = rd_f32(&mut f)?;
        let toll_bits = rd_f32(&mut f)?;
        let mut b1 = [0u8; 1];
        f.read_exact(&mut b1)?;
        let use_toll = b1[0] != 0;
        let mut layer_is_moe = Vec::with_capacity(n_trunk);
        for _ in 0..n_trunk {
            f.read_exact(&mut b1)?;
            layer_is_moe.push(b1[0] != 0);
        }

        let (
            d_mid, mid_heads, mid_ffn_d, mid_swa_win, mid_chunk_kv, dechunk2_slots,
            mid_enc_is_moe, mid_dec_is_moe, h2_bits, toll2_bits,
        ) = if ver == CKPT_VERSION_V2 {
            let dm = rd_u32(&mut f)? as usize;
            let mh = rd_u32(&mut f)? as usize;
            let mf = rd_u32(&mut f)? as usize;
            let msw = rd_u32(&mut f)? as usize;
            let mck = rd_u32(&mut f)? as usize;
            let d2s = rd_u32(&mut f)? as usize;
            let n_me = rd_u32(&mut f)? as usize;
            let n_md = rd_u32(&mut f)? as usize;
            let h2b = rd_f32(&mut f)?;
            let t2b = rd_f32(&mut f)?;
            let mut me_moe = Vec::with_capacity(n_me);
            for _ in 0..n_me {
                f.read_exact(&mut b1)?;
                me_moe.push(b1[0] != 0);
            }
            let mut md_moe = Vec::with_capacity(n_md);
            for _ in 0..n_md {
                f.read_exact(&mut b1)?;
                md_moe.push(b1[0] != 0);
            }
            (dm, mh, mf, msw, mck, d2s, me_moe, md_moe, h2b, t2b)
        } else {
            (0, 0, 0, 0, 0, 0, Vec::new(), Vec::new(), 0.0, 0.0)
        };

        let cfg = FlagshipConfig {
            tier_name, d_local, local_heads, enc_swa, dec_swa, n_dec, dechunk_slots,
            engram_slots, engram_hd, span_slots, span_hd,
            d_mid, mid_heads, mid_ffn_d, mid_swa_win, mid_chunk_kv, dechunk2_slots,
            mid_enc_is_moe, mid_dec_is_moe, h2_bits, toll2_bits,
            d_trunk, trunk_heads, ffn_d, swa_trunk_win, chunk_kv, cap_kv, tau_kv, layer_is_moe,
            h1_bits, toll_bits, use_toll,
        };

        let mut model = Self::new(cfg, 42);
        for v in &mut model.mlp1.w1 { *v = rd_f32(&mut f)?; }
        for v in &mut model.mlp1.b1 { *v = rd_f32(&mut f)?; }
        for v in &mut model.mlp1.w2 { *v = rd_f32(&mut f)?; }
        model.mlp1.b2 = rd_f32(&mut f)?;

        if ver == CKPT_VERSION_V2 {
            let m2 = model.mlp2.as_mut().unwrap();
            for v in &mut m2.w1 { *v = rd_f32(&mut f)?; }
            for v in &mut m2.b1 { *v = rd_f32(&mut f)?; }
            for v in &mut m2.w2 { *v = rd_f32(&mut f)?; }
            m2.b2 = rd_f32(&mut f)?;
        }

        for tb in model.mid_enc_blocks.iter().chain(model.trunk_blocks.iter()).chain(model.mid_dec_blocks.iter()) {
            tb.bal_fam.set(rd_f32(&mut f)?);
            tb.bal_kv.set(rd_f32(&mut f)?);
            tb.bal_tpr.set(rd_f32(&mut f)?);
        }

        let cnt = rd_u32(&mut f)? as usize;
        let mut ws = Vec::new();
        model.collect_weights_mut(&mut ws);
        if cnt != ws.len() {
            return Err(io::Error::new(io::ErrorKind::InvalidData, "Tensor count mismatch in GALFLAG1"));
        }
        for t in ws.iter_mut() {
            let len = rd_u64(&mut f)? as usize;
            if len != t.len() {
                return Err(io::Error::new(io::ErrorKind::InvalidData, "Tensor shape mismatch in GALFLAG1"));
            }
            let mut floats = vec![0.0f32; len];
            let raw: &mut [u8] = unsafe {
                std::slice::from_raw_parts_mut(floats.as_mut_ptr() as *mut u8, len * 4)
            };
            f.read_exact(raw)?;
            **t = Buf::from_slice(&floats);
        }
        Ok((model, step, val_bpb))
    }

    pub fn sync_and_update_moe_balances(&self) {
        #[cfg(feature = "cuda")]
        {
            let total_layers = self.mid_enc_blocks.len() + self.trunk_blocks.len() + self.mid_dec_blocks.len();
            let (means, cnts) = backend::moe4_gates_sync_read(total_layers);
            for (l, tb) in self.mid_enc_blocks.iter().chain(self.trunk_blocks.iter()).chain(self.mid_dec_blocks.iter()).enumerate() {
                if l < cnts.len() && tb.is_moe && cnts[l] > 0 {
                    tb.apply_moe_balance_means(means[l]);
                }
            }
        }
    }

    fn fwd_local(b: &LocalBlock, eraw: &Buf, x: &Buf, batch: usize, seq_len: usize, keep_tape: bool) -> (Buf, Option<LocalTape>) {
        let rows = batch * seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let c4 = backend::canon4_fwd_batched(&h1, &b.canon_w, batch, seq_len, d);
        let (q_raw, k_raw, v, ks_logit, g_swa) = if backend::is_fast_gemm() {
            let (mut qr, mut kr, mut vb, mut ks, mut gs) = (
                Buf::uninit(rows * d),
                Buf::uninit(rows * d),
                Buf::uninit(rows * d),
                Buf::uninit(rows * nh),
                Buf::uninit(rows * nh),
            );
            backend::multi_linear_fwd_bf16(
                &h1,
                &[(&b.qkv_w, 3 * d), (&b.ks_w, nh), (&b.gate_w, nh)],
                &mut [(&mut qr, d), (&mut kr, d), (&mut vb, d), (&mut ks, nh), (&mut gs, nh)],
                rows,
                d,
            );
            (qr, kr, vb, ks, gs)
        } else {
            let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
            let (qr, kr, vb) = backend::qkv_split(&qkv, rows, d);
            let ks = backend::linear(&h1, &b.ks_w, rows, d, nh);
            let gs = backend::linear(&h1, &b.gate_w, rows, d, nh);
            (qr, kr, vb, ks, gs)
        };
        let q_n = backend::rmsnorm(&q_raw, &b.q_norm, rows * nh, hd, 1e-6);
        let k_n = backend::rmsnorm(&k_raw, &b.k_norm, rows * nh, hd, 1e-6);
        let k_ks = backend::mes_key_shift_fwd(&k_n, &q_n, &ks_logit, batch, seq_len, nh, hd);
        let mut q_rope = clone_buf(&q_n);
        let mut k_rope = clone_buf(&k_ks);
        backend::rope_qk_inplace_batched(&mut q_rope, &mut k_rope, batch, seq_len, nh, hd, 0, 10000.0);
        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rope, &k_rope, &v, batch, seq_len, nh, hd, Some(b.swa_window));
        let attn_comb = backend::head_gate_fwd(&o_swa, &g_swa, rows, nh, hd);
        let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
        let (x1, h2) = backend::flagship_add3_rmsnorm(x, &attn_out, &c4, &b.norm2, rows, d, 1e-6);

        let (x_plus_ffn, ffn_u, ffn_a, ffn_bf16) =
            if backend::is_fast_gemm() && (rows * d * 2 * d) >= 4_000_000 && (rows * 2 * d) % 2 == 0 {
                let mut x_pf = clone_buf(&x1);
                let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut x_pf, rows, d, 2 * d);
                (x_pf, if keep_tape { u_bf } else { Buf::uninit(0) }, None, true)
            } else {
                let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
                let a = backend::relu2(&u);
                let out = backend::linear(&a, &b.w2, rows, 2 * d, d);
                (backend::axpy(&x1, &out, 1.0), if keep_tape { u } else { Buf::uninit(0) }, if keep_tape { Some(a) } else { None }, false)
            };
        let e_proj = backend::linear(eraw, &b.engram_proj, rows, b.eg_in, d);
        let x_out = backend::ctx_gate_add_fwd(&x_plus_ffn, &h2, &e_proj, &b.engram_gate, rows, d);

        let tape = if keep_tape {
            Some(LocalTape {
                x_in: clone_buf(x), h1, q_raw, k_raw, v, q_n, k_n, ks_logit, k_ks,
                q_rope, k_rope, o_swa, lse_swa, g_swa, attn_comb, x1, h2,
                ffn_u, ffn_a, ffn_bf16, e_proj, batch, seq_len,
            })
        } else {
            None
        };
        (x_out, tape)
    }

    fn bwd_local(b: &LocalBlock, eraw: &Buf, t: &LocalTape, dout: &Buf, g: &mut LocalGrads, d_eraw: &mut Buf) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let (dh2_eg, de_proj) = backend::ctx_gate_bwd(&t.h2, &t.e_proj, &b.engram_gate, dout, &mut g.engram_gate, rows, d);
        backend::linear_backward_accum(&de_proj, eraw, &b.engram_proj, d_eraw, &mut g.engram_proj, rows, b.eg_in, d, 1.0);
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

        let mut dh1 = backend::canon4_bwd_batched(&t.h1, &b.canon_w, &dx1, &mut g.canon_w, t.batch, t.seq_len, d);
        let d_comb = backend::linear_backward(&dx1, &t.attn_comb, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
        let (do_swa, dg_swa) = backend::head_gate_bwd(&t.o_swa, &t.g_swa, &d_comb, rows, nh, hd);
        let (mut dq_rope, mut dk_rope, dv) = backend::online_sdpa_backward_batched(
            &t.q_rope, &t.k_rope, &t.v, &t.o_swa, &do_swa, &t.lse_swa,
            t.batch, t.seq_len, nh, hd, Some(b.swa_window),
        );
        backend::rope_qk_backward_inplace_batched(&mut dq_rope, &mut dk_rope, t.batch, t.seq_len, nh, hd, 0, 10000.0);
        let mut dq_n = dq_rope;
        let mut dk_n = Buf::zeros(rows * d);
        let dks_logit = backend::mes_key_shift_bwd(
            &t.k_n, &t.q_n, &t.ks_logit, &dk_rope, &mut dk_n, &mut dq_n, t.batch, t.seq_len, nh, hd,
        );
        let dq_raw = backend::rmsnorm_backward(&t.q_raw, &b.q_norm, &dq_n, &mut g.q_norm, rows * nh, hd, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&t.k_raw, &b.k_norm, &dk_n, &mut g.k_norm, rows * nh, hd, 1e-6);
        if backend::is_fast_gemm() {
            backend::multi_linear_bwd_bf16(
                &t.h1,
                &mut [
                    (&b.qkv_w, &mut g.qkv_w, 3 * d),
                    (&b.ks_w, &mut g.ks_w, nh),
                    (&b.gate_w, &mut g.gate_w, nh),
                ],
                &[(&dq_raw, d), (&dk_raw, d), (&dv, d), (&dks_logit, nh), (&dg_swa, nh)],
                &mut dh1,
                1.0,
                rows,
                d,
            );
        } else {
            let dh1_g = backend::linear_backward(&dg_swa, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, nh);
            let dh1_ks = backend::linear_backward(&dks_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, nh);
            let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv, rows, d);
            let dh1_qkv = backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
            dh1 = backend::axpy(&dh1, &dh1_qkv, 1.0);
            dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
            dh1 = backend::axpy(&dh1, &dh1_ks, 1.0);
        }

        let dx_norm = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    pub fn run_router1(
        &self,
        tokens: &[usize],
        surp1_cpu: &[f32],
        r1_proj4: Option<&[f32]>,
        batch: usize,
        seq_len: usize,
    ) -> Stage1Route {
        let rows = batch * seq_len;
        let mut fired_mask = vec![false; rows];
        struct FireEv { t: usize, p: f32, start_t: usize, s_bits: f32 }
        let mut batch_events: Vec<Vec<FireEv>> = Vec::with_capacity(batch);
        let mut uncapped_fires = 0usize;
        let h1_bits = self.cfg.h1_bits;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let mut evs = Vec::with_capacity(seq_len / 2);
            let mut accum = 0.0f32;
            let mut raw_chunk_bits = 0.0f32;
            let mut run_len = 0usize;
            let mut chunk_start = 0usize;
            let mut s_ema4 = 3.0f32;
            let mut dfa_state = 0u8;

            for t in 0..seq_len {
                let row = row_base + t;
                run_len += 1;
                dfa_state = UTF8_DFA_257.step_stream(dfa_state, tokens[row]);
                let char_ready = dfa_state == 0;

                let s_bits_cur = if t == 0 { 0.0 } else { surp1_cpu[row] / LN2_F32 };
                raw_chunk_bits += s_bits_cur;
                if t > 0 { s_ema4 = 0.75 * s_ema4 + 0.25 * s_bits_cur; }

                let (want_fire, p_t) = if !self.cfg.use_toll {
                    let s_b = if t == 0 { h1_bits } else { s_bits_cur };
                    accum += s_b;
                    let p = 1.0 / (1.0 + (-(accum - h1_bits) / 0.8).exp());
                    let fire = (t == 0) || (char_ready && accum >= h1_bits)
                        || (char_ready && run_len >= MAX_S1_CHUNK - 3)
                        || (run_len >= MAX_S1_CHUNK);
                    (fire, p)
                } else if t == 0 {
                    (true, 1.0)
                } else {
                    let p4 = &r1_proj4.unwrap()[row * 4..row * 4 + 4];
                    let (_, _, u_t) = self.mlp1.eval(p4, s_bits_cur, s_ema4, (run_len as f32) * 0.0625);
                    accum += u_t * s_bits_cur;
                    let p = 1.0 / (1.0 + (-(accum - h1_bits) / 0.6).exp());
                    let fire = (char_ready && accum >= h1_bits)
                        || (char_ready && run_len >= MAX_S1_CHUNK - 3)
                        || (run_len >= MAX_S1_CHUNK);
                    (fire, p)
                };

                if want_fire {
                    uncapped_fires += 1;
                    fired_mask[row] = true;
                    evs.push(FireEv {
                        t,
                        p: if evs.is_empty() { 1.0 } else { p_t.clamp(0.05, 0.995) },
                        start_t: chunk_start,
                        s_bits: if evs.is_empty() { 0.0 } else { raw_chunk_bits },
                    });
                    chunk_start = if t == 0 { 0 } else { (t + 1).min(seq_len - 1) };
                    accum = 0.0;
                    raw_chunk_bits = 0.0;
                    run_len = 0;
                }
            }
            batch_events.push(evs);
        }

        let align = if self.cfg.is_multiscale() {
            self.cfg.mid_chunk_kv.max(16)
        } else {
            self.cfg.chunk_kv.max(16)
        };
        let max_seq_aligned = (((seq_len + align - 1) / align) * align).max(align);
        let max_f = batch_events.iter().map(|e| e.len()).max().unwrap_or(1);
        let m1_step = (((max_f + align - 1) / align) * align).clamp(align, max_seq_aligned);

        let total_m1 = batch * m1_step;
        let mut n_active = Vec::with_capacity(batch);
        let mut sel_idx = vec![0i32; total_m1];
        let mut p_sel = vec![0.0f32; total_m1];
        let mut ev_s_bits = vec![0.0f32; total_m1];
        let mut chunk_of_tok = vec![0i32; rows];
        let mut chunk_pos = vec![0usize; rows];
        let mut pool_dst = vec![total_m1 as i32; rows];
        let mut seq_offs = Vec::with_capacity(batch + 1);
        let mut span_h0 = vec![0i32; total_m1];
        let mut span_h1 = vec![0i32; total_m1];

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let slot_base = bi * m1_step;
            seq_offs.push(slot_base as i32);
            let evs = &batch_events[bi];
            let n_act = evs.len().min(m1_step);
            n_active.push(n_act);

            for m in 0..n_act {
                let ev = &evs[m];
                let slot = slot_base + m;
                let row = row_base + ev.t;
                sel_idx[slot] = row as i32;
                p_sel[slot] = ev.p;
                ev_s_bits[slot] = ev.s_bits;
                if m > 0 {
                    for r_prev in (row_base + ev.start_t)..row {
                        pool_dst[r_prev] = slot as i32;
                    }
                }
                let (sh0, sh1) = hash_span_2head(&tokens[row_base + ev.start_t..=row], self.cfg.span_slots);
                span_h0[slot] = sh0;
                span_h1[slot] = sh1;

                let next_t = if m + 1 < n_act { evs[m + 1].t } else { seq_len };
                for tt in ev.t..next_t {
                    chunk_of_tok[row_base + tt] = slot as i32;
                    chunk_pos[row_base + tt] = (tt - ev.t).min(MAX_S1_CHUNK - 1);
                }
            }
            let last_tok = (row_base + seq_len - 1) as i32;
            for pad in n_act..m1_step {
                sel_idx[slot_base + pad] = last_tok;
                p_sel[slot_base + pad] = 0.0;
                ev_s_bits[slot_base + pad] = 0.0;
            }
        }
        seq_offs.push(total_m1 as i32);

        Stage1Route {
            m1_step,
            n_active,
            sel_idx,
            p_sel,
            ev_s_bits,
            chunk_of_tok,
            chunk_pos,
            pool_dst,
            seq_offs,
            span_h0,
            span_h1,
            fired_mask,
            uncapped_rate: (uncapped_fires as f32) / (rows.max(1) as f32),
        }
    }

    #[inline]
    pub fn eval_router2_step(
        &self,
        m1_idx: usize,
        ev_bits: f32,
        p8_opt: Option<&[f32]>,
        prev_z4: &mut [f32; 4],
        accum2: &mut f32,
        run_len2: &mut usize,
        s2_ema4: &mut f32,
    ) -> (bool, f32, f32, f32) {
        *run_len2 += 1;
        let h2_bits = self.cfg.h2_bits;
        if !self.cfg.use_toll {
            let s_b = if m1_idx == 0 { h2_bits } else { ev_bits };
            *accum2 += s_b;
            let p = 1.0 / (1.0 + (-(*accum2 - h2_bits) / 0.8).exp());
            let fire = (m1_idx == 0) || (*accum2 >= h2_bits) || (*run_len2 >= MAX_S2_RUN);
            return (fire, p, if m1_idx == 0 { 0.0 } else { ev_bits }, 0.0);
        }
        let p8 = p8_opt.unwrap();
        let n2 = p8[4] * p8[4] + p8[5] * p8[5] + p8[6] * p8[6] + p8[7] * p8[7] + 1e-12;
        let inv = 1.0 / n2.sqrt();
        let z4 = [p8[4] * inv, p8[5] * inv, p8[6] * inv, p8[7] * inv];
        if m1_idx == 0 {
            *prev_z4 = z4;
            return (true, 1.0, 0.0, 0.0);
        }
        let cos_m = (z4[0] * prev_z4[0] + z4[1] * prev_z4[1] + z4[2] * prev_z4[2] + z4[3] * prev_z4[3]).clamp(-1.0, 1.0);
        *prev_z4 = z4;
        let d_cos = 1.0 - cos_m;
        let ev_rel = (ev_bits / self.cfg.h1_bits.max(1.0)).clamp(0.25, 2.5);
        let s2_bits_cur = 1.25 * d_cos + 1.0 * ev_rel;
        *s2_ema4 = 0.75 * (*s2_ema4) + 0.25 * s2_bits_cur;
        let (_, _, u2) = self.mlp2.as_ref().unwrap().eval(&p8[..4], s2_bits_cur, *s2_ema4, (*run_len2 as f32) * 0.125);
        *accum2 += u2 * s2_bits_cur;
        let p = 1.0 / (1.0 + (-(*accum2 - h2_bits) / 0.6).exp());
        let fire = (*accum2 >= h2_bits) || (*run_len2 >= MAX_S2_RUN);
        (fire, p, s2_bits_cur, d_cos)
    }

    pub fn run_router2(
        &self,
        route1: &Stage1Route,
        r2_proj8: Option<&[f32]>,
        batch: usize,
    ) -> Stage2Route {
        let m1_step = route1.m1_step;
        let total_m1 = batch * m1_step;
        let mut fired2_mask = vec![false; total_m1];
        let mut s2_bits_trace = vec![0.0f32; total_m1];
        let mut dcos_trace = vec![0.0f32; total_m1];
        struct FireEv2 { m: usize, p: f32, start_m: usize }
        let mut batch_events2: Vec<Vec<FireEv2>> = Vec::with_capacity(batch);
        let mut uncapped_fires2 = 0usize;
        let mut tot_act1 = 0usize;

        for bi in 0..batch {
            let m1_base = bi * m1_step;
            let n_act1 = route1.n_active[bi].max(1);
            tot_act1 += n_act1;
            let mut evs2 = Vec::with_capacity(n_act1 / 2 + 2);
            let mut prev_z4 = [0.0f32; 4];
            let mut accum2 = 0.0f32;
            let mut run_len2 = 0usize;
            let mut s2_ema4 = 2.0f32;
            let mut chunk2_start = 0usize;

            for m in 0..n_act1 {
                let slot1 = m1_base + m;
                let p8_opt = r2_proj8.map(|p| &p[slot1 * 8..slot1 * 8 + 8]);
                let (want_fire2, p2_t, s2_b, dc) = self.eval_router2_step(
                    m,
                    route1.ev_s_bits[slot1],
                    p8_opt,
                    &mut prev_z4,
                    &mut accum2,
                    &mut run_len2,
                    &mut s2_ema4,
                );
                s2_bits_trace[slot1] = s2_b;
                dcos_trace[slot1] = dc;
                if want_fire2 {
                    uncapped_fires2 += 1;
                    fired2_mask[slot1] = true;
                    evs2.push(FireEv2 {
                        m,
                        p: if evs2.is_empty() { 1.0 } else { p2_t.clamp(0.05, 0.995) },
                        start_m: chunk2_start,
                    });
                    chunk2_start = if m == 0 { 0 } else { (m + 1).min(n_act1.saturating_sub(1)) };
                    accum2 = 0.0;
                    run_len2 = 0;
                }
            }
            batch_events2.push(evs2);
        }

        let align2 = self.cfg.chunk_kv.max(16);
        let max_m1_aligned = (((m1_step + align2 - 1) / align2) * align2).max(align2);
        let max_f2 = batch_events2.iter().map(|e| e.len()).max().unwrap_or(1);
        let m2_step = (((max_f2 + align2 - 1) / align2) * align2).clamp(align2, max_m1_aligned);

        let total_m2 = batch * m2_step;
        let mut n_active2 = Vec::with_capacity(batch);
        let mut sel2_idx = vec![0i32; total_m2];
        let mut p2_sel = vec![0.0f32; total_m2];
        let mut chunk2_of_c1 = vec![0i32; total_m1];
        let mut chunk2_pos = vec![0usize; total_m1];
        let mut pool2_dst = vec![total_m2 as i32; total_m1];
        let mut seq2_offs = Vec::with_capacity(batch + 1);
        let mut span2_h0 = vec![0i32; total_m2];
        let mut span2_h1 = vec![0i32; total_m2];
        let mut pair_scratch = Vec::with_capacity(MAX_S2_CHUNK + 2);

        for bi in 0..batch {
            let m1_base = bi * m1_step;
            let slot2_base = bi * m2_step;
            seq2_offs.push(slot2_base as i32);
            let n_act1 = route1.n_active[bi].max(1);
            let evs2 = &batch_events2[bi];
            let n_act2 = evs2.len().min(m2_step);
            n_active2.push(n_act2);

            for m2 in 0..n_act2 {
                let ev2 = &evs2[m2];
                let slot2 = slot2_base + m2;
                let row_m1 = m1_base + ev2.m;
                sel2_idx[slot2] = row_m1 as i32;
                p2_sel[slot2] = ev2.p;
                if m2 > 0 {
                    for r_prev in (m1_base + ev2.start_m)..row_m1 {
                        pool2_dst[r_prev] = slot2 as i32;
                    }
                }
                pair_scratch.clear();
                for k in (m1_base + ev2.start_m)..=row_m1 {
                    pair_scratch.push((route1.span_h0[k], route1.span_h1[k]));
                }
                let (sh2_0, sh2_1) = hash_super_span_2head(&pair_scratch, self.cfg.span_slots);
                span2_h0[slot2] = sh2_0;
                span2_h1[slot2] = sh2_1;

                let next_m = if m2 + 1 < n_act2 { evs2[m2 + 1].m } else { n_act1 };
                for mm in ev2.m..next_m {
                    chunk2_of_c1[m1_base + mm] = slot2 as i32;
                    chunk2_pos[m1_base + mm] = (mm - ev2.m).min(MAX_S2_CHUNK - 1);
                }
            }
            let last_s2 = (slot2_base + n_act2.saturating_sub(1)) as i32;
            for mm in n_act1..m1_step {
                chunk2_of_c1[m1_base + mm] = last_s2;
                chunk2_pos[m1_base + mm] = 0;
            }
            let last_m1 = (m1_base + n_act1.saturating_sub(1)) as i32;
            for pad2 in n_act2..m2_step {
                sel2_idx[slot2_base + pad2] = last_m1;
                p2_sel[slot2_base + pad2] = 0.0;
            }
        }
        seq2_offs.push(total_m2 as i32);

        Stage2Route {
            m2_step,
            n_active2,
            sel2_idx,
            p2_sel,
            chunk2_of_c1,
            chunk2_pos,
            pool2_dst,
            seq2_offs,
            span2_h0,
            span2_h1,
            fired2_mask,
            s2_bits_trace,
            dcos_trace,
            uncapped_rate2: (uncapped_fires2 as f32) / (tot_act1.max(1) as f32),
        }
    }

    #[inline]
    fn subslot_indices(&self, route1: &Stage1Route) -> Vec<i32> {
        let ks = self.cfg.dechunk_slots;
        if ks <= 1 {
            return route1.chunk_of_tok.clone();
        }
        let ks_i = ks as i32;
        route1
            .chunk_of_tok
            .iter()
            .zip(route1.chunk_pos.iter())
            .map(|(&c, &p)| c * ks_i + (p.min(ks - 1) as i32))
            .collect()
    }

    #[inline]
    fn subslot2_indices(&self, route2: &Stage2Route) -> Vec<i32> {
        let ks2 = self.cfg.dechunk2_slots.max(1);
        if ks2 <= 1 {
            return route2.chunk2_of_c1.clone();
        }
        let ks_i = ks2 as i32;
        route2
            .chunk2_of_c1
            .iter()
            .zip(route2.chunk2_pos.iter())
            .map(|(&c, &p)| c * ks_i + (p.min(ks2 - 1) as i32))
            .collect()
    }

    /// Parallel forward evaluation returning `[batch * seq_len, VOCAB_PAD]` logits and Stage1Route.
    pub fn forward_logits(&self, tokens: &[usize], batch: usize, seq_len: usize) -> (Buf, Stage1Route) {
        let rows = batch * seq_len;
        let dl = self.cfg.d_local;
        let ds1 = self.cfg.d_stage1();
        let dt = self.cfg.d_trunk;
        let eg_in = 4 * self.cfg.engram_hd;

        let x0 = backend::embed_lookup(&self.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, batch, seq_len, self.cfg.engram_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.cfg.engram_hd);
        let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, batch, seq_len, false);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, rows, dl, 256);
        let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, batch, seq_len);
        let r1_proj4 = if self.cfg.use_toll {
            Some(backend::linear(&h_aux, &self.w_route1, rows, dl, 4).to_vec())
        } else {
            None
        };

        let route1 = self.run_router1(tokens, &surp1_cpu, r1_proj4.as_deref(), batch, seq_len);
        let m1_step = route1.m1_step;
        let total_m1 = batch * m1_step;

        let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
        let mut c1_pool_sum = Buf::zeros((total_m1 + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
        let c1_pool_norm = backend::rmsnorm(&c1_pool_sum, &self.pool_norm, total_m1, dl, 1e-6);
        let c1_byte = backend::vec_scale_add_fwd(&c1_bnd, &c1_pool_norm, &self.pool_scale, total_m1, dl);
        let c1_up = backend::linear(&c1_byte, &self.w_up, total_m1, dl, ds1);

        let s0 = backend::gather_rows(&self.span_tables[0], &route1.span_h0, self.cfg.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route1.span_h1, self.cfg.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.cfg.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, total_m1, 2 * self.cfg.span_hd, ds1);
        let c1_in = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &self.span_gate, total_m1, ds1);

        let c1_out = if !self.cfg.is_multiscale() {
            let mut c_cur = c1_in;
            for tb in &self.trunk_blocks {
                let (nx, _) = tb.forward(&c_cur, batch, m1_step, false, None);
                c_cur = nx;
            }
            c_cur
        } else {
            let dm = self.cfg.d_mid;
            let ks2 = self.cfg.dechunk2_slots.max(1);
            let mut c1_enc = c1_in;
            for mb in &self.mid_enc_blocks {
                let (nx, _) = mb.forward(&c1_enc, batch, m1_step, false, None);
                c1_enc = nx;
            }
            let r2_proj8 = if self.cfg.use_toll {
                let h_r2 = backend::rmsnorm(&c1_enc, self.route2_norm.as_ref().unwrap(), total_m1, dm, 1e-6);
                Some(backend::linear(&h_r2, self.w_route2.as_ref().unwrap(), total_m1, dm, 8).to_vec())
            } else {
                None
            };
            let route2 = self.run_router2(&route1, r2_proj8.as_deref(), batch);
            let m2_step = route2.m2_step;
            let total_m2 = batch * m2_step;

            let c2_bnd = backend::gather_rows(&c1_enc, &route2.sel2_idx, dm);
            let mut c2_pool_sum = Buf::zeros((total_m2 + 1) * dm);
            backend::scatter_add_rows(&c1_enc, &route2.pool2_dst, &mut c2_pool_sum, dm);
            let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, self.pool2_norm.as_ref().unwrap(), total_m2, dm, 1e-6);
            let c2_mid = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, self.pool2_scale.as_ref().unwrap(), total_m2, dm);
            let c2_up = backend::linear(&c2_mid, self.w_up2.as_ref().unwrap(), total_m2, dm, dt);

            let sp2_0 = backend::gather_rows(&self.span2_tables[0], &route2.span2_h0, self.cfg.span_hd);
            let sp2_1 = backend::gather_rows(&self.span2_tables[1], &route2.span2_h1, self.cfg.span_hd);
            let sp2_raw = backend::concat_halves(&sp2_0, &sp2_1, total_m2, self.cfg.span_hd);
            let sp2_proj = backend::linear(&sp2_raw, self.w_span2_proj.as_ref().unwrap(), total_m2, 2 * self.cfg.span_hd, dt);
            let mut c2_cur = backend::ctx_gate_add_fwd(&c2_up, &c2_up, &sp2_proj, self.span2_gate.as_ref().unwrap(), total_m2, dt);

            for tb in &self.trunk_blocks {
                let (nx, _) = tb.forward(&c2_cur, batch, m2_step, false, None);
                c2_cur = nx;
            }

            let p2_buf = Buf::from_slice(&route2.p2_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_cur, &p2_buf, &route2.seq2_offs, batch, dt);
            let c2_bar_dm = backend::linear(&c2_bar, self.w_down2.as_ref().unwrap(), total_m2, dt, ks2 * dm);
            let subslot2_idx = self.subslot2_indices(&route2);
            let c2_full = backend::gather_rows(&c2_bar_dm, &subslot2_idx, dm);

            let c1_dec0 = backend::vec_scale_add_fwd(&c1_enc, &c2_full, self.coarse_scale2.as_ref().unwrap(), total_m1, dm);
            let pos2_emb = backend::embed_lookup(self.chunk2_pos_emb.as_ref().unwrap(), &route2.chunk2_pos, dm);
            let mut c1_dec = backend::axpy(&c1_dec0, &pos2_emb, 1.0);
            for mb in &self.mid_dec_blocks {
                let (nx, _) = mb.forward(&c1_dec, batch, m1_step, false, None);
                c1_dec = nx;
            }
            c1_dec
        };

        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, batch, ds1);
        let c1_bar_dl = backend::linear(&c1_bar, &self.w_down, total_m1, ds1, self.cfg.dechunk_slots * dl);
        let subslot_idx = self.subslot_indices(&route1);
        let c1_full = backend::gather_rows(&c1_bar_dl, &subslot_idx, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route1.chunk_pos, dl);
        let mut x_dec = backend::axpy(&x_dec0, &pos_emb, 1.0);
        for db in &self.dec_blocks {
            let (nx, _) = Self::fwd_local(db, &eraw, &x_dec, batch, seq_len, false);
            x_dec = nx;
        }

        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, eg_in, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, rows, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);
        let logits = backend::linear(&h_f, &self.lm_head, rows, dl, VOCAB_PAD);
        (logits, route1)
    }
}

// =============================================================================
// 7. Trainer (`FlagshipTrainer`) with Bit-Exact Layer-Wise Activation Checkpointing
// =============================================================================

#[cfg(feature = "cuda")]
struct NorMuonBatchGroup {
    rows: usize,
    cols: usize,
    lr: f32,
    wd: f32,
    g_is_bf16: bool,
    m_is_bf16: bool,
    p_ptrs: Vec<*mut f32>,
    g_ptrs: Vec<*const f32>,
    m_ptrs: Vec<*mut f32>,
    v_ptrs: Vec<*mut f32>,
}

#[cfg(feature = "cuda")]
#[derive(Default)]
struct FlagshipOptScratch {
    zero_ptrs: Vec<*mut f32>,
    zero_lens: Vec<i32>,
    main_g_ptrs: Vec<*const f32>,
    main_g_lens: Vec<i32>,
    aux_g_ptrs: Vec<*const f32>,
    aux_g_lens: Vec<i32>,
    adam_descs: Vec<backend::CudaAdamWDesc>,
    nm_groups: Vec<NorMuonBatchGroup>,
}

#[cfg(feature = "cuda")]
impl FlagshipOptScratch {
    #[inline]
    fn clear_step(&mut self) {
        self.main_g_ptrs.clear();
        self.main_g_lens.clear();
        self.aux_g_ptrs.clear();
        self.aux_g_lens.clear();
        self.adam_descs.clear();
        for grp in &mut self.nm_groups {
            grp.p_ptrs.clear();
            grp.g_ptrs.clear();
            grp.m_ptrs.clear();
            grp.v_ptrs.clear();
        }
    }

    #[inline]
    fn push_1d(&mut self, o: &mut Opt1D, p: &mut Buf, g: &Buf, lr: f32, wd: f32, mode: i32) {
        self.adam_descs.push(backend::CudaAdamWDesc::new(p, g, &mut o.m, &mut o.v, lr, wd, mode));
    }

    #[inline]
    fn push_2d(&mut self, o: &mut Opt2D, p: &mut Buf, g: &Buf, lr: f32, wd: f32, mode: i32) {
        self.push_2d_ex(o, p, g, lr, wd, mode, false);
    }

    #[inline]
    fn push_2d_ex(&mut self, o: &mut Opt2D, p: &mut Buf, g: &Buf, lr: f32, wd: f32, mode: i32, g_is_bf16: bool) {
        if o.use_normuon && mode == 0 {
            let nm_lr = lr * 6.0;
            let lr_bits = nm_lr.to_bits();
            let wd_bits = wd.to_bits();
            let m_bf16 = o.m_is_bf16;
            if let Some(grp) = self.nm_groups.iter_mut().find(|x| {
                x.rows == o.rows && x.cols == o.cols && x.lr.to_bits() == lr_bits && x.wd.to_bits() == wd_bits
                    && x.g_is_bf16 == g_is_bf16 && x.m_is_bf16 == m_bf16
            }) {
                grp.p_ptrs.push(p.as_mut_ptr());
                grp.g_ptrs.push(g.as_ptr());
                grp.m_ptrs.push(o.m.as_mut_ptr());
                grp.v_ptrs.push(o.v.as_mut_ptr());
            } else {
                self.nm_groups.push(NorMuonBatchGroup {
                    rows: o.rows,
                    cols: o.cols,
                    lr: nm_lr,
                    wd,
                    g_is_bf16,
                    m_is_bf16: m_bf16,
                    p_ptrs: vec![p.as_mut_ptr()],
                    g_ptrs: vec![g.as_ptr()],
                    m_ptrs: vec![o.m.as_mut_ptr()],
                    v_ptrs: vec![o.v.as_mut_ptr()],
                });
            }
        } else {
            self.adam_descs.push(backend::CudaAdamWDesc::new(p, g, &mut o.m, &mut o.v, lr, wd, mode));
        }
    }

    fn push_local(&mut self, o: &mut LocalOpt, b: &mut LocalBlock, g: &LocalGrads, lr: f32, wd: f32) {
        self.push_local_ex(o, b, g, lr, lr, wd);
    }

    fn push_local_ex(&mut self, o: &mut LocalOpt, b: &mut LocalBlock, g: &LocalGrads, lr: f32, ffn_lr: f32, wd: f32) {
        let swa_lr = (lr * 2.0).max(ffn_lr);
        self.push_1d(&mut o.norm1, &mut b.norm1, &g.norm1, lr, 0.0, 0);
        self.push_2d(&mut o.qkv_w, &mut b.qkv_w, &g.qkv_w, swa_lr, wd, 0);
        self.push_1d(&mut o.q_norm, &mut b.q_norm, &g.q_norm, lr, 0.0, 0);
        self.push_1d(&mut o.k_norm, &mut b.k_norm, &g.k_norm, lr, 0.0, 0);
        self.push_2d(&mut o.ks_w, &mut b.ks_w, &g.ks_w, swa_lr, wd, 0);
        self.push_2d(&mut o.gate_w, &mut b.gate_w, &g.gate_w, swa_lr, wd, 0);
        self.push_2d(&mut o.out_proj_w, &mut b.out_proj_w, &g.out_proj_w, swa_lr, wd, 0);
        self.push_1d(&mut o.canon_w, &mut b.canon_w, &g.canon_w, lr * 2.0, 0.0, 0);
        self.push_1d(&mut o.norm2, &mut b.norm2, &g.norm2, lr, 0.0, 0);
        self.push_2d(&mut o.w1, &mut b.w1, &g.w1, ffn_lr, wd, 0);
        self.push_2d(&mut o.w2, &mut b.w2, &g.w2, ffn_lr, wd, 0);
        self.push_2d(&mut o.engram_proj, &mut b.engram_proj, &g.engram_proj, ffn_lr, wd, 0);
        self.push_1d(&mut o.engram_gate, &mut b.engram_gate, &g.engram_gate, lr, 0.0, 0);
    }

    fn push_trunk(&mut self, o: &mut TrunkBlockOpt, b: &mut FlagshipTrunkBlock, g: &TrunkBlockGrads, lr: f32, wd: f32) {
        let gh = g.bf16_heavy;
        self.push_1d(&mut o.norm1, &mut b.norm1, &g.norm1, lr, 0.0, 0);
        self.push_1d(&mut o.post_norm1, &mut b.post_norm1, &g.post_norm1, lr, 0.0, 0);
        self.push_1d(&mut o.norm2, &mut b.norm2, &g.norm2, lr, 0.0, 0);
        self.push_1d(&mut o.post_norm2, &mut b.post_norm2, &g.post_norm2, lr, 0.0, 0);
        if !b.is_moe {
            self.push_2d_ex(o.swa_qkv.as_mut().unwrap(), b.swa_qkv.as_mut().unwrap(), g.swa_qkv.as_ref().unwrap(), lr, wd, 0, gh);
            self.push_2d_ex(&mut o.o_w, &mut b.o_w, &g.o_w, lr, wd, 0, gh);
            self.push_1d(o.swa_qn.as_mut().unwrap(), b.swa_qn.as_mut().unwrap(), g.swa_qn.as_ref().unwrap(), lr, 0.0, 0);
            self.push_1d(o.swa_kn.as_mut().unwrap(), b.swa_kn.as_mut().unwrap(), g.swa_kn.as_ref().unwrap(), lr, 0.0, 0);
        } else {
            self.push_2d_ex(o.kv_qkv.as_mut().unwrap(), b.kv_qkv.as_mut().unwrap(), g.kv_qkv.as_ref().unwrap(), lr, wd, 0, gh);
            self.push_2d_ex(o.tpr_main.as_mut().unwrap(), b.tpr_main.as_mut().unwrap(), g.tpr_main.as_ref().unwrap(), lr, wd, 0, gh);
            self.push_2d_ex(&mut o.o_w, &mut b.o_w, &g.o_w, lr, wd, 0, gh);
            self.push_1d(o.kv_qn.as_mut().unwrap(), b.kv_qn.as_mut().unwrap(), g.kv_qn.as_ref().unwrap(), lr, 0.0, 0);
            self.push_1d(o.kv_kn.as_mut().unwrap(), b.kv_kn.as_mut().unwrap(), g.kv_kn.as_ref().unwrap(), lr, 0.0, 0);
            self.push_2d(o.kv_beta.as_mut().unwrap(), b.kv_beta.as_mut().unwrap(), g.kv_beta.as_ref().unwrap(), lr, wd, 0);
            self.push_2d(o.kv_gloc.as_mut().unwrap(), b.kv_gloc.as_mut().unwrap(), g.kv_gloc.as_ref().unwrap(), lr, wd, 0);
            self.push_2d(o.kv_gglb.as_mut().unwrap(), b.kv_gglb.as_mut().unwrap(), g.kv_gglb.as_ref().unwrap(), lr, wd, 0);
            self.push_2d(o.tpr_gates.as_mut().unwrap(), b.tpr_gates.as_mut().unwrap(), g.tpr_gates.as_ref().unwrap(), lr, wd, 0);
            self.push_2d(o.tpr_qaks.as_mut().unwrap(), b.tpr_qaks.as_mut().unwrap(), g.tpr_qaks.as_ref().unwrap(), lr, wd, 0);
            self.push_1d(o.r_wfam.as_mut().unwrap(), b.r_wfam.as_mut().unwrap(), g.r_wfam.as_ref().unwrap(), lr * 4.0, 0.0, 0);
            self.push_1d(o.r_bfam.as_mut().unwrap(), b.r_bfam.as_mut().unwrap(), g.r_bfam.as_ref().unwrap(), lr * 4.0, 0.0, 0);
            self.push_1d(o.r_wkv_sh.as_mut().unwrap(), b.r_wkv_sh.as_mut().unwrap(), g.r_wkv_sh.as_ref().unwrap(), lr * 2.0, 0.0, 0);
            self.push_1d(o.r_wtpr_sh.as_mut().unwrap(), b.r_wtpr_sh.as_mut().unwrap(), g.r_wtpr_sh.as_ref().unwrap(), lr * 2.0, 0.0, 0);
        }
        self.push_2d_ex(&mut o.ffn_w1, &mut b.ffn_w1, &g.ffn_w1, lr, wd, 0, gh);
        self.push_2d_ex(&mut o.ffn_w2, &mut b.ffn_w2, &g.ffn_w2, lr, wd, 0, gh);
    }
}

struct MultiScaleStage2Ctx {
    dm: usize,
    ks2: usize,
    m2_step: usize,
    total_m2: usize,
    route2: Stage2Route,
    h_r2_opt: Option<Buf>,
    r2_proj8_opt: Option<Vec<f32>>,
    c1_enc: Buf,
    c2_pool_sum: Buf,
    c2_pool_norm: Buf,
    c2_mid: Buf,
    c2_up: Buf,
    sp2_raw: Buf,
    sp2_proj: Buf,
    c2_out: Buf,
    p2_buf: Buf,
    c2_bar: Buf,
    subslot2_idx: Vec<i32>,
    c2_full: Buf,
    mid_enc_ckpt: Vec<(Buf, [f32; 3])>,
    mid_enc_tapes: Vec<TrunkBlockTape>,
    trunk_ckpt: Vec<(Buf, [f32; 3])>,
    trunk_tapes: Vec<TrunkBlockTape>,
    mid_dec_ckpt: Vec<(Buf, [f32; 3])>,
    mid_dec_tapes: Vec<TrunkBlockTape>,
}

pub struct FlagshipTrainer {
    pub model: FlagshipModel,
    pub grad_ckpt: bool,
    pub decouple_aux_opt: bool,
    pub toll_warmup_frac: f32,
    pub last_c1_bytes: f32,
    pub last_m1_step: usize,
    pub last_c2_bytes: f32,
    pub last_m2_step: usize,
    pub last_core_tokens: usize,
    pub rc_muon: bool,
    pub ref_step_bytes: usize,
    pub last_step_bytes: usize,
    pub tau_data_cum: f64,
    pub last_rc_telem: (f32, f32, f32),
    last_did_route1_sup: bool,
    last_did_route2_sup: bool,
    bf16_heavy_g: bool,
    pub step: usize,
    d_mlp1_state: Buf,
    d_mlp2_state: Option<Buf>,
    mlp_gpu_dirty: bool,

    g_emb: Buf,
    g_engram_tables: Vec<Buf>,
    g_enc: LocalGrads,
    g_aux_norm: Buf,
    g_w_aux: Buf,
    g_w_route1: Buf,
    g_span_tables: Vec<Buf>,
    g_w_span_proj: Buf,
    g_span_gate: Buf,
    g_pool_norm: Buf,
    g_pool_scale: Buf,
    g_w_up: Buf,
    // Optional Stage-1 Mid & Stage-2 Bridge gradients (`Some` / non-empty iff `cfg.d_mid > 0`)
    g_mid_enc: Vec<TrunkBlockGrads>,
    g_route2_norm: Option<Buf>,
    g_w_route2: Option<Buf>,
    g_span2_tables: Vec<Buf>,
    g_w_span2_proj: Option<Buf>,
    g_span2_gate: Option<Buf>,
    g_pool2_norm: Option<Buf>,
    g_pool2_scale: Option<Buf>,
    g_w_up2: Option<Buf>,
    g_trunk: Vec<TrunkBlockGrads>,
    g_w_down2: Option<Buf>,
    g_coarse_scale2: Option<Buf>,
    g_chunk2_pos_emb: Option<Buf>,
    g_mid_dec: Vec<TrunkBlockGrads>,
    g_w_down: Buf,
    g_coarse_scale: Buf,
    g_chunk_pos_emb: Buf,
    g_dec: Vec<LocalGrads>,
    g_out_engram_proj: Buf,
    g_out_engram_gate: Buf,
    g_norm_f: Buf,
    g_lm_head: Buf,

    o_emb: Opt1D,
    o_engram: Vec<Opt1D>,
    o_enc: LocalOpt,
    o_aux_norm: Opt1D,
    o_w_aux: Opt2D,
    o_w_route1: Opt1D,
    o_span: Vec<Opt1D>,
    o_w_span_proj: Opt2D,
    o_span_gate: Opt1D,
    o_pool_norm: Opt1D,
    o_pool_scale: Opt1D,
    o_w_up: Opt2D,
    o_mid_enc: Vec<TrunkBlockOpt>,
    o_route2_norm: Option<Opt1D>,
    o_w_route2: Option<Opt1D>,
    o_span2: Vec<Opt1D>,
    o_w_span2_proj: Option<Opt2D>,
    o_span2_gate: Option<Opt1D>,
    o_pool2_norm: Option<Opt1D>,
    o_pool2_scale: Option<Opt1D>,
    o_w_up2: Option<Opt2D>,
    o_trunk: Vec<TrunkBlockOpt>,
    o_w_down2: Option<Opt2D>,
    o_coarse_scale2: Option<Opt1D>,
    o_chunk2_pos_emb: Option<Opt1D>,
    o_mid_dec: Vec<TrunkBlockOpt>,
    o_w_down: Opt2D,
    o_coarse_scale: Opt1D,
    o_chunk_pos_emb: Opt1D,
    o_dec: Vec<LocalOpt>,
    o_out_engram_proj: Opt2D,
    o_out_engram_gate: Opt1D,
    o_norm_f: Opt1D,
    o_lm_head: Opt2D,

    tok_i32_scratch: Vec<i32>,
    tgt_i32_scratch: Vec<i32>,
    router1_host_scratch: Vec<f32>,
    surp_final_scratch: Vec<f32>,
    #[cfg(feature = "cuda")]
    opt_scratch: FlagshipOptScratch,
}

impl FlagshipTrainer {
    pub fn new(model: FlagshipModel, use_nm: bool, grad_ckpt: bool) -> Self {
        let dl = model.cfg.d_local;
        let ds1 = model.cfg.d_stage1();
        let dt = model.cfg.d_trunk;
        let eg_in = 4 * model.cfg.engram_hd;
        let span_in = 2 * model.cfg.span_hd;
        let ks = model.cfg.dechunk_slots;
        let is_ms = model.cfg.is_multiscale();

        let bf16_heavy_g = use_nm && cfg!(feature = "cuda") && backend::is_fast_gemm();
        let z_heavy = |n: usize| Buf::zeros(if bf16_heavy_g { (n + 1) / 2 } else { n });

        let g_emb = Buf::zeros(model.tok_emb.len());
        let g_engram_tables = model.engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_enc = LocalGrads::new(&model.enc_block);
        let g_aux_norm = Buf::zeros(dl);
        let g_w_aux = Buf::zeros(model.w_aux.len());
        let g_w_route1 = Buf::zeros(4 * dl);
        let g_span_tables = model.span_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_w_span_proj = Buf::zeros(model.w_span_proj.len());
        let g_span_gate = Buf::zeros(ds1);
        let g_pool_norm = Buf::zeros(dl);
        let g_pool_scale = Buf::zeros(dl);
        let g_w_up = z_heavy(model.w_up.len());

        let g_mid_enc = model.mid_enc_blocks.iter().map(|b| TrunkBlockGrads::new_ex(b, bf16_heavy_g)).collect();
        let g_route2_norm = model.route2_norm.as_ref().map(|b| Buf::zeros(b.len()));
        let g_w_route2 = model.w_route2.as_ref().map(|b| Buf::zeros(b.len()));
        let g_span2_tables = model.span2_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_w_span2_proj = model.w_span2_proj.as_ref().map(|b| Buf::zeros(b.len()));
        let g_span2_gate = model.span2_gate.as_ref().map(|b| Buf::zeros(b.len()));
        let g_pool2_norm = model.pool2_norm.as_ref().map(|b| Buf::zeros(b.len()));
        let g_pool2_scale = model.pool2_scale.as_ref().map(|b| Buf::zeros(b.len()));
        let g_w_up2 = model.w_up2.as_ref().map(|b| z_heavy(b.len()));

        let g_trunk = model.trunk_blocks.iter().map(|b| TrunkBlockGrads::new_ex(b, bf16_heavy_g)).collect();

        let g_w_down2 = model.w_down2.as_ref().map(|b| z_heavy(b.len()));
        let g_coarse_scale2 = model.coarse_scale2.as_ref().map(|b| Buf::zeros(b.len()));
        let g_chunk2_pos_emb = model.chunk2_pos_emb.as_ref().map(|b| Buf::zeros(b.len()));
        let g_mid_dec = model.mid_dec_blocks.iter().map(|b| TrunkBlockGrads::new_ex(b, bf16_heavy_g)).collect();

        let g_w_down = z_heavy(model.w_down.len());
        let g_coarse_scale = Buf::zeros(dl);
        let g_chunk_pos_emb = Buf::zeros(model.chunk_pos_emb.len());
        let g_dec = model.dec_blocks.iter().map(LocalGrads::new).collect();
        let g_out_engram_proj = Buf::zeros(model.out_engram_proj.len());
        let g_out_engram_gate = Buf::zeros(dl);
        let g_norm_f = Buf::zeros(dl);
        let g_lm_head = Buf::zeros(model.lm_head.len());

        let o_emb = Opt1D::new(model.tok_emb.len());
        let o_engram = model.engram_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_enc = LocalOpt::new(&model.enc_block, use_nm);
        let o_aux_norm = Opt1D::new(dl);
        let o_w_aux = Opt2D::new(256, dl, false);
        let o_w_route1 = Opt1D::new(4 * dl);
        let o_span = model.span_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_w_span_proj = Opt2D::new(ds1, span_in, use_nm);
        let o_span_gate = Opt1D::new(ds1);
        let o_pool_norm = Opt1D::new(dl);
        let o_pool_scale = Opt1D::new(dl);
        let o_w_up = Opt2D::new(ds1, dl, use_nm);

        let dm = model.cfg.d_mid;
        let ks2 = model.cfg.dechunk2_slots.max(1);
        let o_mid_enc = model.mid_enc_blocks.iter().map(|b| TrunkBlockOpt::new(b, use_nm)).collect();
        let o_route2_norm = if is_ms { Some(Opt1D::new(dm)) } else { None };
        let o_w_route2 = if is_ms { Some(Opt1D::new(8 * dm)) } else { None };
        let o_span2 = model.span2_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_w_span2_proj = if is_ms { Some(Opt2D::new(dt, span_in, use_nm)) } else { None };
        let o_span2_gate = if is_ms { Some(Opt1D::new(dt)) } else { None };
        let o_pool2_norm = if is_ms { Some(Opt1D::new(dm)) } else { None };
        let o_pool2_scale = if is_ms { Some(Opt1D::new(dm)) } else { None };
        let o_w_up2 = if is_ms { Some(Opt2D::new(dt, dm, use_nm)) } else { None };

        let o_trunk = model.trunk_blocks.iter().map(|b| TrunkBlockOpt::new(b, use_nm)).collect();

        let o_w_down2 = if is_ms { Some(Opt2D::new(ks2 * dm, dt, use_nm)) } else { None };
        let o_coarse_scale2 = if is_ms { Some(Opt1D::new(dm)) } else { None };
        let o_chunk2_pos_emb = model.chunk2_pos_emb.as_ref().map(|b| Opt1D::new(b.len()));
        let o_mid_dec = model.mid_dec_blocks.iter().map(|b| TrunkBlockOpt::new(b, use_nm)).collect();

        let o_w_down = Opt2D::new(ks * dl, ds1, use_nm);
        let o_coarse_scale = Opt1D::new(dl);
        let o_chunk_pos_emb = Opt1D::new(model.chunk_pos_emb.len());
        let o_dec = model.dec_blocks.iter().map(|b| LocalOpt::new(b, use_nm)).collect();
        let o_out_engram_proj = Opt2D::new(dl, eg_in, use_nm);
        let o_out_engram_gate = Opt1D::new(dl);
        let o_norm_f = Opt1D::new(dl);
        let o_lm_head = Opt2D::new(VOCAB_PAD, dl, false);
        let d_mlp1_state = Buf::from_slice(&model.mlp1.pack_state());
        let d_mlp2_state = model.mlp2.as_ref().map(|m| Buf::from_slice(&m.pack_state()));

        Self {
            model,
            grad_ckpt,
            decouple_aux_opt: true,
            toll_warmup_frac: 1.0,
            last_c1_bytes: 3.5,
            last_m1_step: 256,
            last_c2_bytes: 15.0,
            last_m2_step: 64,
            last_core_tokens: 256,
            rc_muon: false,
            ref_step_bytes: 8192,
            last_step_bytes: 8192,
            tau_data_cum: 0.0,
            last_rc_telem: (1.0, 0.0, 0.0),
            last_did_route1_sup: false,
            last_did_route2_sup: false,
            bf16_heavy_g,
            step: 0,
            d_mlp1_state,
            d_mlp2_state,
            mlp_gpu_dirty: false,
            g_emb, g_engram_tables, g_enc, g_aux_norm, g_w_aux, g_w_route1,
            g_span_tables, g_w_span_proj, g_span_gate, g_pool_norm, g_pool_scale, g_w_up,
            g_mid_enc, g_route2_norm, g_w_route2, g_span2_tables, g_w_span2_proj, g_span2_gate,
            g_pool2_norm, g_pool2_scale, g_w_up2,
            g_trunk, g_w_down2, g_coarse_scale2, g_chunk2_pos_emb, g_mid_dec,
            g_w_down, g_coarse_scale, g_chunk_pos_emb, g_dec,
            g_out_engram_proj, g_out_engram_gate, g_norm_f, g_lm_head,
            o_emb, o_engram, o_enc, o_aux_norm, o_w_aux, o_w_route1,
            o_span, o_w_span_proj, o_span_gate, o_pool_norm, o_pool_scale, o_w_up,
            o_mid_enc, o_route2_norm, o_w_route2, o_span2, o_w_span2_proj, o_span2_gate,
            o_pool2_norm, o_pool2_scale, o_w_up2,
            o_trunk, o_w_down2, o_coarse_scale2, o_chunk2_pos_emb, o_mid_dec,
            o_w_down, o_coarse_scale, o_chunk_pos_emb, o_dec,
            o_out_engram_proj, o_out_engram_gate, o_norm_f, o_lm_head,
            tok_i32_scratch: Vec::new(),
            tgt_i32_scratch: Vec::new(),
            router1_host_scratch: Vec::new(),
            surp_final_scratch: Vec::new(),
            #[cfg(feature = "cuda")]
            opt_scratch: FlagshipOptScratch::default(),
        }
    }

    pub fn enable_rc_muon(&mut self, ref_step_bytes: usize) {
        self.rc_muon = true;
        self.ref_step_bytes = ref_step_bytes.max(1);
    }

    pub fn zero_grad(&mut self) {
        backend::moe4_gates_reset();
        #[cfg(feature = "cuda")]
        {
            self.opt_scratch.zero_ptrs.clear();
            self.opt_scratch.zero_lens.clear();
            let mut gs: Vec<&mut Buf> = Vec::with_capacity(512);
            gs.push(&mut self.g_emb);
            for g in &mut self.g_engram_tables { gs.push(g); }
            for g in &mut self.g_span_tables { gs.push(g); }
            for g in &mut self.g_span2_tables { gs.push(g); }
            self.g_enc.collect_mut(&mut gs);
            gs.extend([
                &mut self.g_aux_norm, &mut self.g_w_aux, &mut self.g_w_route1,
                &mut self.g_w_span_proj, &mut self.g_span_gate, &mut self.g_pool_norm, &mut self.g_pool_scale,
                &mut self.g_w_up, &mut self.g_w_down, &mut self.g_coarse_scale, &mut self.g_chunk_pos_emb,
            ]);
            for mg in &mut self.g_mid_enc { mg.collect_mut(&mut gs); }
            for opt in [
                &mut self.g_route2_norm, &mut self.g_w_route2, &mut self.g_w_span2_proj, &mut self.g_span2_gate,
                &mut self.g_pool2_norm, &mut self.g_pool2_scale, &mut self.g_w_up2,
                &mut self.g_w_down2, &mut self.g_coarse_scale2, &mut self.g_chunk2_pos_emb,
            ] {
                if let Some(ref mut b) = opt { gs.push(b); }
            }
            for tg in &mut self.g_trunk { tg.collect_mut(&mut gs); }
            for mg in &mut self.g_mid_dec { mg.collect_mut(&mut gs); }
            for dg in &mut self.g_dec { dg.collect_mut(&mut gs); }
            gs.extend([&mut self.g_out_engram_proj, &mut self.g_out_engram_gate, &mut self.g_norm_f, &mut self.g_lm_head]);
            for b in gs {
                self.opt_scratch.zero_ptrs.push(b.as_mut_ptr());
                self.opt_scratch.zero_lens.push(b.len() as i32);
            }
            backend::multi_zero_ptrs(&self.opt_scratch.zero_ptrs, &self.opt_scratch.zero_lens);
        }
        #[cfg(not(feature = "cuda"))]
        {
            self.g_emb.zero_fill();
            for g in &mut self.g_engram_tables { g.zero_fill(); }
            for g in &mut self.g_span_tables { g.zero_fill(); }
            for g in &mut self.g_span2_tables { g.zero_fill(); }
            self.g_enc.zero_fill();
            self.g_aux_norm.zero_fill();
            self.g_w_aux.zero_fill();
            self.g_w_route1.zero_fill();
            self.g_w_span_proj.zero_fill();
            self.g_span_gate.zero_fill();
            self.g_pool_norm.zero_fill();
            self.g_pool_scale.zero_fill();
            self.g_w_up.zero_fill();
            for g in &mut self.g_mid_enc { g.zero_fill(); }
            for opt in [
                &mut self.g_route2_norm, &mut self.g_w_route2, &mut self.g_w_span2_proj, &mut self.g_span2_gate,
                &mut self.g_pool2_norm, &mut self.g_pool2_scale, &mut self.g_w_up2,
                &mut self.g_w_down2, &mut self.g_coarse_scale2, &mut self.g_chunk2_pos_emb,
            ] {
                if let Some(ref mut b) = opt { b.zero_fill(); }
            }
            for g in &mut self.g_trunk { g.zero_fill(); }
            for g in &mut self.g_mid_dec { g.zero_fill(); }
            self.g_w_down.zero_fill();
            self.g_coarse_scale.zero_fill();
            self.g_chunk_pos_emb.zero_fill();
            for g in &mut self.g_dec { g.zero_fill(); }
            self.g_out_engram_proj.zero_fill();
            self.g_out_engram_gate.zero_fill();
            self.g_norm_f.zero_fill();
            self.g_lm_head.zero_fill();
        }
    }

    /// Synchronizes device-updated `TollMlp` weights & Adam moments (`mlp1`, `mlp2`) back to host `self.model`.
    pub fn sync_gpu_routers(&mut self) {
        if self.mlp_gpu_dirty {
            let s1 = self.d_mlp1_state.to_vec();
            self.model.mlp1.unpack_state(&s1);
            if let (Some(ref mut m2), Some(ref d2)) = (&mut self.model.mlp2, &self.d_mlp2_state) {
                let s2 = d2.to_vec();
                m2.unpack_state(&s2);
            }
            self.mlp_gpu_dirty = false;
        }
    }

    /// Uploads host `self.model.mlp1` / `mlp2` state to device buffers.
    pub fn push_gpu_routers(&mut self) {
        self.d_mlp1_state = Buf::from_slice(&self.model.mlp1.pack_state());
        self.d_mlp2_state = self.model.mlp2.as_ref().map(|m| Buf::from_slice(&m.pack_state()));
        self.mlp_gpu_dirty = false;
    }

    /// 3-Phase Tiled Stage-0 -> Single High-`M` Packed Stage-1 & Stage-2 Core Trunk -> Tiled Stage-0 Backward
    /// with 100% GPU-Resident Router-1, Router-2, Device Gather/Scatter/EMA, and GPU `TollMlp` Supervision.
    ///
    /// - Phase 1 sweeps `n_tiles` Stage-0 tiles (`b_tile x seq_len`, `keep_tape = false` when `n_tiles > 1`)
    ///   completely asynchronously on GPU (`0` CPU syncs across all `n_tiles`!).
    /// - Phase 2 runs Stage-1 `mid_enc`, GPU Router-2, Stage-2 Deep Core Trunk (`18/28/36` layers), and
    ///   Stage-1 `mid_dec` **ONCE** across all `b_super = n_tiles * b_tile` sequences at high Tensor Core `M`!
    /// - Phase 3 sweeps `n_tiles` Stage-0 Decoder tiles one at a time (`O(1 tile)` Stage-0 tape VRAM!),
    ///   executes GPU `TollMlp` supervision + High-`M` Core Backward ONCE, and finishes 1-layer Stage-0
    ///   `enc_block` backward per tile.
    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_tiled_core(
        &mut self,
        tokens_all: &[usize],
        targets_all: &[usize],
        n_tiles: usize,
        b_tile: usize,
        seq_len: usize,
        loss_scale: f32,
        update_router_sup: bool,
        defer_loss_read: bool,
    ) -> f32 {
        #[cfg(not(feature = "cuda"))]
        {
            let mut tot = 0.0f32;
            let tr = b_tile * seq_len;
            let sc = loss_scale / (n_tiles.max(1) as f32);
            for k in 0..n_tiles {
                tot += self.forward_backward_accum_cpu_route(
                    &tokens_all[k * tr..(k + 1) * tr],
                    &targets_all[k * tr..(k + 1) * tr],
                    None,
                    b_tile,
                    seq_len,
                    sc,
                    update_router_sup && (k + 1 == n_tiles),
                    defer_loss_read,
                );
            }
            self.last_step_bytes = n_tiles.max(1) * tr;
            return tot;
        }

        #[cfg(feature = "cuda")]
        {
            let n_tiles = n_tiles.max(1);
            let tile_rows = b_tile * seq_len;
            let b_super = n_tiles * b_tile;
            let total_rows = b_super * seq_len;
            self.last_step_bytes = total_rows;
            let dl = self.model.cfg.d_local;
            let ds1 = self.model.cfg.d_stage1();
            let dt = self.model.cfg.d_trunk;
            let eg_in = 4 * self.model.cfg.engram_hd;
            let ks = self.model.cfg.dechunk_slots;
            let is_ms = self.model.cfg.is_multiscale();
            let use_toll = self.model.cfg.use_toll;
            let tile_loss_scale = loss_scale / (n_tiles as f32);

            // =========================================================================
            // Phase 1: Tiled Stage-0 Encoder + 100% GPU Router-1 Scan (Zero D2H Sync!)
            // =========================================================================
            backend::stage_tiles_begin(n_tiles, tile_rows, b_tile);
            let mut x_enc_all = Buf::uninit(total_rows * dl);
            let mut single_enc_tape: Option<(Buf, LocalTape)> = None;

            for k in 0..n_tiles {
                let r0 = k * tile_rows;
                let r1_off = r0 + tile_rows;
                backend::stage_tile_tokens_reuse(
                    k,
                    &tokens_all[r0..r1_off],
                    &targets_all[r0..r1_off],
                    VOCAB_PAD,
                    &mut self.tok_i32_scratch,
                    &mut self.tgt_i32_scratch,
                );
                let x0 = backend::embed_lookup_staged(
                    &self.model.tok_emb,
                    &tokens_all[r0..r1_off],
                    tile_rows,
                    dl,
                    IN_VOCAB,
                );
                let eraw = backend::engram4_build_and_gather_4tbl_staged(
                    &self.model.engram_tables,
                    &tokens_all[r0..r1_off],
                    b_tile,
                    seq_len,
                    self.model.cfg.engram_hd,
                    self.model.cfg.engram_slots,
                );
                let keep_enc_tape = n_tiles == 1;
                let (x_enc_k, enc_tp_opt) =
                    FlagshipModel::fwd_local(&self.model.enc_block, &eraw, &x0, b_tile, seq_len, keep_enc_tape);
                let h_aux_k = backend::rmsnorm(&x_enc_k, &self.model.aux_norm, tile_rows, dl, 1e-6);
                backend::gpu_router1_tile_prep_and_scan(
                    k,
                    &h_aux_k,
                    &self.model.w_aux,
                    if use_toll { Some(&self.model.w_route1) } else { None },
                    &self.d_mlp1_state,
                    b_tile,
                    seq_len,
                    dl,
                    self.model.cfg.span_slots,
                    self.model.cfg.h1_bits,
                    use_toll,
                );
                x_enc_all.copy_range_from(r0 * dl, &x_enc_k, 0, tile_rows * dl);
                if keep_enc_tape {
                    single_enc_tape = Some((eraw, enc_tp_opt.unwrap()));
                }
            }

            let align1_base = if is_ms {
                self.model.cfg.mid_chunk_kv.max(16)
            } else {
                self.model.cfg.chunk_kv.max(16)
            };
            let align1 = if b_super >= 16 && seq_len >= 512 {
                align1_base.max(64)
            } else {
                align1_base
            };
            let r1 = backend::gpu_router1_finalize(b_super, seq_len, align1, ks);
            let m1_step = r1.m1_step;
            let total_m1 = b_super * m1_step;
            let uncapped_rate1 = (r1.uncapped_fires as f32) / (total_rows.max(1) as f32);
            self.last_m1_step = m1_step;
            self.last_c1_bytes = 1.0 / uncapped_rate1.max(1e-3);

            // =========================================================================
            // Phase 2: Single High-`M` Stage-1 & Stage-2 Deep Core Trunk Forward
            // =========================================================================
            let c1_bnd = backend::gather_rows_dev(&x_enc_all, r1.d_sel_idx, 0, total_m1, dl);
            let mut c1_pool_sum = Buf::zeros((total_m1 + 1) * dl);
            backend::scatter_add_rows_dev(&x_enc_all, r1.d_pool_dst, 0, &mut c1_pool_sum, total_rows, dl);
            let c1_pool_norm = backend::rmsnorm(&c1_pool_sum, &self.model.pool_norm, total_m1, dl, 1e-6);
            let c1_byte = backend::vec_scale_add_fwd(&c1_bnd, &c1_pool_norm, &self.model.pool_scale, total_m1, dl);
            let c1_up = backend::linear(&c1_byte, &self.model.w_up, total_m1, dl, ds1);

            let s0 = backend::gather_rows_dev(&self.model.span_tables[0], r1.d_span_h0, 0, total_m1, self.model.cfg.span_hd);
            let s1 = backend::gather_rows_dev(&self.model.span_tables[1], r1.d_span_h1, 0, total_m1, self.model.cfg.span_hd);
            let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.model.cfg.span_hd);
            let s_proj = backend::linear(&s_raw, &self.model.w_span_proj, total_m1, 2 * self.model.cfg.span_hd, ds1);
            let c1_in = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &self.model.span_gate, total_m1, ds1);

            struct GpuMsStage2Ctx {
                dm: usize,
                ks2: usize,
                m2_step: usize,
                total_m2: usize,
                r2: backend::GpuRoute2Dev,
                h_r2_opt: Option<Buf>,
                r2_proj8_opt: Option<Buf>,
                c1_enc: Buf,
                c2_pool_sum: Buf,
                c2_pool_norm: Buf,
                c2_mid: Buf,
                c2_up: Buf,
                sp2_raw: Buf,
                sp2_proj: Buf,
                c2_bar: Buf,
                c2_full: Buf,
                mid_enc_ckpt: Vec<(Buf, [f32; 3])>,
                mid_enc_tapes: Vec<TrunkBlockTape>,
                trunk_ckpt: Vec<(Buf, [f32; 3])>,
                trunk_tapes: Vec<TrunkBlockTape>,
                mid_dec_ckpt: Vec<(Buf, [f32; 3])>,
                mid_dec_tapes: Vec<TrunkBlockTape>,
            }

            let n_trunk = self.model.trunk_blocks.len();
            let mut ckpt_inputs_1s: Vec<(Buf, [f32; 3])> = Vec::new();
            let mut full_tapes_1s: Vec<TrunkBlockTape> = Vec::new();
            let mut ms_ctx_opt: Option<GpuMsStage2Ctx> = None;

            let c1_out = if !is_ms {
                let mut c_cur = clone_buf(&c1_in);
                if self.grad_ckpt {
                    ckpt_inputs_1s.reserve(n_trunk);
                    for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                        let bal_snap = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                        ckpt_inputs_1s.push((clone_buf(&c_cur), bal_snap));
                        let (nx, _) = tb.forward(&c_cur, b_super, m1_step, false, Some(l_idx));
                        c_cur = nx;
                    }
                } else {
                    full_tapes_1s.reserve(n_trunk);
                    for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                        let (nx, tp) = tb.forward(&c_cur, b_super, m1_step, true, Some(l_idx));
                        c_cur = nx;
                        full_tapes_1s.push(tp.unwrap());
                    }
                }
                self.last_m2_step = m1_step;
                self.last_c2_bytes = self.last_c1_bytes;
                self.last_core_tokens = r1.uncapped_fires.max(1);
                c_cur
            } else {
                let dm = self.model.cfg.d_mid;
                let ks2 = self.model.cfg.dechunk2_slots.max(1);
                let n_me = self.model.mid_enc_blocks.len();
                let n_md = self.model.mid_dec_blocks.len();

                let mut mid_enc_ckpt = Vec::new();
                let mut mid_enc_tapes = Vec::new();
                let mut c1_enc = clone_buf(&c1_in);
                if self.grad_ckpt {
                    mid_enc_ckpt.reserve(n_me);
                    for (l_idx, mb) in self.model.mid_enc_blocks.iter().enumerate() {
                        let bal_snap = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                        mid_enc_ckpt.push((clone_buf(&c1_enc), bal_snap));
                        let (nx, _) = mb.forward(&c1_enc, b_super, m1_step, false, Some(l_idx));
                        c1_enc = nx;
                    }
                } else {
                    mid_enc_tapes.reserve(n_me);
                    for (l_idx, mb) in self.model.mid_enc_blocks.iter().enumerate() {
                        let (nx, tp) = mb.forward(&c1_enc, b_super, m1_step, true, Some(l_idx));
                        c1_enc = nx;
                        mid_enc_tapes.push(tp.unwrap());
                    }
                }

                let (h_r2_opt, r2_proj8_opt) = if use_toll {
                    let hr2 = backend::rmsnorm(&c1_enc, self.model.route2_norm.as_ref().unwrap(), total_m1, dm, 1e-6);
                    let p8 = backend::linear(&hr2, self.model.w_route2.as_ref().unwrap(), total_m1, dm, 8);
                    (Some(hr2), Some(p8))
                } else {
                    (None, None)
                };
                let align2_base = self.model.cfg.chunk_kv.max(16);
                let align2 = if b_super >= 16 && seq_len >= 512 {
                    align2_base.max(32)
                } else {
                    align2_base
                };
                let r2 = backend::gpu_router2_run(
                    r2_proj8_opt.as_ref(),
                    self.d_mlp2_state.as_ref(),
                    b_super,
                    m1_step,
                    align2,
                    ks2,
                    self.model.cfg.span_slots,
                    self.model.cfg.h1_bits,
                    self.model.cfg.h2_bits,
                    use_toll,
                );
                let m2_step = r2.m2_step;
                let total_m2 = b_super * m2_step;
                let uncapped_rate2 = (r2.uncapped_fires2 as f32) / (r2.tot_act1.max(1) as f32);
                self.last_m2_step = m2_step;
                self.last_c2_bytes = self.last_c1_bytes / uncapped_rate2.max(1e-3);
                self.last_core_tokens = r2.uncapped_fires2.max(1);

                let c2_bnd = backend::gather_rows_dev(&c1_enc, r2.d_sel2_idx, 0, total_m2, dm);
                let mut c2_pool_sum = Buf::zeros((total_m2 + 1) * dm);
                backend::scatter_add_rows_dev(&c1_enc, r2.d_pool2_dst, 0, &mut c2_pool_sum, total_m1, dm);
                let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, self.model.pool2_norm.as_ref().unwrap(), total_m2, dm, 1e-6);
                let c2_mid = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, self.model.pool2_scale.as_ref().unwrap(), total_m2, dm);
                let c2_up = backend::linear(&c2_mid, self.model.w_up2.as_ref().unwrap(), total_m2, dm, dt);

                let sp2_0 = backend::gather_rows_dev(&self.model.span2_tables[0], r2.d_span2_h0, 0, total_m2, self.model.cfg.span_hd);
                let sp2_1 = backend::gather_rows_dev(&self.model.span2_tables[1], r2.d_span2_h1, 0, total_m2, self.model.cfg.span_hd);
                let sp2_raw = backend::concat_halves(&sp2_0, &sp2_1, total_m2, self.model.cfg.span_hd);
                let sp2_proj = backend::linear(&sp2_raw, self.model.w_span2_proj.as_ref().unwrap(), total_m2, 2 * self.model.cfg.span_hd, dt);
                let mut c2_cur = backend::ctx_gate_add_fwd(&c2_up, &c2_up, &sp2_proj, self.model.span2_gate.as_ref().unwrap(), total_m2, dt);

                let mut trunk_ckpt = Vec::new();
                let mut trunk_tapes = Vec::new();
                if self.grad_ckpt {
                    trunk_ckpt.reserve(n_trunk);
                    for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                        let bal_snap = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                        trunk_ckpt.push((clone_buf(&c2_cur), bal_snap));
                        let (nx, _) = tb.forward(&c2_cur, b_super, m2_step, false, Some(n_me + l_idx));
                        c2_cur = nx;
                    }
                } else {
                    trunk_tapes.reserve(n_trunk);
                    for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                        let (nx, tp) = tb.forward(&c2_cur, b_super, m2_step, true, Some(n_me + l_idx));
                        c2_cur = nx;
                        trunk_tapes.push(tp.unwrap());
                    }
                }
                let c2_out = c2_cur;

                let c2_bar = backend::hnet_ema_fwd_dev(&c2_out, r2.d_p2_sel, r2.d_seq2_offs, b_super, total_m2, dt);
                let c2_bar_dm = backend::linear(&c2_bar, self.model.w_down2.as_ref().unwrap(), total_m2, dt, ks2 * dm);
                let c2_full = backend::gather_rows_dev(&c2_bar_dm, r2.d_subslot2_idx, 0, total_m1, dm);

                let c1_dec0 = backend::vec_scale_add_fwd(&c1_enc, &c2_full, self.model.coarse_scale2.as_ref().unwrap(), total_m1, dm);
                let pos2_emb = backend::embed_lookup_dev(
                    self.model.chunk2_pos_emb.as_ref().unwrap(),
                    r2.d_chunk2_pos,
                    0,
                    total_m1,
                    dm,
                    MAX_S2_CHUNK,
                );
                let mut c1_dec = backend::axpy(&c1_dec0, &pos2_emb, 1.0);

                let mut mid_dec_ckpt = Vec::new();
                let mut mid_dec_tapes = Vec::new();
                if self.grad_ckpt {
                    mid_dec_ckpt.reserve(n_md);
                    for (l_idx, mb) in self.model.mid_dec_blocks.iter().enumerate() {
                        let bal_snap = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                        mid_dec_ckpt.push((clone_buf(&c1_dec), bal_snap));
                        let (nx, _) = mb.forward(&c1_dec, b_super, m1_step, false, Some(n_me + n_trunk + l_idx));
                        c1_dec = nx;
                    }
                } else {
                    mid_dec_tapes.reserve(n_md);
                    for (l_idx, mb) in self.model.mid_dec_blocks.iter().enumerate() {
                        let (nx, tp) = mb.forward(&c1_dec, b_super, m1_step, true, Some(n_me + n_trunk + l_idx));
                        c1_dec = nx;
                        mid_dec_tapes.push(tp.unwrap());
                    }
                }

                ms_ctx_opt = Some(GpuMsStage2Ctx {
                    dm, ks2, m2_step, total_m2, r2, h_r2_opt, r2_proj8_opt,
                    c1_enc, c2_pool_sum, c2_pool_norm, c2_mid, c2_up, sp2_raw, sp2_proj,
                    c2_bar, c2_full,
                    mid_enc_ckpt, mid_enc_tapes, trunk_ckpt, trunk_tapes, mid_dec_ckpt, mid_dec_tapes,
                });
                c1_dec
            };

            let c1_bar = backend::hnet_ema_fwd_dev(&c1_out, r1.d_p_sel, r1.d_seq_offs, b_super, total_m1, ds1);
            drop(c1_out);
            let c1_bar_dl = backend::linear(&c1_bar, &self.model.w_down, total_m1, ds1, ks * dl);

            // =========================================================================
            // Phase 3: Tiled Stage-0 Decoder Fwd+Bwd -> High-`M` Core Bwd -> Stage-0 Enc Bwd
            // =========================================================================
            if !defer_loss_read {
                backend::fast_loss_reset();
                backend::loss_reset();
            }
            self.last_did_route1_sup = false;
            self.last_did_route2_sup = false;
            let do_route_sup = update_router_sup
                && use_toll
                && (seq_len <= 512 || self.step < 240 || (self.step % 4 == 0));
            let warm = (self.toll_warmup_frac / 0.15).clamp(0.0, 1.0);
            let eff_l1 = 0.05 * (1.0 - warm) + self.model.cfg.toll_bits * warm;
            if do_route_sup {
                backend::gpu_route_sup_reset(total_rows);
            }

            let mut d_c1_bar_dl = Buf::zeros(total_m1 * ks * dl);
            let mut dx_enc_all = Buf::uninit(total_rows * dl);
            let mut x_enc_k = Buf::uninit(tile_rows * dl);
            let s_ce = if tile_rows > 0 { tile_loss_scale / (tile_rows as f32) } else { 0.0 };

            for k in 0..n_tiles {
                let r0 = k * tile_rows;
                let r1_off = r0 + tile_rows;
                backend::bind_staged_tile(k, tile_rows);
                x_enc_k.copy_range_from(0, &x_enc_all, r0 * dl, tile_rows * dl);

                let eraw_k = if n_tiles == 1 {
                    clone_buf(&single_enc_tape.as_ref().unwrap().0)
                } else {
                    backend::engram4_build_and_gather_4tbl_staged(
                        &self.model.engram_tables,
                        &tokens_all[r0..r1_off],
                        b_tile,
                        seq_len,
                        self.model.cfg.engram_hd,
                        self.model.cfg.engram_slots,
                    )
                };

                let c1_full_k = backend::gather_rows_dev(&c1_bar_dl, r1.d_subslot_idx, r0, tile_rows, dl);
                let x_dec0 = backend::vec_scale_add_fwd(&x_enc_k, &c1_full_k, &self.model.coarse_scale, tile_rows, dl);
                let pos_emb = backend::embed_lookup_dev(
                    &self.model.chunk_pos_emb,
                    r1.d_chunk_pos,
                    r0,
                    tile_rows,
                    dl,
                    MAX_S1_CHUNK,
                );
                let mut x_dec = backend::axpy(&x_dec0, &pos_emb, 1.0);

                let mut dec_tapes = Vec::with_capacity(self.model.dec_blocks.len());
                for db in &self.model.dec_blocks {
                    let (nx, tp) = FlagshipModel::fwd_local(db, &eraw_k, &x_dec, b_tile, seq_len, true);
                    x_dec = nx;
                    dec_tapes.push(tp.unwrap());
                }

                let out_e_proj = backend::linear(&eraw_k, &self.model.out_engram_proj, tile_rows, eg_in, dl);
                let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.model.out_engram_gate, tile_rows, dl);
                let h_f = backend::rmsnorm(&x_final, &self.model.norm_f, tile_rows, dl, 1e-6);
                let h_aux_k = backend::rmsnorm(&x_enc_k, &self.model.aux_norm, tile_rows, dl, 1e-6);

                if do_route_sup {
                    backend::gpu_route1_sup_tile(
                        k,
                        &h_f,
                        &self.model.lm_head,
                        &h_aux_k,
                        &mut self.g_w_route1,
                        &self.d_mlp1_state,
                        n_tiles,
                        b_tile,
                        seq_len,
                        dl,
                        VOCAB_PAD,
                        eff_l1,
                    );
                }

                let (_, dh_f) = backend::lm_ce_bwd_reuse(
                    &h_f,
                    &self.model.lm_head,
                    &targets_all[r0..r1_off],
                    &mut self.g_lm_head,
                    tile_rows,
                    dl,
                    VOCAB_PAD,
                    VOCAB_PAD,
                    s_ce,
                    s_ce,
                );
                let dh_aux = backend::aux_ce_bwd_from_cached(
                    &h_aux_k,
                    &self.model.w_aux,
                    &targets_all[r0..r1_off],
                    &mut self.g_w_aux,
                    tile_rows,
                    dl,
                    tile_loss_scale,
                );

                let dx_final = backend::rmsnorm_backward(&x_final, &self.model.norm_f, &dh_f, &mut self.g_norm_f, tile_rows, dl, 1e-6);
                let (dx_dec_ctx, d_out_e_proj) = backend::ctx_gate_bwd(
                    &x_dec,
                    &out_e_proj,
                    &self.model.out_engram_gate,
                    &dx_final,
                    &mut self.g_out_engram_gate,
                    tile_rows,
                    dl,
                );
                let mut dx_dec = backend::axpy(&dx_final, &dx_dec_ctx, 1.0);
                let mut d_eraw_k = backend::linear_backward(
                    &d_out_e_proj,
                    &eraw_k,
                    &self.model.out_engram_proj,
                    &mut self.g_out_engram_proj,
                    tile_rows,
                    eg_in,
                    dl,
                );

                for idx in (0..self.model.dec_blocks.len()).rev() {
                    dx_dec = FlagshipModel::bwd_local(
                        &self.model.dec_blocks[idx],
                        &eraw_k,
                        &dec_tapes[idx],
                        &dx_dec,
                        &mut self.g_dec[idx],
                        &mut d_eraw_k,
                    );
                }
                drop(dec_tapes);
                backend::engram4_scatter_add_4tbl_staged(
                    &mut self.g_engram_tables,
                    &tokens_all[r0..r1_off],
                    &d_eraw_k,
                    b_tile,
                    seq_len,
                    self.model.cfg.engram_hd,
                    self.model.cfg.engram_slots,
                );

                backend::embed_bwd_dev(
                    &dx_dec,
                    r1.d_chunk_pos,
                    r0,
                    &mut self.g_chunk_pos_emb,
                    tile_rows,
                    dl,
                    MAX_S1_CHUNK,
                );
                let d_c1_full_k = backend::vec_scale_bwd(
                    &c1_full_k,
                    &self.model.coarse_scale,
                    &dx_dec,
                    &mut self.g_coarse_scale,
                    tile_rows,
                    dl,
                );
                backend::scatter_add_rows_dev(&d_c1_full_k, r1.d_subslot_idx, r0, &mut d_c1_bar_dl, tile_rows, dl);

                let dx_enc_aux = backend::rmsnorm_backward(
                    &x_enc_k,
                    &self.model.aux_norm,
                    &dh_aux,
                    &mut self.g_aux_norm,
                    tile_rows,
                    dl,
                    1e-6,
                );
                let dx_enc_k = if !self.decouple_aux_opt {
                    backend::axpy(&dx_dec, &dx_enc_aux, 1.0)
                } else {
                    dx_dec
                };
                dx_enc_all.copy_range_from(r0 * dl, &dx_enc_k, 0, tile_rows * dl);
            }

            drop(c1_bar_dl);
            drop(x_enc_all);

            if do_route_sup {
                self.last_did_route1_sup = true;
                backend::gpu_route1_adam_step(&mut self.d_mlp1_state, b_super, seq_len, self.step);
                self.mlp_gpu_dirty = true;

                if let Some(ref ms) = ms_ctx_opt {
                    if let (Some(ref hr2), Some(ref p8_buf)) = (&ms.h_r2_opt, &ms.r2_proj8_opt) {
                        self.last_did_route2_sup = true;
                        let eff_l2 = 0.06 * (1.0 - warm) + self.model.cfg.toll2_bits * warm;
                        let dhr2 = backend::gpu_route2_sup_and_adam(
                            p8_buf,
                            hr2,
                            self.model.w_route2.as_ref().unwrap(),
                            self.g_w_route2.as_mut().unwrap(),
                            self.d_mlp2_state.as_mut().unwrap(),
                            b_super,
                            m1_step,
                            total_rows,
                            ms.dm,
                            eff_l2,
                            self.step,
                        );
                        let _ = backend::rmsnorm_backward(
                            &ms.c1_enc,
                            self.model.route2_norm.as_ref().unwrap(),
                            &dhr2,
                            self.g_route2_norm.as_mut().unwrap(),
                            total_m1,
                            ms.dm,
                            1e-6,
                        );
                    }
                }
            }

            // High-`M` Dechunk-1 + Stage-1 + Stage-2 Core + Chunk-1 Backward (runs ONCE!)
            let d_c1_bar = backend::linear_backward_opt_bf16g(
                &d_c1_bar_dl,
                &c1_bar,
                &self.model.w_down,
                &mut self.g_w_down,
                total_m1,
                ds1,
                ks * dl,
                self.bf16_heavy_g,
            );
            drop(d_c1_bar_dl);
            drop(c1_bar);
            let dc1_out = backend::hnet_ema_bwd_dev_nodp(r1.d_p_sel, r1.d_seq_offs, &d_c1_bar, b_super, total_m1, ds1);
            drop(d_c1_bar);

            let dc1_in = if let Some(ms) = ms_ctx_opt {
                let dm = ms.dm;
                let ks2 = ms.ks2;
                let m2_step = ms.m2_step;
                let total_m2 = ms.total_m2;
                let n_me = self.model.mid_enc_blocks.len();
                let n_md = self.model.mid_dec_blocks.len();

                let mut dc1_dec = dc1_out;
                if self.grad_ckpt {
                    for l in (0..n_md).rev() {
                        let mb = &self.model.mid_dec_blocks[l];
                        let (ref x_in_l, bal_snap) = ms.mid_dec_ckpt[l];
                        let post_bal = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                        mb.bal_fam.set(bal_snap[0]);
                        mb.bal_kv.set(bal_snap[1]);
                        mb.bal_tpr.set(bal_snap[2]);
                        let (_re, tp_opt) = mb.forward(x_in_l, b_super, m1_step, true, None);
                        mb.bal_fam.set(post_bal[0]);
                        mb.bal_kv.set(post_bal[1]);
                        mb.bal_tpr.set(post_bal[2]);
                        dc1_dec = mb.backward(&dc1_dec, &tp_opt.unwrap(), &mut self.g_mid_dec[l]);
                    }
                } else {
                    for l in (0..n_md).rev() {
                        dc1_dec = self.model.mid_dec_blocks[l].backward(&dc1_dec, &ms.mid_dec_tapes[l], &mut self.g_mid_dec[l]);
                    }
                }

                backend::embed_bwd_dev(
                    &dc1_dec,
                    ms.r2.d_chunk2_pos,
                    0,
                    self.g_chunk2_pos_emb.as_mut().unwrap(),
                    total_m1,
                    dm,
                    MAX_S2_CHUNK,
                );
                let d_c2_full = backend::vec_scale_bwd(
                    &ms.c2_full,
                    self.model.coarse_scale2.as_ref().unwrap(),
                    &dc1_dec,
                    self.g_coarse_scale2.as_mut().unwrap(),
                    total_m1,
                    dm,
                );
                let mut dc1_enc = dc1_dec;

                let mut d_c2_bar_dm = Buf::zeros(total_m2 * ks2 * dm);
                backend::scatter_add_rows_dev(&d_c2_full, ms.r2.d_subslot2_idx, 0, &mut d_c2_bar_dm, total_m1, dm);
                drop(d_c2_full);
                let d_c2_bar = backend::linear_backward_opt_bf16g(
                    &d_c2_bar_dm,
                    &ms.c2_bar,
                    self.model.w_down2.as_ref().unwrap(),
                    self.g_w_down2.as_mut().unwrap(),
                    total_m2,
                    dt,
                    ks2 * dm,
                    self.bf16_heavy_g,
                );
                drop(d_c2_bar_dm);
                let mut dc2_cur =
                    backend::hnet_ema_bwd_dev_nodp(ms.r2.d_p2_sel, ms.r2.d_seq2_offs, &d_c2_bar, b_super, total_m2, dt);
                drop(d_c2_bar);

                if self.grad_ckpt {
                    for l in (0..n_trunk).rev() {
                        let tb = &self.model.trunk_blocks[l];
                        let (ref x_in_l, bal_snap) = ms.trunk_ckpt[l];
                        let post_bal = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                        tb.bal_fam.set(bal_snap[0]);
                        tb.bal_kv.set(bal_snap[1]);
                        tb.bal_tpr.set(bal_snap[2]);
                        let (_re, tp_opt) = tb.forward(x_in_l, b_super, m2_step, true, None);
                        tb.bal_fam.set(post_bal[0]);
                        tb.bal_kv.set(post_bal[1]);
                        tb.bal_tpr.set(post_bal[2]);
                        dc2_cur = tb.backward(&dc2_cur, &tp_opt.unwrap(), &mut self.g_trunk[l]);
                    }
                } else {
                    for l in (0..n_trunk).rev() {
                        dc2_cur = self.model.trunk_blocks[l].backward(&dc2_cur, &ms.trunk_tapes[l], &mut self.g_trunk[l]);
                    }
                }

                let (dc2_up_g, dsp2_proj) = backend::ctx_gate_bwd(
                    &ms.c2_up,
                    &ms.sp2_proj,
                    self.model.span2_gate.as_ref().unwrap(),
                    &dc2_cur,
                    self.g_span2_gate.as_mut().unwrap(),
                    total_m2,
                    dt,
                );
                let dc2_up = backend::axpy(&dc2_cur, &dc2_up_g, 1.0);
                let dsp2_raw = backend::linear_backward(
                    &dsp2_proj,
                    &ms.sp2_raw,
                    self.model.w_span2_proj.as_ref().unwrap(),
                    self.g_w_span2_proj.as_mut().unwrap(),
                    total_m2,
                    2 * self.model.cfg.span_hd,
                    dt,
                );
                let (dsp2_0, dsp2_1) = backend::split_halves(&dsp2_raw, total_m2, self.model.cfg.span_hd);
                backend::scatter_add_rows_dev(&dsp2_0, ms.r2.d_span2_h0, 0, &mut self.g_span2_tables[0], total_m2, self.model.cfg.span_hd);
                backend::scatter_add_rows_dev(&dsp2_1, ms.r2.d_span2_h1, 0, &mut self.g_span2_tables[1], total_m2, self.model.cfg.span_hd);

                let dc2_mid = backend::linear_backward_opt_bf16g(
                    &dc2_up,
                    &ms.c2_mid,
                    self.model.w_up2.as_ref().unwrap(),
                    self.g_w_up2.as_mut().unwrap(),
                    total_m2,
                    dm,
                    dt,
                    self.bf16_heavy_g,
                );
                let dc2_pool_norm = backend::vec_scale_bwd(
                    &ms.c2_pool_norm,
                    self.model.pool2_scale.as_ref().unwrap(),
                    &dc2_mid,
                    self.g_pool2_scale.as_mut().unwrap(),
                    total_m2,
                    dm,
                );
                let dc2_bnd = dc2_mid;
                let dc2_pool_active = backend::rmsnorm_backward(
                    &ms.c2_pool_sum,
                    self.model.pool2_norm.as_ref().unwrap(),
                    &dc2_pool_norm,
                    self.g_pool2_norm.as_mut().unwrap(),
                    total_m2,
                    dm,
                    1e-6,
                );
                let mut dc2_pool_pad = Buf::zeros((total_m2 + 1) * dm);
                dc2_pool_pad.copy_range_from(0, &dc2_pool_active, 0, total_m2 * dm);
                let dc1_from_pool = backend::gather_rows_dev(&dc2_pool_pad, ms.r2.d_pool2_dst, 0, total_m1, dm);
                dc1_enc = backend::axpy(&dc1_enc, &dc1_from_pool, 1.0);
                backend::scatter_add_rows_dev(&dc2_bnd, ms.r2.d_sel2_idx, 0, &mut dc1_enc, total_m2, dm);

                if self.grad_ckpt {
                    for l in (0..n_me).rev() {
                        let mb = &self.model.mid_enc_blocks[l];
                        let (ref x_in_l, bal_snap) = ms.mid_enc_ckpt[l];
                        let post_bal = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                        mb.bal_fam.set(bal_snap[0]);
                        mb.bal_kv.set(bal_snap[1]);
                        mb.bal_tpr.set(bal_snap[2]);
                        let (_re, tp_opt) = mb.forward(x_in_l, b_super, m1_step, true, None);
                        mb.bal_fam.set(post_bal[0]);
                        mb.bal_kv.set(post_bal[1]);
                        mb.bal_tpr.set(post_bal[2]);
                        dc1_enc = mb.backward(&dc1_enc, &tp_opt.unwrap(), &mut self.g_mid_enc[l]);
                    }
                } else {
                    for l in (0..n_me).rev() {
                        dc1_enc = self.model.mid_enc_blocks[l].backward(&dc1_enc, &ms.mid_enc_tapes[l], &mut self.g_mid_enc[l]);
                    }
                }
                dc1_enc
            } else {
                let mut dc_cur = dc1_out;
                if self.grad_ckpt {
                    for l in (0..n_trunk).rev() {
                        let tb = &self.model.trunk_blocks[l];
                        let (ref x_in_l, bal_snap) = ckpt_inputs_1s[l];
                        let post_bal = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                        tb.bal_fam.set(bal_snap[0]);
                        tb.bal_kv.set(bal_snap[1]);
                        tb.bal_tpr.set(bal_snap[2]);
                        let (_re_out, tp_opt) = tb.forward(x_in_l, b_super, m1_step, true, None);
                        tb.bal_fam.set(post_bal[0]);
                        tb.bal_kv.set(post_bal[1]);
                        tb.bal_tpr.set(post_bal[2]);
                        dc_cur = tb.backward(&dc_cur, &tp_opt.unwrap(), &mut self.g_trunk[l]);
                    }
                } else {
                    for l in (0..n_trunk).rev() {
                        dc_cur = self.model.trunk_blocks[l].backward(&dc_cur, &full_tapes_1s[l], &mut self.g_trunk[l]);
                    }
                }
                dc_cur
            };

            let (dc1_up_g, ds_proj) = backend::ctx_gate_bwd(
                &c1_up,
                &s_proj,
                &self.model.span_gate,
                &dc1_in,
                &mut self.g_span_gate,
                total_m1,
                ds1,
            );
            let dc1_up = backend::axpy(&dc1_in, &dc1_up_g, 1.0);
            let ds_raw = backend::linear_backward(
                &ds_proj,
                &s_raw,
                &self.model.w_span_proj,
                &mut self.g_w_span_proj,
                total_m1,
                2 * self.model.cfg.span_hd,
                ds1,
            );
            let (ds0, ds1_h) = backend::split_halves(&ds_raw, total_m1, self.model.cfg.span_hd);
            backend::scatter_add_rows_dev(&ds0, r1.d_span_h0, 0, &mut self.g_span_tables[0], total_m1, self.model.cfg.span_hd);
            backend::scatter_add_rows_dev(&ds1_h, r1.d_span_h1, 0, &mut self.g_span_tables[1], total_m1, self.model.cfg.span_hd);

            let dc1_byte = backend::linear_backward_opt_bf16g(
                &dc1_up,
                &c1_byte,
                &self.model.w_up,
                &mut self.g_w_up,
                total_m1,
                dl,
                ds1,
                self.bf16_heavy_g,
            );
            let dc1_pool_norm = backend::vec_scale_bwd(
                &c1_pool_norm,
                &self.model.pool_scale,
                &dc1_byte,
                &mut self.g_pool_scale,
                total_m1,
                dl,
            );
            let dc1_bnd = dc1_byte;
            let dc1_pool_active = backend::rmsnorm_backward(
                &c1_pool_sum,
                &self.model.pool_norm,
                &dc1_pool_norm,
                &mut self.g_pool_norm,
                total_m1,
                dl,
                1e-6,
            );
            let mut dc1_pool_pad = Buf::zeros((total_m1 + 1) * dl);
            dc1_pool_pad.copy_range_from(0, &dc1_pool_active, 0, total_m1 * dl);
            let dx_from_pool = backend::gather_rows_dev(&dc1_pool_pad, r1.d_pool_dst, 0, total_rows, dl);
            dx_enc_all = backend::axpy(&dx_enc_all, &dx_from_pool, 1.0);
            backend::scatter_add_rows_dev(&dc1_bnd, r1.d_sel_idx, 0, &mut dx_enc_all, total_m1, dl);
            drop(dc1_pool_pad);
            drop(dx_from_pool);
            drop(dc1_bnd);

            // Tiled 1-Layer Stage-0 `enc_block` Backward (recomputed per tile when `n_tiles > 1`)
            let mut dx_enc_k = Buf::uninit(tile_rows * dl);
            for k in 0..n_tiles {
                let r0 = k * tile_rows;
                let r1_off = r0 + tile_rows;
                backend::bind_staged_tile(k, tile_rows);
                dx_enc_k.copy_range_from(0, &dx_enc_all, r0 * dl, tile_rows * dl);

                let (eraw_k, enc_tape_k) = if n_tiles == 1 {
                    let (er, tp) = single_enc_tape.take().unwrap();
                    let _ = backend::engram4_build_and_gather_4tbl_staged(
                        &self.model.engram_tables,
                        &tokens_all[r0..r1_off],
                        b_tile,
                        seq_len,
                        self.model.cfg.engram_hd,
                        self.model.cfg.engram_slots,
                    );
                    (er, tp)
                } else {
                    let x0 = backend::embed_lookup_staged(
                        &self.model.tok_emb,
                        &tokens_all[r0..r1_off],
                        tile_rows,
                        dl,
                        IN_VOCAB,
                    );
                    let er = backend::engram4_build_and_gather_4tbl_staged(
                        &self.model.engram_tables,
                        &tokens_all[r0..r1_off],
                        b_tile,
                        seq_len,
                        self.model.cfg.engram_hd,
                        self.model.cfg.engram_slots,
                    );
                    let (_, tp_opt) =
                        FlagshipModel::fwd_local(&self.model.enc_block, &er, &x0, b_tile, seq_len, true);
                    (er, tp_opt.unwrap())
                };

                let mut d_eraw_enc = Buf::zeros(tile_rows * eg_in);
                let dx0 = FlagshipModel::bwd_local(
                    &self.model.enc_block,
                    &eraw_k,
                    &enc_tape_k,
                    &dx_enc_k,
                    &mut self.g_enc,
                    &mut d_eraw_enc,
                );
                backend::engram4_scatter_add_4tbl_staged(
                    &mut self.g_engram_tables,
                    &tokens_all[r0..r1_off],
                    &d_eraw_enc,
                    b_tile,
                    seq_len,
                    self.model.cfg.engram_hd,
                    self.model.cfg.engram_slots,
                );
                backend::embed_bwd_staged(&dx0, &tokens_all[r0..r1_off], &mut self.g_emb, tile_rows, dl, IN_VOCAB);
            }

            if defer_loss_read {
                0.0
            } else {
                backend::fast_loss_read()
            }
        }
    }

    /// Forward + backward accumulation supporting both dense pretraining (`scored_rows = None`)
    /// and response-masked Stage-2 Chat SFT (`scored_rows = Some((&row_ids, &row_targets))`).
    pub fn forward_backward_accum(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        scored_override: Option<(&[i32], &[usize])>,
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
        update_router_sup: bool,
    ) -> f32 {
        self.forward_backward_accum_ex(tokens, targets, scored_override, batch, seq_len, loss_scale, update_router_sup, false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_accum_ex(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        scored_override: Option<(&[i32], &[usize])>,
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
        update_router_sup: bool,
        defer_loss_read: bool,
    ) -> f32 {
        #[cfg(feature = "cuda")]
        if scored_override.is_none() {
            return self.forward_backward_tiled_core(
                tokens,
                targets,
                1,
                batch,
                seq_len,
                loss_scale,
                update_router_sup,
                defer_loss_read,
            );
        }
        self.forward_backward_accum_cpu_route(
            tokens,
            targets,
            scored_override,
            batch,
            seq_len,
            loss_scale,
            update_router_sup,
            defer_loss_read,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn forward_backward_accum_cpu_route(
        &mut self,
        tokens: &[usize],
        targets: &[usize],
        scored_override: Option<(&[i32], &[usize])>,
        batch: usize,
        seq_len: usize,
        loss_scale: f32,
        update_router_sup: bool,
        defer_loss_read: bool,
    ) -> f32 {
        self.sync_gpu_routers();
        let rows = batch * seq_len;
        self.last_step_bytes = rows;
        let dl = self.model.cfg.d_local;
        let ds1 = self.model.cfg.d_stage1();
        let dt = self.model.cfg.d_trunk;
        let eg_in = 4 * self.model.cfg.engram_hd;
        let ks = self.model.cfg.dechunk_slots;
        let is_ms = self.model.cfg.is_multiscale();

        let _valid_main = backend::stage_tokens_targets_reuse(
            tokens, targets, VOCAB_PAD, &mut self.tok_i32_scratch, &mut self.tgt_i32_scratch,
        );
        let x0 = backend::embed_lookup_staged(&self.model.tok_emb, tokens, rows, dl, IN_VOCAB);
        let eraw = backend::engram4_build_and_gather_4tbl_staged(
            &self.model.engram_tables, tokens, batch, seq_len, self.model.cfg.engram_hd, self.model.cfg.engram_slots,
        );
        let (x_enc, enc_tape_opt) = FlagshipModel::fwd_local(&self.model.enc_block, &eraw, &x0, batch, seq_len, true);
        let enc_tape = enc_tape_opt.unwrap();

        let h_aux = backend::rmsnorm(&x_enc, &self.model.aux_norm, rows, dl, 1e-6);
        let use_toll = self.model.cfg.use_toll;
        backend::router1_prep_into(
            &h_aux,
            &self.model.w_aux,
            if use_toll { Some(&self.model.w_route1) } else { None },
            tokens,
            batch,
            seq_len,
            dl,
            &mut self.router1_host_scratch,
        );
        let (surp1_cpu, r1_proj4_slice) = self.router1_host_scratch.split_at(rows);

        let route1 = self.model.run_router1(
            tokens,
            surp1_cpu,
            if use_toll { Some(r1_proj4_slice) } else { None },
            batch,
            seq_len,
        );
        let m1_step = route1.m1_step;
        let total_m1 = batch * m1_step;
        self.last_m1_step = m1_step;
        self.last_c1_bytes = 1.0 / route1.uncapped_rate.max(1e-3);

        let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
        let mut c1_pool_sum = Buf::zeros((total_m1 + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
        let c1_pool_norm = backend::rmsnorm(&c1_pool_sum, &self.model.pool_norm, total_m1, dl, 1e-6);
        let c1_byte = backend::vec_scale_add_fwd(&c1_bnd, &c1_pool_norm, &self.model.pool_scale, total_m1, dl);
        let c1_up = backend::linear(&c1_byte, &self.model.w_up, total_m1, dl, ds1);

        let s0 = backend::gather_rows(&self.model.span_tables[0], &route1.span_h0, self.model.cfg.span_hd);
        let s1 = backend::gather_rows(&self.model.span_tables[1], &route1.span_h1, self.model.cfg.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.model.cfg.span_hd);
        let s_proj = backend::linear(&s_raw, &self.model.w_span_proj, total_m1, 2 * self.model.cfg.span_hd, ds1);
        let c1_in = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &self.model.span_gate, total_m1, ds1);

        // Trunk / Multiscale Stage-1 & Stage-2 forward with bit-exact layer-wise activation checkpointing
        let n_trunk = self.model.trunk_blocks.len();
        let mut ckpt_inputs_1s: Vec<(Buf, [f32; 3])> = Vec::new();
        let mut full_tapes_1s: Vec<TrunkBlockTape> = Vec::new();
        let mut ms_ctx_opt: Option<MultiScaleStage2Ctx> = None;

        let c1_out = if !is_ms {
            let mut c_cur = clone_buf(&c1_in);
            if self.grad_ckpt {
                ckpt_inputs_1s.reserve(n_trunk);
                for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                    let bal_snap = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                    ckpt_inputs_1s.push((clone_buf(&c_cur), bal_snap));
                    let (nx, _) = tb.forward(&c_cur, batch, m1_step, false, Some(l_idx));
                    c_cur = nx;
                }
            } else {
                full_tapes_1s.reserve(n_trunk);
                for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                    let (nx, tp) = tb.forward(&c_cur, batch, m1_step, true, Some(l_idx));
                    c_cur = nx;
                    full_tapes_1s.push(tp.unwrap());
                }
            }
            self.last_m2_step = m1_step;
            self.last_c2_bytes = self.last_c1_bytes;
            c_cur
        } else {
            let dm = self.model.cfg.d_mid;
            let ks2 = self.model.cfg.dechunk2_slots.max(1);
            let n_me = self.model.mid_enc_blocks.len();
            let n_md = self.model.mid_dec_blocks.len();

            let mut mid_enc_ckpt = Vec::new();
            let mut mid_enc_tapes = Vec::new();
            let mut c1_enc = clone_buf(&c1_in);
            if self.grad_ckpt {
                mid_enc_ckpt.reserve(n_me);
                for (l_idx, mb) in self.model.mid_enc_blocks.iter().enumerate() {
                    let bal_snap = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                    mid_enc_ckpt.push((clone_buf(&c1_enc), bal_snap));
                    let (nx, _) = mb.forward(&c1_enc, batch, m1_step, false, Some(l_idx));
                    c1_enc = nx;
                }
            } else {
                mid_enc_tapes.reserve(n_me);
                for (l_idx, mb) in self.model.mid_enc_blocks.iter().enumerate() {
                    let (nx, tp) = mb.forward(&c1_enc, batch, m1_step, true, Some(l_idx));
                    c1_enc = nx;
                    mid_enc_tapes.push(tp.unwrap());
                }
            }

            let (h_r2_opt, r2_proj8_opt) = if use_toll {
                let hr2 = backend::rmsnorm(&c1_enc, self.model.route2_norm.as_ref().unwrap(), total_m1, dm, 1e-6);
                let p8 = backend::linear(&hr2, self.model.w_route2.as_ref().unwrap(), total_m1, dm, 8).to_vec();
                (Some(hr2), Some(p8))
            } else {
                (None, None)
            };
            let route2 = self.model.run_router2(&route1, r2_proj8_opt.as_deref(), batch);
            let m2_step = route2.m2_step;
            let total_m2 = batch * m2_step;
            self.last_m2_step = m2_step;
            self.last_c2_bytes = self.last_c1_bytes / route2.uncapped_rate2.max(1e-3);

            let c2_bnd = backend::gather_rows(&c1_enc, &route2.sel2_idx, dm);
            let mut c2_pool_sum = Buf::zeros((total_m2 + 1) * dm);
            backend::scatter_add_rows(&c1_enc, &route2.pool2_dst, &mut c2_pool_sum, dm);
            let c2_pool_norm = backend::rmsnorm(&c2_pool_sum, self.model.pool2_norm.as_ref().unwrap(), total_m2, dm, 1e-6);
            let c2_mid = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, self.model.pool2_scale.as_ref().unwrap(), total_m2, dm);
            let c2_up = backend::linear(&c2_mid, self.model.w_up2.as_ref().unwrap(), total_m2, dm, dt);

            let sp2_0 = backend::gather_rows(&self.model.span2_tables[0], &route2.span2_h0, self.model.cfg.span_hd);
            let sp2_1 = backend::gather_rows(&self.model.span2_tables[1], &route2.span2_h1, self.model.cfg.span_hd);
            let sp2_raw = backend::concat_halves(&sp2_0, &sp2_1, total_m2, self.model.cfg.span_hd);
            let sp2_proj = backend::linear(&sp2_raw, self.model.w_span2_proj.as_ref().unwrap(), total_m2, 2 * self.model.cfg.span_hd, dt);
            let mut c2_cur = backend::ctx_gate_add_fwd(&c2_up, &c2_up, &sp2_proj, self.model.span2_gate.as_ref().unwrap(), total_m2, dt);

            let mut trunk_ckpt = Vec::new();
            let mut trunk_tapes = Vec::new();
            if self.grad_ckpt {
                trunk_ckpt.reserve(n_trunk);
                for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                    let bal_snap = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                    trunk_ckpt.push((clone_buf(&c2_cur), bal_snap));
                    let (nx, _) = tb.forward(&c2_cur, batch, m2_step, false, Some(n_me + l_idx));
                    c2_cur = nx;
                }
            } else {
                trunk_tapes.reserve(n_trunk);
                for (l_idx, tb) in self.model.trunk_blocks.iter().enumerate() {
                    let (nx, tp) = tb.forward(&c2_cur, batch, m2_step, true, Some(n_me + l_idx));
                    c2_cur = nx;
                    trunk_tapes.push(tp.unwrap());
                }
            }
            let c2_out = c2_cur;

            let subslot2_idx = self.model.subslot2_indices(&route2);
            let p2_buf = Buf::from_slice(&route2.p2_sel);
            let c2_bar = backend::hnet_ema_fwd(&c2_out, &p2_buf, &route2.seq2_offs, batch, dt);
            let c2_bar_dm = backend::linear(&c2_bar, self.model.w_down2.as_ref().unwrap(), total_m2, dt, ks2 * dm);
            let c2_full = backend::gather_rows(&c2_bar_dm, &subslot2_idx, dm);

            let c1_dec0 = backend::vec_scale_add_fwd(&c1_enc, &c2_full, self.model.coarse_scale2.as_ref().unwrap(), total_m1, dm);
            let pos2_emb = backend::embed_lookup(self.model.chunk2_pos_emb.as_ref().unwrap(), &route2.chunk2_pos, dm);
            let mut c1_dec = backend::axpy(&c1_dec0, &pos2_emb, 1.0);

            let mut mid_dec_ckpt = Vec::new();
            let mut mid_dec_tapes = Vec::new();
            if self.grad_ckpt {
                mid_dec_ckpt.reserve(n_md);
                for (l_idx, mb) in self.model.mid_dec_blocks.iter().enumerate() {
                    let bal_snap = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                    mid_dec_ckpt.push((clone_buf(&c1_dec), bal_snap));
                    let (nx, _) = mb.forward(&c1_dec, batch, m1_step, false, Some(n_me + n_trunk + l_idx));
                    c1_dec = nx;
                }
            } else {
                mid_dec_tapes.reserve(n_md);
                for (l_idx, mb) in self.model.mid_dec_blocks.iter().enumerate() {
                    let (nx, tp) = mb.forward(&c1_dec, batch, m1_step, true, Some(n_me + n_trunk + l_idx));
                    c1_dec = nx;
                    mid_dec_tapes.push(tp.unwrap());
                }
            }

            ms_ctx_opt = Some(MultiScaleStage2Ctx {
                dm, ks2, m2_step, total_m2, route2, h_r2_opt, r2_proj8_opt,
                c1_enc, c2_pool_sum, c2_pool_norm, c2_mid, c2_up, sp2_raw, sp2_proj,
                c2_out, p2_buf, c2_bar, subslot2_idx, c2_full,
                mid_enc_ckpt, mid_enc_tapes, trunk_ckpt, trunk_tapes, mid_dec_ckpt, mid_dec_tapes,
            });
            c1_dec
        };

        let subslot_idx = self.model.subslot_indices(&route1);
        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, batch, ds1);
        let c1_bar_dl = backend::linear(&c1_bar, &self.model.w_down, total_m1, ds1, ks * dl);
        let c1_full = backend::gather_rows(&c1_bar_dl, &subslot_idx, dl);

        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_full, &self.model.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.model.chunk_pos_emb, &route1.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let mut x_dec = x_dec_in;
        let mut dec_tapes = Vec::with_capacity(self.model.dec_blocks.len());
        for db in &self.model.dec_blocks {
            let (nx, tp) = FlagshipModel::fwd_local(db, &eraw, &x_dec, batch, seq_len, true);
            x_dec = nx;
            dec_tapes.push(tp.unwrap());
        }

        let out_e_proj = backend::linear(&eraw, &self.model.out_engram_proj, rows, eg_in, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.model.out_engram_gate, rows, dl);
        let h_f = backend::rmsnorm(&x_final, &self.model.norm_f, rows, dl, 1e-6);

        // MDL Uniform-Capped Profit-vs-Toll Router Supervision (Stage-1 + optional Stage-2!)
        self.last_did_route1_sup = false;
        self.last_did_route2_sup = false;
        let do_route_sup = update_router_sup
            && use_toll
            && (seq_len <= 512 || self.step < 240 || (self.step % 4 == 0));

        if do_route_sup {
            backend::lm_logits_surp_into(
                &h_f, &self.model.lm_head, tokens, batch, seq_len, dl, VOCAB_PAD, &mut self.surp_final_scratch,
            );
            let surp_final = &self.surp_final_scratch[..rows];

            self.last_did_route1_sup = true;
            let warm = (self.toll_warmup_frac / 0.15).clamp(0.0, 1.0);
            let eff_l1 = 0.05 * (1.0 - warm) + self.model.cfg.toll_bits * warm;
            let mut d_p4 = vec![0.0f32; rows * 4];
            let (mut gw1, mut gb1, mut gw2, mut gb2) = ([0.0f32; 16 * 7], [0.0f32; 16], [0.0f32; 16], 0.0f32);
            let mut cnt = 0.0f32;

            for bi in 0..batch {
                let base = bi * seq_len;
                let mut s_ema4 = 3.0f32;
                let mut run_l = 0usize;
                for t in 1..(seq_len - 1) {
                    let row = base + t;
                    if route1.fired_mask[row] { run_l = 1; } else { run_l += 1; }
                    let s_bits = surp1_cpu[row] / LN2_F32;
                    s_ema4 = 0.75 * s_ema4 + 0.25 * s_bits;

                    let s_loc1 = (surp1_cpu[row + 1] / LN2_F32).min(MDL_UNIF_CAP_BITS);
                    let s_fin1 = surp_final[row + 1] / LN2_F32;
                    let gain1 = (s_loc1 - s_fin1).max(-1.0);
                    let gain2 = if t + 2 < seq_len {
                        let s_loc2 = (surp1_cpu[row + 2] / LN2_F32).min(MDL_UNIF_CAP_BITS);
                        let s_fin2 = surp_final[row + 2] / LN2_F32;
                        (s_loc2 - s_fin2).max(0.0)
                    } else {
                        0.0
                    };
                    let g_bits = gain1 + 0.5 * gain2;
                    let target_u = (1.0 / (1.0 + (-(g_bits - eff_l1) / 0.14).exp())).clamp(0.002, 0.99);

                    let p4 = &r1_proj4_slice[row * 4..row * 4 + 4];
                    let (feat, h, u_t) = self.model.mlp1.eval(p4, s_bits, s_ema4, (run_l as f32) * 0.0625);
                    let dlogit = u_t - target_u;
                    gb2 += dlogit;
                    for j in 0..16 {
                        gw2[j] += dlogit * h[j];
                        let dz = dlogit * self.model.mlp1.w2[j] * (1.0 - h[j] * h[j]);
                        gb1[j] += dz;
                        let wbase = j * 7;
                        for k in 0..7 { gw1[wbase + k] += dz * feat[k]; }
                        for k in 0..4 { d_p4[row * 4 + k] += dz * self.model.mlp1.w1[wbase + k]; }
                    }
                    cnt += 1.0;
                }
            }
            let inv_n = 1.0 / cnt.max(1.0);
            for v in &mut d_p4 { *v *= inv_n; }
            let d_p4_buf = Buf::from_slice(&d_p4);
            let _ = backend::linear_backward(&d_p4_buf, &h_aux, &self.model.w_route1, &mut self.g_w_route1, rows, dl, 4);
            self.model.mlp1.adam_step(&gw1, &gb1, &gw2, gb2, inv_n, self.step);

            if let Some(ref ms) = ms_ctx_opt {
                if let (Some(ref hr2), Some(ref p8_vec)) = (&ms.h_r2_opt, &ms.r2_proj8_opt) {
                    self.last_did_route2_sup = true;
                    let eff_l2 = 0.06 * (1.0 - warm) + self.model.cfg.toll2_bits * warm;
                    let mut d_p8 = vec![0.0f32; total_m1 * 8];
                    let (mut gw2_1, mut gb2_1, mut gw2_2, mut gb2_2) = ([0.0f32; 16 * 7], [0.0f32; 16], [0.0f32; 16], 0.0f32);
                    let mut cnt2 = 0.0f32;
                    let mlp2_ref = self.model.mlp2.as_ref().unwrap();

                    for bi in 0..batch {
                        let m1_base = bi * m1_step;
                        let n_act1 = route1.n_active[bi];
                        let mut s2_ema = 2.0f32;
                        let mut run2 = 0usize;
                        for m in 1..n_act1.saturating_sub(1) {
                            let slot1 = m1_base + m;
                            if ms.route2.fired2_mask[slot1] { run2 = 1; } else { run2 += 1; }
                            let s2_b = ms.route2.s2_bits_trace[slot1];
                            let d_cos = ms.route2.dcos_trace[slot1];
                            s2_ema = 0.75 * s2_ema + 0.25 * s2_b;

                            let nx_row = (route1.sel_idx[slot1 + 1] as usize).min(rows - 1);
                            let s_loc_nx = (surp1_cpu[nx_row] / LN2_F32).min(MDL_UNIF_CAP_BITS);
                            let s_fin_nx = surp_final[nx_row] / LN2_F32;
                            let g2_bits = (s_loc_nx - s_fin_nx).max(-1.0) + 0.35 * d_cos;
                            let target_u2 = (1.0 / (1.0 + (-(g2_bits - eff_l2) / 0.25).exp())).clamp(0.18, 0.92);

                            let p4_2 = &p8_vec[slot1 * 8..slot1 * 8 + 4];
                            let (feat, h, u2) = mlp2_ref.eval(p4_2, s2_b, s2_ema, (run2 as f32) * 0.125);
                            let dlogit = u2 - target_u2;
                            gb2_2 += dlogit;
                            for j in 0..16 {
                                gw2_2[j] += dlogit * h[j];
                                let dz = dlogit * mlp2_ref.w2[j] * (1.0 - h[j] * h[j]);
                                gb2_1[j] += dz;
                                let wbase = j * 7;
                                for k in 0..7 { gw2_1[wbase + k] += dz * feat[k]; }
                                for k in 0..4 { d_p8[slot1 * 8 + k] += dz * mlp2_ref.w1[wbase + k]; }
                            }
                            cnt2 += 1.0;
                        }
                    }
                    let inv_n2 = 1.0 / cnt2.max(1.0);
                    for v in &mut d_p8 { *v *= inv_n2; }
                    let d_p8_buf = Buf::from_slice(&d_p8);
                    let dhr2 = backend::linear_backward(
                        &d_p8_buf, hr2, self.model.w_route2.as_ref().unwrap(),
                        self.g_w_route2.as_mut().unwrap(), total_m1, ms.dm, 8,
                    );
                    let _ = backend::rmsnorm_backward(
                        &ms.c1_enc, self.model.route2_norm.as_ref().unwrap(), &dhr2,
                        self.g_route2_norm.as_mut().unwrap(), total_m1, ms.dm, 1e-6,
                    );
                    self.model.mlp2.as_mut().unwrap().adam_step(&gw2_1, &gb2_1, &gw2_2, gb2_2, inv_n2, self.step);
                }
            }
            self.push_gpu_routers();
        }

        // Main Cross-Entropy Loss (either full batch reusing cached `lm_logits` or SFT response-masked rows)
        if !defer_loss_read {
            backend::fast_loss_reset();
            backend::loss_reset();
        }
        let (main_loss, dh_f) = if let Some((s_rows, s_tgts)) = scored_override {
            let n_sc = s_rows.len().max(1);
            let h_sc = backend::gather_rows(&h_f, s_rows, dl);
            let (l_cpu, dh_sc) = backend::lm_head_cross_entropy_backward_weighted(
                &h_sc, &self.model.lm_head, s_tgts, &mut self.g_lm_head,
                n_sc, dl, VOCAB_PAD, loss_scale, loss_scale,
            );
            let ml = if cfg!(feature = "cuda") {
                if defer_loss_read { 0.0 } else { backend::loss_read() }
            } else {
                l_cpu
            };
            let mut dh_full = Buf::zeros(rows * dl);
            backend::scatter_add_rows(&dh_sc, s_rows, &mut dh_full, dl);
            (ml, dh_full)
        } else {
            let s = if rows > 0 { loss_scale / (rows as f32) } else { 0.0 };
            let (l_cpu, dh_full) = backend::lm_ce_bwd_reuse(
                &h_f, &self.model.lm_head, targets, &mut self.g_lm_head,
                rows, dl, VOCAB_PAD, VOCAB_PAD, s, s,
            );
            let ml = if cfg!(feature = "cuda") {
                if defer_loss_read { 0.0 } else { backend::fast_loss_read() }
            } else {
                l_cpu
            };
            (ml, dh_full)
        };

        // Aux Byte-Surprisal Head Loss (reuses cached `aux_logits` from `router1_prep_into`!)
        let dh_aux = backend::aux_ce_bwd_from_cached(
            &h_aux, &self.model.w_aux, targets, &mut self.g_w_aux, rows, dl, loss_scale,
        );

        // === Analytical Backward ===
        let dx_final = backend::rmsnorm_backward(&x_final, &self.model.norm_f, &dh_f, &mut self.g_norm_f, rows, dl, 1e-6);
        let (dx_dec_ctx, d_out_e_proj) = backend::ctx_gate_bwd(
            &x_dec, &out_e_proj, &self.model.out_engram_gate, &dx_final, &mut self.g_out_engram_gate, rows, dl,
        );
        let mut dx_dec = backend::axpy(&dx_final, &dx_dec_ctx, 1.0);
        let mut d_eraw = backend::linear_backward(
            &d_out_e_proj, &eraw, &self.model.out_engram_proj, &mut self.g_out_engram_proj, rows, eg_in, dl,
        );

        for idx in (0..self.model.dec_blocks.len()).rev() {
            dx_dec = FlagshipModel::bwd_local(
                &self.model.dec_blocks[idx], &eraw, &dec_tapes[idx], &dx_dec, &mut self.g_dec[idx], &mut d_eraw,
            );
        }
        backend::embed_backward(&dx_dec, &route1.chunk_pos, &mut self.g_chunk_pos_emb, dl);
        let d_c1_full = backend::vec_scale_bwd(
            &c1_full, &self.model.coarse_scale, &dx_dec, &mut self.g_coarse_scale, rows, dl,
        );
        let mut dx_enc = clone_buf(&dx_dec);

        let dx_enc_aux = backend::rmsnorm_backward(&x_enc, &self.model.aux_norm, &dh_aux, &mut self.g_aux_norm, rows, dl, 1e-6);
        if !self.decouple_aux_opt {
            dx_enc = backend::axpy(&dx_enc, &dx_enc_aux, 1.0);
        }

        let mut d_c1_bar_dl = Buf::zeros(total_m1 * ks * dl);
        backend::scatter_add_rows(&d_c1_full, &subslot_idx, &mut d_c1_bar_dl, dl);
        let d_c1_bar = backend::linear_backward_opt_bf16g(
            &d_c1_bar_dl, &c1_bar, &self.model.w_down, &mut self.g_w_down, total_m1, ds1, ks * dl, self.bf16_heavy_g,
        );
        let (dc1_out, _dp1) = backend::hnet_ema_bwd(
            &c1_out, &c1_bar, &p1_buf, &route1.seq_offs, &d_c1_bar, batch, total_m1, ds1,
        );

        // Trunk / Multiscale Stage-1 & Stage-2 analytical backward
        let dc1_in = if let Some(ref ms) = ms_ctx_opt {
            let dm = ms.dm;
            let ks2 = ms.ks2;
            let m2_step = ms.m2_step;
            let total_m2 = ms.total_m2;
            let n_me = self.model.mid_enc_blocks.len();
            let n_md = self.model.mid_dec_blocks.len();

            let mut dc1_dec = dc1_out;
            if self.grad_ckpt {
                for l in (0..n_md).rev() {
                    let mb = &self.model.mid_dec_blocks[l];
                    let (ref x_in_l, bal_snap) = ms.mid_dec_ckpt[l];
                    let post_bal = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                    mb.bal_fam.set(bal_snap[0]); mb.bal_kv.set(bal_snap[1]); mb.bal_tpr.set(bal_snap[2]);
                    let (_re, tp_opt) = mb.forward(x_in_l, batch, m1_step, true, None);
                    mb.bal_fam.set(post_bal[0]); mb.bal_kv.set(post_bal[1]); mb.bal_tpr.set(post_bal[2]);
                    dc1_dec = mb.backward(&dc1_dec, &tp_opt.unwrap(), &mut self.g_mid_dec[l]);
                }
            } else {
                for l in (0..n_md).rev() {
                    dc1_dec = self.model.mid_dec_blocks[l].backward(&dc1_dec, &ms.mid_dec_tapes[l], &mut self.g_mid_dec[l]);
                }
            }

            backend::embed_backward(&dc1_dec, &ms.route2.chunk2_pos, self.g_chunk2_pos_emb.as_mut().unwrap(), dm);
            let d_c2_full = backend::vec_scale_bwd(
                &ms.c2_full, self.model.coarse_scale2.as_ref().unwrap(), &dc1_dec,
                self.g_coarse_scale2.as_mut().unwrap(), total_m1, dm,
            );
            let mut dc1_enc = clone_buf(&dc1_dec);

            let mut d_c2_bar_dm = Buf::zeros(total_m2 * ks2 * dm);
            backend::scatter_add_rows(&d_c2_full, &ms.subslot2_idx, &mut d_c2_bar_dm, dm);
            let d_c2_bar = backend::linear_backward_opt_bf16g(
                &d_c2_bar_dm, &ms.c2_bar, self.model.w_down2.as_ref().unwrap(),
                self.g_w_down2.as_mut().unwrap(), total_m2, dt, ks2 * dm, self.bf16_heavy_g,
            );
            let (mut dc2_cur, _dp2) = backend::hnet_ema_bwd(
                &ms.c2_out, &ms.c2_bar, &ms.p2_buf, &ms.route2.seq2_offs, &d_c2_bar, batch, total_m2, dt,
            );

            if self.grad_ckpt {
                for l in (0..n_trunk).rev() {
                    let tb = &self.model.trunk_blocks[l];
                    let (ref x_in_l, bal_snap) = ms.trunk_ckpt[l];
                    let post_bal = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                    tb.bal_fam.set(bal_snap[0]); tb.bal_kv.set(bal_snap[1]); tb.bal_tpr.set(bal_snap[2]);
                    let (_re, tp_opt) = tb.forward(x_in_l, batch, m2_step, true, None);
                    tb.bal_fam.set(post_bal[0]); tb.bal_kv.set(post_bal[1]); tb.bal_tpr.set(post_bal[2]);
                    dc2_cur = tb.backward(&dc2_cur, &tp_opt.unwrap(), &mut self.g_trunk[l]);
                }
            } else {
                for l in (0..n_trunk).rev() {
                    dc2_cur = self.model.trunk_blocks[l].backward(&dc2_cur, &ms.trunk_tapes[l], &mut self.g_trunk[l]);
                }
            }

            let (dc2_up_g, dsp2_proj) = backend::ctx_gate_bwd(
                &ms.c2_up, &ms.sp2_proj, self.model.span2_gate.as_ref().unwrap(), &dc2_cur,
                self.g_span2_gate.as_mut().unwrap(), total_m2, dt,
            );
            let dc2_up = backend::axpy(&dc2_cur, &dc2_up_g, 1.0);
            let dsp2_raw = backend::linear_backward(
                &dsp2_proj, &ms.sp2_raw, self.model.w_span2_proj.as_ref().unwrap(),
                self.g_w_span2_proj.as_mut().unwrap(), total_m2, 2 * self.model.cfg.span_hd, dt,
            );
            let (dsp2_0, dsp2_1) = backend::split_halves(&dsp2_raw, total_m2, self.model.cfg.span_hd);
            backend::scatter_add_rows(&dsp2_0, &ms.route2.span2_h0, &mut self.g_span2_tables[0], self.model.cfg.span_hd);
            backend::scatter_add_rows(&dsp2_1, &ms.route2.span2_h1, &mut self.g_span2_tables[1], self.model.cfg.span_hd);

            let dc2_mid = backend::linear_backward_opt_bf16g(
                &dc2_up, &ms.c2_mid, self.model.w_up2.as_ref().unwrap(),
                self.g_w_up2.as_mut().unwrap(), total_m2, dm, dt, self.bf16_heavy_g,
            );
            let dc2_pool_norm = backend::vec_scale_bwd(
                &ms.c2_pool_norm, self.model.pool2_scale.as_ref().unwrap(), &dc2_mid,
                self.g_pool2_scale.as_mut().unwrap(), total_m2, dm,
            );
            let dc2_bnd = dc2_mid;
            let dc2_pool_active = backend::rmsnorm_backward(
                &ms.c2_pool_sum, self.model.pool2_norm.as_ref().unwrap(), &dc2_pool_norm,
                self.g_pool2_norm.as_mut().unwrap(), total_m2, dm, 1e-6,
            );
            let mut dc2_pool_pad = Buf::zeros((total_m2 + 1) * dm);
            dc2_pool_pad.copy_range_from(0, &dc2_pool_active, 0, total_m2 * dm);
            let dc1_from_pool = backend::gather_rows(&dc2_pool_pad, &ms.route2.pool2_dst, dm);
            dc1_enc = backend::axpy(&dc1_enc, &dc1_from_pool, 1.0);
            backend::scatter_add_rows(&dc2_bnd, &ms.route2.sel2_idx, &mut dc1_enc, dm);

            if self.grad_ckpt {
                for l in (0..n_me).rev() {
                    let mb = &self.model.mid_enc_blocks[l];
                    let (ref x_in_l, bal_snap) = ms.mid_enc_ckpt[l];
                    let post_bal = [mb.bal_fam.get(), mb.bal_kv.get(), mb.bal_tpr.get()];
                    mb.bal_fam.set(bal_snap[0]); mb.bal_kv.set(bal_snap[1]); mb.bal_tpr.set(bal_snap[2]);
                    let (_re, tp_opt) = mb.forward(x_in_l, batch, m1_step, true, None);
                    mb.bal_fam.set(post_bal[0]); mb.bal_kv.set(post_bal[1]); mb.bal_tpr.set(post_bal[2]);
                    dc1_enc = mb.backward(&dc1_enc, &tp_opt.unwrap(), &mut self.g_mid_enc[l]);
                }
            } else {
                for l in (0..n_me).rev() {
                    dc1_enc = self.model.mid_enc_blocks[l].backward(&dc1_enc, &ms.mid_enc_tapes[l], &mut self.g_mid_enc[l]);
                }
            }
            dc1_enc
        } else {
            let mut dc_cur = dc1_out;
            if self.grad_ckpt {
                for l in (0..n_trunk).rev() {
                    let tb = &self.model.trunk_blocks[l];
                    let (ref x_in_l, bal_snap) = ckpt_inputs_1s[l];
                    let post_bal = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                    tb.bal_fam.set(bal_snap[0]);
                    tb.bal_kv.set(bal_snap[1]);
                    tb.bal_tpr.set(bal_snap[2]);
                    let (_re_out, tp_opt) = tb.forward(x_in_l, batch, m1_step, true, None);
                    tb.bal_fam.set(post_bal[0]);
                    tb.bal_kv.set(post_bal[1]);
                    tb.bal_tpr.set(post_bal[2]);
                    dc_cur = tb.backward(&dc_cur, &tp_opt.unwrap(), &mut self.g_trunk[l]);
                }
            } else {
                for l in (0..n_trunk).rev() {
                    dc_cur = self.model.trunk_blocks[l].backward(&dc_cur, &full_tapes_1s[l], &mut self.g_trunk[l]);
                }
            }
            dc_cur
        };

        let (dc1_up_g, ds_proj) = backend::ctx_gate_bwd(
            &c1_up, &s_proj, &self.model.span_gate, &dc1_in, &mut self.g_span_gate, total_m1, ds1,
        );
        let dc1_up = backend::axpy(&dc1_in, &dc1_up_g, 1.0);
        let ds_raw = backend::linear_backward(
            &ds_proj, &s_raw, &self.model.w_span_proj, &mut self.g_w_span_proj, total_m1, 2 * self.model.cfg.span_hd, ds1,
        );
        let (ds0, ds1_h) = backend::split_halves(&ds_raw, total_m1, self.model.cfg.span_hd);
        backend::scatter_add_rows(&ds0, &route1.span_h0, &mut self.g_span_tables[0], self.model.cfg.span_hd);
        backend::scatter_add_rows(&ds1_h, &route1.span_h1, &mut self.g_span_tables[1], self.model.cfg.span_hd);

        let dc1_byte = backend::linear_backward_opt_bf16g(
            &dc1_up, &c1_byte, &self.model.w_up, &mut self.g_w_up, total_m1, dl, ds1, self.bf16_heavy_g,
        );
        let dc1_pool_norm = backend::vec_scale_bwd(
            &c1_pool_norm, &self.model.pool_scale, &dc1_byte, &mut self.g_pool_scale, total_m1, dl,
        );
        let dc1_bnd = dc1_byte;
        let dc1_pool_active = backend::rmsnorm_backward(
            &c1_pool_sum, &self.model.pool_norm, &dc1_pool_norm, &mut self.g_pool_norm, total_m1, dl, 1e-6,
        );
        let mut dc1_pool_pad = Buf::zeros((total_m1 + 1) * dl);
        dc1_pool_pad.copy_range_from(0, &dc1_pool_active, 0, total_m1 * dl);
        let dx_from_pool = backend::gather_rows(&dc1_pool_pad, &route1.pool_dst, dl);
        dx_enc = backend::axpy(&dx_enc, &dx_from_pool, 1.0);
        backend::scatter_add_rows(&dc1_bnd, &route1.sel_idx, &mut dx_enc, dl);

        let dx0 = FlagshipModel::bwd_local(&self.model.enc_block, &eraw, &enc_tape, &dx_enc, &mut self.g_enc, &mut d_eraw);
        backend::engram4_scatter_add_4tbl_staged(
            &mut self.g_engram_tables, tokens, &d_eraw, batch, seq_len, self.model.cfg.engram_hd, self.model.cfg.engram_slots,
        );
        backend::embed_bwd_staged(&dx0, tokens, &mut self.g_emb, rows, dl, IN_VOCAB);

        main_loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step_opt_ex(lr, wd, grad_scale, max_grad_norm, true)
    }

    pub fn step_opt_ex(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32, read_gnorm: bool) -> f32 {
        self.step += 1;
        let s = self.step;
        self.model.sync_and_update_moe_balances();

        let (dtau, psi_0, psi_1) = if self.rc_muon {
            let dt = ((self.last_step_bytes.max(1) as f32) / (self.ref_step_bytes.max(1) as f32)).clamp(0.25, 16.0);
            self.tau_data_cum += dt as f64;
            let c1 = self.last_c1_bytes.clamp(1.0, 32.0);
            let c2 = if self.model.cfg.is_multiscale() { self.last_c2_bytes.clamp(c1, 64.0) } else { c1 };
            let p1 = if self.model.cfg.is_multiscale() { (c2 / c1).powf(0.22).clamp(1.0, 1.35) } else { 1.0 };
            let p0 = c2.powf(0.16).clamp(1.0, 1.45);
            (dt, p0, p1)
        } else {
            (1.0f32, 1.0f32, 1.0f32)
        };
        let lr_s0_ffn = lr * psi_0;
        let lr_s1_mid = lr * psi_1;

        #[cfg(feature = "cuda")]
        {
            self.opt_scratch.clear_step();
            {
                let gh = self.bf16_heavy_g;
                let mut main_f32: Vec<&Buf> = Vec::with_capacity(256);
                main_f32.push(&self.g_emb);
                for g in &self.g_engram_tables { main_f32.push(g); }
                for g in &self.g_span_tables { main_f32.push(g); }
                for g in &self.g_span2_tables { main_f32.push(g); }
                self.g_enc.collect(&mut main_f32);
                if !self.decouple_aux_opt {
                    main_f32.extend([&self.g_aux_norm, &self.g_w_aux]);
                }
                main_f32.extend([
                    &self.g_w_span_proj, &self.g_span_gate, &self.g_pool_norm, &self.g_pool_scale,
                    &self.g_coarse_scale, &self.g_chunk_pos_emb,
                ]);
                for opt in [
                    &self.g_w_span2_proj, &self.g_span2_gate, &self.g_pool2_norm, &self.g_pool2_scale,
                    &self.g_coarse_scale2, &self.g_chunk2_pos_emb,
                ] {
                    if let Some(ref b) = opt { main_f32.push(b); }
                }
                for dg in &self.g_dec { dg.collect(&mut main_f32); }
                main_f32.extend([&self.g_out_engram_proj, &self.g_out_engram_gate, &self.g_norm_f, &self.g_lm_head]);
                for b in main_f32 {
                    self.opt_scratch.main_g_ptrs.push(b.as_ptr());
                    self.opt_scratch.main_g_lens.push(b.len() as i32);
                }
                for (gb, wb) in [(&self.g_w_up, &self.model.w_up), (&self.g_w_down, &self.model.w_down)] {
                    self.opt_scratch.main_g_ptrs.push(gb.as_ptr());
                    self.opt_scratch.main_g_lens.push(if gh { -(wb.len() as i32) } else { gb.len() as i32 });
                }
                for (g_opt, w_opt) in [(&self.g_w_up2, &self.model.w_up2), (&self.g_w_down2, &self.model.w_down2)] {
                    if let (Some(gb), Some(wb)) = (g_opt, w_opt) {
                        self.opt_scratch.main_g_ptrs.push(gb.as_ptr());
                        self.opt_scratch.main_g_lens.push(if gh { -(wb.len() as i32) } else { gb.len() as i32 });
                    }
                }
                for (mg, mb) in self.g_mid_enc.iter().zip(&self.model.mid_enc_blocks) {
                    mg.push_norm_descs(mb, &mut self.opt_scratch.main_g_ptrs, &mut self.opt_scratch.main_g_lens);
                }
                for (tg, tb) in self.g_trunk.iter().zip(&self.model.trunk_blocks) {
                    tg.push_norm_descs(tb, &mut self.opt_scratch.main_g_ptrs, &mut self.opt_scratch.main_g_lens);
                }
                for (mg, mb) in self.g_mid_dec.iter().zip(&self.model.mid_dec_blocks) {
                    mg.push_norm_descs(mb, &mut self.opt_scratch.main_g_ptrs, &mut self.opt_scratch.main_g_lens);
                }
                if self.decouple_aux_opt {
                    self.opt_scratch.aux_g_ptrs.extend([self.g_aux_norm.as_ptr(), self.g_w_aux.as_ptr()]);
                    self.opt_scratch.aux_g_lens.extend([self.g_aux_norm.len() as i32, self.g_w_aux.len() as i32]);
                }
            }

            let norm_sq_dev = backend::multi_grad_norm2_ptrs(
                &self.opt_scratch.main_g_ptrs,
                &self.opt_scratch.main_g_lens,
                &self.opt_scratch.aux_g_ptrs,
                &self.opt_scratch.aux_g_lens,
            );

            let sc = &mut self.opt_scratch;
            sc.push_1d(&mut self.o_emb, &mut self.model.tok_emb, &self.g_emb, lr * 2.0, 0.0, 0);
            for i in 0..self.model.engram_tables.len() {
                sc.push_1d(&mut self.o_engram[i], &mut self.model.engram_tables[i], &self.g_engram_tables[i], lr * 3.5, 0.005, 0);
            }
            for i in 0..self.model.span_tables.len() {
                sc.push_1d(&mut self.o_span[i], &mut self.model.span_tables[i], &self.g_span_tables[i], lr * 3.5, 0.005, 0);
            }
            for i in 0..self.model.span2_tables.len() {
                sc.push_1d(&mut self.o_span2[i], &mut self.model.span2_tables[i], &self.g_span2_tables[i], lr * 3.5, 0.005, 0);
            }
            sc.push_local_ex(&mut self.o_enc, &mut self.model.enc_block, &self.g_enc, lr, lr_s0_ffn, wd);

            if self.decouple_aux_opt {
                let lr_aux = (lr * 4.0).max(2.0e-3);
                sc.push_1d(&mut self.o_aux_norm, &mut self.model.aux_norm, &self.g_aux_norm, lr_aux, 0.0, 1);
                sc.push_2d(&mut self.o_w_aux, &mut self.model.w_aux, &self.g_w_aux, lr_aux, wd, 1);
            } else {
                sc.push_1d(&mut self.o_aux_norm, &mut self.model.aux_norm, &self.g_aux_norm, lr, 0.0, 0);
                sc.push_2d(&mut self.o_w_aux, &mut self.model.w_aux, &self.g_w_aux, lr * 2.0, wd, 0);
            }
            if self.last_did_route1_sup {
                sc.push_1d(&mut self.o_w_route1, &mut self.model.w_route1, &self.g_w_route1, lr * 5.0, 0.01, 2);
            }

            let gh = self.bf16_heavy_g;
            sc.push_2d(&mut self.o_w_span_proj, &mut self.model.w_span_proj, &self.g_w_span_proj, lr_s0_ffn, wd, 0);
            sc.push_1d(&mut self.o_span_gate, &mut self.model.span_gate, &self.g_span_gate, lr, 0.0, 0);
            sc.push_1d(&mut self.o_pool_norm, &mut self.model.pool_norm, &self.g_pool_norm, lr, 0.0, 0);
            sc.push_1d(&mut self.o_pool_scale, &mut self.model.pool_scale, &self.g_pool_scale, lr, 0.0, 0);
            sc.push_2d_ex(&mut self.o_w_up, &mut self.model.w_up, &self.g_w_up, lr_s0_ffn, wd, 0, gh);

            if self.model.cfg.is_multiscale() {
                for i in 0..self.model.mid_enc_blocks.len() {
                    sc.push_trunk(&mut self.o_mid_enc[i], &mut self.model.mid_enc_blocks[i], &self.g_mid_enc[i], lr_s1_mid, wd);
                }
                if self.last_did_route2_sup {
                    sc.push_1d(
                        self.o_route2_norm.as_mut().unwrap(),
                        self.model.route2_norm.as_mut().unwrap(),
                        self.g_route2_norm.as_ref().unwrap(),
                        lr * 3.0, 0.0, 2,
                    );
                    sc.push_1d(
                        self.o_w_route2.as_mut().unwrap(),
                        self.model.w_route2.as_mut().unwrap(),
                        self.g_w_route2.as_ref().unwrap(),
                        lr * 5.0, 0.01, 2,
                    );
                }
                sc.push_2d(
                    self.o_w_span2_proj.as_mut().unwrap(),
                    self.model.w_span2_proj.as_mut().unwrap(),
                    self.g_w_span2_proj.as_ref().unwrap(),
                    lr_s1_mid, wd, 0,
                );
                sc.push_1d(
                    self.o_span2_gate.as_mut().unwrap(),
                    self.model.span2_gate.as_mut().unwrap(),
                    self.g_span2_gate.as_ref().unwrap(),
                    lr_s1_mid, 0.0, 0,
                );
                sc.push_1d(
                    self.o_pool2_norm.as_mut().unwrap(),
                    self.model.pool2_norm.as_mut().unwrap(),
                    self.g_pool2_norm.as_ref().unwrap(),
                    lr_s1_mid, 0.0, 0,
                );
                sc.push_1d(
                    self.o_pool2_scale.as_mut().unwrap(),
                    self.model.pool2_scale.as_mut().unwrap(),
                    self.g_pool2_scale.as_ref().unwrap(),
                    lr_s1_mid, 0.0, 0,
                );
                sc.push_2d_ex(
                    self.o_w_up2.as_mut().unwrap(),
                    self.model.w_up2.as_mut().unwrap(),
                    self.g_w_up2.as_ref().unwrap(),
                    lr_s1_mid, wd, 0, gh,
                );
                sc.push_2d_ex(
                    self.o_w_down2.as_mut().unwrap(),
                    self.model.w_down2.as_mut().unwrap(),
                    self.g_w_down2.as_ref().unwrap(),
                    lr_s1_mid, wd, 0, gh,
                );
                sc.push_1d(
                    self.o_coarse_scale2.as_mut().unwrap(),
                    self.model.coarse_scale2.as_mut().unwrap(),
                    self.g_coarse_scale2.as_ref().unwrap(),
                    lr_s1_mid, 0.0, 0,
                );
                sc.push_1d(
                    self.o_chunk2_pos_emb.as_mut().unwrap(),
                    self.model.chunk2_pos_emb.as_mut().unwrap(),
                    self.g_chunk2_pos_emb.as_ref().unwrap(),
                    lr_s1_mid * 2.0, 0.0, 0,
                );
                for i in 0..self.model.mid_dec_blocks.len() {
                    sc.push_trunk(&mut self.o_mid_dec[i], &mut self.model.mid_dec_blocks[i], &self.g_mid_dec[i], lr_s1_mid, wd);
                }
            }

            sc.push_2d_ex(&mut self.o_w_down, &mut self.model.w_down, &self.g_w_down, lr_s0_ffn, wd, 0, gh);
            sc.push_1d(&mut self.o_coarse_scale, &mut self.model.coarse_scale, &self.g_coarse_scale, lr, 0.0, 0);
            sc.push_1d(&mut self.o_chunk_pos_emb, &mut self.model.chunk_pos_emb, &self.g_chunk_pos_emb, lr * 2.0, 0.0, 0);

            for i in 0..self.model.trunk_blocks.len() {
                sc.push_trunk(&mut self.o_trunk[i], &mut self.model.trunk_blocks[i], &self.g_trunk[i], lr, wd);
            }
            for i in 0..self.model.dec_blocks.len() {
                sc.push_local_ex(&mut self.o_dec[i], &mut self.model.dec_blocks[i], &self.g_dec[i], lr, lr_s0_ffn, wd);
            }
            sc.push_2d(&mut self.o_out_engram_proj, &mut self.model.out_engram_proj, &self.g_out_engram_proj, lr_s0_ffn, wd, 0);
            sc.push_1d(&mut self.o_out_engram_gate, &mut self.model.out_engram_gate, &self.g_out_engram_gate, lr, 0.0, 0);
            sc.push_1d(&mut self.o_norm_f, &mut self.model.norm_f, &self.g_norm_f, lr, 0.0, 0);
            sc.push_2d(&mut self.o_lm_head, &mut self.model.lm_head, &self.g_lm_head, lr * 2.0, wd, 0);

            if self.rc_muon {
                let lr_dt = dtau.powf(0.68);
                for d in &mut sc.adam_descs {
                    if d.use_aux_norm == 0 {
                        // Quasi-ballistic EMA step scaling + exact data-clock invariant decoupled weight decay
                        let wd_orig = d.wd;
                        d.lr *= lr_dt;
                        if wd_orig > 0.0 {
                            d.wd = wd_orig * (dtau / lr_dt);
                        }
                    }
                }
                let b1_adam = 0.90f32.powf(dtau).clamp(0.45, 0.95);
                let b2_adam = 0.95f32.powf(dtau).clamp(0.55, 0.995);
                let bc1_adam = (1.0 - 0.90f64.powf(self.tau_data_cum)).max(1e-6) as f32;
                let bc2_adam = (1.0 - 0.95f64.powf(self.tau_data_cum)).max(1e-6) as f32;
                backend::multi_adamw_clipped_bc(
                    &sc.adam_descs,
                    norm_sq_dev,
                    b1_adam,
                    b2_adam,
                    1e-8,
                    bc1_adam,
                    bc2_adam,
                    grad_scale,
                    max_grad_norm,
                    AUX_LOSS_WEIGHT,
                    1.0,
                );
                backend::rc_muon_reset_telemetry();
                let wd_base_nm_lr = lr * 6.0;
                for grp in &sc.nm_groups {
                    if !grp.p_ptrs.is_empty() {
                        backend::rc_muon_step_batched_clipped_ex(
                            &grp.p_ptrs,
                            &grp.g_ptrs,
                            &grp.m_ptrs,
                            &grp.v_ptrs,
                            grp.rows,
                            grp.cols,
                            grp.lr,
                            wd_base_nm_lr,
                            grp.wd,
                            dtau,
                            norm_sq_dev,
                            grad_scale,
                            max_grad_norm,
                            grp.g_is_bf16,
                            grp.m_is_bf16,
                        );
                    }
                }
                if read_gnorm {
                    self.last_rc_telem = backend::rc_muon_read_telemetry();
                }
            } else {
                backend::multi_adamw_clipped(
                    &sc.adam_descs,
                    norm_sq_dev,
                    0.9,
                    0.95,
                    1e-8,
                    s,
                    grad_scale,
                    max_grad_norm,
                    AUX_LOSS_WEIGHT,
                    1.0,
                );
                for grp in &sc.nm_groups {
                    if !grp.p_ptrs.is_empty() {
                        backend::normuon_step_batched_clipped_ex(
                            &grp.p_ptrs,
                            &grp.g_ptrs,
                            &grp.m_ptrs,
                            &grp.v_ptrs,
                            grp.rows,
                            grp.cols,
                            grp.lr,
                            grp.wd,
                            s,
                            norm_sq_dev,
                            grad_scale,
                            max_grad_norm,
                            grp.g_is_bf16,
                            grp.m_is_bf16,
                        );
                    }
                }
            }
            backend::invalidate_multi_w_cache();
            if read_gnorm {
                backend::read_grad_norm2(grad_scale).0
            } else {
                0.0
            }
        }

        #[cfg(not(feature = "cuda"))]
        {
            let _ = read_gnorm;
            let mut all_g: Vec<&Buf> = Vec::with_capacity(512);
            all_g.push(&self.g_emb);
            for g in &self.g_engram_tables { all_g.push(g); }
            for g in &self.g_span_tables { all_g.push(g); }
            for g in &self.g_span2_tables { all_g.push(g); }
            self.g_enc.collect(&mut all_g);
            if !self.decouple_aux_opt {
                all_g.extend([&self.g_aux_norm, &self.g_w_aux]);
            }
            all_g.extend([
                &self.g_w_span_proj, &self.g_span_gate, &self.g_pool_norm, &self.g_pool_scale,
                &self.g_w_up, &self.g_w_down, &self.g_coarse_scale, &self.g_chunk_pos_emb,
            ]);
            for mg in &self.g_mid_enc { mg.collect(&mut all_g); }
            for opt in [
                &self.g_w_span2_proj, &self.g_span2_gate, &self.g_pool2_norm, &self.g_pool2_scale,
                &self.g_w_up2, &self.g_w_down2, &self.g_coarse_scale2, &self.g_chunk2_pos_emb,
            ] {
                if let Some(ref b) = opt { all_g.push(b); }
            }
            for tg in &self.g_trunk { tg.collect(&mut all_g); }
            for mg in &self.g_mid_dec { mg.collect(&mut all_g); }
            for dg in &self.g_dec { dg.collect(&mut all_g); }
            all_g.extend([&self.g_out_engram_proj, &self.g_out_engram_gate, &self.g_norm_f, &self.g_lm_head]);

            let gnorm = backend::global_grad_norm(&all_g, grad_scale);
            let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm { max_grad_norm / gnorm } else { 1.0 };
            let eff = grad_scale * clip;

            self.o_emb.step(&mut self.model.tok_emb, &self.g_emb, lr * 2.0, 0.0, s, eff);
            for i in 0..self.model.engram_tables.len() {
                self.o_engram[i].step(&mut self.model.engram_tables[i], &self.g_engram_tables[i], lr * 3.5, 0.005, s, eff);
            }
            for i in 0..self.model.span_tables.len() {
                self.o_span[i].step(&mut self.model.span_tables[i], &self.g_span_tables[i], lr * 3.5, 0.005, s, eff);
            }
            for i in 0..self.model.span2_tables.len() {
                self.o_span2[i].step(&mut self.model.span2_tables[i], &self.g_span2_tables[i], lr * 3.5, 0.005, s, eff);
            }
            self.o_enc.step(&mut self.model.enc_block, &self.g_enc, lr, wd, s, eff);

            if self.decouple_aux_opt {
                let aux_gn = (backend::global_grad_norm(&[&self.g_aux_norm, &self.g_w_aux], grad_scale) / AUX_LOSS_WEIGHT).max(1e-6);
                let aux_clip = if aux_gn > 1.0 { 1.0 / aux_gn } else { 1.0 };
                let eff_aux = (grad_scale / AUX_LOSS_WEIGHT) * aux_clip;
                let lr_aux = (lr * 4.0).max(2.0e-3);
                self.o_aux_norm.step(&mut self.model.aux_norm, &self.g_aux_norm, lr_aux, 0.0, s, eff_aux);
                self.o_w_aux.step(&mut self.model.w_aux, &self.g_w_aux, lr_aux, wd, s, eff_aux);
            } else {
                self.o_aux_norm.step(&mut self.model.aux_norm, &self.g_aux_norm, lr, 0.0, s, eff);
                self.o_w_aux.step(&mut self.model.w_aux, &self.g_w_aux, lr * 2.0, wd, s, eff);
            }
            if self.last_did_route1_sup {
                self.o_w_route1.step(&mut self.model.w_route1, &self.g_w_route1, lr * 5.0, 0.01, s, 1.0);
            }

            self.o_w_span_proj.step(&mut self.model.w_span_proj, &self.g_w_span_proj, lr, wd, s, eff);
            self.o_span_gate.step(&mut self.model.span_gate, &self.g_span_gate, lr, 0.0, s, eff);
            self.o_pool_norm.step(&mut self.model.pool_norm, &self.g_pool_norm, lr, 0.0, s, eff);
            self.o_pool_scale.step(&mut self.model.pool_scale, &self.g_pool_scale, lr, 0.0, s, eff);
            self.o_w_up.step(&mut self.model.w_up, &self.g_w_up, lr, wd, s, eff);

            if self.model.cfg.is_multiscale() {
                for i in 0..self.model.mid_enc_blocks.len() {
                    self.o_mid_enc[i].step_non_batched(&mut self.model.mid_enc_blocks[i], &self.g_mid_enc[i], lr, wd, s, eff, false);
                }
                if self.last_did_route2_sup {
                    self.o_route2_norm.as_mut().unwrap().step(
                        self.model.route2_norm.as_mut().unwrap(), self.g_route2_norm.as_ref().unwrap(), lr * 3.0, 0.0, s, 1.0,
                    );
                    self.o_w_route2.as_mut().unwrap().step(
                        self.model.w_route2.as_mut().unwrap(), self.g_w_route2.as_ref().unwrap(), lr * 5.0, 0.01, s, 1.0,
                    );
                }
                self.o_w_span2_proj.as_mut().unwrap().step(
                    self.model.w_span2_proj.as_mut().unwrap(), self.g_w_span2_proj.as_ref().unwrap(), lr, wd, s, eff,
                );
                self.o_span2_gate.as_mut().unwrap().step(
                    self.model.span2_gate.as_mut().unwrap(), self.g_span2_gate.as_ref().unwrap(), lr, 0.0, s, eff,
                );
                self.o_pool2_norm.as_mut().unwrap().step(
                    self.model.pool2_norm.as_mut().unwrap(), self.g_pool2_norm.as_ref().unwrap(), lr, 0.0, s, eff,
                );
                self.o_pool2_scale.as_mut().unwrap().step(
                    self.model.pool2_scale.as_mut().unwrap(), self.g_pool2_scale.as_ref().unwrap(), lr, 0.0, s, eff,
                );
                self.o_w_up2.as_mut().unwrap().step(
                    self.model.w_up2.as_mut().unwrap(), self.g_w_up2.as_ref().unwrap(), lr, wd, s, eff,
                );
                self.o_w_down2.as_mut().unwrap().step(
                    self.model.w_down2.as_mut().unwrap(), self.g_w_down2.as_ref().unwrap(), lr, wd, s, eff,
                );
                self.o_coarse_scale2.as_mut().unwrap().step(
                    self.model.coarse_scale2.as_mut().unwrap(), self.g_coarse_scale2.as_ref().unwrap(), lr, 0.0, s, eff,
                );
                self.o_chunk2_pos_emb.as_mut().unwrap().step(
                    self.model.chunk2_pos_emb.as_mut().unwrap(), self.g_chunk2_pos_emb.as_ref().unwrap(), lr * 2.0, 0.0, s, eff,
                );
                for i in 0..self.model.mid_dec_blocks.len() {
                    self.o_mid_dec[i].step_non_batched(&mut self.model.mid_dec_blocks[i], &self.g_mid_dec[i], lr, wd, s, eff, false);
                }
            }

            self.o_w_down.step(&mut self.model.w_down, &self.g_w_down, lr, wd, s, eff);
            self.o_coarse_scale.step(&mut self.model.coarse_scale, &self.g_coarse_scale, lr, 0.0, s, eff);
            self.o_chunk_pos_emb.step(&mut self.model.chunk_pos_emb, &self.g_chunk_pos_emb, lr * 2.0, 0.0, s, eff);

            for i in 0..self.model.trunk_blocks.len() {
                self.o_trunk[i].step_non_batched(&mut self.model.trunk_blocks[i], &self.g_trunk[i], lr, wd, s, eff, false);
            }
            for i in 0..self.model.dec_blocks.len() {
                self.o_dec[i].step(&mut self.model.dec_blocks[i], &self.g_dec[i], lr, wd, s, eff);
            }
            self.o_out_engram_proj.step(&mut self.model.out_engram_proj, &self.g_out_engram_proj, lr, wd, s, eff);
            self.o_out_engram_gate.step(&mut self.model.out_engram_gate, &self.g_out_engram_gate, lr, 0.0, s, eff);
            self.o_norm_f.step(&mut self.model.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
            self.o_lm_head.step(&mut self.model.lm_head, &self.g_lm_head, lr * 2.0, wd, s, eff);
            gnorm
        }
    }
}

// =============================================================================
// 8. True O(1)-Memory, Zero-PCIe GPU-Resident Streaming & Multi-Byte Speculative Engine
// =============================================================================

const AUX_ROUTE_PAD: usize = 264;
const B_PREFILL: usize = 2048;

struct LocalStreamState {
    w_attn_all: Buf,   // [p_stride * dim] pre-concatenated `[qkv_w (3d); ks_w (nh); gate_w (nh); pad_to_8]`
    p_stride: usize,
    canon_ring: Buf,   // [16 * dim] rollback-safe 16-slot ring indexed by `pos & 15`
    prev_qn_ring: Buf, // [16 * dim] rollback-safe 16-slot ring indexed by `pos & 15`
    k_ring: Buf,       // [ring_cap * dim] where `ring_cap = swa_window + 16`
    v_ring: Buf,       // [ring_cap * dim]
    ring_cap: usize,
}

impl LocalStreamState {
    fn new(b: &LocalBlock) -> Self {
        let d = b.dim;
        let nh = b.n_heads;
        let p_stride = ((3 * d + 2 * nh) + 7) & !7;
        let mut w_attn_all = Buf::zeros(p_stride * d);
        w_attn_all.copy_range_from(0, &b.qkv_w, 0, 3 * d * d);
        w_attn_all.copy_range_from(3 * d * d, &b.ks_w, 0, nh * d);
        w_attn_all.copy_range_from((3 * d + nh) * d, &b.gate_w, 0, nh * d);
        let ring_cap = b.swa_window.max(1) + 16;
        Self {
            w_attn_all,
            p_stride,
            canon_ring: Buf::zeros(16 * d),
            prev_qn_ring: Buf::zeros(16 * d),
            k_ring: Buf::zeros(ring_cap * d),
            v_ring: Buf::zeros(ring_cap * d),
            ring_cap,
        }
    }

    /// Runs `rows` causal steps starting at `start_pos` 100% on GPU:
    /// - `rows <= 16`: rollback-safe ring path (`ring_cap = win + 16`) for 1-byte & speculative decode (`spec_k <= 8`).
    /// - `rows > 16`: fully parallel multi-block prefill path across up to `B_PREFILL = 2048` rows in one sweep!
    fn step_rows(&mut self, b: &LocalBlock, eraw: &Buf, x_in: &Buf, start_pos: usize, rows: usize) -> Buf {
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;
        let win = b.swa_window;

        let h1_buf = backend::rmsnorm(x_in, &b.norm1, rows, d, 1e-6);
        let proj_all = backend::linear(&h1_buf, &self.w_attn_all, rows, d, self.p_stride);

        let (c4, attn_comb) = if rows <= 16 {
            let (c4, q_rope, g_swa) = backend::flagship_local_fused_prep_ring(
                &h1_buf,
                &proj_all,
                &b.q_norm,
                &b.k_norm,
                &b.canon_w,
                &mut self.canon_ring,
                &mut self.prev_qn_ring,
                &mut self.k_ring,
                &mut self.v_ring,
                start_pos,
                rows,
                d,
                nh,
                hd,
                self.p_stride,
                self.ring_cap,
                1e-6,
            );
            let (ac, _) = backend::flagship_ring_sdpa_gated(
                &q_rope,
                &self.k_ring,
                &self.v_ring,
                Some(&g_swa),
                start_pos,
                rows,
                nh,
                hd,
                win,
                self.ring_cap,
                false,
            );
            (c4, ac)
        } else {
            let pcnt = start_pos.min(win.saturating_sub(1));
            let (c4, q_rope, ke, ve, g_swa) = backend::flagship_local_prefill_ring(
                &h1_buf,
                &proj_all,
                &b.q_norm,
                &b.k_norm,
                &b.canon_w,
                &mut self.canon_ring,
                &mut self.prev_qn_ring,
                &mut self.k_ring,
                &mut self.v_ring,
                start_pos,
                pcnt,
                rows,
                d,
                nh,
                hd,
                self.p_stride,
                self.ring_cap,
                1e-6,
            );
            let (ac, _) = backend::flagship_ring_sdpa_prefill(
                &q_rope,
                &ke,
                &ve,
                Some(&g_swa),
                pcnt,
                rows,
                nh,
                hd,
                win,
                false,
            );
            (c4, ac)
        };

        let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
        let (x1, h2) = backend::flagship_add3_rmsnorm(x_in, &attn_out, &c4, &b.norm2, rows, d, 1e-6);

        let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
        let a = backend::relu2(&u);
        let ffn_out = backend::linear(&a, &b.w2, rows, 2 * d, d);
        let e_proj = backend::linear(eraw, &b.engram_proj, rows, b.eg_in, d);
        backend::flagship_axpy_ctx_gate_add(&x1, &ffn_out, &h2, &e_proj, &b.engram_gate, rows, d)
    }
}

enum TrunkStreamLayer {
    Swa {
        k_ring: Buf,
        v_ring: Buf,
        ring_cap: usize,
    },
    MesMoe {
        // Pre-concatenated 8-in-1 `[moe_stride, dt]` super-projection for cached BF16 Tensor Core GEMM
        w_moe_all: Buf,
        moe_stride: usize,
        // SWA(chunk_kv) sliding window over Pure-NoPE KV on GPU
        swa_k_ring: Buf,
        swa_v_ring: Buf,
        swa_ring_cap: usize,
        // GPU-resident MES-KV bank & pending chunk buffers
        bk: Buf,
        bv: Buf,
        bk16: Buf,
        bv16: Buf,
        bmass: Buf,
        butil: Buf,
        udelta: Buf,
        bpos_i32_bits: Buf,
        act_i32_bits: Buf,
        pend_k: Buf,
        pend_v: Buf,
        pend_beta: Buf,
        h_kv: usize,
        hd_kv: usize,
        cap_kv: usize,
        // GPU-resident Pure DTPR-H state: prev_q1 [h_tpr * 16] and S [h_tpr * 4096]
        prev_q1: Buf,
        tpr_s: Buf,
    },
}

impl TrunkStreamLayer {
    fn from_block(tb: &FlagshipTrunkBlock) -> Self {
        let d = tb.dim;
        if !tb.is_moe {
            let ring_cap = tb.swa_win.max(1) + 4;
            TrunkStreamLayer::Swa {
                k_ring: Buf::zeros(ring_cap * d),
                v_ring: Buf::zeros(ring_cap * d),
                ring_cap,
            }
        } else {
            let d_kv = d;
            let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
            let h_kv = d_kv / hd_kv;
            let d_tpr = d / 2;
            let h_tpr = d_tpr / 16;
            let ckv = tb.chunk_kv.max(1);
            let swa_ring_cap = ckv + 4;
            let cap = tb.cap_kv.max(1);
            let raw_moe = 3 * d_kv + 3 * h_kv + 5 * d_tpr + 4 * h_tpr + 1;
            let moe_stride = (raw_moe + 7) & !7;
            let mut w_moe_all = Buf::zeros(moe_stride * d);
            let mut r_off = 0usize;
            for (w_opt, n_rows) in [
                (tb.kv_qkv.as_ref().unwrap(), 3 * d_kv),
                (tb.kv_beta.as_ref().unwrap(), h_kv),
                (tb.kv_gloc.as_ref().unwrap(), h_kv),
                (tb.kv_gglb.as_ref().unwrap(), h_kv),
                (tb.tpr_main.as_ref().unwrap(), 5 * d_tpr),
                (tb.tpr_gates.as_ref().unwrap(), 2 * h_tpr),
                (tb.tpr_qaks.as_ref().unwrap(), 2 * h_tpr),
                (tb.r_wfam.as_ref().unwrap(), 1),
            ] {
                w_moe_all.copy_range_from(r_off * d, w_opt, 0, n_rows * d);
                r_off += n_rows;
            }
            TrunkStreamLayer::MesMoe {
                w_moe_all,
                moe_stride,
                swa_k_ring: Buf::zeros(swa_ring_cap * d_kv),
                swa_v_ring: Buf::zeros(swa_ring_cap * d_kv),
                swa_ring_cap,
                bk: Buf::zeros(h_kv * cap * hd_kv),
                bv: Buf::zeros(h_kv * cap * hd_kv),
                bk16: Buf::zeros(h_kv * cap * hd_kv),
                bv16: Buf::zeros(h_kv * cap * hd_kv),
                bmass: Buf::zeros(h_kv * cap),
                butil: Buf::zeros(h_kv * cap),
                udelta: Buf::zeros(h_kv * cap),
                bpos_i32_bits: Buf::zeros(h_kv * cap),
                act_i32_bits: Buf::zeros(h_kv),
                pend_k: Buf::zeros(h_kv * ckv * hd_kv),
                pend_v: Buf::zeros(h_kv * ckv * hd_kv),
                pend_beta: Buf::zeros(h_kv * ckv),
                h_kv,
                hd_kv,
                cap_kv: cap,
                prev_q1: Buf::zeros(h_tpr * 16),
                tpr_s: Buf::zeros(h_tpr * 4096),
            }
        }
    }
}

#[derive(Clone)]
struct OuterDraftSnap {
    dfa_state: u8,
    byte_hist: [Option<usize>; 5],
    prev_aux_logits: Option<[f32; 256]>,
    accum: f32,
    raw_chunk_bits: f32,
    run_len: usize,
    s_ema4: f32,
    cur_chunk_pos: usize,
    span_len: usize,
}

#[derive(Clone, Debug)]
pub struct MemoryDiagnosticSnapshot {
    pub chunk_boundaries: Vec<usize>,
    pub s2_boundaries: Vec<usize>,
    pub mid_utf8_splits: usize,
    /// Per MoE layer: active slot keys `[act_slots][hd_kv]` averaged/collected per head `(head, Vec<f32>)`
    pub mes_kv_active_keys: Vec<Vec<Vec<f32>>>,
    /// Per MoE layer: flattened `tpr_s` `[h_tpr * 4096]`
    pub tpr_states: Vec<Vec<f32>>,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct SpecDecodeStats {
    pub draft_proposed: usize,
    pub draft_accepted: usize,
    pub dec_batches: usize,
}

pub struct FlagshipStreamState {
    pub byte_steps: usize,
    pub s1_calls: usize,
    pub trunk_calls: usize,
    pub dfa_state: u8,
    byte_hist: [Option<usize>; 5], // t-1 .. t-5 for 4-head byte engram
    enc_state: LocalStreamState,
    dec_states: Vec<LocalStreamState>,
    mid_enc_states: Vec<TrunkStreamLayer>,
    trunk_states: Vec<TrunkStreamLayer>,
    mid_dec_states: Vec<TrunkStreamLayer>,

    // Fused `[w_aux (256 rows); w_route1 (4 rows)]` (`[260, d_local]`) for 1-GEMM + 1-KB D2H router evaluation
    w_aux_route: Buf,

    // Stage-1 Router & chunk pooling O(1) GPU-resident state
    prev_aux_logits: Option<[f32; 256]>,
    accum: f32,
    raw_chunk_bits: f32,
    run_len: usize,
    s_ema4: f32,
    cur_chunk_pos: usize,
    pending_pool_sum: Buf,
    pending_span_toks: Vec<usize>,
    c1_bar_state: Buf,
    cur_dechunk_slots: Buf, // [dechunk_slots * d_local] on GPU

    // Stage-2 Super-Chunk Router & pooling O(1) GPU-resident state (`cfg.d_mid > 0`)
    prev_z4_s2: [f32; 4],
    accum2: f32,
    run_len2: usize,
    s2_ema4: f32,
    cur_chunk2_pos: usize,
    pending_pool2_sum: Buf,
    pending_span2_pairs: Vec<(i32, i32)>,
    c2_bar_state: Buf,
    cur_dechunk2_slots: Buf, // [dechunk2_slots * d_mid] on GPU

    // Optional chunk boundary recorder (zero overhead when `record_boundaries == false`)
    pub record_boundaries: bool,
    pub recorded_boundaries: Vec<usize>,
    pub recorded_s2_boundaries: Vec<usize>,
    pub recorded_mid_utf8_splits: usize,
}

impl FlagshipStreamState {
    pub fn new(model: &FlagshipModel) -> Self {
        let dl = model.cfg.d_local;
        let ds1 = model.cfg.d_stage1();
        let dm = model.cfg.d_mid;
        let dt = model.cfg.d_trunk;
        let ks = model.cfg.dechunk_slots;
        let ks2 = model.cfg.dechunk2_slots.max(1);
        let enc_state = LocalStreamState::new(&model.enc_block);
        let dec_states = model.dec_blocks.iter().map(LocalStreamState::new).collect();
        let mid_enc_states = model.mid_enc_blocks.iter().map(TrunkStreamLayer::from_block).collect();
        let trunk_states = model.trunk_blocks.iter().map(TrunkStreamLayer::from_block).collect();
        let mid_dec_states = model.mid_dec_blocks.iter().map(TrunkStreamLayer::from_block).collect();

        let mut w_aux_route = Buf::zeros(AUX_ROUTE_PAD * dl);
        w_aux_route.copy_range_from(0, &model.w_aux, 0, 256 * dl);
        w_aux_route.copy_range_from(256 * dl, &model.w_route1, 0, 4 * dl);

        Self {
            byte_steps: 0,
            s1_calls: 0,
            trunk_calls: 0,
            dfa_state: 0,
            byte_hist: [None; 5],
            enc_state,
            dec_states,
            mid_enc_states,
            trunk_states,
            mid_dec_states,
            w_aux_route,
            prev_aux_logits: None,
            accum: 0.0,
            raw_chunk_bits: 0.0,
            run_len: 0,
            s_ema4: 3.0,
            cur_chunk_pos: 0,
            pending_pool_sum: Buf::zeros(dl),
            pending_span_toks: Vec::with_capacity(MAX_S1_CHUNK),
            c1_bar_state: Buf::zeros(ds1),
            cur_dechunk_slots: Buf::zeros(ks * dl),
            prev_z4_s2: [0.0; 4],
            accum2: 0.0,
            run_len2: 0,
            s2_ema4: 2.0,
            cur_chunk2_pos: 0,
            pending_pool2_sum: Buf::zeros(dm.max(1)),
            pending_span2_pairs: Vec::with_capacity(MAX_S2_CHUNK),
            c2_bar_state: Buf::zeros(if dm > 0 { dt } else { 1 }),
            cur_dechunk2_slots: Buf::zeros(if dm > 0 { ks2 * dm } else { 1 }),
            record_boundaries: false,
            recorded_boundaries: Vec::new(),
            recorded_s2_boundaries: Vec::new(),
            recorded_mid_utf8_splits: 0,
        }
    }

    fn snap_outer_scalars(&self) -> OuterDraftSnap {
        OuterDraftSnap {
            dfa_state: self.dfa_state,
            byte_hist: self.byte_hist,
            prev_aux_logits: self.prev_aux_logits,
            accum: self.accum,
            raw_chunk_bits: self.raw_chunk_bits,
            run_len: self.run_len,
            s_ema4: self.s_ema4,
            cur_chunk_pos: self.cur_chunk_pos,
            span_len: self.pending_span_toks.len(),
        }
    }

    fn restore_outer_scalars(&mut self, s: &OuterDraftSnap, pool_backup: &Buf, new_byte_steps: usize) {
        self.byte_steps = new_byte_steps;
        self.dfa_state = s.dfa_state;
        self.byte_hist = s.byte_hist;
        self.prev_aux_logits = s.prev_aux_logits;
        self.accum = s.accum;
        self.raw_chunk_bits = s.raw_chunk_bits;
        self.run_len = s.run_len;
        self.s_ema4 = s.s_ema4;
        self.cur_chunk_pos = s.cur_chunk_pos;
        self.pending_span_toks.truncate(s.span_len);
        let dl = self.pending_pool_sum.len();
        self.pending_pool_sum.copy_range_from(0, pool_backup, 0, dl);
    }

    /// Runs Stage-A of 1 byte (`tok_emb` + `engram4` + `enc_block` + `aux/router` check) at `byte_pos`.
    /// Does NOT mutate `pending_pool_sum` or `Trunk` yet so speculative drafting can halt cleanly if `want_fire == true`!
    fn step_enc_and_router(&mut self, model: &FlagshipModel, tok: usize, byte_pos: usize) -> (Buf, Buf, bool, f32) {
        let dl = model.cfg.d_local;
        let eg_hd = model.cfg.engram_hd;

        let x0 = backend::embed_lookup(&model.tok_emb, &[tok], dl);
        let mask_eg = (model.cfg.engram_slots - 1) as u64;
        let eg_idx4 = hash_byte_engram_step(
            tok, self.byte_hist[0], self.byte_hist[1], self.byte_hist[2], self.byte_hist[3], self.byte_hist[4], mask_eg,
        );
        self.byte_hist[4] = self.byte_hist[3];
        self.byte_hist[3] = self.byte_hist[2];
        self.byte_hist[2] = self.byte_hist[1];
        self.byte_hist[1] = self.byte_hist[0];
        self.byte_hist[0] = Some(tok);

        let eraw = backend::engram4_gather(&model.engram_tables, &eg_idx4, 1, eg_hd);
        let x_enc = self.enc_state.step_rows(&model.enc_block, &eraw, &x0, byte_pos, 1);

        let s_nats = if let Some(ref prev_lg) = self.prev_aux_logits {
            let mut mx = f32::NEG_INFINITY;
            for &v in prev_lg {
                if v > mx {
                    mx = v;
                }
            }
            let mut sum_e = 0.0f32;
            for &v in prev_lg {
                sum_e += (v - mx).exp();
            }
            let tgt = tok & 0xFF;
            (-(prev_lg[tgt] - mx - (sum_e + 1e-12).ln())).clamp(0.0, 8.0)
        } else {
            0.0
        };

        let h_aux = backend::rmsnorm(&x_enc, &model.aux_norm, 1, dl, 1e-6);
        let aux_and_p4 = backend::linear(&h_aux, &self.w_aux_route, 1, dl, AUX_ROUTE_PAD).to_vec();
        let mut next_aux = [0.0f32; 256];
        next_aux.copy_from_slice(&aux_and_p4[..256]);
        self.prev_aux_logits = Some(next_aux);

        self.run_len += 1;
        self.dfa_state = UTF8_DFA_257.step_stream(self.dfa_state, tok);
        let char_ready = self.dfa_state == 0;
        let s_bits_cur = if byte_pos == 0 { 0.0 } else { s_nats / LN2_F32 };
        self.raw_chunk_bits += s_bits_cur;
        if byte_pos > 0 {
            self.s_ema4 = 0.75 * self.s_ema4 + 0.25 * s_bits_cur;
        }

        let h1_bits = model.cfg.h1_bits;
        let (want_fire, p_raw) = if !model.cfg.use_toll {
            let s_b = if byte_pos == 0 { h1_bits } else { s_bits_cur };
            self.accum += s_b;
            let p = 1.0 / (1.0 + (-(self.accum - h1_bits) / 0.8).exp());
            let fire = (byte_pos == 0)
                || (char_ready && self.accum >= h1_bits)
                || (char_ready && self.run_len >= MAX_S1_CHUNK - 3)
                || (self.run_len >= MAX_S1_CHUNK);
            (fire, p)
        } else if byte_pos == 0 {
            (true, 1.0)
        } else {
            let p4 = &aux_and_p4[256..260];
            let (_, _, u_t) = model.mlp1.eval(p4, s_bits_cur, self.s_ema4, (self.run_len as f32) * 0.0625);
            self.accum += u_t * s_bits_cur;
            let p = 1.0 / (1.0 + (-(self.accum - h1_bits) / 0.6).exp());
            let fire = (char_ready && self.accum >= h1_bits)
                || (char_ready && self.run_len >= MAX_S1_CHUNK - 3)
                || (self.run_len >= MAX_S1_CHUNK);
            (fire, p)
        };

        (eraw, x_enc, want_fire, p_raw)
    }

    fn execute_trunk_fire(&mut self, model: &FlagshipModel, x_enc: &Buf, tok: usize, byte_pos: usize, p_raw: f32) {
        let dl = model.cfg.d_local;
        let ds1 = model.cfg.d_stage1();
        let dt = model.cfg.d_trunk;
        let ks = model.cfg.dechunk_slots;

        if self.record_boundaries {
            self.recorded_boundaries.push(byte_pos);
            if self.dfa_state != 0 && byte_pos > 0 {
                self.recorded_mid_utf8_splits += 1;
            }
        }

        let m1_idx = self.s1_calls;
        let p1_eff = if m1_idx == 0 { 1.0 } else { p_raw.clamp(0.05, 0.995) };
        let ev_bits = if m1_idx == 0 { 0.0 } else { self.raw_chunk_bits };

        let zero_pool;
        let pool_ref = if m1_idx == 0 {
            zero_pool = Buf::zeros(dl);
            &zero_pool
        } else {
            &self.pending_pool_sum
        };
        self.pending_span_toks.push(tok);
        let (sh0, sh1) = hash_span_2head(&self.pending_span_toks, model.cfg.span_slots);

        let c1_pool_norm = backend::rmsnorm(pool_ref, &model.pool_norm, 1, dl, 1e-6);
        let c1_byte = backend::vec_scale_add_fwd(x_enc, &c1_pool_norm, &model.pool_scale, 1, dl);
        let c1_up = backend::linear(&c1_byte, &model.w_up, 1, dl, ds1);

        let s0 = backend::gather_rows(&model.span_tables[0], &[sh0], model.cfg.span_hd);
        let s1 = backend::gather_rows(&model.span_tables[1], &[sh1], model.cfg.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, 1, model.cfg.span_hd);
        let s_proj = backend::linear(&s_raw, &model.w_span_proj, 1, 2 * model.cfg.span_hd, ds1);
        let c1_in = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &model.span_gate, 1, ds1);

        let c1_out = if !model.cfg.is_multiscale() {
            let mut c_cur = c1_in;
            for (l_idx, tb) in model.trunk_blocks.iter().enumerate() {
                c_cur = Self::step_trunk_layer(&mut self.trunk_states[l_idx], tb, &c_cur, m1_idx);
            }
            self.trunk_calls += 1;
            c_cur
        } else {
            let dm = model.cfg.d_mid;
            let ks2 = model.cfg.dechunk2_slots.max(1);
            let mut c1_enc = c1_in;
            for (l_idx, mb) in model.mid_enc_blocks.iter().enumerate() {
                c1_enc = Self::step_trunk_layer(&mut self.mid_enc_states[l_idx], mb, &c1_enc, m1_idx);
            }

            let p8_vec = if model.cfg.use_toll {
                let hr2 = backend::rmsnorm(&c1_enc, model.route2_norm.as_ref().unwrap(), 1, dm, 1e-6);
                Some(backend::linear(&hr2, model.w_route2.as_ref().unwrap(), 1, dm, 8).to_vec())
            } else {
                None
            };
            let (want_fire2, p2_raw, _, _) = model.eval_router2_step(
                m1_idx,
                ev_bits,
                p8_vec.as_deref(),
                &mut self.prev_z4_s2,
                &mut self.accum2,
                &mut self.run_len2,
                &mut self.s2_ema4,
            );

            if want_fire2 {
                if self.record_boundaries {
                    self.recorded_s2_boundaries.push(byte_pos);
                }
                let m2_idx = self.trunk_calls;
                let p2_eff = if m2_idx == 0 { 1.0 } else { p2_raw.clamp(0.05, 0.995) };
                let zero_dm;
                let pool2_ref = if m2_idx == 0 {
                    zero_dm = Buf::zeros(dm);
                    &zero_dm
                } else {
                    &self.pending_pool2_sum
                };
                self.pending_span2_pairs.push((sh0, sh1));
                let (sh2_0, sh2_1) = hash_super_span_2head(&self.pending_span2_pairs, model.cfg.span_slots);

                let c2_pool_norm = backend::rmsnorm(pool2_ref, model.pool2_norm.as_ref().unwrap(), 1, dm, 1e-6);
                let c2_mid = backend::vec_scale_add_fwd(&c1_enc, &c2_pool_norm, model.pool2_scale.as_ref().unwrap(), 1, dm);
                let c2_up = backend::linear(&c2_mid, model.w_up2.as_ref().unwrap(), 1, dm, dt);

                let sp2_0 = backend::gather_rows(&model.span2_tables[0], &[sh2_0], model.cfg.span_hd);
                let sp2_1 = backend::gather_rows(&model.span2_tables[1], &[sh2_1], model.cfg.span_hd);
                let sp2_raw = backend::concat_halves(&sp2_0, &sp2_1, 1, model.cfg.span_hd);
                let sp2_proj = backend::linear(&sp2_raw, model.w_span2_proj.as_ref().unwrap(), 1, 2 * model.cfg.span_hd, dt);
                let mut c2_cur = backend::ctx_gate_add_fwd(&c2_up, &c2_up, &sp2_proj, model.span2_gate.as_ref().unwrap(), 1, dt);

                for (l_idx, tb) in model.trunk_blocks.iter().enumerate() {
                    c2_cur = Self::step_trunk_layer(&mut self.trunk_states[l_idx], tb, &c2_cur, m2_idx);
                }

                backend::flagship_axpby_inplace(&mut self.c2_bar_state, &c2_cur, 1.0 - p2_eff, p2_eff, dt);
                self.cur_dechunk2_slots = backend::linear(&self.c2_bar_state, model.w_down2.as_ref().unwrap(), 1, dt, ks2 * dm);

                self.trunk_calls += 1;
                self.accum2 = 0.0;
                self.run_len2 = 0;
                self.cur_chunk2_pos = 0;
                if m1_idx == 0 {
                    self.pending_pool2_sum.copy_range_from(0, &c1_enc, 0, dm);
                } else {
                    self.pending_pool2_sum.zero_fill();
                    self.pending_span2_pairs.clear();
                }
            } else {
                self.cur_chunk2_pos = (self.cur_chunk2_pos + 1).min(MAX_S2_CHUNK - 1);
                backend::flagship_axpby_inplace(&mut self.pending_pool2_sum, &c1_enc, 1.0, 1.0, dm);
                self.pending_span2_pairs.push((sh0, sh1));
            }

            let c2pos = [self.cur_chunk2_pos as i32];
            let mut c1_dec = backend::flagship_dechunk_pos_prep(
                &c1_enc,
                &self.cur_dechunk2_slots,
                model.coarse_scale2.as_ref().unwrap(),
                model.chunk2_pos_emb.as_ref().unwrap(),
                &c2pos,
                1,
                dm,
                ks2,
            );
            for (l_idx, mb) in model.mid_dec_blocks.iter().enumerate() {
                c1_dec = Self::step_trunk_layer(&mut self.mid_dec_states[l_idx], mb, &c1_dec, m1_idx);
            }
            c1_dec
        };

        backend::flagship_axpby_inplace(&mut self.c1_bar_state, &c1_out, 1.0 - p1_eff, p1_eff, ds1);
        self.cur_dechunk_slots = backend::linear(&self.c1_bar_state, &model.w_down, 1, ds1, ks * dl);

        self.s1_calls += 1;
        self.accum = 0.0;
        self.raw_chunk_bits = 0.0;
        self.run_len = 0;
        self.cur_chunk_pos = 0;

        if byte_pos == 0 {
            self.pending_pool_sum.copy_range_from(0, x_enc, 0, dl);
        } else {
            self.pending_pool_sum.zero_fill();
            self.pending_span_toks.clear();
        }
    }

    fn execute_non_fire_pool(&mut self, x_enc: &Buf, tok: usize, dl: usize) {
        self.cur_chunk_pos = (self.cur_chunk_pos + 1).min(MAX_S1_CHUNK - 1);
        backend::flagship_axpby_inplace(&mut self.pending_pool_sum, x_enc, 1.0, 1.0, dl);
        self.pending_span_toks.push(tok);
    }

    /// Runs `dec_blocks` (`rows` causal steps starting at `start_pos`) and optionally projects logits (`all` rows or `last` row only).
    fn run_dec_batch(
        &mut self,
        model: &FlagshipModel,
        x_enc_batch: &Buf,
        eraw_batch: &Buf,
        chunk_positions: &[i32],
        start_pos: usize,
        rows: usize,
        logits_mode: u8, // 0 = none (prefill middle), 1 = last row only (prefill end), 2 = all rows (decode / speculative)
    ) -> Vec<f32> {
        let dl = model.cfg.d_local;
        let eg_in = 4 * model.cfg.engram_hd;
        let ks = model.cfg.dechunk_slots;

        let mut x_dec = backend::flagship_dechunk_pos_prep(
            x_enc_batch,
            &self.cur_dechunk_slots,
            &model.coarse_scale,
            &model.chunk_pos_emb,
            chunk_positions,
            rows,
            dl,
            ks,
        );
        for (d_idx, db) in model.dec_blocks.iter().enumerate() {
            x_dec = self.dec_states[d_idx].step_rows(db, eraw_batch, &x_dec, start_pos, rows);
        }

        match logits_mode {
            0 => Vec::new(),
            1 => {
                let last_x = if rows == 1 {
                    x_dec
                } else {
                    let mut b = Buf::uninit(dl);
                    b.copy_range_from(0, &x_dec, (rows - 1) * dl, dl);
                    b
                };
                let last_e = if rows == 1 {
                    let mut b = Buf::uninit(eg_in);
                    b.copy_range_from(0, eraw_batch, 0, eg_in);
                    b
                } else {
                    let mut b = Buf::uninit(eg_in);
                    b.copy_range_from(0, eraw_batch, (rows - 1) * eg_in, eg_in);
                    b
                };
                let out_e_proj = backend::linear(&last_e, &model.out_engram_proj, 1, eg_in, dl);
                let x_final = backend::ctx_gate_add_fwd(&last_x, &last_x, &out_e_proj, &model.out_engram_gate, 1, dl);
                let h_f = backend::rmsnorm(&x_final, &model.norm_f, 1, dl, 1e-6);
                backend::linear(&h_f, &model.lm_head, 1, dl, VOCAB_PAD).to_vec()
            }
            _ => {
                let out_e_proj = backend::linear(eraw_batch, &model.out_engram_proj, rows, eg_in, dl);
                let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &model.out_engram_gate, rows, dl);
                let h_f = backend::rmsnorm(&x_final, &model.norm_f, rows, dl, 1e-6);
                backend::linear(&h_f, &model.lm_head, rows, dl, VOCAB_PAD).to_vec()
            }
        }
    }

    /// Processes strictly 1 input byte/token in O(1) memory and O(1) GPU-resident compute,
    /// returning `(logits_272, did_fire_trunk)`.
    pub fn step_byte(&mut self, model: &FlagshipModel, tok: usize) -> (Vec<f32>, bool) {
        let t = self.byte_steps;
        let dl = model.cfg.d_local;
        let (eraw, x_enc, want_fire, p_raw) = self.step_enc_and_router(model, tok, t);
        if want_fire {
            self.execute_trunk_fire(model, &x_enc, tok, t, p_raw);
        } else {
            self.execute_non_fire_pool(&x_enc, tok, dl);
        }
        let cpos = [self.cur_chunk_pos as i32];
        let logits = self.run_dec_batch(model, &x_enc, &eraw, &cpos, t, 1, 2);
        self.byte_steps += 1;
        (logits, want_fire)
    }

    /// Parallel Batched `B_PREFILL = 2048` GPU-Resident Prompt Prefill:
    /// Evaluates up to 2,048 prompt bytes per sweep in parallel through `tok_emb + engram4 + enc_block + w_aux_route`,
    /// batches ALL triggered Trunk chunk fires (`m_fire`) in ONE parallel multi-step pass across all Trunk layers,
    /// batches ALL `blk` bytes through `dec_blocks` in ONE parallel pass, and computes `lm_head` ONLY on the final byte!
    pub fn prefill(&mut self, model: &FlagshipModel, toks: &[usize]) -> Vec<f32> {
        if toks.is_empty() {
            return vec![0.0f32; VOCAB_PAD];
        }
        let dl = model.cfg.d_local;
        let ds1 = model.cfg.d_stage1();
        let dt = model.cfg.d_trunk;
        let ks = model.cfg.dechunk_slots;
        let eg_hd = model.cfg.engram_hd;
        let eg_in = 4 * eg_hd;
        let mask_eg = (model.cfg.engram_slots - 1) as u64;

        let n = toks.len();
        let mut base = 0usize;
        let mut last_lg = Vec::new();

        while base < n {
            let blk = (n - base).min(B_PREFILL);
            let t_blk0 = self.byte_steps;
            let slice = &toks[base..base + blk];

            // 1. Parallel `[blk]` embedding + head-major `[4, blk]` engram4 + `enc_block` + `aux_route`
            let x0_blk = backend::embed_lookup(&model.tok_emb, slice, dl);
            let mut idx4 = vec![0i32; 4 * blk];
            for r in 0..blk {
                let tk = slice[r];
                let [h0, h1, h2, h3] = hash_byte_engram_step(
                    tk, self.byte_hist[0], self.byte_hist[1], self.byte_hist[2], self.byte_hist[3], self.byte_hist[4], mask_eg,
                );
                self.byte_hist[4] = self.byte_hist[3];
                self.byte_hist[3] = self.byte_hist[2];
                self.byte_hist[2] = self.byte_hist[1];
                self.byte_hist[1] = self.byte_hist[0];
                self.byte_hist[0] = Some(tk);
                idx4[r] = h0;
                idx4[blk + r] = h1;
                idx4[2 * blk + r] = h2;
                idx4[3 * blk + r] = h3;
            }
            let eraw_blk = backend::engram4_gather(&model.engram_tables, &idx4, blk, eg_hd);
            let xenc_blk = self.enc_state.step_rows(&model.enc_block, &eraw_blk, &x0_blk, t_blk0, blk);
            let h_aux_blk = backend::rmsnorm(&xenc_blk, &model.aux_norm, blk, dl, 1e-6);
            let aux_p4_blk = backend::linear(&h_aux_blk, &self.w_aux_route, blk, dl, AUX_ROUTE_PAD).to_vec();

            // 2. Exact causal Router-1 scan on CPU across `blk` rows
            let had_prior_s1 = self.s1_calls > 0;
            let mut fire_rows: Vec<i32> = Vec::with_capacity(blk / 2 + 2);
            let mut fire_peff: Vec<f32> = Vec::with_capacity(blk / 2 + 2);
            let mut fire_ev_bits: Vec<f32> = Vec::with_capacity(blk / 2 + 2);
            let mut fire_byte_pos: Vec<usize> = Vec::with_capacity(blk / 2 + 2);
            let mut fire_sh0: Vec<i32> = Vec::with_capacity(blk / 2 + 2);
            let mut fire_sh1: Vec<i32> = Vec::with_capacity(blk / 2 + 2);
            let mut seg_starts: Vec<i32> = Vec::with_capacity(blk / 2 + 2);
            let mut seg_ends: Vec<i32> = Vec::with_capacity(blk / 2 + 2);
            let mut cur_seg_start = 0usize;
            let mut srow = vec![0i32; blk];
            let mut cpos = vec![0i32; blk];
            let mut cur_fire_idx = 0usize;

            for r in 0..blk {
                let t_cur = t_blk0 + r;
                let tk = slice[r];

                let s_nats = if let Some(ref prev_lg) = self.prev_aux_logits {
                    let mut mx = f32::NEG_INFINITY;
                    for &v in prev_lg {
                        if v > mx {
                            mx = v;
                        }
                    }
                    let mut sum_e = 0.0f32;
                    for &v in prev_lg {
                        sum_e += (v - mx).exp();
                    }
                    let tgt = tk & 0xFF;
                    (-(prev_lg[tgt] - mx - (sum_e + 1e-12).ln())).clamp(0.0, 8.0)
                } else {
                    0.0
                };

                let row_ap = &aux_p4_blk[r * AUX_ROUTE_PAD..(r + 1) * AUX_ROUTE_PAD];
                let mut next_aux = [0.0f32; 256];
                next_aux.copy_from_slice(&row_ap[..256]);
                self.prev_aux_logits = Some(next_aux);

                self.run_len += 1;
                self.dfa_state = UTF8_DFA_257.step_stream(self.dfa_state, tk);
                let char_ready = self.dfa_state == 0;
                let s_bits_cur = if t_cur == 0 { 0.0 } else { s_nats / LN2_F32 };
                self.raw_chunk_bits += s_bits_cur;
                if t_cur > 0 {
                    self.s_ema4 = 0.75 * self.s_ema4 + 0.25 * s_bits_cur;
                }

                let h1_bits = model.cfg.h1_bits;
                let (want_fire, p_raw) = if !model.cfg.use_toll {
                    let s_b = if t_cur == 0 { h1_bits } else { s_bits_cur };
                    self.accum += s_b;
                    let p = 1.0 / (1.0 + (-(self.accum - h1_bits) / 0.8).exp());
                    let fire = (t_cur == 0)
                        || (char_ready && self.accum >= h1_bits)
                        || (char_ready && self.run_len >= MAX_S1_CHUNK - 3)
                        || (self.run_len >= MAX_S1_CHUNK);
                    (fire, p)
                } else if t_cur == 0 {
                    (true, 1.0)
                } else {
                    let p4 = &row_ap[256..260];
                    let (_, _, u_t) = model.mlp1.eval(p4, s_bits_cur, self.s_ema4, (self.run_len as f32) * 0.0625);
                    self.accum += u_t * s_bits_cur;
                    let p = 1.0 / (1.0 + (-(self.accum - h1_bits) / 0.6).exp());
                    let fire = (char_ready && self.accum >= h1_bits)
                        || (char_ready && self.run_len >= MAX_S1_CHUNK - 3)
                        || (self.run_len >= MAX_S1_CHUNK);
                    (fire, p)
                };

                if want_fire {
                    if self.record_boundaries {
                        self.recorded_boundaries.push(t_cur);
                        if self.dfa_state != 0 && t_cur > 0 {
                            self.recorded_mid_utf8_splits += 1;
                        }
                    }
                    let m1_idx = self.s1_calls + cur_fire_idx;
                    let p_eff = if m1_idx == 0 { 1.0 } else { p_raw.clamp(0.05, 0.995) };
                    let ev_b = if m1_idx == 0 { 0.0 } else { self.raw_chunk_bits };
                    self.pending_span_toks.push(tk);
                    let (sh0, sh1) = hash_span_2head(&self.pending_span_toks, model.cfg.span_slots);
                    fire_rows.push(r as i32);
                    fire_peff.push(p_eff);
                    fire_ev_bits.push(ev_b);
                    fire_byte_pos.push(t_cur);
                    fire_sh0.push(sh0);
                    fire_sh1.push(sh1);
                    seg_starts.push(cur_seg_start as i32);
                    seg_ends.push(r as i32);

                    self.accum = 0.0;
                    self.raw_chunk_bits = 0.0;
                    self.run_len = 0;
                    self.cur_chunk_pos = 0;
                    cur_fire_idx += 1;

                    srow[r] = cur_fire_idx as i32;
                    cpos[r] = 0;
                    if t_cur == 0 {
                        // At byte 0, `pending_pool_sum` seeds `x_enc[0]` for fire 1 and `pending_span_toks` retains `tok[0]`.
                        cur_seg_start = 0;
                    } else {
                        cur_seg_start = r + 1;
                        self.pending_span_toks.clear();
                    }
                } else {
                    self.cur_chunk_pos = (self.cur_chunk_pos + 1).min(MAX_S1_CHUNK - 1);
                    self.pending_span_toks.push(tk);
                    srow[r] = cur_fire_idx as i32;
                    cpos[r] = self.cur_chunk_pos as i32;
                }
            }
            seg_starts.push(cur_seg_start as i32);
            seg_ends.push(blk as i32);

            // 3. Deterministic Sequential-Order GPU Pool Accumulation + Batched Stage-1 & Stage-2 Trunk Pass!
            let m_fire = cur_fire_idx;
            let pool_sums = backend::flagship_prefill_pool_segs(
                &xenc_blk,
                &self.pending_pool_sum,
                &seg_starts,
                &seg_ends,
                m_fire + 1,
                dl,
                had_prior_s1,
            );
            self.pending_pool_sum.copy_range_from(0, &pool_sums, m_fire * dl, dl);

            let dechunk_table = if m_fire > 0 {
                let c1_bnd = backend::gather_rows(&xenc_blk, &fire_rows, dl);
                let c1_pool_norm = backend::rmsnorm(&pool_sums, &model.pool_norm, m_fire, dl, 1e-6);
                let c1_byte = backend::vec_scale_add_fwd(&c1_bnd, &c1_pool_norm, &model.pool_scale, m_fire, dl);
                let c1_up = backend::linear(&c1_byte, &model.w_up, m_fire, dl, ds1);

                let s0 = backend::gather_rows(&model.span_tables[0], &fire_sh0, model.cfg.span_hd);
                let s1 = backend::gather_rows(&model.span_tables[1], &fire_sh1, model.cfg.span_hd);
                let s_raw = backend::concat_halves(&s0, &s1, m_fire, model.cfg.span_hd);
                let s_proj = backend::linear(&s_raw, &model.w_span_proj, m_fire, 2 * model.cfg.span_hd, ds1);
                let c1_in = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &model.span_gate, m_fire, ds1);

                let m1_start = self.s1_calls;
                let c1_out = if !model.cfg.is_multiscale() {
                    let mut c_cur = c1_in;
                    for (l_idx, tb) in model.trunk_blocks.iter().enumerate() {
                        c_cur = Self::step_trunk_layer_rows(&mut self.trunk_states[l_idx], tb, &c_cur, m1_start, m_fire);
                    }
                    self.trunk_calls += m_fire;
                    c_cur
                } else {
                    let dm = model.cfg.d_mid;
                    let ks2 = model.cfg.dechunk2_slots.max(1);
                    let mut c1_enc = c1_in;
                    for (l_idx, mb) in model.mid_enc_blocks.iter().enumerate() {
                        c1_enc = Self::step_trunk_layer_rows(&mut self.mid_enc_states[l_idx], mb, &c1_enc, m1_start, m_fire);
                    }

                    let p8_blk = if model.cfg.use_toll {
                        let hr2 = backend::rmsnorm(&c1_enc, model.route2_norm.as_ref().unwrap(), m_fire, dm, 1e-6);
                        Some(backend::linear(&hr2, model.w_route2.as_ref().unwrap(), m_fire, dm, 8).to_vec())
                    } else {
                        None
                    };

                    let had_prior_s2 = self.trunk_calls > 0;
                    let mut fire2_rows: Vec<i32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut fire2_peff: Vec<f32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut fire2_sh0: Vec<i32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut fire2_sh1: Vec<i32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut seg2_starts: Vec<i32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut seg2_ends: Vec<i32> = Vec::with_capacity(m_fire / 2 + 2);
                    let mut cur_seg2_start = 0usize;
                    let mut s2row = vec![0i32; m_fire];
                    let mut c2pos = vec![0i32; m_fire];
                    let mut cur_fire2_idx = 0usize;

                    for fi in 0..m_fire {
                        let m1_cur = m1_start + fi;
                        let p8_opt = p8_blk.as_ref().map(|p| &p[fi * 8..fi * 8 + 8]);
                        let (want_fire2, p2_raw, _, _) = model.eval_router2_step(
                            m1_cur,
                            fire_ev_bits[fi],
                            p8_opt,
                            &mut self.prev_z4_s2,
                            &mut self.accum2,
                            &mut self.run_len2,
                            &mut self.s2_ema4,
                        );
                        if want_fire2 {
                            if self.record_boundaries {
                                self.recorded_s2_boundaries.push(fire_byte_pos[fi]);
                            }
                            let m2_idx = self.trunk_calls + cur_fire2_idx;
                            let p2_eff = if m2_idx == 0 { 1.0 } else { p2_raw.clamp(0.05, 0.995) };
                            self.pending_span2_pairs.push((fire_sh0[fi], fire_sh1[fi]));
                            let (sh2_0, sh2_1) = hash_super_span_2head(&self.pending_span2_pairs, model.cfg.span_slots);
                            fire2_rows.push(fi as i32);
                            fire2_peff.push(p2_eff);
                            fire2_sh0.push(sh2_0);
                            fire2_sh1.push(sh2_1);
                            seg2_starts.push(cur_seg2_start as i32);
                            seg2_ends.push(fi as i32);

                            self.accum2 = 0.0;
                            self.run_len2 = 0;
                            self.cur_chunk2_pos = 0;
                            cur_fire2_idx += 1;
                            s2row[fi] = cur_fire2_idx as i32;
                            c2pos[fi] = 0;
                            if m1_cur == 0 {
                                cur_seg2_start = 0;
                            } else {
                                cur_seg2_start = fi + 1;
                                self.pending_span2_pairs.clear();
                            }
                        } else {
                            self.cur_chunk2_pos = (self.cur_chunk2_pos + 1).min(MAX_S2_CHUNK - 1);
                            self.pending_span2_pairs.push((fire_sh0[fi], fire_sh1[fi]));
                            s2row[fi] = cur_fire2_idx as i32;
                            c2pos[fi] = self.cur_chunk2_pos as i32;
                        }
                    }
                    seg2_starts.push(cur_seg2_start as i32);
                    seg2_ends.push(m_fire as i32);

                    let m2_fire = cur_fire2_idx;
                    let pool2_sums = backend::flagship_prefill_pool_segs(
                        &c1_enc,
                        &self.pending_pool2_sum,
                        &seg2_starts,
                        &seg2_ends,
                        m2_fire + 1,
                        dm,
                        had_prior_s2,
                    );
                    self.pending_pool2_sum.copy_range_from(0, &pool2_sums, m2_fire * dm, dm);

                    let dechunk2_table = if m2_fire > 0 {
                        let c2_bnd = backend::gather_rows(&c1_enc, &fire2_rows, dm);
                        let c2_pool_norm = backend::rmsnorm(&pool2_sums, model.pool2_norm.as_ref().unwrap(), m2_fire, dm, 1e-6);
                        let c2_mid = backend::vec_scale_add_fwd(&c2_bnd, &c2_pool_norm, model.pool2_scale.as_ref().unwrap(), m2_fire, dm);
                        let c2_up = backend::linear(&c2_mid, model.w_up2.as_ref().unwrap(), m2_fire, dm, dt);

                        let sp2_0 = backend::gather_rows(&model.span2_tables[0], &fire2_sh0, model.cfg.span_hd);
                        let sp2_1 = backend::gather_rows(&model.span2_tables[1], &fire2_sh1, model.cfg.span_hd);
                        let sp2_raw = backend::concat_halves(&sp2_0, &sp2_1, m2_fire, model.cfg.span_hd);
                        let sp2_proj = backend::linear(&sp2_raw, model.w_span2_proj.as_ref().unwrap(), m2_fire, 2 * model.cfg.span_hd, dt);
                        let mut c2_cur = backend::ctx_gate_add_fwd(&c2_up, &c2_up, &sp2_proj, model.span2_gate.as_ref().unwrap(), m2_fire, dt);

                        let m2_start = self.trunk_calls;
                        for (l_idx, tb) in model.trunk_blocks.iter().enumerate() {
                            c2_cur = Self::step_trunk_layer_rows(&mut self.trunk_states[l_idx], tb, &c2_cur, m2_start, m2_fire);
                        }

                        let p2_eff_buf = Buf::from_slice(&fire2_peff);
                        let c2_bar_all = backend::flagship_c1_ema_scan(&c2_cur, &p2_eff_buf, &mut self.c2_bar_state, m2_fire, dt);
                        let new_dechunks2 = backend::linear(&c2_bar_all, model.w_down2.as_ref().unwrap(), m2_fire, dt, ks2 * dm);

                        let mut dtab2 = Buf::uninit((1 + m2_fire) * ks2 * dm);
                        dtab2.copy_range_from(0, &self.cur_dechunk2_slots, 0, ks2 * dm);
                        dtab2.copy_range_from(ks2 * dm, &new_dechunks2, 0, m2_fire * ks2 * dm);
                        self.cur_dechunk2_slots.copy_range_from(0, &new_dechunks2, (m2_fire - 1) * ks2 * dm, ks2 * dm);
                        self.trunk_calls += m2_fire;
                        dtab2
                    } else {
                        let mut dtab2 = Buf::uninit(ks2 * dm);
                        dtab2.copy_range_from(0, &self.cur_dechunk2_slots, 0, ks2 * dm);
                        dtab2
                    };

                    let mut c1_dec = backend::flagship_dechunk_pos_batched(
                        &c1_enc,
                        &dechunk2_table,
                        model.coarse_scale2.as_ref().unwrap(),
                        model.chunk2_pos_emb.as_ref().unwrap(),
                        &s2row,
                        &c2pos,
                        m_fire,
                        dm,
                        ks2,
                    );
                    for (l_idx, mb) in model.mid_dec_blocks.iter().enumerate() {
                        c1_dec = Self::step_trunk_layer_rows(&mut self.mid_dec_states[l_idx], mb, &c1_dec, m1_start, m_fire);
                    }
                    c1_dec
                };

                let p_eff_buf = Buf::from_slice(&fire_peff);
                let c1_bar_all = backend::flagship_c1_ema_scan(&c1_out, &p_eff_buf, &mut self.c1_bar_state, m_fire, ds1);
                let new_dechunks = backend::linear(&c1_bar_all, &model.w_down, m_fire, ds1, ks * dl);

                let mut dtab = Buf::uninit((1 + m_fire) * ks * dl);
                dtab.copy_range_from(0, &self.cur_dechunk_slots, 0, ks * dl);
                dtab.copy_range_from(ks * dl, &new_dechunks, 0, m_fire * ks * dl);
                self.cur_dechunk_slots.copy_range_from(0, &new_dechunks, (m_fire - 1) * ks * dl, ks * dl);
                self.s1_calls += m_fire;
                dtab
            } else {
                let mut dtab = Buf::uninit(ks * dl);
                dtab.copy_range_from(0, &self.cur_dechunk_slots, 0, ks * dl);
                dtab
            };

            // 4. Parallel `[blk]` Decoder Sweep + Final-Byte `lm_head` Only at End of Prompt!
            let mut x_dec = backend::flagship_dechunk_pos_batched(
                &xenc_blk,
                &dechunk_table,
                &model.coarse_scale,
                &model.chunk_pos_emb,
                &srow,
                &cpos,
                blk,
                dl,
                ks,
            );
            for (d_idx, db) in model.dec_blocks.iter().enumerate() {
                x_dec = self.dec_states[d_idx].step_rows(db, &eraw_blk, &x_dec, t_blk0, blk);
            }

            if base + blk == n {
                let mut last_x = Buf::uninit(dl);
                last_x.copy_range_from(0, &x_dec, (blk - 1) * dl, dl);
                let mut last_e = Buf::uninit(eg_in);
                last_e.copy_range_from(0, &eraw_blk, (blk - 1) * eg_in, eg_in);
                let out_e_proj = backend::linear(&last_e, &model.out_engram_proj, 1, eg_in, dl);
                let x_final = backend::ctx_gate_add_fwd(&last_x, &last_x, &out_e_proj, &model.out_engram_gate, 1, dl);
                let h_f = backend::rmsnorm(&x_final, &model.norm_f, 1, dl, 1e-6);
                last_lg = backend::linear(&h_f, &model.lm_head, 1, dl, VOCAB_PAD).to_vec();
            }

            self.byte_steps += blk;
            base += blk;
        }
        last_lg
    }

    /// Exact Intra-Chunk Multi-Byte Speculative Generation (`spec_k = 1..=8`).
    /// Uses `w_aux` + `UTF8_DFA_257` to draft non-boundary intra-chunk bytes and verifies them in a single
    /// batched `dec_blocks + lm_head` GPU pass with O(1) zero-copy ring rollback — producing 100.00%
    /// byte-for-byte identical output to `spec_k = 1` for ANY `temp`, `top_p`, `rep_pen`, and `seed`!
    #[allow(clippy::too_many_arguments)]
    pub fn generate_speculative<F: FnMut(&str)>(
        &mut self,
        model: &FlagshipModel,
        init_logits: &[f32],
        max_bytes: usize,
        spec_k: usize,
        temp: f32,
        top_p: f32,
        rep_pen: f32,
        allow_eos: bool,
        stop_user_tag: bool,
        consume_newline_on_eos: bool,
        rng: &mut Rng,
        mut on_utf8_str: F,
    ) -> (Vec<u8>, SpecDecodeStats) {
        let mut stats = SpecDecodeStats::default();
        if max_bytes == 0 {
            return (Vec::new(), stats);
        }

        let dl = model.cfg.d_local;
        let eg_in = 4 * model.cfg.engram_hd;
        let k_cap = spec_k.clamp(1, 8);

        let mut out_bytes: Vec<u8> = Vec::with_capacity(max_bytes);
        let mut char_buf: Vec<u8> = Vec::with_capacity(4);

        let nx0 = sample_utf8_token(init_logits, self.dfa_state, temp, top_p, rep_pen, &out_bytes, allow_eos, rng);
        if nx0 == EOS_TOKEN {
            if consume_newline_on_eos {
                let _ = self.step_byte(model, b'\n' as usize);
            }
            return (out_bytes, stats);
        }
        out_bytes.push(nx0 as u8);
        char_buf.push(nx0 as u8);
        if UTF8_DFA_257.step_stream(self.dfa_state, nx0) == 0 {
            if let Ok(s) = std::str::from_utf8(&char_buf) {
                on_utf8_str(s);
            }
            char_buf.clear();
        }

        let mut cur_tok_opt = Some(nx0);
        let mut xenc_batch = Buf::uninit(k_cap * dl);
        let mut eraw_batch = Buf::uninit(k_cap * eg_in);
        let mut pool_backups: Vec<Buf> = (0..k_cap).map(|_| Buf::uninit(dl)).collect();
        let mut snaps: Vec<OuterDraftSnap> = Vec::with_capacity(k_cap);
        let mut draft_toks = [0usize; 8];
        let mut cpos_batch = [0i32; 16];
        let mut sim_recent: Vec<u8> = Vec::with_capacity(max_bytes + 8);
        let mut last_lg = vec![0.0f32; VOCAB_PAD];

        while let Some(cur_tok) = cur_tok_opt.take() {
            let hit_stop = (stop_user_tag && out_bytes.ends_with(b"<|user|>")) || out_bytes.len() >= max_bytes;
            if hit_stop || k_cap == 1 {
                let (lg, _) = self.step_byte(model, cur_tok);
                stats.dec_batches += 1;
                last_lg = lg;
                if hit_stop {
                    break;
                }
                let nx = sample_utf8_token(&last_lg, self.dfa_state, temp, top_p, rep_pen, &out_bytes, allow_eos, rng);
                if nx == EOS_TOKEN {
                    if consume_newline_on_eos {
                        let _ = self.step_byte(model, b'\n' as usize);
                    }
                    break;
                }
                out_bytes.push(nx as u8);
                char_buf.push(nx as u8);
                if UTF8_DFA_257.step_stream(self.dfa_state, nx) == 0 {
                    if let Ok(s) = std::str::from_utf8(&char_buf) {
                        on_utf8_str(s);
                    }
                    char_buf.clear();
                }
                cur_tok_opt = Some(nx);
                continue;
            }

            let t0 = self.byte_steps;
            let (eraw0, xenc0, fire0, p0) = self.step_enc_and_router(model, cur_tok, t0);
            if fire0 {
                self.execute_trunk_fire(model, &xenc0, cur_tok, t0, p0);
                cpos_batch[0] = self.cur_chunk_pos as i32;
                last_lg = self.run_dec_batch(model, &xenc0, &eraw0, &cpos_batch[..1], t0, 1, 2);
                self.byte_steps += 1;
                stats.dec_batches += 1;

                let nx = sample_utf8_token(&last_lg, self.dfa_state, temp, top_p, rep_pen, &out_bytes, allow_eos, rng);
                if nx == EOS_TOKEN {
                    if consume_newline_on_eos {
                        let _ = self.step_byte(model, b'\n' as usize);
                    }
                    break;
                }
                out_bytes.push(nx as u8);
                char_buf.push(nx as u8);
                if UTF8_DFA_257.step_stream(self.dfa_state, nx) == 0 {
                    if let Ok(s) = std::str::from_utf8(&char_buf) {
                        on_utf8_str(s);
                    }
                    char_buf.clear();
                }
                cur_tok_opt = Some(nx);
                continue;
            }

            // Commit row 0 (`cur_tok`) to intra-chunk pool and draft up to `k_cap - 1` intra-chunk bytes via `prev_aux_logits`!
            self.execute_non_fire_pool(&xenc0, cur_tok, dl);
            xenc_batch.copy_range_from(0, &xenc0, 0, dl);
            eraw_batch.copy_range_from(0, &eraw0, 0, eg_in);
            cpos_batch[0] = self.cur_chunk_pos as i32;
            draft_toks[0] = cur_tok;

            snaps.clear();
            snaps.push(self.snap_outer_scalars());
            pool_backups[0].copy_range_from(0, &self.pending_pool_sum, 0, dl);

            sim_recent.clear();
            sim_recent.extend_from_slice(&out_bytes);

            let max_rows = k_cap.min(max_bytes - out_bytes.len() + 1);
            let mut k_eff = 1usize;
            while k_eff < max_rows {
                let Some(aux_lg) = self.prev_aux_logits else { break };
                let Some(hat_tok) = draft_greedy_utf8_aux(&aux_lg, self.dfa_state, rep_pen, &sim_recent) else { break };
                let pre_draft_snap = self.snap_outer_scalars();

                let tr = t0 + k_eff;
                let (erawr, xencr, firer, _) = self.step_enc_and_router(model, hat_tok, tr);
                if firer {
                    // Halt right BEFORE chunk boundary so Trunk never needs rollback!
                    self.dfa_state = pre_draft_snap.dfa_state;
                    self.byte_hist = pre_draft_snap.byte_hist;
                    self.prev_aux_logits = pre_draft_snap.prev_aux_logits;
                    self.accum = pre_draft_snap.accum;
                    self.raw_chunk_bits = pre_draft_snap.raw_chunk_bits;
                    self.run_len = pre_draft_snap.run_len;
                    self.s_ema4 = pre_draft_snap.s_ema4;
                    break;
                }

                self.execute_non_fire_pool(&xencr, hat_tok, dl);
                xenc_batch.copy_range_from(k_eff * dl, &xencr, 0, dl);
                eraw_batch.copy_range_from(k_eff * eg_in, &erawr, 0, eg_in);
                cpos_batch[k_eff] = self.cur_chunk_pos as i32;
                draft_toks[k_eff] = hat_tok;
                sim_recent.push(hat_tok as u8);
                stats.draft_proposed += 1;

                snaps.push(self.snap_outer_scalars());
                pool_backups[k_eff].copy_range_from(0, &self.pending_pool_sum, 0, dl);
                k_eff += 1;
            }

            // Verify all `k_eff` (`1..=8`) intra-chunk rows in ONE batched `dec_blocks + lm_head` GPU pass!
            let batch_logits = self.run_dec_batch(model, &xenc_batch, &eraw_batch, &cpos_batch[..k_eff], t0, k_eff, 2);
            stats.dec_batches += 1;

            for r in 0..k_eff {
                let row_lg = &batch_logits[r * VOCAB_PAD..(r + 1) * VOCAB_PAD];
                let dfa_r = snaps[r].dfa_state;
                let true_nx = sample_utf8_token(row_lg, dfa_r, temp, top_p, rep_pen, &out_bytes, allow_eos, rng);

                if true_nx == EOS_TOKEN {
                    self.restore_outer_scalars(&snaps[r], &pool_backups[r], t0 + r + 1);
                    if consume_newline_on_eos {
                        let _ = self.step_byte(model, b'\n' as usize);
                    }
                    cur_tok_opt = None;
                    break;
                }

                out_bytes.push(true_nx as u8);
                char_buf.push(true_nx as u8);
                if UTF8_DFA_257.step_stream(dfa_r, true_nx) == 0 {
                    if let Ok(s) = std::str::from_utf8(&char_buf) {
                        on_utf8_str(s);
                    }
                    char_buf.clear();
                }

                last_lg.copy_from_slice(row_lg);
                let stop_now = (stop_user_tag && out_bytes.ends_with(b"<|user|>")) || out_bytes.len() >= max_bytes;

                if r + 1 < k_eff && true_nx == draft_toks[r + 1] {
                    stats.draft_accepted += 1;
                    if stop_now {
                        // `true_nx` was already stepped at `r + 1` inside this batch!
                        self.restore_outer_scalars(&snaps[r + 1], &pool_backups[r + 1], t0 + r + 2);
                        let last_row = &batch_logits[(r + 1) * VOCAB_PAD..(r + 2) * VOCAB_PAD];
                        last_lg.copy_from_slice(last_row);
                        cur_tok_opt = None;
                        break;
                    }
                    continue;
                } else {
                    self.restore_outer_scalars(&snaps[r], &pool_backups[r], t0 + r + 1);
                    cur_tok_opt = Some(true_nx);
                    break;
                }
            }
        }

        // Flush any trailing incomplete UTF-8 codepoint (up to 3 continuation bytes) so output is 100% valid UTF-8!
        let mut guard = 0;
        while self.dfa_state != 0 && guard < 4 {
            let nx = sample_utf8_token(&last_lg, self.dfa_state, temp, top_p, 1.0, &out_bytes, false, rng);
            if nx < 256 {
                out_bytes.push(nx as u8);
                char_buf.push(nx as u8);
                let (lg, _) = self.step_byte(model, nx);
                last_lg = lg;
            } else {
                break;
            }
            guard += 1;
        }
        if !char_buf.is_empty() {
            on_utf8_str(&String::from_utf8_lossy(&char_buf));
        }

        (out_bytes, stats)
    }

    pub fn extract_memory_snapshot(&self) -> MemoryDiagnosticSnapshot {
        let mut mes_kv_active_keys = Vec::new();
        let mut tpr_states = Vec::new();

        for ts in &self.trunk_states {
            if let TrunkStreamLayer::MesMoe {
                bk, act_i32_bits, h_kv, hd_kv, cap_kv, tpr_s, ..
            } = ts
            {
                let bk_v = bk.to_vec();
                let act_v = act_i32_bits.to_vec();
                let mut layer_keys = Vec::new();
                for h in 0..*h_kv {
                    let act = (act_v[h].to_bits() as i32).max(0) as usize;
                    for m in 0..act.min(*cap_kv) {
                        let off = (h * cap_kv + m) * hd_kv;
                        layer_keys.push(bk_v[off..off + hd_kv].to_vec());
                    }
                }
                mes_kv_active_keys.push(layer_keys);
                tpr_states.push(tpr_s.to_vec());
            }
        }

        MemoryDiagnosticSnapshot {
            chunk_boundaries: self.recorded_boundaries.clone(),
            s2_boundaries: self.recorded_s2_boundaries.clone(),
            mid_utf8_splits: self.recorded_mid_utf8_splits,
            mes_kv_active_keys,
            tpr_states,
        }
    }

    #[inline]
    fn step_trunk_layer(st: &mut TrunkStreamLayer, tb: &FlagshipTrunkBlock, x_1: &Buf, m_pos: usize) -> Buf {
        Self::step_trunk_layer_rows(st, tb, x_1, m_pos, 1)
    }

    fn step_trunk_layer_rows(
        st: &mut TrunkStreamLayer,
        tb: &FlagshipTrunkBlock,
        x_in: &Buf,
        m_start: usize,
        rows: usize,
    ) -> Buf {
        let d = tb.dim;
        let nh = tb.n_heads;
        let hd = d / nh;
        let h1 = backend::rmsnorm(x_in, &tb.norm1, rows, d, 1e-6);

        let y_comb = match st {
            TrunkStreamLayer::Swa { k_ring, v_ring, ring_cap } => {
                let qkv = backend::linear(&h1, tb.swa_qkv.as_ref().unwrap(), rows, d, 3 * d);
                if rows == 1 {
                    let q_attn = backend::flagship_trunk_swa_single_ring(
                        &qkv,
                        tb.swa_qn.as_ref().unwrap(),
                        tb.swa_kn.as_ref().unwrap(),
                        k_ring,
                        v_ring,
                        m_start,
                        d,
                        nh,
                        hd,
                        *ring_cap,
                        1e-6,
                    );
                    backend::flagship_ring_sdpa(&q_attn, k_ring, v_ring, m_start, 1, nh, hd, tb.swa_win, *ring_cap, false).0
                } else {
                    let pcnt = m_start.min(tb.swa_win.saturating_sub(1));
                    let (q_attn, ke, ve) = backend::flagship_trunk_swa_prefill_ring(
                        &qkv,
                        tb.swa_qn.as_ref().unwrap(),
                        tb.swa_kn.as_ref().unwrap(),
                        k_ring,
                        v_ring,
                        m_start,
                        pcnt,
                        rows,
                        d,
                        nh,
                        hd,
                        *ring_cap,
                        1e-6,
                    );
                    backend::flagship_ring_sdpa_prefill(&q_attn, &ke, &ve, None, pcnt, rows, nh, hd, tb.swa_win, false).0
                }
            }
            TrunkStreamLayer::MesMoe {
                w_moe_all, moe_stride,
                swa_k_ring, swa_v_ring, swa_ring_cap,
                bk, bv, bk16, bv16, bmass, butil, udelta, bpos_i32_bits, act_i32_bits,
                pend_k, pend_v, pend_beta, h_kv, hd_kv, cap_kv,
                prev_q1, tpr_s,
            } => {
                let d_kv = d;
                let h_kv = *h_kv;
                let hd_kv = *hd_kv;
                let cap_kv = *cap_kv;
                let d_tpr = d / 2;
                let h_tpr = d_tpr / 16;
                let ckv = tb.chunk_kv;

                let pm = backend::linear(&h1, w_moe_all, rows, d, *moe_stride);
                let (q_norm_kv, k_norm_kv, v_pre_kv, beta_kv_raw, gloc_kv, gglb_kv, proj_tpr, gates_tpr, gv_tpr, z_fam_raw) =
                    backend::flagship_moe_unpack_norm(
                        &pm,
                        tb.kv_qn.as_ref().unwrap(),
                        tb.kv_kn.as_ref().unwrap(),
                        rows,
                        d_kv,
                        h_kv,
                        hd_kv,
                        d_tpr,
                        h_tpr,
                        *moe_stride,
                        1e-6,
                    );

                let (r1_b, _, r2_b, _, q1_b, _, q2_b, _, f_b, gam_b, bet_b) =
                    backend::tpr_prep_fwd(&proj_tpr, &gates_tpr, rows, h_tpr, 1, 0);

                let (probs4, beta_kv_routed, _) = backend::moe4_prep_fwd(
                    &z_fam_raw,
                    tb.r_bfam.as_ref().unwrap(),
                    &k_norm_kv,
                    &q_norm_kv,
                    &beta_kv_raw,
                    &q1_b,
                    tb.r_wkv_sh.as_ref().unwrap(),
                    tb.r_wtpr_sh.as_ref().unwrap(),
                    tb.bal_fam.get(),
                    tb.bal_kv.get(),
                    tb.bal_tpr.get(),
                    false,
                    rows,
                    d_kv,
                    h_kv,
                    d_tpr,
                );

                // KV Expert #0 + #1: 100% GPU-resident NoPE SWA(chunk_kv) + multi-step MES-KV Bank query & commit
                let (o_swa_kv, lse_swa_opt) = if rows == 1 {
                    let q_kv_ring = backend::flagship_trunk_ring_write(
                        &q_norm_kv, &k_norm_kv, &v_pre_kv, swa_k_ring, swa_v_ring, m_start, d_kv, hd_kv, *swa_ring_cap, false,
                    );
                    backend::flagship_ring_sdpa(
                        &q_kv_ring, swa_k_ring, swa_v_ring, m_start, 1, h_kv, hd_kv, ckv, *swa_ring_cap, true,
                    )
                } else {
                    let pcnt = m_start.min(ckv.saturating_sub(1));
                    if let Some((ke, ve)) = backend::flagship_ring_kv_prefill_prep(
                        &k_norm_kv, &v_pre_kv, swa_k_ring, swa_v_ring, m_start, pcnt, rows, d_kv, *swa_ring_cap,
                    ) {
                        backend::flagship_ring_sdpa_prefill(&q_norm_kv, &ke, &ve, None, pcnt, rows, h_kv, hd_kv, ckv, true)
                    } else {
                        backend::flagship_ring_sdpa_prefill(&q_norm_kv, &k_norm_kv, &v_pre_kv, None, 0, rows, h_kv, hd_kv, ckv, true)
                    }
                };
                let (o_lm_kv, lse_lm_kv) = backend::flagship_mes_bank_steps(
                    &q_norm_kv,
                    &k_norm_kv,
                    &v_pre_kv,
                    &beta_kv_routed,
                    bk,
                    bv,
                    bk16,
                    bv16,
                    bmass,
                    butil,
                    udelta,
                    bpos_i32_bits,
                    act_i32_bits,
                    pend_k,
                    pend_v,
                    pend_beta,
                    m_start,
                    rows,
                    h_kv,
                    hd_kv,
                    ckv,
                    cap_kv,
                    tb.tau_kv,
                );
                let y_kv = backend::mes_lse_merge_fwd(
                    &o_swa_kv,
                    lse_swa_opt.as_ref().unwrap(),
                    &o_lm_kv,
                    &lse_lm_kv,
                    &gloc_kv,
                    &gglb_kv,
                    1,
                    rows,
                    h_kv,
                    hd_kv,
                );

                // TPR Expert #0 + #1: 100% GPU-resident multi-step QAKS-R1Only + 16x16x16 Householder-Delta update
                let y_tpr = backend::flagship_qaks_tpr_steps(
                    &r1_b, &r2_b, &q1_b, &q2_b, &f_b, &gam_b, &bet_b, &gv_tpr, prev_q1, tpr_s, m_start, rows, h_tpr,
                );
                backend::moe4_combine_fwd(&y_kv, &y_tpr, &probs4, rows, d_kv, h_kv, d_tpr)
            }
        };

        let o_in_d = if tb.is_moe { d + d / 2 } else { d };
        let o_proj = backend::linear(&y_comb, &tb.o_w, rows, o_in_d, d);
        let (x_mid, h2) = backend::flagship_rmsnorm_add_dual(&o_proj, &tb.post_norm1, x_in, &tb.norm2, rows, d, 1e-6);
        let f1 = backend::linear(&h2, &tb.ffn_w1, rows, d, tb.ffn_d);
        let f_act = backend::relu2(&f1);
        let f2 = backend::linear(&f_act, &tb.ffn_w2, rows, tb.ffn_d, d);
        backend::flagship_rmsnorm_add(&f2, &tb.post_norm2, &x_mid, rows, d, 1e-6)
    }
}

fn draft_greedy_utf8_aux(aux_logits: &[f32; 256], dfa_state: u8, rep_pen: f32, recent: &[u8]) -> Option<usize> {
    let mut seen = [false; 256];
    if rep_pen > 1.0001 && !recent.is_empty() {
        let win_start = recent.len().saturating_sub(96);
        for &b in &recent[win_start..] {
            seen[b as usize] = true;
        }
    }
    let mut vals = [f32::NEG_INFINITY; 256];
    let mut best_b = b' ' as usize;
    let mut best_v = f32::NEG_INFINITY;
    let mut min_v = f32::INFINITY;
    for b in 0..256 {
        if UTF8_DFA_257.table[(dfa_state as usize) & 7][b] >= 0 {
            let mut v = aux_logits[b];
            if seen[b] {
                if v > 0.0 {
                    v /= rep_pen;
                } else {
                    v *= rep_pen;
                }
            }
            vals[b] = v;
            if v > best_v {
                best_v = v;
                best_b = b;
            }
            if v < min_v {
                min_v = v;
            }
        }
    }
    // On trained checkpoints (`best_v - min_v > 1.0`), skip low-confidence speculative drafts (`p_top1 < 0.56`)
    // so WDDM PCIe syncs are never wasted on doomed drafts while keeping untrained random-init Gate 5b active!
    if best_v - min_v > 1.0 {
        let mut sum_e = 0.0f32;
        for &v in &vals {
            if v > f32::NEG_INFINITY {
                sum_e += (v - best_v).exp();
            }
        }
        let p_top1 = 1.0 / sum_e.max(1.0);
        if p_top1 < 0.56 {
            return None;
        }
    }
    Some(best_b)
}

pub fn sample_utf8_token(
    logits: &[f32],
    dfa_state: u8,
    temp: f32,
    top_p: f32,
    rep_pen: f32,
    recent: &[u8],
    allow_eos: bool,
    rng: &mut Rng,
) -> usize {
    let mut lg = logits[..VOCAB_PAD].to_vec();
    if rep_pen > 1.0001 && !recent.is_empty() {
        let mut seen = [false; 256];
        for &b in recent.iter().rev().take(96) {
            if !seen[b as usize] {
                seen[b as usize] = true;
                let v = &mut lg[b as usize];
                if *v > 0.0 { *v /= rep_pen; } else { *v *= rep_pen; }
            }
        }
    }
    UTF8_DFA_257.mask_logits_272(dfa_state, &mut lg, allow_eos);

    if temp <= 1e-4 {
        let mut best_i = 0usize;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in lg[..=EOS_TOKEN].iter().enumerate() {
            if v > best_v { best_v = v; best_i = i; }
        }
        return best_i;
    }

    let inv_t = 1.0 / temp;
    let mut mx = f32::NEG_INFINITY;
    for &v in &lg[..=EOS_TOKEN] {
        if v.is_finite() && v * inv_t > mx {
            mx = v * inv_t;
        }
    }
    let mut items: Vec<(usize, f32)> = Vec::with_capacity(257);
    let mut sum = 0.0f32;
    for (i, &v) in lg[..=EOS_TOKEN].iter().enumerate() {
        if v.is_finite() {
            let p = (v * inv_t - mx).exp();
            items.push((i, p));
            sum += p;
        }
    }
    if sum <= 0.0 || items.is_empty() {
        return b' ' as usize;
    }
    for it in &mut items { it.1 /= sum; }
    if top_p < 0.999 {
        items.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        let mut cum = 0.0f32;
        let mut keep = 0usize;
        for &(_, p) in &items {
            cum += p;
            keep += 1;
            if cum >= top_p { break; }
        }
        items.truncate(keep.max(1));
        let renorm: f32 = items.iter().map(|x| x.1).sum();
        for it in &mut items { it.1 /= renorm.max(1e-12); }
    }

    let r = rng.uniform_f32();
    let mut acc = 0.0f32;
    for &(idx, p) in &items {
        acc += p;
        if r <= acc {
            return idx;
        }
    }
    items.last().unwrap().0
}

// =============================================================================
// 9. Subcommand 1: `verify` (6-Stage Rigor Gate + 255M & 500M RTX 5060 Ti Fit)
// =============================================================================

pub fn run_verify() {
    run_verify_args(&[]);
}

pub fn run_verify_args(args: &[String]) {
    let skip_scale = args.iter().any(|a| a == "--skip-scale" || a == "--fast");
    println!("==========================================================================================");
    println!("  GALOIS UNIFIED FLAGSHIP (`ICENet v2 x MES-MoE`) — 6-STAGE RIGOR & SCALE FIT GATE");
    println!("==========================================================================================");

    backend::set_tf32(false);

    // 1. Strict Causality Gate (`0.00e0` future perturbation leak)
    {
        let cfg = FlagshipConfig::small_gradcheck();
        let model = FlagshipModel::new(cfg, 123);
        let seq = 96usize;
        let mut x1: Vec<usize> = "日本の歴史とRust+CUDA: pub fn step(&mut self) -> f32 { let x = 42; }\n        "
            .as_bytes()
            .iter()
            .cycle()
            .take(seq)
            .map(|&b| b as usize)
            .collect();
        let mut x2 = x1.clone();
        for t in 48..seq {
            x2[t] = (x2[t] + 37) & 0x7F;
        }
        let _ = &mut x1;
        let (lg1_b, _) = model.forward_logits(&x1, 1, seq);
        let (lg2_b, _) = model.forward_logits(&x2, 1, seq);
        let lg1 = lg1_b.to_vec();
        let lg2 = lg2_b.to_vec();
        let max_leak = lg1[..48 * VOCAB_PAD]
            .iter()
            .zip(&lg2[..48 * VOCAB_PAD])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  [Gate 1 | Strict Causality]         max_future_leak = {:.3e} (PASS == 0.00e0)", max_leak);
        assert!(max_leak < 1e-6, "Causality leak detected: {:.3e}", max_leak);
    }

    // 2. Central-Difference Analytical Gradcheck across Shell, 4-Slot, SWA, and 4-Expert MesMoe
    {
        let cfg = FlagshipConfig::small_gradcheck();
        let seq = 32usize;
        let toks: Vec<usize> = "Hello 日本語 Rust ICENet MoE!! 123456"
            .as_bytes()
            .iter()
            .take(seq + 1)
            .map(|&b| b as usize)
            .collect();
        let x = &toks[..seq];
        let y = &toks[1..=seq];

        let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 777), false, false);
        tr.zero_grad();
        let _ = tr.forward_backward_accum(x, y, None, 1, seq, 1.0, false);

        let eval_main_ce_f64 = |m: &FlagshipModel| -> f64 {
            let (main_lg, _) = m.forward_logits(x, 1, seq);
            let lg = main_lg.to_vec();
            let mut sum = 0.0f64;
            for t in 0..seq {
                let row = &lg[t * VOCAB_PAD..(t + 1) * VOCAB_PAD];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = mx + row.iter().map(|&v| ((v as f64) - mx).exp()).sum::<f64>().ln();
                sum += lse - (row[y[t]] as f64);
            }
            sum / (seq as f64)
        };

        let eps = 5.0e-3f32;
        let checks: [(&str, f32, Box<dyn Fn(&mut FlagshipModel, f32)>); 7] = [
            (
                "out_engram_gate[3]",
                tr.g_out_engram_gate.to_vec()[3],
                Box::new(|m, d| { let mut v = m.out_engram_gate.to_vec(); v[3] += d; m.out_engram_gate = Buf::from_slice(&v); }),
            ),
            (
                "coarse_scale[5]",
                tr.g_coarse_scale.to_vec()[5],
                Box::new(|m, d| { let mut v = m.coarse_scale.to_vec(); v[5] += d; m.coarse_scale = Buf::from_slice(&v); }),
            ),
            (
                "w_down_4slot[11]",
                tr.g_w_down.to_vec()[11],
                Box::new(|m, d| { let mut v = m.w_down.to_vec(); v[11] += d; m.w_down = Buf::from_slice(&v); }),
            ),
            (
                "trunk_swa.ffn_w2[7]",
                tr.g_trunk[0].ffn_w2.to_vec()[7],
                Box::new(|m, d| { let mut v = m.trunk_blocks[0].ffn_w2.to_vec(); v[7] += d; m.trunk_blocks[0].ffn_w2 = Buf::from_slice(&v); }),
            ),
            (
                "trunk_moe.kv_gloc[1]",
                tr.g_trunk[1].kv_gloc.as_ref().unwrap().to_vec()[1],
                Box::new(|m, d| {
                    let b = m.trunk_blocks[1].kv_gloc.as_mut().unwrap();
                    let mut v = b.to_vec(); v[1] += d; *b = Buf::from_slice(&v);
                }),
            ),
            (
                "trunk_moe.tpr_qaks[3]",
                tr.g_trunk[1].tpr_qaks.as_ref().unwrap().to_vec()[3],
                Box::new(|m, d| {
                    let b = m.trunk_blocks[1].tpr_qaks.as_mut().unwrap();
                    let mut v = b.to_vec(); v[3] += d; *b = Buf::from_slice(&v);
                }),
            ),
            (
                "trunk_moe.r_wfam[2]",
                tr.g_trunk[1].r_wfam.as_ref().unwrap().to_vec()[2],
                Box::new(|m, d| {
                    let b = m.trunk_blocks[1].r_wfam.as_mut().unwrap();
                    let mut v = b.to_vec(); v[2] += d; *b = Buf::from_slice(&v);
                }),
            ),
        ];

        let mut max_err = 0.0f32;
        for (name, ana, mutate) in &checks {
            let mut mp = FlagshipModel::new(cfg.clone(), 777);
            mutate(&mut mp, eps);
            let mut mm = FlagshipModel::new(cfg.clone(), 777);
            mutate(&mut mm, -eps);
            let num = ((eval_main_ce_f64(&mp) - eval_main_ce_f64(&mm)) / (2.0 * eps as f64)) as f32;
            let abs_err = (ana - num).abs();
            let err_norm = abs_err / ana.abs().max(num.abs()).max(1.0);
            max_err = max_err.max(err_norm);
            println!("    FD {:<24} ana={:+.5e} num={:+.5e} err={:.3e}", name, ana, num, err_norm);
        }
        assert!(max_err < 1.0e-3, "Gradcheck max_err too large: {:.3e}", max_err);
        println!("  [Gate 2 | Analytical FD Gradcheck]  max_norm_err    = {:.3e} (PASS < 1.0e-3 across 7 modules)", max_err);
    }

    // 3. Bit-Exact Layer-Wise Trunk Activation Checkpointing Proof (`grad_ckpt=true` == `grad_ckpt=false`)
    {
        let cfg = FlagshipConfig::small_gradcheck();
        let seq = 64usize;
        let x: Vec<usize> = (0..seq).map(|i| b'a' as usize + (i * 7) % 26).collect();
        let y: Vec<usize> = (0..seq).map(|i| b'a' as usize + (i * 7 + 1) % 26).collect();

        let mut tr_full = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 909), true, false);
        let mut tr_ckpt = FlagshipTrainer::new(FlagshipModel::new(cfg, 909), true, true);
        tr_full.zero_grad();
        tr_ckpt.zero_grad();
        let l_full = tr_full.forward_backward_accum(&x, &y, None, 1, seq, 1.0, false);
        let l_ckpt = tr_ckpt.forward_backward_accum(&x, &y, None, 1, seq, 1.0, false);

        let mut g1 = Vec::new();
        let mut g2 = Vec::new();
        for tg in &tr_full.g_trunk { tg.collect(&mut g1); }
        for tg in &tr_ckpt.g_trunk { tg.collect(&mut g2); }
        let mut max_gdiff = (l_full - l_ckpt).abs();
        for (a, b) in g1.into_iter().zip(g2.into_iter()) {
            let av = a.to_vec();
            let bv = b.to_vec();
            for (&u, &v) in av.iter().zip(bv.iter()) {
                max_gdiff = max_gdiff.max((u - v).abs());
            }
        }
        println!("  [Gate 3 | Activation Checkpointing] max_grad_diff   = {:.3e} (PASS == 0.00e0)", max_gdiff);
        assert!(max_gdiff < 1e-6, "Activation checkpointing gradient drift: {:.3e}", max_gdiff);
    }

    // 4. GALFLAG1 Binary Checkpoint Save/Load Roundtrip (`0.00e0` diff)
    {
        let cfg = FlagshipConfig::small_gradcheck();
        let model = FlagshipModel::new(cfg, 2026);
        let ckpt_path = "/tmp/galois_flagship_verify_test.galois";
        model.save_weights(ckpt_path, 1234, 1.789).expect("save GALFLAG1");
        let (reloaded, step_r, bpb_r) = FlagshipModel::load_weights(ckpt_path).expect("load GALFLAG1");
        let _ = fs::remove_file(ckpt_path);
        assert_eq!(step_r, 1234);
        assert!((bpb_r - 1.789).abs() < 1e-9);

        let x: Vec<usize> = (0..64).map(|i| 32 + (i * 13) % 90).collect();
        let lg_a = model.forward_logits(&x, 1, 64).0.to_vec();
        let lg_b = reloaded.forward_logits(&x, 1, 64).0.to_vec();
        let diff = lg_a.iter().zip(&lg_b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        println!("  [Gate 4 | GALFLAG1 Save/Load]       max_logit_diff  = {:.3e} (PASS == 0.00e0)", diff);
        assert_eq!(diff, 0.0);
    }

    // 5. True O(1) Incremental `FlagshipStreamState` vs Parallel `forward_logits` (spanning > 64-chunk MES-KV bank commit!)
    {
        let mut cfg = FlagshipConfig::small_gradcheck();
        cfg.use_toll = true;
        cfg.h1_bits = 1.6; // fires ~60+ chunks over 192 bytes so chunk_kv=16 commits 3+ bank blocks!
        let model = FlagshipModel::new(cfg, 4242);
        let sample_str = "Project Galois 統合フラッグシップ検証: pub fn stream_o1(&mut self) -> Vec<f32> { /* 128Kでもメモリ一定 */ } 🚀✨ ";
        let mut toks: Vec<usize> = Vec::new();
        while toks.len() < 192 {
            toks.extend(sample_str.as_bytes().iter().map(|&b| b as usize));
        }
        toks.truncate(192);

        let (lg_par_b, _) = model.forward_logits(&toks, 1, 192);
        let lg_par = lg_par_b.to_vec();

        let mut st = FlagshipStreamState::new(&model);
        let mut max_diff = 0.0f32;
        for (t, &tok) in toks.iter().enumerate() {
            let (lg_step, _) = st.step_byte(&model, tok);
            let ref_slice = &lg_par[t * VOCAB_PAD..(t + 1) * VOCAB_PAD];
            for j in 0..VOCAB_PAD {
                max_diff = max_diff.max((lg_step[j] - ref_slice[j]).abs());
            }
        }
        let skip_pct = 100.0 * (1.0 - (st.trunk_calls as f64) / (st.byte_steps as f64));
        println!(
            "  [Gate 5 | True O(1) Stream vs Par]  max_logit_diff  = {:.3e} | Trunk {}/{} ({:.1}% skipped, PASS)",
            max_diff, st.trunk_calls, st.byte_steps, skip_pct
        );
        assert!(max_diff < 2.5e-3, "O(1) streaming mismatch vs parallel forward: {:.3e}", max_diff);

        // 5b. Fast Batched `prefill` + Multi-Byte Speculative Decoding (`spec_k=4`) 100% Byte-for-Byte Identity Proof!
        let mut st_pf = FlagshipStreamState::new(&model);
        let lg_pf = st_pf.prefill(&model, &toks);
        let ref_last = &lg_par[191 * VOCAB_PAD..192 * VOCAB_PAD];
        let pf_diff = lg_pf.iter().zip(ref_last).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(pf_diff < 2.5e-3, "Fast prefill mismatch vs parallel forward: {:.3e}", pf_diff);

        for &test_temp in &[0.0f32, 0.80f32] {
            let mut s1 = FlagshipStreamState::new(&model);
            let lg1 = s1.prefill(&model, &toks[..64]);
            let mut r1 = Rng::new(7777);
            let (out1, _) = s1.generate_speculative(&model, &lg1, 96, 1, test_temp, 0.90, 1.06, false, false, false, &mut r1, |_| {});

            let mut s4 = FlagshipStreamState::new(&model);
            let lg4 = s4.prefill(&model, &toks[..64]);
            let mut r4 = Rng::new(7777);
            let (out4, sp_stats) = s4.generate_speculative(&model, &lg4, 96, 4, test_temp, 0.90, 1.06, false, false, false, &mut r4, |_| {});
            assert_eq!(out1, out4, "Speculative K=4 output diverged from K=1 at temp={}!", test_temp);
            if test_temp == 0.0 {
                println!(
                    "  [Gate 5b| GPU Prefill & Spec K=4]   prefill_diff    = {:.3e} | K=1 == K=4 EXACT ({} B, {} dec batches, PASS)",
                    pf_diff, out4.len(), sp_stats.dec_batches
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // Asymmetric 2-Stage Multiscale Rigor Gates (Stage-0 Byte -> Stage-1 Mid -> Stage-2 Core MES-MoE)
    // -------------------------------------------------------------------------
    {
        // 2S-Gate 1: Strict Causality across 2-Stage Multiscale hierarchy
        let cfg2 = FlagshipConfig::small_gradcheck_2stage();
        let m2_c = FlagshipModel::new(cfg2.clone(), 321);
        let seq = 96usize;
        let x1: Vec<usize> = "2階層マルチスケールGalois検証: pub fn multiscale(&mut self) -> f32 { 3.14159 }\n"
            .as_bytes()
            .iter()
            .cycle()
            .take(seq)
            .map(|&b| b as usize)
            .collect();
        let mut x2 = x1.clone();
        for t in 48..seq {
            x2[t] = (x2[t] + 41) & 0x7F;
        }
        let lg1 = m2_c.forward_logits(&x1, 1, seq).0.to_vec();
        let lg2 = m2_c.forward_logits(&x2, 1, seq).0.to_vec();
        let leak2 = lg1[..48 * VOCAB_PAD]
            .iter()
            .zip(&lg2[..48 * VOCAB_PAD])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("  [2S-Gate 1 | 2-Stage Causality]     max_future_leak = {:.3e} (PASS == 0.00e0)", leak2);
        assert!(leak2 < 1e-6, "2-Stage causality leak detected: {:.3e}", leak2);

        // 2S-Gate 2: Central-Difference Analytical FD Gradcheck across Stage-0, Stage-1 Mid, 4-Slot2, and Stage-2 Core
        let seq_fd = 36usize;
        let toks_fd: Vec<usize> = "Multiscale 日本語 Rust 2-Stage MoE! 123456789"
            .as_bytes()
            .iter()
            .take(seq_fd + 1)
            .map(|&b| b as usize)
            .collect();
        let x_fd = &toks_fd[..seq_fd];
        let y_fd = &toks_fd[1..=seq_fd];

        let mut tr2 = FlagshipTrainer::new(FlagshipModel::new(cfg2.clone(), 888), false, false);
        tr2.zero_grad();
        let _ = tr2.forward_backward_accum(x_fd, y_fd, None, 1, seq_fd, 1.0, false);

        let eval_ce2_f64 = |m: &FlagshipModel| -> f64 {
            let lg = m.forward_logits(x_fd, 1, seq_fd).0.to_vec();
            let mut sum = 0.0f64;
            for t in 0..seq_fd {
                let row = &lg[t * VOCAB_PAD..(t + 1) * VOCAB_PAD];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = mx + row.iter().map(|&v| ((v as f64) - mx).exp()).sum::<f64>().ln();
                sum += lse - (row[y_fd[t]] as f64);
            }
            sum / (seq_fd as f64)
        };

        let eps = 5.0e-3f32;
        let checks2: [(&str, f32, Box<dyn Fn(&mut FlagshipModel, f32)>); 7] = [
            (
                "mid_enc.ffn_w2[5]",
                tr2.g_mid_enc[0].ffn_w2.to_vec()[5],
                Box::new(|m, d| { let mut v = m.mid_enc_blocks[0].ffn_w2.to_vec(); v[5] += d; m.mid_enc_blocks[0].ffn_w2 = Buf::from_slice(&v); }),
            ),
            (
                "w_up2[9]",
                tr2.g_w_up2.as_ref().unwrap().to_vec()[9],
                Box::new(|m, d| { let b = m.w_up2.as_mut().unwrap(); let mut v = b.to_vec(); v[9] += d; *b = Buf::from_slice(&v); }),
            ),
            (
                "core_moe.kv_gloc[1]",
                tr2.g_trunk[1].kv_gloc.as_ref().unwrap().to_vec()[1],
                Box::new(|m, d| { let b = m.trunk_blocks[1].kv_gloc.as_mut().unwrap(); let mut v = b.to_vec(); v[1] += d; *b = Buf::from_slice(&v); }),
            ),
            (
                "core_moe.tpr_qaks[2]",
                tr2.g_trunk[1].tpr_qaks.as_ref().unwrap().to_vec()[2],
                Box::new(|m, d| { let b = m.trunk_blocks[1].tpr_qaks.as_mut().unwrap(); let mut v = b.to_vec(); v[2] += d; *b = Buf::from_slice(&v); }),
            ),
            (
                "w_down2_4slot[7]",
                tr2.g_w_down2.as_ref().unwrap().to_vec()[7],
                Box::new(|m, d| { let b = m.w_down2.as_mut().unwrap(); let mut v = b.to_vec(); v[7] += d; *b = Buf::from_slice(&v); }),
            ),
            (
                "coarse_scale2[3]",
                tr2.g_coarse_scale2.as_ref().unwrap().to_vec()[3],
                Box::new(|m, d| { let b = m.coarse_scale2.as_mut().unwrap(); let mut v = b.to_vec(); v[3] += d; *b = Buf::from_slice(&v); }),
            ),
            (
                "mid_dec_moe.r_wfam[2]",
                tr2.g_mid_dec[1].r_wfam.as_ref().unwrap().to_vec()[2],
                Box::new(|m, d| { let b = m.mid_dec_blocks[1].r_wfam.as_mut().unwrap(); let mut v = b.to_vec(); v[2] += d; *b = Buf::from_slice(&v); }),
            ),
        ];

        let mut max_err2 = 0.0f32;
        for (name, ana, mutate) in &checks2 {
            let mut mp = FlagshipModel::new(cfg2.clone(), 888);
            mutate(&mut mp, eps);
            let mut mm = FlagshipModel::new(cfg2.clone(), 888);
            mutate(&mut mm, -eps);
            let num = ((eval_ce2_f64(&mp) - eval_ce2_f64(&mm)) / (2.0 * eps as f64)) as f32;
            let abs_err = (ana - num).abs();
            let err_norm = abs_err / ana.abs().max(num.abs()).max(1.0);
            max_err2 = max_err2.max(err_norm);
            println!("    2S-FD {:<21} ana={:+.5e} num={:+.5e} err={:.3e}", name, ana, num, err_norm);
        }
        assert!(max_err2 < 1.0e-3, "2-Stage Gradcheck max_err too large: {:.3e}", max_err2);
        println!("  [2S-Gate 2 | 2-Stage FD Gradcheck]  max_norm_err    = {:.3e} (PASS < 1.0e-3 across 7 multiscale modules)", max_err2);

        // 2S-Gate 3: 2-Stage Checkpointing Exactness (`mid_enc` + `trunk` + `mid_dec`)
        let seq_ck = 64usize;
        let x_ck: Vec<usize> = (0..seq_ck).map(|i| b'a' as usize + (i * 11) % 26).collect();
        let y_ck: Vec<usize> = (0..seq_ck).map(|i| b'a' as usize + (i * 11 + 1) % 26).collect();
        let mut tr2_full = FlagshipTrainer::new(FlagshipModel::new(cfg2.clone(), 919), true, false);
        let mut tr2_ckpt = FlagshipTrainer::new(FlagshipModel::new(cfg2.clone(), 919), true, true);
        tr2_full.zero_grad();
        tr2_ckpt.zero_grad();
        let lf2 = tr2_full.forward_backward_accum(&x_ck, &y_ck, None, 1, seq_ck, 1.0, false);
        let lc2 = tr2_ckpt.forward_backward_accum(&x_ck, &y_ck, None, 1, seq_ck, 1.0, false);
        let mut g_a = Vec::new();
        let mut g_b = Vec::new();
        for mg in &tr2_full.g_mid_enc { mg.collect(&mut g_a); }
        for tg in &tr2_full.g_trunk { tg.collect(&mut g_a); }
        for mg in &tr2_full.g_mid_dec { mg.collect(&mut g_a); }
        for mg in &tr2_ckpt.g_mid_enc { mg.collect(&mut g_b); }
        for tg in &tr2_ckpt.g_trunk { tg.collect(&mut g_b); }
        for mg in &tr2_ckpt.g_mid_dec { mg.collect(&mut g_b); }
        let mut max_gd2 = (lf2 - lc2).abs();
        for (a, b) in g_a.into_iter().zip(g_b.into_iter()) {
            for (&u, &v) in a.to_vec().iter().zip(b.to_vec().iter()) {
                max_gd2 = max_gd2.max((u - v).abs());
            }
        }
        println!("  [2S-Gate 3 | 2-Stage GradCkpt]      max_grad_diff   = {:.3e} (PASS == 0.00e0)", max_gd2);
        assert!(max_gd2 < 1e-6, "2-Stage grad_ckpt drift: {:.3e}", max_gd2);

        // 2S-Gate 3b: 100% GPU-Resident Router-1/2 + TollMlp Supervision + 3-Phase Tiled Core Equivalence
        // Proves `K=4` tiles x `B_tile=2` (`forward_backward_tiled_core`) == monolithic `B=8` (`forward_backward_accum_cpu_route`)
        let mut cfg2_t = FlagshipConfig::small_gradcheck_2stage();
        cfg2_t.use_toll = true;
        cfg2_t.h1_bits = 1.8;
        cfg2_t.h2_bits = 2.6;
        let k_tiles = 4usize;
        let b_tile = 2usize;
        let b_sup = k_tiles * b_tile;
        let seq_t = 64usize;
        let corp_t = "3-Phase Tiled Stage-0 + High-M Packed Core GPU Router検証: fn core_pack(x: &[f32]) -> f32 🚀\n".as_bytes();
        let mut x_t = Vec::with_capacity(b_sup * seq_t);
        let mut y_t = Vec::with_capacity(b_sup * seq_t);
        for bi in 0..b_sup {
            for t in 0..seq_t {
                x_t.push(corp_t[(bi * 19 + t) % corp_t.len()] as usize);
                y_t.push(corp_t[(bi * 19 + t + 1) % corp_t.len()] as usize);
            }
        }
        let mut tr_ref = FlagshipTrainer::new(FlagshipModel::new(cfg2_t.clone(), 929), false, false);
        let mut tr_til = FlagshipTrainer::new(FlagshipModel::new(cfg2_t, 929), false, false);
        tr_ref.zero_grad();
        tr_til.zero_grad();
        let l_ref = tr_ref.forward_backward_accum_cpu_route(&x_t, &y_t, None, b_sup, seq_t, 1.0, true, false);
        let l_til = tr_til.forward_backward_tiled_core(&x_t, &y_t, k_tiles, b_tile, seq_t, 1.0, true, false);
        tr_til.sync_gpu_routers();

        let mut max_tdiff = (l_ref - l_til).abs();
        let mut g_ref_v: Vec<&Buf> = Vec::new();
        let mut g_til_v: Vec<&Buf> = Vec::new();
        g_ref_v.extend([
            &tr_ref.g_emb, &tr_ref.g_w_aux, &tr_ref.g_w_route1, &tr_ref.g_w_up,
            &tr_ref.g_w_down, &tr_ref.g_lm_head,
            tr_ref.g_w_route2.as_ref().unwrap(), tr_ref.g_route2_norm.as_ref().unwrap(),
            tr_ref.g_w_up2.as_ref().unwrap(), tr_ref.g_w_down2.as_ref().unwrap(),
        ]);
        g_til_v.extend([
            &tr_til.g_emb, &tr_til.g_w_aux, &tr_til.g_w_route1, &tr_til.g_w_up,
            &tr_til.g_w_down, &tr_til.g_lm_head,
            tr_til.g_w_route2.as_ref().unwrap(), tr_til.g_route2_norm.as_ref().unwrap(),
            tr_til.g_w_up2.as_ref().unwrap(), tr_til.g_w_down2.as_ref().unwrap(),
        ]);
        for g in &tr_ref.g_engram_tables { g_ref_v.push(g); }
        for g in &tr_til.g_engram_tables { g_til_v.push(g); }
        tr_ref.g_enc.collect(&mut g_ref_v);
        tr_til.g_enc.collect(&mut g_til_v);
        for mg in &tr_ref.g_mid_enc { mg.collect(&mut g_ref_v); }
        for mg in &tr_til.g_mid_enc { mg.collect(&mut g_til_v); }
        for tg in &tr_ref.g_trunk { tg.collect(&mut g_ref_v); }
        for tg in &tr_til.g_trunk { tg.collect(&mut g_til_v); }
        for mg in &tr_ref.g_mid_dec { mg.collect(&mut g_ref_v); }
        for mg in &tr_til.g_mid_dec { mg.collect(&mut g_til_v); }
        for dg in &tr_ref.g_dec { dg.collect(&mut g_ref_v); }
        for dg in &tr_til.g_dec { dg.collect(&mut g_til_v); }
        for (a, b) in g_ref_v.into_iter().zip(g_til_v) {
            for (&u, &v) in a.to_vec().iter().zip(b.to_vec().iter()) {
                max_tdiff = max_tdiff.max((u - v).abs());
            }
        }
        let mut max_mdiff = 0.0f32;
        for (&u, &v) in tr_ref.model.mlp1.pack_state().iter().zip(tr_til.model.mlp1.pack_state().iter()) {
            max_mdiff = max_mdiff.max((u - v).abs());
        }
        for (&u, &v) in tr_ref.model.mlp2.as_ref().unwrap().pack_state().iter().zip(tr_til.model.mlp2.as_ref().unwrap().pack_state().iter()) {
            max_mdiff = max_mdiff.max((u - v).abs());
        }
        println!(
            "  [2S-Gate 3b| Tiled GPU-Router Core] max_grad_diff   = {:.3e} | mlp_diff = {:.3e} (4x2 == B=8 PASS)",
            max_tdiff, max_mdiff
        );
        assert!(max_tdiff < 5e-5, "Tiled GPU-Router Core grad drift vs CPU reference: {:.3e}", max_tdiff);
        assert!(max_mdiff < 1e-5, "GPU TollMlp Adam update drift vs CPU reference: {:.3e}", max_mdiff);

        // 2S-Gate 4: GALFLAG1 v2 Save/Load Roundtrip + v1 Backwards-Compat Check
        let m_v2 = FlagshipModel::new(cfg2.clone(), 2027);
        let ck2_path = "/tmp/galois_flagship_v2_verify.galois";
        m_v2.save_weights(ck2_path, 4321, 1.234).expect("save GALFLAG1 v2");
        let (rel_v2, st_v2, bpb_v2) = FlagshipModel::load_weights(ck2_path).expect("load GALFLAG1 v2");
        let _ = fs::remove_file(ck2_path);
        assert_eq!(st_v2, 4321);
        assert!((bpb_v2 - 1.234).abs() < 1e-9);
        let lg2_a = m_v2.forward_logits(&x_ck, 1, 64).0.to_vec();
        let lg2_b = rel_v2.forward_logits(&x_ck, 1, 64).0.to_vec();
        let diff_v2 = lg2_a.iter().zip(&lg2_b).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert_eq!(diff_v2, 0.0);
        println!("  [2S-Gate 4 | GALFLAG1 v2 Save/Load] max_logit_diff  = {:.3e} (PASS == 0.00e0)", diff_v2);

        // 2S-Gate 5 & 5b: True O(1) 2-Stage Stream (`step_byte` & `prefill` & `Spec K=4`) vs Parallel `forward_logits`
        let mut cfg2_s = FlagshipConfig::small_gradcheck_2stage();
        cfg2_s.use_toll = true;
        cfg2_s.h1_bits = 1.6;
        cfg2_s.h2_bits = 2.55; // fires ~25+ Stage-2 super-chunks over 192 bytes (> chunk_kv=16 bank commit!)
        let m2_s = FlagshipModel::new(cfg2_s, 5151);
        let sample_str = "Project Galois 2階層非対称マルチスケール検証: Stage0(Byte)->Stage1(Mid)->Stage2(Core MES-MoE) 🚀✨ ";
        let mut toks2: Vec<usize> = Vec::new();
        while toks2.len() < 192 {
            toks2.extend(sample_str.as_bytes().iter().map(|&b| b as usize));
        }
        toks2.truncate(192);

        let (lg2_par_b, _) = m2_s.forward_logits(&toks2, 1, 192);
        let lg2_par = lg2_par_b.to_vec();
        let mut st2 = FlagshipStreamState::new(&m2_s);
        let mut max_diff2 = 0.0f32;
        for (t, &tok) in toks2.iter().enumerate() {
            let (lg_step, _) = st2.step_byte(&m2_s, tok);
            let ref_slice = &lg2_par[t * VOCAB_PAD..(t + 1) * VOCAB_PAD];
            for j in 0..VOCAB_PAD {
                max_diff2 = max_diff2.max((lg_step[j] - ref_slice[j]).abs());
            }
        }
        let s1_skip = 100.0 * (1.0 - (st2.s1_calls as f64) / (st2.byte_steps as f64));
        let s2_skip = 100.0 * (1.0 - (st2.trunk_calls as f64) / (st2.byte_steps as f64));
        println!(
            "  [2S-Gate 5 | 2-Stage O(1) vs Par]   max_logit_diff  = {:.3e} | S1 {}/{} ({:.1}% skip), Core {}/{} ({:.1}% skip, PASS)",
            max_diff2, st2.s1_calls, st2.byte_steps, s1_skip, st2.trunk_calls, st2.byte_steps, s2_skip
        );
        assert!(max_diff2 < 2.5e-3, "2-Stage O(1) streaming mismatch vs parallel forward: {:.3e}", max_diff2);

        let mut st2_pf = FlagshipStreamState::new(&m2_s);
        let lg2_pf = st2_pf.prefill(&m2_s, &toks2);
        let ref2_last = &lg2_par[191 * VOCAB_PAD..192 * VOCAB_PAD];
        let pf_diff2 = lg2_pf.iter().zip(ref2_last).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(pf_diff2 < 2.5e-3, "2-Stage fast prefill mismatch vs parallel forward: {:.3e}", pf_diff2);

        let mut sp1 = FlagshipStreamState::new(&m2_s);
        let il1 = sp1.prefill(&m2_s, &toks2[..64]);
        let mut rg1 = Rng::new(8888);
        let (o1, _) = sp1.generate_speculative(&m2_s, &il1, 96, 1, 0.0, 0.90, 1.06, false, false, false, &mut rg1, |_| {});

        let mut sp4 = FlagshipStreamState::new(&m2_s);
        let il4 = sp4.prefill(&m2_s, &toks2[..64]);
        let mut rg4 = Rng::new(8888);
        let (o4, sp2_stats) = sp4.generate_speculative(&m2_s, &il4, 96, 4, 0.0, 0.90, 1.06, false, false, false, &mut rg4, |_| {});
        assert_eq!(o1, o4, "2-Stage Speculative K=4 diverged from K=1!");
        println!(
            "  [2S-Gate 5b| 2-Stage Prefill & K=4] prefill_diff    = {:.3e} | K=1 == K=4 EXACT ({} B, {} dec batches, PASS)",
            pf_diff2, o4.len(), sp2_stats.dec_batches
        );
    }

    // Print Modal 3.5B Flagship Architectural Spec Summary (zero GPU alloc)
    {
        let cfg35 = FlagshipConfig::from_tier("3.5b");
        let st35_mib = cfg35.constant_state_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "  [Spec Tier | 3.5B Modal Flagship]   Stage0(d={}, 1+{}L) -> Stage1(d={}, {}+{}L) -> Stage2(d={}, {}L Core MES-MoE) | O(1) State={:.2} MiB",
            cfg35.d_local, cfg35.n_dec, cfg35.d_mid, cfg35.mid_enc_is_moe.len(), cfg35.mid_dec_is_moe.len(),
            cfg35.d_trunk, cfg35.layer_is_moe.len(), st35_mib
        );
    }

    backend::set_tf32(true);
    backend::clear_pool();

    if skip_scale {
        println!("  [Gate 6 | Skipped via --skip-scale while active GPU training holds VRAM]");
        println!("  ALL RIGOR & STREAMING EQUIVALENCE GATES PASSED!");
        return;
    }

    // 6. Live RTX 5060 Ti 16GB Scale-Fit Verification for `255m`, `255m_2s`, `500m`, AND 2-Stage Multiscale `1b`!
    for tier in ["255m", "255m_2s", "500m", "1b"] {
        backend::clear_pool();
        let cfg = FlagshipConfig::from_tier(tier);
        let use_ckpt = true;
        let state_mib = cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
        let t0 = Instant::now();
        let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg, 42), true, use_ckpt);
        let n_params = tr.model.num_params();
        let trunk_pct = 100.0 * (tr.model.trunk_params() as f64) / (n_params as f64);

        let bsz = if tier == "500m" || tier == "1b" { 4usize } else { 8usize };
        let k_tiles = match tier {
            "255m_2s" => 4usize,
            "1b" => 3usize,
            _ => 2usize,
        };
        let seq = 1024usize;
        let tot_b = k_tiles * bsz * seq;
        let x: Vec<usize> = (0..tot_b).map(|i| 32 + (i * 17) % 90).collect();
        let y: Vec<usize> = (0..tot_b).map(|i| 32 + (i * 17 + 1) % 90).collect();

        // Warmup 1 step + timed 2 steps using 3-Phase Tiled Stage-0 + High-M Packed Core!
        tr.zero_grad();
        let _ = tr.forward_backward_tiled_core(&x, &y, k_tiles, bsz, seq, 1.0, true, false);
        let _ = tr.step_opt(3.0e-4, 0.05, 1.0, 1.0);
        backend::sync();

        let ts = Instant::now();
        for _ in 0..2 {
            tr.zero_grad();
            let _ = tr.forward_backward_tiled_core(&x, &y, k_tiles, bsz, seq, 1.0, true, true);
            let _ = tr.step_opt_ex(3.0e-4, 0.05, 1.0, 1.0, false);
        }
        backend::sync();
        let dt_s = ts.elapsed().as_secs_f64() / 2.0;
        let kb_s = (tot_b as f64 / 1024.0) / dt_s;
        let chunk_info = if tr.model.cfg.is_multiscale() {
            format!("c1={:.1}B c2={:.1}B M2={}", tr.last_c1_bytes, tr.last_c2_bytes, tr.last_core_tokens)
        } else {
            format!("c1={:.1}B M1={}", tr.last_c1_bytes, tr.last_core_tokens)
        };
        println!(
            "  [Gate 6 | {:<7} Tiled-Core Fit] {:>7.2}M (Core {:>4.1}%, {}) | State={:>5.2} MiB | {}x({}x{}) -> {:>5.1} KB/s ({:.2}s/step, {:.1}s)",
            tier.to_uppercase(), n_params as f64 / 1e6, trunk_pct, chunk_info, state_mib, k_tiles, bsz, seq, kb_s, dt_s, t0.elapsed().as_secs_f64()
        );
        drop(tr);
        backend::clear_pool();
    }
    println!("  ALL 1-STAGE & 2-STAGE RIGOR & 1.0B SCALE GATES PASSED!");
}

// =============================================================================
// 10. Subcommand 2: `pretrain` (Disk-Streamed Multi-Domain Pretraining)
// =============================================================================

#[cfg(unix)]
extern "C" {
    fn mmap(addr: *mut core::ffi::c_void, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut core::ffi::c_void;
    fn munmap(addr: *mut core::ffi::c_void, len: usize) -> i32;
    fn madvise(addr: *mut core::ffi::c_void, len: usize, advice: i32) -> i32;
}

struct DiskStreamSource {
    #[cfg(unix)]
    ptr: *const u8,
    #[cfg(not(unix))]
    file: File,
    #[cfg(not(unix))]
    scratch: Vec<u8>,
    len: u64,
}

#[cfg(unix)]
impl Drop for DiskStreamSource {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                let _ = munmap(self.ptr as *mut core::ffi::c_void, self.len as usize);
            }
        }
    }
}

impl DiskStreamSource {
    fn open(path: &str) -> Option<Self> {
        let f = File::open(path).ok()?;
        let len = f.metadata().ok()?.len();
        if len < 8192 {
            return None;
        }
        #[cfg(unix)]
        {
            use std::os::unix::io::AsRawFd;
            const PROT_READ: i32 = 1;
            const MAP_PRIVATE: i32 = 2;
            const MADV_RANDOM: i32 = 1;
            let raw = unsafe {
                mmap(core::ptr::null_mut(), len as usize, PROT_READ, MAP_PRIVATE, f.as_raw_fd(), 0)
            };
            if (raw as isize) == -1 || raw.is_null() {
                return None;
            }
            unsafe {
                let _ = madvise(raw, len as usize, MADV_RANDOM);
            }
            Some(Self { ptr: raw as *const u8, len })
        }
        #[cfg(not(unix))]
        {
            Some(Self { file: f, scratch: Vec::new(), len })
        }
    }

    fn sample_utf8_window(&mut self, seq_plus_1: usize, rng: &mut Rng, dst_x: &mut [usize], dst_y: &mut [usize]) {
        let margin = (seq_plus_1 + 16) as u64;
        let max_off = self.len.saturating_sub(margin).max(1);
        let off = rng.next_u64() % max_off;

        #[cfg(unix)]
        let raw: &[u8] = unsafe {
            std::slice::from_raw_parts(self.ptr.add(off as usize), seq_plus_1 + 8)
        };
        #[cfg(not(unix))]
        let raw: &[u8] = {
            use std::io::{Seek, SeekFrom};
            self.scratch.resize(seq_plus_1 + 8, b' ');
            if self.file.seek(SeekFrom::Start(off)).is_ok() {
                let _ = self.file.read_exact(&mut self.scratch);
            }
            &self.scratch
        };

        // Advance past any leading UTF-8 continuation bytes (0x80..0xBF) so window starts cleanly on a character boundary!
        let mut st = 0usize;
        while st < 4 && (raw[st] & 0xC0) == 0x80 {
            st += 1;
        }
        for j in 0..seq_plus_1 {
            let b = raw[st + j];
            if j < seq_plus_1 - 1 {
                dst_x[j] = b as usize;
            }
            if j > 0 {
                dst_y[j - 1] = b as usize;
            }
        }
    }
}

fn load_ja_fallback() -> Vec<u8> {
    if let Ok(b) = fs::read("data/flagship/ja_train.utf8") {
        if b.len() > 32768 { return b; }
    }
    if let Ok(tok) = BpeTokenizer::load_from_json("data/tokenizer_ja.json") {
        if let Ok(raw) = fs::read("data/val_ja.bin") {
            let n_tok = raw.len() / 2;
            let mut ids = Vec::with_capacity(n_tok);
            for i in 0..(n_tok * 9 / 10) {
                ids.push(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as usize);
            }
            return tok.decode(&ids).into_bytes();
        }
    }
    "日本語のサンプルテキストです。トークナイザ不要の定数メモリ言語モデルを学習しています。\n".repeat(1024).into_bytes()
}

fn load_ja_val_fallback() -> Vec<u8> {
    if let Ok(b) = fs::read("data/flagship/ja_val.utf8") {
        if b.len() > 8192 { return b; }
    }
    if let Ok(tok) = BpeTokenizer::load_from_json("data/tokenizer_ja.json") {
        if let Ok(raw) = fs::read("data/val_ja.bin") {
            let n_tok = raw.len() / 2;
            let mut ids = Vec::with_capacity(n_tok / 10);
            for i in (n_tok * 9 / 10)..n_tok {
                ids.push(u16::from_le_bytes([raw[2 * i], raw[2 * i + 1]]) as usize);
            }
            return tok.decode(&ids).into_bytes();
        }
    }
    "日本語の検証用テキストです。定数メモリでの精度を計測します。\n".repeat(256).into_bytes()
}

fn load_code_corpus(is_val: bool) -> Vec<u8> {
    let custom = if is_val { "data/flagship/code_val.utf8" } else { "data/flagship/code_train.utf8" };
    if let Ok(b) = fs::read(custom) {
        if b.len() > 8192 { return b; }
    }
    let mut s = String::new();
    if is_val {
        for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
            if let Ok(t) = fs::read_to_string(p) { s.push_str(&t); s.push('\n'); }
        }
    } else {
        for dir in ["src", "kernels"] {
            if let Ok(entries) = fs::read_dir(dir) {
                let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
                paths.sort();
                for p in paths {
                    let fname = p.file_name().and_then(|x| x.to_str()).unwrap_or("");
                    if fname == "bpe.rs" || fname == "hnet_arena.rs" { continue; }
                    if (fname.ends_with(".rs") || fname.ends_with(".cu")) && p.is_file() {
                        if let Ok(t) = fs::read_to_string(&p) { s.push_str(&t); s.push('\n'); }
                    }
                }
            }
        }
    }
    s.into_bytes()
}

fn eval_domain_bpb(model: &FlagshipModel, buf: &[u8], n_wins: usize, seq: usize) -> f64 {
    if buf.len() <= seq + 8 {
        return 8.0;
    }
    let stride = (buf.len() - seq - 2) / n_wins.max(1);
    let mut tot_nats = 0.0f64;
    let mut tot_bytes = 0usize;
    for w in 0..n_wins {
        let mut st = w * stride;
        while st + seq + 2 < buf.len() && (buf[st] & 0xC0) == 0x80 {
            st += 1;
        }
        if st + seq + 1 >= buf.len() { break; }
        let x: Vec<usize> = buf[st..st + seq].iter().map(|&b| b as usize).collect();
        let y: Vec<usize> = buf[st + 1..st + 1 + seq].iter().map(|&b| b as usize).collect();
        let (lg, _) = model.forward_logits(&x, 1, seq);
        let (ce, _) = backend::cross_entropy(&lg, &y, seq, VOCAB_PAD);
        tot_nats += (ce as f64) * (seq as f64);
        tot_bytes += seq;
    }
    (tot_nats / (tot_bytes.max(1) as f64)) / std::f64::consts::LN_2
}

pub fn generate_preview(model: &FlagshipModel, prompt: &str, max_bytes: usize, temp: f32, allow_eos: bool, seed: u64) -> (String, f64, f64) {
    let mut st = FlagshipStreamState::new(model);
    let mut rng = Rng::new(seed);
    let p_toks: Vec<usize> = prompt.as_bytes().iter().map(|&b| b as usize).collect();
    let init_lg = st.prefill(model, &p_toks);
    backend::sync();

    let t0 = Instant::now();
    let calls_before = st.trunk_calls;
    let steps_before = st.byte_steps;
    let (out_bytes, _) = st.generate_speculative(
        model, &init_lg, max_bytes, 1, temp, 0.90, 1.06, allow_eos, false, false, &mut rng, |_| {},
    );
    backend::sync();
    let dt = t0.elapsed().as_secs_f64().max(1e-6);
    let gen_steps = (st.byte_steps - steps_before).max(1);
    let gen_calls = st.trunk_calls - calls_before;
    let skip_pct = 100.0 * (1.0 - (gen_calls as f64) / (gen_steps as f64));
    let bps = (out_bytes.len() as f64) / dt;
    (String::from_utf8_lossy(&out_bytes).into_owned(), bps, skip_pct)
}

fn cosine_wsd_lr(frac: f64, max_lr: f32) -> f32 {
    if frac < 0.06 {
        return max_lr * ((frac / 0.06).max(0.05) as f32);
    }
    let p = (frac - 0.06) / 0.94;
    let min_lr = max_lr * 0.12;
    min_lr + 0.5 * (max_lr - min_lr) * (1.0 + (std::f64::consts::PI * p).cos() as f32)
}

pub fn run_pretrain(args: &[String]) {
    let mut tier = String::from("255m");
    let mut minutes = 45.0f64;
    let mut max_steps = 0usize;
    let mut batch = 0usize;
    let mut seq = 1024usize;
    let mut accum = 2usize;
    let mut explicit_accum = false;
    let mut core_tokens_opt: Option<usize> = None;
    let mut max_tiles_opt: Option<usize> = None;
    let mut lr = 0.0f32;
    let mut ckpt_dir = String::from("checkpoints_flagship/255m");
    let mut resume_path: Option<String> = None;
    let home_dir = std::env::var("HOME").unwrap_or_else(|_| String::from("."));
    let mut en_path = format!("{}/.hyph/data/train.bin", home_dir);
    let val_en_path = format!("{}/.hyph/data/val.bin", home_dir);
    let mut eval_every_s = 120.0f64;
    let mut use_rc_muon = false;
    let mut ref_bytes_opt: Option<usize> = None;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--opt" if i + 1 < args.len() => {
                use_rc_muon = matches!(args[i + 1].as_str(), "rc-muon" | "rc_muon" | "rcmuon" | "rc");
                i += 2;
            }
            "--rc-muon" => {
                use_rc_muon = true;
                i += 1;
            }
            "--ref-bytes" if i + 1 < args.len() => {
                ref_bytes_opt = Some(args[i + 1].parse().unwrap_or(8192).max(256));
                i += 2;
            }
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].clone();
                ckpt_dir = format!("checkpoints_flagship/{}", tier);
                i += 2;
            }
            "--minutes" if i + 1 < args.len() => { minutes = args[i + 1].parse().unwrap_or(45.0); i += 2; }
            "--steps" if i + 1 < args.len() => { max_steps = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--seq" if i + 1 < args.len() => { seq = args[i + 1].parse().unwrap_or(1024); i += 2; }
            "--accum" if i + 1 < args.len() => {
                accum = args[i + 1].parse().unwrap_or(2).max(1);
                explicit_accum = true;
                i += 2;
            }
            "--core-tokens" if i + 1 < args.len() => {
                core_tokens_opt = Some(args[i + 1].parse().unwrap_or(0));
                i += 2;
            }
            "--max-tiles" if i + 1 < args.len() => {
                max_tiles_opt = Some(args[i + 1].parse().unwrap_or(12).max(1));
                i += 2;
            }
            "--lr" if i + 1 < args.len() => { lr = args[i + 1].parse().unwrap_or(0.0); i += 2; }
            "--ckpt-dir" if i + 1 < args.len() => { ckpt_dir = args[i + 1].clone(); i += 2; }
            "--resume" if i + 1 < args.len() => { resume_path = Some(args[i + 1].clone()); i += 2; }
            "--en-bin" if i + 1 < args.len() => { en_path = args[i + 1].clone(); i += 2; }
            "--eval-every-s" if i + 1 < args.len() => { eval_every_s = args[i + 1].parse().unwrap_or(120.0); i += 2; }
            _ => { i += 1; }
        }
    }

    let (model, start_step, init_best) = if let Some(ref rp) = resume_path {
        let (m, st, bpb) = FlagshipModel::load_weights(rp).expect("load resume checkpoint");
        println!("  Resumed GALFLAG1 checkpoint `{}` at step {} (val_bpb={:.4})", rp, st, bpb);
        (m, st, if bpb > 0.0 { bpb } else { 99.0 })
    } else {
        (FlagshipModel::new(FlagshipConfig::from_tier(&tier), 42), 0, 99.0)
    };

    let (default_core_tokens, default_max_tiles) = if model.cfg.is_multiscale() {
        if model.cfg.d_trunk >= 1792 {
            (1280usize, 6usize)
        } else {
            (2560usize, 6usize)
        }
    } else if model.cfg.d_trunk >= 1536 {
        (2048usize, 4usize)
    } else {
        (3072usize, 4usize)
    };
    let core_tokens = match core_tokens_opt {
        Some(ct) => ct,
        None if explicit_accum => 0,
        None => default_core_tokens,
    };
    let max_tiles = max_tiles_opt.unwrap_or(default_max_tiles).max(accum);

    let is_large = model.cfg.d_trunk >= 1536;
    let use_ckpt = if args.iter().any(|a| a == "--no-grad-ckpt") {
        false
    } else if args.iter().any(|a| a == "--grad-ckpt") {
        true
    } else {
        is_large || (core_tokens > 0 && cfg!(feature = "cuda"))
    };
    if batch == 0 {
        batch = if model.cfg.d_trunk >= 1536 {
            if core_tokens > 0 && cfg!(feature = "cuda") { 4 } else { 2 }
        } else if core_tokens > 0 && cfg!(feature = "cuda") {
            8
        } else {
            4
        };
    }
    if lr <= 0.0 {
        lr = if model.cfg.d_trunk >= 2560 {
            2.2e-4
        } else if model.cfg.d_trunk >= 1792 {
            2.8e-4
        } else if model.cfg.d_trunk >= 1536 {
            3.2e-4
        } else {
            4.2e-4
        };
    }

    let n_params = model.num_params();
    let state_mib = model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
    let mut tr = FlagshipTrainer::new(model, true, use_ckpt);
    tr.step = start_step;
    if use_rc_muon {
        let ref_b = ref_bytes_opt.unwrap_or(batch * seq);
        tr.enable_rc_muon(ref_b);
        println!("  [Optimizer] RC-Muon enabled (Rate- & Coherence-Aware Spectral Update, ref_step_bytes={} B)", ref_b);
    }

    let mut en_disk = DiskStreamSource::open(&en_path);
    let mut ja_disk = DiskStreamSource::open("data/flagship/ja_train.utf8");
    let mut cd_disk = DiskStreamSource::open("data/flagship/code_train.utf8");
    let ja_mem = if ja_disk.is_none() { load_ja_fallback() } else { Vec::new() };
    let cd_mem = if cd_disk.is_none() { load_code_corpus(false) } else { Vec::new() };

    let en_val = {
        let mut v = vec![0u8; 512 * 1024];
        if let Ok(mut f) = File::open(&val_en_path) {
            let n = f.read(&mut v).unwrap_or(0);
            v.truncate(n);
        }
        if v.len() < 16384 {
            v = "Constant-memory language modeling on raw UTF-8 bytes without BPE tokenization.\n".repeat(512).into_bytes();
        }
        v
    };
    let ja_val = load_ja_val_fallback();
    let cd_val = load_code_corpus(true);

    fs::create_dir_all(&ckpt_dir).expect("create ckpt_dir");
    let log_path = format!("{}/pretrain_log.jsonl", ckpt_dir);

    println!("==========================================================================================");
    println!(
        "  GALOIS FLAGSHIP PRETRAIN | Tier={} ({:.2}M params, O(1) State={:.2} MiB)",
        tr.model.cfg.tier_name.to_uppercase(), n_params as f64 / 1e6, state_mib
    );
    if core_tokens > 0 {
        println!(
            "  3-Phase Tiled Core Packing: Tile={}x{} | TargetCoreTokens={} (max_tiles={}) | LR={:.1e} | Budget={:.1} min (max_steps={})",
            batch, seq, core_tokens, max_tiles, lr, minutes, max_steps
        );
    } else {
        println!(
            "  3-Phase Tiled Core Packing: Tile={}x{} x Tiles={} ({} B/step) | LR={:.1e} | Budget={:.1} min (max_steps={})",
            batch, seq, accum, batch * seq * accum, lr, minutes, max_steps
        );
    }
    println!(
        "  Streams: EN={} ({:.1} MB) | JA={} | Code={} -> CkptDir={}",
        en_path,
        en_disk.as_ref().map(|d| d.len as f64 / 1e6).unwrap_or(0.0),
        ja_disk.as_ref().map(|d| format!("disk {:.1} MB", d.len as f64 / 1e6)).unwrap_or_else(|| format!("mem {:.2} MB", ja_mem.len() as f64 / 1e6)),
        cd_disk.as_ref().map(|d| format!("disk {:.1} MB", d.len as f64 / 1e6)).unwrap_or_else(|| format!("mem {:.2} MB", cd_mem.len() as f64 / 1e6)),
        ckpt_dir
    );
    println!("==========================================================================================");
    let _ = io::stdout().flush();

    let total_secs = minutes * 60.0;
    let mut rng = Rng::new(20261213 + start_step as u64);
    let tile_rows = batch * seq;
    let mut x_all = vec![0usize; max_tiles * tile_rows];
    let mut y_all = vec![0usize; max_tiles * tile_rows];
    let mut ema_core_bytes = if tr.model.cfg.is_multiscale() {
        if start_step < 30 { 7.5f32 } else { 15.0f32 }
    } else if start_step < 30 {
        2.2f32
    } else {
        4.0f32
    };
    let mut locked_tiles = 0usize;

    let t_start = Instant::now();
    let mut last_eval_t = 0.0f64;
    let mut last_print_t = 0.0f64;
    let mut best_bpb = init_best;
    let mut bytes_processed = 0u64;
    let mut ema_bpb = 0.0f64;

    loop {
        let elapsed = t_start.elapsed().as_secs_f64();
        if (max_steps == 0 && elapsed >= total_secs) || (max_steps > 0 && tr.step >= start_step + max_steps) {
            break;
        }
        let frac = if max_steps > 0 {
            ((tr.step - start_step) as f64 / (max_steps as f64)).clamp(0.0, 1.0)
        } else {
            (elapsed / total_secs).clamp(0.0, 1.0)
        };
        tr.toll_warmup_frac = frac as f32;
        let cur_lr = cosine_wsd_lr(frac, lr);

        let n_tiles = if core_tokens > 0 && cfg!(feature = "cuda") {
            let est_core_per_tile = ((tile_rows as f32) / ema_core_bytes.max(1.0)).max(1.0);
            let raw_t = (((core_tokens as f32) / est_core_per_tile).round() as usize).clamp(accum.max(1), max_tiles);
            if locked_tiles == 0 {
                locked_tiles = raw_t;
            } else {
                let cur_est = (locked_tiles as f32) * est_core_per_tile;
                let lo = (core_tokens as f32) * 0.80;
                let hi = (core_tokens as f32) * 1.25;
                if cur_est < lo || cur_est > hi {
                    locked_tiles = raw_t;
                }
            }
            locked_tiles
        } else {
            accum.max(1)
        };
        let n_seqs = n_tiles * batch;
        let step_rows = n_tiles * tile_rows;

        tr.zero_grad();
        backend::fast_loss_reset();
        for g_bi in 0..n_seqs {
            let pick = (rng.next_u64() % 100) as usize;
            let dst_x = &mut x_all[g_bi * seq..(g_bi + 1) * seq];
            let dst_y = &mut y_all[g_bi * seq..(g_bi + 1) * seq];
            if pick < 40 {
                if let Some(ref mut d) = en_disk {
                    d.sample_utf8_window(seq + 1, &mut rng, dst_x, dst_y);
                } else {
                    sample_mem_window(&en_val, seq, &mut rng, dst_x, dst_y);
                }
            } else if pick < 75 {
                if let Some(ref mut d) = ja_disk {
                    d.sample_utf8_window(seq + 1, &mut rng, dst_x, dst_y);
                } else {
                    sample_mem_window(&ja_mem, seq, &mut rng, dst_x, dst_y);
                }
            } else if let Some(ref mut d) = cd_disk {
                d.sample_utf8_window(seq + 1, &mut rng, dst_x, dst_y);
            } else {
                sample_mem_window(&cd_mem, seq, &mut rng, dst_x, dst_y);
            }
        }
        let step_loss = tr.forward_backward_tiled_core(
            &x_all[..step_rows],
            &y_all[..step_rows],
            n_tiles,
            batch,
            seq,
            1.0,
            true,
            true,
        );
        bytes_processed += step_rows as u64;
        let obs_cb = if tr.model.cfg.is_multiscale() { tr.last_c2_bytes } else { tr.last_c1_bytes };
        let alpha_cb = if tr.step < start_step + 40 { 0.35 } else { 0.15 };
        ema_core_bytes = (1.0 - alpha_cb) * ema_core_bytes + alpha_cb * obs_cb.clamp(1.5, 48.0);

        let should_print = (t_start.elapsed().as_secs_f64() - last_print_t >= 15.0)
            || (tr.step == start_step)
            || (max_steps > 0 && tr.step + 1 >= start_step + max_steps);
        let gnorm = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, should_print);

        let now_s = t_start.elapsed().as_secs_f64();
        if should_print {
            let cur_loss = if cfg!(feature = "cuda") { backend::fast_loss_read() } else { step_loss };
            let train_bpb = (cur_loss as f64) / std::f64::consts::LN_2;
            ema_bpb = if ema_bpb == 0.0 { train_bpb } else { 0.85 * ema_bpb + 0.15 * train_bpb };
            backend::sync();
            let kb_s = (bytes_processed as f64 / 1024.0) / now_s.max(1e-6);
            let gates = tr.model.avg_expert_gates();
            let chunk_str = if tr.model.cfg.is_multiscale() {
                format!("c1={:.2}B c2={:.2}B ({}t M2={})", tr.last_c1_bytes, tr.last_c2_bytes, n_tiles, tr.last_core_tokens)
            } else {
                format!("chunk={:.2}B ({}t M1={})", tr.last_c1_bytes, n_tiles, tr.last_core_tokens)
            };
            let rc_str = if tr.rc_muon {
                let (rm, rsnr, rcos) = tr.last_rc_telem;
                format!(" | RC=[x{:.2} snr={:.2} cos={:+.2}]", rm, rsnr, rcos)
            } else {
                String::new()
            };
            println!(
                "  [step {:>5} | {:>5.1}m | {:>6.1} MB | {:>5.1} KB/s] train_bpb={:.4} (ema={:.4}) | lr={:.2e} gn={:.2} | {} | MoE=[KV {:.0}/{:.0}% TPR {:.0}/{:.0}%]{}",
                tr.step, now_s / 60.0, bytes_processed as f64 / 1e6, kb_s,
                train_bpb, ema_bpb, cur_lr, gnorm, chunk_str,
                gates[0] * 100.0, gates[1] * 100.0, gates[2] * 100.0, gates[3] * 100.0, rc_str
            );
            let _ = io::stdout().flush();
            last_print_t = now_s;
        }

        if now_s - last_eval_t >= eval_every_s {
            tr.sync_gpu_routers();
            backend::sync();
            let bpb_en = eval_domain_bpb(&tr.model, &en_val, 6, 1024);
            let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, 6, 1024);
            let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, 4, 1024);
            let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;

            let latest_p = format!("{}/latest.galois", ckpt_dir);
            tr.model.save_weights(&latest_p, tr.step, bpb_all).expect("save latest.galois");
            let mut tag = "";
            if bpb_all < best_bpb {
                best_bpb = bpb_all;
                let best_p = format!("{}/best.galois", ckpt_dir);
                tr.model.save_weights(&best_p, tr.step, bpb_all).expect("save best.galois");
                tag = " *BEST*";
            }

            let (samp_ja, bps, skip_pct) = generate_preview(&tr.model, "言語モデルのメモリ効率において、", 140, 0.8, false, 777 + tr.step as u64);
            println!(
                "  >>> [EVAL step {} @ {:.1}m] Val BPB={:.4} (EN={:.4} JA={:.4} Code={:.4}){} | Stream {:.0} B/s ({:.1}% skip)\n      Sample: {}",
                tr.step, now_s / 60.0, bpb_all, bpb_en, bpb_ja, bpb_cd, tag,
                bps, skip_pct, samp_ja.replace('\n', "⏎")
            );
            let _ = io::stdout().flush();

            if let Ok(mut lf) = OpenOptions::new().create(true).append(true).open(&log_path) {
                let gates = tr.model.avg_expert_gates();
                let _ = writeln!(
                    lf,
                    "{{\"step\":{},\"elapsed_s\":{:.1},\"mb_seen\":{:.2},\"train_ema_bpb\":{:.5},\"val_all\":{:.5},\"val_en\":{:.5},\"val_ja\":{:.5},\"val_code\":{:.5},\"chunk_b\":{:.3},\"gates\":[{:.4},{:.4},{:.4},{:.4}]}}",
                    tr.step, now_s, bytes_processed as f64 / 1e6, ema_bpb, bpb_all, bpb_en, bpb_ja, bpb_cd,
                    tr.last_c1_bytes, gates[0], gates[1], gates[2], gates[3]
                );
            }
            last_eval_t = now_s;
        }
    }

    tr.sync_gpu_routers();
    backend::sync();
    let bpb_en = eval_domain_bpb(&tr.model, &en_val, 8, 1024);
    let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, 8, 1024);
    let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, 6, 1024);
    let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;
    let latest_p = format!("{}/latest.galois", ckpt_dir);
    tr.model.save_weights(&latest_p, tr.step, bpb_all).expect("save final latest.galois");
    if bpb_all <= best_bpb {
        let best_p = format!("{}/best.galois", ckpt_dir);
        tr.model.save_weights(&best_p, tr.step, bpb_all).expect("save final best.galois");
    }
    println!(
        "  [PRETRAIN COMPLETE] step={} | Final Val BPB={:.4} (EN={:.4} JA={:.4} Code={:.4}) -> saved `{}`",
        tr.step, bpb_all, bpb_en, bpb_ja, bpb_cd, latest_p
    );
}

fn sample_mem_window(src: &[u8], seq: usize, rng: &mut Rng, dst_x: &mut [usize], dst_y: &mut [usize]) {
    let max_off = src.len().saturating_sub(seq + 8).max(1);
    let mut off = (rng.next_u64() as usize) % max_off;
    while off + seq + 2 < src.len() && (src[off] & 0xC0) == 0x80 {
        off += 1;
    }
    for j in 0..seq {
        dst_x[j] = src[(off + j) % src.len()] as usize;
        dst_y[j] = src[(off + j + 1) % src.len()] as usize;
    }
}

// =============================================================================
// 11. Subcommand 3: `sft` (Stage-2 Conversational & Code Assistant SFT w/ EOS=256)
// =============================================================================
//
// Binary SFT Record Format (`data/flagship/chat_sft.bin`):
//   Repeated records of `[u32 prompt_len_le][u32 resp_len_le][prompt UTF-8 bytes][resp UTF-8 bytes]`
//   Formatted into causal sequences:
//     `<|user|>\n{prompt}\n<|assistant|>\n{resp}` + `EOS_TOKEN (256)`
//   Loss is masked strictly onto `{resp}` bytes + `EOS_TOKEN (256)`!

struct SftTurn {
    prompt: Vec<u8>,
    response: Vec<u8>,
}

fn load_sft_turns(path: &str) -> Vec<SftTurn> {
    let mut turns = Vec::new();
    if let Ok(raw) = fs::read(path) {
        let mut pos = 0usize;
        while pos + 8 <= raw.len() {
            let plen = u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
            let rlen = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]]) as usize;
            pos += 8;
            if pos + plen + rlen > raw.len() { break; }
            if plen > 0 && rlen > 0 {
                turns.push(SftTurn {
                    prompt: raw[pos..pos + plen].to_vec(),
                    response: raw[pos + plen..pos + plen + rlen].to_vec(),
                });
            }
            pos += plen + rlen;
        }
    }
    if turns.is_empty() {
        panic!("SFT dataset file `{}` not found or empty; run `scripts/prepare_flagship_data.py` first.", path);
    }
    turns
}

fn pack_sft_batch(
    turns: &[SftTurn],
    batch: usize,
    seq: usize,
    rng: &mut Rng,
) -> (Vec<usize>, Vec<usize>, Vec<i32>, Vec<usize>) {
    let mut x_b = vec![b'\n' as usize; batch * seq];
    let mut y_b = vec![b'\n' as usize; batch * seq];
    let mut scored_rows: Vec<i32> = Vec::with_capacity(batch * seq / 2);
    let mut scored_tgts: Vec<usize> = Vec::with_capacity(batch * seq / 2);

    for bi in 0..batch {
        let base = bi * seq;
        let mut cur = 0usize;
        let mut attempts = 0usize;
        while cur + 64 < seq && attempts < 8 {
            attempts += 1;
            let turn = &turns[(rng.next_u64() as usize) % turns.len()];
            let mut prefix = Vec::with_capacity(32 + turn.prompt.len());
            prefix.extend_from_slice(b"<|user|>\n");
            prefix.extend_from_slice(&turn.prompt);
            prefix.extend_from_slice(b"\n<|assistant|>\n");

            let total_need = prefix.len() + turn.response.len() + 2; // + EOS + trailing \n
            if cur > 0 && cur + total_need > seq {
                break;
            }
            if prefix.len() + 16 >= seq {
                continue;
            }

            // Write prefix bytes (unscored inputs)
            for &b in &prefix {
                if cur >= seq { break; }
                x_b[base + cur] = b as usize;
                cur += 1;
            }
            // Write assistant response bytes: prediction happens at `pos - 1 -> resp[k]`,
            // and final byte of response predicts `EOS_TOKEN (256)`!
            let max_resp = (seq.saturating_sub(cur + 1)).min(turn.response.len());
            let truncated = max_resp < turn.response.len();
            for k in 0..max_resp {
                let tok = turn.response[k] as usize;
                // Position `cur - 1` predicts `tok`!
                let pred_row = base + cur - 1;
                y_b[pred_row] = tok;
                scored_rows.push(pred_row as i32);
                scored_tgts.push(tok);

                x_b[base + cur] = tok;
                cur += 1;
            }
            if !truncated && cur <= seq {
                let eos_pred_row = base + cur - 1;
                y_b[eos_pred_row] = EOS_TOKEN;
                scored_rows.push(eos_pred_row as i32);
                scored_tgts.push(EOS_TOKEN);
                if cur < seq {
                    x_b[base + cur] = b'\n' as usize;
                    cur += 1;
                }
            }
        }
        // Fill unweighted dense targets for Aux byte head continuity
        for t in 0..(seq - 1) {
            if y_b[base + t] == b'\n' as usize {
                let nx = x_b[base + t + 1];
                y_b[base + t] = if nx < 256 { nx } else { b'\n' as usize };
            }
        }
    }

    if scored_rows.is_empty() {
        scored_rows.push(0);
        scored_tgts.push(y_b[0]);
    }
    (x_b, y_b, scored_rows, scored_tgts)
}

pub fn run_sft(args: &[String]) {
    let mut from_ckpt = String::from("checkpoints_flagship/255m/best.galois");
    let mut out_ckpt = String::from("checkpoints_flagship/255m/chat.galois");
    let mut sft_bin = String::from("data/flagship/chat_sft_train.bin");
    let mut minutes = 20.0f64;
    let mut max_steps = 0usize;
    let mut batch = 0usize;
    let mut seq = 1024usize;
    let mut accum = 2usize;
    let mut lr = 1.5e-4f32;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--from" if i + 1 < args.len() => { from_ckpt = args[i + 1].clone(); i += 2; }
            "--out" if i + 1 < args.len() => { out_ckpt = args[i + 1].clone(); i += 2; }
            "--data" if i + 1 < args.len() => { sft_bin = args[i + 1].clone(); i += 2; }
            "--minutes" if i + 1 < args.len() => { minutes = args[i + 1].parse().unwrap_or(20.0); i += 2; }
            "--steps" if i + 1 < args.len() => { max_steps = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--seq" if i + 1 < args.len() => { seq = args[i + 1].parse().unwrap_or(1024); i += 2; }
            "--accum" if i + 1 < args.len() => { accum = args[i + 1].parse().unwrap_or(2).max(1); i += 2; }
            "--lr" if i + 1 < args.len() => { lr = args[i + 1].parse().unwrap_or(1.5e-4); i += 2; }
            _ => { i += 1; }
        }
    }

    let (model, pre_step, pre_bpb) = FlagshipModel::load_weights(&from_ckpt).expect("load --from pretrained checkpoint");
    if batch == 0 {
        batch = if model.cfg.d_trunk >= 1536 { 2 } else { 4 };
    }
    let turns = load_sft_turns(&sft_bin);
    println!("==========================================================================================");
    println!(
        "  GALOIS STAGE-2 CHAT SFT | From `{}` (step {}, pre_bpb={:.4}) -> `{}`",
        from_ckpt, pre_step, pre_bpb, out_ckpt
    );
    println!(
        "  Loaded {} conversational/code SFT turns | Batch={}x{}x{} | LR={:.1e} | Budget={:.1}m",
        turns.len(), batch, seq, accum, lr, minutes
    );
    println!("==========================================================================================");

    let mut tr = FlagshipTrainer::new(model, true, true);
    let mut rng = Rng::new(9192026);
    let inv_acc = 1.0 / (accum as f32);
    let total_secs = minutes * 60.0;
    let t0 = Instant::now();
    let mut last_print = 0.0f64;
    let mut last_save = 0.0f64;
    let mut ema_loss = 0.0f64;

    loop {
        let el = t0.elapsed().as_secs_f64();
        if (max_steps == 0 && el >= total_secs) || (max_steps > 0 && tr.step >= max_steps) {
            break;
        }
        let frac = if max_steps > 0 {
            (tr.step as f64 / max_steps as f64).clamp(0.0, 1.0)
        } else {
            (el / total_secs).clamp(0.0, 1.0)
        };
        let cur_lr = cosine_wsd_lr(frac, lr);

        tr.zero_grad();
        backend::loss_reset();
        let mut st_loss = 0.0f32;
        for ac in 0..accum {
            let (xb, yb, s_rows, s_tgts) = pack_sft_batch(&turns, batch, seq, &mut rng);
            st_loss += tr.forward_backward_accum_ex(
                &xb, &yb, Some((&s_rows, &s_tgts)), batch, seq, inv_acc, ac + 1 == accum, true,
            );
        }
        let should_print = (t0.elapsed().as_secs_f64() - last_print >= 15.0)
            || (tr.step == 0)
            || (max_steps > 0 && tr.step + 1 >= max_steps);
        let gn = tr.step_opt_ex(cur_lr, 0.03, 1.0, 1.0, should_print);

        let now = t0.elapsed().as_secs_f64();
        if should_print {
            let cur_loss = if cfg!(feature = "cuda") { backend::loss_read() } else { st_loss };
            let bpb = (cur_loss as f64) / std::f64::consts::LN_2;
            ema_loss = if ema_loss == 0.0 { bpb } else { 0.85 * ema_loss + 0.15 * bpb };
            backend::sync();
            println!(
                "  [SFT step {:>4} | {:>4.1}m] resp_bpb={:.4} (ema={:.4}) | lr={:.2e} gn={:.2}",
                tr.step, now / 60.0, bpb, ema_loss, cur_lr, gn
            );
            let _ = io::stdout().flush();
            last_print = now;
        }
        if now - last_save >= 120.0 {
            tr.sync_gpu_routers();
            backend::sync();
            tr.model.save_weights(&out_ckpt, pre_step + tr.step, ema_loss).expect("save chat.galois");
            let test_p = "<|user|>\nRustでベクタの合計を求める短い関数を書いてください。\n<|assistant|>\n";
            let (ans, bps, skip_p) = generate_preview(&tr.model, test_p, 220, 0.65, true, 1234 + tr.step as u64);
            println!(
                "  >>> [SFT SAMPLE @ {:.1}m | {:.0} B/s, {:.1}% skip]: {}",
                now / 60.0, bps, skip_p, ans.replace('\n', "⏎")
            );
            let _ = io::stdout().flush();
            last_save = now;
        }
    }

    tr.sync_gpu_routers();
    backend::sync();
    tr.model.save_weights(&out_ckpt, pre_step + tr.step, ema_loss).expect("save final chat.galois");
    println!("  [SFT COMPLETE] Saved conversational O(1) model -> `{}`", out_ckpt);
}

// =============================================================================
// 12. Subcommand 4: `chat` (`galois chat` True O(1) Interactive Streaming REPL)
// =============================================================================

pub fn run_chat_cli(args: &[String]) {
    let mut ckpt_path = String::new();
    for cand in [
        "checkpoints_flagship/255m/chat.galois",
        "checkpoints_flagship/255m/best.galois",
        "checkpoints_flagship/255m/latest.galois",
    ] {
        if Path::new(cand).exists() {
            ckpt_path = cand.to_string();
            break;
        }
    }

    let mut elastic_cap: Option<usize> = None;
    let mut temp = 0.70f32;
    let mut top_p = 0.90f32;
    let mut rep_pen = 1.06f32;
    let mut max_bytes = 768usize;
    let mut spec_k = 1usize;
    let mut one_prompt: Option<String> = None;
    let mut raw_completion = false;
    let mut seed = 20261213u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" | "--model" | "-m" if i + 1 < args.len() => { ckpt_path = args[i + 1].clone(); i += 2; }
            "--elastic-cap" | "--cap" if i + 1 < args.len() => { elastic_cap = args[i + 1].parse().ok(); i += 2; }
            "--temp" | "-t" if i + 1 < args.len() => { temp = args[i + 1].parse().unwrap_or(0.70); i += 2; }
            "--top-p" if i + 1 < args.len() => { top_p = args[i + 1].parse().unwrap_or(0.90); i += 2; }
            "--rep-pen" if i + 1 < args.len() => { rep_pen = args[i + 1].parse().unwrap_or(1.06); i += 2; }
            "--max-bytes" if i + 1 < args.len() => { max_bytes = args[i + 1].parse().unwrap_or(768); i += 2; }
            "--spec-k" if i + 1 < args.len() => { spec_k = args[i + 1].parse().unwrap_or(4).clamp(1, 8); i += 2; }
            "--prompt" | "-p" if i + 1 < args.len() => { one_prompt = Some(args[i + 1].clone()); i += 2; }
            "--raw" => { raw_completion = true; i += 1; }
            "--seed" if i + 1 < args.len() => { seed = args[i + 1].parse().unwrap_or(20261213); i += 2; }
            _ => { i += 1; }
        }
    }

    if ckpt_path.is_empty() {
        eprintln!("Error: No .galois checkpoint found. Pass `--ckpt <path.galois>` or train via `galois flagship pretrain`.");
        return;
    }

    let (mut model, step, val_bpb) = FlagshipModel::load_weights(&ckpt_path).expect("load GALFLAG1 checkpoint");
    if let Some(nc) = elastic_cap {
        model.set_elastic_kv_cap(nc);
    }
    let n_params = model.num_params();
    let state_mib = model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);

    if let Some(prompt_str) = one_prompt {
        let formatted = if raw_completion {
            prompt_str.clone()
        } else {
            format!("<|user|>\n{}\n<|assistant|>\n", prompt_str)
        };
        let mut st = FlagshipStreamState::new(&model);
        let mut rng = Rng::new(seed);
        let p_toks: Vec<usize> = formatted.as_bytes().iter().map(|&b| b as usize).collect();
        let init_lg = st.prefill(&model, &p_toks);
        if raw_completion {
            print!("{}", prompt_str);
        }
        let _ = io::stdout().flush();
        backend::sync();

        let t0 = Instant::now();
        let c0 = st.trunk_calls;
        let s0 = st.byte_steps;
        let (recent, sp) = st.generate_speculative(
            &model,
            &init_lg,
            max_bytes,
            spec_k,
            temp,
            top_p,
            rep_pen,
            !raw_completion,
            !raw_completion,
            false,
            &mut rng,
            |ch_s| {
                print!("{}", ch_s);
                let _ = io::stdout().flush();
            },
        );
        backend::sync();
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let gs = (st.byte_steps - s0).max(1);
        let gc = st.trunk_calls - c0;
        let acc_pct = if sp.draft_proposed > 0 {
            100.0 * (sp.draft_accepted as f64) / (sp.draft_proposed as f64)
        } else {
            0.0
        };
        println!(
            "\n\n[Galois {} ({:.1}M) | {} B in {:.3}s ({:.1} B/s, spec_k={} acc={:.1}%) | Trunk skipped {:.1}% | Constant O(1) State {:.2} MiB (KV cap={})]",
            model.cfg.tier_name.to_uppercase(), n_params as f64 / 1e6,
            recent.len(), dt, recent.len() as f64 / dt, spec_k, acc_pct,
            100.0 * (1.0 - gc as f64 / gs as f64), state_mib, model.cfg.cap_kv
        );
        return;
    }

    println!("==========================================================================================");
    println!(
        "  Galois Chat — Tokenizer-Free O(1)-Memory GPU Streaming REPL (`{}` | {:.2}M params)",
        model.cfg.tier_name.to_uppercase(), n_params as f64 / 1e6
    );
    println!(
        "  Checkpoint: `{}` (step {}, bpb {:.4}) | Constant State: {:.2} MiB (MES-KV cap={}, spec_k={})",
        ckpt_path, step, val_bpb, state_mib, model.cfg.cap_kv, spec_k
    );
    println!("  Commands: `/reset` clear state | `/stats` telemetry | `/cap <N>` elastic KV | `/spec <K>` draft K | `/quit`");
    println!("==========================================================================================");

    let mut st = FlagshipStreamState::new(&model);
    let mut rng = Rng::new(seed);
    let stdin = io::stdin();

    loop {
        print!("\nyou> ");
        let _ = io::stdout().flush();
        let mut line = String::new();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let msg = line.trim();
        if msg.is_empty() { continue; }
        if msg == "/quit" || msg == "/exit" { break; }
        if msg == "/reset" {
            st = FlagshipStreamState::new(&model);
            println!("  [O(1) stream state reset to 0 bytes]");
            continue;
        }
        if msg == "/stats" {
            let skip_p = if st.byte_steps > 0 {
                100.0 * (1.0 - st.trunk_calls as f64 / st.byte_steps as f64)
            } else { 0.0 };
            println!(
                "  [Stream Telemetry] total_bytes={} | trunk_calls={} ({:.1}% skipped) | O(1) state={:.2} MiB (MES-KV cap={}, spec_k={})",
                st.byte_steps, st.trunk_calls, skip_p,
                model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0),
                model.cfg.cap_kv, spec_k
            );
            continue;
        }
        if let Some(rest) = msg.strip_prefix("/spec ") {
            if let Ok(nk) = rest.trim().parse::<usize>() {
                spec_k = nk.clamp(1, 8);
                println!("  [Intra-Chunk Speculative Decoding] Set spec_k={}", spec_k);
            }
            continue;
        }
        if let Some(rest) = msg.strip_prefix("/cap ") {
            if let Ok(nc) = rest.trim().parse::<usize>() {
                model.set_elastic_kv_cap(nc.clamp(16, 1024));
                st = FlagshipStreamState::new(&model);
                println!(
                    "  [Post-Hoc Elastic MES-KV] Expanded slot bank to cap={} (O(1) state={:.2} MiB, state reset)",
                    model.cfg.cap_kv, model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0)
                );
            }
            continue;
        }

        let turn_prefix = format!("<|user|>\n{}\n<|assistant|>\n", msg);
        let p_toks: Vec<usize> = turn_prefix.as_bytes().iter().map(|&b| b as usize).collect();
        let init_lg = st.prefill(&model, &p_toks);

        print!("galois> ");
        let _ = io::stdout().flush();
        backend::sync();
        let t0 = Instant::now();
        let c0 = st.trunk_calls;
        let s0 = st.byte_steps;
        let (recent, sp) = st.generate_speculative(
            &model,
            &init_lg,
            max_bytes,
            spec_k,
            temp,
            top_p,
            rep_pen,
            true,
            true,
            true,
            &mut rng,
            |s| {
                print!("{}", s);
                let _ = io::stdout().flush();
            },
        );
        backend::sync();
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let gs = (st.byte_steps - s0).max(1);
        let gc = st.trunk_calls - c0;
        let acc_pct = if sp.draft_proposed > 0 {
            100.0 * (sp.draft_accepted as f64) / (sp.draft_proposed as f64)
        } else {
            0.0
        };
        println!(
            "\n  ({:.1} B/s [spec_k={} acc={:.0}%] | {:.1}% Trunk skip | ctx={} B | O(1) state={:.2} MiB)",
            recent.len() as f64 / dt, spec_k, acc_pct,
            100.0 * (1.0 - gc as f64 / gs as f64), st.byte_steps,
            model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0)
        );
    }
}

// =============================================================================
// 13. Subcommand 5: `bench-decode` (Prefill + GPU-Resident + Speculative Benchmark)
// =============================================================================

pub fn run_bench_decode(args: &[String]) {
    let mut ckpt_path = String::new();
    let mut tier = String::from("tiny");
    let mut gen_bytes = 512usize;
    let mut spec_k = 4usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" | "--model" if i + 1 < args.len() => { ckpt_path = args[i + 1].clone(); i += 2; }
            "--tier" if i + 1 < args.len() => { tier = args[i + 1].clone(); i += 2; }
            "--bytes" if i + 1 < args.len() => { gen_bytes = args[i + 1].parse().unwrap_or(512); i += 2; }
            "--spec-k" if i + 1 < args.len() => { spec_k = args[i + 1].parse().unwrap_or(4).clamp(2, 8); i += 2; }
            _ => { i += 1; }
        }
    }

    let model = if !ckpt_path.is_empty() && Path::new(&ckpt_path).exists() {
        let (m, st, bpb) = FlagshipModel::load_weights(&ckpt_path).expect("load ckpt");
        println!("  Loaded `{}` (step {}, val_bpb={:.4})", ckpt_path, st, bpb);
        m
    } else {
        FlagshipModel::new(FlagshipConfig::from_tier(&tier), 2026)
    };

    let n_params = model.num_params();
    let state_mib = model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
    let prompt_base = "Project Galois 定数メモリ O(1) 推論ベンチマーク: pub fn fast_stream(x: &[f32]) -> f32 { x.iter().sum() }\n";
    let prompt_str = prompt_base.repeat(12); // ~1.2 KB prompt
    let p_toks: Vec<usize> = prompt_str.as_bytes().iter().map(|&b| b as usize).collect();

    // Warmup GPU & slab pool
    {
        let mut warm = FlagshipStreamState::new(&model);
        let _ = warm.prefill(&model, &p_toks);
        backend::sync();
    }

    // 1. Measure Batched Prompt Prefill Throughput
    let mut st_1 = FlagshipStreamState::new(&model);
    backend::sync();
    let t_pf = Instant::now();
    let lg_1 = st_1.prefill(&model, &p_toks);
    backend::sync();
    let pf_s = t_pf.elapsed().as_secs_f64().max(1e-6);
    let pf_kbs = (p_toks.len() as f64 / 1024.0) / pf_s;

    // 2. Measure 1-Byte GPU-Resident Decode (`spec_k = 1`, `temp = 0.0`)
    let mut r1 = Rng::new(42);
    let m1_0 = st_1.s1_calls;
    let c1_0 = st_1.trunk_calls;
    let s1_0 = st_1.byte_steps;
    let t_d1 = Instant::now();
    let (out_1, _) = st_1.generate_speculative(&model, &lg_1, gen_bytes, 1, 0.0, 1.0, 1.06, false, false, false, &mut r1, |_| {});
    backend::sync();
    let d1_s = t_d1.elapsed().as_secs_f64().max(1e-6);
    let bps_1 = (out_1.len() as f64) / d1_s;
    let gen_steps_1 = (st_1.byte_steps - s1_0).max(1) as f64;
    let skip_s1 = 100.0 * (1.0 - (st_1.s1_calls - m1_0) as f64 / gen_steps_1);
    let skip_1 = 100.0 * (1.0 - (st_1.trunk_calls - c1_0) as f64 / gen_steps_1);

    // 3. Measure Multi-Byte Intra-Chunk Speculative Decode (`spec_k = K`, `temp = 0.0`)
    let mut st_k = FlagshipStreamState::new(&model);
    let lg_k = st_k.prefill(&model, &p_toks);
    backend::sync();
    let mut rk = Rng::new(42);
    let t_dk = Instant::now();
    let (out_k, sp) = st_k.generate_speculative(&model, &lg_k, gen_bytes, spec_k, 0.0, 1.0, 1.06, false, false, false, &mut rk, |_| {});
    backend::sync();
    let dk_s = t_dk.elapsed().as_secs_f64().max(1e-6);
    let bps_k = (out_k.len() as f64) / dk_s;

    assert_eq!(out_1, out_k, "Speculative K={} output mismatch vs K=1!", spec_k);
    let acc_pct = if sp.draft_proposed > 0 {
        100.0 * (sp.draft_accepted as f64) / (sp.draft_proposed as f64)
    } else {
        0.0
    };

    println!("==========================================================================================");
    println!(
        "  GALOIS GPU STREAMING BENCHMARK | Tier={} ({:.2}M params, O(1) State={:.2} MiB)",
        model.cfg.tier_name.to_uppercase(), n_params as f64 / 1e6, state_mib
    );
    println!("  Prompt Prefill ({} B)         : {:>8.1} KB/s ({:.2} ms)", p_toks.len(), pf_kbs, pf_s * 1e3);
    if model.cfg.is_multiscale() {
        println!("  GPU-Resident 1-Byte (K=1)      : {:>8.1} B/s  (Stage-1 skip {:.1}% | Core Stage-2 skip {:.1}%)", bps_1, skip_s1, skip_1);
    } else {
        println!("  GPU-Resident 1-Byte (K=1)      : {:>8.1} B/s  (Trunk skip {:.1}%)", bps_1, skip_1);
    }
    println!(
        "  GPU-Resident + Speculative K={}: {:>8.1} B/s  ({:.2}x vs K=1 | draft acc {:.1}% | EXACT match)",
        spec_k, bps_k, bps_k / bps_1.max(1e-6), acc_pct
    );
    println!("==========================================================================================");
}

// =============================================================================
// 14. Subcommand 6: `shift-bench` (1-Byte Prefix Insertion Shift-Invariance & O(1) Memory Stability)
//     Evaluates dynamic `ICENet v2` vs Fixed-Stride `K=4` / `K=24` packing under prefix insertions
//     (`" "`, `"\n"`, `"あ"`), motivated by Altena (2026, DOI: 10.5281/zenodo.25148415).
// =============================================================================

fn cosine_sim_slice(a: &[f32], b: &[f32]) -> f64 {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = x as f64;
        let yf = y as f64;
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
    }
    if na <= 1e-20 || nb <= 1e-20 {
        return 1.0;
    }
    (dot / (na.sqrt() * nb.sqrt())).clamp(-1.0, 1.0)
}

fn best_match_bank_key_cosine(orig: &[Vec<Vec<f32>>], shifted: &[Vec<Vec<f32>>]) -> f64 {
    let mut sum = 0.0f64;
    let mut cnt = 0usize;
    for (la, lb) in orig.iter().zip(shifted.iter()) {
        if la.is_empty() || lb.is_empty() {
            continue;
        }
        for ka in la {
            let mut best = -1.0f64;
            for kb in lb {
                let c = cosine_sim_slice(ka, kb);
                if c > best {
                    best = c;
                }
            }
            sum += best;
            cnt += 1;
        }
    }
    if cnt == 0 { 1.0 } else { sum / (cnt as f64) }
}

fn fixed_stride_resync_and_splits(raw: &[u8], prefix_len: usize, stride: usize) -> (f64, usize) {
    // Fixed-stride boundaries on `raw` occur at `k * stride - 1`.
    // Under `prefix_len` insertion, shifted boundaries in original coordinates occur at `k * stride - 1 - prefix_len`.
    let mut total = 0usize;
    let mut matched = 0usize;
    let mut mid_splits = 0usize;

    let mut dfa = 0u8;
    for (idx, &b) in raw.iter().enumerate() {
        dfa = UTF8_DFA_257.step_stream(dfa, b as usize);
        if (idx + 1) % stride == 0 {
            if dfa != 0 {
                mid_splits += 1;
            }
            if idx >= 32 {
                total += 1;
                if (idx + 1 + prefix_len) % stride == 0 {
                    matched += 1;
                }
            }
        }
    }
    let pct = if total == 0 { 0.0 } else { 100.0 * (matched as f64) / (total as f64) };
    (pct, mid_splits)
}

pub fn run_shift_bench(args: &[String]) {
    let mut ckpt_path = String::new();
    for cand in [
        "checkpoints_flagship/255m/chat.galois",
        "checkpoints_flagship/255m/best.galois",
        "checkpoints_flagship/255m/latest.galois",
    ] {
        if Path::new(cand).exists() {
            ckpt_path = cand.to_string();
            break;
        }
    }
    let mut tier = String::from("tiny");
    let mut use_tier_override = false;
    let mut elastic_cap: usize = 256;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" | "--model" if i + 1 < args.len() => { ckpt_path = args[i + 1].clone(); use_tier_override = false; i += 2; }
            "--tier" if i + 1 < args.len() => { tier = args[i + 1].clone(); use_tier_override = true; i += 2; }
            "--elastic-cap" if i + 1 < args.len() => { elastic_cap = args[i + 1].parse().unwrap_or(256); i += 2; }
            _ => { i += 1; }
        }
    }

    let mut model = if !use_tier_override && !ckpt_path.is_empty() && Path::new(&ckpt_path).exists() {
        let (m, st, bpb) = FlagshipModel::load_weights(&ckpt_path).expect("load ckpt for shift-bench");
        println!("  Loaded checkpoint `{}` (step {}, val_bpb={:.4})", ckpt_path, st, bpb);
        m
    } else {
        FlagshipModel::new(FlagshipConfig::from_tier(&tier), 2026)
    };

    let base_cap = model.cfg.cap_kv;
    let domains: [(&str, &str); 3] = [
        (
            "English",
            "Constant-memory language models avoid quadratic KV cache growth by routing salient conceptual spans into fixed-capacity associative memory slots while maintaining strict causal invariance under arbitrary byte stream perturbations. ",
        ),
        (
            "Japanese",
            "トークナイザ不要の言語モデルにおいて、固定バイト幅の分割は先頭1バイトの挿入で後続すべての境界位相が崩壊するが、情報量とUTF-8オートマトンに基づく動的チャンクは数バイト以内に境界を再同期させ記憶キーを保護する。",
        ),
        (
            "RustCode",
            "pub fn verify_shift_invariance(buf: &[u8], cap: usize) -> (f64, usize) {\n    let mut acc = 0usize;\n    for (i, &b) in buf.iter().enumerate() {\n        if (b & 0xC0) != 0x80 { acc += i ^ cap; }\n    }\n    (acc as f64, buf.len())\n}\n",
        ),
    ];
    let prefixes: [(&str, &str); 3] = [("1B Space `\" \"`", " "), ("1B Newline `\"\\n\"`", "\n"), ("3B UTF-8 `\"あ\"`", "あ")];

    println!("==========================================================================================");
    println!(
        "  GALOIS 1-BYTE / 3-BYTE PREFIX SHIFT-INVARIANCE & O(1) MEMORY STABILITY BENCHMARK (`{}`)",
        model.cfg.tier_name.to_uppercase()
    );
    println!("==========================================================================================");

    for (p_label, p_str) in &prefixes {
        let p_len = p_str.len();
        let mut resync_sum = 0.0f64;
        let mut s2_resync_sum = 0.0f64;
        let mut lag_sum = 0.0f64;
        let mut kv_cos_sum = 0.0f64;
        let mut tpr_cos_sum = 0.0f64;
        let mut tail_agree_sum = 0.0f64;
        let mut ice_splits = 0usize;
        let mut fix4_resync_sum = 0.0f64;
        let mut fix4_splits = 0usize;
        let mut fix24_resync_sum = 0.0f64;
        let mut fix24_splits = 0usize;

        for (_, dom_sample) in &domains {
            let text = dom_sample.repeat(4); // ~850-1100 bytes (> 64 chunks so MES-KV commits multiple blocks!)
            let orig_bytes = text.as_bytes();
            let mut shifted_text = String::with_capacity(p_len + text.len());
            shifted_text.push_str(p_str);
            shifted_text.push_str(&text);
            let sh_bytes = shifted_text.as_bytes();

            let (f4_r, f4_s) = fixed_stride_resync_and_splits(orig_bytes, p_len, 4);
            let (f24_r, f24_s) = fixed_stride_resync_and_splits(orig_bytes, p_len, 24);
            fix4_resync_sum += f4_r;
            fix4_splits += f4_s;
            fix24_resync_sum += f24_r;
            fix24_splits += f24_s;

            let orig_toks: Vec<usize> = orig_bytes.iter().map(|&b| b as usize).collect();
            let sh_toks: Vec<usize> = sh_bytes.iter().map(|&b| b as usize).collect();

            let mut st_o = FlagshipStreamState::new(&model);
            st_o.record_boundaries = true;
            let mut tail_o = Vec::new();
            let tail_start = orig_toks.len().saturating_sub(64);
            for (idx, &tk) in orig_toks.iter().enumerate() {
                let (lg, _) = st_o.step_byte(&model, tk);
                if idx >= tail_start {
                    let top1 = lg[..256]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|x| x.0)
                        .unwrap_or(0);
                    tail_o.push(top1);
                }
            }
            let snap_o = st_o.extract_memory_snapshot();

            let mut st_s = FlagshipStreamState::new(&model);
            st_s.record_boundaries = true;
            let mut tail_s = Vec::new();
            for (idx, &tk) in sh_toks.iter().enumerate() {
                let (lg, _) = st_s.step_byte(&model, tk);
                if idx >= p_len + tail_start {
                    let top1 = lg[..256]
                        .iter()
                        .enumerate()
                        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap_or(std::cmp::Ordering::Equal))
                        .map(|x| x.0)
                        .unwrap_or(0);
                    tail_s.push(top1);
                }
            }
            let snap_s = st_s.extract_memory_snapshot();
            ice_splits += snap_o.mid_utf8_splits + snap_s.mid_utf8_splits;

            // Boundary re-sync in original coordinates (excluding byte 0 bootstrap)
            let sh_mapped: Vec<usize> = snap_s
                .chunk_boundaries
                .iter()
                .filter_map(|&b| if b >= p_len { Some(b - p_len) } else { None })
                .collect();

            let mut first_lock_byte = orig_bytes.len();
            for &bo in snap_o.chunk_boundaries.iter().skip(1) {
                if sh_mapped.binary_search(&bo).is_ok() {
                    first_lock_byte = bo;
                    break;
                }
            }
            let eval_after = 48usize;
            let orig_post: Vec<usize> = snap_o.chunk_boundaries.iter().copied().filter(|&b| b >= eval_after).collect();
            let hit_post = orig_post.iter().filter(|&&b| sh_mapped.binary_search(&b).is_ok()).count();
            let resync_pct = if orig_post.is_empty() {
                100.0
            } else {
                100.0 * (hit_post as f64) / (orig_post.len() as f64)
            };

            resync_sum += resync_pct;
            if model.cfg.is_multiscale() {
                let sh_s2: Vec<usize> = snap_s
                    .s2_boundaries
                    .iter()
                    .filter_map(|&b| if b >= p_len { Some(b - p_len) } else { None })
                    .collect();
                let orig_s2_post: Vec<usize> = snap_o.s2_boundaries.iter().copied().filter(|&b| b >= 96).collect();
                let hit_s2 = orig_s2_post.iter().filter(|&&b| sh_s2.binary_search(&b).is_ok()).count();
                let s2_pct = if orig_s2_post.is_empty() {
                    100.0
                } else {
                    100.0 * (hit_s2 as f64) / (orig_s2_post.len() as f64)
                };
                s2_resync_sum += s2_pct;
            }
            lag_sum += first_lock_byte.min(orig_bytes.len()) as f64;
            kv_cos_sum += best_match_bank_key_cosine(&snap_o.mes_kv_active_keys, &snap_s.mes_kv_active_keys);

            let tpr_c = if snap_o.tpr_states.is_empty() {
                1.0
            } else {
                snap_o
                    .tpr_states
                    .iter()
                    .zip(&snap_s.tpr_states)
                    .map(|(a, b)| cosine_sim_slice(a, b))
                    .sum::<f64>()
                    / (snap_o.tpr_states.len() as f64)
            };
            tpr_cos_sum += tpr_c;

            let agree = tail_o
                .iter()
                .zip(&tail_s)
                .filter(|(a, b)| a == b)
                .count() as f64
                / (tail_o.len().max(1) as f64)
                * 100.0;
            tail_agree_sum += agree;
        }

        println!("  Perturbation: {}", p_label);
        println!(
            "    Fixed-4B   (MegaByte-style) : Re-Sync={:>6.2}% | Mid-UTF8 Splits={}",
            fix4_resync_sum / 3.0, fix4_splits
        );
        println!(
            "    Fixed-24B  (PixelOmni-style): Re-Sync={:>6.2}% | Mid-UTF8 Splits={}",
            fix24_resync_sum / 3.0, fix24_splits
        );
        if model.cfg.is_multiscale() {
            println!(
                "    2-Stage Galois (Ours)       : S1 Re-Sync={:>6.2}% (lag {:.1} B) | S2 Super-Chunk Re-Sync={:>6.2}% | Mid-UTF8 Splits={} | MES-KV Cos={:.4} | DTPR-H Cos={:.4} | Tail Agree={:.1}%",
                resync_sum / 3.0, lag_sum / 3.0, s2_resync_sum / 3.0, ice_splits, kv_cos_sum / 3.0, tpr_cos_sum / 3.0, tail_agree_sum / 3.0
            );
        } else {
            println!(
                "    ICENet v2 x MES-MoE (Ours)  : Re-Sync={:>6.2}% (lock lag {:.1} B) | Mid-UTF8 Splits={} | MES-KV Key Cos={:.4} | DTPR-H Cos={:.4} | Tail Top-1 Agree={:.1}%",
                resync_sum / 3.0, lag_sum / 3.0, ice_splits, kv_cos_sum / 3.0, tpr_cos_sum / 3.0, tail_agree_sum / 3.0
            );
        }
    }

    // Post-Hoc Elastic Slot Scaling Check (`base_cap` -> `elastic_cap`)
    model.set_elastic_kv_cap(elastic_cap);
    let mib_el = model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
    let long_probe = domains[1].1.repeat(12); // > 3.5 KB Japanese long stream
    let lp_toks: Vec<usize> = long_probe.as_bytes().iter().map(|&b| b as usize).collect();
    let mut st_el = FlagshipStreamState::new(&model);
    let lg_el = st_el.prefill(&model, &lp_toks);
    assert_eq!(lg_el.len(), VOCAB_PAD);
    model.set_elastic_kv_cap(base_cap);
    println!(
        "  [Post-Hoc Elastic NoPE Slot Scaling] cap_kv {} -> {} verified cleanly ({} B JA stream, O(1) State={:.2} MiB)",
        base_cap, elastic_cap, lp_toks.len(), mib_el
    );
    println!("==========================================================================================");
}

pub fn run_rc_muon_arena(args: &[String]) {
    let mut tier = String::from("2stage_tiny");
    let mut total_tiles = 400usize; // 400 tiles * 8192 B = 3.28 MB exact Iso-Byte stream
    let mut batch = 8usize;
    let mut seq = 1024usize;
    let mut base_lr = 4.2e-4f32;
    let mut wall_secs = 20.0f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tier" if i + 1 < args.len() => { tier = args[i + 1].clone(); i += 2; }
            "--tiles" if i + 1 < args.len() => { total_tiles = (args[i + 1].parse().unwrap_or(400) / 4 * 4).max(16); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap_or(8).max(1); i += 2; }
            "--seq" if i + 1 < args.len() => { seq = args[i + 1].parse().unwrap_or(1024).max(64); i += 2; }
            "--lr" if i + 1 < args.len() => { base_lr = args[i + 1].parse().unwrap_or(4.2e-4); i += 2; }
            "--wall-secs" if i + 1 < args.len() => { wall_secs = args[i + 1].parse().unwrap_or(20.0); i += 2; }
            _ => { i += 1; }
        }
    }

    let home_dir = std::env::var("HOME").unwrap_or_else(|_| String::from("."));
    let en_path = format!("{}/.hyph/data/train.bin", home_dir);
    let val_en_path = format!("{}/.hyph/data/val.bin", home_dir);
    let mut en_disk = DiskStreamSource::open(&en_path);
    let mut ja_disk = DiskStreamSource::open("data/flagship/ja_train.utf8");
    let mut cd_disk = DiskStreamSource::open("data/flagship/code_train.utf8");
    let ja_mem = if ja_disk.is_none() { load_ja_fallback() } else { Vec::new() };
    let cd_mem = if cd_disk.is_none() { load_code_corpus(false) } else { Vec::new() };
    let en_val = {
        let mut v = vec![0u8; 512 * 1024];
        if let Ok(mut f) = File::open(&val_en_path) {
            let n = f.read(&mut v).unwrap_or(0);
            v.truncate(n);
        }
        if v.len() < 16384 {
            v = "Constant-memory language modeling on raw UTF-8 bytes without BPE tokenization.\n".repeat(512).into_bytes();
        }
        v
    };
    let ja_val = load_ja_val_fallback();
    let cd_val = load_code_corpus(true);

    let cfg = FlagshipConfig::from_tier(&tier);
    let m0 = FlagshipModel::new(cfg.clone(), 42);
    let n_params = m0.num_params();
    drop(m0);
    let tile_rows = batch * seq;
    let total_bytes = total_tiles * tile_rows;

    println!("==========================================================================================");
    println!(
        "  RC-MUON VERIFICATION & A/B ARENA | Tier={} ({:.2}M params, Multiscale={})",
        cfg.tier_name, n_params as f64 / 1e6, cfg.is_multiscale()
    );
    println!(
        "  Tile={}x{} ({} B) | Iso-Byte Stream={} tiles ({:.2} MB) | Base LR={:.2e} | WallClk={:.0}s",
        batch, seq, tile_rows, total_tiles, total_bytes as f64 / 1e6, base_lr, wall_secs
    );
    println!("==========================================================================================");

    // Pre-sample deterministic tile stream so 1-Tile and 4-Tile models consume the EXACT same bytes
    let mut rng_data = Rng::new(20261214);
    let mut stream_x = vec![0usize; total_bytes];
    let mut stream_y = vec![0usize; total_bytes];
    for g_bi in 0..(total_tiles * batch) {
        let pick = (rng_data.next_u64() % 100) as usize;
        let dx = &mut stream_x[g_bi * seq..(g_bi + 1) * seq];
        let dy = &mut stream_y[g_bi * seq..(g_bi + 1) * seq];
        if pick < 40 {
            if let Some(ref mut d) = en_disk { d.sample_utf8_window(seq + 1, &mut rng_data, dx, dy); }
            else { sample_mem_window(&en_val, seq, &mut rng_data, dx, dy); }
        } else if pick < 75 {
            if let Some(ref mut d) = ja_disk { d.sample_utf8_window(seq + 1, &mut rng_data, dx, dy); }
            else { sample_mem_window(&ja_mem, seq, &mut rng_data, dx, dy); }
        } else if let Some(ref mut d) = cd_disk {
            d.sample_utf8_window(seq + 1, &mut rng_data, dx, dy);
        } else {
            sample_mem_window(&cd_mem, seq, &mut rng_data, dx, dy);
        }
    }

    // -------------------------------------------------------------------------
    // Gate 1: Mathematical & Dynamic Tile-Switching Rigor Check (`1t -> 4t -> 2t -> 3t`)
    // -------------------------------------------------------------------------
    {
        let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
        tr.enable_rc_muon(tile_rows);
        let schedule = [1usize, 4, 2, 3, 4, 1];
        let mut cur_off = 0usize;
        for (si, &nt) in schedule.iter().enumerate() {
            let sr = nt * tile_rows;
            tr.zero_grad();
            backend::fast_loss_reset();
            let sl = tr.forward_backward_tiled_core(
                &stream_x[cur_off..cur_off + sr],
                &stream_y[cur_off..cur_off + sr],
                nt, batch, seq, 1.0, true, false,
            );
            let gn = tr.step_opt_ex(base_lr, 0.05, 1.0, 1.0, true);
            let loss_v = if cfg!(feature = "cuda") { backend::fast_loss_read() } else { sl };
            let (rm, rsnr, rcos) = tr.last_rc_telem;
            assert!(loss_v.is_finite() && gn.is_finite() && rm.is_finite(), "RC-Muon non-finite at step {}", si);
            assert!((0.0..=1.0001).contains(&rsnr), "RC-Muon c_snr out of [0,1]: {}", rsnr);
            assert!((-1.0001..=1.0001).contains(&rcos), "RC-Muon cos out of [-1,1]: {}", rcos);
            cur_off += sr;
        }
        println!(
            "  [Gate 1 PASS] Dynamic Tile-Switching (1t->4t->2t->3t->4t->1t) finite & convexity-bounded | tau_cum={:.1}",
            tr.tau_data_cum
        );
    }

    // -------------------------------------------------------------------------
    // Gate 2: Iso-Byte Tile-Invariance & Convergence Arena (Identical Seed & Exact Same Byte Stream)
    // -------------------------------------------------------------------------
    println!("\n  --- Gate 2: Iso-Byte Convergence Arena ({:.2} MB exact shared byte stream, seed=42) ---", total_bytes as f64 / 1e6);
    struct Variant {
        name: &'static str,
        n_tiles: usize,
        use_rc: bool,
        lr_mult: f32,
    }
    let variants = [
        Variant { name: "1. NorMuon (1-Tile, 8KB/step)       ", n_tiles: 1, use_rc: false, lr_mult: 1.0 },
        Variant { name: "2. NorMuon (4-Tile, 32KB/step, 1xLR)", n_tiles: 4, use_rc: false, lr_mult: 1.0 },
        Variant { name: "3. NorMuon (4-Tile, Sqrt-2xLR)      ", n_tiles: 4, use_rc: false, lr_mult: 2.0 },
        Variant { name: "4. RC-Muon (1-Tile, 8KB/step)       ", n_tiles: 1, use_rc: true,  lr_mult: 1.0 },
        Variant { name: "5. RC-Muon (4-Tile, 32KB/step, 1xLR)", n_tiles: 4, use_rc: true,  lr_mult: 1.0 },
    ];

    for v in &variants {
        let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
        if v.use_rc {
            tr.enable_rc_muon(tile_rows);
        }
        let n_steps = total_tiles / v.n_tiles;
        let step_bytes = v.n_tiles * tile_rows;
        backend::sync();
        let t0 = Instant::now();
        let mut mid_bpb = 0.0f64;
        for st in 0..n_steps {
            let frac = (st as f64) / (n_steps.max(1) as f64);
            tr.toll_warmup_frac = frac as f32;
            let cur_lr = cosine_wsd_lr(frac, base_lr * v.lr_mult);
            let off = st * step_bytes;
            tr.zero_grad();
            backend::fast_loss_reset();
            let _ = tr.forward_backward_tiled_core(
                &stream_x[off..off + step_bytes],
                &stream_y[off..off + step_bytes],
                v.n_tiles, batch, seq, 1.0, true, true,
            );
            let read_stat = st + 1 == n_steps || st + 1 == n_steps / 2;
            let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, read_stat);
            if st + 1 == n_steps / 2 {
                tr.sync_gpu_routers();
                backend::sync();
                let e_en = eval_domain_bpb(&tr.model, &en_val, 4, 1024);
                let e_ja = eval_domain_bpb(&tr.model, &ja_val, 4, 1024);
                let e_cd = eval_domain_bpb(&tr.model, &cd_val, 3, 1024);
                mid_bpb = 0.40 * e_en + 0.35 * e_ja + 0.25 * e_cd;
            }
        }
        tr.sync_gpu_routers();
        backend::sync();
        let dt = t0.elapsed().as_secs_f64();
        let kb_s = (total_bytes as f64 / 1024.0) / dt.max(1e-6);
        let bpb_en = eval_domain_bpb(&tr.model, &en_val, 6, 1024);
        let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, 6, 1024);
        let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, 4, 1024);
        let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;
        let rc_note = if v.use_rc {
            let (rm, rsnr, rcos) = tr.last_rc_telem;
            format!(" | RC=[x{:.2} snr={:.2} cos={:+.2}]", rm, rsnr, rcos)
        } else {
            String::new()
        };
        println!(
            "  {} | steps={:>3} | {:>5.1} KB/s | @50%={:.4} -> Final Val={:.4} (EN={:.4} JA={:.4} Code={:.4}){}",
            v.name, n_steps, kb_s, mid_bpb, bpb_all, bpb_en, bpb_ja, bpb_cd, rc_note
        );
        let _ = io::stdout().flush();
    }

    // -------------------------------------------------------------------------
    // Gate 3: Equal Wall-Clock Dynamic Tiled-Core Arena (`wall_secs` each, TargetCoreTokens=2048)
    // -------------------------------------------------------------------------
    if wall_secs > 1.0 {
        println!("\n  --- Gate 3: Equal Wall-Clock Dynamic Tiled-Core Showdown ({:.1}s each, TargetCoreTokens=2048) ---", wall_secs);
        for &(label, use_rc) in &[
            ("Baseline NorMuon (Dynamic Tiled Core)", false),
            ("RC-Muon          (Dynamic Tiled Core)", true),
        ] {
            let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 42), true, true);
            if use_rc {
                tr.enable_rc_muon(tile_rows);
            }
            let max_tiles = 6usize;
            let core_tokens = 2048usize;
            let mut rng = Rng::new(77777);
            let mut x_all = vec![0usize; max_tiles * tile_rows];
            let mut y_all = vec![0usize; max_tiles * tile_rows];
            let mut ema_cb = if cfg.is_multiscale() { 9.0f32 } else { 3.0f32 };
            let mut locked_tiles = 0usize;
            let mut bytes_seen = 0u64;
            backend::sync();
            let t0 = Instant::now();
            loop {
                let el = t0.elapsed().as_secs_f64();
                if el >= wall_secs {
                    break;
                }
                let frac = (el / wall_secs).clamp(0.0, 1.0);
                tr.toll_warmup_frac = frac as f32;
                let cur_lr = cosine_wsd_lr(frac, base_lr);
                let est_core_per_tile = ((tile_rows as f32) / ema_cb.max(1.0)).max(1.0);
                let raw_t = (((core_tokens as f32) / est_core_per_tile).round() as usize).clamp(1, max_tiles);
                if locked_tiles == 0 {
                    locked_tiles = raw_t;
                } else {
                    let cur_est = (locked_tiles as f32) * est_core_per_tile;
                    if cur_est < (core_tokens as f32) * 0.80 || cur_est > (core_tokens as f32) * 1.25 {
                        locked_tiles = raw_t;
                    }
                }
                let n_tiles = locked_tiles;
                let n_seqs = n_tiles * batch;
                let step_rows = n_tiles * tile_rows;
                for g_bi in 0..n_seqs {
                    let base_tile = ((rng.next_u64() as usize) % (total_tiles * batch)) * seq;
                    x_all[g_bi * seq..(g_bi + 1) * seq].copy_from_slice(&stream_x[base_tile..base_tile + seq]);
                    y_all[g_bi * seq..(g_bi + 1) * seq].copy_from_slice(&stream_y[base_tile..base_tile + seq]);
                }
                tr.zero_grad();
                backend::fast_loss_reset();
                let _ = tr.forward_backward_tiled_core(
                    &x_all[..step_rows], &y_all[..step_rows], n_tiles, batch, seq, 1.0, true, true,
                );
                bytes_seen += step_rows as u64;
                let obs_cb = if cfg.is_multiscale() { tr.last_c2_bytes } else { tr.last_c1_bytes };
                ema_cb = 0.85 * ema_cb + 0.15 * obs_cb.clamp(1.5, 48.0);
                let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, false);
            }
            let _ = backend::rc_muon_read_telemetry();
            tr.sync_gpu_routers();
            backend::sync();
            let dt = t0.elapsed().as_secs_f64();
            let kb_s = (bytes_seen as f64 / 1024.0) / dt.max(1e-6);
            let bpb_en = eval_domain_bpb(&tr.model, &en_val, 6, 1024);
            let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, 6, 1024);
            let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, 4, 1024);
            let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;
            println!(
                "  {} | steps={:>4} ({:>5.2} MB, {:>5.1} KB/s) | Val BPB={:.4} (EN={:.4} JA={:.4} Code={:.4})",
                label, tr.step, bytes_seen as f64 / 1e6, kb_s, bpb_all, bpb_en, bpb_ja, bpb_cd
            );
            let _ = io::stdout().flush();
        }
    }
    println!("==========================================================================================");
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("verify");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match sub {
        "verify" => run_verify_args(rest),
        "pretrain" => run_pretrain(rest),
        "sft" => run_sft(rest),
        "chat" | "generate" => run_chat_cli(rest),
        "bench-decode" | "bench" => run_bench_decode(rest),
        "shift-bench" | "shift" => run_shift_bench(rest),
        "rc-muon-arena" | "rc-muon" => run_rc_muon_arena(rest),
        _ => {
            println!("Usage: galois flagship <verify|pretrain|sft|chat|bench-decode|shift-bench|rc-muon-arena> [options]");
            println!("   or: galois chat --ckpt <path.galois> [--elastic-cap 256] [--spec-k 4] [--prompt \"...\"]");
        }
    }
}
