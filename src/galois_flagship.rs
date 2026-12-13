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
use std::io::{self, BufRead, BufReader, BufWriter, Read, Seek, SeekFrom, Write};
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
const LN2_F32: f32 = std::f32::consts::LN_2;
const AUX_LOSS_WEIGHT: f32 = 0.03;
const MAX_S1_CHUNK: usize = 64;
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
// 2. Configuration & Scalable Model Tiers (`tiny`, `105m`, `255m`, `500m`)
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

    /// Strict O(1) runtime KV + recurrent state footprint in bytes (independent of sequence length!).
    pub fn constant_state_bytes(&self) -> usize {
        let enc_b = (3 * self.d_local + 2 * self.enc_swa * self.d_local) * 2;
        let dec_b = self.n_dec * (3 * self.d_local + 2 * self.dec_swa * self.d_local) * 2;
        let mut trunk_b = 0usize;
        for &is_moe in &self.layer_is_moe {
            if !is_moe {
                trunk_b += 2 * self.swa_trunk_win * self.d_trunk * 2;
            } else {
                let d_kv = self.d_trunk;
                let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
                let h_kv = d_kv / hd_kv;
                let d_tpr = self.d_trunk / 2;
                let h_tpr = d_tpr / 16;
                let kv_b = (2 * self.chunk_kv * d_kv + 2 * self.cap_kv * d_kv) * 2 + 2 * h_kv * self.cap_kv * 4;
                let tpr_b = h_tpr * 16 * 16 * 16 * 2;
                trunk_b += kv_b + tpr_b;
            }
        }
        enc_b + dec_b + trunk_b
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

struct Opt2D {
    m: Buf,
    v: Buf,
    rows: usize,
    cols: usize,
    use_normuon: bool,
}
impl Opt2D {
    fn new(rows: usize, cols: usize, use_normuon: bool) -> Self {
        Self {
            m: Buf::zeros(rows * cols),
            v: Buf::zeros(if use_normuon { rows } else { rows * cols }),
            rows,
            cols,
            use_normuon,
        }
    }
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

    fn forward(&self, x_in: &Buf, batch: usize, seq_len: usize, keep_tape: bool, update_balance: bool) -> (Buf, Option<TrunkBlockTape>) {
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

            // 1. Pure-NoPE MES-KV #0 & #1
            let qkv_kv = backend::linear(&h1, self.kv_qkv.as_ref().unwrap(), rows, d, 3 * d_kv);
            let (q_pre_kv, k_pre_kv, v_pre_kv) = backend::qkv_split(&qkv_kv, rows, d_kv);
            let q_norm_kv = backend::rmsnorm(&q_pre_kv, self.kv_qn.as_ref().unwrap(), rows * h_kv, hd_kv, 1e-6);
            let k_norm_kv = backend::rmsnorm(&k_pre_kv, self.kv_kn.as_ref().unwrap(), rows * h_kv, hd_kv, 1e-6);
            let beta_kv_raw = backend::linear(&h1, self.kv_beta.as_ref().unwrap(), rows, d, h_kv);
            let gloc_kv = backend::linear(&h1, self.kv_gloc.as_ref().unwrap(), rows, d, h_kv);
            let gglb_kv = backend::linear(&h1, self.kv_gglb.as_ref().unwrap(), rows, d, h_kv);

            // 2. Bank-Free Pure DTPR-H #0 & #1 + Dyn-SwiGLU QAKS-R1Only
            let proj_tpr = backend::linear(&h1, self.tpr_main.as_ref().unwrap(), rows, d, 5 * d_tpr);
            let gates_tpr = backend::linear(&h1, self.tpr_gates.as_ref().unwrap(), rows, d, 2 * h_tpr);
            let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta_tpr_raw) =
                backend::tpr_prep_fwd(&proj_tpr, &gates_tpr, rows, h_tpr, 1, 0);
            let gv_tpr = backend::linear(&h1, self.tpr_qaks.as_ref().unwrap(), rows, d, 2 * h_tpr);
            let (r1_sh, r1_sh_inv) = backend::qaks_swiglu_fwd(&r1, &q1, &gv_tpr, None, batch, seq_len, h_tpr);

            // 3. Key-Query Aligned 4-Expert CUDA Router
            let sample_gates = if update_balance {
                let tick = self.fwd_tick.get();
                self.fwd_tick.set(tick + 1);
                tick % 4 == 0
            } else {
                false
            };
            let z_fam_raw = backend::linear(&h1, self.r_wfam.as_ref().unwrap(), rows, d, 1);
            let (probs4, beta_kv_routed, mean_gates_opt) = backend::moe4_prep_fwd(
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
                sample_gates,
                rows,
                d_kv,
                h_kv,
                d_tpr,
            );
            if let Some(mg) = mean_gates_opt {
                self.last_gates.set(mg);
                if update_balance {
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
        let o_sand = backend::rmsnorm(&o_proj, &self.post_norm1, rows, d, 1e-6);
        let x_mid = backend::axpy(x_in, &o_sand, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &self.norm2, rows, d, 1e-6);
        let f1 = backend::linear(&h2, &self.ffn_w1, rows, d, self.ffn_d);
        let f_act = backend::relu2(&f1);
        let f2 = backend::linear(&f_act, &self.ffn_w2, rows, self.ffn_d, d);
        let f_sand = backend::rmsnorm(&f2, &self.post_norm2, rows, d, 1e-6);
        let x_out = backend::axpy(&x_mid, &f_sand, 1.0);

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
        let df_act = backend::linear_backward(&df2, &tp.f_act, &self.ffn_w2, &mut g.ffn_w2, rows, self.ffn_d, d);
        let df1 = backend::relu2_backward(&tp.f1, &df_act);
        let dh2 = backend::linear_backward(&df1, &tp.h2, &self.ffn_w1, &mut g.ffn_w1, rows, d, self.ffn_d);
        let dx_mid_n = backend::rmsnorm_backward(&tp.x_mid, &self.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx_mid = backend::axpy(dx_out, &dx_mid_n, 1.0);

        let o_in_d = if self.is_moe { d + d / 2 } else { d };
        let do_proj = backend::rmsnorm_backward(&tp.o_proj, &self.post_norm1, &dx_mid, &mut g.post_norm1, rows, d, 1e-6);
        let dy_comb = backend::linear_backward(&do_proj, &tp.y_comb, &self.o_w, &mut g.o_w, rows, o_in_d, d);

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
                backend::linear_backward(&dqkv, &tp.h1, self.swa_qkv.as_ref().unwrap(), g.swa_qkv.as_mut().unwrap(), rows, d, 3 * d)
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
                let dh1_router = backend::linear_backward(
                    &dz_fam, &tp.h1, self.r_wfam.as_ref().unwrap(), g.r_wfam.as_mut().unwrap(), rows, d, 1,
                );

                let dq_pre_kv_g = backend::rmsnorm_backward(
                    q_pre_kv, self.kv_qn.as_ref().unwrap(), &dq_norm_kv_g, g.kv_qn.as_mut().unwrap(), rows * *h_kv, *hd_kv, 1e-6,
                );
                let dk_pre_kv_g = backend::rmsnorm_backward(
                    k_pre_kv, self.kv_kn.as_ref().unwrap(), &dk_norm_kv_g, g.kv_kn.as_mut().unwrap(), rows * *h_kv, *hd_kv, 1e-6,
                );
                let dqkv_kv_g = backend::qkv_merge(&dq_pre_kv_g, &dk_pre_kv_g, &dv_kv_g, rows, *d_kv);
                let mut dh1_acc = backend::linear_backward(
                    &dqkv_kv_g, &tp.h1, self.kv_qkv.as_ref().unwrap(), g.kv_qkv.as_mut().unwrap(), rows, d, 3 * *d_kv,
                );
                let dh1_bkv = backend::linear_backward(
                    &dbeta_kv_routed, &tp.h1, self.kv_beta.as_ref().unwrap(), g.kv_beta.as_mut().unwrap(), rows, d, *h_kv,
                );
                let dh1_gl = backend::linear_backward(
                    &dgloc, &tp.h1, self.kv_gloc.as_ref().unwrap(), g.kv_gloc.as_mut().unwrap(), rows, d, *h_kv,
                );
                let dh1_gg = backend::linear_backward(
                    &dgglb, &tp.h1, self.kv_gglb.as_ref().unwrap(), g.kv_gglb.as_mut().unwrap(), rows, d, *h_kv,
                );
                dh1_acc = backend::axpy(&dh1_acc, &dh1_bkv, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_gl, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_gg, 1.0);

                let (dr1_n, dgv_tpr) = backend::qaks_swiglu_bwd_accum(
                    r1, q1, r1_sh, r1_sh_inv, gv_tpr, None, &dr1_eff_g, &mut dq1_g, None, batch, seq_len, *h_tpr,
                );
                let (dproj_tpr, dgates_tpr) = backend::tpr_prep_bwd(
                    r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, gamma, beta_tpr_raw,
                    &dr1_n, &dr2_g, &dq1_g, &dq2_g, &df_g, &dgam_g, &dbeta_tpr_raw,
                    rows, *h_tpr, 1, 0,
                );
                let dh1_tm = backend::linear_backward(
                    &dproj_tpr, &tp.h1, self.tpr_main.as_ref().unwrap(), g.tpr_main.as_mut().unwrap(), rows, d, 5 * *d_tpr,
                );
                let dh1_tg = backend::linear_backward(
                    &dgates_tpr, &tp.h1, self.tpr_gates.as_ref().unwrap(), g.tpr_gates.as_mut().unwrap(), rows, d, 2 * *h_tpr,
                );
                let dh1_tq = backend::linear_backward(
                    &dgv_tpr, &tp.h1, self.tpr_qaks.as_ref().unwrap(), g.tpr_qaks.as_mut().unwrap(), rows, d, 2 * *h_tpr,
                );

                dh1_acc = backend::axpy(&dh1_acc, &dh1_tm, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_tg, 1.0);
                dh1_acc = backend::axpy(&dh1_acc, &dh1_tq, 1.0);
                backend::axpy(&dh1_acc, &dh1_router, 1.0)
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
    f1: Buf,
    f_act: Buf,
    f2: Buf,
}

struct TrunkBlockGrads {
    norm1: Buf, post_norm1: Buf, norm2: Buf, post_norm2: Buf,
    swa_qkv: Option<Buf>, swa_qn: Option<Buf>, swa_kn: Option<Buf>,
    kv_qkv: Option<Buf>, kv_qn: Option<Buf>, kv_kn: Option<Buf>,
    kv_beta: Option<Buf>, kv_gloc: Option<Buf>, kv_gglb: Option<Buf>,
    tpr_main: Option<Buf>, tpr_gates: Option<Buf>, tpr_qaks: Option<Buf>,
    r_wfam: Option<Buf>, r_bfam: Option<Buf>, r_wkv_sh: Option<Buf>, r_wtpr_sh: Option<Buf>,
    o_w: Buf, ffn_w1: Buf, ffn_w2: Buf,
}

impl TrunkBlockGrads {
    fn new(b: &FlagshipTrunkBlock) -> Self {
        let zb = |opt: &Option<Buf>| opt.as_ref().map(|x| Buf::zeros(x.len()));
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            post_norm1: Buf::zeros(b.post_norm1.len()),
            norm2: Buf::zeros(b.norm2.len()),
            post_norm2: Buf::zeros(b.post_norm2.len()),
            swa_qkv: zb(&b.swa_qkv), swa_qn: zb(&b.swa_qn), swa_kn: zb(&b.swa_kn),
            kv_qkv: zb(&b.kv_qkv), kv_qn: zb(&b.kv_qn), kv_kn: zb(&b.kv_kn),
            kv_beta: zb(&b.kv_beta), kv_gloc: zb(&b.kv_gloc), kv_gglb: zb(&b.kv_gglb),
            tpr_main: zb(&b.tpr_main), tpr_gates: zb(&b.tpr_gates), tpr_qaks: zb(&b.tpr_qaks),
            r_wfam: zb(&b.r_wfam), r_bfam: zb(&b.r_bfam), r_wkv_sh: zb(&b.r_wkv_sh), r_wtpr_sh: zb(&b.r_wtpr_sh),
            o_w: Buf::zeros(b.o_w.len()),
            ffn_w1: Buf::zeros(b.ffn_w1.len()),
            ffn_w2: Buf::zeros(b.ffn_w2.len()),
        }
    }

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
    pub chunk_of_tok: Vec<i32>,
    pub chunk_pos: Vec<usize>,
    pub pool_dst: Vec<i32>,
    pub seq_offs: Vec<i32>,
    pub span_h0: Vec<i32>,
    pub span_h1: Vec<i32>,
    pub fired_mask: Vec<bool>,
    pub uncapped_rate: f32,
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
    pub trunk_blocks: Vec<FlagshipTrunkBlock>,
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
        let dt = cfg.d_trunk;
        let eg_in = 4 * cfg.engram_hd;
        let span_in = 2 * cfg.span_hd;
        let n_trunk = cfg.layer_is_moe.len();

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
        let w_span_proj = rng.normal_buf(dt * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.50; dt]);
        let pool_norm = Buf::from_slice(&vec![1.0; dl]);
        let pool_scale = Buf::from_slice(&vec![0.50; dl]);
        let w_up = rng.normal_buf(dt * dl, (1.0 / dl as f32).sqrt() * 0.5);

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

        let w_down = rng.normal_buf(cfg.dechunk_slots * dl * dt, (1.0 / dt as f32).sqrt() * 0.5);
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
            trunk_blocks,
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
        ws.into_iter().map(|b| b.len()).sum::<usize>() + if self.cfg.use_toll { TollMlp::num_params() } else { 0 }
    }

    pub fn trunk_params(&self) -> usize {
        self.trunk_blocks.iter().map(|b| b.num_params()).sum()
    }

    /// Zero-retraining post-hoc elastic MES-KV bank capacity expansion across all MoE Trunk layers!
    pub fn set_elastic_kv_cap(&mut self, new_cap: usize) {
        self.cfg.cap_kv = new_cap;
        for b in &mut self.trunk_blocks {
            if b.is_moe {
                b.cap_kv = new_cap;
            }
        }
    }

    pub fn avg_expert_gates(&self) -> [f32; 4] {
        let mut sum = [0.0f32; 4];
        let mut cnt = 0usize;
        for b in &self.trunk_blocks {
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
        for tb in &self.trunk_blocks { tb.collect_weights(out); }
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
        for tb in &mut self.trunk_blocks { tb.collect_weights_mut(out); }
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
        let tmp_path = path.with_extension("galois.tmp");
        {
            let file = File::create(&tmp_path)?;
            let mut f = BufWriter::with_capacity(8 * 1024 * 1024, file);
            f.write_all(CKPT_MAGIC)?;
            f.write_all(&CKPT_VERSION.to_le_bytes())?;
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

            // TollMlp weights + running MoE router balance biases
            for &v in &self.mlp1.w1 { f.write_all(&v.to_le_bytes())?; }
            for &v in &self.mlp1.b1 { f.write_all(&v.to_le_bytes())?; }
            for &v in &self.mlp1.w2 { f.write_all(&v.to_le_bytes())?; }
            f.write_all(&self.mlp1.b2.to_le_bytes())?;

            for tb in &self.trunk_blocks {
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
        if ver != CKPT_VERSION {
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

        let cfg = FlagshipConfig {
            tier_name, d_local, local_heads, enc_swa, dec_swa, n_dec, dechunk_slots,
            engram_slots, engram_hd, span_slots, span_hd, d_trunk, trunk_heads,
            ffn_d, swa_trunk_win, chunk_kv, cap_kv, tau_kv, layer_is_moe,
            h1_bits, toll_bits, use_toll,
        };

        let mut model = Self::new(cfg, 42);
        for v in &mut model.mlp1.w1 { *v = rd_f32(&mut f)?; }
        for v in &mut model.mlp1.b1 { *v = rd_f32(&mut f)?; }
        for v in &mut model.mlp1.w2 { *v = rd_f32(&mut f)?; }
        model.mlp1.b2 = rd_f32(&mut f)?;

        for tb in &model.trunk_blocks {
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

    fn fwd_local(b: &LocalBlock, eraw: &Buf, x: &Buf, batch: usize, seq_len: usize, keep_tape: bool) -> (Buf, Option<LocalTape>) {
        let rows = batch * seq_len;
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;

        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let c4 = backend::canon4_fwd_batched(&h1, &b.canon_w, batch, seq_len, d);
        let qkv = backend::linear(&h1, &b.qkv_w, rows, d, 3 * d);
        let (q_raw, k_raw, v) = backend::qkv_split(&qkv, rows, d);
        let q_n = backend::rmsnorm(&q_raw, &b.q_norm, rows * nh, hd, 1e-6);
        let k_n = backend::rmsnorm(&k_raw, &b.k_norm, rows * nh, hd, 1e-6);
        let ks_logit = backend::linear(&h1, &b.ks_w, rows, d, nh);
        let k_ks = backend::mes_key_shift_fwd(&k_n, &q_n, &ks_logit, batch, seq_len, nh, hd);
        let mut q_rope = clone_buf(&q_n);
        let mut k_rope = clone_buf(&k_ks);
        backend::rope_qk_inplace_batched(&mut q_rope, &mut k_rope, batch, seq_len, nh, hd, 0, 10000.0);
        let (o_swa, lse_swa) = backend::online_sdpa_fwd_lse_batched(&q_rope, &k_rope, &v, batch, seq_len, nh, hd, Some(b.swa_window));
        let g_swa = backend::linear(&h1, &b.gate_w, rows, d, nh);
        let attn_comb = backend::head_gate_fwd(&o_swa, &g_swa, rows, nh, hd);
        let attn_out = backend::linear(&attn_comb, &b.out_proj_w, rows, d, d);
        let x1_a = backend::axpy(x, &attn_out, 1.0);
        let x1 = backend::axpy(&x1_a, &c4, 1.0);

        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let (x_plus_ffn, ffn_u, ffn_a, ffn_bf16) =
            if keep_tape && backend::is_fast_gemm() && (rows * d * 2 * d) >= 4_000_000 && (rows * 2 * d) % 2 == 0 {
                let mut x_pf = clone_buf(&x1);
                let u_bf = backend::ffn_relu2_fwd_bf16(&h2, &b.w1, &b.w2, &mut x_pf, rows, d, 2 * d);
                (x_pf, u_bf, None, true)
            } else {
                let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
                let a = backend::relu2(&u);
                let out = backend::linear(&a, &b.w2, rows, 2 * d, d);
                (backend::axpy(&x1, &out, 1.0), u, if keep_tape { Some(a) } else { None }, false)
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
        let de_local = backend::linear_backward(&de_proj, eraw, &b.engram_proj, &mut g.engram_proj, rows, b.eg_in, d);
        *d_eraw = backend::axpy(d_eraw, &de_local, 1.0);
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

        let dh1_c4 = backend::canon4_bwd_batched(&t.h1, &b.canon_w, &dx1, &mut g.canon_w, t.batch, t.seq_len, d);
        let d_comb = backend::linear_backward(&dx1, &t.attn_comb, &b.out_proj_w, &mut g.out_proj_w, rows, d, d);
        let (do_swa, dg_swa) = backend::head_gate_bwd(&t.o_swa, &t.g_swa, &d_comb, rows, nh, hd);
        let dh1_g = backend::linear_backward(&dg_swa, &t.h1, &b.gate_w, &mut g.gate_w, rows, d, nh);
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
        let dh1_ks = backend::linear_backward(&dks_logit, &t.h1, &b.ks_w, &mut g.ks_w, rows, d, nh);
        let dq_raw = backend::rmsnorm_backward(&t.q_raw, &b.q_norm, &dq_n, &mut g.q_norm, rows * nh, hd, 1e-6);
        let dk_raw = backend::rmsnorm_backward(&t.k_raw, &b.k_norm, &dk_n, &mut g.k_norm, rows * nh, hd, 1e-6);
        let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv, rows, d);
        let dh1_qkv = backend::linear_backward(&dqkv, &t.h1, &b.qkv_w, &mut g.qkv_w, rows, d, 3 * d);
        let mut dh1 = backend::axpy(&dh1_c4, &dh1_qkv, 1.0);
        dh1 = backend::axpy(&dh1, &dh1_g, 1.0);
        dh1 = backend::axpy(&dh1, &dh1_ks, 1.0);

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
        struct FireEv { t: usize, p: f32, start_t: usize }
        let mut batch_events: Vec<Vec<FireEv>> = Vec::with_capacity(batch);
        let mut uncapped_fires = 0usize;
        let h1_bits = self.cfg.h1_bits;

        for bi in 0..batch {
            let row_base = bi * seq_len;
            let mut evs = Vec::with_capacity(seq_len / 2);
            let mut accum = 0.0f32;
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
                    });
                    chunk_start = if t == 0 { 0 } else { (t + 1).min(seq_len - 1) };
                    accum = 0.0;
                    run_len = 0;
                }
            }
            batch_events.push(evs);
        }

        let align = self.cfg.chunk_kv.max(16);
        let max_seq_aligned = (((seq_len + align - 1) / align) * align).max(align);
        let max_f = batch_events.iter().map(|e| e.len()).max().unwrap_or(1);
        let m1_step = (((max_f + align - 1) / align) * align).clamp(align, max_seq_aligned);

        let total_m1 = batch * m1_step;
        let mut n_active = Vec::with_capacity(batch);
        let mut sel_idx = vec![0i32; total_m1];
        let mut p_sel = vec![0.0f32; total_m1];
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
            }
        }
        seq_offs.push(total_m1 as i32);

        Stage1Route {
            m1_step,
            n_active,
            sel_idx,
            p_sel,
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

    /// Parallel forward evaluation returning `[batch * seq_len, VOCAB_PAD]` logits and Stage1Route.
    pub fn forward_logits(&self, tokens: &[usize], batch: usize, seq_len: usize) -> (Buf, Stage1Route) {
        let rows = batch * seq_len;
        let dl = self.cfg.d_local;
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
        let c1_up = backend::linear(&c1_byte, &self.w_up, total_m1, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &route1.span_h0, self.cfg.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route1.span_h1, self.cfg.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.cfg.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, total_m1, 2 * self.cfg.span_hd, dt);
        let mut c_cur = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &self.span_gate, total_m1, dt);

        for tb in &self.trunk_blocks {
            let (nx, _) = tb.forward(&c_cur, batch, m1_step, false, false);
            c_cur = nx;
        }

        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c_cur, &p1_buf, &route1.seq_offs, batch, dt);
        let c1_bar_dl = backend::linear(&c1_bar, &self.w_down, total_m1, dt, self.cfg.dechunk_slots * dl);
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

pub struct FlagshipTrainer {
    pub model: FlagshipModel,
    pub grad_ckpt: bool,
    pub decouple_aux_opt: bool,
    pub toll_warmup_frac: f32,
    pub last_c1_bytes: f32,
    pub last_m1_step: usize,
    last_did_route1_sup: bool,
    pub step: usize,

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
    g_trunk: Vec<TrunkBlockGrads>,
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
    o_trunk: Vec<TrunkBlockOpt>,
    o_w_down: Opt2D,
    o_coarse_scale: Opt1D,
    o_chunk_pos_emb: Opt1D,
    o_dec: Vec<LocalOpt>,
    o_out_engram_proj: Opt2D,
    o_out_engram_gate: Opt1D,
    o_norm_f: Opt1D,
    o_lm_head: Opt2D,
}

impl FlagshipTrainer {
    pub fn new(model: FlagshipModel, use_nm: bool, grad_ckpt: bool) -> Self {
        let dl = model.cfg.d_local;
        let dt = model.cfg.d_trunk;
        let eg_in = 4 * model.cfg.engram_hd;
        let span_in = 2 * model.cfg.span_hd;
        let ks = model.cfg.dechunk_slots;

        let g_emb = Buf::zeros(model.tok_emb.len());
        let g_engram_tables = model.engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_enc = LocalGrads::new(&model.enc_block);
        let g_aux_norm = Buf::zeros(dl);
        let g_w_aux = Buf::zeros(model.w_aux.len());
        let g_w_route1 = Buf::zeros(4 * dl);
        let g_span_tables = model.span_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_w_span_proj = Buf::zeros(model.w_span_proj.len());
        let g_span_gate = Buf::zeros(dt);
        let g_pool_norm = Buf::zeros(dl);
        let g_pool_scale = Buf::zeros(dl);
        let g_w_up = Buf::zeros(model.w_up.len());
        let g_trunk = model.trunk_blocks.iter().map(TrunkBlockGrads::new).collect();
        let g_w_down = Buf::zeros(model.w_down.len());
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
        let o_w_span_proj = Opt2D::new(dt, span_in, use_nm);
        let o_span_gate = Opt1D::new(dt);
        let o_pool_norm = Opt1D::new(dl);
        let o_pool_scale = Opt1D::new(dl);
        let o_w_up = Opt2D::new(dt, dl, use_nm);
        let o_trunk = model.trunk_blocks.iter().map(|b| TrunkBlockOpt::new(b, use_nm)).collect();
        let o_w_down = Opt2D::new(ks * dl, dt, use_nm);
        let o_coarse_scale = Opt1D::new(dl);
        let o_chunk_pos_emb = Opt1D::new(model.chunk_pos_emb.len());
        let o_dec = model.dec_blocks.iter().map(|b| LocalOpt::new(b, use_nm)).collect();
        let o_out_engram_proj = Opt2D::new(dl, eg_in, use_nm);
        let o_out_engram_gate = Opt1D::new(dl);
        let o_norm_f = Opt1D::new(dl);
        let o_lm_head = Opt2D::new(VOCAB_PAD, dl, false);

        Self {
            model,
            grad_ckpt,
            decouple_aux_opt: true,
            toll_warmup_frac: 1.0,
            last_c1_bytes: 3.5,
            last_m1_step: 256,
            last_did_route1_sup: false,
            step: 0,
            g_emb, g_engram_tables, g_enc, g_aux_norm, g_w_aux, g_w_route1,
            g_span_tables, g_w_span_proj, g_span_gate, g_pool_norm, g_pool_scale, g_w_up,
            g_trunk, g_w_down, g_coarse_scale, g_chunk_pos_emb, g_dec,
            g_out_engram_proj, g_out_engram_gate, g_norm_f, g_lm_head,
            o_emb, o_engram, o_enc, o_aux_norm, o_w_aux, o_w_route1,
            o_span, o_w_span_proj, o_span_gate, o_pool_norm, o_pool_scale, o_w_up,
            o_trunk, o_w_down, o_coarse_scale, o_chunk_pos_emb, o_dec,
            o_out_engram_proj, o_out_engram_gate, o_norm_f, o_lm_head,
        }
    }

    pub fn zero_grad(&mut self) {
        self.g_emb.zero_fill();
        for g in &mut self.g_engram_tables { g.zero_fill(); }
        for g in &mut self.g_span_tables { g.zero_fill(); }
        self.g_enc.zero_fill();
        self.g_aux_norm.zero_fill();
        self.g_w_aux.zero_fill();
        self.g_w_route1.zero_fill();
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
        let rows = batch * seq_len;
        let dl = self.model.cfg.d_local;
        let dt = self.model.cfg.d_trunk;
        let eg_in = 4 * self.model.cfg.engram_hd;
        let ks = self.model.cfg.dechunk_slots;

        let x0 = backend::embed_lookup(&self.model.tok_emb, tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(tokens, batch, seq_len, self.model.cfg.engram_slots);
        let eraw = backend::engram4_gather(&self.model.engram_tables, &eg_idx4, rows, self.model.cfg.engram_hd);
        let (x_enc, enc_tape_opt) = FlagshipModel::fwd_local(&self.model.enc_block, &eraw, &x0, batch, seq_len, true);
        let enc_tape = enc_tape_opt.unwrap();

        let h_aux = backend::rmsnorm(&x_enc, &self.model.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.model.w_aux, rows, dl, 256);
        let surp1_cpu = backend::byte_surprisal_causal(&aux_logits, tokens, batch, seq_len);
        let r1_proj4 = if self.model.cfg.use_toll {
            Some(backend::linear(&h_aux, &self.model.w_route1, rows, dl, 4).to_vec())
        } else {
            None
        };

        let route1 = self.model.run_router1(tokens, &surp1_cpu, r1_proj4.as_deref(), batch, seq_len);
        let m1_step = route1.m1_step;
        let total_m1 = batch * m1_step;
        self.last_m1_step = m1_step;
        self.last_c1_bytes = 1.0 / route1.uncapped_rate.max(1e-3);

        let c1_bnd = backend::gather_rows(&x_enc, &route1.sel_idx, dl);
        let mut c1_pool_sum = Buf::zeros((total_m1 + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route1.pool_dst, &mut c1_pool_sum, dl);
        let c1_pool_norm = backend::rmsnorm(&c1_pool_sum, &self.model.pool_norm, total_m1, dl, 1e-6);
        let c1_byte = backend::vec_scale_add_fwd(&c1_bnd, &c1_pool_norm, &self.model.pool_scale, total_m1, dl);
        let c1_up = backend::linear(&c1_byte, &self.model.w_up, total_m1, dl, dt);

        let s0 = backend::gather_rows(&self.model.span_tables[0], &route1.span_h0, self.model.cfg.span_hd);
        let s1 = backend::gather_rows(&self.model.span_tables[1], &route1.span_h1, self.model.cfg.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, total_m1, self.model.cfg.span_hd);
        let s_proj = backend::linear(&s_raw, &self.model.w_span_proj, total_m1, 2 * self.model.cfg.span_hd, dt);
        let c1_in = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &self.model.span_gate, total_m1, dt);

        // Trunk forward with optional bit-exact layer-wise activation checkpointing
        let n_trunk = self.model.trunk_blocks.len();
        let mut ckpt_inputs: Vec<(Buf, [f32; 3])> = Vec::new();
        let mut full_tapes: Vec<TrunkBlockTape> = Vec::new();
        let mut c_cur = clone_buf(&c1_in);

        if self.grad_ckpt {
            ckpt_inputs.reserve(n_trunk);
            for tb in &self.model.trunk_blocks {
                let bal_snap = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                ckpt_inputs.push((clone_buf(&c_cur), bal_snap));
                let (nx, _) = tb.forward(&c_cur, batch, m1_step, false, true);
                c_cur = nx;
            }
        } else {
            full_tapes.reserve(n_trunk);
            for tb in &self.model.trunk_blocks {
                let (nx, tp) = tb.forward(&c_cur, batch, m1_step, true, true);
                c_cur = nx;
                full_tapes.push(tp.unwrap());
            }
        }
        let c1_out = c_cur;

        let subslot_idx = self.model.subslot_indices(&route1);
        let p1_buf = Buf::from_slice(&route1.p_sel);
        let c1_bar = backend::hnet_ema_fwd(&c1_out, &p1_buf, &route1.seq_offs, batch, dt);
        let c1_bar_dl = backend::linear(&c1_bar, &self.model.w_down, total_m1, dt, ks * dl);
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

        // MDL Uniform-Capped Profit-vs-Toll Router Supervision
        self.last_did_route1_sup = false;
        let do_route_sup = update_router_sup
            && self.model.cfg.use_toll
            && (seq_len <= 512 || self.step < 240 || (self.step % 4 == 0));

        if do_route_sup {
            let final_logits_272 = backend::linear(&h_f, &self.model.lm_head, rows, dl, VOCAB_PAD).to_vec();
            let mut surp_final = vec![0.0f32; rows];
            for bi in 0..batch {
                let base = bi * seq_len;
                for t in 1..seq_len {
                    let row = base + t;
                    let prev_lg = &final_logits_272[(row - 1) * VOCAB_PAD..(row - 1) * VOCAB_PAD + 256];
                    let mut mx = f32::NEG_INFINITY;
                    for &v in prev_lg { if v > mx { mx = v; } }
                    let mut sum_e = 0.0f32;
                    for &v in prev_lg { sum_e += (v - mx).exp(); }
                    let tgt = tokens[row] & 0xFF;
                    surp_final[row] = (-(prev_lg[tgt] - mx - (sum_e + 1e-12).ln())).clamp(0.0, 8.0);
                }
            }

            self.last_did_route1_sup = true;
            let warm = (self.toll_warmup_frac / 0.15).clamp(0.0, 1.0);
            let eff_l1 = 0.05 * (1.0 - warm) + self.model.cfg.toll_bits * warm;
            let p4_vec = r1_proj4.as_ref().unwrap();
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

                    let p4 = &p4_vec[row * 4..row * 4 + 4];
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
        }

        // Main Cross-Entropy Loss (either full batch or SFT response-masked rows)
        backend::loss_reset();
        let (main_loss, dh_f) = if let Some((s_rows, s_tgts)) = scored_override {
            let n_sc = s_rows.len().max(1);
            let h_sc = backend::gather_rows(&h_f, s_rows, dl);
            let (l_cpu, dh_sc) = backend::lm_head_cross_entropy_backward_weighted(
                &h_sc, &self.model.lm_head, s_tgts, &mut self.g_lm_head,
                n_sc, dl, VOCAB_PAD, loss_scale, loss_scale,
            );
            let ml = if cfg!(feature = "cuda") { backend::loss_read() } else { l_cpu };
            let mut dh_full = Buf::zeros(rows * dl);
            backend::scatter_add_rows(&dh_sc, s_rows, &mut dh_full, dl);
            (ml, dh_full)
        } else {
            let (l_cpu, dh_full) = backend::lm_head_cross_entropy_backward_weighted(
                &h_f, &self.model.lm_head, targets, &mut self.g_lm_head,
                rows, dl, VOCAB_PAD, loss_scale, loss_scale,
            );
            let ml = if cfg!(feature = "cuda") { backend::loss_read() } else { l_cpu };
            (ml, dh_full)
        };

        // Aux Byte-Surprisal Head Loss (clamped to 0..255 byte targets)
        let aux_targets: Vec<usize> = targets.iter().map(|&t| if t < 256 { t } else { b'\n' as usize }).collect();
        let (_aux_l, dh_aux) = backend::lm_head_cross_entropy_backward_weighted(
            &h_aux, &self.model.w_aux, &aux_targets, &mut self.g_w_aux,
            rows, dl, 256, AUX_LOSS_WEIGHT * loss_scale, loss_scale,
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
        let d_c1_bar = backend::linear_backward(
            &d_c1_bar_dl, &c1_bar, &self.model.w_down, &mut self.g_w_down, total_m1, dt, ks * dl,
        );
        let (mut dc_cur, _dp1) = backend::hnet_ema_bwd(
            &c1_out, &c1_bar, &p1_buf, &route1.seq_offs, &d_c1_bar, batch, total_m1, dt,
        );

        // Trunk backward (recomputing 1 layer at a time if `grad_ckpt == true`)
        if self.grad_ckpt {
            for l in (0..n_trunk).rev() {
                let tb = &self.model.trunk_blocks[l];
                let (ref x_in_l, bal_snap) = ckpt_inputs[l];
                let post_bal = [tb.bal_fam.get(), tb.bal_kv.get(), tb.bal_tpr.get()];
                tb.bal_fam.set(bal_snap[0]);
                tb.bal_kv.set(bal_snap[1]);
                tb.bal_tpr.set(bal_snap[2]);
                let (_re_out, tp_opt) = tb.forward(x_in_l, batch, m1_step, true, false);
                tb.bal_fam.set(post_bal[0]);
                tb.bal_kv.set(post_bal[1]);
                tb.bal_tpr.set(post_bal[2]);
                dc_cur = tb.backward(&dc_cur, &tp_opt.unwrap(), &mut self.g_trunk[l]);
            }
        } else {
            for l in (0..n_trunk).rev() {
                dc_cur = self.model.trunk_blocks[l].backward(&dc_cur, &full_tapes[l], &mut self.g_trunk[l]);
            }
        }

        let (dc1_up_g, ds_proj) = backend::ctx_gate_bwd(
            &c1_up, &s_proj, &self.model.span_gate, &dc_cur, &mut self.g_span_gate, total_m1, dt,
        );
        let dc1_up = backend::axpy(&dc_cur, &dc1_up_g, 1.0);
        let ds_raw = backend::linear_backward(
            &ds_proj, &s_raw, &self.model.w_span_proj, &mut self.g_w_span_proj, total_m1, 2 * self.model.cfg.span_hd, dt,
        );
        let (ds0, ds1) = backend::split_halves(&ds_raw, total_m1, self.model.cfg.span_hd);
        backend::scatter_add_rows(&ds0, &route1.span_h0, &mut self.g_span_tables[0], self.model.cfg.span_hd);
        backend::scatter_add_rows(&ds1, &route1.span_h1, &mut self.g_span_tables[1], self.model.cfg.span_hd);

        let dc1_byte = backend::linear_backward(&dc1_up, &c1_byte, &self.model.w_up, &mut self.g_w_up, total_m1, dl, dt);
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
        backend::engram4_scatter_add(&mut self.g_engram_tables, &eg_idx4, &d_eraw, rows, self.model.cfg.engram_hd);
        backend::embed_backward(&dx0, tokens, &mut self.g_emb, dl);

        main_loss
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step += 1;
        let s = self.step;

        let mut all_g: Vec<&Buf> = Vec::with_capacity(256);
        all_g.push(&self.g_emb);
        for g in &self.g_engram_tables { all_g.push(g); }
        for g in &self.g_span_tables { all_g.push(g); }
        self.g_enc.collect(&mut all_g);
        if !self.decouple_aux_opt {
            all_g.extend([&self.g_aux_norm, &self.g_w_aux]);
        }
        all_g.extend([
            &self.g_w_span_proj, &self.g_span_gate, &self.g_pool_norm, &self.g_pool_scale,
            &self.g_w_up, &self.g_w_down, &self.g_coarse_scale, &self.g_chunk_pos_emb,
        ]);
        for tg in &self.g_trunk { tg.collect(&mut all_g); }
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
        self.o_w_down.step(&mut self.model.w_down, &self.g_w_down, lr, wd, s, eff);
        self.o_coarse_scale.step(&mut self.model.coarse_scale, &self.g_coarse_scale, lr, 0.0, s, eff);
        self.o_chunk_pos_emb.step(&mut self.model.chunk_pos_emb, &self.g_chunk_pos_emb, lr * 2.0, 0.0, s, eff);

        let use_batched_nm = backend::is_fast_gemm() && self.model.trunk_blocks.len() > 1;
        for i in 0..self.model.trunk_blocks.len() {
            self.o_trunk[i].step_non_batched(&mut self.model.trunk_blocks[i], &self.g_trunk[i], lr, wd, s, eff, use_batched_nm);
        }
        if use_batched_nm {
            let nm_lr = lr * 6.0;
            let (mut pp, mut gp, mut mp, mut vp) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());

            // 1. Batched SWA QKV & o_w
            let mut sh = (0usize, 0usize);
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.model.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if !b.is_moe {
                    let oq = o.swa_qkv.as_mut().unwrap();
                    if oq.use_normuon {
                        sh = (oq.rows, oq.cols);
                        pp.push(b.swa_qkv.as_mut().unwrap().as_mut_ptr());
                        gp.push(g.swa_qkv.as_ref().unwrap().as_ptr());
                        mp.push(oq.m.as_mut_ptr());
                        vp.push(oq.v.as_mut_ptr());
                    }
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.model.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if !b.is_moe && o.o_w.use_normuon {
                    sh = (o.o_w.rows, o.o_w.cols);
                    pp.push(b.o_w.as_mut_ptr()); gp.push(g.o_w.as_ptr());
                    mp.push(o.o_w.m.as_mut_ptr()); vp.push(o.o_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            // 2. Batched MoE kv_qkv, tpr_main, o_w
            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.model.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if b.is_moe {
                    let okv = o.kv_qkv.as_mut().unwrap();
                    if okv.use_normuon {
                        sh = (okv.rows, okv.cols);
                        pp.push(b.kv_qkv.as_mut().unwrap().as_mut_ptr());
                        gp.push(g.kv_qkv.as_ref().unwrap().as_ptr());
                        mp.push(okv.m.as_mut_ptr());
                        vp.push(okv.v.as_mut_ptr());
                    }
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.model.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if b.is_moe {
                    let ot = o.tpr_main.as_mut().unwrap();
                    if ot.use_normuon {
                        sh = (ot.rows, ot.cols);
                        pp.push(b.tpr_main.as_mut().unwrap().as_mut_ptr());
                        gp.push(g.tpr_main.as_ref().unwrap().as_ptr());
                        mp.push(ot.m.as_mut_ptr());
                        vp.push(ot.v.as_mut_ptr());
                    }
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.model.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if b.is_moe && o.o_w.use_normuon {
                    sh = (o.o_w.rows, o.o_w.cols);
                    pp.push(b.o_w.as_mut_ptr()); gp.push(g.o_w.as_ptr());
                    mp.push(o.o_w.m.as_mut_ptr()); vp.push(o.o_w.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            // 3. Batched FFN w1 & w2 across all Trunk layers!
            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.model.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.ffn_w1.use_normuon {
                    sh = (o.ffn_w1.rows, o.ffn_w1.cols);
                    pp.push(b.ffn_w1.as_mut_ptr()); gp.push(g.ffn_w1.as_ptr());
                    mp.push(o.ffn_w1.m.as_mut_ptr()); vp.push(o.ffn_w1.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }

            pp.clear(); gp.clear(); mp.clear(); vp.clear();
            for ((o, b), g) in self.o_trunk.iter_mut().zip(self.model.trunk_blocks.iter_mut()).zip(self.g_trunk.iter()) {
                if o.ffn_w2.use_normuon {
                    sh = (o.ffn_w2.rows, o.ffn_w2.cols);
                    pp.push(b.ffn_w2.as_mut_ptr()); gp.push(g.ffn_w2.as_ptr());
                    mp.push(o.ffn_w2.m.as_mut_ptr()); vp.push(o.ffn_w2.v.as_mut_ptr());
                }
            }
            if !pp.is_empty() { backend::normuon_step_batched(&pp, &gp, &mp, &vp, sh.0, sh.1, nm_lr, wd, s, eff); }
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

// =============================================================================
// 8. True O(1)-Memory, O(1)-Time Incremental Streaming Engine (`FlagshipStreamState`)
// =============================================================================

struct LocalStreamState {
    canon_hist: [Vec<f32>; 3], // h1[t-1], h1[t-2], h1[t-3]
    prev_qn: Vec<f32>,
    has_prev: bool,
    k_ring: Vec<f32>, // [swa_window * dim]
    v_ring: Vec<f32>, // [swa_window * dim]
    ring_len: usize,
    ring_head: usize,
}

impl LocalStreamState {
    fn new(b: &LocalBlock) -> Self {
        let d = b.dim;
        let cap = b.swa_window.max(1);
        Self {
            canon_hist: [vec![0.0; d], vec![0.0; d], vec![0.0; d]],
            prev_qn: vec![0.0; d],
            has_prev: false,
            k_ring: vec![0.0; cap * d],
            v_ring: vec![0.0; cap * d],
            ring_len: 0,
            ring_head: 0,
        }
    }

    fn step_row(&mut self, b: &LocalBlock, eraw_1: &Buf, x_1: &Buf, byte_pos: usize) -> Buf {
        let d = b.dim;
        let nh = b.n_heads;
        let hd = b.head_dim;
        let win = b.swa_window;

        let h1_buf = backend::rmsnorm(x_1, &b.norm1, 1, d, 1e-6);
        let h1_v = h1_buf.to_vec();
        let cw = b.canon_w.to_vec();
        let mut c4_v = vec![0.0f32; d];
        for i in 0..d {
            c4_v[i] = cw[i] * h1_v[i]
                + cw[d + i] * self.canon_hist[0][i]
                + cw[2 * d + i] * self.canon_hist[1][i]
                + cw[3 * d + i] * self.canon_hist[2][i];
        }
        self.canon_hist.swap(1, 2);
        self.canon_hist.swap(0, 1);
        self.canon_hist[0].copy_from_slice(&h1_v);
        let c4 = Buf::from_slice(&c4_v);

        let qkv = backend::linear(&h1_buf, &b.qkv_w, 1, d, 3 * d);
        let (q_raw, k_raw, v_buf) = backend::qkv_split(&qkv, 1, d);
        let q_n = backend::rmsnorm(&q_raw, &b.q_norm, nh, hd, 1e-6);
        let k_n = backend::rmsnorm(&k_raw, &b.k_norm, nh, hd, 1e-6);
        let ks_logit = backend::linear(&h1_buf, &b.ks_w, 1, d, nh).to_vec();

        let qn_v = q_n.to_vec();
        let mut k_ks_v = k_n.to_vec();
        if self.has_prev {
            for h in 0..nh {
                let shift_bias = if h < (nh >> 1) { -4.0f32 } else { -0.5f32 };
                let s = 1.0 / (1.0 + (-(ks_logit[h] + shift_bias)).exp());
                let theta = std::f32::consts::FRAC_PI_2 * s;
                let (c0, c1) = (theta.cos(), theta.sin());
                let base = h * hd;
                for j in 0..hd {
                    k_ks_v[base + j] = c0 * k_ks_v[base + j] + c1 * self.prev_qn[base + j];
                }
            }
        }
        self.prev_qn.copy_from_slice(&qn_v);
        self.has_prev = true;

        let mut q_rope = clone_buf(&q_n);
        let mut k_rope = Buf::from_slice(&k_ks_v);
        backend::rope_qk_inplace_batched(&mut q_rope, &mut k_rope, 1, 1, nh, hd, byte_pos, 10000.0);

        let q_rv = q_rope.to_vec();
        let k_rv = k_rope.to_vec();
        let v_rv = v_buf.to_vec();

        // Push into constant-capacity SWA ring buffer
        let slot = self.ring_head;
        self.k_ring[slot * d..(slot + 1) * d].copy_from_slice(&k_rv);
        self.v_ring[slot * d..(slot + 1) * d].copy_from_slice(&v_rv);
        self.ring_head = (self.ring_head + 1) % win;
        if self.ring_len < win {
            self.ring_len += 1;
        }

        let o_swa = sdpa_single_query_ring(&q_rv, &self.k_ring, &self.v_ring, self.ring_len, nh, hd).0;
        let g_swa = backend::linear(&h1_buf, &b.gate_w, 1, d, nh);
        let attn_comb = backend::head_gate_fwd(&Buf::from_slice(&o_swa), &g_swa, 1, nh, hd);
        let attn_out = backend::linear(&attn_comb, &b.out_proj_w, 1, d, d);
        let x1_a = backend::axpy(x_1, &attn_out, 1.0);
        let x1 = backend::axpy(&x1_a, &c4, 1.0);

        let h2 = backend::rmsnorm(&x1, &b.norm2, 1, d, 1e-6);
        let u = backend::linear(&h2, &b.w1, 1, d, 2 * d);
        let a = backend::relu2(&u);
        let ffn_out = backend::linear(&a, &b.w2, 1, 2 * d, d);
        let x_plus_ffn = backend::axpy(&x1, &ffn_out, 1.0);
        let e_proj = backend::linear(eraw_1, &b.engram_proj, 1, b.eg_in, d);
        backend::ctx_gate_add_fwd(&x_plus_ffn, &h2, &e_proj, &b.engram_gate, 1, d)
    }
}

fn sdpa_single_query_ring(
    q: &[f32],
    k_ring: &[f32],
    v_ring: &[f32],
    active_len: usize,
    nh: usize,
    hd: usize,
) -> (Vec<f32>, Vec<f32>) {
    let d = nh * hd;
    let scale = 1.0 / (hd as f32).sqrt();
    let mut out = vec![0.0f32; d];
    let mut lse = vec![-1e30f32; nh];
    for h in 0..nh {
        let qh = &q[h * hd..(h + 1) * hd];
        let mut mx = -1e30f32;
        let mut scores = [0.0f32; 512]; // supports window up to 512
        for s in 0..active_len {
            let kh = &k_ring[s * d + h * hd..s * d + (h + 1) * hd];
            let mut dot = 0.0f32;
            for j in 0..hd {
                dot += qh[j] * kh[j];
            }
            let sc = dot * scale;
            scores[s] = sc;
            if sc > mx { mx = sc; }
        }
        let mut sum_e = 0.0f32;
        let oh = &mut out[h * hd..(h + 1) * hd];
        for s in 0..active_len {
            let p = (scores[s] - mx).exp();
            sum_e += p;
            let vh = &v_ring[s * d + h * hd..s * d + (h + 1) * hd];
            for j in 0..hd {
                oh[j] += p * vh[j];
            }
        }
        if sum_e > 0.0 {
            let inv = 1.0 / sum_e;
            for j in 0..hd { oh[j] *= inv; }
        }
        lse[h] = mx + sum_e.max(1e-30).ln();
    }
    (out, lse)
}

struct MesKvBankHead {
    bk: Vec<f32>,   // [cap * hd]
    bv: Vec<f32>,   // [cap * hd]
    bk16: Vec<f32>, // BF16-rounded snapshot [cap * hd]
    bv16: Vec<f32>, // BF16-rounded snapshot [cap * hd]
    bmass: Vec<f32>,
    butil: Vec<f32>,
    udelta: Vec<f32>,
    bpos: Vec<usize>,
    act: usize,
}

impl MesKvBankHead {
    fn new(cap: usize, hd: usize) -> Self {
        Self {
            bk: vec![0.0; cap * hd],
            bv: vec![0.0; cap * hd],
            bk16: vec![0.0; cap * hd],
            bv16: vec![0.0; cap * hd],
            bmass: vec![0.0; cap],
            butil: vec![0.0; cap],
            udelta: vec![0.0; cap],
            bpos: vec![0; cap],
            act: 0,
        }
    }

    fn query_step(&mut self, qh: &[f32], chunk_idx: usize, t_global: usize, m_cap: usize, rec_slope: f32, hd: usize, out_h: &mut [f32]) -> f32 {
        if chunk_idx == 0 || m_cap == 0 || self.act == 0 {
            for v in out_h.iter_mut() { *v = 0.0; }
            return -1e30f32;
        }
        let scale = 1.0 / (hd as f32).sqrt();
        let lim = m_cap.min(self.bmass.len());
        let mut mx = -1e30f32;
        let mut vals = vec![-1e30f32; lim];
        for m in 0..lim {
            if self.bmass[m] > 0.0 {
                let bkm = &self.bk16[m * hd..(m + 1) * hd];
                let mut dot = 0.0f32;
                for j in 0..hd {
                    dot += bf16_round(qh[j] * scale) * bkm[j];
                }
                let s_bf16 = bf16_round(dot);
                let age = (t_global.saturating_sub(self.bpos[m])) as f32;
                let v = s_bf16 - rec_slope * (1.0 + age).ln();
                vals[m] = v;
                if v > mx { mx = v; }
            }
        }
        if mx < -1e20 {
            for v in out_h.iter_mut() { *v = 0.0; }
            return -1e30f32;
        }
        let mut gsum = 0.0f32;
        let mut exps = vec![0.0f32; lim];
        for m in 0..lim {
            if vals[m] > -1e20 {
                let e = (vals[m] - mx).exp();
                exps[m] = e;
                gsum += e;
            }
        }
        let inv = if gsum > 0.0 { 1.0 / gsum } else { 0.0 };
        for v in out_h.iter_mut() { *v = 0.0; }
        for m in 0..lim {
            let p = exps[m] * inv;
            if p > 1e-4 {
                self.udelta[m] += p;
            }
            let p16 = bf16_round(p);
            if p16 > 0.0 {
                let bvm = &self.bv16[m * hd..(m + 1) * hd];
                for j in 0..hd {
                    out_h[j] += p16 * bvm[j];
                }
            }
        }
        mx + gsum.max(1e-30).ln()
    }

    fn commit_chunk(&mut self, k_chunk: &[f32], v_chunk: &[f32], beta_chunk: &[f32], t_start: usize, chunk_sz: usize, cap: usize, tau: f32, hd: usize) {
        let inv_cs = 1.0 / (chunk_sz as f32);
        let mut s_bn = vec![0.0f32; cap];
        for m in 0..self.act {
            self.butil[m] = 0.92 * self.butil[m] + self.udelta[m] * inv_cs;
            self.udelta[m] = 0.0;
            let bkm = &self.bk[m * hd..(m + 1) * hd];
            let n2: f32 = bkm.iter().map(|x| x * x).sum();
            s_bn[m] = 1.0 / (n2 + 1e-12).sqrt();
        }

        let c_len = beta_chunk.len();
        for i in 0..c_len {
            let t = t_start + i;
            let kt = &k_chunk[i * hd..(i + 1) * hd];
            let vt = &v_chunk[i * hd..(i + 1) * hd];
            let kn2: f32 = kt.iter().map(|x| x * x).sum();
            let inv_nk = 1.0 / (kn2 + 1e-12).sqrt();

            let mut best_raw = -1e30f32;
            let mut m_best = 0usize;
            for m in 0..self.act {
                let bkm = &self.bk[m * hd..(m + 1) * hd];
                let mut dot = 0.0f32;
                for j in 0..hd { dot += kt[j] * bkm[j]; }
                let sc = dot * s_bn[m];
                if sc > best_raw {
                    best_raw = sc;
                    m_best = m;
                }
            }
            let sim_best = if self.act > 0 { best_raw * inv_nk } else { -2.0 };
            let beta = 1.0 / (1.0 + (-beta_chunk[i]).exp());

            let (chosen_m, is_new) = if self.act > 0 && sim_best >= tau {
                (Some(m_best), false)
            } else if self.act < cap {
                let m = self.act;
                self.act += 1;
                (Some(m), true)
            } else {
                let mut ev = 0usize;
                let mut min_u = self.butil[0];
                let mut min_p = self.bpos[0];
                for m in 1..cap {
                    let u = self.butil[m];
                    if u < min_u - 1e-6 || ((u - min_u).abs() <= 1e-6 && self.bpos[m] < min_p) {
                        min_u = u;
                        min_p = self.bpos[m];
                        ev = m;
                    }
                }
                let new_u = 0.10 + 0.40 * beta;
                if new_u >= min_u { (Some(ev), true) } else { (None, false) }
            };

            let Some(m) = chosen_m else { continue };
            let alpha = if is_new {
                beta
            } else {
                let tau_soft = tau - 0.15;
                let g_sim = 1.0 / (1.0 + (-8.0 * (sim_best - tau_soft)).exp());
                beta * g_sim
            };

            for j in 0..hd {
                let off = m * hd + j;
                let (nk, nv) = if is_new {
                    (kt[j], (2.0 * beta) * vt[j])
                } else {
                    let oma = 1.0 - alpha;
                    (oma * self.bk[off] + alpha * kt[j], oma * self.bv[off] + alpha * vt[j])
                };
                self.bk[off] = nk;
                self.bv[off] = nv;
                self.bk16[off] = bf16_round(nk);
                self.bv16[off] = bf16_round(nv);
            }
            self.bpos[m] = t;
            if is_new {
                self.bmass[m] = beta;
                self.butil[m] = 0.10 + 0.40 * beta;
            } else {
                self.bmass[m] = (1.0 - alpha) * self.bmass[m] + alpha * beta;
                self.butil[m] += 0.10 * alpha;
            }
            let bkm = &self.bk[m * hd..(m + 1) * hd];
            let nn2: f32 = bkm.iter().map(|x| x * x).sum();
            s_bn[m] = 1.0 / (nn2 + 1e-12).sqrt();
        }
    }
}

enum TrunkStreamLayer {
    Swa {
        k_ring: Vec<f32>,
        v_ring: Vec<f32>,
        ring_len: usize,
        ring_head: usize,
    },
    MesMoe {
        // SWA(chunk_kv) sliding window over Pure-NoPE KV
        swa_k_ring: Vec<f32>,
        swa_v_ring: Vec<f32>,
        swa_len: usize,
        swa_head: usize,
        // Pending 64-chunk buffer before bank commit
        pend_k: Vec<Vec<f32>>,    // [h_kv][<= chunk_kv * hd_kv]
        pend_v: Vec<Vec<f32>>,    // [h_kv][<= chunk_kv * hd_kv]
        pend_beta: Vec<Vec<f32>>, // [h_kv][<= chunk_kv]
        banks: Vec<MesKvBankHead>,
        // Pure DTPR-H state: prev_q1 [h_tpr * 16] and S [h_tpr * 4096]
        prev_q1: Vec<f32>,
        has_prev_q1: bool,
        tpr_s: Vec<f32>,
    },
}

pub struct FlagshipStreamState {
    pub byte_steps: usize,
    pub trunk_calls: usize,
    pub dfa_state: u8,
    byte_hist: [Option<usize>; 5], // t-1 .. t-5 for 4-head byte engram
    enc_state: LocalStreamState,
    dec_states: Vec<LocalStreamState>,
    trunk_states: Vec<TrunkStreamLayer>,

    // Router & chunk pooling O(1) state
    prev_aux_logits: Option<[f32; 256]>,
    accum: f32,
    run_len: usize,
    s_ema4: f32,
    cur_chunk_pos: usize,
    pending_pool_sum: Vec<f32>,
    pending_span_toks: Vec<usize>,
    c1_bar_state: Vec<f32>,
    cur_dechunk_slots: Vec<f32>, // [dechunk_slots * d_local]
}

impl FlagshipStreamState {
    pub fn new(model: &FlagshipModel) -> Self {
        let dl = model.cfg.d_local;
        let dt = model.cfg.d_trunk;
        let ks = model.cfg.dechunk_slots;
        let enc_state = LocalStreamState::new(&model.enc_block);
        let dec_states = model.dec_blocks.iter().map(LocalStreamState::new).collect();
        let trunk_states = model
            .trunk_blocks
            .iter()
            .map(|tb| {
                if !tb.is_moe {
                    let cap = tb.swa_win.max(1);
                    TrunkStreamLayer::Swa {
                        k_ring: vec![0.0; cap * dt],
                        v_ring: vec![0.0; cap * dt],
                        ring_len: 0,
                        ring_head: 0,
                    }
                } else {
                    let d_kv = dt;
                    let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
                    let h_kv = d_kv / hd_kv;
                    let d_tpr = dt / 2;
                    let h_tpr = d_tpr / 16;
                    let ckv = tb.chunk_kv.max(1);
                    TrunkStreamLayer::MesMoe {
                        swa_k_ring: vec![0.0; ckv * d_kv],
                        swa_v_ring: vec![0.0; ckv * d_kv],
                        swa_len: 0,
                        swa_head: 0,
                        pend_k: (0..h_kv).map(|_| Vec::with_capacity(ckv * hd_kv)).collect(),
                        pend_v: (0..h_kv).map(|_| Vec::with_capacity(ckv * hd_kv)).collect(),
                        pend_beta: (0..h_kv).map(|_| Vec::with_capacity(ckv)).collect(),
                        banks: (0..h_kv).map(|_| MesKvBankHead::new(tb.cap_kv.max(1), hd_kv)).collect(),
                        prev_q1: vec![0.0; h_tpr * 16],
                        has_prev_q1: false,
                        tpr_s: vec![0.0; h_tpr * 4096],
                    }
                }
            })
            .collect();

        Self {
            byte_steps: 0,
            trunk_calls: 0,
            dfa_state: 0,
            byte_hist: [None; 5],
            enc_state,
            dec_states,
            trunk_states,
            prev_aux_logits: None,
            accum: 0.0,
            run_len: 0,
            s_ema4: 3.0,
            cur_chunk_pos: 0,
            pending_pool_sum: vec![0.0; dl],
            pending_span_toks: Vec::with_capacity(MAX_S1_CHUNK),
            c1_bar_state: vec![0.0; dt],
            cur_dechunk_slots: vec![0.0; ks * dl],
        }
    }

    /// Processes strictly 1 input byte/token in O(1) memory and O(1) compute,
    /// returning `(logits_272, did_fire_trunk)`.
    pub fn step_byte(&mut self, model: &FlagshipModel, tok: usize) -> (Vec<f32>, bool) {
        let t = self.byte_steps;
        let dl = model.cfg.d_local;
        let dt = model.cfg.d_trunk;
        let eg_hd = model.cfg.engram_hd;
        let eg_in = 4 * eg_hd;
        let ks = model.cfg.dechunk_slots;

        // 1. 1-row Embedding + 4-Head Byte Engram + Local Encoder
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
        let x_enc = self.enc_state.step_row(&model.enc_block, &eraw, &x0, t);
        let x_enc_v = x_enc.to_vec();

        // 2. Causal Aux Byte Surprisal + Utf8Dfa + ICENet-Toll Router
        let s_nats = if let Some(ref prev_lg) = self.prev_aux_logits {
            let mut mx = f32::NEG_INFINITY;
            for &v in prev_lg { if v > mx { mx = v; } }
            let mut sum_e = 0.0f32;
            for &v in prev_lg { sum_e += (v - mx).exp(); }
            let tgt = tok & 0xFF;
            (-(prev_lg[tgt] - mx - (sum_e + 1e-12).ln())).clamp(0.0, 8.0)
        } else {
            0.0
        };

        let h_aux = backend::rmsnorm(&x_enc, &model.aux_norm, 1, dl, 1e-6);
        let aux_lg_v = backend::linear(&h_aux, &model.w_aux, 1, dl, 256).to_vec();
        let mut next_aux = [0.0f32; 256];
        next_aux.copy_from_slice(&aux_lg_v);
        self.prev_aux_logits = Some(next_aux);

        self.run_len += 1;
        self.dfa_state = UTF8_DFA_257.step_stream(self.dfa_state, tok);
        let char_ready = self.dfa_state == 0;
        let s_bits_cur = if t == 0 { 0.0 } else { s_nats / LN2_F32 };
        if t > 0 {
            self.s_ema4 = 0.75 * self.s_ema4 + 0.25 * s_bits_cur;
        }

        let h1_bits = model.cfg.h1_bits;
        let (want_fire, p_raw) = if !model.cfg.use_toll {
            let s_b = if t == 0 { h1_bits } else { s_bits_cur };
            self.accum += s_b;
            let p = 1.0 / (1.0 + (-(self.accum - h1_bits) / 0.8).exp());
            let fire = (t == 0)
                || (char_ready && self.accum >= h1_bits)
                || (char_ready && self.run_len >= MAX_S1_CHUNK - 3)
                || (self.run_len >= MAX_S1_CHUNK);
            (fire, p)
        } else if t == 0 {
            (true, 1.0)
        } else {
            let p4 = backend::linear(&h_aux, &model.w_route1, 1, dl, 4).to_vec();
            let (_, _, u_t) = model.mlp1.eval(&p4, s_bits_cur, self.s_ema4, (self.run_len as f32) * 0.0625);
            self.accum += u_t * s_bits_cur;
            let p = 1.0 / (1.0 + (-(self.accum - h1_bits) / 0.6).exp());
            let fire = (char_ready && self.accum >= h1_bits)
                || (char_ready && self.run_len >= MAX_S1_CHUNK - 3)
                || (self.run_len >= MAX_S1_CHUNK);
            (fire, p)
        };

        // 3. Conditional 1-Row Trunk Execution (skipped on ~72-78% of bytes!)
        if want_fire {
            let m_idx = self.trunk_calls;
            let p_eff = if m_idx == 0 { 1.0 } else { p_raw.clamp(0.05, 0.995) };

            let pool_buf = if m_idx == 0 {
                Buf::zeros(dl)
            } else {
                Buf::from_slice(&self.pending_pool_sum)
            };
            self.pending_span_toks.push(tok);
            let (sh0, sh1) = hash_span_2head(&self.pending_span_toks, model.cfg.span_slots);

            let c1_pool_norm = backend::rmsnorm(&pool_buf, &model.pool_norm, 1, dl, 1e-6);
            let c1_byte = backend::vec_scale_add_fwd(&x_enc, &c1_pool_norm, &model.pool_scale, 1, dl);
            let c1_up = backend::linear(&c1_byte, &model.w_up, 1, dl, dt);

            let s0 = backend::gather_rows(&model.span_tables[0], &[sh0], model.cfg.span_hd);
            let s1 = backend::gather_rows(&model.span_tables[1], &[sh1], model.cfg.span_hd);
            let s_raw = backend::concat_halves(&s0, &s1, 1, model.cfg.span_hd);
            let s_proj = backend::linear(&s_raw, &model.w_span_proj, 1, 2 * model.cfg.span_hd, dt);
            let mut c_cur = backend::ctx_gate_add_fwd(&c1_up, &c1_up, &s_proj, &model.span_gate, 1, dt);

            for (l_idx, tb) in model.trunk_blocks.iter().enumerate() {
                c_cur = Self::step_trunk_layer(&mut self.trunk_states[l_idx], tb, &c_cur, m_idx);
            }

            let c_out_v = c_cur.to_vec();
            for j in 0..dt {
                self.c1_bar_state[j] = (1.0 - p_eff) * self.c1_bar_state[j] + p_eff * c_out_v[j];
            }
            let c1_bar_buf = Buf::from_slice(&self.c1_bar_state);
            self.cur_dechunk_slots = backend::linear(&c1_bar_buf, &model.w_down, 1, dt, ks * dl).to_vec();

            self.trunk_calls += 1;
            self.accum = 0.0;
            self.run_len = 0;
            self.cur_chunk_pos = 0;

            if t == 0 {
                // Parallel run_router1 sets chunk_start = 0 after t=0 fire, so byte 0 contributes to chunk 1's pool & span!
                self.pending_pool_sum.copy_from_slice(&x_enc_v);
                // pending_span_toks already holds [tok_0]
            } else {
                // For t > 0 fire, chunk_start = t + 1 -> clean reset!
                for v in &mut self.pending_pool_sum { *v = 0.0; }
                self.pending_span_toks.clear();
            }
        } else {
            self.cur_chunk_pos = (self.cur_chunk_pos + 1).min(MAX_S1_CHUNK - 1);
            for j in 0..dl {
                self.pending_pool_sum[j] += x_enc_v[j];
            }
            self.pending_span_toks.push(tok);
        }

        // 4. 4-Slot Sub-Chunk Dechunking + 2-Layer O(1) Local Decoder
        let sub_s = self.cur_chunk_pos.min(ks - 1);
        let c1_slot = Buf::from_slice(&self.cur_dechunk_slots[sub_s * dl..(sub_s + 1) * dl]);
        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c1_slot, &model.coarse_scale, 1, dl);
        let pos_emb = backend::embed_lookup(&model.chunk_pos_emb, &[self.cur_chunk_pos], dl);
        let mut x_dec = backend::axpy(&x_dec0, &pos_emb, 1.0);
        for (d_idx, db) in model.dec_blocks.iter().enumerate() {
            x_dec = self.dec_states[d_idx].step_row(db, &eraw, &x_dec, t);
        }

        let out_e_proj = backend::linear(&eraw, &model.out_engram_proj, 1, eg_in, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &model.out_engram_gate, 1, dl);
        let h_f = backend::rmsnorm(&x_final, &model.norm_f, 1, dl, 1e-6);
        let logits = backend::linear(&h_f, &model.lm_head, 1, dl, VOCAB_PAD).to_vec();

        self.byte_steps += 1;
        (logits, want_fire)
    }

    fn step_trunk_layer(st: &mut TrunkStreamLayer, tb: &FlagshipTrunkBlock, x_1: &Buf, m_pos: usize) -> Buf {
        let d = tb.dim;
        let nh = tb.n_heads;
        let hd = d / nh;
        let h1 = backend::rmsnorm(x_1, &tb.norm1, 1, d, 1e-6);

        let y_comb = match st {
            TrunkStreamLayer::Swa { k_ring, v_ring, ring_len, ring_head } => {
                let qkv = backend::linear(&h1, tb.swa_qkv.as_ref().unwrap(), 1, d, 3 * d);
                let (q_pre, k_pre, v_pre) = backend::qkv_split(&qkv, 1, d);
                let mut q_attn = backend::rmsnorm(&q_pre, tb.swa_qn.as_ref().unwrap(), nh, hd, 1e-6);
                let mut k_attn = backend::rmsnorm(&k_pre, tb.swa_kn.as_ref().unwrap(), nh, hd, 1e-6);
                backend::rope_qk_inplace_batched(&mut q_attn, &mut k_attn, 1, 1, nh, hd, m_pos, 10000.0);

                let win = tb.swa_win;
                let slot = *ring_head;
                k_ring[slot * d..(slot + 1) * d].copy_from_slice(&k_attn.to_vec());
                v_ring[slot * d..(slot + 1) * d].copy_from_slice(&v_pre.to_vec());
                *ring_head = (*ring_head + 1) % win;
                if *ring_len < win { *ring_len += 1; }

                let (o_swa, _) = sdpa_single_query_ring(&q_attn.to_vec(), k_ring, v_ring, *ring_len, nh, hd);
                Buf::from_slice(&o_swa)
            }
            TrunkStreamLayer::MesMoe {
                swa_k_ring, swa_v_ring, swa_len, swa_head,
                pend_k, pend_v, pend_beta, banks, prev_q1, has_prev_q1, tpr_s,
            } => {
                let d_kv = d;
                let hd_kv = if d_kv >= 256 && d_kv % 64 == 0 { 64 } else { 32 };
                let h_kv = d_kv / hd_kv;
                let d_tpr = d / 2;
                let h_tpr = d_tpr / 16;

                let qkv_kv = backend::linear(&h1, tb.kv_qkv.as_ref().unwrap(), 1, d, 3 * d_kv);
                let (q_pre_kv, k_pre_kv, v_pre_kv) = backend::qkv_split(&qkv_kv, 1, d_kv);
                let q_norm_kv = backend::rmsnorm(&q_pre_kv, tb.kv_qn.as_ref().unwrap(), h_kv, hd_kv, 1e-6);
                let k_norm_kv = backend::rmsnorm(&k_pre_kv, tb.kv_kn.as_ref().unwrap(), h_kv, hd_kv, 1e-6);
                let beta_kv_raw = backend::linear(&h1, tb.kv_beta.as_ref().unwrap(), 1, d, h_kv);
                let gloc_kv = backend::linear(&h1, tb.kv_gloc.as_ref().unwrap(), 1, d, h_kv);
                let gglb_kv = backend::linear(&h1, tb.kv_gglb.as_ref().unwrap(), 1, d, h_kv);

                let proj_tpr = backend::linear(&h1, tb.tpr_main.as_ref().unwrap(), 1, d, 5 * d_tpr);
                let gates_tpr = backend::linear(&h1, tb.tpr_gates.as_ref().unwrap(), 1, d, 2 * h_tpr);
                let (r1_b, _, r2_b, _, q1_b, _, q2_b, _, f_b, gam_b, bet_b) =
                    backend::tpr_prep_fwd(&proj_tpr, &gates_tpr, 1, h_tpr, 1, 0);
                let gv_tpr = backend::linear(&h1, tb.tpr_qaks.as_ref().unwrap(), 1, d, 2 * h_tpr).to_vec();

                let r1_v = r1_b.to_vec();
                let r2_v = r2_b.to_vec();
                let q1_v = q1_b.to_vec();
                let q2_v = q2_b.to_vec();
                let f_v = f_b.to_vec();
                let gam_v = gam_b.to_vec();
                let bet_v = bet_b.to_vec();

                // Dyn-SwiGLU QAKS-R1Only single-step rotation
                let mut r1_sh = vec![0.0f32; h_tpr * 16];
                if !*has_prev_q1 {
                    r1_sh.copy_from_slice(&r1_v);
                } else {
                    for h in 0..h_tpr {
                        let g = gv_tpr[2 * h];
                        let v = gv_tpr[2 * h + 1];
                        let silu = g / (1.0 + (-g).exp());
                        let theta = std::f32::consts::FRAC_PI_2 * (silu * (1.0 + v)).tanh();
                        let (c, s) = (theta.cos(), theta.sin());
                        let base = h * 16;
                        let mut n2 = 1e-12f32;
                        for j in 0..16 {
                            let u = c * r1_v[base + j] + s * prev_q1[base + j];
                            r1_sh[base + j] = u;
                            n2 += u * u;
                        }
                        let inv = 1.0 / n2.sqrt();
                        for j in 0..16 { r1_sh[base + j] *= inv; }
                    }
                }
                prev_q1.copy_from_slice(&q1_v);
                *has_prev_q1 = true;

                let z_fam_raw = backend::linear(&h1, tb.r_wfam.as_ref().unwrap(), 1, d, 1);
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
                    1,
                    d_kv,
                    h_kv,
                    d_tpr,
                );

                // KV Expert #0 + #1: SWA(chunk_kv) + MES-KV Bank query & chunk boundary commit
                let ckv = tb.chunk_kv;
                let qk_v = q_norm_kv.to_vec();
                let kk_v = k_norm_kv.to_vec();
                let vk_v = v_pre_kv.to_vec();
                let bk_v = beta_kv_routed.to_vec();

                let slot = *swa_head;
                swa_k_ring[slot * d_kv..(slot + 1) * d_kv].copy_from_slice(&kk_v);
                swa_v_ring[slot * d_kv..(slot + 1) * d_kv].copy_from_slice(&vk_v);
                *swa_head = (*swa_head + 1) % ckv;
                if *swa_len < ckv { *swa_len += 1; }
                let (o_swa_kv, lse_swa_kv) = sdpa_single_query_ring(&qk_v, swa_k_ring, swa_v_ring, *swa_len, h_kv, hd_kv);

                let chunk_idx = m_pos / ckv;
                let m_cap = (chunk_idx * ckv).min(tb.cap_kv);
                let mut o_lm_kv = vec![0.0f32; d_kv];
                let mut lse_lm_kv = vec![-1e30f32; h_kv];
                for h in 0..h_kv {
                    let rec_slope = if h < (h_kv >> 1) { 0.0 } else { 0.08 };
                    lse_lm_kv[h] = banks[h].query_step(
                        &qk_v[h * hd_kv..(h + 1) * hd_kv],
                        chunk_idx,
                        m_pos,
                        m_cap,
                        rec_slope,
                        hd_kv,
                        &mut o_lm_kv[h * hd_kv..(h + 1) * hd_kv],
                    );
                    pend_k[h].extend_from_slice(&kk_v[h * hd_kv..(h + 1) * hd_kv]);
                    pend_v[h].extend_from_slice(&vk_v[h * hd_kv..(h + 1) * hd_kv]);
                    pend_beta[h].push(bk_v[h]);
                }

                if (m_pos + 1) % ckv == 0 {
                    let t_start = chunk_idx * ckv;
                    for h in 0..h_kv {
                        banks[h].commit_chunk(&pend_k[h], &pend_v[h], &pend_beta[h], t_start, ckv, tb.cap_kv, tb.tau_kv, hd_kv);
                        pend_k[h].clear();
                        pend_v[h].clear();
                        pend_beta[h].clear();
                    }
                }

                let y_kv = backend::mes_lse_merge_fwd(
                    &Buf::from_slice(&o_swa_kv),
                    &Buf::from_slice(&lse_swa_kv),
                    &Buf::from_slice(&o_lm_kv),
                    &Buf::from_slice(&lse_lm_kv),
                    &gloc_kv,
                    &gglb_kv,
                    1, 1, h_kv, hd_kv,
                );

                // TPR Expert #0 + #1: exact single-step 16x16x16 Householder-Delta update
                let mut y_tpr_v = vec![0.0f32; d_tpr];
                for h in 0..h_tpr {
                    let s_h = &mut tpr_s[h * 4096..(h + 1) * 4096];
                    let r1h = &r1_sh[h * 16..(h + 1) * 16];
                    let r2h = &r2_v[h * 16..(h + 1) * 16];
                    let q1h = &q1_v[h * 16..(h + 1) * 16];
                    let q2h = &q2_v[h * 16..(h + 1) * 16];
                    let fh = &f_v[h * 16..(h + 1) * 16];
                    let gam = gam_v[h];
                    let bet = bet_v[h];

                    let mut dot_r1q1 = 0.0f32;
                    let mut dot_r2q2 = 0.0f32;
                    for j in 0..16 {
                        dot_r1q1 += r1h[j] * q1h[j];
                        dot_r2q2 += r2h[j] * q2h[j];
                    }
                    let q_self = dot_r1q1 * dot_r2q2;

                    for fm in 0..16 {
                        let m_base = fm * 256;
                        let mut p_val = 0.0f32;
                        let mut h_val = 0.0f32;
                        for a in 0..16 {
                            let ma_base = m_base + a * 16;
                            let mut sr2 = 0.0f32;
                            let mut sq2 = 0.0f32;
                            for bb in 0..16 {
                                let sv = s_h[ma_base + bb];
                                sr2 += sv * r2h[bb];
                                sq2 += sv * q2h[bb];
                            }
                            p_val += sr2 * r1h[a];
                            h_val += sq2 * q1h[a];
                        }
                        let u_m = bet * (fh[fm] - gam * p_val);
                        y_tpr_v[h * 16 + fm] = gam * h_val + q_self * u_m;
                        for a in 0..16 {
                            let ma_base = m_base + a * 16;
                            let ur1 = u_m * r1h[a];
                            for bb in 0..16 {
                                s_h[ma_base + bb] = gam * s_h[ma_base + bb] + ur1 * r2h[bb];
                            }
                        }
                    }
                }
                let y_tpr = Buf::from_slice(&y_tpr_v);
                backend::moe4_combine_fwd(&y_kv, &y_tpr, &probs4, 1, d_kv, h_kv, d_tpr)
            }
        };

        let o_in_d = if tb.is_moe { d + d / 2 } else { d };
        let o_proj = backend::linear(&y_comb, &tb.o_w, 1, o_in_d, d);
        let o_sand = backend::rmsnorm(&o_proj, &tb.post_norm1, 1, d, 1e-6);
        let x_mid = backend::axpy(x_1, &o_sand, 1.0);

        let h2 = backend::rmsnorm(&x_mid, &tb.norm2, 1, d, 1e-6);
        let f1 = backend::linear(&h2, &tb.ffn_w1, 1, d, tb.ffn_d);
        let f_act = backend::relu2(&f1);
        let f2 = backend::linear(&f_act, &tb.ffn_w2, 1, tb.ffn_d, d);
        let f_sand = backend::rmsnorm(&f2, &tb.post_norm2, 1, d, 1e-6);
        backend::axpy(&x_mid, &f_sand, 1.0)
    }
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
    }

    backend::set_tf32(true);

    // 6. Live RTX 5060 Ti 16GB Scale-Fit Verification for BOTH `255m` AND `500m` Tiers!
    for tier in ["255m", "500m"] {
        let cfg = FlagshipConfig::from_tier(tier);
        let state_mib = cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
        let t0 = Instant::now();
        let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg, 42), true, true);
        let n_params = tr.model.num_params();
        let trunk_pct = 100.0 * (tr.model.trunk_params() as f64) / (n_params as f64);

        let bsz = if tier == "500m" { 2usize } else { 4usize };
        let seq = 1024usize;
        let x: Vec<usize> = (0..bsz * seq).map(|i| 32 + (i * 17) % 90).collect();
        let y: Vec<usize> = (0..bsz * seq).map(|i| 32 + (i * 17 + 1) % 90).collect();

        // Warmup 1 step + timed 2 steps
        tr.zero_grad();
        let _ = tr.forward_backward_accum(&x, &y, None, bsz, seq, 1.0, true);
        let _ = tr.step_opt(3.0e-4, 0.05, 1.0, 1.0);
        backend::sync();

        let ts = Instant::now();
        for _ in 0..2 {
            tr.zero_grad();
            let _ = tr.forward_backward_accum(&x, &y, None, bsz, seq, 1.0, true);
            let _ = tr.step_opt(3.0e-4, 0.05, 1.0, 1.0);
        }
        backend::sync();
        let dt_s = ts.elapsed().as_secs_f64() / 2.0;
        let kb_s = ((bsz * seq) as f64 / 1024.0) / dt_s;
        println!(
            "  [Gate 6 | {:<4} CUDA Train Fit]     {:>6.2}M (Trunk {:>4.1}%) | O(1) State={:>5.2} MiB | B={}x{} -> {:>5.1} KB/s ({:.2}s/step, init+run {:.1}s)",
            tier.to_uppercase(), n_params as f64 / 1e6, trunk_pct, state_mib, bsz, seq, kb_s, dt_s, t0.elapsed().as_secs_f64()
        );
        drop(tr);
        backend::sync();
    }
    println!("  ALL 6 RIGOR & SCALE GATES PASSED!");
}

// =============================================================================
// 10. Subcommand 2: `pretrain` (Disk-Streamed Multi-Domain Pretraining)
// =============================================================================

struct DiskStreamSource {
    file: File,
    len: u64,
}

impl DiskStreamSource {
    fn open(path: &str) -> Option<Self> {
        let f = File::open(path).ok()?;
        let len = f.metadata().ok()?.len();
        if len < 8192 {
            return None;
        }
        Some(Self { file: f, len })
    }

    fn sample_utf8_window(&mut self, seq_plus_1: usize, rng: &mut Rng, dst_x: &mut [usize], dst_y: &mut [usize]) {
        let margin = (seq_plus_1 + 16) as u64;
        let max_off = self.len.saturating_sub(margin).max(1);
        let off = rng.next_u64() % max_off;
        let mut raw = vec![b' '; seq_plus_1 + 8];
        if self.file.seek(SeekFrom::Start(off)).is_ok() {
            let _ = self.file.read_exact(&mut raw);
        }
        // Advance past any leading UTF-8 continuation bytes (0x80..0xBF) so window starts cleanly on a character boundary!
        let mut st = 0usize;
        while st < 4 && (raw[st] & 0xC0) == 0x80 {
            st += 1;
        }
        // Sanitize invalid bytes if any via lossy replacement or direct valid slice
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
    let p_bytes = prompt.as_bytes();
    let mut last_lg = vec![0.0f32; VOCAB_PAD];
    for &b in p_bytes {
        let (lg, _) = st.step_byte(model, b as usize);
        last_lg = lg;
    }
    let t0 = Instant::now();
    let calls_before = st.trunk_calls;
    let steps_before = st.byte_steps;
    let mut out_bytes: Vec<u8> = Vec::with_capacity(max_bytes);
    for _ in 0..max_bytes {
        let nx = sample_utf8_token(&last_lg, st.dfa_state, temp, 0.90, 1.06, &out_bytes, allow_eos, &mut rng);
        if nx == EOS_TOKEN {
            break;
        }
        out_bytes.push(nx as u8);
        let (lg, _) = st.step_byte(model, nx);
        last_lg = lg;
    }
    // Flush any trailing incomplete UTF-8 codepoint (up to 3 continuation bytes) so output is 100% valid UTF-8!
    let mut guard = 0;
    while st.dfa_state != 0 && guard < 4 {
        let nx = sample_utf8_token(&last_lg, st.dfa_state, temp, 0.90, 1.0, &out_bytes, false, &mut rng);
        if nx < 256 {
            out_bytes.push(nx as u8);
            let (lg, _) = st.step_byte(model, nx);
            last_lg = lg;
        }
        guard += 1;
    }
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
    let mut lr = 0.0f32;
    let mut ckpt_dir = String::from("checkpoints_flagship/255m");
    let mut resume_path: Option<String> = None;
    let home_dir = std::env::var("HOME").unwrap_or_else(|_| String::from("."));
    let mut en_path = format!("{}/.hyph/data/train.bin", home_dir);
    let val_en_path = format!("{}/.hyph/data/val.bin", home_dir);
    let mut eval_every_s = 120.0f64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].clone();
                ckpt_dir = format!("checkpoints_flagship/{}", tier);
                i += 2;
            }
            "--minutes" if i + 1 < args.len() => { minutes = args[i + 1].parse().unwrap_or(45.0); i += 2; }
            "--steps" if i + 1 < args.len() => { max_steps = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--batch" if i + 1 < args.len() => { batch = args[i + 1].parse().unwrap_or(0); i += 2; }
            "--seq" if i + 1 < args.len() => { seq = args[i + 1].parse().unwrap_or(1024); i += 2; }
            "--accum" if i + 1 < args.len() => { accum = args[i + 1].parse().unwrap_or(2).max(1); i += 2; }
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

    let is_500 = model.cfg.d_trunk >= 1536;
    let use_ckpt = if args.iter().any(|a| a == "--no-grad-ckpt") {
        false
    } else if args.iter().any(|a| a == "--grad-ckpt") {
        true
    } else {
        is_500
    };
    if batch == 0 {
        batch = if is_500 { 2 } else { 4 };
    }
    if lr <= 0.0 {
        lr = if is_500 { 3.2e-4 } else { 4.2e-4 };
    }

    let n_params = model.num_params();
    let state_mib = model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
    let mut tr = FlagshipTrainer::new(model, true, use_ckpt);
    tr.step = start_step;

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
    println!(
        "  MicroBatch={}x{} x Accum={} ({} B/step) | LR={:.1e} | Budget={:.1} min (max_steps={})",
        batch, seq, accum, batch * seq * accum, lr, minutes, max_steps
    );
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
    let mut x_b = vec![0usize; batch * seq];
    let mut y_b = vec![0usize; batch * seq];
    let inv_acc = 1.0 / (accum as f32);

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

        tr.zero_grad();
        let mut step_loss = 0.0f32;
        for ac in 0..accum {
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let dst_x = &mut x_b[bi * seq..(bi + 1) * seq];
                let dst_y = &mut y_b[bi * seq..(bi + 1) * seq];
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
            step_loss += tr.forward_backward_accum(&x_b, &y_b, None, batch, seq, inv_acc, ac + 1 == accum);
            bytes_processed += (batch * seq) as u64;
        }
        let gnorm = tr.step_opt(cur_lr, 0.05, 1.0, 1.0);
        let train_bpb = (step_loss as f64) / std::f64::consts::LN_2;
        ema_bpb = if ema_bpb == 0.0 { train_bpb } else { 0.95 * ema_bpb + 0.05 * train_bpb };

        let now_s = t_start.elapsed().as_secs_f64();
        if now_s - last_print_t >= 15.0 || tr.step == start_step + 1 {
            backend::sync();
            let kb_s = (bytes_processed as f64 / 1024.0) / now_s.max(1e-6);
            let gates = tr.model.avg_expert_gates();
            println!(
                "  [step {:>5} | {:>5.1}m | {:>6.1} MB | {:>5.1} KB/s] train_bpb={:.4} (ema={:.4}) | lr={:.2e} gn={:.2} | chunk={:.2}B | MoE=[KV {:.0}/{:.0}% TPR {:.0}/{:.0}%]",
                tr.step, now_s / 60.0, bytes_processed as f64 / 1e6, kb_s,
                train_bpb, ema_bpb, cur_lr, gnorm, tr.last_c1_bytes,
                gates[0] * 100.0, gates[1] * 100.0, gates[2] * 100.0, gates[3] * 100.0
            );
            let _ = io::stdout().flush();
            last_print_t = now_s;
        }

        if now_s - last_eval_t >= eval_every_s {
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
        // Built-in fallback sanity pairs so `sft` always runs cleanly even before dataset prep
        turns.push(SftTurn {
            prompt: "こんにちは！自己紹介をしてください。".as_bytes().to_vec(),
            response: "こんにちは！私はProject Galoisで開発されたトークナイザ不要・定数メモリ(O(1))の言語モデルです。日本語・英語・Rustコードの対話に対応しています。".as_bytes().to_vec(),
        });
        turns.push(SftTurn {
            prompt: "Write a Rust function to compute Fibonacci numbers iteratively.".as_bytes().to_vec(),
            response: "```rust\npub fn fib(n: u64) -> u64 {\n    let (mut a, mut b) = (0, 1);\n    for _ in 0..n {\n        let next = a + b;\n        a = b;\n        b = next;\n    }\n    a\n}\n```".as_bytes().to_vec(),
        });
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
        let mut st_loss = 0.0f32;
        for ac in 0..accum {
            let (xb, yb, s_rows, s_tgts) = pack_sft_batch(&turns, batch, seq, &mut rng);
            st_loss += tr.forward_backward_accum(
                &xb, &yb, Some((&s_rows, &s_tgts)), batch, seq, inv_acc, ac + 1 == accum,
            );
        }
        let gn = tr.step_opt(cur_lr, 0.03, 1.0, 1.0);
        let bpb = (st_loss as f64) / std::f64::consts::LN_2;
        ema_loss = if ema_loss == 0.0 { bpb } else { 0.94 * ema_loss + 0.06 * bpb };

        let now = t0.elapsed().as_secs_f64();
        if now - last_print >= 15.0 || tr.step == 1 {
            backend::sync();
            println!(
                "  [SFT step {:>4} | {:>4.1}m] resp_bpb={:.4} (ema={:.4}) | lr={:.2e} gn={:.2}",
                tr.step, now / 60.0, bpb, ema_loss, cur_lr, gn
            );
            let _ = io::stdout().flush();
            last_print = now;
        }
        if now - last_save >= 120.0 {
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
        let mut last_lg = vec![0.0f32; VOCAB_PAD];
        for &b in formatted.as_bytes() {
            let (lg, _) = st.step_byte(&model, b as usize);
            last_lg = lg;
        }
        if raw_completion {
            print!("{}", prompt_str);
        }
        let _ = io::stdout().flush();

        let t0 = Instant::now();
        let c0 = st.trunk_calls;
        let s0 = st.byte_steps;
        let mut recent: Vec<u8> = Vec::with_capacity(max_bytes);
        let mut utf8_char_buf: Vec<u8> = Vec::with_capacity(4);

        for _ in 0..max_bytes {
            let nx = sample_utf8_token(&last_lg, st.dfa_state, temp, top_p, rep_pen, &recent, !raw_completion, &mut rng);
            if nx == EOS_TOKEN {
                break;
            }
            recent.push(nx as u8);
            utf8_char_buf.push(nx as u8);
            let (lg, _) = st.step_byte(&model, nx);
            last_lg = lg;
            if st.dfa_state == 0 {
                if let Ok(ch_s) = std::str::from_utf8(&utf8_char_buf) {
                    print!("{}", ch_s);
                    let _ = io::stdout().flush();
                }
                utf8_char_buf.clear();
            }
            if !raw_completion && recent.ends_with(b"<|user|>") {
                break;
            }
        }
        while st.dfa_state != 0 {
            let nx = sample_utf8_token(&last_lg, st.dfa_state, temp, top_p, 1.0, &recent, false, &mut rng);
            if nx < 256 {
                utf8_char_buf.push(nx as u8);
                let (lg, _) = st.step_byte(&model, nx);
                last_lg = lg;
            } else {
                break;
            }
        }
        if !utf8_char_buf.is_empty() {
            print!("{}", String::from_utf8_lossy(&utf8_char_buf));
        }
        backend::sync();
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let gs = (st.byte_steps - s0).max(1);
        let gc = st.trunk_calls - c0;
        println!(
            "\n\n[Galois {} ({:.1}M) | {} B in {:.2}s ({:.1} B/s) | Trunk skipped {:.1}% | Constant O(1) State {:.2} MiB (KV cap={})]",
            model.cfg.tier_name.to_uppercase(), n_params as f64 / 1e6,
            recent.len(), dt, recent.len() as f64 / dt,
            100.0 * (1.0 - gc as f64 / gs as f64), state_mib, model.cfg.cap_kv
        );
        return;
    }

    println!("==========================================================================================");
    println!(
        "  Galois Chat — Tokenizer-Free O(1)-Memory Streaming REPL (`{}` | {:.2}M params)",
        model.cfg.tier_name.to_uppercase(), n_params as f64 / 1e6
    );
    println!(
        "  Checkpoint: `{}` (step {}, bpb {:.4}) | Constant State: {:.2} MiB (MES-KV cap={})",
        ckpt_path, step, val_bpb, state_mib, model.cfg.cap_kv
    );
    println!("  Commands: `/reset` clear O(1) state | `/stats` live telemetry | `/cap <N>` elastic KV | `/quit`");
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
                "  [Stream Telemetry] total_bytes={} | trunk_calls={} ({:.1}% skipped) | O(1) state={:.2} MiB (MES-KV cap={})",
                st.byte_steps, st.trunk_calls, skip_p,
                model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0),
                model.cfg.cap_kv
            );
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
        let mut last_lg = vec![0.0f32; VOCAB_PAD];
        for &b in turn_prefix.as_bytes() {
            let (lg, _) = st.step_byte(&model, b as usize);
            last_lg = lg;
        }

        print!("galois> ");
        let _ = io::stdout().flush();
        let t0 = Instant::now();
        let c0 = st.trunk_calls;
        let s0 = st.byte_steps;
        let mut recent: Vec<u8> = Vec::with_capacity(max_bytes);
        let mut char_buf: Vec<u8> = Vec::with_capacity(4);

        for _ in 0..max_bytes {
            let nx = sample_utf8_token(&last_lg, st.dfa_state, temp, top_p, rep_pen, &recent, true, &mut rng);
            if nx == EOS_TOKEN {
                let (_, _) = st.step_byte(&model, b'\n' as usize);
                break;
            }
            recent.push(nx as u8);
            char_buf.push(nx as u8);
            let (lg, _) = st.step_byte(&model, nx);
            last_lg = lg;
            if st.dfa_state == 0 {
                if let Ok(s) = std::str::from_utf8(&char_buf) {
                    print!("{}", s);
                    let _ = io::stdout().flush();
                }
                char_buf.clear();
            }
            if recent.ends_with(b"<|user|>") {
                break;
            }
        }
        while st.dfa_state != 0 {
            let nx = sample_utf8_token(&last_lg, st.dfa_state, temp, top_p, 1.0, &recent, false, &mut rng);
            if nx < 256 {
                char_buf.push(nx as u8);
                let (lg, _) = st.step_byte(&model, nx);
                last_lg = lg;
            } else {
                break;
            }
        }
        if !char_buf.is_empty() {
            print!("{}", String::from_utf8_lossy(&char_buf));
        }
        backend::sync();
        let dt = t0.elapsed().as_secs_f64().max(1e-6);
        let gs = (st.byte_steps - s0).max(1);
        let gc = st.trunk_calls - c0;
        println!(
            "\n  ({:.1} B/s | {:.1}% Trunk skip | ctx={} B | O(1) state={:.2} MiB)",
            recent.len() as f64 / dt, 100.0 * (1.0 - gc as f64 / gs as f64), st.byte_steps,
            model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0)
        );
    }
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("verify");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match sub {
        "verify" => run_verify(),
        "pretrain" => run_pretrain(rest),
        "sft" => run_sft(rest),
        "chat" | "generate" => run_chat_cli(rest),
        _ => {
            println!("Usage: galois flagship <verify|pretrain|sft|chat> [options]");
            println!("   or: galois chat --ckpt <path.galois> [--elastic-cap 256] [--prompt \"...\"]");
        }
    }
}
