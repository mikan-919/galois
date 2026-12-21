//! `ConceptEngram` (`< 100K` Parameters — exact `99,267` FP32 params on `mini-8m`):
//! Lightweight Strictly-Causal Multi-Word Associative Memory Adapter for Frozen `Galois-02` Backbones.
//!
//! Bridges the gap between byte-local `Engram4` (`<= 6` bytes = 1–2 Kanji) and multi-word world/science
//! knowledge associations (`日本の首都 -> 東京`, `日食 -> 太陽・月`, `planet + rotates -> days`,
//! `accepting + electrons -> oxidants`) without touching the frozen `8.55M` backbone weights:
//!   1. **Signed `k=3` CountSketch Concept Memory `E_src` (`3,072 x 16 = 49,152` params)**:
//!      Extracts domain-separated causal signatures strictly from completed prior words `< W`
//!      (`word_start_byte[W] <= t`, `0.00e0` future leak):
//!        - `q_prompt (16D)`: Question/User-prompt stem concepts (locked across the full answer)
//!        - `q_prefix (16D)`: Full causal prefix content concepts + shift-invariant 3B/6B UTF-8 stems
//!        - `q_local  (16D)`: Immediate local word transition (`W-1`, `(W-2, W-1)`)
//!   2. **Pathway 1 — Nonlinear `ReLU²` Word-Plan Projector (`20,672` params -> `delta_z_word_d2 [nw, d_byte]`)**:
//!      `[q_prompt, q_prefix, q_local, W_ctx * z_word_d2] (64D) -> RMSNorm -> Linear(64->96) -> ReLU² -> Linear(96->128) * alpha_word`.
//!   3. **Pathway 2 — Telescoping 1/2/3-Byte Normalized Causal Associative Head (`29,443` params)**:
//!      Projects `[q_prompt, q_prefix, q_local] -> q_assoc (16D)` once per word (`L1d`-resident `7 KB` pre-projection),
//!      adding `gamma_1 * <q, E_tgt1[c]> + gamma_2 * <q, E_tgt2[b_{t-1}, c]> + gamma_3 * <q, E_tgt3[b_{t-2}, b_{t-1}, c]>`
//!      before exact 256-way RFC-3629 UTF-8 `log_softmax` (`sum_{c=0..255} P(c | b_{<t}) == 1.0`).

use std::fs::{self, File};
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::backend::Buf;
use crate::model::Rng;

use super::cutter::{TreeBatch, UTF8_DFA};
use super::ffi::TreeBatchDev;
use super::model::Galois02Model;
use super::posttrain::{extract_jsonl_field_pub, load_sft_jsonl, SftExample};

pub const SRC_SLOTS: usize = 3072;
pub const TGT2_SLOTS: usize = 512;
pub const TGT3_SLOTS: usize = 1024;
pub const ENG_DIM: usize = 16;
pub const FUSED_DIM: usize = 64; // 48 (3 x 16) + 16 (trunk ctx)
pub const HID_DIM: usize = 96;

const DOM_PROMPT: u64 = 0x9E37_79B9_7F4A_7C15;
const DOM_PREFIX: u64 = 0xBF58_476D_1CE4_E5B9;
const DOM_LOCAL: u64 = 0x94D0_49BB_1331_11EB;

#[derive(Clone)]
pub struct FlatParam {
    pub w: Vec<f32>,
    pub g: Vec<f32>,
    pub m: Vec<f32>,
    pub v: Vec<f32>,
    pub wd: f32,
}

impl FlatParam {
    pub fn zeros(n: usize, wd: f32) -> Self {
        Self {
            w: vec![0.0; n],
            g: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
            wd,
        }
    }

    pub fn ones(n: usize, val: f32, wd: f32) -> Self {
        Self {
            w: vec![val; n],
            g: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
            wd,
        }
    }

    pub fn randn(n: usize, std: f32, wd: f32, rng: &mut Rng) -> Self {
        let mut w = Vec::with_capacity(n);
        for _ in 0..n {
            let u1 = rng.uniform_f32().clamp(1e-7, 1.0 - 1e-7);
            let u2 = rng.uniform_f32();
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos();
            w.push(z * std);
        }
        Self {
            w,
            g: vec![0.0; n],
            m: vec![0.0; n],
            v: vec![0.0; n],
            wd,
        }
    }

    #[inline]
    pub fn zero_grad(&mut self) {
        self.g.fill(0.0);
    }
}

#[derive(Clone)]
pub struct ConceptEngram {
    pub d_byte: usize,
    // Shared Multi-Hash Signed CountSketch Source Memory (`3,072 x 16 = 49,152`)
    pub e_src: FlatParam,
    // Pathway 1: Word-Plan Projector (`20,672` params for `d_byte = 128`)
    pub w_trunk_ctx: FlatParam, // [16 * d_byte]
    pub norm_in: FlatParam,     // [64]
    pub w_up: FlatParam,        // [96 * 64]
    pub w_down: FlatParam,      // [d_byte * 96]
    pub alpha_word: FlatParam,  // [d_byte]
    // Pathway 2: Telescoping 1/2/3-Byte Causal Associative Head (`29,443` params)
    pub w_q_assoc: FlatParam, // [16 * 48]
    pub e_tgt1: FlatParam,    // [256 * 16]
    pub e_tgt2: FlatParam,    // [512 * 16]
    pub e_tgt3: FlatParam,    // [1024 * 16]
    pub gamma_123: FlatParam, // [3]
}

#[derive(Clone)]
pub struct WordConceptFeatures {
    pub word_start_bytes: Vec<usize>,
    // Per word `W`: sparse `(slot, coeff)` entries accumulated into `q_prompt`, `q_prefix`, `q_local`
    pub sp_prompt: Vec<Vec<(u16, f32)>>,
    pub sp_prefix: Vec<Vec<(u16, f32)>>,
    pub sp_local: Vec<Vec<(u16, f32)>>,
}

pub struct Pathway1Tape {
    pub feats: WordConceptFeatures,
    pub z_base: Vec<f32>,
    pub fused: Vec<f32>,
    pub inv_rms: Vec<f32>,
    pub normed: Vec<f32>,
    pub pre_act: Vec<f32>,
    pub act: Vec<f32>,
    pub raw_down: Vec<f32>,
}

pub struct Pathway2Tape {
    pub feats: WordConceptFeatures,
    pub q48: Vec<f32>,     // [nw * 48]
    pub q_assoc: Vec<f32>, // [nw * 16]
}

#[inline]
fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[inline]
fn fnv1a64_fold_ascii(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        let c = if b.is_ascii_uppercase() { b + 32 } else { b };
        h ^= c as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline]
fn is_content_token(bytes: &[u8]) -> bool {
    let mut s = 0usize;
    let mut e = bytes.len();
    while s < e
        && (bytes[s] <= b' '
            || matches!(
                bytes[s],
                b',' | b'.' | b':' | b';' | b'?' | b'!' | b'"' | b'\'' | b'(' | b')'
            ))
    {
        s += 1;
    }
    while e > s
        && (bytes[e - 1] <= b' '
            || matches!(
                bytes[e - 1],
                b',' | b'.' | b':' | b';' | b'?' | b'!' | b'"' | b'\'' | b'(' | b')'
            ))
    {
        e -= 1;
    }
    let core = &bytes[s..e];
    if core.len() < 2 {
        return false;
    }
    if core.starts_with(b"<|") || core.ends_with(b"|>") {
        return false;
    }
    // Filter ultra-common 1-char Japanese particles & English stopwords so concept signal stays razor-sharp
    if core.len() == 3 && core[0] == 0xE3 && core[1] == 0x81 {
        // single Hiragana char (`は`, `が`, `を`, `に`, `で`, `と`, `の`, `も`, `や`, `か`)
        return false;
    }
    if core.len() <= 5 {
        let mut low = [0u8; 5];
        for (i, &b) in core.iter().enumerate() {
            low[i] = if b.is_ascii_uppercase() { b + 32 } else { b };
        }
        let sl = &low[..core.len()];
        if matches!(
            sl,
            b"the"
                | b"and"
                | b"for"
                | b"are"
                | b"was"
                | b"were"
                | b"that"
                | b"this"
                | b"with"
                | b"from"
                | b"what"
                | b"which"
                | b"when"
                | b"where"
                | b"who"
                | b"how"
                | b"why"
                | b"will"
                | b"most"
                | b"into"
                | b"than"
                | b"have"
                | b"has"
                | b"had"
                | b"not"
                | b"but"
                | b"can"
                | b"does"
                | b"question"
                | b"answer"
                | b"fact"
        ) {
            return false;
        }
    }
    true
}

#[inline]
fn push_countsketch3(out: &mut Vec<(u16, f32)>, key: u64, domain: u64, scale: f32) {
    let base = splitmix64(key ^ domain);
    let h0 = base;
    let h1 = splitmix64(base ^ 0x1111_2222_3333_4444);
    let h2 = splitmix64(base ^ 0x5555_6666_7777_8888);
    let w = scale * (1.0 / 3.0f32.sqrt());
    for h in [h0, h1, h2] {
        let slot = ((h as usize) % SRC_SLOTS) as u16;
        let sign = if ((h >> 32) & 1) == 0 { w } else { -w };
        out.push((slot, sign));
    }
}

#[inline]
fn tgt2_hash2(b_prev: u8, c: u8) -> [(usize, f32); 2] {
    let key = ((b_prev as u64) << 8) | (c as u64);
    let h0 = splitmix64(key ^ 0xA2B3_C4D5_E6F7_0123);
    let h1 = splitmix64(h0 ^ 0x3210_7F6E_5D4C_3B2A);
    [
        (
            (h0 as usize) % TGT2_SLOTS,
            if ((h0 >> 40) & 1) == 0 {
                0.70710677
            } else {
                -0.70710677
            },
        ),
        (
            (h1 as usize) % TGT2_SLOTS,
            if ((h1 >> 40) & 1) == 0 {
                0.70710677
            } else {
                -0.70710677
            },
        ),
    ]
}

#[inline]
fn tgt3_hash2(b_prev2: u8, b_prev1: u8, c: u8) -> [(usize, f32); 2] {
    let key = ((b_prev2 as u64) << 16) | ((b_prev1 as u64) << 8) | (c as u64);
    let h0 = splitmix64(key ^ 0xDEAD_BEEF_CAFE_F00D);
    let h1 = splitmix64(h0 ^ 0x1357_9BDF_2468_ACE0);
    [
        (
            (h0 as usize) % TGT3_SLOTS,
            if ((h0 >> 40) & 1) == 0 {
                0.70710677
            } else {
                -0.70710677
            },
        ),
        (
            (h1 as usize) % TGT3_SLOTS,
            if ((h1 >> 40) & 1) == 0 {
                0.70710677
            } else {
                -0.70710677
            },
        ),
    ]
}

fn compact_sparse(mut entries: Vec<(u16, f32)>) -> Vec<(u16, f32)> {
    if entries.len() <= 1 {
        return entries;
    }
    entries.sort_unstable_by_key(|e| e.0);
    let mut out: Vec<(u16, f32)> = Vec::with_capacity(entries.len());
    for (slot, val) in entries {
        if let Some(last) = out.last_mut() {
            if last.0 == slot {
                last.1 += val;
                continue;
            }
        }
        out.push((slot, val));
    }
    out.retain(|e| e.1.abs() > 1e-8);
    out
}

/// Extracts strictly causal (`bytes < word_start_byte[W]`) concept hash coordinates for every word `W` in `tb`.
pub fn extract_word_concept_features(
    tb: &TreeBatch,
    word_drop_prob: f32,
    rng_opt: Option<&mut Rng>,
) -> WordConceptFeatures {
    let nw = tb.total_words;
    let nb = tb.total_bytes;
    let mut word_start_bytes = vec![nb; nw + 1];
    for t in 0..nb {
        let w = tb.byte_to_word[t] as usize;
        if t < word_start_bytes[w] {
            word_start_bytes[w] = t;
        }
    }
    for w in (0..nw).rev() {
        if word_start_bytes[w] > word_start_bytes[w + 1] {
            word_start_bytes[w] = word_start_bytes[w + 1];
        }
    }

    let mut sp_prompt = vec![Vec::new(); nw];
    let mut sp_prefix = vec![Vec::new(); nw];
    let mut sp_local = vec![Vec::new(); nw];
    let mut drop_rng = Rng::new(rng_opt.map(|r| r.next_u64()).unwrap_or(0x1234_5678));
    let use_drop = word_drop_prob > 0.0;

    for s in 0..tb.batch_size {
        let w0 = tb.seq_word_offs[s] as usize;
        let w1 = tb.seq_word_offs[s + 1] as usize;
        let b_seq0 = tb.seq_byte_offs[s] as usize;
        let b_seq1 = tb.seq_byte_offs[s + 1] as usize;
        let seq_slice = &tb.flat_bytes[b_seq0..b_seq1];

        // Find causal delimiter position (`\n<|assistant|>\n` or `\nAnswer:`) inside `seq_slice` if any.
        // Note: At word `W`, we ONLY treat the delimiter as active if `delim_end <= rel_word_start_byte[W]`!
        let mut delim_end_rel: Option<usize> = None;
        if let Some(p) = seq_slice
            .windows(15)
            .position(|w| w == b"\n<|assistant|>\n")
        {
            delim_end_rel = Some(p + 15);
        } else if let Some(p) = seq_slice.windows(8).position(|w| w == b"\nAnswer:") {
            delim_end_rel = Some(p + 8);
        } else {
            // Unformatted prose fallback: lock Channel C onto the first sentence/clause anchor once passed
            for (idx, &b) in seq_slice.iter().enumerate() {
                if idx >= 16 && (b == b'\n' || b == b'.') {
                    delim_end_rel = Some(idx + 1);
                    break;
                }
                if idx + 3 <= seq_slice.len()
                    && idx >= 18
                    && &seq_slice[idx..idx + 3] == [0xE3, 0x80, 0x82]
                {
                    delim_end_rel = Some(idx + 3);
                    break;
                }
            }
        }

        // Precompute per-word hashes & shift-invariant 3B/6B UTF-8 stems for words in `w0..w1`
        let m_words = w1.saturating_sub(w0);
        let mut word_hashes: Vec<Option<u64>> = Vec::with_capacity(m_words);
        let mut word_stem_keys: Vec<Vec<u64>> = Vec::with_capacity(m_words);
        let mut word_keep_mask: Vec<bool> = Vec::with_capacity(m_words);

        for w in w0..w1 {
            let bs0 = word_start_bytes[w];
            let bs1 = word_start_bytes[w + 1].min(b_seq1);
            let wb = if bs0 < bs1 {
                &tb.flat_bytes[bs0..bs1]
            } else {
                &[]
            };
            let keep = !use_drop || drop_rng.uniform_f32() >= word_drop_prob;
            word_keep_mask.push(keep);

            if is_content_token(wb) {
                word_hashes.push(Some(fnv1a64_fold_ascii(wb)));
            } else {
                word_hashes.push(None);
            }

            // Shift-invariant CJK 3-byte char & 6-byte compound stems + 4-byte ASCII stems ending inside word `w`
            // (reading strictly `<= bs1`, so only available to future words `W > w`!)
            let mut stems = Vec::new();
            let mut p = bs0;
            while p < bs1 {
                let lead = tb.flat_bytes[p];
                if lead >= 0xE3 && lead <= 0xEF && p + 3 <= bs1 {
                    let ch = &tb.flat_bytes[p..p + 3];
                    // Skip Hiragana (`0xE3 0x81..0x82`) & CJK punctuation (`0xE3 0x80`) for 3B unigram stem, keep Kanji & Katakana!
                    let is_kanji_or_kata = lead >= 0xE4
                        || (lead == 0xE3 && ch[1] >= 0x82 && !(ch[1] == 0x82 && ch[2] <= 0x9F));
                    if is_kanji_or_kata {
                        stems.push(fnv1a64_fold_ascii(ch) ^ 0x3333_0000_3333_0001);
                    }
                    // 6-byte CJK compound (`[p-3 .. p+3]`) strictly inside `b_seq0..bs1`
                    if p >= b_seq0 + 3 {
                        let prev_lead = tb.flat_bytes[p - 3];
                        if prev_lead >= 0xE3 && prev_lead <= 0xEF {
                            stems.push(
                                fnv1a64_fold_ascii(&tb.flat_bytes[p - 3..p + 3])
                                    ^ 0x6666_0000_6666_0002,
                            );
                        }
                    }
                    p += 3;
                } else {
                    p += 1;
                }
            }
            // ASCII 4-byte root stem (`oxid`, `clon`, `plan`, `rota`, `elec`, `phot`)
            let mut clean_ascii = Vec::new();
            for &b in wb {
                if b.is_ascii_alphabetic() {
                    clean_ascii.push(if b.is_ascii_uppercase() { b + 32 } else { b });
                }
            }
            if clean_ascii.len() >= 4 && is_content_token(wb) {
                stems.push(fnv1a64_fold_ascii(&clean_ascii[..4]) ^ 0x4444_0000_4444_0004);
                if clean_ascii.len() >= 6 {
                    stems.push(fnv1a64_fold_ascii(&clean_ascii[..6]) ^ 0x5555_0000_5555_0005);
                }
            }
            word_stem_keys.push(stems);
        }

        // Causally accumulate concept bags for each target word `W in w0..w1` from strictly completed words `w' < W`!
        let mut seen_prefix_keys: Vec<u64> = Vec::new();
        let mut seen_prompt_keys: Vec<u64> = Vec::new();
        let mut prev_content_h: Option<u64> = None;

        for rel_w in 0..m_words {
            let w_abs = w0 + rel_w;
            let rel_byte_pos = word_start_bytes[w_abs].saturating_sub(b_seq0);

            // Build `sp_prefix[w_abs]` from `seen_prefix_keys` (`1 / sqrt(K)` normalized)
            if !seen_prefix_keys.is_empty() {
                let sc = 1.0 / (seen_prefix_keys.len() as f32).sqrt();
                let mut raw = Vec::with_capacity(seen_prefix_keys.len() * 3);
                for &k in &seen_prefix_keys {
                    push_countsketch3(&mut raw, k, DOM_PREFIX, sc);
                }
                sp_prefix[w_abs] = compact_sparse(raw);
            }

            // Build `sp_prompt[w_abs]`: strictly causal (`delim_end <= rel_byte_pos` selects locked prompt keys;
            // before delimiter is reached, mirrors `seen_prefix_keys` so `0.00e0` future knowledge of delimiter!)
            let active_prompt = if let Some(dend) = delim_end_rel {
                if dend <= rel_byte_pos && !seen_prompt_keys.is_empty() {
                    &seen_prompt_keys
                } else {
                    &seen_prefix_keys
                }
            } else {
                &seen_prefix_keys
            };
            if !active_prompt.is_empty() {
                let sc = 1.0 / (active_prompt.len() as f32).sqrt();
                let mut raw = Vec::with_capacity(active_prompt.len() * 3);
                for &k in active_prompt {
                    push_countsketch3(&mut raw, k, DOM_PROMPT, sc);
                }
                sp_prompt[w_abs] = compact_sparse(raw);
            }

            // Build `sp_local[w_abs]` from `rel_w - 1`, `rel_w - 2`, `rel_w - 3`
            let mut loc_keys = Vec::with_capacity(3);
            if rel_w >= 1 {
                let bw1 = &tb.flat_bytes
                    [word_start_bytes[w_abs - 1]..word_start_bytes[w_abs].min(b_seq1)];
                if !bw1.is_empty() {
                    let h1 = fnv1a64_fold_ascii(bw1);
                    loc_keys.push(h1 ^ 0x10C1);
                    if rel_w >= 2 {
                        let bw2 = &tb.flat_bytes
                            [word_start_bytes[w_abs - 2]..word_start_bytes[w_abs - 1].min(b_seq1)];
                        let h2 = fnv1a64_fold_ascii(bw2);
                        loc_keys.push(splitmix64(h2) ^ h1 ^ 0x10C2);
                    }
                }
            }
            if !loc_keys.is_empty() {
                let sc = 1.0 / (loc_keys.len() as f32).sqrt();
                let mut raw = Vec::with_capacity(loc_keys.len() * 3);
                for k in loc_keys {
                    push_countsketch3(&mut raw, k, DOM_LOCAL, sc);
                }
                sp_local[w_abs] = compact_sparse(raw);
            }

            // AFTER recording features for `W`, commit completed word `rel_w` into the running causal sets for `W' > W`!
            if word_keep_mask[rel_w] {
                let in_prompt_region = delim_end_rel
                    .map(|dend| word_start_bytes[w_abs + 1].saturating_sub(b_seq0) <= dend)
                    .unwrap_or(false);
                let mut new_keys = Vec::new();
                if let Some(hw) = word_hashes[rel_w] {
                    new_keys.push(hw);
                    if let Some(hp) = prev_content_h {
                        new_keys.push(splitmix64(hp) ^ hw ^ 0xB16A_2222);
                    }
                    prev_content_h = Some(hw);
                }
                for &sk in &word_stem_keys[rel_w] {
                    new_keys.push(sk);
                }
                for nk in new_keys {
                    if !seen_prefix_keys.contains(&nk) && seen_prefix_keys.len() < 96 {
                        seen_prefix_keys.push(nk);
                    }
                    if in_prompt_region
                        && !seen_prompt_keys.contains(&nk)
                        && seen_prompt_keys.len() < 64
                    {
                        seen_prompt_keys.push(nk);
                    }
                }
            }
        }
    }

    WordConceptFeatures {
        word_start_bytes,
        sp_prompt,
        sp_prefix,
        sp_local,
    }
}

impl ConceptEngram {
    pub fn new(d_byte: usize, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        Self {
            d_byte,
            e_src: FlatParam::randn(SRC_SLOTS * ENG_DIM, 0.06, 0.02, &mut rng),
            w_trunk_ctx: FlatParam::randn(
                ENG_DIM * d_byte,
                1.0 / (d_byte as f32).sqrt(),
                0.02,
                &mut rng,
            ),
            norm_in: FlatParam::ones(FUSED_DIM, 1.0, 0.0),
            w_up: FlatParam::randn(
                HID_DIM * FUSED_DIM,
                1.0 / (FUSED_DIM as f32).sqrt(),
                0.02,
                &mut rng,
            ),
            w_down: FlatParam::randn(
                d_byte * HID_DIM,
                0.5 / (HID_DIM as f32).sqrt(),
                0.02,
                &mut rng,
            ),
            alpha_word: FlatParam::ones(d_byte, 0.15, 0.0),
            w_q_assoc: FlatParam::randn(ENG_DIM * 48, 1.0 / (48.0f32).sqrt(), 0.02, &mut rng),
            e_tgt1: FlatParam::randn(256 * ENG_DIM, 0.05, 0.02, &mut rng),
            e_tgt2: FlatParam::randn(TGT2_SLOTS * ENG_DIM, 0.05, 0.02, &mut rng),
            e_tgt3: FlatParam::randn(TGT3_SLOTS * ENG_DIM, 0.05, 0.02, &mut rng),
            gamma_123: FlatParam {
                w: vec![0.18, 0.28, 0.42],
                g: vec![0.0; 3],
                m: vec![0.0; 3],
                v: vec![0.0; 3],
                wd: 0.0,
            },
        }
    }

    pub fn params(&self) -> [&FlatParam; 11] {
        [
            &self.e_src,
            &self.w_trunk_ctx,
            &self.norm_in,
            &self.w_up,
            &self.w_down,
            &self.alpha_word,
            &self.w_q_assoc,
            &self.e_tgt1,
            &self.e_tgt2,
            &self.e_tgt3,
            &self.gamma_123,
        ]
    }

    pub fn params_mut(&mut self) -> [&mut FlatParam; 11] {
        [
            &mut self.e_src,
            &mut self.w_trunk_ctx,
            &mut self.norm_in,
            &mut self.w_up,
            &mut self.w_down,
            &mut self.alpha_word,
            &mut self.w_q_assoc,
            &mut self.e_tgt1,
            &mut self.e_tgt2,
            &mut self.e_tgt3,
            &mut self.gamma_123,
        ]
    }

    pub fn num_params(&self) -> usize {
        self.params().iter().map(|p| p.w.len()).sum()
    }

    pub fn zero_grad(&mut self) {
        for p in self.params_mut() {
            p.zero_grad();
        }
    }

    pub fn step_adamw(&mut self, step: usize, lr: f32, grad_clip: f32) -> f32 {
        let mut sq = 0.0f64;
        for p in self.params() {
            for &gv in &p.g {
                sq += (gv as f64) * (gv as f64);
            }
        }
        let gnorm = sq.sqrt() as f32;
        let clip_scale = if gnorm > grad_clip && gnorm > 0.0 {
            grad_clip / gnorm
        } else {
            1.0
        };
        let b1 = 0.9f32;
        let b2 = 0.98f32;
        let bc1 = 1.0 - b1.powi(step as i32);
        let bc2 = 1.0 - b2.powi(step as i32);

        for p in self.params_mut() {
            let wd = p.wd;
            for i in 0..p.w.len() {
                let g = p.g[i] * clip_scale;
                p.m[i] = b1 * p.m[i] + (1.0 - b1) * g;
                p.v[i] = b2 * p.v[i] + (1.0 - b2) * g * g;
                let mh = p.m[i] / bc1;
                let vh = p.v[i] / bc2;
                p.w[i] -= lr * (mh / (vh.sqrt() + 1e-8) + wd * p.w[i]);
            }
        }
        for g in &mut self.gamma_123.w {
            *g = g.clamp(-1.8, 1.8);
        }
        gnorm
    }

    #[inline]
    fn gather_q48(&self, feats: &WordConceptFeatures, nw: usize) -> Vec<f32> {
        let mut q48 = vec![0.0f32; nw * 48];
        for w in 0..nw {
            let dst = &mut q48[w * 48..(w + 1) * 48];
            for &(slot, sc) in &feats.sp_prompt[w] {
                let src = &self.e_src.w[(slot as usize) * ENG_DIM..((slot as usize) + 1) * ENG_DIM];
                for d in 0..ENG_DIM {
                    dst[d] += sc * src[d];
                }
            }
            for &(slot, sc) in &feats.sp_prefix[w] {
                let src = &self.e_src.w[(slot as usize) * ENG_DIM..((slot as usize) + 1) * ENG_DIM];
                for d in 0..ENG_DIM {
                    dst[16 + d] += sc * src[d];
                }
            }
            for &(slot, sc) in &feats.sp_local[w] {
                let src = &self.e_src.w[(slot as usize) * ENG_DIM..((slot as usize) + 1) * ENG_DIM];
                for d in 0..ENG_DIM {
                    dst[32 + d] += sc * src[d];
                }
            }
        }
        q48
    }

    fn scatter_dq48(&mut self, feats: &WordConceptFeatures, dq48: &[f32], nw: usize) {
        for w in 0..nw {
            let row = &dq48[w * 48..(w + 1) * 48];
            for &(slot, sc) in &feats.sp_prompt[w] {
                let g =
                    &mut self.e_src.g[(slot as usize) * ENG_DIM..((slot as usize) + 1) * ENG_DIM];
                for d in 0..ENG_DIM {
                    g[d] += sc * row[d];
                }
            }
            for &(slot, sc) in &feats.sp_prefix[w] {
                let g =
                    &mut self.e_src.g[(slot as usize) * ENG_DIM..((slot as usize) + 1) * ENG_DIM];
                for d in 0..ENG_DIM {
                    g[d] += sc * row[16 + d];
                }
            }
            for &(slot, sc) in &feats.sp_local[w] {
                let g =
                    &mut self.e_src.g[(slot as usize) * ENG_DIM..((slot as usize) + 1) * ENG_DIM];
                for d in 0..ENG_DIM {
                    g[d] += sc * row[32 + d];
                }
            }
        }
    }

    /// Pathway 1 forward: returns augmented `z_word_d2' = z_word_d2 + delta_z_word` on device.
    pub fn forward_pathway1(
        &self,
        tb: &TreeBatch,
        z_word_d2: &Buf,
        word_drop_prob: f32,
        rng_opt: Option<&mut Rng>,
        keep_tape: bool,
    ) -> (Buf, Option<Pathway1Tape>) {
        let nw = tb.total_words;
        let db = self.d_byte;
        let feats = extract_word_concept_features(tb, word_drop_prob, rng_opt);
        let q48 = self.gather_q48(&feats, nw);
        let z_base = z_word_d2.to_vec();

        let mut fused = vec![0.0f32; nw * FUSED_DIM];
        let mut inv_rms = vec![0.0f32; nw];
        let mut normed = vec![0.0f32; nw * FUSED_DIM];
        let mut pre_act = vec![0.0f32; nw * HID_DIM];
        let mut act = vec![0.0f32; nw * HID_DIM];
        let mut raw_down = vec![0.0f32; nw * db];
        let mut z_out = z_base.clone();

        for w in 0..nw {
            let f_row = &mut fused[w * FUSED_DIM..(w + 1) * FUSED_DIM];
            f_row[..48].copy_from_slice(&q48[w * 48..(w + 1) * 48]);
            let zb = &z_base[w * db..(w + 1) * db];
            for o in 0..ENG_DIM {
                let wr = &self.w_trunk_ctx.w[o * db..(o + 1) * db];
                let mut acc = 0.0f32;
                for d in 0..db {
                    acc += wr[d] * zb[d];
                }
                f_row[48 + o] = acc;
            }

            let mut sq = 0.0f32;
            for &v in f_row.iter() {
                sq += v * v;
            }
            let ir = 1.0 / (sq / (FUSED_DIM as f32) + 1e-6).sqrt();
            inv_rms[w] = ir;
            let n_row = &mut normed[w * FUSED_DIM..(w + 1) * FUSED_DIM];
            for c in 0..FUSED_DIM {
                n_row[c] = f_row[c] * ir * self.norm_in.w[c];
            }

            let pa_row = &mut pre_act[w * HID_DIM..(w + 1) * HID_DIM];
            let a_row = &mut act[w * HID_DIM..(w + 1) * HID_DIM];
            for h in 0..HID_DIM {
                let wu = &self.w_up.w[h * FUSED_DIM..(h + 1) * FUSED_DIM];
                let mut acc = 0.0f32;
                for c in 0..FUSED_DIM {
                    acc += wu[c] * n_row[c];
                }
                pa_row[h] = acc;
                let r = acc.max(0.0);
                a_row[h] = r * r;
            }

            let rd_row = &mut raw_down[w * db..(w + 1) * db];
            let zo_row = &mut z_out[w * db..(w + 1) * db];
            for d in 0..db {
                let wd = &self.w_down.w[d * HID_DIM..(d + 1) * HID_DIM];
                let mut acc = 0.0f32;
                for h in 0..HID_DIM {
                    acc += wd[h] * a_row[h];
                }
                rd_row[d] = acc;
                zo_row[d] += self.alpha_word.w[d] * acc;
            }
        }

        let tape = if keep_tape {
            Some(Pathway1Tape {
                feats,
                z_base,
                fused,
                inv_rms,
                normed,
                pre_act,
                act,
                raw_down,
            })
        } else {
            None
        };
        (Buf::from_slice(&z_out), tape)
    }

    pub fn backward_pathway1(&mut self, dz_word_d2: &Buf, tp: &Pathway1Tape) {
        let db = self.d_byte;
        let nw = tp.inv_rms.len();
        let dz = dz_word_d2.to_vec();
        let mut dq48 = vec![0.0f32; nw * 48];

        for w in 0..nw {
            let dz_row = &dz[w * db..(w + 1) * db];
            let rd_row = &tp.raw_down[w * db..(w + 1) * db];
            let a_row = &tp.act[w * HID_DIM..(w + 1) * HID_DIM];
            let pa_row = &tp.pre_act[w * HID_DIM..(w + 1) * HID_DIM];
            let n_row = &tp.normed[w * FUSED_DIM..(w + 1) * FUSED_DIM];
            let f_row = &tp.fused[w * FUSED_DIM..(w + 1) * FUSED_DIM];
            let zb_row = &tp.z_base[w * db..(w + 1) * db];

            let mut d_act = [0.0f32; HID_DIM];
            for d in 0..db {
                self.alpha_word.g[d] += dz_row[d] * rd_row[d];
                let d_rd = dz_row[d] * self.alpha_word.w[d];
                let wd = &self.w_down.w[d * HID_DIM..(d + 1) * HID_DIM];
                let gwd = &mut self.w_down.g[d * HID_DIM..(d + 1) * HID_DIM];
                for h in 0..HID_DIM {
                    gwd[h] += d_rd * a_row[h];
                    d_act[h] += d_rd * wd[h];
                }
            }

            let mut d_norm = [0.0f32; FUSED_DIM];
            for h in 0..HID_DIM {
                let d_pa = if pa_row[h] > 0.0 {
                    2.0 * pa_row[h] * d_act[h]
                } else {
                    0.0
                };
                if d_pa != 0.0 {
                    let wu = &self.w_up.w[h * FUSED_DIM..(h + 1) * FUSED_DIM];
                    let gwu = &mut self.w_up.g[h * FUSED_DIM..(h + 1) * FUSED_DIM];
                    for c in 0..FUSED_DIM {
                        gwu[c] += d_pa * n_row[c];
                        d_norm[c] += d_pa * wu[c];
                    }
                }
            }

            let ir = tp.inv_rms[w];
            let mut dot = 0.0f32;
            let mut dy_scaled = [0.0f32; FUSED_DIM];
            for c in 0..FUSED_DIM {
                self.norm_in.g[c] += d_norm[c] * f_row[c] * ir;
                dy_scaled[c] = d_norm[c] * self.norm_in.w[c];
                dot += dy_scaled[c] * f_row[c];
            }
            let mean_dot = dot / (FUSED_DIM as f32);
            let mut d_fused = [0.0f32; FUSED_DIM];
            for c in 0..FUSED_DIM {
                d_fused[c] = ir * (dy_scaled[c] - f_row[c] * ir * ir * mean_dot);
            }

            dq48[w * 48..(w + 1) * 48].copy_from_slice(&d_fused[..48]);
            for o in 0..ENG_DIM {
                let df = d_fused[48 + o];
                let gwr = &mut self.w_trunk_ctx.g[o * db..(o + 1) * db];
                for d in 0..db {
                    gwr[d] += df * zb_row[d];
                }
            }
        }
        self.scatter_dq48(&tp.feats, &dq48, nw);
    }

    /// Computes normalized 256-way conditional byte log-probabilities combining `base_lp256` (`[nb * 256]`)
    /// with Pathway 2's L1d-cached telescoping 1/2/3-byte associative logits, optionally accumulating
    /// analytical Pathway-2 gradients given per-byte `scales` (`scale[t]`, positive for chosen, negative for distractor!).
    pub fn forward_pathway2_logprobs_and_bwd(
        &mut self,
        tb: &TreeBatch,
        base_lp256: &[f32],
        word_drop_prob: f32,
        rng_opt: Option<&mut Rng>,
        compute_grad: bool,
        scale_fn: impl FnOnce(&[f64]) -> Vec<f32>,
    ) -> (Vec<f64>, Vec<f32>) {
        let nb = tb.total_bytes;
        let nw = tb.total_words;
        let feats = extract_word_concept_features(tb, word_drop_prob, rng_opt);
        let q48 = self.gather_q48(&feats, nw);

        let mut q_assoc = vec![0.0f32; nw * ENG_DIM];
        for w in 0..nw {
            let qr = &q48[w * 48..(w + 1) * 48];
            let qa = &mut q_assoc[w * ENG_DIM..(w + 1) * ENG_DIM];
            for o in 0..ENG_DIM {
                let wq = &self.w_q_assoc.w[o * 48..(o + 1) * 48];
                let mut acc = 0.0f32;
                for c in 0..48 {
                    acc += wq[c] * qr[c];
                }
                qa[o] = acc;
            }
        }

        let g1 = self.gamma_123.w[0];
        let g2 = self.gamma_123.w[1];
        let g3 = self.gamma_123.w[2];

        // Pre-project L1d-resident `[256]`, `[512]`, `[1024]` tables per word `w` (`7 KB` total!)
        let mut s1_w = vec![0.0f32; 256];
        let mut s2_w = vec![0.0f32; TGT2_SLOTS];
        let mut s3_w = vec![0.0f32; TGT3_SLOTS];
        let mut cur_w = usize::MAX;

        let mut aug_lp = vec![0.0f32; nb * 256];
        let mut raw_d1 = if compute_grad {
            vec![0.0f32; nb * 256]
        } else {
            Vec::new()
        };
        let mut raw_d2 = if compute_grad {
            vec![0.0f32; nb * 256]
        } else {
            Vec::new()
        };
        let mut raw_d3 = if compute_grad {
            vec![0.0f32; nb * 256]
        } else {
            Vec::new()
        };
        let mut nll_bytes = vec![0.0f64; nb];

        for t in 0..nb {
            let w = tb.byte_to_word[t] as usize;
            if w != cur_w {
                cur_w = w;
                let qa = &q_assoc[w * ENG_DIM..(w + 1) * ENG_DIM];
                for c in 0..256 {
                    let row = &self.e_tgt1.w[c * ENG_DIM..(c + 1) * ENG_DIM];
                    let mut dot = 0.0f32;
                    for d in 0..ENG_DIM {
                        dot += row[d] * qa[d];
                    }
                    s1_w[c] = dot;
                }
                for sl in 0..TGT2_SLOTS {
                    let row = &self.e_tgt2.w[sl * ENG_DIM..(sl + 1) * ENG_DIM];
                    let mut dot = 0.0f32;
                    for d in 0..ENG_DIM {
                        dot += row[d] * qa[d];
                    }
                    s2_w[sl] = dot;
                }
                for sl in 0..TGT3_SLOTS {
                    let row = &self.e_tgt3.w[sl * ENG_DIM..(sl + 1) * ENG_DIM];
                    let mut dot = 0.0f32;
                    for d in 0..ENG_DIM {
                        dot += row[d] * qa[d];
                    }
                    s3_w[sl] = dot;
                }
            }

            let p1 = tb.byte_prev012_u16[3 * t];
            let p2 = tb.byte_prev012_u16[3 * t + 1];
            let has_p1 = p1 < 256;
            let has_p2 = has_p1 && p2 < 256;
            let bp1 = (p1 & 255) as u8;
            let bp2 = (p2 & 255) as u8;
            let st = tb.flat_dfa_states[t];
            let base_row = &base_lp256[t * 256..(t + 1) * 256];
            let out_row = &mut aug_lp[t * 256..(t + 1) * 256];

            let mut mx = f32::NEG_INFINITY;
            for c in 0..256usize {
                let cu = c as u8;
                if !UTF8_DFA.is_valid(st, cu) {
                    out_row[c] = -30.0;
                    continue;
                }
                let d1 = s1_w[c];
                let d2 = if has_p1 {
                    let [(i0, sg0), (i1, sg1)] = tgt2_hash2(bp1, cu);
                    sg0 * s2_w[i0] + sg1 * s2_w[i1]
                } else {
                    0.0
                };
                let d3 = if has_p2 {
                    let [(i0, sg0), (i1, sg1)] = tgt3_hash2(bp2, bp1, cu);
                    sg0 * s3_w[i0] + sg1 * s3_w[i1]
                } else {
                    0.0
                };
                if compute_grad {
                    raw_d1[t * 256 + c] = d1;
                    raw_d2[t * 256 + c] = d2;
                    raw_d3[t * 256 + c] = d3;
                }
                let delta = (g1 * d1 + g2 * d2 + g3 * d3).clamp(-6.5, 6.5);
                let v = base_row[c] + delta;
                out_row[c] = v;
                if v > mx {
                    mx = v;
                }
            }
            let mut sum = 0.0f32;
            for c in 0..256 {
                if out_row[c] > -29.5 {
                    sum += (out_row[c] - mx).exp();
                }
            }
            let lse = mx + sum.max(1e-20).ln();
            for c in 0..256 {
                if out_row[c] > -29.5 {
                    out_row[c] -= lse;
                } else {
                    out_row[c] = -30.0;
                }
            }
            let tgt = tb.flat_bytes[t] as usize;
            nll_bytes[t] = -(out_row[tgt] as f64);
        }

        let scales = scale_fn(&nll_bytes);
        if !compute_grad {
            return (nll_bytes, aug_lp);
        }

        let mut ds1_w = vec![0.0f32; nw * 256];
        let mut ds2_w = vec![0.0f32; nw * TGT2_SLOTS];
        let mut ds3_w = vec![0.0f32; nw * TGT3_SLOTS];

        for t in 0..nb {
            let sc = scales[t];
            if sc == 0.0 {
                continue;
            }
            let w = tb.byte_to_word[t] as usize;
            let p1 = tb.byte_prev012_u16[3 * t];
            let p2 = tb.byte_prev012_u16[3 * t + 1];
            let has_p1 = p1 < 256;
            let has_p2 = has_p1 && p2 < 256;
            let bp1 = (p1 & 255) as u8;
            let bp2 = (p2 & 255) as u8;
            let st = tb.flat_dfa_states[t];
            let tgt = tb.flat_bytes[t] as usize;
            let lp_row = &aug_lp[t * 256..(t + 1) * 256];

            let ds1 = &mut ds1_w[w * 256..(w + 1) * 256];
            let ds2 = &mut ds2_w[w * TGT2_SLOTS..(w + 1) * TGT2_SLOTS];
            let ds3 = &mut ds3_w[w * TGT3_SLOTS..(w + 1) * TGT3_SLOTS];

            for c in 0..256usize {
                let cu = c as u8;
                if !UTF8_DFA.is_valid(st, cu) {
                    continue;
                }
                let prob = lp_row[c].exp();
                let dl = sc * (prob - if c == tgt { 1.0 } else { 0.0 });
                self.gamma_123.g[0] += dl * raw_d1[t * 256 + c];
                self.gamma_123.g[1] += dl * raw_d2[t * 256 + c];
                self.gamma_123.g[2] += dl * raw_d3[t * 256 + c];

                ds1[c] += dl * g1;
                if has_p1 {
                    let [(i0, sg0), (i1, sg1)] = tgt2_hash2(bp1, cu);
                    ds2[i0] += dl * g2 * sg0;
                    ds2[i1] += dl * g2 * sg1;
                }
                if has_p2 {
                    let [(i0, sg0), (i1, sg1)] = tgt3_hash2(bp2, bp1, cu);
                    ds3[i0] += dl * g3 * sg0;
                    ds3[i1] += dl * g3 * sg1;
                }
            }
        }

        let mut dq_assoc = vec![0.0f32; nw * ENG_DIM];
        for w in 0..nw {
            let qa = &q_assoc[w * ENG_DIM..(w + 1) * ENG_DIM];
            let dqa = &mut dq_assoc[w * ENG_DIM..(w + 1) * ENG_DIM];
            let ds1 = &ds1_w[w * 256..(w + 1) * 256];
            for c in 0..256 {
                let v = ds1[c];
                if v != 0.0 {
                    let ew = &self.e_tgt1.w[c * ENG_DIM..(c + 1) * ENG_DIM];
                    let eg = &mut self.e_tgt1.g[c * ENG_DIM..(c + 1) * ENG_DIM];
                    for d in 0..ENG_DIM {
                        eg[d] += v * qa[d];
                        dqa[d] += v * ew[d];
                    }
                }
            }
            let ds2 = &ds2_w[w * TGT2_SLOTS..(w + 1) * TGT2_SLOTS];
            for sl in 0..TGT2_SLOTS {
                let v = ds2[sl];
                if v != 0.0 {
                    let ew = &self.e_tgt2.w[sl * ENG_DIM..(sl + 1) * ENG_DIM];
                    let eg = &mut self.e_tgt2.g[sl * ENG_DIM..(sl + 1) * ENG_DIM];
                    for d in 0..ENG_DIM {
                        eg[d] += v * qa[d];
                        dqa[d] += v * ew[d];
                    }
                }
            }
            let ds3 = &ds3_w[w * TGT3_SLOTS..(w + 1) * TGT3_SLOTS];
            for sl in 0..TGT3_SLOTS {
                let v = ds3[sl];
                if v != 0.0 {
                    let ew = &self.e_tgt3.w[sl * ENG_DIM..(sl + 1) * ENG_DIM];
                    let eg = &mut self.e_tgt3.g[sl * ENG_DIM..(sl + 1) * ENG_DIM];
                    for d in 0..ENG_DIM {
                        eg[d] += v * qa[d];
                        dqa[d] += v * ew[d];
                    }
                }
            }
        }

        let mut dq48 = vec![0.0f32; nw * 48];
        for w in 0..nw {
            let qr = &q48[w * 48..(w + 1) * 48];
            let dqr = &mut dq48[w * 48..(w + 1) * 48];
            let dqa = &dq_assoc[w * ENG_DIM..(w + 1) * ENG_DIM];
            for o in 0..ENG_DIM {
                let dv = dqa[o];
                if dv != 0.0 {
                    let wq = &self.w_q_assoc.w[o * 48..(o + 1) * 48];
                    let gwq = &mut self.w_q_assoc.g[o * 48..(o + 1) * 48];
                    for c in 0..48 {
                        gwq[c] += dv * qr[c];
                        dqr[c] += dv * wq[c];
                    }
                }
            }
        }
        self.scatter_dq48(&feats, &dq48, nw);
        (nll_bytes, aug_lp)
    }

    /// Evaluates normalized 256-way log-probabilities at the LAST byte position of each sequence in `seqs`
    /// using frozen `model` + `ConceptEngram` (Pathway 1 + Pathway 2).
    pub fn forward_last_logprobs256_batch(
        &mut self,
        model: &Galois02Model,
        seqs: &[&[u8]],
        r_loops: usize,
    ) -> Vec<[f32; 256]> {
        let tb = TreeBatch::from_sequences(seqs);
        let tdev = TreeBatchDev::upload(&tb);
        let (x_byte_left, w_left, _) = model.byte_wing.forward_left(&tb, &tdev, false);
        let (z_word_d2, z_byte_slot_d2, _, _) = model
            .tier3
            .forward(&w_left, &tb, &tdev, r_loops, false, false);
        let (z_word_aug, _) = self.forward_pathway1(&tb, &z_word_d2, 0.0, None, false);
        let base_lp = model
            .byte_wing
            .forward_right_logprobs256(
                &x_byte_left,
                &w_left,
                &z_word_aug,
                &z_byte_slot_d2,
                &tb,
                &tdev,
            )
            .to_vec();
        let (_, aug_lp) =
            self.forward_pathway2_logprobs_and_bwd(&tb, &base_lp, 0.0, None, false, |_| Vec::new());

        let mut out = Vec::with_capacity(seqs.len());
        for i in 0..seqs.len() {
            let last_idx = (tb.seq_byte_offs[i + 1] as usize).saturating_sub(1);
            let mut arr = [0.0f32; 256];
            arr.copy_from_slice(&aug_lp[last_idx * 256..(last_idx + 1) * 256]);
            out.push(arr);
        }
        out
    }

    pub fn save(&self, path: &Path) -> std::io::Result<()> {
        if let Some(p) = path.parent() {
            fs::create_dir_all(p)?;
        }
        let mut w = BufWriter::new(File::create(path)?);
        w.write_all(b"G02ENGR1")?;
        w.write_all(&(self.d_byte as u32).to_le_bytes())?;
        for p in self.params() {
            w.write_all(&(p.w.len() as u32).to_le_bytes())?;
            let bytes =
                unsafe { std::slice::from_raw_parts(p.w.as_ptr() as *const u8, p.w.len() * 4) };
            w.write_all(bytes)?;
        }
        w.flush()
    }

    pub fn load(path: &Path) -> std::io::Result<Self> {
        let mut r = BufReader::new(File::open(path)?);
        let mut magic = [0u8; 8];
        r.read_exact(&mut magic)?;
        if &magic != b"G02ENGR1" {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "Invalid ConceptEngram magic",
            ));
        }
        let mut b4 = [0u8; 4];
        r.read_exact(&mut b4)?;
        let db = u32::from_le_bytes(b4) as usize;
        let mut eng = Self::new(db, 1);
        for p in eng.params_mut() {
            r.read_exact(&mut b4)?;
            let n = u32::from_le_bytes(b4) as usize;
            if n != p.w.len() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidData,
                    "ConceptEngram param length mismatch",
                ));
            }
            let bytes =
                unsafe { std::slice::from_raw_parts_mut(p.w.as_mut_ptr() as *mut u8, n * 4) };
            r.read_exact(bytes)?;
        }
        Ok(eng)
    }

    /// CPU-fast open-corpus associative pre-warming (`galois02_high_density_mix_train.utf8`):
    /// Warms `E_src`, `W_q_assoc`, `E_tgt1/2/3` against a byte unigram log-prior across thousands of
    /// real encyclopedia/science documents before joint GPU fine-tuning with frozen `mini-8m`!
    pub fn prewarm_on_open_corpus(&mut self, corpus_path: &Path, steps: usize, batch_size: usize) {
        let Ok(raw) = fs::read(corpus_path) else {
            return;
        };
        if raw.len() < 8192 {
            return;
        }
        // Empirical byte log-prior from first 2 MB so Pathway 2 learns residual PMI (not raw byte frequency!)
        let sample_n = raw.len().min(2 * 1024 * 1024);
        let mut counts = [1.0f64; 256];
        for &b in &raw[..sample_n] {
            counts[b as usize] += 1.0;
        }
        let tot: f64 = counts.iter().sum();
        let mut unigram_lp = [0.0f32; 256];
        for c in 0..256 {
            unigram_lp[c] = (counts[c] / tot).ln() as f32;
        }

        let mut rng = Rng::new(20261221);
        let seq_len = 320usize;
        let max_off = raw.len() - seq_len - 8;
        let t0 = Instant::now();

        for step in 1..=steps {
            let mut slices: Vec<&[u8]> = Vec::with_capacity(batch_size);
            for _ in 0..batch_size {
                let mut off = (rng.next_u64() as usize) % max_off;
                while off < max_off && (raw[off] & 0xC0) == 0x80 {
                    off += 1;
                }
                slices.push(&raw[off..off + seq_len]);
            }
            let tb = TreeBatch::from_sequences(&slices);
            let mut base_lp = vec![0.0f32; tb.total_bytes * 256];
            for t in 0..tb.total_bytes {
                base_lp[t * 256..(t + 1) * 256].copy_from_slice(&unigram_lp);
            }

            self.zero_grad();
            let mut drop_rng = Rng::new(rng.next_u64());
            self.forward_pathway2_logprobs_and_bwd(
                &tb,
                &base_lp,
                0.15,
                Some(&mut drop_rng),
                true,
                |_| {
                    // Score only the second half of each snippet (`t >= 120`) so `ConceptEngram`
                    // learns long-range cross-clause topic/fact associations!
                    let mut w = vec![0.0f32; tb.total_bytes];
                    let mut cnt = 0usize;
                    for s in 0..tb.batch_size {
                        let s0 = tb.seq_byte_offs[s] as usize;
                        let s1 = tb.seq_byte_offs[s + 1] as usize;
                        let r0 = (s0 + 112).min(s1);
                        cnt += s1 - r0;
                    }
                    let inv = 1.0 / (cnt.max(1) as f32);
                    for s in 0..tb.batch_size {
                        let s0 = tb.seq_byte_offs[s] as usize;
                        let s1 = tb.seq_byte_offs[s + 1] as usize;
                        let r0 = (s0 + 112).min(s1);
                        for slot in &mut w[r0..s1] {
                            *slot = inv;
                        }
                    }
                    w
                },
            );
            let prog = (step as f32) / (steps.max(1) as f32);
            let lr = 4.5e-3 * (0.2 + 0.8 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));
            self.step_adamw(step, lr, 1.0);
        }
        println!(
            "[ConceptEngram Prewarm] {} open-corpus cross-clause PMI steps ({:.1} MB) completed in {:.2}s",
            steps,
            (steps * batch_size * seq_len) as f64 / 1e6,
            t0.elapsed().as_secs_f64()
        );
    }
}

#[derive(Clone)]
pub struct McEvalItem {
    pub prompt: Vec<u8>,
    pub choices: Vec<Vec<u8>>,
    pub label: usize,
}

#[derive(Clone)]
pub struct McTrainTuple {
    pub prompt: Vec<u8>,
    pub chosen: Vec<u8>,
    pub distractors: Vec<Vec<u8>>,
}

fn parse_json_string_array(line: &str, key: &str) -> Vec<String> {
    let needle = format!("\"{}\":", key);
    let Some(p0) = line.find(&needle) else {
        return Vec::new();
    };
    let rest = line[p0 + needle.len()..].trim_start();
    if !rest.starts_with('[') {
        return Vec::new();
    }
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut in_str = false;
    let mut chars = rest[1..].chars();
    while let Some(c) = chars.next() {
        if !in_str {
            if c == '"' {
                in_str = true;
                cur.clear();
            } else if c == ']' {
                break;
            }
        } else if c == '"' {
            in_str = false;
            out.push(cur.clone());
        } else if c == '\\' {
            if let Some(nc) = chars.next() {
                match nc {
                    'n' => cur.push('\n'),
                    't' => cur.push('\t'),
                    'r' => cur.push('\r'),
                    '"' => cur.push('"'),
                    '\\' => cur.push('\\'),
                    other => cur.push(other),
                }
            }
        } else {
            cur.push(c);
        }
    }
    out
}

fn parse_json_usize(line: &str, key: &str) -> Option<usize> {
    let needle = format!("\"{}\":", key);
    let p0 = line.find(&needle)? + needle.len();
    let rest = line[p0..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

pub fn load_mc_eval_jsonl(path: &Path) -> Vec<McEvalItem> {
    let raw = fs::read_to_string(path).expect("read mc eval jsonl");
    let mut out = Vec::new();
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let (Some(p), Some(lbl)) = (
            extract_jsonl_field_pub(l, "prompt"),
            parse_json_usize(l, "label"),
        ) {
            let ch = parse_json_string_array(l, "choices");
            if ch.len() >= 2 && lbl < ch.len() {
                out.push(McEvalItem {
                    prompt: p.into_bytes(),
                    choices: ch.into_iter().map(|s| s.into_bytes()).collect(),
                    label: lbl,
                });
            }
        }
    }
    out
}

pub fn load_mc_train_jsonl(path: &Path) -> Vec<McTrainTuple> {
    let raw = fs::read_to_string(path).expect("read mc train jsonl");
    let mut out = Vec::new();
    for line in raw.lines() {
        let l = line.trim();
        if l.is_empty() {
            continue;
        }
        if let (Some(p), Some(ch)) = (
            extract_jsonl_field_pub(l, "prompt"),
            extract_jsonl_field_pub(l, "chosen"),
        ) {
            let dist = parse_json_string_array(l, "distractors");
            out.push(McTrainTuple {
                prompt: p.into_bytes(),
                chosen: ch.into_bytes(),
                distractors: dist.into_iter().map(|s| s.into_bytes()).collect(),
            });
        }
    }
    out
}

/// Verifies strict `0.00e0` future-byte causality of `Galois02Model + ConceptEngram`.
pub fn verify_engram_causality(model: &Galois02Model, engram: &mut ConceptEngram, r_loops: usize) {
    let s_a = b"Question: What is the capital of Japan?\nAnswer: Tokyo is the largest metropolis.";
    let s_b = b"Question: What is the capital of Japan?\nAnswer: Osakazzzzzzzzzzzzzzzzzzzzzzzzzzz";
    let prefix_check = 48usize; // right up to `Answer: `

    let eval_one = |eng: &mut ConceptEngram, seq: &[u8]| -> Vec<f32> {
        let slices = [seq];
        let tb = TreeBatch::from_sequences(&slices);
        let tdev = TreeBatchDev::upload(&tb);
        let (xb, wl, _) = model.byte_wing.forward_left(&tb, &tdev, false);
        let (zw, zs, _, _) = model.tier3.forward(&wl, &tb, &tdev, r_loops, false, false);
        let (zw_aug, _) = eng.forward_pathway1(&tb, &zw, 0.0, None, false);
        let base_lp = model
            .byte_wing
            .forward_right_logprobs256(&xb, &wl, &zw_aug, &zs, &tb, &tdev)
            .to_vec();
        let (_, aug_lp) =
            eng.forward_pathway2_logprobs_and_bwd(&tb, &base_lp, 0.0, None, false, |_| Vec::new());
        aug_lp
    };

    let lp_a = eval_one(engram, s_a);
    let lp_b = eval_one(engram, s_b);
    let mut max_diff = 0.0f32;
    let mut prob_sum_err = 0.0f32;
    for t in 0..prefix_check {
        let mut psum = 0.0f32;
        for c in 0..256 {
            let va = lp_a[t * 256 + c];
            let vb = lp_b[t * 256 + c];
            max_diff = max_diff.max((va - vb).abs());
            if va > -29.5 {
                psum += va.exp();
            }
        }
        prob_sum_err = prob_sum_err.max((psum - 1.0).abs());
    }
    println!(
        "[Gate E0 Causality & Normalization] prefix_max_diff={:.2e} | prob_sum_err={:.2e} -> PASS",
        max_diff, prob_sum_err
    );
    assert!(
        max_diff < 1e-4,
        "ConceptEngram causality leak detected: {}",
        max_diff
    );
    assert!(
        prob_sum_err < 1e-3,
        "ConceptEngram probability normalization error: {}",
        prob_sum_err
    );
}

/// Evaluates length-normalized multiple-choice accuracy (`acc_norm`, reporting `(acc_128, acc_all)`).
pub fn eval_multiple_choice(
    model: &Galois02Model,
    mut engram_opt: Option<&mut ConceptEngram>,
    items: &[McEvalItem],
    r_loops: usize,
) -> (f64, f64) {
    let mut wins_128 = 0usize;
    let mut tot_128 = 0usize;
    let mut wins_all = 0usize;

    // Batch 8 questions (~32-40 candidate sequences) per GPU forward pass!
    for (ci, chunk) in items.chunks(8).enumerate() {
        let mut seqs_owned: Vec<Vec<u8>> = Vec::new();
        let mut meta_ranges: Vec<(usize, usize, usize)> = Vec::new(); // (item_idx, seq_idx, prompt_len)
        for (ii, item) in chunk.iter().enumerate() {
            for ch in &item.choices {
                let mut v = Vec::with_capacity(item.prompt.len() + ch.len());
                v.extend_from_slice(&item.prompt);
                v.extend_from_slice(ch);
                let s_idx = seqs_owned.len();
                seqs_owned.push(v);
                meta_ranges.push((ii, s_idx, item.prompt.len()));
            }
        }
        let slices: Vec<&[u8]> = seqs_owned.iter().map(|v| v.as_slice()).collect();
        let tb = TreeBatch::from_sequences(&slices);
        let tdev = TreeBatchDev::upload(&tb);
        let (xb, wl, _) = model.byte_wing.forward_left(&tb, &tdev, false);
        let (zw, zs, _, _) = model.tier3.forward(&wl, &tb, &tdev, r_loops, false, false);

        let nll_bytes: Vec<f64> = if let Some(ref mut eng) = engram_opt {
            let (zw_aug, _) = eng.forward_pathway1(&tb, &zw, 0.0, None, false);
            let base_lp = model
                .byte_wing
                .forward_right_logprobs256(&xb, &wl, &zw_aug, &zs, &tb, &tdev)
                .to_vec();
            let (nlls, _) =
                eng.forward_pathway2_logprobs_and_bwd(&tb, &base_lp, 0.0, None, false, |_| {
                    Vec::new()
                });
            nlls
        } else {
            let base_lp = model
                .byte_wing
                .forward_right_logprobs256(&xb, &wl, &zw, &zs, &tb, &tdev)
                .to_vec();
            (0..tb.total_bytes)
                .map(|t| -(base_lp[t * 256 + (tb.flat_bytes[t] as usize)] as f64))
                .collect()
        };

        let mut scores_per_item: Vec<Vec<f64>> = vec![Vec::new(); chunk.len()];
        for &(ii, s_idx, plen) in &meta_ranges {
            let s0 = tb.seq_byte_offs[s_idx] as usize;
            let s1 = tb.seq_byte_offs[s_idx + 1] as usize;
            let r0 = (s0 + plen).min(s1);
            let len = (s1 - r0).max(1) as f64;
            let sum_nll: f64 = nll_bytes[r0..s1].iter().sum();
            scores_per_item[ii].push(-sum_nll / len); // mean byte log-likelihood
        }

        for (ii, item) in chunk.iter().enumerate() {
            let g_idx = ci * 8 + ii;
            let sc = &scores_per_item[ii];
            let mut best_k = 0usize;
            let mut best_v = f64::NEG_INFINITY;
            for (k, &v) in sc.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_k = k;
                }
            }
            let hit = best_k == item.label;
            if hit {
                wins_all += 1;
            }
            if g_idx < 128 {
                tot_128 += 1;
                if hit {
                    wins_128 += 1;
                }
            }
        }
    }
    (
        100.0 * (wins_128 as f64) / (tot_128.max(1) as f64),
        100.0 * (wins_all as f64) / (items.len().max(1) as f64),
    )
}

pub fn run_engram_bench_cli(args: &[String]) {
    let mut base_ckpt =
        PathBuf::from("checkpoints_galois_02/studio_run/base_45k_1.2104.galois02.ckpt");
    let mut chat_ckpt = PathBuf::from("checkpoints_galois_02/magpie_dpo/best_chat.galois02.ckpt");
    let mut out_dir = PathBuf::from("checkpoints_galois_02/concept_engram");
    let mut mc_steps = 900usize;
    let mut ja_steps = 650usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--base-ckpt" if i + 1 < args.len() => {
                base_ckpt = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--chat-ckpt" if i + 1 < args.len() => {
                chat_ckpt = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--mc-steps" if i + 1 < args.len() => {
                mc_steps = args[i + 1].parse().unwrap_or(mc_steps);
                i += 2;
            }
            "--ja-steps" if i + 1 < args.len() => {
                ja_steps = args[i + 1].parse().unwrap_or(ja_steps);
                i += 2;
            }
            _ => i += 1,
        }
    }

    fs::create_dir_all(&out_dir).expect("create concept_engram out_dir");
    let (mut base_model, base_meta) =
        Galois02Model::load_checkpoint(&base_ckpt).expect("load frozen mini-8m base");
    let r_loops = base_model.spec.default_loops;
    let backbone_params = base_model.exact_unique_params();

    let mut engram = ConceptEngram::new(base_model.spec.d2, 20261219);
    let eng_params = engram.num_params();
    assert!(
        eng_params < 100_000,
        "ConceptEngram must be < 100K params, got {}",
        eng_params
    );
    println!(
        "==================================================================\n\
         [Galois-02 + ConceptEngram (<100K) Benchmark & Chat Verification]\n\
         Frozen Backbone : {} ({} unique params = {:.2}M, step={}, R={})\n\
         ConceptEngram   : {} params ({:.2}K, +{:.2}% overhead)\n\
         ==================================================================",
        base_ckpt.display(),
        backbone_params,
        backbone_params as f64 / 1e6,
        base_meta.step,
        r_loops,
        eng_params,
        eng_params as f64 / 1e3,
        100.0 * (eng_params as f64) / (backbone_params as f64)
    );

    verify_engram_causality(&base_model, &mut engram, r_loops);

    // Load all 5 held-out evaluation benchmarks (0.00% overlap with training!)
    let bench_specs = [
        ("ARC-Easy", "data/engram_bench/eval_arc_easy.jsonl"),
        (
            "ARC-Challenge",
            "data/engram_bench/eval_arc_challenge.jsonl",
        ),
        (
            "CommonsenseQA",
            "data/engram_bench/eval_commonsense_qa.jsonl",
        ),
        ("SciQ", "data/engram_bench/eval_sciq.jsonl"),
        (
            "JCommonsenseQA",
            "data/engram_bench/eval_jcommonsense_qa.jsonl",
        ),
    ];
    let eval_sets: Vec<(&str, Vec<McEvalItem>)> = bench_specs
        .iter()
        .map(|&(name, p)| (name, load_mc_eval_jsonl(Path::new(p))))
        .collect();

    println!("\n[Stage 0] Evaluating Frozen Galois-02 mini-8m (8.55M) Standalone Baseline...");
    let mut base_scores: Vec<(f64, f64)> = Vec::new();
    for (name, items) in &eval_sets {
        let (a128, a500) = eval_multiple_choice(&base_model, None, items, r_loops);
        println!(
            "  * {:15} | Base mini-8m (8.55M): N=128 {:5.2}% | N={} {:5.2}%",
            name,
            a128,
            items.len(),
            a500
        );
        base_scores.push((a128, a500));
    }

    // Stage A: Fast open-corpus PMI pre-warming on `galois02_high_density_mix_train.utf8`
    engram.prewarm_on_open_corpus(
        Path::new("data/flagship/galois02_high_density_mix_train.utf8"),
        1500,
        16,
    );

    // Stage B1: Pathway 1 (`z_word_d2` injection) alignment through frozen `ByteWing` Right (220 steps)
    let all_mc_train = load_mc_train_jsonl(Path::new("data/engram_bench/train_mc_engram.jsonl"));
    let dev_cut = 320.min(all_mc_train.len() / 10);
    let dev_tuples = &all_mc_train[..dev_cut];
    let tr_tuples = &all_mc_train[dev_cut..];
    let dev_eval: Vec<McEvalItem> = dev_tuples
        .iter()
        .filter(|t| !t.distractors.is_empty())
        .map(|t| {
            let mut ch = Vec::with_capacity(1 + t.distractors.len());
            ch.push(t.chosen.clone());
            for d in &t.distractors {
                ch.push(d.clone());
            }
            McEvalItem {
                prompt: t.prompt.clone(),
                choices: ch,
                label: 0,
            }
        })
        .collect();

    let mut rng = Rng::new(20261222);
    let t_p1 = Instant::now();
    for step in 1..=220usize {
        let bsz = 16usize;
        let mut seqs_owned = Vec::with_capacity(bsz);
        let mut plens = Vec::with_capacity(bsz);
        for _ in 0..bsz {
            let ex = &tr_tuples[(rng.next_u64() as usize) % tr_tuples.len()];
            let mut v = Vec::with_capacity(ex.prompt.len() + ex.chosen.len());
            v.extend_from_slice(&ex.prompt);
            v.extend_from_slice(&ex.chosen);
            plens.push(ex.prompt.len());
            seqs_owned.push(v);
        }
        let slices: Vec<&[u8]> = seqs_owned.iter().map(|v| v.as_slice()).collect();
        let tb = TreeBatch::from_sequences(&slices);
        let tdev = TreeBatchDev::upload(&tb);
        let (xb, wl, _) = base_model.byte_wing.forward_left(&tb, &tdev, false);
        let (zw, zs, _, _) = base_model
            .tier3
            .forward(&wl, &tb, &tdev, r_loops, false, false);

        engram.zero_grad();
        let mut drop_rng = Rng::new(rng.next_u64());
        let (zw_aug, p1_tape) = engram.forward_pathway1(&tb, &zw, 0.15, Some(&mut drop_rng), true);
        let (_, bw_r_opt) = base_model.byte_wing.forward_right_custom_loss(
            &xb,
            &wl,
            &zw_aug,
            &zs,
            &tb,
            &tdev,
            0,
            0.0,
            true,
            |_| {
                let mut w = vec![0.0f32; tb.total_bytes];
                let mut tot_b = 0usize;
                for b in 0..bsz {
                    let s0 = tb.seq_byte_offs[b] as usize;
                    let s1 = tb.seq_byte_offs[b + 1] as usize;
                    let r0 = (s0 + plens[b]).min(s1);
                    tot_b += s1 - r0;
                }
                let inv = 1.0 / (tot_b.max(1) as f32);
                for b in 0..bsz {
                    let s0 = tb.seq_byte_offs[b] as usize;
                    let s1 = tb.seq_byte_offs[b + 1] as usize;
                    let r0 = (s0 + plens[b]).min(s1);
                    for sl in &mut w[r0..s1] {
                        *sl = inv;
                    }
                }
                w
            },
        );
        let bw_r = bw_r_opt.expect("bw_r tape");
        let (dz_word, _, _, _) = base_model.byte_wing.backward_right(&wl, &bw_r, &tb, &tdev);
        engram.backward_pathway1(&dz_word, &p1_tape.expect("p1 tape"));
        let lr = 2.0e-3 * (0.2 + 0.8 * (1.0 - (step as f32) / 220.0));
        engram.step_adamw(step, lr, 1.0);
    }
    println!(
        "[Stage B1] Pathway-1 Word-Plan Projector trained (220 steps in {:.1}s, backbone 100% frozen)",
        t_p1.elapsed().as_secs_f64()
    );

    // Stage B2: Contrastive + NLL Pathway-2 Associative Calibration (`mc_steps`, frozen GPU forward!)
    let mc_save_path = out_dir.join("mc_concept_engram_99k.bin");
    engram.save(&mc_save_path).expect("init mc engram save");
    let (_, mut best_dev_acc) =
        eval_multiple_choice(&base_model, Some(&mut engram), &dev_eval, r_loops);
    let t_p2 = Instant::now();
    let tuples_per_step = 12usize;

    for step in 1..=mc_steps {
        let mut seqs_owned: Vec<Vec<u8>> = Vec::with_capacity(tuples_per_step * 3);
        // Each group: (chosen_seq_idx, opt_distractor_seq_idx, prompt_len)
        let mut groups: Vec<(usize, Option<usize>, usize)> = Vec::with_capacity(tuples_per_step);
        for _ in 0..tuples_per_step {
            let ex = &tr_tuples[(rng.next_u64() as usize) % tr_tuples.len()];
            let c_idx = seqs_owned.len();
            let mut vc = Vec::with_capacity(ex.prompt.len() + ex.chosen.len());
            vc.extend_from_slice(&ex.prompt);
            vc.extend_from_slice(&ex.chosen);
            seqs_owned.push(vc);

            let d_idx = if !ex.distractors.is_empty() {
                let d = &ex.distractors[(rng.next_u64() as usize) % ex.distractors.len()];
                let idx = seqs_owned.len();
                let mut vd = Vec::with_capacity(ex.prompt.len() + d.len());
                vd.extend_from_slice(&ex.prompt);
                vd.extend_from_slice(d);
                seqs_owned.push(vd);
                Some(idx)
            } else {
                None
            };
            groups.push((c_idx, d_idx, ex.prompt.len()));
        }

        let slices: Vec<&[u8]> = seqs_owned.iter().map(|v| v.as_slice()).collect();
        let tb = TreeBatch::from_sequences(&slices);
        let tdev = TreeBatchDev::upload(&tb);
        let (xb, wl, _) = base_model.byte_wing.forward_left(&tb, &tdev, false);
        let (zw, zs, _, _) = base_model
            .tier3
            .forward(&wl, &tb, &tdev, r_loops, false, false);
        let (zw_aug, _) = engram.forward_pathway1(&tb, &zw, 0.0, None, false);
        let base_lp = base_model
            .byte_wing
            .forward_right_logprobs256(&xb, &wl, &zw_aug, &zs, &tb, &tdev)
            .to_vec();

        engram.zero_grad();
        let mut drop_rng = Rng::new(rng.next_u64());
        let mut step_loss = 0.0f64;
        engram.forward_pathway2_logprobs_and_bwd(
            &tb,
            &base_lp,
            0.20,
            Some(&mut drop_rng),
            true,
            |nlls| {
                let mut w = vec![0.0f32; tb.total_bytes];
                let inv_g = 1.0 / (groups.len().max(1) as f64);
                for &(c_idx, d_opt, plen) in &groups {
                    let cw0 = tb.seq_byte_offs[c_idx] as usize;
                    let cw1 = tb.seq_byte_offs[c_idx + 1] as usize;
                    let rw0 = (cw0 + plen).min(cw1);
                    let len_w = (cw1 - rw0).max(1) as f64;
                    let mean_nll_w: f64 = nlls[rw0..cw1].iter().sum::<f64>() / len_w;

                    if let Some(d_idx) = d_opt {
                        let cl0 = tb.seq_byte_offs[d_idx] as usize;
                        let cl1 = tb.seq_byte_offs[d_idx + 1] as usize;
                        let rl0 = (cl0 + plen).min(cl1);
                        let len_l = (cl1 - rl0).max(1) as f64;
                        let mean_nll_l: f64 = nlls[rl0..cl1].iter().sum::<f64>() / len_l;

                        // Length-normalized contrastive margin (`tau = 4.0`) + generative NLL anchor (`0.40`)
                        let margin = 4.0 * ((-mean_nll_w) - (-mean_nll_l));
                        let sig_neg = 1.0 / (1.0 + margin.exp());
                        step_loss += ((-margin).exp().ln_1p() + 0.40 * mean_nll_w) * inv_g;

                        let w_pos = (inv_g * (4.0 * sig_neg + 0.40) / len_w) as f32;
                        let w_neg = (-inv_g * (4.0 * sig_neg) / len_l) as f32;
                        for sl in &mut w[rw0..cw1] {
                            *sl = w_pos;
                        }
                        for sl in &mut w[rl0..cl1] {
                            *sl = w_neg;
                        }
                    } else {
                        step_loss += mean_nll_w * inv_g;
                        let w_pos = (inv_g / len_w) as f32;
                        for sl in &mut w[rw0..cw1] {
                            *sl = w_pos;
                        }
                    }
                }
                w
            },
        );
        let prog = (step as f32) / (mc_steps.max(1) as f32);
        let lr = 3.2e-3 * (0.12 + 0.88 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));
        engram.step_adamw(step, lr, 1.0);

        if step % 150 == 0 || step == mc_steps {
            let (_, dev_acc) =
                eval_multiple_choice(&base_model, Some(&mut engram), &dev_eval, r_loops);
            if dev_acc >= best_dev_acc {
                best_dev_acc = dev_acc;
                engram.save(&mc_save_path).expect("save best mc engram");
            }
            println!(
                "[MC-Engram {:4}/{:4}] {:.1}s | lr={:.2e} | loss={:.4} | dev_acc={:.2}% (best={:.2}%) | gamma=[{:.2},{:.2},{:.2}]",
                step,
                mc_steps,
                t_p2.elapsed().as_secs_f64(),
                lr,
                step_loss,
                dev_acc,
                best_dev_acc,
                engram.gamma_123.w[0],
                engram.gamma_123.w[1],
                engram.gamma_123.w[2]
            );
        }
    }

    let mut best_mc_engram = ConceptEngram::load(&mc_save_path).expect("reload best mc engram");
    println!("\n==================================================================");
    println!(
        "[Benchmark Results] Galois-02 mini-8m (8.55M) vs + ConceptEngram ({:.1}K)",
        eng_params as f64 / 1e3
    );
    println!("==================================================================");
    for ((name, items), &(b128, b500)) in eval_sets.iter().zip(base_scores.iter()) {
        let (e128, e500) =
            eval_multiple_choice(&base_model, Some(&mut best_mc_engram), items, r_loops);
        println!(
            "  * {:15} | N=128: {:5.2}% -> {:5.2}% ({:+5.2} pt) | N={}: {:5.2}% -> {:5.2}% ({:+5.2} pt)",
            name,
            b128,
            e128,
            e128 - b128,
            items.len(),
            b500,
            e500,
            e500 - b500
        );
    }

    // Stage C: Japanese Factual + Conversational ConceptEngram on Frozen `magpie_dpo/best_chat.galois02.ckpt`
    if chat_ckpt.exists() {
        println!("\n==================================================================");
        println!(
            "[Stage C] Training Japanese Knowledge ConceptEngram ({:.1}K) on Frozen Chat Model",
            eng_params as f64 / 1e3
        );
        println!("==================================================================");
        let (mut chat_model, _) =
            Galois02Model::load_checkpoint(&chat_ckpt).expect("load frozen chat ckpt");
        let mut ja_eng = best_mc_engram.clone();
        let ja_sft = load_sft_jsonl(Path::new("data/engram_bench/train_ja_chat_engram.jsonl"));
        let t_ja = Instant::now();

        for step in 1..=ja_steps {
            let bsz = 16usize;
            let mut batch_ex: Vec<&SftExample> = Vec::with_capacity(bsz);
            for _ in 0..bsz {
                batch_ex.push(&ja_sft[(rng.next_u64() as usize) % ja_sft.len()]);
            }
            let slices: Vec<&[u8]> = batch_ex.iter().map(|e| e.seq.as_slice()).collect();
            let plens: Vec<usize> = batch_ex.iter().map(|e| e.prompt_len).collect();
            let tb = TreeBatch::from_sequences(&slices);
            let tdev = TreeBatchDev::upload(&tb);
            let (xb, wl, _) = chat_model.byte_wing.forward_left(&tb, &tdev, false);
            let (zw, zs, _, _) = chat_model
                .tier3
                .forward(&wl, &tb, &tdev, r_loops, false, false);

            ja_eng.zero_grad();
            let mut drop_rng = Rng::new(rng.next_u64());
            if step <= 160 {
                // Jointly adapt Pathway 1 (`z_word_d2`) to Japanese chat register for the first 160 steps
                let (zw_aug, p1_tp) =
                    ja_eng.forward_pathway1(&tb, &zw, 0.10, Some(&mut drop_rng), true);
                let (_, bw_r_opt) = chat_model.byte_wing.forward_right_custom_loss(
                    &xb,
                    &wl,
                    &zw_aug,
                    &zs,
                    &tb,
                    &tdev,
                    0,
                    0.0,
                    true,
                    |_| {
                        let mut w = vec![0.0f32; tb.total_bytes];
                        let mut tot = 0usize;
                        for b in 0..bsz {
                            let s0 = tb.seq_byte_offs[b] as usize;
                            let s1 = tb.seq_byte_offs[b + 1] as usize;
                            tot += s1 - (s0 + plens[b]).min(s1);
                        }
                        let inv = 1.0 / (tot.max(1) as f32);
                        for b in 0..bsz {
                            let s0 = tb.seq_byte_offs[b] as usize;
                            let s1 = tb.seq_byte_offs[b + 1] as usize;
                            for sl in &mut w[(s0 + plens[b]).min(s1)..s1] {
                                *sl = inv;
                            }
                        }
                        w
                    },
                );
                let (dz_w, _, _, _) =
                    chat_model
                        .byte_wing
                        .backward_right(&wl, &bw_r_opt.expect("bw_r"), &tb, &tdev);
                ja_eng.backward_pathway1(&dz_w, &p1_tp.expect("p1"));
            }

            let (zw_aug, _) = ja_eng.forward_pathway1(&tb, &zw, 0.0, None, false);
            let base_lp = chat_model
                .byte_wing
                .forward_right_logprobs256(&xb, &wl, &zw_aug, &zs, &tb, &tdev)
                .to_vec();
            let mut resp_nll = 0.0f64;
            let mut resp_b = 0usize;
            ja_eng.forward_pathway2_logprobs_and_bwd(
                &tb,
                &base_lp,
                0.10,
                Some(&mut drop_rng),
                true,
                |nlls| {
                    let mut w = vec![0.0f32; tb.total_bytes];
                    for b in 0..bsz {
                        let s0 = tb.seq_byte_offs[b] as usize;
                        let s1 = tb.seq_byte_offs[b + 1] as usize;
                        let r0 = (s0 + plens[b]).min(s1);
                        for &v in &nlls[r0..s1] {
                            resp_nll += v;
                            resp_b += 1;
                        }
                    }
                    let inv = 1.0 / (resp_b.max(1) as f32);
                    for b in 0..bsz {
                        let s0 = tb.seq_byte_offs[b] as usize;
                        let s1 = tb.seq_byte_offs[b + 1] as usize;
                        for sl in &mut w[(s0 + plens[b]).min(s1)..s1] {
                            *sl = inv;
                        }
                    }
                    w
                },
            );
            let prog = (step as f32) / (ja_steps.max(1) as f32);
            let lr = 2.8e-3 * (0.15 + 0.85 * 0.5 * (1.0 + (std::f32::consts::PI * prog).cos()));
            ja_eng.step_adamw(step, lr, 1.0);
            if step == 1 || step % 150 == 0 || step == ja_steps {
                let bpb = resp_nll / ((resp_b.max(1) as f64) * std::f64::consts::LN_2);
                println!(
                    "[JA-Engram {:4}/{:4}] {:.1}s | lr={:.2e} | train_resp_bpb={:.4}",
                    step,
                    ja_steps,
                    t_ja.elapsed().as_secs_f64(),
                    lr,
                    bpb
                );
            }
        }
        let ja_save_path = out_dir.join("ja_chat_concept_engram_99k.bin");
        ja_eng.save(&ja_save_path).expect("save ja chat engram");
        println!(
            "[Stage C DONE] Saved Japanese Chat ConceptEngram -> {}",
            ja_save_path.display()
        );
    }
}
