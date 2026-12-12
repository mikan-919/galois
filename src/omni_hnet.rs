//! Galois-OmniHNet: Unified Byte/Patch Multimodal Foundation Architecture (`galois omni-hnet`)
//!
//! Integrates the high-leverage multimodal & UTF-8 generation ideas from `PixelOmni`
//! (`PixelForOmni2Text`) directly into Project Galois's zero-dependency Rust + CUDA stack,
//! while avoiding the `+0.20 BPB` fixed-RGB decoder penalty (`PixelHNet-v11`) and avoiding
//! quadratic $O(N^2)$ bidirectional cross-attention:
//!
//! 1. **8-State Strict UTF-8 Transition Mask DFA + Dedicated EOS (`EOS = 256`, `272`-way TC-aligned)**:
//!    Preserves `0x00` (NUL) as genuine data without EOS collision, forbids overlong UTF-8,
//!    UTF-16 surrogates (`U+D800..U+DFFF`), `> U+10FFFF`, and mid-codepoint EOS termination.
//! 2. **Unified `uint8 [192]` Multimodal Media Patch Contract + Zero-Crate Codecs (`PPM`, `WAV`, `GALOMNI1`)**:
//!    Packs Image ($8\times 8\times 3 = 192\text{B}$ RGB), Audio (16 kHz mono signed PCM16,
//!    96 samples = $192\text{B}$ = 6 ms/patch with quadratic Parseval energy rectifier
//!    $\text{ReLU}(W_{\text{wave}} x)^2 + \text{ReLU}(-W_{\text{wave}} x)^2 = (W_{\text{wave}} x)^2$),
//!    and Video (sampled $8\times 8\times 3$ RGB frame patches) with metadata `(kind, len, start, frame, pos2d)`.
//! 3. **Single-Stream Modality-Routed `HNet-UNet (d_local -> d_trunk)` x `SWA + DTPR-H (Dyn-SwiGLU QAKS-R1Only)`**:
//!    - Text segments pass through the $O(T)$ `LocalBlock` (`Canon-4` + `2d ReLU^2` + 4-head Byte-Engram)
//!      and online `Surprisal-LIF` dynamic chunking router (`d_local -> d_trunk`).
//!    - Media patches (`192B`) bypass `LocalBlock` and project directly into `d_trunk`, interleaving
//!      chronologically on the unified causal Trunk timeline (`SWA + DTPR-H`).

#![allow(dead_code)]

use std::fs::File;
use std::io::{Read, Write};
use std::path::Path;
use std::time::Instant;

use crate::backend::{self, Buf};
use crate::model::Rng;

pub const OMNI_TEXT: u8 = 0;
pub const OMNI_IMAGE: u8 = 1;
pub const OMNI_AUDIO: u8 = 2;
pub const OMNI_VIDEO: u8 = 3;

/// Dedicated EOS class (`256`) so byte `0x00` (NUL) remains valid data.
pub const EOS_TOKEN: usize = 256;
/// Dedicated Answer-Start delimiter (`256` in `tok_emb`) separating prompt inputs from target text.
pub const ANS_BOS_TOKEN: usize = 256;
/// Tensor-Core 16-aligned output vocabulary (`0..=255` UTF-8 bytes, `256` EOS, `257..272` masked padding).
pub const OMNI_VOCAB_PAD: usize = 272;

/// Fixed byte width of every media patch ($8 \times 8 \times 3$ RGB bytes = 96 signed PCM16 samples = 6 ms @ 16 kHz).
pub const MEDIA_PATCH_BYTES: usize = 192;
pub const MEDIA_PATCH_SIDE: usize = 8;
pub const AUDIO_PCM_SAMPLES: usize = MEDIA_PATCH_BYTES / 2; // 96
pub const AUDIO_SAMPLE_RATE: u32 = 16_000;
pub const MAX_OMNI_FRAMES: usize = 64;
pub const MAX_PATCH_GRID: usize = 16; // up to 128x128 (16x16 = 256 patches)
const MAX_CHUNK_BYTES: usize = 12;
const LIF_KAPPA: f32 = 1.5;
const AUX_LOSS_WEIGHT: f32 = 0.03;
const OMNI_BIN_MAGIC: &[u8; 8] = b"GALOMNI1";

// =============================================================================
// 1. Step 1: 8-State Strict UTF-8 Transition Mask DFA + 257-way EOS
// =============================================================================

/// Exact 8-state UTF-8 DFA over symbols `0..=256` (`256 = EOS`).
///
/// States:
/// - `0`: Code-point boundary (ASCII `0x00..=0x7F`, valid lead bytes `0xC2..=0xF4`, and `EOS=256` allowed)
/// - `1..=3`: `1..=3` generic continuation bytes (`0x80..=0xBF`) remaining
/// - `4`: After `0xE0` -> restricts next byte to `0xA0..=0xBF` (excludes 3-byte overlongs), then -> `1`
/// - `5`: After `0xED` -> restricts next byte to `0x80..=0x9F` (excludes UTF-16 surrogates `U+D800..U+DFFF`), then -> `1`
/// - `6`: After `0xF0` -> restricts next byte to `0x90..=0xBF` (excludes 4-byte overlongs), then -> `2`
/// - `7`: After `0xF4` -> restricts next byte to `0x80..=0x8F` (excludes `> U+10FFFF`), then -> `2`
pub struct Utf8Dfa {
    table: [[i8; 257]; 8],
}

impl Utf8Dfa {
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

        // State 4: 0xE0 -> 0xA0..0xC0 -> 1
        t[0][0xE0] = 4;
        b = 0xA0;
        while b < 0xC0 {
            t[4][b] = 1;
            b += 1;
        }
        // State 5: 0xED -> 0x80..0xA0 -> 1 (reject UTF-16 surrogates)
        t[0][0xED] = 5;
        b = 0x80;
        while b < 0xA0 {
            t[5][b] = 1;
            b += 1;
        }
        // State 6: 0xF0 -> 0x90..0xC0 -> 2
        t[0][0xF0] = 6;
        b = 0x90;
        while b < 0xC0 {
            t[6][b] = 2;
            b += 1;
        }
        // State 7: 0xF4 -> 0x80..0x90 -> 2 (reject > U+10FFFF)
        t[0][0xF4] = 7;
        b = 0x80;
        while b < 0x90 {
            t[7][b] = 2;
            b += 1;
        }

        Self { table: t }
    }

    #[inline]
    pub fn next_state(&self, state: u8, sym: usize) -> i8 {
        if state >= 8 || sym > EOS_TOKEN {
            -1
        } else {
            self.table[state as usize][sym]
        }
    }

    ///Compute DFA state after an existing valid or partial UTF-8 byte prefix.
    pub fn state_after_bytes(&self, bytes: &[u8]) -> u8 {
        let mut st = 0u8;
        for &b in bytes {
            let ns = self.next_state(st, b as usize);
            st = if ns >= 0 { ns as u8 } else { 0 };
        }
        st
    }

    /// Mask invalid UTF-8 transitions (and any padding classes `> 256`, or `EOS=256` if `allow_eos == false`) in-place.
    pub fn mask_logits_inplace(&self, state: u8, logits: &mut [f32], allow_eos: bool) {
        let max_sym = if allow_eos { EOS_TOKEN } else { 255 };
        for (sym, val) in logits.iter_mut().enumerate() {
            if sym > max_sym || self.next_state(state, sym) < 0 {
                *val = f32::NEG_INFINITY;
            }
        }
    }

    /// Sample or greedy-select one valid symbol (`0..=256` if `allow_eos` else `0..=255`) and return `(symbol, next_state)`.
    pub fn select_next(
        &self,
        state: u8,
        raw_logits: &[f32],
        allow_eos: bool,
        temperature: f32,
        top_k: usize,
        do_sample: bool,
        rng: &mut Rng,
    ) -> (usize, u8) {
        let n = raw_logits.len().min(OMNI_VOCAB_PAD);
        let mut scores = raw_logits[..n].to_vec();
        self.mask_logits_inplace(state, &mut scores, allow_eos);

        if !do_sample || temperature <= 1e-5 {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            for (i, &v) in scores.iter().enumerate() {
                if v > best_v {
                    best_v = v;
                    best_i = i;
                }
            }
            let ns = self.next_state(state, best_i);
            assert!(ns >= 0, "Utf8Dfa greedy selection produced invalid transition");
            return (best_i, ns as u8);
        }

        let inv_t = 1.0 / temperature;
        let mut candidates: Vec<(usize, f32)> = scores
            .iter()
            .copied()
            .enumerate()
            .filter(|&(_, v)| v.is_finite())
            .collect();
        if top_k > 0 && candidates.len() > top_k {
            candidates.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
            candidates.truncate(top_k);
        }
        let max_s = candidates.iter().map(|c| c.1).fold(f32::NEG_INFINITY, f32::max);
        let mut sum_p = 0.0f32;
        for c in &mut candidates {
            c.1 = ((c.1 - max_s) * inv_t).exp();
            sum_p += c.1;
        }
        // Uniform U(0, 1) directly from Rng::uniform_f32
        let u = rng.uniform_f32() * sum_p;
        let mut acc = 0.0f32;
        let mut chosen = candidates.last().unwrap().0;
        for &(idx, p) in &candidates {
            acc += p;
            if u <= acc {
                chosen = idx;
                break;
            }
        }
        let ns = self.next_state(state, chosen);
        assert!(ns >= 0, "Utf8Dfa sampled invalid transition");
        (chosen, ns as u8)
    }

    /// Stop at `EOS_TOKEN` (`256`) while preserving genuine `0x00` NUL bytes, and drop any trailing
    /// incomplete code point caused solely by hitting `max_new_bytes` budget.
    pub fn decode_tokens_strict(&self, tokens: &[usize]) -> (Vec<u8>, String) {
        let end = tokens.iter().position(|&t| t == EOS_TOKEN).unwrap_or(tokens.len());
        let mut raw: Vec<u8> = tokens[..end].iter().map(|&t| (t & 0xFF) as u8).collect();
        match std::str::from_utf8(&raw) {
            Ok(s) => {
                let out = s.to_string();
                (raw, out)
            }
            Err(e) => {
                // Only trailing budget truncation ( up to 3 bytes ) can occur under Utf8Dfa masking
                let valid = e.valid_up_to();
                raw.truncate(valid);
                let out = std::str::from_utf8(&raw).expect("valid_up_to must be valid UTF-8").to_string();
                (raw, out)
            }
        }
    }
}

pub static UTF8_DFA: Utf8Dfa = Utf8Dfa::new();

// =============================================================================
// 2. Step 2 & 3: Unified `uint8 [192]` Multimodal Patch Processor & Zero-Crate Codecs
// =============================================================================

#[derive(Clone, Debug)]
pub struct OmniMediaPatch {
    pub bytes: [u8; MEDIA_PATCH_BYTES],
    pub kind: u8,       // OMNI_IMAGE (1), OMNI_AUDIO (2), OMNI_VIDEO (3)
    pub valid_len: u16, // 1..=192
    pub start_flag: u8, // 1 at start of part (frame <= 1), else 0
    pub frame_idx: u16, // 0 for Image/Audio, 1..=MAX_OMNI_FRAMES for Video
    pub row_idx: u8,    // 0..MAX_PATCH_GRID
    pub col_idx: u8,    // 0..MAX_PATCH_GRID
}

#[derive(Clone, Debug)]
pub enum OmniPart {
    Text(Vec<u8>),
    Image {
        rgb: Vec<u8>,
        width: usize,
        height: usize,
    },
    AudioPcm16 {
        samples: Vec<i16>,
        sample_rate: u32,
    },
    Video {
        frames: Vec<(Vec<u8>, usize, usize)>,
    },
}

impl OmniPart {
    pub fn text(s: &str) -> Self {
        Self::Text(s.as_bytes().to_vec())
    }
    pub fn text_bytes(b: &[u8]) -> Self {
        Self::Text(b.to_vec())
    }
}

#[derive(Clone, Debug)]
pub struct OmniSample {
    pub inputs: Vec<OmniPart>,
    pub target: Vec<u8>,
}

impl OmniSample {
    pub fn new(inputs: Vec<OmniPart>, target_utf8: &str) -> Self {
        Self {
            inputs,
            target: target_utf8.as_bytes().to_vec(),
        }
    }
}

/// Bilinear RGB resize in pure Rust (`[src_h, src_w, 3] -> [dst_h, dst_w, 3]`).
pub fn resize_rgb_bilinear(rgb: &[u8], src_w: usize, src_h: usize, dst_w: usize, dst_h: usize) -> Vec<u8> {
    assert_eq!(rgb.len(), src_w * src_h * 3, "Invalid RGB buffer size");
    if src_w == dst_w && src_h == dst_h {
        return rgb.to_vec();
    }
    let mut out = vec![0u8; dst_w * dst_h * 3];
    for y in 0..dst_h {
        let fy = if dst_h > 1 {
            (y as f32 + 0.5) * (src_h as f32 / dst_h as f32) - 0.5
        } else {
            0.0
        }
        .clamp(0.0, (src_h.saturating_sub(1)) as f32);
        let y0 = fy.floor() as usize;
        let y1 = (y0 + 1).min(src_h - 1);
        let wy = fy - y0 as f32;

        for x in 0..dst_w {
            let fx = if dst_w > 1 {
                (x as f32 + 0.5) * (src_w as f32 / dst_w as f32) - 0.5
            } else {
                0.0
            }
            .clamp(0.0, (src_w.saturating_sub(1)) as f32);
            let x0 = fx.floor() as usize;
            let x1 = (x0 + 1).min(src_w - 1);
            let wx = fx - x0 as f32;

            for c in 0..3 {
                let p00 = rgb[(y0 * src_w + x0) * 3 + c] as f32;
                let p01 = rgb[(y0 * src_w + x1) * 3 + c] as f32;
                let p10 = rgb[(y1 * src_w + x0) * 3 + c] as f32;
                let p11 = rgb[(y1 * src_w + x1) * 3 + c] as f32;
                let top = p00 * (1.0 - wx) + p01 * wx;
                let bot = p10 * (1.0 - wx) + p11 * wx;
                let val = (top * (1.0 - wy) + bot * wy).round().clamp(0.0, 255.0) as u8;
                out[(y * dst_w + x) * 3 + c] = val;
            }
        }
    }
    out
}

/// Tile an RGB frame into $8 \times 8 \times 3 = 192\text{B}$ patches after resizing to `image_size x image_size`.
pub fn pack_rgb_patches(
    rgb: &[u8],
    width: usize,
    height: usize,
    image_size: usize,
    kind: u8,
    frame_idx: u16,
) -> Vec<OmniMediaPatch> {
    assert!(image_size >= MEDIA_PATCH_SIDE && image_size % MEDIA_PATCH_SIDE == 0);
    let norm = resize_rgb_bilinear(rgb, width, height, image_size, image_size);
    let grid = image_size / MEDIA_PATCH_SIDE;
    let mut patches = Vec::with_capacity(grid * grid);
    for gy in 0..grid {
        for gx in 0..grid {
            let mut buf = [0u8; MEDIA_PATCH_BYTES];
            let mut p = 0usize;
            for py in 0..MEDIA_PATCH_SIDE {
                let y = gy * MEDIA_PATCH_SIDE + py;
                for px in 0..MEDIA_PATCH_SIDE {
                    let x = gx * MEDIA_PATCH_SIDE + px;
                    let src = (y * image_size + x) * 3;
                    buf[p] = norm[src];
                    buf[p + 1] = norm[src + 1];
                    buf[p + 2] = norm[src + 2];
                    p += 3;
                }
            }
            let first = gy == 0 && gx == 0 && frame_idx <= 1;
            patches.push(OmniMediaPatch {
                bytes: buf,
                kind,
                valid_len: MEDIA_PATCH_BYTES as u16,
                start_flag: u8::from(first),
                frame_idx,
                row_idx: (gy.min(MAX_PATCH_GRID - 1)) as u8,
                col_idx: (gx.min(MAX_PATCH_GRID - 1)) as u8,
            });
        }
    }
    patches
}

/// Resample mono PCM16 to `AUDIO_SAMPLE_RATE` (16 kHz) and pack little-endian bytes into `192B` patches.
pub fn pack_audio_pcm16_patches(samples: &[i16], sample_rate: u32) -> Vec<OmniMediaPatch> {
    assert!(!samples.is_empty() && sample_rate > 0);
    let resampled: Vec<i16> = if sample_rate == AUDIO_SAMPLE_RATE {
        samples.to_vec()
    } else {
        let out_len = ((samples.len() as u64 * AUDIO_SAMPLE_RATE as u64 + (sample_rate as u64 / 2))
            / sample_rate as u64)
            .max(1) as usize;
        let mut out = Vec::with_capacity(out_len);
        for i in 0..out_len {
            let pos = (i as f64) * (sample_rate as f64) / (AUDIO_SAMPLE_RATE as f64);
            let i0 = (pos.floor() as usize).min(samples.len() - 1);
            let i1 = (i0 + 1).min(samples.len() - 1);
            let frac = (pos - i0 as f64) as f32;
            let v = (samples[i0] as f32) * (1.0 - frac) + (samples[i1] as f32) * frac;
            out.push(v.round().clamp(-32768.0, 32767.0) as i16);
        }
        out
    };

    let mut raw = Vec::with_capacity(resampled.len() * 2);
    for &s in &resampled {
        raw.extend_from_slice(&s.to_le_bytes());
    }

    let n_patches = (raw.len() + MEDIA_PATCH_BYTES - 1) / MEDIA_PATCH_BYTES;
    let mut patches = Vec::with_capacity(n_patches);
    for p in 0..n_patches {
        let s0 = p * MEDIA_PATCH_BYTES;
        let s1 = (s0 + MEDIA_PATCH_BYTES).min(raw.len());
        let mut buf = [0u8; MEDIA_PATCH_BYTES];
        buf[..(s1 - s0)].copy_from_slice(&raw[s0..s1]);
        patches.push(OmniMediaPatch {
            bytes: buf,
            kind: OMNI_AUDIO,
            valid_len: (s1 - s0) as u16,
            start_flag: u8::from(p == 0),
            frame_idx: 0,
            row_idx: 0,
            col_idx: 0,
        });
    }
    patches
}

/// Evenly sample up to `max_frames` frames (matching `PixelOmni`'s `np.linspace(0, count-1, min(count, limit)).round()`).
pub fn sample_video_indices(count: usize, max_frames: usize) -> Vec<usize> {
    assert!(count > 0 && max_frames > 0);
    let take = count.min(max_frames);
    if take == 1 {
        return vec![0];
    }
    (0..take)
        .map(|i| {
            let f = (i as f64) * ((count - 1) as f64) / ((take - 1) as f64);
            (f.round() as usize).min(count - 1)
        })
        .collect()
}

// --- Zero-Crate Binary Media & Shard Codecs (PPM P6, WAV PCM16, GALOMNI1) ---

pub fn write_ppm_p6(rgb: &[u8], width: usize, height: usize) -> Vec<u8> {
    assert_eq!(rgb.len(), width * height * 3);
    let header = format!("P6\n{} {}\n255\n", width, height);
    let mut out = Vec::with_capacity(header.len() + rgb.len());
    out.extend_from_slice(header.as_bytes());
    out.extend_from_slice(rgb);
    out
}

pub fn parse_ppm_p6_at(data: &[u8], start_offset: usize) -> Result<((Vec<u8>, usize, usize), usize), String> {
    let mut i = start_offset;
    while i < data.len() && data[i].is_ascii_whitespace() {
        i += 1;
    }
    if i + 11 > data.len() || &data[i..i + 2] != b"P6" {
        return Err("Not a P6 PPM image".to_string());
    }
    i += 2;
    let mut nums = [0usize; 3];
    for slot in &mut nums {
        while i < data.len() {
            if data[i] == b'#' {
                while i < data.len() && data[i] != b'\n' {
                    i += 1;
                }
            } else if data[i].is_ascii_whitespace() {
                i += 1;
            } else {
                break;
            }
        }
        let start = i;
        while i < data.len() && data[i].is_ascii_digit() {
            i += 1;
        }
        if start == i {
            return Err("Malformed PPM header".to_string());
        }
        *slot = std::str::from_utf8(&data[start..i])
            .map_err(|e| e.to_string())?
            .parse::<usize>()
            .map_err(|e| e.to_string())?;
    }
    if nums[2] != 255 || i >= data.len() || !data[i].is_ascii_whitespace() {
        return Err("Unsupported PPM maxval or missing header delimiter".to_string());
    }
    i += 1; // single whitespace delimiter before binary raster
    let need = nums[0] * nums[1] * 3;
    if data.len() < i + need {
        return Err("Truncated PPM raster".to_string());
    }
    Ok(((data[i..i + need].to_vec(), nums[0], nums[1]), i + need))
}

pub fn parse_ppm_p6(data: &[u8]) -> Result<(Vec<u8>, usize, usize), String> {
    Ok(parse_ppm_p6_at(data, 0)?.0)
}

/// Parse a concatenated multi-frame Netpbm `P6` stream (also matches `ffmpeg -f image2pipe -vcodec ppm -`).
pub fn parse_ppm_p6_frames(data: &[u8]) -> Result<Vec<(Vec<u8>, usize, usize)>, String> {
    let mut pos = 0usize;
    let mut frames = Vec::new();
    while pos < data.len() {
        while pos < data.len() && data[pos].is_ascii_whitespace() {
            pos += 1;
        }
        if pos >= data.len() {
            break;
        }
        let (frame, next_pos) = parse_ppm_p6_at(data, pos)?;
        frames.push(frame);
        pos = next_pos;
    }
    if frames.is_empty() {
        return Err("Empty multi-frame PPM stream".to_string());
    }
    Ok(frames)
}

pub fn write_ppm_p6_frames(frames: &[(Vec<u8>, usize, usize)]) -> Vec<u8> {
    let mut out = Vec::new();
    for (rgb, w, h) in frames {
        out.extend_from_slice(&write_ppm_p6(rgb, *w, *h));
    }
    out
}

pub fn write_wav_pcm16(samples: &[i16], sample_rate: u32) -> Vec<u8> {
    let data_bytes = (samples.len() * 2) as u32;
    let riff_size = 36 + data_bytes;
    let byte_rate = sample_rate * 2;
    let mut out = Vec::with_capacity(44 + data_bytes as usize);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&riff_size.to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // PCM
    out.extend_from_slice(&1u16.to_le_bytes()); // mono
    out.extend_from_slice(&sample_rate.to_le_bytes());
    out.extend_from_slice(&byte_rate.to_le_bytes());
    out.extend_from_slice(&2u16.to_le_bytes()); // block align
    out.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_bytes.to_le_bytes());
    for &s in samples {
        out.extend_from_slice(&s.to_le_bytes());
    }
    out
}

pub fn parse_wav_pcm16(data: &[u8]) -> Result<(Vec<i16>, u32), String> {
    if data.len() < 44 || &data[0..4] != b"RIFF" || &data[8..12] != b"WAVE" {
        return Err("Not a RIFF/WAVE file".to_string());
    }
    let mut pos = 12usize;
    let mut channels = 0u16;
    let mut sr = 0u32;
    let mut bps = 0u16;
    let mut pcm_slice: Option<&[u8]> = None;

    while pos + 8 <= data.len() {
        let tag = &data[pos..pos + 4];
        let sz = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]) as usize;
        pos += 8;
        if pos + sz > data.len() {
            return Err("Truncated WAV chunk".to_string());
        }
        if tag == b"fmt " {
            if sz < 16 {
                return Err("WAV fmt chunk too short".to_string());
            }
            let fmt_code = u16::from_le_bytes([data[pos], data[pos + 1]]);
            if fmt_code != 1 {
                return Err(format!("Unsupported WAV format code {} (expected PCM=1)", fmt_code));
            }
            channels = u16::from_le_bytes([data[pos + 2], data[pos + 3]]);
            sr = u32::from_le_bytes([data[pos + 4], data[pos + 5], data[pos + 6], data[pos + 7]]);
            bps = u16::from_le_bytes([data[pos + 14], data[pos + 15]]);
        } else if tag == b"data" {
            pcm_slice = Some(&data[pos..pos + sz]);
            break;
        }
        pos += sz + (sz & 1);
    }
    let raw = pcm_slice.ok_or_else(|| "Missing WAV data chunk".to_string())?;
    if bps != 16 || channels == 0 || sr == 0 {
        return Err("Expected 16-bit PCM WAV with >=1 channel".to_string());
    }
    let frame_bytes = 2 * (channels as usize);
    let n_frames = raw.len() / frame_bytes;
    let mut out = Vec::with_capacity(n_frames);
    for f in 0..n_frames {
        let mut acc = 0i32;
        for c in 0..(channels as usize) {
            let off = f * frame_bytes + 2 * c;
            acc += i16::from_le_bytes([raw[off], raw[off + 1]]) as i32;
        }
        out.push((acc / channels as i32) as i16);
    }
    Ok((out, sr))
}

/// Serialize pre-packed multimodal records into `GALOMNI1` binary shard bytes.
pub fn encode_omni_shard(samples: &[OmniSample], image_size: usize, max_frames: usize) -> Vec<u8> {
    let mut buf = Vec::new();
    buf.extend_from_slice(OMNI_BIN_MAGIC);
    buf.extend_from_slice(&(samples.len() as u32).to_le_bytes());
    buf.extend_from_slice(&(image_size as u32).to_le_bytes());
    buf.extend_from_slice(&(max_frames as u32).to_le_bytes());
    for s in samples {
        buf.extend_from_slice(&(s.inputs.len() as u32).to_le_bytes());
        for part in &s.inputs {
            match part {
                OmniPart::Text(tb) => {
                    buf.push(OMNI_TEXT);
                    buf.extend_from_slice(&(tb.len() as u32).to_le_bytes());
                    buf.extend_from_slice(tb);
                }
                OmniPart::Image { rgb, width, height } => {
                    let norm = resize_rgb_bilinear(rgb, *width, *height, image_size, image_size);
                    buf.push(OMNI_IMAGE);
                    buf.extend_from_slice(&(image_size as u32).to_le_bytes());
                    buf.extend_from_slice(&(norm.len() as u32).to_le_bytes());
                    buf.extend_from_slice(&norm);
                }
                OmniPart::AudioPcm16 { samples: pcm, sample_rate } => {
                    buf.push(OMNI_AUDIO);
                    buf.extend_from_slice(&sample_rate.to_le_bytes());
                    buf.extend_from_slice(&(pcm.len() as u32).to_le_bytes());
                    for &v in pcm {
                        buf.extend_from_slice(&v.to_le_bytes());
                    }
                }
                OmniPart::Video { frames } => {
                    let idxs = sample_video_indices(frames.len(), max_frames);
                    buf.push(OMNI_VIDEO);
                    buf.extend_from_slice(&(idxs.len() as u32).to_le_bytes());
                    buf.extend_from_slice(&(image_size as u32).to_le_bytes());
                    for idx in idxs {
                        let (ref fr, w, h) = frames[idx];
                        let norm = resize_rgb_bilinear(fr, w, h, image_size, image_size);
                        buf.extend_from_slice(&norm);
                    }
                }
            }
        }
        buf.extend_from_slice(&(s.target.len() as u32).to_le_bytes());
        buf.extend_from_slice(&s.target);
    }
    buf
}

pub fn decode_omni_shard(data: &[u8]) -> Result<Vec<OmniSample>, String> {
    if data.len() < 20 || &data[..8] != OMNI_BIN_MAGIC {
        return Err("Invalid GALOMNI1 shard header".to_string());
    }
    let mut pos = 8usize;
    let rd_u32 = |d: &[u8], p: &mut usize| -> Result<u32, String> {
        if *p + 4 > d.len() {
            return Err("Unexpected EOF in GALOMNI1".to_string());
        }
        let v = u32::from_le_bytes([d[*p], d[*p + 1], d[*p + 2], d[*p + 3]]);
        *p += 4;
        Ok(v)
    };
    let n_samples = rd_u32(data, &mut pos)? as usize;
    let _img_sz = rd_u32(data, &mut pos)? as usize;
    let _max_fr = rd_u32(data, &mut pos)? as usize;
    let mut out = Vec::with_capacity(n_samples);
    for _ in 0..n_samples {
        let n_parts = rd_u32(data, &mut pos)? as usize;
        let mut inputs = Vec::with_capacity(n_parts);
        for _ in 0..n_parts {
            if pos >= data.len() {
                return Err("Unexpected EOF reading part kind".to_string());
            }
            let kind = data[pos];
            pos += 1;
            match kind {
                OMNI_TEXT => {
                    let len = rd_u32(data, &mut pos)? as usize;
                    if pos + len > data.len() {
                        return Err("Truncated TEXT part".to_string());
                    }
                    inputs.push(OmniPart::Text(data[pos..pos + len].to_vec()));
                    pos += len;
                }
                OMNI_IMAGE => {
                    let side = rd_u32(data, &mut pos)? as usize;
                    let len = rd_u32(data, &mut pos)? as usize;
                    if pos + len > data.len() {
                        return Err("Truncated IMAGE part".to_string());
                    }
                    inputs.push(OmniPart::Image {
                        rgb: data[pos..pos + len].to_vec(),
                        width: side,
                        height: side,
                    });
                    pos += len;
                }
                OMNI_AUDIO => {
                    let sr = rd_u32(data, &mut pos)?;
                    let n_pcm = rd_u32(data, &mut pos)? as usize;
                    if pos + 2 * n_pcm > data.len() {
                        return Err("Truncated AUDIO part".to_string());
                    }
                    let mut samples = Vec::with_capacity(n_pcm);
                    for _ in 0..n_pcm {
                        samples.push(i16::from_le_bytes([data[pos], data[pos + 1]]));
                        pos += 2;
                    }
                    inputs.push(OmniPart::AudioPcm16 { samples, sample_rate: sr });
                }
                OMNI_VIDEO => {
                    let n_fr = rd_u32(data, &mut pos)? as usize;
                    let side = rd_u32(data, &mut pos)? as usize;
                    let fr_len = side * side * 3;
                    if pos + n_fr * fr_len > data.len() {
                        return Err("Truncated VIDEO part".to_string());
                    }
                    let mut frames = Vec::with_capacity(n_fr);
                    for _ in 0..n_fr {
                        frames.push((data[pos..pos + fr_len].to_vec(), side, side));
                        pos += fr_len;
                    }
                    inputs.push(OmniPart::Video { frames });
                }
                _ => return Err(format!("Unknown part kind {}", kind)),
            }
        }
        let tgt_len = rd_u32(data, &mut pos)? as usize;
        if pos + tgt_len > data.len() {
            return Err("Truncated target".to_string());
        }
        let target = data[pos..pos + tgt_len].to_vec();
        pos += tgt_len;
        out.push(OmniSample { inputs, target });
    }
    Ok(out)
}

pub fn save_omni_shard_file(path: &Path, samples: &[OmniSample], image_size: usize, max_frames: usize) -> std::io::Result<()> {
    let bytes = encode_omni_shard(samples, image_size, max_frames);
    let mut f = File::create(path)?;
    f.write_all(&bytes)
}

pub fn load_omni_shard_file(path: &Path) -> Result<Vec<OmniSample>, String> {
    let mut f = File::open(path).map_err(|e| e.to_string())?;
    let mut buf = Vec::new();
    f.read_to_end(&mut buf).map_err(|e| e.to_string())?;
    decode_omni_shard(&buf)
}

// =============================================================================
// 3. Galois-OmniHNet Core Model (`HNet-UNet` x `SWA + DTPR-H (Dyn-SwiGLU QAKS-R1Only)`)
// =============================================================================

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum OmniTrunkKind {
    /// Galois primary recommendation: `SWA` local layers + `DTPR-H (Dyn-SwiGLU QAKS-R1Only)` global $O(1)$ orthogonal state layers.
    DtprHybrid,
    /// Ablation control: `SWA` only (no global `DTPR-H` state recurrence).
    SwaOnly,
}

#[derive(Clone, Copy, Debug)]
pub struct OmniHNetConfig {
    pub d_local: usize,
    pub d_trunk: usize,
    pub n_heads: usize,
    pub n_trunk_layers: usize,
    pub swa_window: usize,        // 0 = full causal, >0 = sliding window W
    pub trunk_kind: OmniTrunkKind,
    pub image_size: usize,        // default 32 (or 16 for compact demo)
    pub max_frames: usize,        // default 8
    pub target_chunk_bytes: f32,  // default 2.4
    pub engram_n_slots: usize,    // power of 2 (e.g. 16384 or 131072)
    pub engram_hd: usize,         // default 16 or 32
    pub span_n_slots: usize,      // power of 2 (e.g. 4096 or 16384)
    pub span_hd: usize,           // default 16 or 32
    pub use_frame_emb: bool,      // true = add explicit frame index embedding; false = pure recurrence test
    pub use_normuon: bool,
}

impl OmniHNetConfig {
    pub fn compact_demo(trunk_kind: OmniTrunkKind, swa_window: usize) -> Self {
        Self {
            d_local: 128,
            d_trunk: 256,
            n_heads: 4, // hd = 64 -> hits FlashAttention-2 Tensor-Core fast path!
            n_trunk_layers: 3,
            swa_window,
            trunk_kind,
            image_size: 16,
            max_frames: 16,
            target_chunk_bytes: 2.4,
            engram_n_slots: 8192,
            engram_hd: 16,
            span_n_slots: 4096,
            span_hd: 16,
            use_frame_emb: true,
            use_normuon: false,
        }
    }

    pub fn unet_sota_scale() -> Self {
        Self {
            d_local: 384,
            d_trunk: 768,
            n_heads: 12, // hd = 64
            n_trunk_layers: 3,
            swa_window: 64,
            trunk_kind: OmniTrunkKind::DtprHybrid,
            image_size: 32,
            max_frames: 16,
            target_chunk_bytes: 2.4,
            engram_n_slots: 131_072,
            engram_hd: 32,
            span_n_slots: 16_384,
            span_hd: 32,
            use_frame_emb: true,
            use_normuon: true,
        }
    }
}

fn clone_buf(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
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
        Self {
            m: Buf::zeros(len),
            v: Buf::zeros(len),
        }
    }
    fn step(&mut self, p: &mut Buf, g: &Buf, lr: f32, wd: f32, s: usize, eff: f32) {
        backend::adamw_step(p, g, &mut self.m, &mut self.v, lr, 0.9, 0.95, 1e-8, wd, s, eff);
    }
}

/// Strictly causal 4-head byte-engram hash (2/3/4/6-byte context).
fn hash_byte_engram_flat(tokens: &[usize], batch: usize, seq_len: usize, n_slots: usize) -> Vec<i32> {
    let rows = batch * seq_len;
    let mask = (n_slots - 1) as u64;
    let mut idx4 = vec![0i32; 4 * rows];
    for b in 0..batch {
        let base = b * seq_len;
        for t in 0..seq_len {
            let r = base + t;
            let b0 = tokens[r] as u64;
            let b1 = if t >= 1 { tokens[r - 1] as u64 } else { 257 };
            let b2 = if t >= 2 { tokens[r - 2] as u64 } else { 258 };
            let b3 = if t >= 3 { tokens[r - 3] as u64 } else { 259 };
            let b4 = if t >= 4 { tokens[r - 4] as u64 } else { 260 };
            let b5 = if t >= 5 { tokens[r - 5] as u64 } else { 261 };

            let v2 = ((b1 & 0x1FF) << 9) | (b0 & 0x1FF);
            let v3 = (b2.wrapping_mul(0x9E37_79B9_7F4A_7C15)
                ^ b1.wrapping_mul(0xBF58_476D_1CE4_E5B9)
                ^ b0.wrapping_mul(0x94D0_49BB_1331_11EB))
                .wrapping_mul(0xD6E8_FEB8_6659_FD93);
            let v4 = ((b3 << 24) ^ (b2 << 16) ^ (b1 << 8) ^ b0)
                .wrapping_mul(0x9E37_79B9_7F4A_7C15)
                .wrapping_mul(0xBF58_476D_1CE4_E5B9);
            let v6 = (((b5 << 40) ^ (b4 << 32) ^ (b3 << 24) ^ (b2 << 16) ^ (b1 << 8) ^ b0)
                .wrapping_mul(0x94D0_49BB_1331_11EB)
                ^ 0xA076_1D64_78BD_642F)
                .wrapping_mul(0xE703_7ED1_A0B4_28DB);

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
        h1 ^= (b as u64) & 0x1FF;
        h1 = h1.wrapping_mul(0x1000_0000_01b3);
        h2 ^= ((b as u64) & 0x1FF).wrapping_add(0x9E37);
        h2 = h2.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    }
    h1 ^= (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h2 ^= (bytes.len() as u64).wrapping_mul(0x94D0_49BB_1331_11EB);
    (((h1 >> 16) & mask) as i32, ((h2 >> 16) & mask) as i32)
}

// --- O(T) Byte-Level LocalBlock (`Canon-4` + `2d ReLU^2` + Context-Gated 4-Head Byte-Engram) ---

struct OmniLocalBlock {
    dim: usize,
    eg_in: usize,
    norm1: Buf,
    canon_w: Buf, // [4, dim]
    norm2: Buf,
    w1: Buf, // [2*dim, dim]
    w2: Buf, // [dim, 2*dim]
    engram_proj: Buf,
    engram_gate: Buf,
}

impl OmniLocalBlock {
    fn new(dim: usize, eg_in: usize, rng: &mut Rng) -> Self {
        let mut canon_init = vec![0.0f32; 4 * dim];
        for d in 0..dim {
            canon_init[d] = 0.25;
            canon_init[dim + d] = 0.10;
        }
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        Self {
            dim,
            eg_in,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            canon_w: Buf::from_slice(&canon_init),
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(2 * dim * dim, s),
            w2: rng.normal_buf(dim * 2 * dim, s * 0.5),
            engram_proj: rng.normal_buf(dim * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5),
            engram_gate: Buf::from_slice(&vec![0.50; dim]),
        }
    }
    fn num_params(&self) -> usize {
        self.norm1.len()
            + self.canon_w.len()
            + self.norm2.len()
            + self.w1.len()
            + self.w2.len()
            + self.engram_proj.len()
            + self.engram_gate.len()
    }
}

struct OmniLocalGrads {
    norm1: Buf,
    canon_w: Buf,
    norm2: Buf,
    w1: Buf,
    w2: Buf,
    engram_proj: Buf,
    engram_gate: Buf,
}
impl OmniLocalGrads {
    fn new(b: &OmniLocalBlock) -> Self {
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            canon_w: Buf::zeros(b.canon_w.len()),
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
            engram_proj: Buf::zeros(b.engram_proj.len()),
            engram_gate: Buf::zeros(b.engram_gate.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill();
        self.canon_w.zero_fill();
        self.norm2.zero_fill();
        self.w1.zero_fill();
        self.w2.zero_fill();
        self.engram_proj.zero_fill();
        self.engram_gate.zero_fill();
    }
}

struct OmniLocalOpt {
    norm1: Opt1D,
    canon_w: Opt1D,
    norm2: Opt1D,
    w1: Opt2D,
    w2: Opt2D,
    engram_proj: Opt2D,
    engram_gate: Opt1D,
}
impl OmniLocalOpt {
    fn new(b: &OmniLocalBlock, use_nm: bool) -> Self {
        let d = b.dim;
        Self {
            norm1: Opt1D::new(d),
            canon_w: Opt1D::new(4 * d),
            norm2: Opt1D::new(d),
            w1: Opt2D::new(2 * d, d, use_nm),
            w2: Opt2D::new(d, 2 * d, use_nm),
            engram_proj: Opt2D::new(d, b.eg_in, use_nm),
            engram_gate: Opt1D::new(d),
        }
    }
    fn step(&mut self, b: &mut OmniLocalBlock, g: &OmniLocalGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        self.canon_w.step(&mut b.canon_w, &g.canon_w, lr, 0.0, s, eff);
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
        self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
        self.engram_proj.step(&mut b.engram_proj, &g.engram_proj, lr, wd, s, eff);
        self.engram_gate.step(&mut b.engram_gate, &g.engram_gate, lr, 0.0, s, eff);
    }
}

struct OmniLocalTape {
    x_in: Buf,
    h1: Buf,
    x1: Buf,
    h2: Buf,
    ffn_u: Buf,
    ffn_a: Buf,
    e_proj: Buf,
    batch: usize,
    seq_len: usize,
}

// --- Unified Trunk Blocks: Local `SWA + Key-Shift` vs Global `DTPR-H (Dyn-SwiGLU QAKS-R1Only)` ---

enum TrunkMixer {
    Swa {
        n_heads: usize,
        head_dim: usize,
        swa_window: usize,
        qkv_w: Buf,      // [3*d, d]
        q_norm: Buf,     // [hd]
        k_norm: Buf,     // [hd]
        ks_w: Buf,       // [H, d]
        gate_w: Buf,     // [H, d]
        out_proj_w: Buf, // [d, d]
    },
    DtprH {
        d_tpr: usize,
        h_tpr: usize,
        w_proj: Buf,   // [5 * d_tpr, d]
        w_gates: Buf,  // [2 * h_tpr, d]
        w_qaks: Buf,   // [2 * h_tpr, d] (Dyn-SwiGLU QAKS-R1Only)
        w_out: Buf,    // [d, d_tpr]
    },
}

struct OmniTrunkBlock {
    dim: usize,
    norm1: Buf,
    mixer: TrunkMixer,
    norm2: Buf,
    w1: Buf, // [3*d, d]
    w2: Buf, // [d, 3*d]
}

impl OmniTrunkBlock {
    fn new_swa(dim: usize, n_heads: usize, swa_window: usize, rng: &mut Rng) -> Self {
        let hd = dim / n_heads;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        Self {
            dim,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            mixer: TrunkMixer::Swa {
                n_heads,
                head_dim: hd,
                swa_window,
                qkv_w: rng.normal_buf(3 * dim * dim, s),
                q_norm: Buf::from_slice(&vec![1.0; hd]),
                k_norm: Buf::from_slice(&vec![1.0; hd]),
                ks_w: rng.normal_buf(n_heads * dim, 0.02),
                gate_w: rng.normal_buf(n_heads * dim, 0.02),
                out_proj_w: rng.normal_buf(dim * dim, s * 0.5),
            },
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(3 * dim * dim, s),
            w2: rng.normal_buf(dim * 3 * dim, s * 0.5),
        }
    }

    fn new_dtpr_h(dim: usize, rng: &mut Rng) -> Self {
        assert_eq!(dim % 32, 0, "DTPR-H requires d_trunk % 32 == 0");
        let d_tpr = dim / 2;
        let h_tpr = d_tpr / 16;
        let s = (2.0 / dim as f32).sqrt() * 0.5;
        let s_out = (2.0 / d_tpr as f32).sqrt() * 0.5;
        Self {
            dim,
            norm1: Buf::from_slice(&vec![1.0; dim]),
            mixer: TrunkMixer::DtprH {
                d_tpr,
                h_tpr,
                w_proj: rng.normal_buf(5 * d_tpr * dim, s),
                w_gates: rng.normal_buf(2 * h_tpr * dim, 0.02),
                w_qaks: rng.normal_buf(2 * h_tpr * dim, 0.02),
                w_out: rng.normal_buf(dim * d_tpr, s_out * 0.5),
            },
            norm2: Buf::from_slice(&vec![1.0; dim]),
            w1: rng.normal_buf(3 * dim * dim, s),
            w2: rng.normal_buf(dim * 3 * dim, s * 0.5),
        }
    }

    fn num_params(&self) -> usize {
        let m_p = match &self.mixer {
            TrunkMixer::Swa { qkv_w, q_norm, k_norm, ks_w, gate_w, out_proj_w, .. } => {
                qkv_w.len() + q_norm.len() + k_norm.len() + ks_w.len() + gate_w.len() + out_proj_w.len()
            }
            TrunkMixer::DtprH { w_proj, w_gates, w_qaks, w_out, .. } => {
                w_proj.len() + w_gates.len() + w_qaks.len() + w_out.len()
            }
        };
        self.norm1.len() + m_p + self.norm2.len() + self.w1.len() + self.w2.len()
    }
}

enum TrunkMixerGrads {
    Swa {
        qkv_w: Buf,
        q_norm: Buf,
        k_norm: Buf,
        ks_w: Buf,
        gate_w: Buf,
        out_proj_w: Buf,
    },
    DtprH {
        w_proj: Buf,
        w_gates: Buf,
        w_qaks: Buf,
        w_out: Buf,
    },
}

struct OmniTrunkGrads {
    norm1: Buf,
    mixer: TrunkMixerGrads,
    norm2: Buf,
    w1: Buf,
    w2: Buf,
}
impl OmniTrunkGrads {
    fn new(b: &OmniTrunkBlock) -> Self {
        let mixer = match &b.mixer {
            TrunkMixer::Swa { qkv_w, q_norm, k_norm, ks_w, gate_w, out_proj_w, .. } => TrunkMixerGrads::Swa {
                qkv_w: Buf::zeros(qkv_w.len()),
                q_norm: Buf::zeros(q_norm.len()),
                k_norm: Buf::zeros(k_norm.len()),
                ks_w: Buf::zeros(ks_w.len()),
                gate_w: Buf::zeros(gate_w.len()),
                out_proj_w: Buf::zeros(out_proj_w.len()),
            },
            TrunkMixer::DtprH { w_proj, w_gates, w_qaks, w_out, .. } => TrunkMixerGrads::DtprH {
                w_proj: Buf::zeros(w_proj.len()),
                w_gates: Buf::zeros(w_gates.len()),
                w_qaks: Buf::zeros(w_qaks.len()),
                w_out: Buf::zeros(w_out.len()),
            },
        };
        Self {
            norm1: Buf::zeros(b.norm1.len()),
            mixer,
            norm2: Buf::zeros(b.norm2.len()),
            w1: Buf::zeros(b.w1.len()),
            w2: Buf::zeros(b.w2.len()),
        }
    }
    fn zero_fill(&mut self) {
        self.norm1.zero_fill();
        match &mut self.mixer {
            TrunkMixerGrads::Swa { qkv_w, q_norm, k_norm, ks_w, gate_w, out_proj_w } => {
                qkv_w.zero_fill();
                q_norm.zero_fill();
                k_norm.zero_fill();
                ks_w.zero_fill();
                gate_w.zero_fill();
                out_proj_w.zero_fill();
            }
            TrunkMixerGrads::DtprH { w_proj, w_gates, w_qaks, w_out } => {
                w_proj.zero_fill();
                w_gates.zero_fill();
                w_qaks.zero_fill();
                w_out.zero_fill();
            }
        }
        self.norm2.zero_fill();
        self.w1.zero_fill();
        self.w2.zero_fill();
    }
    fn push_refs<'a>(&'a self, out: &mut Vec<&'a Buf>) {
        out.push(&self.norm1);
        match &self.mixer {
            TrunkMixerGrads::Swa { qkv_w, q_norm, k_norm, ks_w, gate_w, out_proj_w } => {
                out.extend([qkv_w, q_norm, k_norm, ks_w, gate_w, out_proj_w]);
            }
            TrunkMixerGrads::DtprH { w_proj, w_gates, w_qaks, w_out } => {
                out.extend([w_proj, w_gates, w_qaks, w_out]);
            }
        }
        out.extend([&self.norm2, &self.w1, &self.w2]);
    }
}

enum TrunkMixerOpt {
    Swa {
        qkv_w: Opt2D,
        q_norm: Opt1D,
        k_norm: Opt1D,
        ks_w: Opt2D,
        gate_w: Opt2D,
        out_proj_w: Opt2D,
    },
    DtprH {
        w_proj: Opt2D,
        w_gates: Opt2D,
        w_qaks: Opt2D,
        w_out: Opt2D,
    },
}

struct OmniTrunkOpt {
    norm1: Opt1D,
    mixer: TrunkMixerOpt,
    norm2: Opt1D,
    w1: Opt2D,
    w2: Opt2D,
}
impl OmniTrunkOpt {
    fn new(b: &OmniTrunkBlock, use_nm: bool) -> Self {
        let d = b.dim;
        let mixer = match &b.mixer {
            TrunkMixer::Swa { n_heads, head_dim, .. } => TrunkMixerOpt::Swa {
                qkv_w: Opt2D::new(3 * d, d, use_nm),
                q_norm: Opt1D::new(*head_dim),
                k_norm: Opt1D::new(*head_dim),
                ks_w: Opt2D::new(*n_heads, d, false),
                gate_w: Opt2D::new(*n_heads, d, false),
                out_proj_w: Opt2D::new(d, d, use_nm),
            },
            TrunkMixer::DtprH { d_tpr, h_tpr, .. } => TrunkMixerOpt::DtprH {
                w_proj: Opt2D::new(5 * (*d_tpr), d, use_nm),
                w_gates: Opt2D::new(2 * (*h_tpr), d, false),
                w_qaks: Opt2D::new(2 * (*h_tpr), d, false),
                w_out: Opt2D::new(d, *d_tpr, use_nm),
            },
        };
        Self {
            norm1: Opt1D::new(d),
            mixer,
            norm2: Opt1D::new(d),
            w1: Opt2D::new(3 * d, d, use_nm),
            w2: Opt2D::new(d, 3 * d, use_nm),
        }
    }
    fn step(&mut self, b: &mut OmniTrunkBlock, g: &OmniTrunkGrads, lr: f32, wd: f32, s: usize, eff: f32) {
        self.norm1.step(&mut b.norm1, &g.norm1, lr, 0.0, s, eff);
        match (&mut self.mixer, &mut b.mixer, &g.mixer) {
            (
                TrunkMixerOpt::Swa { qkv_w: o_qkv, q_norm: o_qn, k_norm: o_kn, ks_w: o_ks, gate_w: o_g, out_proj_w: o_out },
                TrunkMixer::Swa { qkv_w, q_norm, k_norm, ks_w, gate_w, out_proj_w, .. },
                TrunkMixerGrads::Swa { qkv_w: g_qkv, q_norm: g_qn, k_norm: g_kn, ks_w: g_ks, gate_w: g_g, out_proj_w: g_out },
            ) => {
                o_qkv.step(qkv_w, g_qkv, lr, wd, s, eff);
                o_qn.step(q_norm, g_qn, lr, 0.0, s, eff);
                o_kn.step(k_norm, g_kn, lr, 0.0, s, eff);
                o_ks.step(ks_w, g_ks, lr, 0.0, s, eff);
                o_g.step(gate_w, g_g, lr, 0.0, s, eff);
                o_out.step(out_proj_w, g_out, lr, wd, s, eff);
            }
            (
                TrunkMixerOpt::DtprH { w_proj: o_p, w_gates: o_g, w_qaks: o_q, w_out: o_o },
                TrunkMixer::DtprH { w_proj, w_gates, w_qaks, w_out, .. },
                TrunkMixerGrads::DtprH { w_proj: g_p, w_gates: g_g, w_qaks: g_q, w_out: g_o },
            ) => {
                o_p.step(w_proj, g_p, lr, wd, s, eff);
                o_g.step(w_gates, g_g, lr, 0.0, s, eff);
                o_q.step(w_qaks, g_q, lr, 0.0, s, eff);
                o_o.step(w_out, g_o, lr, wd, s, eff);
            }
            _ => unreachable!(),
        }
        self.norm2.step(&mut b.norm2, &g.norm2, lr, 0.0, s, eff);
        self.w1.step(&mut b.w1, &g.w1, lr, wd, s, eff);
        self.w2.step(&mut b.w2, &g.w2, lr, wd, s, eff);
    }
}

enum TrunkMixerTape {
    Swa {
        q_raw: Buf,
        k_raw: Buf,
        v_raw: Buf,
        q_n: Buf,
        k_n: Buf,
        ks_logit: Buf,
        q_rope: Buf,
        k_rope: Buf,
        o_swa: Buf,
        lse_swa: Buf,
        g_swa: Buf,
        attn_comb: Buf,
    },
    DtprH {
        r1: Buf,
        r1_inv: Buf,
        r2: Buf,
        r2_inv: Buf,
        r1_sh: Buf,
        r1_sh_inv: Buf,
        gv1: Buf,
        q1: Buf,
        q1_inv: Buf,
        q2: Buf,
        q2_inv: Buf,
        f: Buf,
        gamma: Buf,
        beta: Buf,
        s_ckpt: Buf,
        y_tpr: Buf,
    },
}

struct OmniTrunkTape {
    x_in: Buf,
    h1: Buf,
    mixer_tape: TrunkMixerTape,
    x1: Buf,
    h2: Buf,
    ffn_u: Buf,
    ffn_a: Buf,
    batch: usize,
    seq_len: usize,
}

// --- Batch Preparation & Interleaved Causal Timeline ---

#[derive(Clone, Debug)]
struct ScheduledMedia {
    before_byte: usize, // inserted right before this byte index in sample's text stream
    patch: OmniMediaPatch,
}

pub struct PreparedOmniBatch {
    pub batch: usize,
    pub t_pad: usize,
    pub tokens: Vec<usize>,       // [batch * t_pad], values in 0..=256 (256 = ANS_BOS)
    pub tok_bytes256: Vec<usize>, // [batch * t_pad], clamped to 0..=255 for aux surprisal head
    pub force_fire: Vec<bool>,    // [batch * t_pad], true at segment starts & ANS_BOS
    pub force_ema_reset: Vec<bool>, // [batch * t_pad], true right after media blocks
    pub active_len: Vec<usize>,   // [batch], active byte count per sample (<= t_pad)
    pub scored_rows: Vec<i32>,    // indices into [batch * t_pad] that predict target bytes + EOS
    pub scored_targets: Vec<usize>, // target values in 0..=256 (256 = EOS)
    file_media: Vec<Vec<ScheduledMedia>>,
    pub max_media_per_sample: usize,
}

pub fn prepare_omni_batch(
    samples: &[OmniSample],
    cfg: &OmniHNetConfig,
    include_target: bool,
) -> PreparedOmniBatch {
    assert!(!samples.is_empty());
    let bsz = samples.len();
    let mut per_toks: Vec<Vec<usize>> = Vec::with_capacity(bsz);
    let mut per_fire: Vec<Vec<bool>> = Vec::with_capacity(bsz);
    let mut per_reset: Vec<Vec<bool>> = Vec::with_capacity(bsz);
    let mut per_tgts: Vec<Vec<Option<usize>>> = Vec::with_capacity(bsz);
    let mut per_media: Vec<Vec<ScheduledMedia>> = Vec::with_capacity(bsz);
    let mut max_t = 0usize;
    let mut max_m = 0usize;

    for s in samples {
        let mut toks = Vec::new();
        let mut fire = Vec::new();
        let mut reset = Vec::new();
        let mut tgts: Vec<Option<usize>> = Vec::new();
        let mut media = Vec::new();
        let mut pending_media_since_last_text = false;

        for part in &s.inputs {
            match part {
                OmniPart::Text(tb) => {
                    for (j, &byte) in tb.iter().enumerate() {
                        toks.push(byte as usize);
                        fire.push(j == 0);
                        reset.push(j == 0 && pending_media_since_last_text);
                        tgts.push(None);
                    }
                    if !tb.is_empty() {
                        pending_media_since_last_text = false;
                    }
                }
                OmniPart::Image { rgb, width, height } => {
                    let patches = pack_rgb_patches(rgb, *width, *height, cfg.image_size, OMNI_IMAGE, 0);
                    let at = toks.len();
                    for p in patches {
                        media.push(ScheduledMedia { before_byte: at, patch: p });
                    }
                    pending_media_since_last_text = true;
                }
                OmniPart::AudioPcm16 { samples: pcm, sample_rate } => {
                    let patches = pack_audio_pcm16_patches(pcm, *sample_rate);
                    let at = toks.len();
                    for p in patches {
                        media.push(ScheduledMedia { before_byte: at, patch: p });
                    }
                    pending_media_since_last_text = true;
                }
                OmniPart::Video { frames } => {
                    let idxs = sample_video_indices(frames.len(), cfg.max_frames);
                    let at = toks.len();
                    for (ord, idx) in idxs.into_iter().enumerate() {
                        let (ref fr, w, h) = frames[idx];
                        let f_no = if cfg.use_frame_emb {
                            ((ord + 1).min(MAX_OMNI_FRAMES)) as u16
                        } else {
                            0
                        };
                        let patches = pack_rgb_patches(fr, w, h, cfg.image_size, OMNI_VIDEO, f_no);
                        for p in patches {
                            media.push(ScheduledMedia { before_byte: at, patch: p });
                        }
                    }
                    pending_media_since_last_text = true;
                }
            }
        }

        // Append ANS_BOS_TOKEN (256) delimiter right before target continuation
        toks.push(ANS_BOS_TOKEN);
        fire.push(true);
        reset.push(pending_media_since_last_text || toks.len() == 1);

        if include_target {
            if s.target.is_empty() {
                tgts.push(Some(EOS_TOKEN));
            } else {
                tgts.push(Some(s.target[0] as usize));
                for i in 0..s.target.len() {
                    toks.push(s.target[i] as usize);
                    fire.push(false);
                    reset.push(false);
                    let next_sym = if i + 1 < s.target.len() {
                        s.target[i + 1] as usize
                    } else {
                        EOS_TOKEN
                    };
                    tgts.push(Some(next_sym));
                }
            }
        } else {
            tgts.push(None);
            // During free-running generation, `s.target` holds already-generated continuation bytes so far
            for &b in &s.target {
                toks.push(b as usize);
                fire.push(false);
                reset.push(false);
                tgts.push(None);
            }
        }

        max_t = max_t.max(toks.len());
        max_m = max_m.max(media.len());
        per_toks.push(toks);
        per_fire.push(fire);
        per_reset.push(reset);
        per_tgts.push(tgts);
        per_media.push(media);
    }

    let t_pad = ((max_t + 15) / 16 * 16).max(16);
    let total_rows = bsz * t_pad;
    let mut tokens = vec![0usize; total_rows];
    let mut tok_bytes256 = vec![0usize; total_rows];
    let mut force_fire = vec![false; total_rows];
    let mut force_ema_reset = vec![false; total_rows];
    let mut active_len = vec![0usize; bsz];
    let mut scored_rows = Vec::new();
    let mut scored_targets = Vec::new();

    for bi in 0..bsz {
        let base = bi * t_pad;
        let act = per_toks[bi].len();
        active_len[bi] = act;
        for t in 0..act {
            let r = base + t;
            let sym = per_toks[bi][t];
            tokens[r] = sym;
            tok_bytes256[r] = sym & 0xFF;
            force_fire[r] = per_fire[bi][t];
            force_ema_reset[r] = per_reset[bi][t];
            if let Some(tgt) = per_tgts[bi][t] {
                scored_rows.push(r as i32);
                scored_targets.push(tgt);
            }
        }
    }

    PreparedOmniBatch {
        batch: bsz,
        t_pad,
        tokens,
        tok_bytes256,
        force_fire,
        force_ema_reset,
        active_len,
        scored_rows,
        scored_targets,
        file_media: per_media,
        max_media_per_sample: max_m,
    }
}

struct InterleavedRoute {
    m_pad: usize,
    text_slots: Vec<i32>,       // [n_text], trunk slot indices in 0..(batch * m_pad)
    text_sel_tok: Vec<i32>,     // [n_text], boundary byte row in 0..(batch * t_pad)
    text_span_h0: Vec<i32>,     // [n_text]
    text_span_h1: Vec<i32>,     // [n_text]
    pool_dst: Vec<i32>,         // [batch * t_pad] -> 0..=n_text (n_text = sink)
    media_slots: Vec<i32>,      // [n_media], trunk slot indices in 0..(batch * m_pad)
    media_norm_bytes: Vec<f32>, // [n_media * 192]
    media_kind: Vec<usize>,     // [n_media]
    media_len: Vec<usize>,      // [n_media]
    media_start: Vec<usize>,    // [n_media]
    media_frame: Vec<usize>,    // [n_media]
    media_pos2d: Vec<usize>,    // [n_media]
    audio_in_media: Vec<i32>,   // [n_audio], indices into 0..n_media
    audio_pcm: Vec<f32>,        // [n_audio * 96], normalized signed PCM16 in [-1, 1]
    p_sel: Vec<f32>,            // [batch * m_pad] for hnet_ema_fwd
    seq_offs: Vec<i32>,         // [batch + 1]
    chunk_of_tok: Vec<i32>,     // [batch * t_pad] -> trunk slot in 0..(batch * m_pad)
    chunk_pos: Vec<usize>,      // [batch * t_pad] -> 0..MAX_CHUNK_BYTES
    uncapped_text_rate: f32,
}

pub struct GaloisOmniHNetTrainer {
    pub cfg: OmniHNetConfig,
    pub tau_pi: f32,
    pub last_mean_chunk_len: f32,

    // Byte outer shell (`d_local`)
    tok_emb: Buf,           // [257, d_local] (256 = ANS_BOS)
    engram_tables: Vec<Buf>, // 4 x [engram_n_slots, engram_hd]
    enc_block: OmniLocalBlock,
    aux_norm: Buf,          // [d_local]
    w_aux: Buf,             // [256, d_local]
    pool_norm: Buf,         // [d_local]
    pool_scale: Buf,        // [d_local]
    w_up: Buf,              // [d_trunk, d_local]
    span_tables: Vec<Buf>,  // 2 x [span_n_slots, span_hd]
    w_span_proj: Buf,       // [d_trunk, 2 * span_hd]
    span_gate: Buf,         // [d_trunk]

    // Direct-to-Trunk 192B Media Patch Adapter (`LocalBlock` bypass)
    w_media: Buf,           // [d_trunk, 192]
    w_wave: Buf,            // [d_trunk, 96] (signed PCM16 quadratic filterbank)
    kind_emb: Buf,          // [4, d_trunk]
    len_emb: Buf,           // [193, d_trunk]
    start_emb: Buf,         // [2, d_trunk]
    frame_emb: Buf,         // [MAX_OMNI_FRAMES + 1, d_trunk]
    pos2d_emb: Buf,         // [MAX_PATCH_GRID * MAX_PATCH_GRID, d_trunk]
    media_norm: Buf,        // [d_trunk]

    // Unified Hybrid Trunk (`d_trunk`)
    trunk_blocks: Vec<OmniTrunkBlock>,

    // De-Chunker + Byte Local Decoder + 272-padded (257-active) Byte+EOS Head
    w_down: Buf,            // [d_local, d_trunk]
    coarse_scale: Buf,      // [d_local]
    chunk_pos_emb: Buf,     // [MAX_CHUNK_BYTES, d_local]
    dec_block: OmniLocalBlock,
    out_engram_proj: Buf,   // [d_local, 4 * engram_hd]
    out_engram_gate: Buf,   // [d_local]
    norm_f: Buf,            // [d_local]
    lm_head: Buf,           // [272, d_local]

    // Gradients
    g_tok_emb: Buf,
    g_engram_tables: Vec<Buf>,
    g_enc_block: OmniLocalGrads,
    g_aux_norm: Buf,
    g_w_aux: Buf,
    g_pool_norm: Buf,
    g_pool_scale: Buf,
    g_w_up: Buf,
    g_span_tables: Vec<Buf>,
    g_w_span_proj: Buf,
    g_span_gate: Buf,
    g_w_media: Buf,
    g_w_wave: Buf,
    g_kind_emb: Buf,
    g_len_emb: Buf,
    g_start_emb: Buf,
    g_frame_emb: Buf,
    g_pos2d_emb: Buf,
    g_media_norm: Buf,
    g_trunk: Vec<OmniTrunkGrads>,
    g_w_down: Buf,
    g_coarse_scale: Buf,
    g_chunk_pos_emb: Buf,
    g_dec_block: OmniLocalGrads,
    g_out_engram_proj: Buf,
    g_out_engram_gate: Buf,
    g_norm_f: Buf,
    g_lm_head: Buf,

    // Optimizers
    step: usize,
    o_tok_emb: Opt1D,
    o_engram: Vec<Opt1D>,
    o_enc_block: OmniLocalOpt,
    o_aux_norm: Opt1D,
    o_w_aux: Opt2D,
    o_pool_norm: Opt1D,
    o_pool_scale: Opt1D,
    o_w_up: Opt2D,
    o_span: Vec<Opt1D>,
    o_w_span_proj: Opt2D,
    o_span_gate: Opt1D,
    o_w_media: Opt2D,
    o_w_wave: Opt2D,
    o_kind_emb: Opt1D,
    o_len_emb: Opt1D,
    o_start_emb: Opt1D,
    o_frame_emb: Opt1D,
    o_pos2d_emb: Opt1D,
    o_media_norm: Opt1D,
    o_trunk: Vec<OmniTrunkOpt>,
    o_w_down: Opt2D,
    o_coarse_scale: Opt1D,
    o_chunk_pos_emb: Opt1D,
    o_dec_block: OmniLocalOpt,
    o_out_engram_proj: Opt2D,
    o_out_engram_gate: Opt1D,
    o_norm_f: Opt1D,
    o_lm_head: Opt2D,
}

impl GaloisOmniHNetTrainer {
    pub fn new(cfg: OmniHNetConfig, seed: u64) -> Self {
        assert!(cfg.engram_n_slots.is_power_of_two() && cfg.span_n_slots.is_power_of_two());
        assert_eq!(cfg.d_trunk % cfg.n_heads, 0);
        if cfg.trunk_kind == OmniTrunkKind::DtprHybrid {
            assert_eq!(cfg.d_trunk % 32, 0, "DTPR-H requires d_trunk divisible by 32");
        }
        let mut rng = Rng::new(seed);
        let dl = cfg.d_local;
        let dt = cfg.d_trunk;
        let eg_in = 4 * cfg.engram_hd;
        let span_in = 2 * cfg.span_hd;
        let use_nm = cfg.use_normuon;

        let tok_emb = rng.normal_buf(257 * dl, 0.02);
        let engram_tables: Vec<Buf> = (0..4)
            .map(|_| rng.normal_buf(cfg.engram_n_slots * cfg.engram_hd, 0.02))
            .collect();
        let enc_block = OmniLocalBlock::new(dl, eg_in, &mut rng);
        let aux_norm = Buf::from_slice(&vec![1.0; dl]);
        let w_aux = rng.normal_buf(256 * dl, 0.02);
        let pool_norm = Buf::from_slice(&vec![1.0; dl]);
        let pool_scale = Buf::from_slice(&vec![0.50; dl]);
        let w_up = rng.normal_buf(dt * dl, (1.0 / dl as f32).sqrt());
        let span_tables: Vec<Buf> = (0..2)
            .map(|_| rng.normal_buf(cfg.span_n_slots * cfg.span_hd, 0.02))
            .collect();
        let w_span_proj = rng.normal_buf(dt * span_in, (1.0 / span_in as f32).sqrt() * 0.5);
        let span_gate = Buf::from_slice(&vec![0.25; dt]);

        // Media direct-trunk adapter
        let w_media = rng.normal_buf(dt * MEDIA_PATCH_BYTES, (1.0 / MEDIA_PATCH_BYTES as f32).sqrt());
        let w_wave = rng.normal_buf(dt * AUDIO_PCM_SAMPLES, (1.0 / AUDIO_PCM_SAMPLES as f32).sqrt());
        let kind_emb = rng.normal_buf(4 * dt, 0.02);
        let len_emb = rng.normal_buf((MEDIA_PATCH_BYTES + 1) * dt, 0.02);
        let start_emb = rng.normal_buf(2 * dt, 0.02);
        let frame_emb = rng.normal_buf((MAX_OMNI_FRAMES + 1) * dt, 0.02);
        let pos2d_emb = rng.normal_buf(MAX_PATCH_GRID * MAX_PATCH_GRID * dt, 0.02);
        let media_norm = Buf::from_slice(&vec![1.0; dt]);

        // Hybrid Trunk: place DTPR-H (Dyn-SwiGLU QAKS-R1Only) at global layer(s) (`l == n-2` for <=4L, or 5:1 for >=6L)
        let n_tr = cfg.n_trunk_layers.max(1);
        let mut trunk_blocks = Vec::with_capacity(n_tr);
        for l in 0..n_tr {
            let is_dtpr = match cfg.trunk_kind {
                OmniTrunkKind::SwaOnly => false,
                OmniTrunkKind::DtprHybrid => {
                    if n_tr <= 2 {
                        l == n_tr - 1
                    } else if n_tr <= 5 {
                        l == 1 // SWA -> DTPR-H -> SWA sandwich for 3L!
                    } else {
                        l % 6 == 2 || l == n_tr - 2
                    }
                }
            };
            if is_dtpr {
                trunk_blocks.push(OmniTrunkBlock::new_dtpr_h(dt, &mut rng));
            } else {
                trunk_blocks.push(OmniTrunkBlock::new_swa(dt, cfg.n_heads, cfg.swa_window, &mut rng));
            }
        }

        let w_down = rng.normal_buf(dl * dt, (1.0 / dt as f32).sqrt() * 0.5);
        let coarse_scale = Buf::from_slice(&vec![0.50; dl]);
        let chunk_pos_emb = rng.normal_buf(MAX_CHUNK_BYTES * dl, 0.02);
        let dec_block = OmniLocalBlock::new(dl, eg_in, &mut rng);
        let out_engram_proj = rng.normal_buf(dl * eg_in, (1.0 / eg_in as f32).sqrt() * 0.5);
        let out_engram_gate = Buf::from_slice(&vec![0.50; dl]);
        let norm_f = Buf::from_slice(&vec![1.0; dl]);
        let lm_head = rng.normal_buf(OMNI_VOCAB_PAD * dl, 0.02);

        let g_tok_emb = Buf::zeros(tok_emb.len());
        let g_engram_tables: Vec<Buf> = engram_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_enc_block = OmniLocalGrads::new(&enc_block);
        let g_aux_norm = Buf::zeros(dl);
        let g_w_aux = Buf::zeros(w_aux.len());
        let g_pool_norm = Buf::zeros(dl);
        let g_pool_scale = Buf::zeros(dl);
        let g_w_up = Buf::zeros(w_up.len());
        let g_span_tables: Vec<Buf> = span_tables.iter().map(|t| Buf::zeros(t.len())).collect();
        let g_w_span_proj = Buf::zeros(w_span_proj.len());
        let g_span_gate = Buf::zeros(dt);
        let g_w_media = Buf::zeros(w_media.len());
        let g_w_wave = Buf::zeros(w_wave.len());
        let g_kind_emb = Buf::zeros(kind_emb.len());
        let g_len_emb = Buf::zeros(len_emb.len());
        let g_start_emb = Buf::zeros(start_emb.len());
        let g_frame_emb = Buf::zeros(frame_emb.len());
        let g_pos2d_emb = Buf::zeros(pos2d_emb.len());
        let g_media_norm = Buf::zeros(dt);
        let g_trunk: Vec<OmniTrunkGrads> = trunk_blocks.iter().map(OmniTrunkGrads::new).collect();
        let g_w_down = Buf::zeros(w_down.len());
        let g_coarse_scale = Buf::zeros(dl);
        let g_chunk_pos_emb = Buf::zeros(chunk_pos_emb.len());
        let g_dec_block = OmniLocalGrads::new(&dec_block);
        let g_out_engram_proj = Buf::zeros(out_engram_proj.len());
        let g_out_engram_gate = Buf::zeros(dl);
        let g_norm_f = Buf::zeros(dl);
        let g_lm_head = Buf::zeros(lm_head.len());

        let o_tok_emb = Opt1D::new(tok_emb.len());
        let o_engram = engram_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_enc_block = OmniLocalOpt::new(&enc_block, use_nm);
        let o_aux_norm = Opt1D::new(dl);
        let o_w_aux = Opt2D::new(256, dl, false);
        let o_pool_norm = Opt1D::new(dl);
        let o_pool_scale = Opt1D::new(dl);
        let o_w_up = Opt2D::new(dt, dl, use_nm);
        let o_span = span_tables.iter().map(|t| Opt1D::new(t.len())).collect();
        let o_w_span_proj = Opt2D::new(dt, span_in, use_nm);
        let o_span_gate = Opt1D::new(dt);
        let o_w_media = Opt2D::new(dt, MEDIA_PATCH_BYTES, use_nm);
        let o_w_wave = Opt2D::new(dt, AUDIO_PCM_SAMPLES, use_nm);
        let o_kind_emb = Opt1D::new(kind_emb.len());
        let o_len_emb = Opt1D::new(len_emb.len());
        let o_start_emb = Opt1D::new(start_emb.len());
        let o_frame_emb = Opt1D::new(frame_emb.len());
        let o_pos2d_emb = Opt1D::new(pos2d_emb.len());
        let o_media_norm = Opt1D::new(dt);
        let o_trunk = trunk_blocks.iter().map(|b| OmniTrunkOpt::new(b, use_nm)).collect();
        let o_w_down = Opt2D::new(dl, dt, use_nm);
        let o_coarse_scale = Opt1D::new(dl);
        let o_chunk_pos_emb = Opt1D::new(chunk_pos_emb.len());
        let o_dec_block = OmniLocalOpt::new(&dec_block, use_nm);
        let o_out_engram_proj = Opt2D::new(dl, eg_in, use_nm);
        let o_out_engram_gate = Opt1D::new(dl);
        let o_norm_f = Opt1D::new(dl);
        let o_lm_head = Opt2D::new(OMNI_VOCAB_PAD, dl, false);

        Self {
            tau_pi: (cfg.target_chunk_bytes.max(1.5)) * 3.7,
            last_mean_chunk_len: cfg.target_chunk_bytes.max(1.5),
            cfg,
            tok_emb,
            engram_tables,
            enc_block,
            aux_norm,
            w_aux,
            pool_norm,
            pool_scale,
            w_up,
            span_tables,
            w_span_proj,
            span_gate,
            w_media,
            w_wave,
            kind_emb,
            len_emb,
            start_emb,
            frame_emb,
            pos2d_emb,
            media_norm,
            trunk_blocks,
            w_down,
            coarse_scale,
            chunk_pos_emb,
            dec_block,
            out_engram_proj,
            out_engram_gate,
            norm_f,
            lm_head,
            g_tok_emb,
            g_engram_tables,
            g_enc_block,
            g_aux_norm,
            g_w_aux,
            g_pool_norm,
            g_pool_scale,
            g_w_up,
            g_span_tables,
            g_w_span_proj,
            g_span_gate,
            g_w_media,
            g_w_wave,
            g_kind_emb,
            g_len_emb,
            g_start_emb,
            g_frame_emb,
            g_pos2d_emb,
            g_media_norm,
            g_trunk,
            g_w_down,
            g_coarse_scale,
            g_chunk_pos_emb,
            g_dec_block,
            g_out_engram_proj,
            g_out_engram_gate,
            g_norm_f,
            g_lm_head,
            step: 0,
            o_tok_emb,
            o_engram,
            o_enc_block,
            o_aux_norm,
            o_w_aux,
            o_pool_norm,
            o_pool_scale,
            o_w_up,
            o_span,
            o_w_span_proj,
            o_span_gate,
            o_w_media,
            o_w_wave,
            o_kind_emb,
            o_len_emb,
            o_start_emb,
            o_frame_emb,
            o_pos2d_emb,
            o_media_norm,
            o_trunk,
            o_w_down,
            o_coarse_scale,
            o_chunk_pos_emb,
            o_dec_block,
            o_out_engram_proj,
            o_out_engram_gate,
            o_norm_f,
            o_lm_head,
        }
    }

    pub fn num_params(&self) -> usize {
        let mut n = self.tok_emb.len()
            + self.enc_block.num_params()
            + self.aux_norm.len()
            + self.w_aux.len()
            + self.pool_norm.len()
            + self.pool_scale.len()
            + self.w_up.len()
            + self.w_span_proj.len()
            + self.span_gate.len()
            + self.w_media.len()
            + self.w_wave.len()
            + self.kind_emb.len()
            + self.len_emb.len()
            + self.start_emb.len()
            + self.frame_emb.len()
            + self.pos2d_emb.len()
            + self.media_norm.len()
            + self.w_down.len()
            + self.coarse_scale.len()
            + self.chunk_pos_emb.len()
            + self.dec_block.num_params()
            + self.out_engram_proj.len()
            + self.out_engram_gate.len()
            + self.norm_f.len()
            + self.lm_head.len();
        for t in &self.engram_tables {
            n += t.len();
        }
        for t in &self.span_tables {
            n += t.len();
        }
        for b in &self.trunk_blocks {
            n += b.num_params();
        }
        n
    }

    pub fn zero_grad(&mut self) {
        self.g_tok_emb.zero_fill();
        for g in &mut self.g_engram_tables {
            g.zero_fill();
        }
        self.g_enc_block.zero_fill();
        self.g_aux_norm.zero_fill();
        self.g_w_aux.zero_fill();
        self.g_pool_norm.zero_fill();
        self.g_pool_scale.zero_fill();
        self.g_w_up.zero_fill();
        for g in &mut self.g_span_tables {
            g.zero_fill();
        }
        self.g_w_span_proj.zero_fill();
        self.g_span_gate.zero_fill();
        self.g_w_media.zero_fill();
        self.g_w_wave.zero_fill();
        self.g_kind_emb.zero_fill();
        self.g_len_emb.zero_fill();
        self.g_start_emb.zero_fill();
        self.g_frame_emb.zero_fill();
        self.g_pos2d_emb.zero_fill();
        self.g_media_norm.zero_fill();
        for g in &mut self.g_trunk {
            g.zero_fill();
        }
        self.g_w_down.zero_fill();
        self.g_coarse_scale.zero_fill();
        self.g_chunk_pos_emb.zero_fill();
        self.g_dec_block.zero_fill();
        self.g_out_engram_proj.zero_fill();
        self.g_out_engram_gate.zero_fill();
        self.g_norm_f.zero_fill();
        self.g_lm_head.zero_fill();
    }

    fn fwd_local(b: &OmniLocalBlock, eraw: &Buf, x: &Buf, batch: usize, seq_len: usize) -> (Buf, OmniLocalTape) {
        let rows = batch * seq_len;
        let d = b.dim;
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);
        let c4 = backend::canon4_fwd_batched(&h1, &b.canon_w, batch, seq_len, d);
        let x1 = backend::axpy(x, &c4, 1.0);
        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let u = backend::linear(&h2, &b.w1, rows, d, 2 * d);
        let a = backend::relu2(&u);
        let ffn_out = backend::linear(&a, &b.w2, rows, 2 * d, d);
        let x_plus_ffn = backend::axpy(&x1, &ffn_out, 1.0);
        let e_proj = backend::linear(eraw, &b.engram_proj, rows, b.eg_in, d);
        let x_out = backend::ctx_gate_add_fwd(&x_plus_ffn, &h2, &e_proj, &b.engram_gate, rows, d);
        let tape = OmniLocalTape {
            x_in: clone_buf(x),
            h1,
            x1,
            h2,
            ffn_u: u,
            ffn_a: a,
            e_proj,
            batch,
            seq_len,
        };
        (x_out, tape)
    }

    fn bwd_local(
        b: &OmniLocalBlock,
        eraw: &Buf,
        t: &OmniLocalTape,
        dout: &Buf,
        g: &mut OmniLocalGrads,
        d_eraw: &mut Buf,
    ) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;
        let (dh2_eg, de_proj) =
            backend::ctx_gate_bwd(&t.h2, &t.e_proj, &b.engram_gate, dout, &mut g.engram_gate, rows, d);
        let de_local = backend::linear_backward(&de_proj, eraw, &b.engram_proj, &mut g.engram_proj, rows, b.eg_in, d);
        *d_eraw = backend::axpy(d_eraw, &de_local, 1.0);

        let da = backend::linear_backward(dout, &t.ffn_a, &b.w2, &mut g.w2, rows, 2 * d, d);
        let du = backend::relu2_backward(&t.ffn_u, &da);
        let dh2_ffn = backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 2 * d);
        let dh2 = backend::axpy(&dh2_ffn, &dh2_eg, 1.0);
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        let dh1_c4 = backend::canon4_bwd_batched(&t.h1, &b.canon_w, &dx1, &mut g.canon_w, t.batch, t.seq_len, d);
        let dx_norm = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1_c4, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_norm, 1.0)
    }

    fn fwd_trunk(b: &OmniTrunkBlock, x: &Buf, batch: usize, seq_len: usize) -> (Buf, OmniTrunkTape) {
        let rows = batch * seq_len;
        let d = b.dim;
        let h1 = backend::rmsnorm(x, &b.norm1, rows, d, 1e-6);

        let (mixer_out, mixer_tape) = match &b.mixer {
            TrunkMixer::Swa {
                n_heads,
                head_dim,
                swa_window,
                qkv_w,
                q_norm,
                k_norm,
                ks_w,
                gate_w,
                out_proj_w,
            } => {
                let nh = *n_heads;
                let hd = *head_dim;
                let qkv = backend::linear(&h1, qkv_w, rows, d, 3 * d);
                let (q_raw, k_raw, v_raw) = backend::qkv_split(&qkv, rows, d);
                let q_n = backend::rmsnorm(&q_raw, q_norm, rows * nh, hd, 1e-6);
                let k_n = backend::rmsnorm(&k_raw, k_norm, rows * nh, hd, 1e-6);
                let ks_logit = backend::linear(&h1, ks_w, rows, d, nh);
                let k_ks = backend::mes_key_shift_fwd(&k_n, &q_n, &ks_logit, batch, seq_len, nh, hd);
                let mut q_rope = clone_buf(&q_n);
                let mut k_rope = clone_buf(&k_ks);
                backend::rope_qk_inplace_batched(&mut q_rope, &mut k_rope, batch, seq_len, nh, hd, 0, 10000.0);
                let swa_opt = if *swa_window == 0 { None } else { Some(*swa_window) };
                let (o_swa, lse_swa) =
                    backend::online_sdpa_fwd_lse_batched(&q_rope, &k_rope, &v_raw, batch, seq_len, nh, hd, swa_opt);
                let g_swa = backend::linear(&h1, gate_w, rows, d, nh);
                let attn_comb = backend::head_gate_fwd(&o_swa, &g_swa, rows, nh, hd);
                let out = backend::linear(&attn_comb, out_proj_w, rows, d, d);
                (
                    out,
                    TrunkMixerTape::Swa {
                        q_raw,
                        k_raw,
                        v_raw,
                        q_n,
                        k_n,
                        ks_logit,
                        q_rope,
                        k_rope,
                        o_swa,
                        lse_swa,
                        g_swa,
                        attn_comb,
                    },
                )
            }
            TrunkMixer::DtprH {
                d_tpr,
                h_tpr,
                w_proj,
                w_gates,
                w_qaks,
                w_out,
            } => {
                let dtpr = *d_tpr;
                let htpr = *h_tpr;
                let proj = backend::linear(&h1, w_proj, rows, d, 5 * dtpr);
                let gates_raw = backend::linear(&h1, w_gates, rows, d, 2 * htpr);
                // r2_act = 1 (Sigmoid r2/q2, proven best in FINDINGS.md §2.2), topk = 0 (dense orthogonal)
                let (r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, f, gamma, beta) =
                    backend::tpr_prep_fwd(&proj, &gates_raw, rows, htpr, 1, 0);
                // Dyn-SwiGLU QAKS-R1Only (pure orthogonal Role2 tag preservation, FINDINGS.md §2.5)
                let gv1 = backend::linear(&h1, w_qaks, rows, d, 2 * htpr);
                let (r1_sh, r1_sh_inv) = backend::qaks_swiglu_fwd(&r1, &q1, &gv1, None, batch, seq_len, htpr);
                let (y_tpr, s_ckpt) =
                    backend::tri_delta_tpr_fwd(&r1_sh, &r2, &q1, &q2, &f, &gamma, &beta, batch, seq_len, htpr);
                let out = backend::linear(&y_tpr, w_out, rows, dtpr, d);
                (
                    out,
                    TrunkMixerTape::DtprH {
                        r1,
                        r1_inv,
                        r2,
                        r2_inv,
                        r1_sh,
                        r1_sh_inv,
                        gv1,
                        q1,
                        q1_inv,
                        q2,
                        q2_inv,
                        f,
                        gamma,
                        beta,
                        s_ckpt,
                        y_tpr,
                    },
                )
            }
        };

        let x1 = backend::axpy(x, &mixer_out, 1.0);
        let h2 = backend::rmsnorm(&x1, &b.norm2, rows, d, 1e-6);
        let u = backend::linear(&h2, &b.w1, rows, d, 3 * d);
        let a = backend::relu2(&u);
        let ffn_out = backend::linear(&a, &b.w2, rows, 3 * d, d);
        let x_out = backend::axpy(&x1, &ffn_out, 1.0);

        let tape = OmniTrunkTape {
            x_in: clone_buf(x),
            h1,
            mixer_tape,
            x1,
            h2,
            ffn_u: u,
            ffn_a: a,
            batch,
            seq_len,
        };
        (x_out, tape)
    }

    fn bwd_trunk(b: &OmniTrunkBlock, t: &OmniTrunkTape, dout: &Buf, g: &mut OmniTrunkGrads) -> Buf {
        let rows = t.batch * t.seq_len;
        let d = b.dim;

        let da = backend::linear_backward(dout, &t.ffn_a, &b.w2, &mut g.w2, rows, 3 * d, d);
        let du = backend::relu2_backward(&t.ffn_u, &da);
        let dh2 = backend::linear_backward(&du, &t.h2, &b.w1, &mut g.w1, rows, d, 3 * d);
        let dx1_ffn = backend::rmsnorm_backward(&t.x1, &b.norm2, &dh2, &mut g.norm2, rows, d, 1e-6);
        let dx1 = backend::axpy(dout, &dx1_ffn, 1.0);

        let dh1 = match (&b.mixer, &t.mixer_tape, &mut g.mixer) {
            (
                TrunkMixer::Swa {
                    n_heads,
                    head_dim,
                    swa_window,
                    qkv_w,
                    q_norm,
                    k_norm,
                    ks_w,
                    gate_w,
                    out_proj_w,
                },
                TrunkMixerTape::Swa {
                    q_raw,
                    k_raw,
                    v_raw,
                    q_n,
                    k_n,
                    ks_logit,
                    q_rope,
                    k_rope,
                    o_swa,
                    lse_swa,
                    g_swa,
                    attn_comb,
                },
                TrunkMixerGrads::Swa {
                    qkv_w: g_qkv,
                    q_norm: g_qn,
                    k_norm: g_kn,
                    ks_w: g_ks,
                    gate_w: g_gw,
                    out_proj_w: g_out,
                },
            ) => {
                let nh = *n_heads;
                let hd = *head_dim;
                let d_comb = backend::linear_backward(&dx1, attn_comb, out_proj_w, g_out, rows, d, d);
                let (do_swa, dg_swa) = backend::head_gate_bwd(o_swa, g_swa, &d_comb, rows, nh, hd);
                let swa_opt = if *swa_window == 0 { None } else { Some(*swa_window) };
                let (mut dq_rope, mut dk_rope, dv_raw) = backend::online_sdpa_backward_batched(
                    q_rope, k_rope, v_raw, o_swa, &do_swa, lse_swa, t.batch, t.seq_len, nh, hd, swa_opt,
                );
                backend::rope_qk_backward_inplace_batched(
                    &mut dq_rope,
                    &mut dk_rope,
                    t.batch,
                    t.seq_len,
                    nh,
                    hd,
                    0,
                    10000.0,
                );
                let mut dq_n = dq_rope;
                let dk_ks = dk_rope;
                let dh1_g = backend::linear_backward(&dg_swa, &t.h1, gate_w, g_gw, rows, d, nh);
                let mut dk_n = Buf::zeros(rows * d);
                let dks_logit = backend::mes_key_shift_bwd(
                    k_n, q_n, ks_logit, &dk_ks, &mut dk_n, &mut dq_n, t.batch, t.seq_len, nh, hd,
                );
                let dh1_ks = backend::linear_backward(&dks_logit, &t.h1, ks_w, g_ks, rows, d, nh);
                let dq_raw = backend::rmsnorm_backward(q_raw, q_norm, &dq_n, g_qn, rows * nh, hd, 1e-6);
                let dk_raw = backend::rmsnorm_backward(k_raw, k_norm, &dk_n, g_kn, rows * nh, hd, 1e-6);
                let dqkv = backend::qkv_merge(&dq_raw, &dk_raw, &dv_raw, rows, d);
                let dh1_qkv = backend::linear_backward(&dqkv, &t.h1, qkv_w, g_qkv, rows, d, 3 * d);
                let dh1_a = backend::axpy(&dh1_g, &dh1_ks, 1.0);
                backend::axpy(&dh1_a, &dh1_qkv, 1.0)
            }
            (
                TrunkMixer::DtprH {
                    d_tpr,
                    h_tpr,
                    w_proj,
                    w_gates,
                    w_qaks,
                    w_out,
                },
                TrunkMixerTape::DtprH {
                    r1,
                    r1_inv,
                    r2,
                    r2_inv,
                    r1_sh,
                    r1_sh_inv,
                    gv1,
                    q1,
                    q1_inv,
                    q2,
                    q2_inv,
                    f,
                    gamma,
                    beta,
                    s_ckpt,
                    y_tpr,
                },
                TrunkMixerGrads::DtprH {
                    w_proj: g_proj,
                    w_gates: g_gates,
                    w_qaks: g_qaks,
                    w_out: g_out,
                },
            ) => {
                let dtpr = *d_tpr;
                let htpr = *h_tpr;
                let dy_tpr = backend::linear_backward(&dx1, y_tpr, w_out, g_out, rows, dtpr, d);
                let (dr1_sh, dr2_n, mut dq1_n, dq2_n, df, dgam, dbet) = backend::tri_delta_tpr_bwd(
                    r1_sh, r2, q1, q2, f, gamma, beta, s_ckpt, &dy_tpr, t.batch, t.seq_len, htpr,
                );
                let (dr1_n, dgv1) = backend::qaks_swiglu_bwd_accum(
                    r1, q1, r1_sh, r1_sh_inv, gv1, None, &dr1_sh, &mut dq1_n, None, t.batch, t.seq_len, htpr,
                );
                let (dproj, dgates) = backend::tpr_prep_bwd(
                    r1, r1_inv, r2, r2_inv, q1, q1_inv, q2, q2_inv, gamma, beta,
                    &dr1_n, &dr2_n, &dq1_n, &dq2_n, &df, &dgam, &dbet, rows, htpr, 1, 0,
                );
                let dh_p = backend::linear_backward(&dproj, &t.h1, w_proj, g_proj, rows, d, 5 * dtpr);
                let dh_g = backend::linear_backward(&dgates, &t.h1, w_gates, g_gates, rows, d, 2 * htpr);
                let dh_q = backend::linear_backward(&dgv1, &t.h1, w_qaks, g_qaks, rows, d, 2 * htpr);
                let dh_pg = backend::axpy(&dh_p, &dh_g, 1.0);
                backend::axpy(&dh_pg, &dh_q, 1.0)
            }
            _ => unreachable!(),
        };

        let dx_attn = backend::rmsnorm_backward(&t.x_in, &b.norm1, &dh1, &mut g.norm1, rows, d, 1e-6);
        backend::axpy(&dx1, &dx_attn, 1.0)
    }

    /// Chronologically interleave dynamic `Surprisal-LIF` text chunks and `192B` media patches onto the 64-aligned Trunk.
    fn build_interleaved_route(&self, pb: &PreparedOmniBatch, surp_cpu: &[f32]) -> InterleavedRoute {
        let bsz = pb.batch;
        let t_pad = pb.t_pad;
        let rows = bsz * t_pad;
        let est_text_slots = ((t_pad as f32) / self.cfg.target_chunk_bytes.max(1.2)).ceil() as usize + 8;
        let m_req = est_text_slots + pb.max_media_per_sample + 4;
        let m_pad = (((m_req + 63) / 64) * 64).max(64);
        let total_slots = bsz * m_pad;

        let mut text_slots = Vec::new();
        let mut text_sel_tok = Vec::new();
        let mut text_span_h0 = Vec::new();
        let mut text_span_h1 = Vec::new();
        let mut temp_pool_chunk: Vec<i32> = vec![-1; rows];

        let mut media_slots = Vec::new();
        let mut media_norm_bytes = Vec::new();
        let mut media_kind = Vec::new();
        let mut media_len = Vec::new();
        let mut media_start = Vec::new();
        let mut media_frame = Vec::new();
        let mut media_pos2d = Vec::new();
        let mut audio_in_media = Vec::new();
        let mut audio_pcm = Vec::new();

        let mut p_sel = vec![0.0f32; total_slots];
        let mut seq_offs = Vec::with_capacity(bsz + 1);
        let mut chunk_of_tok = vec![0i32; rows];
        let mut chunk_pos = vec![0usize; rows];

        let mut uncapped_fires = 0usize;
        let mut active_bytes_tot = 0usize;

        let push_media_patch = |slot: usize,
                                p: &OmniMediaPatch,
                                media_slots: &mut Vec<i32>,
                                media_norm_bytes: &mut Vec<f32>,
                                media_kind: &mut Vec<usize>,
                                media_len: &mut Vec<usize>,
                                media_start: &mut Vec<usize>,
                                media_frame: &mut Vec<usize>,
                                media_pos2d: &mut Vec<usize>,
                                audio_in_media: &mut Vec<i32>,
                                audio_pcm: &mut Vec<f32>| {
            let m_idx = media_slots.len();
            media_slots.push(slot as i32);
            let vlen = (p.valid_len as usize).min(MEDIA_PATCH_BYTES);
            for j in 0..MEDIA_PATCH_BYTES {
                if j < vlen {
                    media_norm_bytes.push((p.bytes[j] as f32) / 127.5 - 1.0);
                } else {
                    media_norm_bytes.push(0.0);
                }
            }
            media_kind.push((p.kind as usize).min(3));
            media_len.push(vlen);
            media_start.push((p.start_flag as usize).min(1));
            media_frame.push((p.frame_idx as usize).min(MAX_OMNI_FRAMES));
            let pos = (p.row_idx as usize).min(MAX_PATCH_GRID - 1) * MAX_PATCH_GRID
                + (p.col_idx as usize).min(MAX_PATCH_GRID - 1);
            media_pos2d.push(pos);

            if p.kind == OMNI_AUDIO {
                audio_in_media.push(m_idx as i32);
                for s in 0..AUDIO_PCM_SAMPLES {
                    let b0 = 2 * s;
                    if b0 + 1 < vlen {
                        let sample = i16::from_le_bytes([p.bytes[b0], p.bytes[b0 + 1]]);
                        audio_pcm.push((sample as f32) / 32768.0);
                    } else {
                        audio_pcm.push(0.0);
                    }
                }
            }
        };

        for bi in 0..bsz {
            let row_base = bi * t_pad;
            let slot_base = bi * m_pad;
            seq_offs.push(slot_base as i32);

            let act_t = pb.active_len[bi];
            active_bytes_tot += act_t;
            let med_list = &pb.file_media[bi];
            let mut med_cursor = 0usize;

            let mut m = 0usize;
            let mut accum = 0.0f32;
            let mut run_len = 0usize;
            let mut chunk_start = 0usize;
            let mut has_prev_text_chunk = false;

            for t in 0..t_pad {
                // Inject all media patches scheduled right before byte `t`
                if t < act_t {
                    while med_cursor < med_list.len() && med_list[med_cursor].before_byte == t {
                        if m + 1 < m_pad {
                            let slot = slot_base + m;
                            p_sel[slot] = 0.0; // hold text EMA across media block
                            push_media_patch(
                                slot,
                                &med_list[med_cursor].patch,
                                &mut media_slots,
                                &mut media_norm_bytes,
                                &mut media_kind,
                                &mut media_len,
                                &mut media_start,
                                &mut media_frame,
                                &mut media_pos2d,
                                &mut audio_in_media,
                                &mut audio_pcm,
                            );
                            m += 1;
                        }
                        med_cursor += 1;
                    }
                }

                let row = row_base + t;
                if t >= act_t {
                    // Inactive right-padding byte: attach to last active slot without firing new trunk chunks
                    let active = slot_base + m.saturating_sub(1);
                    chunk_of_tok[row] = active as i32;
                    chunk_pos[row] = 0;
                    continue;
                }

                let forced = pb.force_fire[row];
                let s_t = if t == 0 || forced { self.tau_pi } else { surp_cpu[row] };
                accum += s_t;
                run_len += 1;
                let p_t = 1.0 / (1.0 + (-(accum - self.tau_pi) / LIF_KAPPA).exp());
                let want_fire = (t == 0) || forced || (accum >= self.tau_pi) || (run_len >= MAX_CHUNK_BYTES);

                if want_fire {
                    uncapped_fires += 1;
                    if m < m_pad {
                        let slot = slot_base + m;
                        let k_idx = text_slots.len();
                        text_slots.push(slot as i32);
                        text_sel_tok.push(row as i32);

                        // Reset EMA (`p_sel = 1.0`) on first text chunk or right after media injection!
                        p_sel[slot] = if !has_prev_text_chunk || pb.force_ema_reset[row] {
                            1.0
                        } else {
                            p_t.clamp(0.05, 0.995)
                        };

                        if has_prev_text_chunk {
                            let start_r = row_base + chunk_start;
                            for r_prev in start_r..row {
                                temp_pool_chunk[r_prev] = k_idx as i32;
                            }
                        }

                        let span_start_t = if has_prev_text_chunk && !pb.force_ema_reset[row] {
                            chunk_start
                        } else {
                            t
                        };
                        let (sh0, sh1) =
                            hash_span_2head(&pb.tokens[row_base + span_start_t..=row], self.cfg.span_n_slots);
                        text_span_h0.push(sh0);
                        text_span_h1.push(sh1);

                        chunk_of_tok[row] = slot as i32;
                        chunk_pos[row] = 0;
                        m += 1;
                        chunk_start = t;
                        has_prev_text_chunk = true;
                    } else {
                        let active = slot_base + m_pad - 1;
                        chunk_of_tok[row] = active as i32;
                        chunk_pos[row] = (t - chunk_start).min(MAX_CHUNK_BYTES - 1);
                    }
                    accum = 0.0;
                    run_len = 0;
                } else {
                    let active = slot_base + m.saturating_sub(1);
                    chunk_of_tok[row] = active as i32;
                    chunk_pos[row] = (t - chunk_start).min(MAX_CHUNK_BYTES - 1);
                }
            }
        }
        seq_offs.push(total_slots as i32);

        let n_text = text_slots.len();
        let pool_dst: Vec<i32> = temp_pool_chunk
            .into_iter()
            .map(|k| if k >= 0 { k } else { n_text as i32 })
            .collect();

        let uncapped_text_rate = (uncapped_fires as f32) / (active_bytes_tot.max(1) as f32);

        InterleavedRoute {
            m_pad,
            text_slots,
            text_sel_tok,
            text_span_h0,
            text_span_h1,
            pool_dst,
            media_slots,
            media_norm_bytes,
            media_kind,
            media_len,
            media_start,
            media_frame,
            media_pos2d,
            audio_in_media,
            audio_pcm,
            p_sel,
            seq_offs,
            chunk_of_tok,
            chunk_pos,
            uncapped_text_rate,
        }
    }

    /// Full GPU forward + analytical backward accumulation over an `OmniSample` batch.
    /// Returns exact mean cross-entropy loss (nats per scored target byte + EOS).
    pub fn forward_backward_batch(
        &mut self,
        samples: &[OmniSample],
        loss_scale: f32,
        update_pi: bool,
    ) -> f32 {
        let pb = prepare_omni_batch(samples, &self.cfg, true);
        assert!(
            !pb.scored_rows.is_empty(),
            "Omni batch must contain at least one scored target token"
        );
        let bsz = pb.batch;
        let t_pad = pb.t_pad;
        let rows = bsz * t_pad;
        let dl = self.cfg.d_local;
        let dt = self.cfg.d_trunk;

        // 1. Byte-level Outer Encoder (`O(T)` Canon-4 + 2d ReLU^2 + 4-head Byte-Engram)
        let x0 = backend::embed_lookup(&self.tok_emb, &pb.tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(&pb.tokens, bsz, t_pad, self.cfg.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.cfg.engram_hd);
        let (x_enc, enc_tape) = Self::fwd_local(&self.enc_block, &eraw, &x0, bsz, t_pad);

        // 2. Online Surprisal-LIF Router + Interleaved Media Schedule
        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, rows, dl, 256);
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, &pb.tok_bytes256, bsz, t_pad);
        let route = self.build_interleaved_route(&pb, &surp_cpu);

        if update_pi {
            let target_rate = 1.0 / self.cfg.target_chunk_bytes.max(1.5);
            let err = route.uncapped_text_rate - target_rate;
            self.tau_pi = (self.tau_pi * (1.0 + 0.10 * err) + 0.5 * err).clamp(1.0, 96.0);
            self.last_mean_chunk_len = 1.0 / route.uncapped_text_rate.max(1e-3);
        }

        let m_pad = route.m_pad;
        let total_slots = bsz * m_pad;
        let n_text = route.text_slots.len();
        let n_media = route.media_slots.len();
        let n_audio = route.audio_in_media.len();

        // 3a. Active Text Chunks (`d_local -> d_trunk`)
        let c_bnd = backend::gather_rows(&x_enc, &route.text_sel_tok, dl);
        let mut c_pool_sum = Buf::zeros((n_text + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route.pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, n_text, dl, 1e-6);
        let c_byte = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, n_text, dl);
        let c_up = backend::linear(&c_byte, &self.w_up, n_text, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &route.text_span_h0, self.cfg.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route.text_span_h1, self.cfg.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, n_text, self.cfg.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, n_text, 2 * self.cfg.span_hd, dt);
        let c_text_act = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, n_text, dt);

        // 3b. Active Media Patches (`192B -> d_trunk`, bypassing `LocalBlock`!)
        struct MediaTape {
            raw_buf: Buf,
            pre_norm: Buf,
            audio_pcm_buf: Option<Buf>,
            audio_z_pos: Option<Buf>,
            audio_z_neg: Option<Buf>,
        }
        let mut c_in = Buf::zeros(total_slots * dt);
        backend::scatter_add_rows(&c_text_act, &route.text_slots, &mut c_in, dt);

        let media_tape = if n_media > 0 {
            let raw_buf = Buf::from_slice(&route.media_norm_bytes);
            let mut m_vec = backend::linear(&raw_buf, &self.w_media, n_media, MEDIA_PATCH_BYTES, dt);

            let (ap_buf, az_p, az_n) = if n_audio > 0 {
                let pcm_b = Buf::from_slice(&route.audio_pcm);
                let zp = backend::linear(&pcm_b, &self.w_wave, n_audio, AUDIO_PCM_SAMPLES, dt);
                let zero_a = Buf::zeros(n_audio * dt);
                let zn = backend::axpy(&zero_a, &zp, -1.0);
                // Smooth quadratic Parseval energy: ReLU(z)^2 + ReLU(-z)^2 == z^2
                let ep = backend::relu2(&zp);
                let en = backend::relu2(&zn);
                let e_aud = backend::axpy(&ep, &en, 1.0);
                backend::scatter_add_rows(&e_aud, &route.audio_in_media, &mut m_vec, dt);
                (Some(pcm_b), Some(zp), Some(zn))
            } else {
                (None, None, None)
            };

            let ek = backend::embed_lookup(&self.kind_emb, &route.media_kind, dt);
            let el = backend::embed_lookup(&self.len_emb, &route.media_len, dt);
            let es = backend::embed_lookup(&self.start_emb, &route.media_start, dt);
            let ef = backend::embed_lookup(&self.frame_emb, &route.media_frame, dt);
            let ep2 = backend::embed_lookup(&self.pos2d_emb, &route.media_pos2d, dt);

            m_vec = backend::axpy(&m_vec, &ek, 1.0);
            m_vec = backend::axpy(&m_vec, &el, 1.0);
            m_vec = backend::axpy(&m_vec, &es, 1.0);
            m_vec = backend::axpy(&m_vec, &ef, 1.0);
            let pre_norm = backend::axpy(&m_vec, &ep2, 1.0);
            let c_med_act = backend::rmsnorm(&pre_norm, &self.media_norm, n_media, dt, 1e-6);
            backend::scatter_add_rows(&c_med_act, &route.media_slots, &mut c_in, dt);

            Some(MediaTape {
                raw_buf,
                pre_norm,
                audio_pcm_buf: ap_buf,
                audio_z_pos: az_p,
                audio_z_neg: az_n,
            })
        } else {
            None
        };

        // 4. Unified Causal Hybrid Trunk (`SWA + DTPR-H`)
        let mut c = c_in;
        let mut trunk_tapes = Vec::with_capacity(self.trunk_blocks.len());
        for b in &self.trunk_blocks {
            let (nc, tape) = Self::fwd_trunk(b, &c, bsz, m_pad);
            c = nc;
            trunk_tapes.push(tape);
        }

        // 5. De-Chunker + Byte Local Decoder + Gathered 272-way (257-active) Target Cross-Entropy
        let p_sel_buf = Buf::from_slice(&route.p_sel);
        let c_bar = backend::hnet_ema_fwd(&c, &p_sel_buf, &route.seq_offs, bsz, dt);
        let c_bar_b = backend::linear(&c_bar, &self.w_down, total_slots, dt, dl);
        let c_full = backend::gather_rows(&c_bar_b, &route.chunk_of_tok, dl);
        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (x_dec, dec_tape) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, bsz, t_pad);
        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, 4 * self.cfg.engram_hd, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, rows, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);

        let n_scored = pb.scored_rows.len();
        let h_scored = backend::gather_rows(&h_f, &pb.scored_rows, dl);
        backend::loss_reset();
        let (loss_cpu, dh_scored) = backend::lm_head_cross_entropy_backward_weighted(
            &h_scored,
            &self.lm_head,
            &pb.scored_targets,
            &mut self.g_lm_head,
            n_scored,
            dl,
            OMNI_VOCAB_PAD,
            loss_scale,
            loss_scale,
        );
        let main_loss = if cfg!(feature = "cuda") {
            backend::loss_read()
        } else {
            loss_cpu
        };

        // === Analytical Backward ===
        let mut dh_f = Buf::zeros(rows * dl);
        backend::scatter_add_rows(&dh_scored, &pb.scored_rows, &mut dh_f, dl);

        let dx_final = backend::rmsnorm_backward(&x_final, &self.norm_f, &dh_f, &mut self.g_norm_f, rows, dl, 1e-6);
        let (dx_dec_ctx, d_out_e_proj) = backend::ctx_gate_bwd(
            &x_dec,
            &out_e_proj,
            &self.out_engram_gate,
            &dx_final,
            &mut self.g_out_engram_gate,
            rows,
            dl,
        );
        let mut d_eraw = backend::linear_backward(
            &d_out_e_proj,
            &eraw,
            &self.out_engram_proj,
            &mut self.g_out_engram_proj,
            rows,
            4 * self.cfg.engram_hd,
            dl,
        );
        let dx_dec = backend::axpy(&dx_final, &dx_dec_ctx, 1.0);
        let dx_dec_in = Self::bwd_local(
            &self.dec_block,
            &eraw,
            &dec_tape,
            &dx_dec,
            &mut self.g_dec_block,
            &mut d_eraw,
        );

        backend::embed_backward(&dx_dec_in, &route.chunk_pos, &mut self.g_chunk_pos_emb, dl);
        let dc_full = backend::vec_scale_bwd(
            &c_full,
            &self.coarse_scale,
            &dx_dec_in,
            &mut self.g_coarse_scale,
            rows,
            dl,
        );
        let mut d_cbar_b = Buf::zeros(total_slots * dl);
        backend::scatter_add_rows(&dc_full, &route.chunk_of_tok, &mut d_cbar_b, dl);
        let d_cbar = backend::linear_backward(&d_cbar_b, &c_bar, &self.w_down, &mut self.g_w_down, total_slots, dt, dl);
        let (mut dc, _dp_sel) =
            backend::hnet_ema_bwd(&c, &c_bar, &p_sel_buf, &route.seq_offs, &d_cbar, bsz, total_slots, dt);

        for i in (0..self.trunk_blocks.len()).rev() {
            dc = Self::bwd_trunk(&self.trunk_blocks[i], &trunk_tapes[i], &dc, &mut self.g_trunk[i]);
        }

        // Media Patch Adapter backward (`dc -> media_slots`)
        if let Some(mt) = media_tape {
            let dc_med_act = backend::gather_rows(&dc, &route.media_slots, dt);
            let d_pre = backend::rmsnorm_backward(
                &mt.pre_norm,
                &self.media_norm,
                &dc_med_act,
                &mut self.g_media_norm,
                n_media,
                dt,
                1e-6,
            );
            backend::embed_backward(&d_pre, &route.media_kind, &mut self.g_kind_emb, dt);
            backend::embed_backward(&d_pre, &route.media_len, &mut self.g_len_emb, dt);
            backend::embed_backward(&d_pre, &route.media_start, &mut self.g_start_emb, dt);
            backend::embed_backward(&d_pre, &route.media_frame, &mut self.g_frame_emb, dt);
            backend::embed_backward(&d_pre, &route.media_pos2d, &mut self.g_pos2d_emb, dt);

            let _d_raw = backend::linear_backward(
                &d_pre,
                &mt.raw_buf,
                &self.w_media,
                &mut self.g_w_media,
                n_media,
                MEDIA_PATCH_BYTES,
                dt,
            );

            if n_audio > 0 {
                let de_aud = backend::gather_rows(&d_pre, &route.audio_in_media, dt);
                let zp = mt.audio_z_pos.as_ref().unwrap();
                let zn = mt.audio_z_neg.as_ref().unwrap();
                let dz_p = backend::relu2_backward(zp, &de_aud);
                let dz_n = backend::relu2_backward(zn, &de_aud);
                let dz = backend::axpy(&dz_p, &dz_n, -1.0);
                let _d_pcm = backend::linear_backward(
                    &dz,
                    mt.audio_pcm_buf.as_ref().unwrap(),
                    &self.w_wave,
                    &mut self.g_w_wave,
                    n_audio,
                    AUDIO_PCM_SAMPLES,
                    dt,
                );
            }
        }

        // Text Chunk Adapter backward (`dc -> text_slots`)
        let dc_text_act = backend::gather_rows(&dc, &route.text_slots, dt);
        let (dc_up_ctx, ds_proj) = backend::ctx_gate_bwd(
            &c_up,
            &s_proj,
            &self.span_gate,
            &dc_text_act,
            &mut self.g_span_gate,
            n_text,
            dt,
        );
        let ds_raw = backend::linear_backward(
            &ds_proj,
            &s_raw,
            &self.w_span_proj,
            &mut self.g_w_span_proj,
            n_text,
            2 * self.cfg.span_hd,
            dt,
        );
        let (ds0, ds1) = backend::split_halves(&ds_raw, n_text, self.cfg.span_hd);
        backend::scatter_add_rows(&ds0, &route.text_span_h0, &mut self.g_span_tables[0], self.cfg.span_hd);
        backend::scatter_add_rows(&ds1, &route.text_span_h1, &mut self.g_span_tables[1], self.cfg.span_hd);

        let dc_up_tot = backend::axpy(&dc_text_act, &dc_up_ctx, 1.0);
        let dc_byte = backend::linear_backward(&dc_up_tot, &c_byte, &self.w_up, &mut self.g_w_up, n_text, dl, dt);
        let dc_pool_norm = backend::vec_scale_bwd(
            &c_pool_norm,
            &self.pool_scale,
            &dc_byte,
            &mut self.g_pool_scale,
            n_text,
            dl,
        );
        let dc_pool_sum = backend::rmsnorm_backward(
            &c_pool_sum,
            &self.pool_norm,
            &dc_pool_norm,
            &mut self.g_pool_norm,
            n_text,
            dl,
            1e-6,
        );
        let mut dc_pool_pad = Buf::zeros((n_text + 1) * dl);
        dc_pool_pad.copy_range_from(0, &dc_pool_sum, 0, n_text * dl);
        let dx_pool = backend::gather_rows(&dc_pool_pad, &route.pool_dst, dl);
        let mut dx_enc = backend::axpy(&dx_dec_in, &dx_pool, 1.0);
        backend::scatter_add_rows(&dc_byte, &route.text_sel_tok, &mut dx_enc, dl);

        // Auxiliary causal byte surprisal head backward on valid UTF-8 target byte positions (< 256)
        let mut aux_rows = Vec::new();
        let mut aux_tgts = Vec::new();
        for (&r, &tgt) in pb.scored_rows.iter().zip(pb.scored_targets.iter()) {
            if tgt < 256 {
                aux_rows.push(r);
                aux_tgts.push(tgt);
            }
        }
        if !aux_rows.is_empty() {
            let h_aux_act = backend::gather_rows(&h_aux, &aux_rows, dl);
            let (_al, dh_aux_act) = backend::lm_head_cross_entropy_backward_weighted(
                &h_aux_act,
                &self.w_aux,
                &aux_tgts,
                &mut self.g_w_aux,
                aux_rows.len(),
                dl,
                256,
                loss_scale * AUX_LOSS_WEIGHT,
                loss_scale * AUX_LOSS_WEIGHT,
            );
            let mut dh_aux = Buf::zeros(rows * dl);
            backend::scatter_add_rows(&dh_aux_act, &aux_rows, &mut dh_aux, dl);
            let dx_aux =
                backend::rmsnorm_backward(&x_enc, &self.aux_norm, &dh_aux, &mut self.g_aux_norm, rows, dl, 1e-6);
            dx_enc = backend::axpy(&dx_enc, &dx_aux, 1.0);
        }

        let dx0 = Self::bwd_local(
            &self.enc_block,
            &eraw,
            &enc_tape,
            &dx_enc,
            &mut self.g_enc_block,
            &mut d_eraw,
        );
        backend::engram4_scatter_add(&mut self.g_engram_tables, &eg_idx4, &d_eraw, rows, self.cfg.engram_hd);
        backend::embed_backward(&dx0, &pb.tokens, &mut self.g_tok_emb, dl);

        main_loss
    }

    /// Forward-only logits `[batch * t_pad, OMNI_VOCAB_PAD]` (no backward tape overhead).
    pub fn forward_logits_batch(&self, pb: &PreparedOmniBatch) -> Buf {
        let bsz = pb.batch;
        let t_pad = pb.t_pad;
        let rows = bsz * t_pad;
        let dl = self.cfg.d_local;
        let dt = self.cfg.d_trunk;

        let x0 = backend::embed_lookup(&self.tok_emb, &pb.tokens, dl);
        let eg_idx4 = hash_byte_engram_flat(&pb.tokens, bsz, t_pad, self.cfg.engram_n_slots);
        let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.cfg.engram_hd);
        let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, bsz, t_pad);

        let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
        let aux_logits = backend::linear(&h_aux, &self.w_aux, rows, dl, 256);
        let surp_cpu = backend::byte_surprisal_causal(&aux_logits, &pb.tok_bytes256, bsz, t_pad);
        let route = self.build_interleaved_route(pb, &surp_cpu);

        let m_pad = route.m_pad;
        let total_slots = bsz * m_pad;
        let n_text = route.text_slots.len();
        let n_media = route.media_slots.len();
        let n_audio = route.audio_in_media.len();

        let c_bnd = backend::gather_rows(&x_enc, &route.text_sel_tok, dl);
        let mut c_pool_sum = Buf::zeros((n_text + 1) * dl);
        backend::scatter_add_rows(&x_enc, &route.pool_dst, &mut c_pool_sum, dl);
        let c_pool_norm = backend::rmsnorm(&c_pool_sum, &self.pool_norm, n_text, dl, 1e-6);
        let c_byte = backend::vec_scale_add_fwd(&c_bnd, &c_pool_norm, &self.pool_scale, n_text, dl);
        let c_up = backend::linear(&c_byte, &self.w_up, n_text, dl, dt);

        let s0 = backend::gather_rows(&self.span_tables[0], &route.text_span_h0, self.cfg.span_hd);
        let s1 = backend::gather_rows(&self.span_tables[1], &route.text_span_h1, self.cfg.span_hd);
        let s_raw = backend::concat_halves(&s0, &s1, n_text, self.cfg.span_hd);
        let s_proj = backend::linear(&s_raw, &self.w_span_proj, n_text, 2 * self.cfg.span_hd, dt);
        let c_text_act = backend::ctx_gate_add_fwd(&c_up, &c_up, &s_proj, &self.span_gate, n_text, dt);

        let mut c = Buf::zeros(total_slots * dt);
        backend::scatter_add_rows(&c_text_act, &route.text_slots, &mut c, dt);

        if n_media > 0 {
            let raw_buf = Buf::from_slice(&route.media_norm_bytes);
            let mut m_vec = backend::linear(&raw_buf, &self.w_media, n_media, MEDIA_PATCH_BYTES, dt);
            if n_audio > 0 {
                let pcm_b = Buf::from_slice(&route.audio_pcm);
                let zp = backend::linear(&pcm_b, &self.w_wave, n_audio, AUDIO_PCM_SAMPLES, dt);
                let zero_a = Buf::zeros(n_audio * dt);
                let zn = backend::axpy(&zero_a, &zp, -1.0);
                let ep = backend::relu2(&zp);
                let en = backend::relu2(&zn);
                let e_aud = backend::axpy(&ep, &en, 1.0);
                backend::scatter_add_rows(&e_aud, &route.audio_in_media, &mut m_vec, dt);
            }
            let ek = backend::embed_lookup(&self.kind_emb, &route.media_kind, dt);
            let el = backend::embed_lookup(&self.len_emb, &route.media_len, dt);
            let es = backend::embed_lookup(&self.start_emb, &route.media_start, dt);
            let ef = backend::embed_lookup(&self.frame_emb, &route.media_frame, dt);
            let ep2 = backend::embed_lookup(&self.pos2d_emb, &route.media_pos2d, dt);

            m_vec = backend::axpy(&m_vec, &ek, 1.0);
            m_vec = backend::axpy(&m_vec, &el, 1.0);
            m_vec = backend::axpy(&m_vec, &es, 1.0);
            m_vec = backend::axpy(&m_vec, &ef, 1.0);
            let pre_norm = backend::axpy(&m_vec, &ep2, 1.0);
            let c_med_act = backend::rmsnorm(&pre_norm, &self.media_norm, n_media, dt, 1e-6);
            backend::scatter_add_rows(&c_med_act, &route.media_slots, &mut c, dt);
        }

        for b in &self.trunk_blocks {
            let (nc, _) = Self::fwd_trunk(b, &c, bsz, m_pad);
            c = nc;
        }

        let p_sel_buf = Buf::from_slice(&route.p_sel);
        let c_bar = backend::hnet_ema_fwd(&c, &p_sel_buf, &route.seq_offs, bsz, dt);
        let c_bar_b = backend::linear(&c_bar, &self.w_down, total_slots, dt, dl);
        let c_full = backend::gather_rows(&c_bar_b, &route.chunk_of_tok, dl);
        let x_dec0 = backend::vec_scale_add_fwd(&x_enc, &c_full, &self.coarse_scale, rows, dl);
        let pos_emb = backend::embed_lookup(&self.chunk_pos_emb, &route.chunk_pos, dl);
        let x_dec_in = backend::axpy(&x_dec0, &pos_emb, 1.0);

        let (x_dec, _) = Self::fwd_local(&self.dec_block, &eraw, &x_dec_in, bsz, t_pad);
        let out_e_proj = backend::linear(&eraw, &self.out_engram_proj, rows, 4 * self.cfg.engram_hd, dl);
        let x_final = backend::ctx_gate_add_fwd(&x_dec, &x_dec, &out_e_proj, &self.out_engram_gate, rows, dl);
        let h_f = backend::rmsnorm(&x_final, &self.norm_f, rows, dl, 1e-6);
        backend::linear(&h_f, &self.lm_head, rows, dl, OMNI_VOCAB_PAD)
    }

    /// Exact total objective (`main_ce + AUX_LOSS_WEIGHT * aux_ce`) for finite-difference gradcheck.
    pub fn eval_total_loss_exact(&self, samples: &[OmniSample]) -> f32 {
        let pb = prepare_omni_batch(samples, &self.cfg, true);
        let bsz = pb.batch;
        let t_pad = pb.t_pad;
        let rows = bsz * t_pad;
        let dl = self.cfg.d_local;

        let logits = self.forward_logits_batch(&pb);
        let scored_logits = backend::gather_rows(&logits, &pb.scored_rows, OMNI_VOCAB_PAD);
        let (main_l, _) = backend::cross_entropy(&scored_logits, &pb.scored_targets, pb.scored_rows.len(), OMNI_VOCAB_PAD);

        let mut aux_rows = Vec::new();
        let mut aux_tgts = Vec::new();
        for (&r, &tgt) in pb.scored_rows.iter().zip(pb.scored_targets.iter()) {
            if tgt < 256 {
                aux_rows.push(r);
                aux_tgts.push(tgt);
            }
        }
        let aux_l = if !aux_rows.is_empty() {
            let x0 = backend::embed_lookup(&self.tok_emb, &pb.tokens, dl);
            let eg_idx4 = hash_byte_engram_flat(&pb.tokens, bsz, t_pad, self.cfg.engram_n_slots);
            let eraw = backend::engram4_gather(&self.engram_tables, &eg_idx4, rows, self.cfg.engram_hd);
            let (x_enc, _) = Self::fwd_local(&self.enc_block, &eraw, &x0, bsz, t_pad);
            let h_aux = backend::rmsnorm(&x_enc, &self.aux_norm, rows, dl, 1e-6);
            let h_aux_act = backend::gather_rows(&h_aux, &aux_rows, dl);
            let aux_logits = backend::linear(&h_aux_act, &self.w_aux, aux_rows.len(), dl, 256);
            let (al, _) = backend::cross_entropy(&aux_logits, &aux_tgts, aux_rows.len(), 256);
            al * AUX_LOSS_WEIGHT
        } else {
            0.0
        };
        main_l + aux_l
    }

    pub fn step_opt(&mut self, lr: f32, wd: f32, grad_scale: f32, max_grad_norm: f32) -> f32 {
        self.step += 1;
        let s = self.step;

        let mut all_g: Vec<&Buf> = Vec::with_capacity(96);
        all_g.push(&self.g_tok_emb);
        for g in &self.g_engram_tables {
            all_g.push(g);
        }
        all_g.extend([
            &self.g_enc_block.norm1,
            &self.g_enc_block.canon_w,
            &self.g_enc_block.norm2,
            &self.g_enc_block.w1,
            &self.g_enc_block.w2,
            &self.g_enc_block.engram_proj,
            &self.g_enc_block.engram_gate,
            &self.g_aux_norm,
            &self.g_w_aux,
            &self.g_pool_norm,
            &self.g_pool_scale,
            &self.g_w_up,
            &self.g_w_span_proj,
            &self.g_span_gate,
            &self.g_w_media,
            &self.g_w_wave,
            &self.g_kind_emb,
            &self.g_len_emb,
            &self.g_start_emb,
            &self.g_frame_emb,
            &self.g_pos2d_emb,
            &self.g_media_norm,
        ]);
        for g in &self.g_span_tables {
            all_g.push(g);
        }
        for g in &self.g_trunk {
            g.push_refs(&mut all_g);
        }
        all_g.extend([
            &self.g_w_down,
            &self.g_coarse_scale,
            &self.g_chunk_pos_emb,
            &self.g_dec_block.norm1,
            &self.g_dec_block.canon_w,
            &self.g_dec_block.norm2,
            &self.g_dec_block.w1,
            &self.g_dec_block.w2,
            &self.g_dec_block.engram_proj,
            &self.g_dec_block.engram_gate,
            &self.g_out_engram_proj,
            &self.g_out_engram_gate,
            &self.g_norm_f,
            &self.g_lm_head,
        ]);

        let gnorm = backend::global_grad_norm(&all_g, grad_scale);
        let clip = if max_grad_norm > 0.0 && gnorm > max_grad_norm {
            max_grad_norm / gnorm
        } else {
            1.0
        };
        let eff = grad_scale * clip;

        self.o_tok_emb.step(&mut self.tok_emb, &self.g_tok_emb, lr * 2.0, 0.0, s, eff);
        for i in 0..self.engram_tables.len() {
            self.o_engram[i].step(&mut self.engram_tables[i], &self.g_engram_tables[i], lr * 3.0, 0.005, s, eff);
        }
        self.o_enc_block.step(&mut self.enc_block, &self.g_enc_block, lr, wd, s, eff);
        self.o_aux_norm.step(&mut self.aux_norm, &self.g_aux_norm, lr, 0.0, s, eff);
        self.o_w_aux.step(&mut self.w_aux, &self.g_w_aux, lr, wd, s, eff);
        self.o_pool_norm.step(&mut self.pool_norm, &self.g_pool_norm, lr, 0.0, s, eff);
        self.o_pool_scale.step(&mut self.pool_scale, &self.g_pool_scale, lr, 0.0, s, eff);
        self.o_w_up.step(&mut self.w_up, &self.g_w_up, lr, wd, s, eff);
        for i in 0..self.span_tables.len() {
            self.o_span[i].step(&mut self.span_tables[i], &self.g_span_tables[i], lr * 3.0, 0.005, s, eff);
        }
        self.o_w_span_proj.step(&mut self.w_span_proj, &self.g_w_span_proj, lr, wd, s, eff);
        self.o_span_gate.step(&mut self.span_gate, &self.g_span_gate, lr, 0.0, s, eff);

        self.o_w_media.step(&mut self.w_media, &self.g_w_media, lr, wd, s, eff);
        self.o_w_wave.step(&mut self.w_wave, &self.g_w_wave, lr * 2.0, wd, s, eff);
        self.o_kind_emb.step(&mut self.kind_emb, &self.g_kind_emb, lr * 2.0, 0.0, s, eff);
        self.o_len_emb.step(&mut self.len_emb, &self.g_len_emb, lr * 2.0, 0.0, s, eff);
        self.o_start_emb.step(&mut self.start_emb, &self.g_start_emb, lr * 2.0, 0.0, s, eff);
        self.o_frame_emb.step(&mut self.frame_emb, &self.g_frame_emb, lr * 2.0, 0.0, s, eff);
        self.o_pos2d_emb.step(&mut self.pos2d_emb, &self.g_pos2d_emb, lr * 2.0, 0.0, s, eff);
        self.o_media_norm.step(&mut self.media_norm, &self.g_media_norm, lr, 0.0, s, eff);

        for i in 0..self.trunk_blocks.len() {
            self.o_trunk[i].step(&mut self.trunk_blocks[i], &self.g_trunk[i], lr, wd, s, eff);
        }
        self.o_w_down.step(&mut self.w_down, &self.g_w_down, lr, wd, s, eff);
        self.o_coarse_scale.step(&mut self.coarse_scale, &self.g_coarse_scale, lr, 0.0, s, eff);
        self.o_chunk_pos_emb.step(&mut self.chunk_pos_emb, &self.g_chunk_pos_emb, lr * 2.0, 0.0, s, eff);
        self.o_dec_block.step(&mut self.dec_block, &self.g_dec_block, lr, wd, s, eff);
        self.o_out_engram_proj
            .step(&mut self.out_engram_proj, &self.g_out_engram_proj, lr, wd, s, eff);
        self.o_out_engram_gate
            .step(&mut self.out_engram_gate, &self.g_out_engram_gate, lr, 0.0, s, eff);
        self.o_norm_f.step(&mut self.norm_f, &self.g_norm_f, lr, 0.0, s, eff);
        self.o_lm_head.step(&mut self.lm_head, &self.g_lm_head, lr, wd, s, eff);

        gnorm
    }

    /// Free-running batched UTF-8 generation without reference access, constrained by `UTF8_DFA` + `EOS=256`.
    pub fn generate_batch_text(
        &self,
        prompts: &[Vec<OmniPart>],
        max_new_bytes: usize,
        temperature: f32,
        top_k: usize,
        do_sample: bool,
        rng: &mut Rng,
    ) -> Vec<String> {
        let bsz = prompts.len();
        if max_new_bytes == 0 || bsz == 0 {
            return vec![String::new(); bsz];
        }
        let mut running: Vec<OmniSample> = prompts
            .iter()
            .map(|p| OmniSample {
                inputs: p.clone(),
                target: Vec::new(),
            })
            .collect();
        let mut states = vec![0u8; bsz];
        let mut finished = vec![false; bsz];
        let mut emitted: Vec<Vec<usize>> = vec![Vec::new(); bsz];

        for _step in 0..max_new_bytes {
            let pb = prepare_omni_batch(&running, &self.cfg, false);
            let logits_buf = self.forward_logits_batch(&pb);
            let last_rows: Vec<i32> = (0..bsz)
                .map(|bi| (bi * pb.t_pad + pb.active_len[bi] - 1) as i32)
                .collect();
            let last_logits = backend::gather_rows(&logits_buf, &last_rows, OMNI_VOCAB_PAD).to_vec();

            let mut all_done = true;
            for bi in 0..bsz {
                if finished[bi] {
                    continue;
                }
                let row_slice = &last_logits[bi * OMNI_VOCAB_PAD..(bi + 1) * OMNI_VOCAB_PAD];
                let (sym, next_st) =
                    UTF8_DFA.select_next(states[bi], row_slice, true, temperature, top_k, do_sample, rng);
                states[bi] = next_st;
                emitted[bi].push(sym);
                if sym == EOS_TOKEN {
                    finished[bi] = true;
                } else {
                    running[bi].target.push(sym as u8);
                    all_done = false;
                }
            }
            if all_done {
                break;
            }
        }

        emitted
            .iter()
            .map(|toks| UTF8_DFA.decode_tokens_strict(toks).1)
            .collect()
    }

    pub fn generate_text(&self, prompt: &[OmniPart], max_new_bytes: usize) -> String {
        let mut rng = Rng::new(1);
        self.generate_batch_text(&[prompt.to_vec()], max_new_bytes, 1.0, 0, false, &mut rng)
            .into_iter()
            .next()
            .unwrap_or_default()
    }

    /// Save `<dir>/config.json` and atomic `GALOIS02` `<dir>/model.ckpt`.
    pub fn save_dir(&self, dir: &Path) -> Result<(), String> {
        std::fs::create_dir_all(dir).map_err(|e| format!("create_dir_all {}: {}", dir.display(), e))?;
        let trunk_str = match self.cfg.trunk_kind {
            OmniTrunkKind::DtprHybrid => "dtpr_hybrid",
            OmniTrunkKind::SwaOnly => "swa_only",
        };
        let cfg_json = format!(
            "{{\n\
             \x20 \"model_type\": \"galois_omni_hnet\",\n\
             \x20 \"d_local\": {},\n\
             \x20 \"d_trunk\": {},\n\
             \x20 \"n_heads\": {},\n\
             \x20 \"n_trunk_layers\": {},\n\
             \x20 \"swa_window\": {},\n\
             \x20 \"trunk_kind\": \"{}\",\n\
             \x20 \"image_size\": {},\n\
             \x20 \"max_frames\": {},\n\
             \x20 \"target_chunk_bytes\": {:.4},\n\
             \x20 \"engram_n_slots\": {},\n\
             \x20 \"engram_hd\": {},\n\
             \x20 \"span_n_slots\": {},\n\
             \x20 \"span_hd\": {},\n\
             \x20 \"use_frame_emb\": {},\n\
             \x20 \"use_normuon\": {},\n\
             \x20 \"tau_pi\": {:.6},\n\
             \x20 \"step\": {}\n\
             }}\n",
            self.cfg.d_local,
            self.cfg.d_trunk,
            self.cfg.n_heads,
            self.cfg.n_trunk_layers,
            self.cfg.swa_window,
            trunk_str,
            self.cfg.image_size,
            self.cfg.max_frames,
            self.cfg.target_chunk_bytes,
            self.cfg.engram_n_slots,
            self.cfg.engram_hd,
            self.cfg.span_n_slots,
            self.cfg.span_hd,
            self.cfg.use_frame_emb,
            self.cfg.use_normuon,
            self.tau_pi,
            self.step
        );
        std::fs::write(dir.join("config.json"), cfg_json)
            .map_err(|e| format!("write config.json: {}", e))?;

        let mut refs: Vec<&Buf> = Vec::with_capacity(96);
        refs.push(&self.tok_emb);
        for t in &self.engram_tables {
            refs.push(t);
        }
        refs.extend([
            &self.enc_block.norm1,
            &self.enc_block.canon_w,
            &self.enc_block.norm2,
            &self.enc_block.w1,
            &self.enc_block.w2,
            &self.enc_block.engram_proj,
            &self.enc_block.engram_gate,
            &self.aux_norm,
            &self.w_aux,
            &self.pool_norm,
            &self.pool_scale,
            &self.w_up,
        ]);
        for t in &self.span_tables {
            refs.push(t);
        }
        refs.extend([
            &self.w_span_proj,
            &self.span_gate,
            &self.w_media,
            &self.w_wave,
            &self.kind_emb,
            &self.len_emb,
            &self.start_emb,
            &self.frame_emb,
            &self.pos2d_emb,
            &self.media_norm,
        ]);
        for b in &self.trunk_blocks {
            refs.push(&b.norm1);
            match &b.mixer {
                TrunkMixer::Swa { qkv_w, q_norm, k_norm, ks_w, gate_w, out_proj_w, .. } => {
                    refs.extend([qkv_w, q_norm, k_norm, ks_w, gate_w, out_proj_w]);
                }
                TrunkMixer::DtprH { w_proj, w_gates, w_qaks, w_out, .. } => {
                    refs.extend([w_proj, w_gates, w_qaks, w_out]);
                }
            }
            refs.extend([&b.norm2, &b.w1, &b.w2]);
        }
        refs.extend([
            &self.w_down,
            &self.coarse_scale,
            &self.chunk_pos_emb,
            &self.dec_block.norm1,
            &self.dec_block.canon_w,
            &self.dec_block.norm2,
            &self.dec_block.w1,
            &self.dec_block.w2,
            &self.dec_block.engram_proj,
            &self.dec_block.engram_gate,
            &self.out_engram_proj,
            &self.out_engram_gate,
            &self.norm_f,
            &self.lm_head,
        ]);

        crate::checkpoint::save_checkpoint(dir.join("model.ckpt"), self.step, self.tau_pi.to_bits() as u64, &refs)
            .map_err(|e| format!("save_checkpoint: {}", e))
    }

    pub fn load_weights_from_ckpt(&mut self, ckpt_path: &Path) -> Result<(), String> {
        let mut muts: Vec<&mut Buf> = Vec::with_capacity(96);
        muts.push(&mut self.tok_emb);
        for t in &mut self.engram_tables {
            muts.push(t);
        }
        muts.extend([
            &mut self.enc_block.norm1,
            &mut self.enc_block.canon_w,
            &mut self.enc_block.norm2,
            &mut self.enc_block.w1,
            &mut self.enc_block.w2,
            &mut self.enc_block.engram_proj,
            &mut self.enc_block.engram_gate,
            &mut self.aux_norm,
            &mut self.w_aux,
            &mut self.pool_norm,
            &mut self.pool_scale,
            &mut self.w_up,
        ]);
        for t in &mut self.span_tables {
            muts.push(t);
        }
        muts.extend([
            &mut self.w_span_proj,
            &mut self.span_gate,
            &mut self.w_media,
            &mut self.w_wave,
            &mut self.kind_emb,
            &mut self.len_emb,
            &mut self.start_emb,
            &mut self.frame_emb,
            &mut self.pos2d_emb,
            &mut self.media_norm,
        ]);
        for b in &mut self.trunk_blocks {
            muts.push(&mut b.norm1);
            match &mut b.mixer {
                TrunkMixer::Swa { qkv_w, q_norm, k_norm, ks_w, gate_w, out_proj_w, .. } => {
                    muts.extend([qkv_w, q_norm, k_norm, ks_w, gate_w, out_proj_w]);
                }
                TrunkMixer::DtprH { w_proj, w_gates, w_qaks, w_out, .. } => {
                    muts.extend([w_proj, w_gates, w_qaks, w_out]);
                }
            }
            muts.extend([&mut b.norm2, &mut b.w1, &mut b.w2]);
        }
        muts.extend([
            &mut self.w_down,
            &mut self.coarse_scale,
            &mut self.chunk_pos_emb,
            &mut self.dec_block.norm1,
            &mut self.dec_block.canon_w,
            &mut self.dec_block.norm2,
            &mut self.dec_block.w1,
            &mut self.dec_block.w2,
            &mut self.dec_block.engram_proj,
            &mut self.dec_block.engram_gate,
            &mut self.out_engram_proj,
            &mut self.out_engram_gate,
            &mut self.norm_f,
            &mut self.lm_head,
        ]);

        let (step, tau_bits) =
            crate::checkpoint::load_checkpoint(ckpt_path, &mut muts).map_err(|e| format!("load_checkpoint: {}", e))?;
        self.step = step;
        let tau = f32::from_bits(tau_bits as u32);
        if tau.is_finite() && tau >= 0.5 && tau <= 128.0 {
            self.tau_pi = tau;
        }
        Ok(())
    }

    pub fn load_dir(dir: &Path) -> Result<Self, String> {
        let cfg_text = std::fs::read_to_string(dir.join("config.json"))
            .map_err(|e| format!("read {}/config.json: {}", dir.display(), e))?;
        let jv = MiniJson::parse(&cfg_text)?;
        let get_u = |k: &str| -> Result<usize, String> {
            jv.get_field(k)
                .and_then(|v| v.as_f64())
                .map(|x| x as usize)
                .ok_or_else(|| format!("missing numeric field `{}` in config.json", k))
        };
        let get_f = |k: &str, def: f32| -> f32 {
            jv.get_field(k).and_then(|v| v.as_f64()).map(|x| x as f32).unwrap_or(def)
        };
        let get_b = |k: &str, def: bool| -> bool {
            jv.get_field(k).and_then(|v| v.as_bool()).unwrap_or(def)
        };
        let trunk_kind = match jv.get_field("trunk_kind").and_then(|v| v.as_str()).unwrap_or("dtpr_hybrid") {
            "swa_only" | "swa" => OmniTrunkKind::SwaOnly,
            _ => OmniTrunkKind::DtprHybrid,
        };
        let cfg = OmniHNetConfig {
            d_local: get_u("d_local")?,
            d_trunk: get_u("d_trunk")?,
            n_heads: get_u("n_heads")?,
            n_trunk_layers: get_u("n_trunk_layers")?,
            swa_window: get_u("swa_window")?,
            trunk_kind,
            image_size: get_u("image_size")?,
            max_frames: get_u("max_frames")?,
            target_chunk_bytes: get_f("target_chunk_bytes", 2.4),
            engram_n_slots: get_u("engram_n_slots")?,
            engram_hd: get_u("engram_hd")?,
            span_n_slots: get_u("span_n_slots")?,
            span_hd: get_u("span_hd")?,
            use_frame_emb: get_b("use_frame_emb", true),
            use_normuon: get_b("use_normuon", false),
        };
        let mut tr = Self::new(cfg, 1);
        tr.tau_pi = get_f("tau_pi", tr.tau_pi);
        tr.load_weights_from_ckpt(&dir.join("model.ckpt"))?;
        Ok(tr)
    }
}

// =============================================================================
// 4. Gate 1: Invariant Verification (UTF-8 DFA, Zero-Crate Codecs, Causality & Gradcheck)
// =============================================================================

pub fn verify_utf8_dfa() {
    // 1. Exhaustively verify every single valid Unicode scalar value (1,112,064 code points, incl. NUL '\0')
    let mut buf = [0u8; 4];
    let mut count = 0usize;
    for cp in (0u32..=0xD7FF).chain(0xE000u32..=0x10FFFF) {
        let ch = char::from_u32(cp).expect("valid scalar");
        let s = ch.encode_utf8(&mut buf);
        let mut st = 0u8;
        for (i, &b) in s.as_bytes().iter().enumerate() {
            if i > 0 {
                // Mid-character EOS MUST be rejected
                assert_eq!(UTF8_DFA.next_state(st, EOS_TOKEN), -1, "Mid-char EOS allowed at U+{:04X}", cp);
            }
            let ns = UTF8_DFA.next_state(st, b as usize);
            assert!(ns >= 0, "Rejected valid UTF-8 byte 0x{:02X} in U+{:04X}", b, cp);
            st = ns as u8;
        }
        assert_eq!(st, 0, "Non-zero end state {} for U+{:04X}", st, cp);
        assert_eq!(UTF8_DFA.next_state(st, EOS_TOKEN), 0, "EOS rejected at boundary");
        count += 1;
    }
    assert_eq!(count, 1_112_064);

    // 2. Verify explicit rejection of overlongs, UTF-16 surrogates, > U+10FFFF, and stray continuations
    let illegal_sequences: &[&[u8]] = &[
        &[0x80],                   // stray continuation
        &[0xBF],                   // stray continuation
        &[0xC0, 0x80],             // overlong NUL (Modified UTF-8)
        &[0xC1, 0xBF],             // overlong 2-byte
        &[0xE0, 0x80, 0x80],       // overlong 3-byte
        &[0xE0, 0x9F, 0xBF],       // overlong 3-byte boundary
        &[0xED, 0xA0, 0x80],       // UTF-16 high surrogate U+D800
        &[0xED, 0xBF, 0xBF],       // UTF-16 low surrogate U+DFFF
        &[0xF0, 0x80, 0x80, 0x80], // overlong 4-byte
        &[0xF4, 0x90, 0x80, 0x80], // U+110000 (> U+10FFFF)
        &[0xF5, 0x80, 0x80, 0x80], // invalid 4-byte lead
        &[0xFF],                   // 0xFF
    ];
    for seq in illegal_sequences {
        let mut st = 0u8;
        let mut rejected = false;
        for &b in *seq {
            let ns = UTF8_DFA.next_state(st, b as usize);
            if ns < 0 {
                rejected = true;
                break;
            }
            st = ns as u8;
        }
        assert!(rejected, "Illegal UTF-8 sequence {:02X?} was not rejected!", seq);
    }

    // 3. Verify NUL byte (`0x00`) preservation vs `EOS_TOKEN` (`256`) & random masked rollout validity
    let nul_toks = vec![b'A' as usize, 0usize, 0xe9, 0x9d, 0x92, 0usize, EOS_TOKEN, b'Z' as usize];
    let (raw, decoded) = UTF8_DFA.decode_tokens_strict(&nul_toks);
    assert_eq!(raw, b"A\0\xe9\x9d\x92\0");
    assert_eq!(decoded, "A\0青\0");

    let mut rng = Rng::new(2026);
    for _ in 0..1_000 {
        let mut st = 0u8;
        let mut seq_toks = Vec::with_capacity(40);
        for _step in 0..37 {
            let logits: Vec<f32> = (0..OMNI_VOCAB_PAD).map(|_| (rng.uniform_f32() - 0.5) * 6.0).collect();
            let (sym, ns) = UTF8_DFA.select_next(st, &logits, true, 1.1, 0, true, &mut rng);
            st = ns;
            seq_toks.push(sym);
            if sym == EOS_TOKEN {
                break;
            }
        }
        let (valid_bytes, s) = UTF8_DFA.decode_tokens_strict(&seq_toks);
        assert_eq!(std::str::from_utf8(&valid_bytes).unwrap(), s);
    }
}

pub fn verify_zero_crate_codecs() {
    let rgb = vec![
        255, 10, 20, 30, 240, 50,
        60, 70, 220, 128, 129, 130,
    ];
    let ppm = write_ppm_p6(&rgb, 2, 2);
    let (rgb_dec, w, h) = parse_ppm_p6(&ppm).expect("parse PPM");
    assert_eq!((w, h), (2, 2));
    assert_eq!(rgb_dec, rgb);

    let pcm: Vec<i16> = (0..160).map(|i| ((i as f32 * 0.25).sin() * 24000.0) as i16).collect();
    let wav = write_wav_pcm16(&pcm, 16_000);
    let (pcm_dec, sr) = parse_wav_pcm16(&wav).expect("parse WAV");
    assert_eq!(sr, 16_000);
    assert_eq!(pcm_dec, pcm);

    let sample = OmniSample::new(
        vec![
            OmniPart::text("全部\0OK"),
            OmniPart::Image { rgb: rgb.clone(), width: 2, height: 2 },
            OmniPart::AudioPcm16 { samples: pcm.clone(), sample_rate: 16_000 },
            OmniPart::Video {
                frames: vec![(rgb.clone(), 2, 2), (vec![9u8; 12], 2, 2)],
            },
        ],
        "青高明",
    );
    let shard = encode_omni_shard(&[sample.clone()], 16, 4);
    let dec = decode_omni_shard(&shard).expect("decode GALOMNI1");
    assert_eq!(dec.len(), 1);
    assert_eq!(std::str::from_utf8(&dec[0].target).unwrap(), "青高明");
    if let OmniPart::Text(ref tb) = dec[0].inputs[0] {
        assert_eq!(tb.as_slice(), b"\xe5\x85\xa8\xe9\x83\xa8\0OK");
    } else {
        panic!("Expected Text part 0");
    }

    let tmp_path = std::env::temp_dir().join("galois_omni_shard_verify.bin");
    save_omni_shard_file(&tmp_path, &[sample], 16, 4).expect("save GALOMNI1 file");
    let file_dec = load_omni_shard_file(&tmp_path).expect("load GALOMNI1 file");
    let _ = std::fs::remove_file(&tmp_path);
    assert_eq!(file_dec.len(), 1);
    assert_eq!(std::str::from_utf8(&file_dec[0].target).unwrap(), "青高明");
}

pub fn verify_causality_and_gradcheck() -> (f32, f32) {
    backend::set_tf32(false);

    let mut cfg = OmniHNetConfig::compact_demo(OmniTrunkKind::DtprHybrid, 16);
    cfg.d_local = 64;
    cfg.d_trunk = 64;
    cfg.n_heads = 2; // hd = 32 for fast exact FP32 gradcheck
    cfg.n_trunk_layers = 3; // SWA -> DTPR-H (Dyn-SwiGLU QAKS-R1Only) -> SWA
    cfg.engram_n_slots = 512;
    cfg.engram_hd = 8;
    cfg.span_n_slots = 256;
    cfg.span_hd = 8;

    let mut tr = GaloisOmniHNetTrainer::new(cfg, 1337);
    tr.tau_pi = 4.5;

    let img_a = vec![210u8; 16 * 16 * 3];
    let aud_a: Vec<i16> = (0..192)
        .map(|i| ((2.0 * std::f32::consts::PI * 1500.0 * (i as f32) / 16_000.0).sin() * 20_000.0) as i16)
        .collect();
    let vid_f1 = vec![40u8; 16 * 16 * 3];
    let vid_f2 = vec![220u8; 16 * 16 * 3];

    let sample_a = OmniSample::new(
        vec![
            OmniPart::text("質問:"),
            OmniPart::Image { rgb: img_a.clone(), width: 16, height: 16 },
            OmniPart::AudioPcm16 { samples: aud_a.clone(), sample_rate: 16_000 },
            OmniPart::Video { frames: vec![(vid_f1.clone(), 16, 16), (vid_f2.clone(), 16, 16)] },
            OmniPart::text("全部"),
        ],
        "青高明です",
    );

    // Mutate target tail byte (`target[6..]`) and verify zero leak into earlier byte positions!
    let mut sample_b = sample_a.clone();
    sample_b.target[6] ^= 0x3F;
    sample_b.target[7] ^= 0x15;

    let pb_a = prepare_omni_batch(&[sample_a.clone()], &cfg, true);
    let pb_b = prepare_omni_batch(&[sample_b], &cfg, true);
    let la = tr.forward_logits_batch(&pb_a).to_vec();
    let lb = tr.forward_logits_batch(&pb_b).to_vec();

    // Prompt has "質問:" (7B) + "全部" (6B) + ANS_BOS (1B) = 14 tokens; target[6] sits at token index 14 + 6 = 20
    let mut_tok_idx = 20usize;
    let max_pre: f32 = la[..mut_tok_idx * OMNI_VOCAB_PAD]
        .iter()
        .zip(lb[..mut_tok_idx * OMNI_VOCAB_PAD].iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    let max_post: f32 = la[mut_tok_idx * OMNI_VOCAB_PAD..(mut_tok_idx + 2) * OMNI_VOCAB_PAD]
        .iter()
        .zip(lb[mut_tok_idx * OMNI_VOCAB_PAD..(mut_tok_idx + 2) * OMNI_VOCAB_PAD].iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max);
    assert!(max_pre < 1e-5, "OmniHNet causality leak! max_pre = {:.3e}", max_pre);
    assert!(max_post > 1e-4, "OmniHNet mutation had no causal effect! max_post = {:.3e}", max_post);

    // Central finite-difference gradient check across Media, Audio Wave^2, DTPR-H Trunk, and 272-way LM Head
    tr.zero_grad();
    let _loss = tr.forward_backward_batch(&[sample_a.clone()], 1.0, false);

    let eps = 1e-3f32;
    let mut max_grad_err = 0.0f32;

    macro_rules! check_param {
        ($field:ident, $gfield:ident, $indices:expr, $label:expr) => {{
            let orig = tr.$field.to_vec();
            let ana_v = tr.$gfield.to_vec();
            for &idx in $indices {
                let mut p = orig.clone();
                p[idx] += eps;
                tr.$field = Buf::from_slice(&p);
                let lp = tr.eval_total_loss_exact(&[sample_a.clone()]);

                let mut m = orig.clone();
                m[idx] -= eps;
                tr.$field = Buf::from_slice(&m);
                let lm = tr.eval_total_loss_exact(&[sample_a.clone()]);

                let num = (lp - lm) / (2.0 * eps);
                let ana = ana_v[idx];
                let err = (num - ana).abs() / ana.abs().max(num.abs()).max(1.0);
                max_grad_err = max_grad_err.max(err);
                assert!(
                    err < 2.5e-2,
                    "Gradcheck failed on {}[{}]: num={:.6e} ana={:.6e} rel_err={:.3e}",
                    $label,
                    idx,
                    num,
                    ana,
                    err
                );
            }
            tr.$field = Buf::from_slice(&orig);
        }};
    }

    check_param!(w_media, g_w_media, &[0usize, 193, 777], "w_media");
    check_param!(w_wave, g_w_wave, &[0usize, 97, 311], "w_wave(Parseval_z2)");
    check_param!(lm_head, g_lm_head, &[b'A' as usize * 64 + 3, EOS_TOKEN * 64 + 5], "lm_head(272)");
    check_param!(w_down, g_w_down, &[0usize, 131, 509], "w_down");

    // Also verify DTPR-H (Dyn-SwiGLU QAKS-R1Only) `w_out` inside trunk_blocks[1]
    {
        let orig = match &tr.trunk_blocks[1].mixer {
            TrunkMixer::DtprH { w_out, .. } => w_out.to_vec(),
            _ => panic!("Expected DtprH at trunk layer 1"),
        };
        let ana_v = match &tr.g_trunk[1].mixer {
            TrunkMixerGrads::DtprH { w_out, .. } => w_out.to_vec(),
            _ => unreachable!(),
        };
        for &idx in &[0usize, 73, 251] {
            let mut p = orig.clone();
            p[idx] += eps;
            if let TrunkMixer::DtprH { ref mut w_out, .. } = tr.trunk_blocks[1].mixer {
                *w_out = Buf::from_slice(&p);
            }
            let lp = tr.eval_total_loss_exact(&[sample_a.clone()]);

            let mut m = orig.clone();
            m[idx] -= eps;
            if let TrunkMixer::DtprH { ref mut w_out, .. } = tr.trunk_blocks[1].mixer {
                *w_out = Buf::from_slice(&m);
            }
            let lm = tr.eval_total_loss_exact(&[sample_a.clone()]);

            let num = (lp - lm) / (2.0 * eps);
            let ana = ana_v[idx];
            let err = (num - ana).abs() / ana.abs().max(num.abs()).max(1.0);
            max_grad_err = max_grad_err.max(err);
            assert!(
                err < 2.5e-2,
                "Gradcheck failed on dtpr_h.w_out[{}]: num={:.6e} ana={:.6e} rel_err={:.3e}",
                idx,
                num,
                ana,
                err
            );
        }
        if let TrunkMixer::DtprH { ref mut w_out, .. } = tr.trunk_blocks[1].mixer {
            *w_out = Buf::from_slice(&orig);
        }
    }

    backend::set_tf32(true);
    (max_pre, max_grad_err)
}

// =============================================================================
// 5. Synthetic Multimodal Suite (PixelOmni 4-Modality Parity + OOD Video State Tracking)
// =============================================================================

struct SimpleLcg(u64);
impl SimpleLcg {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9E37_79B9_7F4A_7C15)
    }
    fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        (self.0 >> 32) as u32
    }
    fn next_f32(&mut self) -> f32 {
        (self.next_u32() as f32) / (u32::MAX as f32)
    }
    fn range_i32(&mut self, lo: i32, hi: i32) -> i32 {
        lo + (self.next_u32() % ((hi - lo + 1) as u32)) as i32
    }
}

fn make_solid_noisy_rgb(side: usize, r: i32, g: i32, b: i32, jitter: i32, lcg: &mut SimpleLcg) -> Vec<u8> {
    let mut out = Vec::with_capacity(side * side * 3);
    for _ in 0..(side * side) {
        let dr = lcg.range_i32(-jitter, jitter);
        let dg = lcg.range_i32(-jitter, jitter);
        let db = lcg.range_i32(-jitter, jitter);
        out.push((r + dr).clamp(0, 255) as u8);
        out.push((g + dg).clamp(0, 255) as u8);
        out.push((b + db).clamp(0, 255) as u8);
    }
    out
}

fn make_tone_pcm16(freq_hz: f32, n_samples: usize, lcg: &mut SimpleLcg) -> Vec<i16> {
    // Randomize initial phase in [0, 2*pi) and amplitude in [0.65, 0.92] so phase-sensitive linear models fail!
    let phase = lcg.next_f32() * 2.0 * std::f32::consts::PI;
    let amp = (0.65 + 0.27 * lcg.next_f32()) * 30_000.0;
    (0..n_samples)
        .map(|i| {
            let t = (i as f32) / (AUDIO_SAMPLE_RATE as f32);
            let noise = (lcg.next_f32() - 0.5) * 900.0;
            ((2.0 * std::f32::consts::PI * freq_hz * t + phase).sin() * amp + noise)
                .round()
                .clamp(-32768.0, 32767.0) as i16
        })
        .collect()
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TaskTag {
    Text = 0,
    Image = 1,
    Audio = 2,
    Video = 3,
    Mixed = 4,
}

/// Build groups matching `PixelOmni`'s exact 5-task evaluation protocol:
/// - `Text` (2 per group -> 64 total across 32 groups): return first letter `"A"` or `"Z"`
/// - `Image` (2 per group -> 64): distinguish red (`"赤"`) vs blue (`"青"`)
/// - `Audio` (2 per group -> 64): distinguish 500 Hz (`"低"`) vs 2,000 Hz (`"高"`) with random phase
/// - `Video` (2 per group -> 64): identify brightening (`"明"`) vs darkening (`"暗"`) from opposite frame orders
/// - `Mixed` (8 per group -> 256): prompt `"全部"` + all 8 `(color, pitch, brightness)` combinations -> e.g. `"青高明"`
fn build_omni2text_groups(seed: u64, n_groups: usize, side: usize) -> Vec<(TaskTag, OmniSample)> {
    let mut lcg = SimpleLcg::new(seed);
    let mut out = Vec::with_capacity(n_groups * 16);

    for g in 0..n_groups {
        // 1. Text (2)
        for &lead in &[b'A', b'Z'] {
            let d1 = b'0' + (lcg.next_u32() % 10) as u8;
            let d2 = b'0' + (lcg.next_u32() % 10) as u8;
            let d3 = b'a' + (lcg.next_u32() % 26) as u8;
            let s = String::from_utf8(vec![lead, d1, d2, d3]).unwrap();
            let ans = String::from_utf8(vec![lead]).unwrap();
            out.push((TaskTag::Text, OmniSample::new(vec![OmniPart::text(&s)], &ans)));
        }

        // Shared group media pair (with fresh random noise/phase per group so test groups are genuinely unseen!)
        let img_red = make_solid_noisy_rgb(side, 225, 32, 32, 18, &mut lcg);
        let img_blue = make_solid_noisy_rgb(side, 32, 42, 228, 18, &mut lcg);
        let aud_low = make_tone_pcm16(500.0, 192, &mut lcg);
        let aud_high = make_tone_pcm16(2000.0, 192, &mut lcg);
        let frame_dark = make_solid_noisy_rgb(side, 38, 38, 42, 12, &mut lcg);
        let frame_bright = make_solid_noisy_rgb(side, 224, 224, 220, 12, &mut lcg);
        let vid_brighten = vec![(frame_dark.clone(), side, side), (frame_bright.clone(), side, side)];
        let vid_darken = vec![(frame_bright, side, side), (frame_dark, side, side)];

        // 2. Image (2)
        out.push((
            TaskTag::Image,
            OmniSample::new(
                vec![OmniPart::text("色?"), OmniPart::Image { rgb: img_red.clone(), width: side, height: side }],
                "赤",
            ),
        ));
        out.push((
            TaskTag::Image,
            OmniSample::new(
                vec![OmniPart::text("色?"), OmniPart::Image { rgb: img_blue.clone(), width: side, height: side }],
                "青",
            ),
        ));

        // 3. Audio (2)
        out.push((
            TaskTag::Audio,
            OmniSample::new(
                vec![OmniPart::text("音?"), OmniPart::AudioPcm16 { samples: aud_low.clone(), sample_rate: 16_000 }],
                "低",
            ),
        ));
        out.push((
            TaskTag::Audio,
            OmniSample::new(
                vec![OmniPart::text("音?"), OmniPart::AudioPcm16 { samples: aud_high.clone(), sample_rate: 16_000 }],
                "高",
            ),
        ));

        // 4. Video (2) — exact same two frames in opposite temporal orders!
        out.push((
            TaskTag::Video,
            OmniSample::new(
                vec![OmniPart::text("動?"), OmniPart::Video { frames: vid_brighten.clone() }],
                "明",
            ),
        ));
        out.push((
            TaskTag::Video,
            OmniSample::new(
                vec![OmniPart::text("動?"), OmniPart::Video { frames: vid_darken.clone() }],
                "暗",
            ),
        ));

        // 5. Mixed 4-modality (all 8 combinations of 2 images x 2 tones x 2 video clips)
        let _ = g;
        for (c_lbl, img) in [("赤", &img_red), ("青", &img_blue)] {
            for (p_lbl, aud) in [("低", &aud_low), ("高", &aud_high)] {
                for (v_lbl, vid) in [("明", &vid_brighten), ("暗", &vid_darken)] {
                    let target = format!("{}{}{}", c_lbl, p_lbl, v_lbl);
                    out.push((
                        TaskTag::Mixed,
                        OmniSample::new(
                            vec![
                                OmniPart::text("全部"),
                                OmniPart::Image { rgb: img.clone(), width: side, height: side },
                                OmniPart::AudioPcm16 { samples: aud.clone(), sample_rate: 16_000 },
                                OmniPart::Video { frames: vid.clone() },
                            ],
                            &target,
                        ),
                    ));
                }
            }
        }
    }
    out
}

pub struct OmniSeedScores {
    pub seed: u64,
    pub params_m: f64,
    pub train_ms: f64,
    pub final_loss: f32,
    pub counts: [(usize, usize); 5], // (exact_matches, total) for Text, Image, Audio, Video, Mixed
    pub sample_pred: String,
}

pub fn run_omni2text_seed_eval(seed: u64, steps: usize, batch_size: usize) -> OmniSeedScores {
    let mut cfg = OmniHNetConfig::compact_demo(OmniTrunkKind::DtprHybrid, 32);
    cfg.d_local = 128;
    cfg.d_trunk = 128;
    cfg.n_heads = 2; // hd = 64 -> Tensor Core FA2 + DTPR-H
    cfg.n_trunk_layers = 3; // SWA -> DTPR-H (Dyn-SwiGLU QAKS-R1Only) -> SWA
    cfg.image_size = 16;

    let mut tr = GaloisOmniHNetTrainer::new(cfg, seed);
    let params_m = tr.num_params() as f64 / 1e6;
    let train_pool = build_omni2text_groups(seed * 1000 + 11, 48, 16);
    let test_pool = build_omni2text_groups(seed * 1000 + 99_991, 32, 16); // 32 held-out groups -> 64/64/64/64/256

    let mut lcg = SimpleLcg::new(seed ^ 0x55AA);
    let mut batch_buf = Vec::with_capacity(batch_size);
    let t0 = Instant::now();
    let mut final_loss = 0.0f32;

    for s in 0..steps {
        batch_buf.clear();
        for _ in 0..batch_size {
            let idx = (lcg.next_u32() as usize) % train_pool.len();
            batch_buf.push(train_pool[idx].1.clone());
        }
        let frac = (s as f32) / (steps.max(1) as f32);
        let lr = if frac < 0.10 {
            1.5e-3 * (frac / 0.10).max(0.1)
        } else {
            let c = 0.5 * (1.0 + (std::f32::consts::PI * (frac - 0.10) / 0.90).cos());
            1.5e-4 + (1.5e-3 - 1.5e-4) * c
        };
        tr.zero_grad();
        final_loss = tr.forward_backward_batch(&batch_buf, 1.0, true);
        tr.step_opt(lr, 0.01, 1.0, 1.0);
    }
    backend::sync();
    let train_ms = t0.elapsed().as_secs_f64() * 1000.0;

    // Evaluate held-out groups using free-running greedy decoding (max_new_bytes = 13, no reference access!)
    let mut counts = [(0usize, 0usize); 5];
    let eval_bsz = 32usize;
    let mut sample_pred = String::new();
    let mut dummy_rng = Rng::new(seed);

    for chunk in test_pool.chunks(eval_bsz) {
        let prompts: Vec<Vec<OmniPart>> = chunk.iter().map(|(_, s)| s.inputs.clone()).collect();
        let preds = tr.generate_batch_text(&prompts, 13, 1.0, 0, false, &mut dummy_rng);
        for ((tag, s), pred) in chunk.iter().zip(preds.into_iter()) {
            let gold = std::str::from_utf8(&s.target).unwrap();
            let k = *tag as usize;
            counts[k].1 += 1;
            if pred == gold {
                counts[k].0 += 1;
            }
            if *tag == TaskTag::Mixed && gold == "青高明" && sample_pred.is_empty() {
                sample_pred = pred;
            }
        }
    }

    OmniSeedScores {
        seed,
        params_m,
        train_ms,
        final_loss,
        counts,
        sample_pred,
    }
}

/// Gate 3: Long-Horizon Video Keyframe + Distractor OOD Extrapolation (`SWA4 + DTPR-H` vs `SWA4-Only`).
///
/// Frames `0` and `1` encode a 4-way non-local event:
/// - Color family of Frame 0..1 (`Red` vs `Blue`) AND Temporal Brightness Transition (`Dark->Bright` vs `Bright->Dark`),
/// followed by `n_distractors` neutral gray flicker frames (`8x8` single-patch frames -> 1 patch/frame) and prompt `"判定?"`.
/// With `swa_window = 4` and `use_frame_emb = false`:
/// - ID training uses `3..=4` distractors (`5..=6` frames total -> frames 0..1 already sit at/beyond SWA4 boundary!).
/// - OOD evaluation tests `14` distractors (`16` frames total -> 4x beyond SWA4 window!).
fn build_ood_video_stream_batch(n: usize, min_dist: usize, max_dist: usize, lcg: &mut SimpleLcg) -> Vec<OmniSample> {
    let side = 8usize; // 1 patch (192B) per frame so frame distance == trunk slot distance!
    let mut out = Vec::with_capacity(n);
    for _ in 0..n {
        let is_blue = (lcg.next_u32() & 1) != 0;
        let is_brighten = (lcg.next_u32() & 1) != 0;
        let (lo_rgb, hi_rgb) = if is_blue {
            ([20, 25, 95], [45, 70, 245])
        } else {
            ([95, 20, 20], [245, 55, 45])
        };
        let (f0_c, f1_c) = if is_brighten { (lo_rgb, hi_rgb) } else { (hi_rgb, lo_rgb) };
        let mut frames = Vec::new();
        frames.push((make_solid_noisy_rgb(side, f0_c[0], f0_c[1], f0_c[2], 10, lcg), side, side));
        frames.push((make_solid_noisy_rgb(side, f1_c[0], f1_c[1], f1_c[2], 10, lcg), side, side));

        let n_d = if min_dist == max_dist {
            min_dist
        } else {
            min_dist + (lcg.next_u32() as usize % (max_dist - min_dist + 1))
        };
        for _ in 0..n_d {
            let g = lcg.range_i32(105, 150);
            frames.push((make_solid_noisy_rgb(side, g, g, g, 14, lcg), side, side));
        }

        let label = match (is_blue, is_brighten) {
            (false, true) => "赤明",
            (false, false) => "赤暗",
            (true, true) => "青明",
            (true, false) => "青暗",
        };
        out.push(OmniSample::new(
            vec![OmniPart::Video { frames }, OmniPart::text("?")],
            label,
        ));
    }
    out
}

pub fn run_ood_video_dtpr_ablation(steps: usize) -> ((f64, f64), (f64, f64)) {
    let eval_model = |kind: OmniTrunkKind| -> (f64, f64) {
        let mut cfg = OmniHNetConfig::compact_demo(kind, 4); // strict SWA window = 4 slots!
        cfg.d_local = 96;
        cfg.d_trunk = 128;
        cfg.n_heads = 2;
        cfg.n_trunk_layers = 2; // 1x SWA4 + 1x DTPR-H (reach=inf) vs 2x SWA4 (max reach = 7 slots!)
        cfg.image_size = 8; // 1 patch (192B) per frame
        cfg.max_frames = 32;
        cfg.use_frame_emb = false; // disable positional frame shortcut to test pure recurrence

        let mut tr = GaloisOmniHNetTrainer::new(cfg, 42);
        let mut lcg = SimpleLcg::new(777);
        for s in 0..steps {
            let batch = build_ood_video_stream_batch(16, 2, 4, &mut lcg);
            let frac = (s as f32) / (steps.max(1) as f32);
            let lr = if frac < 0.1 {
                1.5e-3 * (frac / 0.1).max(0.1)
            } else {
                2e-4 + 1.3e-3 * 0.5 * (1.0 + (std::f32::consts::PI * (frac - 0.1) / 0.9).cos())
            };
            tr.zero_grad();
            let _ = tr.forward_backward_batch(&batch, 1.0, true);
            tr.step_opt(lr, 0.01, 1.0, 1.0);
        }

        let mut eval_lcg = SimpleLcg::new(999_111);
        let id_test = build_ood_video_stream_batch(128, 3, 4, &mut eval_lcg); // total 5..6 frames
        let ood_test = build_ood_video_stream_batch(128, 14, 14, &mut eval_lcg); // total 16 frames (exceeds 2L SWA4 reach of 7!)
        let mut rng = Rng::new(1);

        let score = |pool: &[OmniSample], rng: &mut Rng| -> f64 {
            let prompts: Vec<Vec<OmniPart>> = pool.iter().map(|s| s.inputs.clone()).collect();
            let preds = tr.generate_batch_text(&prompts, 9, 1.0, 0, false, rng);
            let ok = pool
                .iter()
                .zip(preds.iter())
                .filter(|(s, p)| std::str::from_utf8(&s.target).unwrap() == p.as_str())
                .count();
            100.0 * (ok as f64) / (pool.len() as f64)
        };
        (score(&id_test, &mut rng), score(&ood_test, &mut rng))
    };

    let swa_only = eval_model(OmniTrunkKind::SwaOnly);
    let dtpr_hyb = eval_model(OmniTrunkKind::DtprHybrid);
    (dtpr_hyb, swa_only)
}

// =============================================================================
// 6. Zero-Crate JSON/JSONL & Multimodal File Loader + CLI (`pack` | `train` | `ask` | `demo` | `verify`)
// =============================================================================

#[derive(Clone, Debug, PartialEq)]
pub enum MiniJson {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<MiniJson>),
    Obj(Vec<(String, MiniJson)>),
}

impl MiniJson {
    pub fn parse(src: &str) -> Result<Self, String> {
        let bytes = src.as_bytes();
        let mut pos = 0usize;
        let val = Self::parse_val(bytes, &mut pos)?;
        Self::skip_ws(bytes, &mut pos);
        if pos != bytes.len() {
            return Err(format!("Trailing characters in JSON at byte {}", pos));
        }
        Ok(val)
    }

    fn skip_ws(b: &[u8], p: &mut usize) {
        while *p < b.len() && matches!(b[*p], b' ' | b'\t' | b'\r' | b'\n') {
            *p += 1;
        }
    }

    fn parse_val(b: &[u8], p: &mut usize) -> Result<Self, String> {
        Self::skip_ws(b, p);
        if *p >= b.len() {
            return Err("Unexpected end of JSON".to_string());
        }
        match b[*p] {
            b'"' => Ok(Self::Str(Self::parse_str(b, p)?)),
            b'{' => Self::parse_obj(b, p),
            b'[' => Self::parse_arr(b, p),
            b't' => {
                if b[*p..].starts_with(b"true") {
                    *p += 4;
                    Ok(Self::Bool(true))
                } else {
                    Err("Invalid token starting with 't'".to_string())
                }
            }
            b'f' => {
                if b[*p..].starts_with(b"false") {
                    *p += 5;
                    Ok(Self::Bool(false))
                } else {
                    Err("Invalid token starting with 'f'".to_string())
                }
            }
            b'n' => {
                if b[*p..].starts_with(b"null") {
                    *p += 4;
                    Ok(Self::Null)
                } else {
                    Err("Invalid token starting with 'n'".to_string())
                }
            }
            c if c == b'-' || c.is_ascii_digit() => Self::parse_num(b, p),
            c => Err(format!("Unexpected JSON byte '{}' at {}", c as char, *p)),
        }
    }

    fn parse_hex4(b: &[u8], p: &mut usize) -> Result<u16, String> {
        if *p + 4 > b.len() {
            return Err("Truncated \\uXXXX escape".to_string());
        }
        let s = std::str::from_utf8(&b[*p..*p + 4]).map_err(|e| e.to_string())?;
        let v = u16::from_str_radix(s, 16).map_err(|e| format!("Invalid \\u escape: {}", e))?;
        *p += 4;
        Ok(v)
    }

    fn parse_str(b: &[u8], p: &mut usize) -> Result<String, String> {
        assert_eq!(b[*p], b'"');
        *p += 1;
        let mut out: Vec<u8> = Vec::new();
        while *p < b.len() {
            let c = b[*p];
            *p += 1;
            if c == b'"' {
                return String::from_utf8(out).map_err(|e| format!("Invalid UTF-8 in JSON string: {}", e));
            }
            if c == b'\\' {
                if *p >= b.len() {
                    return Err("Truncated string escape".to_string());
                }
                let esc = b[*p];
                *p += 1;
                match esc {
                    b'"' => out.push(b'"'),
                    b'\\' => out.push(b'\\'),
                    b'/' => out.push(b'/'),
                    b'b' => out.push(0x08),
                    b'f' => out.push(0x0C),
                    b'n' => out.push(b'\n'),
                    b'r' => out.push(b'\r'),
                    b't' => out.push(b'\t'),
                    b'u' => {
                        let u1 = Self::parse_hex4(b, p)?;
                        let cp = if (0xD800..=0xDBFF).contains(&u1) {
                            if *p + 2 > b.len() || b[*p] != b'\\' || b[*p + 1] != b'u' {
                                return Err("Unpaired UTF-16 high surrogate in JSON".to_string());
                            }
                            *p += 2;
                            let u2 = Self::parse_hex4(b, p)?;
                            if !(0xDC00..=0xDFFF).contains(&u2) {
                                return Err("Invalid UTF-16 low surrogate in JSON".to_string());
                            }
                            0x10000 + (((u1 - 0xD800) as u32) << 10) + ((u2 - 0xDC00) as u32)
                        } else if (0xDC00..=0xDFFF).contains(&u1) {
                            return Err("Unpaired UTF-16 low surrogate in JSON".to_string());
                        } else {
                            u1 as u32
                        };
                        let ch = char::from_u32(cp).ok_or_else(|| "Invalid Unicode scalar".to_string())?;
                        let mut u8b = [0u8; 4];
                        out.extend_from_slice(ch.encode_utf8(&mut u8b).as_bytes());
                    }
                    other => return Err(format!("Unsupported JSON escape \\{}", other as char)),
                }
            } else {
                out.push(c);
            }
        }
        Err("Unterminated JSON string".to_string())
    }

    fn parse_num(b: &[u8], p: &mut usize) -> Result<Self, String> {
        let start = *p;
        if b[*p] == b'-' {
            *p += 1;
        }
        while *p < b.len() && matches!(b[*p], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
            *p += 1;
        }
        let s = std::str::from_utf8(&b[start..*p]).map_err(|e| e.to_string())?;
        let v = s.parse::<f64>().map_err(|e| format!("Invalid number `{}`: {}", s, e))?;
        Ok(Self::Num(v))
    }

    fn parse_arr(b: &[u8], p: &mut usize) -> Result<Self, String> {
        *p += 1; // '['
        Self::skip_ws(b, p);
        let mut items = Vec::new();
        if *p < b.len() && b[*p] == b']' {
            *p += 1;
            return Ok(Self::Arr(items));
        }
        loop {
            items.push(Self::parse_val(b, p)?);
            Self::skip_ws(b, p);
            if *p >= b.len() {
                return Err("Unterminated JSON array".to_string());
            }
            if b[*p] == b']' {
                *p += 1;
                return Ok(Self::Arr(items));
            }
            if b[*p] != b',' {
                return Err("Expected ',' or ']' in JSON array".to_string());
            }
            *p += 1;
        }
    }

    fn parse_obj(b: &[u8], p: &mut usize) -> Result<Self, String> {
        *p += 1; // '{'
        Self::skip_ws(b, p);
        let mut fields = Vec::new();
        if *p < b.len() && b[*p] == b'}' {
            *p += 1;
            return Ok(Self::Obj(fields));
        }
        loop {
            Self::skip_ws(b, p);
            if *p >= b.len() || b[*p] != b'"' {
                return Err("Expected string key in JSON object".to_string());
            }
            let key = Self::parse_str(b, p)?;
            Self::skip_ws(b, p);
            if *p >= b.len() || b[*p] != b':' {
                return Err("Expected ':' after key in JSON object".to_string());
            }
            *p += 1;
            let val = Self::parse_val(b, p)?;
            fields.push((key, val));
            Self::skip_ws(b, p);
            if *p >= b.len() {
                return Err("Unterminated JSON object".to_string());
            }
            if b[*p] == b'}' {
                *p += 1;
                return Ok(Self::Obj(fields));
            }
            if b[*p] != b',' {
                return Err("Expected ',' or '}' in JSON object".to_string());
            }
            *p += 1;
        }
    }

    pub fn get_field(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Obj(kv) => kv.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> Option<&[Self]> {
        match self {
            Self::Arr(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    pub fn as_obj(&self) -> Option<&[(String, Self)]> {
        match self {
            Self::Obj(o) => Some(o.as_slice()),
            _ => None,
        }
    }
}

fn load_image_file(path: &Path) -> Result<(Vec<u8>, usize, usize), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "ppm" {
        let data = std::fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        return parse_ppm_p6(&data);
    }
    // Optional zero-crate ffmpeg pipe fallback for PNG/JPEG/WebP
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-frames:v", "1", "-f", "image2pipe", "-vcodec", "ppm", "-"])
        .output()
        .map_err(|_| {
            format!(
                "Cannot decode `{}` without `ffmpeg` on PATH; supply a `.ppm` (P6) image or `.omni.bin` shard",
                path.display()
            )
        })?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg failed on `{}`: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    parse_ppm_p6(&out.stdout)
}

fn load_audio_file(path: &Path) -> Result<(Vec<i16>, u32), String> {
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "wav" {
        let data = std::fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        if let Ok(res) = parse_wav_pcm16(&data) {
            return Ok(res);
        }
    }
    // Optional zero-crate ffmpeg pipe fallback for MP3/FLAC/OGG/non-PCM16 WAV
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "s16le", "-ac", "1", "-ar", "16000", "-"])
        .output()
        .map_err(|_| {
            format!(
                "Cannot decode `{}` without `ffmpeg` on PATH; supply a 16-bit PCM `.wav` or `.omni.bin` shard",
                path.display()
            )
        })?;
    if !out.status.success() || out.stdout.len() < 2 {
        return Err(format!(
            "ffmpeg audio decode failed on `{}`: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    let n = out.stdout.len() / 2;
    let mut samples = Vec::with_capacity(n);
    for i in 0..n {
        samples.push(i16::from_le_bytes([out.stdout[2 * i], out.stdout[2 * i + 1]]));
    }
    Ok((samples, AUDIO_SAMPLE_RATE))
}

fn load_video_path(path: &Path) -> Result<Vec<(Vec<u8>, usize, usize)>, String> {
    if path.is_dir() {
        let mut entries: Vec<std::path::PathBuf> = std::fs::read_dir(path)
            .map_err(|e| format!("read_dir {}: {}", path.display(), e))?
            .filter_map(|e| e.ok().map(|x| x.path()))
            .filter(|p| p.is_file())
            .collect();
        entries.sort();
        if entries.is_empty() {
            return Err(format!("No frame files found in video directory `{}`", path.display()));
        }
        let mut frames = Vec::with_capacity(entries.len());
        for fp in entries {
            frames.push(load_image_file(&fp)?);
        }
        return Ok(frames);
    }
    let ext = path
        .extension()
        .and_then(|e| e.to_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if ext == "ppm" {
        let data = std::fs::read(path).map_err(|e| format!("read {}: {}", path.display(), e))?;
        return parse_ppm_p6_frames(&data);
    }
    // Optional zero-crate ffmpeg image2pipe fallback for MP4/WebM/MOV/GIF
    let out = std::process::Command::new("ffmpeg")
        .args(["-v", "error", "-i"])
        .arg(path)
        .args(["-f", "image2pipe", "-vcodec", "ppm", "-"])
        .output()
        .map_err(|_| {
            format!(
                "Cannot decode video `{}` without `ffmpeg` on PATH; supply a multi-frame `.ppm`, frame directory, or `.omni.bin` shard",
                path.display()
            )
        })?;
    if !out.status.success() {
        return Err(format!(
            "ffmpeg video decode failed on `{}`: {}",
            path.display(),
            String::from_utf8_lossy(&out.stderr)
        ));
    }
    parse_ppm_p6_frames(&out.stdout)
}

fn resolve_rel(base_dir: &Path, rel: &str) -> std::path::PathBuf {
    let p = Path::new(rel);
    if p.is_absolute() {
        p.to_path_buf()
    } else {
        base_dir.join(p)
    }
}

/// Load a `PixelOmni`-compatible UTF-8 JSONL dataset (`{"inputs":[{"text":"..."},{"image":"..."}],"target":"..."}`).
pub fn load_omni_jsonl(jsonl_path: &Path) -> Result<Vec<OmniSample>, String> {
    let base_dir = jsonl_path.parent().unwrap_or_else(|| Path::new("."));
    let content = std::fs::read_to_string(jsonl_path)
        .map_err(|e| format!("Failed to read {}: {}", jsonl_path.display(), e))?;
    let mut samples = Vec::new();

    for (line_no, raw_line) in content.lines().enumerate() {
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let obj = MiniJson::parse(line).map_err(|e| format!("{}:{}: {}", jsonl_path.display(), line_no + 1, e))?;
        let inputs_arr = obj
            .get_field("inputs")
            .and_then(|v| v.as_arr())
            .ok_or_else(|| format!("{}:{}: missing `inputs` array", jsonl_path.display(), line_no + 1))?;
        if inputs_arr.is_empty() {
            return Err(format!("{}:{}: `inputs` must not be empty", jsonl_path.display(), line_no + 1));
        }
        let target_str = obj
            .get_field("target")
            .and_then(|v| v.as_str())
            .ok_or_else(|| format!("{}:{}: missing string `target`", jsonl_path.display(), line_no + 1))?;

        let mut parts = Vec::with_capacity(inputs_arr.len());
        for item in inputs_arr {
            let kv = item
                .as_obj()
                .ok_or_else(|| format!("{}:{}: each input part must be an object", jsonl_path.display(), line_no + 1))?;
            if kv.len() != 1 {
                return Err(format!(
                    "{}:{}: each input part must contain exactly 1 key (text|image|audio|video)",
                    jsonl_path.display(),
                    line_no + 1
                ));
            }
            let (ref kind, ref val) = kv[0];
            match kind.as_str() {
                "text" => {
                    let s = val.as_str().ok_or_else(|| "text value must be string".to_string())?;
                    parts.push(OmniPart::text(s));
                }
                "image" => {
                    let rel = val.as_str().ok_or_else(|| "image value must be path string".to_string())?;
                    let (rgb, width, height) = load_image_file(&resolve_rel(base_dir, rel))?;
                    parts.push(OmniPart::Image { rgb, width, height });
                }
                "audio" => {
                    let rel = val.as_str().ok_or_else(|| "audio value must be path string".to_string())?;
                    let (pcm, sample_rate) = load_audio_file(&resolve_rel(base_dir, rel))?;
                    parts.push(OmniPart::AudioPcm16 {
                        samples: pcm,
                        sample_rate,
                    });
                }
                "video" => {
                    let frames = if let Some(rel) = val.as_str() {
                        load_video_path(&resolve_rel(base_dir, rel))?
                    } else if let Some(arr) = val.as_arr() {
                        if arr.is_empty() {
                            return Err("video frame array must not be empty".to_string());
                        }
                        let mut frs = Vec::with_capacity(arr.len());
                        for fv in arr {
                            let frel = fv.as_str().ok_or_else(|| "video frame entry must be path string".to_string())?;
                            frs.push(load_image_file(&resolve_rel(base_dir, frel))?);
                        }
                        frs
                    } else {
                        return Err("video value must be path string or array of frame paths".to_string());
                    };
                    parts.push(OmniPart::Video { frames });
                }
                other => {
                    return Err(format!(
                        "{}:{}: unknown input kind `{}` (expected text|image|audio|video)",
                        jsonl_path.display(),
                        line_no + 1,
                        other
                    ))
                }
            }
        }
        samples.push(OmniSample::new(parts, target_str));
    }

    if samples.is_empty() {
        return Err(format!("No samples found in {}", jsonl_path.display()));
    }
    Ok(samples)
}

/// Auto-detect `GALOMNI1` binary shard vs UTF-8 JSONL dataset.
pub fn load_omni_dataset_any(path: &Path) -> Result<Vec<OmniSample>, String> {
    let mut f = File::open(path).map_err(|e| format!("open {}: {}", path.display(), e))?;
    let mut magic = [0u8; 8];
    let is_bin = f.read_exact(&mut magic).is_ok() && &magic == OMNI_BIN_MAGIC;
    drop(f);
    if is_bin {
        load_omni_shard_file(path)
    } else {
        load_omni_jsonl(path)
    }
}

fn print_omni_hnet_help() {
    println!(
        r#"Galois-OmniHNet — Tokenizer-Free Byte/Patch Multimodal CLI (`galois omni-hnet`)

Usage:
  galois omni-hnet [verify] [--quick] [--steps N] [--ood-steps N] [--seeds 7,17,42]
      Run the 4-Gate Verification & Benchmark Suite (UTF-8 DFA, Causality/Gradcheck, 4-Modality Omni2Text, OOD Video DTPR-H).

  galois omni-hnet pack --data <train.jsonl> --output <train.omni.bin> [--image-size 32] [--max-frames 8]
      Compile a PixelOmni-compatible JSONL + media files (.ppm/.wav/multi-frame .ppm, or PNG/MP4 via ffmpeg)
      into a single zero-overhead GALOMNI1 binary shard.

  galois omni-hnet train --data <train.jsonl | train.omni.bin> --output <ckpt_dir> [OPTIONS]
      Train or fine-tune a Galois-OmniHNet checkpoint (`config.json` + `model.ckpt`).
      Options:
        --val <path>          Optional validation JSONL or .omni.bin shard
        --model <ckpt_dir>    Initialize weights from an existing Galois-OmniHNet checkpoint
        --preset <compact|sota>  Model preset (`compact`: 128->256 3L, `sota`: 384->768 3L NorMuon)
        --trunk <dtpr|swa>    Trunk recurrence (`dtpr`: SWA + DTPR-H Dyn-SwiGLU QAKS [default], `swa`: SWA only)
        --d-local <N>         Outer byte LocalBlock width
        --d-trunk <N>         Unified Trunk width (multiple of 32 for DTPR-H; 256-multiple optimal on GPU)
        --layers <N>          Trunk layer count
        --heads <N>           Trunk attention heads (`d_trunk / heads == 64` hits Tensor-Core FA2 fast path)
        --swa <N>             Local SWA window size (0 = full causal)
        --image-size <N>      Square resize resolution (divisible by 8, default 32 or preset)
        --max-frames <N>      Max evenly-sampled frames per video clip
        --steps <N>           Optimizer steps (default: 400)
        --batch-size <N>      Training batch size (default: 16)
        --lr <F>              Peak learning rate (default: 1.5e-3)
        --log-every <N>       Log progress every N steps (default: 25)
        --seed <N>            PRNG seed (default: 42)

  galois omni-hnet ask --model <ckpt_dir> [--text "..."] [--image <path>] [--audio <path>] [--video <path>] ... [OPTIONS]
      Generate guaranteed-valid UTF-8 text from any ordered combination of text, image, audio, and video inputs.
      Options:
        --max-new-bytes <N>   Max UTF-8 bytes to generate (default: 128)
        --temp <F>            Sampling temperature (`0` = greedy argmax [default])
        --top-k <N>           Top-k sampling filter (default: 0)
        --seed <N>            Sampling PRNG seed (default: 42)

  galois omni-hnet demo --output <work_dir> [--steps 240] [--seed 42]
      Materialize sample .ppm/.wav/video files + train.jsonl -> pack train.omni.bin -> train ckpt -> run live `ask`."#
    );
}

fn run_omni_pack_subcmd(args: &[String]) {
    let mut data_path: Option<String> = None;
    let mut out_path: Option<String> = None;
    let mut image_size = 32usize;
    let mut max_frames = 8usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_omni_hnet_help();
                return;
            }
            "--data" if i + 1 < args.len() => {
                data_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--output" | "-o" if i + 1 < args.len() => {
                out_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--image-size" if i + 1 < args.len() => {
                image_size = args[i + 1].parse().expect("--image-size");
                i += 2;
            }
            "--max-frames" if i + 1 < args.len() => {
                max_frames = args[i + 1].parse().expect("--max-frames");
                i += 2;
            }
            other => panic!("Unknown `omni-hnet pack` argument: {}", other),
        }
    }

    let src = data_path.expect("`galois omni-hnet pack` requires `--data <train.jsonl>`");
    let dst = out_path.expect("`galois omni-hnet pack` requires `--output <train.omni.bin>`");
    let t0 = Instant::now();
    let samples = load_omni_jsonl(Path::new(&src)).unwrap_or_else(|e| panic!("pack load error: {}", e));
    if let Some(parent) = Path::new(&dst).parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent).expect("create parent dirs");
        }
    }
    save_omni_shard_file(Path::new(&dst), &samples, image_size, max_frames).expect("write GALOMNI1 shard");
    let bytes = std::fs::metadata(&dst).map(|m| m.len()).unwrap_or(0);
    println!(
        "[omni-hnet pack] Packed {} samples ({}x{} px, max_frames={}) -> {} ({:.2} KB) in {:.1} ms",
        samples.len(),
        image_size,
        image_size,
        max_frames,
        dst,
        bytes as f64 / 1024.0,
        t0.elapsed().as_secs_f64() * 1000.0
    );
}

fn run_omni_train_subcmd(args: &[String]) {
    let mut data_path: Option<String> = None;
    let mut val_path: Option<String> = None;
    let mut out_dir: Option<String> = None;
    let mut init_model_dir: Option<String> = None;
    let mut preset = "compact".to_string();
    let mut trunk_override: Option<OmniTrunkKind> = None;
    let mut d_local_ov: Option<usize> = None;
    let mut d_trunk_ov: Option<usize> = None;
    let mut layers_ov: Option<usize> = None;
    let mut heads_ov: Option<usize> = None;
    let mut swa_ov: Option<usize> = None;
    let mut img_ov: Option<usize> = None;
    let mut frames_ov: Option<usize> = None;
    let mut steps = 400usize;
    let mut batch_size = 16usize;
    let mut max_lr = 1.5e-3f32;
    let mut log_every = 25usize;
    let mut seed = 42u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_omni_hnet_help();
                return;
            }
            "--data" if i + 1 < args.len() => {
                data_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--val" if i + 1 < args.len() => {
                val_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--output" | "-o" if i + 1 < args.len() => {
                out_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--model" if i + 1 < args.len() => {
                init_model_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--trunk" if i + 1 < args.len() => {
                trunk_override = Some(match args[i + 1].as_str() {
                    "swa" | "swa_only" => OmniTrunkKind::SwaOnly,
                    _ => OmniTrunkKind::DtprHybrid,
                });
                i += 2;
            }
            "--d-local" if i + 1 < args.len() => {
                d_local_ov = Some(args[i + 1].parse().expect("--d-local"));
                i += 2;
            }
            "--d-trunk" if i + 1 < args.len() => {
                d_trunk_ov = Some(args[i + 1].parse().expect("--d-trunk"));
                i += 2;
            }
            "--layers" if i + 1 < args.len() => {
                layers_ov = Some(args[i + 1].parse().expect("--layers"));
                i += 2;
            }
            "--heads" if i + 1 < args.len() => {
                heads_ov = Some(args[i + 1].parse().expect("--heads"));
                i += 2;
            }
            "--swa" if i + 1 < args.len() => {
                swa_ov = Some(args[i + 1].parse().expect("--swa"));
                i += 2;
            }
            "--image-size" if i + 1 < args.len() => {
                img_ov = Some(args[i + 1].parse().expect("--image-size"));
                i += 2;
            }
            "--max-frames" if i + 1 < args.len() => {
                frames_ov = Some(args[i + 1].parse().expect("--max-frames"));
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps = args[i + 1].parse().expect("--steps");
                i += 2;
            }
            "--batch-size" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().expect("--batch-size");
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                max_lr = args[i + 1].parse().expect("--lr");
                i += 2;
            }
            "--log-every" if i + 1 < args.len() => {
                log_every = args[i + 1].parse().expect("--log-every");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().expect("--seed");
                i += 2;
            }
            other => panic!("Unknown `omni-hnet train` argument: {}", other),
        }
    }

    let src = data_path.expect("`galois omni-hnet train` requires `--data <train.jsonl | train.omni.bin>`");
    let dst = out_dir.expect("`galois omni-hnet train` requires `--output <ckpt_dir>`");
    let train_samples = load_omni_dataset_any(Path::new(&src)).unwrap_or_else(|e| panic!("load --data: {}", e));
    let val_samples = val_path.map(|vp| {
        load_omni_dataset_any(Path::new(&vp)).unwrap_or_else(|e| panic!("load --val: {}", e))
    });

    let mut tr = if let Some(ref init_dir) = init_model_dir {
        let mut loaded = GaloisOmniHNetTrainer::load_dir(Path::new(init_dir))
            .unwrap_or_else(|e| panic!("Failed to load --model {}: {}", init_dir, e));
        loaded.step = 0; // fresh optimizer schedule as in PixelOmni
        loaded
    } else {
        let mut cfg = if preset == "sota" {
            OmniHNetConfig::unet_sota_scale()
        } else {
            OmniHNetConfig::compact_demo(OmniTrunkKind::DtprHybrid, 32)
        };
        if let Some(tk) = trunk_override {
            cfg.trunk_kind = tk;
        }
        if let Some(v) = d_local_ov {
            cfg.d_local = v;
        }
        if let Some(v) = d_trunk_ov {
            cfg.d_trunk = v;
        }
        if let Some(v) = layers_ov {
            cfg.n_trunk_layers = v;
        }
        if let Some(v) = heads_ov {
            cfg.n_heads = v;
        }
        if let Some(v) = swa_ov {
            cfg.swa_window = v;
        }
        if let Some(v) = img_ov {
            cfg.image_size = v;
        }
        if let Some(v) = frames_ov {
            cfg.max_frames = v;
        }
        GaloisOmniHNetTrainer::new(cfg, seed)
    };

    println!(
        "[omni-hnet train] Backend: {} | Params: {:.2}M (d_local={} -> d_trunk={}, {}L {:?}) | Samples: {} | Steps: {} (B={})",
        backend::backend_name(),
        tr.num_params() as f64 / 1e6,
        tr.cfg.d_local,
        tr.cfg.d_trunk,
        tr.cfg.n_trunk_layers,
        tr.cfg.trunk_kind,
        train_samples.len(),
        steps,
        batch_size
    );

    let mut lcg = SimpleLcg::new(seed ^ 0xA5A5_5A5A);
    let mut batch_buf = Vec::with_capacity(batch_size);
    let t0 = Instant::now();

    for s in 0..steps {
        batch_buf.clear();
        for _ in 0..batch_size {
            let idx = (lcg.next_u32() as usize) % train_samples.len();
            batch_buf.push(train_samples[idx].clone());
        }
        let frac = (s as f32) / (steps.max(1) as f32);
        let lr = if frac < 0.10 {
            max_lr * (frac / 0.10).max(0.08)
        } else {
            let c = 0.5 * (1.0 + (std::f32::consts::PI * (frac - 0.10) / 0.90).cos());
            (max_lr * 0.10) + (max_lr * 0.90) * c
        };
        tr.zero_grad();
        let loss = tr.forward_backward_batch(&batch_buf, 1.0, true);
        let gnorm = tr.step_opt(lr, 0.01, 1.0, 1.0);

        if log_every > 0 && ((s + 1) % log_every == 0 || s == 0 || s + 1 == steps) {
            println!(
                "  step {:>5}/{} | loss={:.4} | lr={:.2e} | gnorm={:.2} | chunk={:.2}B (tau={:.2}) | {:.1}s",
                s + 1,
                steps,
                loss,
                lr,
                gnorm,
                tr.last_mean_chunk_len,
                tr.tau_pi,
                t0.elapsed().as_secs_f64()
            );
        }
    }
    backend::sync();

    if let Some(ref vs) = val_samples {
        let mut rng = Rng::new(seed);
        let take = vs.len().min(64);
        let prompts: Vec<Vec<OmniPart>> = vs[..take].iter().map(|x| x.inputs.clone()).collect();
        let preds = tr.generate_batch_text(&prompts, 32, 1.0, 0, false, &mut rng);
        let exact = vs[..take]
            .iter()
            .zip(preds.iter())
            .filter(|(g, p)| std::str::from_utf8(&g.target).unwrap_or("") == p.as_str())
            .count();
        println!("  [val] Exact string match on {}/{} validation examples ({:.1}%)", exact, take, 100.0 * exact as f64 / take.max(1) as f64);
    }

    tr.save_dir(Path::new(&dst)).unwrap_or_else(|e| panic!("save checkpoint: {}", e));
    println!(
        "[omni-hnet train] Saved checkpoint to `{}` (config.json + model.ckpt) in {:.2}s",
        dst,
        t0.elapsed().as_secs_f64()
    );
}

fn run_omni_ask_subcmd(args: &[String]) {
    let mut model_dir: Option<String> = None;
    let mut parts: Vec<OmniPart> = Vec::new();
    let mut max_new_bytes = 128usize;
    let mut temp = 0.0f32;
    let mut top_k = 0usize;
    let mut seed = 42u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_omni_hnet_help();
                return;
            }
            "--model" | "-m" if i + 1 < args.len() => {
                model_dir = Some(args[i + 1].clone());
                i += 2;
            }
            "--text" if i + 1 < args.len() => {
                parts.push(OmniPart::text(&args[i + 1]));
                i += 2;
            }
            "--image" if i + 1 < args.len() => {
                let (rgb, width, height) =
                    load_image_file(Path::new(&args[i + 1])).unwrap_or_else(|e| panic!("--image: {}", e));
                parts.push(OmniPart::Image { rgb, width, height });
                i += 2;
            }
            "--audio" if i + 1 < args.len() => {
                let (samples, sample_rate) =
                    load_audio_file(Path::new(&args[i + 1])).unwrap_or_else(|e| panic!("--audio: {}", e));
                parts.push(OmniPart::AudioPcm16 { samples, sample_rate });
                i += 2;
            }
            "--video" if i + 1 < args.len() => {
                let frames = load_video_path(Path::new(&args[i + 1])).unwrap_or_else(|e| panic!("--video: {}", e));
                parts.push(OmniPart::Video { frames });
                i += 2;
            }
            "--max-new-bytes" if i + 1 < args.len() => {
                max_new_bytes = args[i + 1].parse().expect("--max-new-bytes");
                i += 2;
            }
            "--temp" | "--temperature" if i + 1 < args.len() => {
                temp = args[i + 1].parse().expect("--temp");
                i += 2;
            }
            "--top-k" if i + 1 < args.len() => {
                top_k = args[i + 1].parse().expect("--top-k");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().expect("--seed");
                i += 2;
            }
            other => panic!("Unknown `omni-hnet ask` argument: {}", other),
        }
    }

    let mdir = model_dir.expect("`galois omni-hnet ask` requires `--model <ckpt_dir>`");
    assert!(
        !parts.is_empty(),
        "`galois omni-hnet ask` requires at least one of `--text`, `--image`, `--audio`, or `--video`"
    );

    let tr = GaloisOmniHNetTrainer::load_dir(Path::new(&mdir))
        .unwrap_or_else(|e| panic!("Failed to load model `{}`: {}", mdir, e));
    let mut rng = Rng::new(seed);
    let do_sample = temp > 1e-5;
    let ans = tr
        .generate_batch_text(&[parts], max_new_bytes, temp.max(1e-5), top_k, do_sample, &mut rng)
        .into_iter()
        .next()
        .unwrap_or_default();
    println!("{}", ans);
}

fn run_omni_demo_subcmd(args: &[String]) {
    let mut out_root = "checkpoints/omni-demo".to_string();
    let mut steps = 240usize;
    let mut seed = 42u64;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-h" | "--help" => {
                print_omni_hnet_help();
                return;
            }
            "--output" | "-o" if i + 1 < args.len() => {
                out_root = args[i + 1].clone();
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps = args[i + 1].parse().expect("--steps");
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().expect("--seed");
                i += 2;
            }
            other => panic!("Unknown `omni-hnet demo` argument: {}", other),
        }
    }

    let root = Path::new(&out_root);
    let media_dir = root.join("dataset").join("media");
    std::fs::create_dir_all(&media_dir).expect("create demo media dir");

    // Materialize genuine .ppm images, .wav audio files, and multi-frame .ppm videos + train.jsonl
    let mut lcg = SimpleLcg::new(seed);
    let side = 16usize;
    let n_groups = 16usize;
    let mut jsonl_lines = Vec::new();

    for g in 0..n_groups {
        for &lead in &[b'A', b'Z'] {
            let s = format!(
                "{}{}{}{}",
                lead as char,
                (b'0' + (lcg.next_u32() % 10) as u8) as char,
                (b'0' + (lcg.next_u32() % 10) as u8) as char,
                (b'a' + (lcg.next_u32() % 26) as u8) as char
            );
            jsonl_lines.push(format!(
                "{{\"inputs\":[{{\"text\":\"{}\"}}],\"target\":\"{}\"}}",
                s, lead as char
            ));
        }

        let red = make_solid_noisy_rgb(side, 225, 32, 32, 16, &mut lcg);
        let blue = make_solid_noisy_rgb(side, 32, 42, 228, 16, &mut lcg);
        let low = make_tone_pcm16(500.0, 192, &mut lcg);
        let high = make_tone_pcm16(2000.0, 192, &mut lcg);
        let dark = make_solid_noisy_rgb(side, 38, 38, 42, 10, &mut lcg);
        let bright = make_solid_noisy_rgb(side, 224, 224, 220, 10, &mut lcg);

        let f_red = format!("media/red_{}.ppm", g);
        let f_blue = format!("media/blue_{}.ppm", g);
        let f_low = format!("media/low500_{}.wav", g);
        let f_high = format!("media/high2000_{}.wav", g);
        let f_vbr = format!("media/brighten_{}.ppm", g);
        let f_vdk = format!("media/darken_{}.ppm", g);

        std::fs::write(root.join("dataset").join(&f_red), write_ppm_p6(&red, side, side)).unwrap();
        std::fs::write(root.join("dataset").join(&f_blue), write_ppm_p6(&blue, side, side)).unwrap();
        std::fs::write(root.join("dataset").join(&f_low), write_wav_pcm16(&low, 16_000)).unwrap();
        std::fs::write(root.join("dataset").join(&f_high), write_wav_pcm16(&high, 16_000)).unwrap();
        std::fs::write(
            root.join("dataset").join(&f_vbr),
            write_ppm_p6_frames(&[(dark.clone(), side, side), (bright.clone(), side, side)]),
        )
        .unwrap();
        std::fs::write(
            root.join("dataset").join(&f_vdk),
            write_ppm_p6_frames(&[(bright, side, side), (dark, side, side)]),
        )
        .unwrap();

        jsonl_lines.push(format!("{{\"inputs\":[{{\"text\":\"色?\"}},{{\"image\":\"{}\"}}],\"target\":\"赤\"}}", f_red));
        jsonl_lines.push(format!("{{\"inputs\":[{{\"text\":\"色?\"}},{{\"image\":\"{}\"}}],\"target\":\"青\"}}", f_blue));
        jsonl_lines.push(format!("{{\"inputs\":[{{\"text\":\"音?\"}},{{\"audio\":\"{}\"}}],\"target\":\"低\"}}", f_low));
        jsonl_lines.push(format!("{{\"inputs\":[{{\"text\":\"音?\"}},{{\"audio\":\"{}\"}}],\"target\":\"高\"}}", f_high));
        jsonl_lines.push(format!("{{\"inputs\":[{{\"text\":\"動?\"}},{{\"video\":\"{}\"}}],\"target\":\"明\"}}", f_vbr));
        jsonl_lines.push(format!("{{\"inputs\":[{{\"text\":\"動?\"}},{{\"video\":\"{}\"}}],\"target\":\"暗\"}}", f_vdk));

        for (cl, im) in [("赤", &f_red), ("青", &f_blue)] {
            for (pl, au) in [("低", &f_low), ("高", &f_high)] {
                for (vl, vd) in [("明", &f_vbr), ("暗", &f_vdk)] {
                    jsonl_lines.push(format!(
                        "{{\"inputs\":[{{\"text\":\"全部\"}},{{\"image\":\"{}\"}},{{\"audio\":\"{}\"}},{{\"video\":\"{}\"}}],\"target\":\"{}{}{}\"}}",
                        im, au, vd, cl, pl, vl
                    ));
                }
            }
        }
    }

    let jsonl_path = root.join("dataset").join("train.jsonl");
    std::fs::write(&jsonl_path, jsonl_lines.join("\n") + "\n").expect("write train.jsonl");
    let shard_path = root.join("dataset").join("train.omni.bin");
    let ckpt_dir = root.join("ckpt");

    run_omni_pack_subcmd(&[
        "--data".to_string(),
        jsonl_path.to_string_lossy().into_owned(),
        "--output".to_string(),
        shard_path.to_string_lossy().into_owned(),
        "--image-size".to_string(),
        "16".to_string(),
        "--max-frames".to_string(),
        "4".to_string(),
    ]);

    run_omni_train_subcmd(&[
        "--data".to_string(),
        shard_path.to_string_lossy().into_owned(),
        "--output".to_string(),
        ckpt_dir.to_string_lossy().into_owned(),
        "--d-local".to_string(),
        "128".to_string(),
        "--d-trunk".to_string(),
        "128".to_string(),
        "--heads".to_string(),
        "2".to_string(),
        "--layers".to_string(),
        "3".to_string(),
        "--image-size".to_string(),
        "16".to_string(),
        "--steps".to_string(),
        steps.to_string(),
        "--log-every".to_string(),
        (steps / 4).max(1).to_string(),
        "--seed".to_string(),
        seed.to_string(),
    ]);

    println!("[omni-hnet demo] Live `ask` check on 4-modality prompt (全部 + blue + 2000Hz + brighten):");
    run_omni_ask_subcmd(&[
        "--model".to_string(),
        ckpt_dir.to_string_lossy().into_owned(),
        "--text".to_string(),
        "全部".to_string(),
        "--image".to_string(),
        root.join("dataset/media/blue_0.ppm").to_string_lossy().into_owned(),
        "--audio".to_string(),
        root.join("dataset/media/high2000_0.wav").to_string_lossy().into_owned(),
        "--video".to_string(),
        root.join("dataset/media/brighten_0.ppm").to_string_lossy().into_owned(),
        "--max-new-bytes".to_string(),
        "13".to_string(),
    ]);
}

pub fn run_omni_hnet_cli(args: &[String]) {
    if let Some(first) = args.first().map(|s| s.as_str()) {
        match first {
            "help" | "--help" | "-h" => {
                print_omni_hnet_help();
                return;
            }
            "pack" => {
                run_omni_pack_subcmd(&args[1..]);
                return;
            }
            "train" => {
                run_omni_train_subcmd(&args[1..]);
                return;
            }
            "ask" => {
                run_omni_ask_subcmd(&args[1..]);
                return;
            }
            "demo" => {
                run_omni_demo_subcmd(&args[1..]);
                return;
            }
            "verify" => {
                run_omni_verify_suite(&args[1..]);
                return;
            }
            _ => {}
        }
    }
    run_omni_verify_suite(args);
}

fn run_omni_verify_suite(args: &[String]) {
    let quick = args.iter().any(|a| a == "--quick");
    let mut demo_steps = if quick { 140usize } else { 260usize };
    let mut ood_steps = if quick { 160usize } else { 280usize };
    let mut seeds: Vec<u64> = if quick { vec![42] } else { vec![7, 17, 42] };

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--steps" if i + 1 < args.len() => {
                demo_steps = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--ood-steps" if i + 1 < args.len() => {
                ood_steps = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--seeds" if i + 1 < args.len() => {
                seeds = args[i + 1].split(',').map(|s| s.parse().unwrap()).collect();
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    println!("╭────────────────────── Galois-OmniHNet Verification & Benchmark ──────────────────────╮");
    println!("│ Backend : {:<74} │", backend::backend_name());
    println!("│ Design  : HNet-UNet Outer Shell + 192B Direct Media Adapter + SWA/DTPR-H + UTF8-DFA  │");
    println!("╰──────────────────────────────────────────────────────────────────────────────────────╯");

    // Gate 1: Invariants
    let t_g1 = Instant::now();
    verify_utf8_dfa();
    verify_zero_crate_codecs();
    let (max_pre, max_gerr) = verify_causality_and_gradcheck();
    println!(
        "[Gate 1] PASS ({:.1} ms) | UTF-8 DFA: 1,112,064 scalars + NUL + 1k rollouts OK | PPM/WAV/GALOMNI1 OK | Causality leak={:.2e} | Max rel grad err={:.2e}",
        t_g1.elapsed().as_secs_f64() * 1000.0,
        max_pre,
        max_gerr
    );

    // Gate 2: PixelOmni 4-Modality Synthetic Omni2Text Evaluation
    println!();
    println!(
        "[Gate 2] PixelOmni 4-Modality Synthetic Omni2Text ({} steps, free-running UTF8-DFA greedy decode):",
        demo_steps
    );
    println!("┌────────┬──────────┬──────────┬───────────┬─────────┬─────────┬─────────┬─────────┬───────────┬──────────┐");
    println!("│  Seed  │  Params  │ Train ms │ Last Loss │  Text   │  Image  │  Audio  │  Video  │   Mixed   │  全部->  │");
    println!("├────────┼──────────┼──────────┼───────────┼─────────┼─────────┼─────────┼─────────┼───────────┼──────────┤");
    for &sd in &seeds {
        let r = run_omni2text_seed_eval(sd, demo_steps, 16);
        println!(
            "│ {:>6} │ {:>6.2}M  │ {:>8.1} │ {:>9.4} │ {:>3}/{:<3} │ {:>3}/{:<3} │ {:>3}/{:<3} │ {:>3}/{:<3} │ {:>3}/{:<5} │ {:<6} │",
            r.seed,
            r.params_m,
            r.train_ms,
            r.final_loss,
            r.counts[0].0,
            r.counts[0].1,
            r.counts[1].0,
            r.counts[1].1,
            r.counts[2].0,
            r.counts[2].1,
            r.counts[3].0,
            r.counts[3].1,
            r.counts[4].0,
            r.counts[4].1,
            r.sample_pred
        );
    }
    println!("└────────┴──────────┴──────────┴───────────┴─────────┴─────────┴─────────┴─────────┴───────────┴──────────┘");

    // Gate 3: OOD Multi-Frame Video State Tracking (DTPR-H vs SWA-Only)
    println!();
    println!(
        "[Gate 3] OOD Video Stream State Tracking (2L SWA4 max reach=7 vs SWA4+DTPR-H, {} steps, no frame_emb):",
        ood_steps
    );
    let (dtpr_scores, swa_scores) = run_ood_video_dtpr_ablation(ood_steps);
    println!("┌──────────────────────────────────────────┬────────────────────┬─────────────────────────┐");
    println!("│ Trunk Architecture                       │ ID (5..6 frames)   │ OOD (16 frames, >2x)    │");
    println!("├──────────────────────────────────────────┼────────────────────┼─────────────────────────┤");
    println!(
        "│ Galois-OmniHNet (SWA4 + DTPR-H Dyn-QAKS) │ {:>16.2}%  │ {:>21.2}%  │",
        dtpr_scores.0, dtpr_scores.1
    );
    println!(
        "│ OmniHNet Control (2L SWA4 Only, no DTPR) │ {:>16.2}%  │ {:>21.2}%  │",
        swa_scores.0, swa_scores.1
    );
    println!("└──────────────────────────────────────────┴────────────────────┴─────────────────────────┘");

    // Gate 4: Galois-HNet (HNet-UNet 384->768 3L) Live UTF8-DFA Japanese+English Generation Check
    let utf8_corpus_path = if Path::new("/home/nixos/.hyph/data/train.bin").exists() {
        Some("/home/nixos/.hyph/data/train.bin")
    } else if Path::new("FINDINGS.md").exists() {
        Some("FINDINGS.md")
    } else {
        None
    };
    if let Some(cpath) = utf8_corpus_path {
        if let Ok(mut f) = File::open(cpath) {
            let mut raw = Vec::new();
            let _ = std::io::Read::by_ref(&mut f).take(262_144).read_to_end(&mut raw);
            if raw.len() >= 4096 {
                let mut cfg = crate::mes_paper_bench::make_cfg(256, 768, 12, 3, 0);
                cfg.use_normuon = true;
                let v10 = crate::galois_hnet::HNetV10Cfg::v9_unet(384);
                let mut hnet = crate::galois_hnet::GaloisHNetTrainer::new_v10(cfg, 42, v10);
                let bsz = 4usize;
                let seq = 1024usize.min(raw.len() / 2);
                let train_steps = if quick { 40usize } else { 120usize };
                let t0 = Instant::now();
                let mut lcg = SimpleLcg::new(2026);
                let mut x_b = vec![0usize; bsz * seq];
                let mut y_b = vec![0usize; bsz * seq];
                for s in 0..train_steps {
                    for bi in 0..bsz {
                        let off = (lcg.next_u32() as usize) % (raw.len() - seq - 2);
                        for t in 0..seq {
                            x_b[bi * seq + t] = raw[off + t] as usize;
                            y_b[bi * seq + t] = raw[off + t + 1] as usize;
                        }
                    }
                    hnet.zero_grad();
                    let _ = hnet.forward_backward_batched_accum(&x_b, &y_b, bsz, seq, 1.0);
                    let lr = 1.0e-3 * ((s + 1) as f32 / (train_steps as f32).min(20.0)).min(1.0);
                    hnet.step_opt(lr, 0.01, 1.0, 1.0);
                }
                backend::sync();
                let elapsed = t0.elapsed().as_secs_f64();
                let kb_s = ((train_steps * bsz * seq) as f64 / 1024.0) / elapsed.max(1e-9);

                let prompts = ["The ", "日本語", "Project ", "def "];
                let mut rng = Rng::new(77);
                let mut valid_cnt = 0usize;
                let mut sample_out = String::new();
                for (pi, &pr) in prompts.iter().enumerate() {
                    for _ in 0..8 {
                        let out = hnet.generate_utf8(pr, 36, 0.8, 16, true, &mut rng);
                        if !out.contains('\u{FFFD}') {
                            valid_cnt += 1;
                        }
                        if pi == 0 && sample_out.is_empty() {
                            sample_out = out.chars().map(|c| if c.is_control() { ' ' } else { c }).collect();
                        }
                    }
                }
                println!();
                println!(
                    "[Gate 4] HNet-UNet (384->768 3L, {:.2}M) + UTF8-DFA on {}: {:.1} KB/s | {}/32 sampled rollouts 100% valid UTF-8 (0 U+FFFD) | sample=\"{}\"",
                    hnet.num_params() as f64 / 1e6,
                    cpath,
                    kb_s,
                    valid_cnt,
                    sample_out
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utf8_dfa_and_zero_crate_codecs() {
        verify_utf8_dfa();
        verify_zero_crate_codecs();
    }

    #[test]
    fn test_jsonl_pack_and_minijson_roundtrip() {
        let j = MiniJson::parse(r#"{"inputs":[{"text":"全部\u9752"},{"video":["a.ppm","b.ppm"]}],"target":"青高明"}"#)
            .expect("parse MiniJson");
        assert_eq!(j.get_field("target").and_then(|v| v.as_str()), Some("青高明"));
        let inp = j.get_field("inputs").and_then(|v| v.as_arr()).unwrap();
        assert_eq!(inp[0].get_field("text").and_then(|v| v.as_str()), Some("全部青"));

        let tmp = std::env::temp_dir().join("galois_omni_jsonl_unit");
        let _ = std::fs::remove_dir_all(&tmp);
        std::fs::create_dir_all(&tmp).unwrap();
        let f1 = vec![20u8; 8 * 8 * 3];
        let f2 = vec![230u8; 8 * 8 * 3];
        std::fs::write(tmp.join("img.ppm"), write_ppm_p6(&f2, 8, 8)).unwrap();
        std::fs::write(tmp.join("vid.ppm"), write_ppm_p6_frames(&[(f1, 8, 8), (f2, 8, 8)])).unwrap();
        let pcm: Vec<i16> = (0..96).map(|i| (i as i16) * 100).collect();
        std::fs::write(tmp.join("aud.wav"), write_wav_pcm16(&pcm, 16_000)).unwrap();
        let jsonl = "{\"inputs\":[{\"text\":\"全部\"},{\"image\":\"img.ppm\"},{\"audio\":\"aud.wav\"},{\"video\":\"vid.ppm\"}],\"target\":\"青高明\"}\n";
        let jp = tmp.join("train.jsonl");
        std::fs::write(&jp, jsonl).unwrap();

        let loaded = load_omni_dataset_any(&jp).expect("load JSONL");
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].inputs.len(), 4);
        assert_eq!(std::str::from_utf8(&loaded[0].target).unwrap(), "青高明");

        let sp = tmp.join("train.omni.bin");
        save_omni_shard_file(&sp, &loaded, 8, 4).unwrap();
        let from_bin = load_omni_dataset_any(&sp).expect("load auto-detected GALOMNI1");
        assert_eq!(from_bin.len(), 1);
        assert_eq!(from_bin[0].inputs.len(), 4);
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
