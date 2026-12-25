//! Entry Stage: 2-Stage Hierarchical ICENet (`ICE 1: Byte -> Word` -> `ICE 2: Word -> Phrase`).
//! Compresses raw UTF-8 bytes (`<unk>`-free) by ~12..16x (`~1/3.5` Trunk firing vs single-stage word ICENet),
//! supporting packed multi-sequence GPU batching with 0.0% cross-sequence boundary leakage.

use std::time::Instant;

use crate::backend::{self, Buf, Rng};

use super::spec::Galois04Config;
use super::types::{
    i32_slice_to_buf, load_open_utf8_sample, GateReport, IceHierarchyTape, ParamGradRef, ParamKind,
    PhraseSpan, WordSpan,
};

const WY_CHUNK_W: usize = 32;

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn g04_ice_seg_conv5_fwd_f32(
        x: *const f32,
        w: *const f32,
        scale: *const f32,
        byte_seq_ids_dev: *const i32,
        out: *mut f32,
        total_bytes: i32,
        dim: i32,
    );
    fn g04_ice_seg_conv5_bwd_f32(
        x: *const f32,
        w: *const f32,
        scale: *const f32,
        dy: *const f32,
        seq_byte_offs_dev: *const i32,
        dx: *mut f32,
        dw_accum: *mut f32,
        dscale_accum: *mut f32,
        n_seqs: i32,
        dim: i32,
    );
    fn g04_ice_segment_pool_fwd_f32(
        src: *const f32,
        starts_host: *const i32,
        lens_host: *const i32,
        dst: *mut f32,
        n_segs: i32,
        dim: i32,
    );
    fn g04_ice_segment_pool_bwd_f32(
        d_dst: *const f32,
        starts_host: *const i32,
        lens_host: *const i32,
        d_src_accum: *mut f32,
        n_segs: i32,
        dim: i32,
    );
    fn g04_ice_word_pool2_gated_dev_fwd_f32(
        src: *const f32,
        b1_logits: *const f32,
        starts_dev: *const i32,
        lens_dev: *const i32,
        dst: *mut f32,
        n_segs: i32,
        dim: i32,
    );
    fn g04_ice_word_pool2_gated_dev_bwd_f32(
        d_dst: *const f32,
        src: *const f32,
        b1_logits: *const f32,
        starts_dev: *const i32,
        lens_dev: *const i32,
        d_src_accum: *mut f32,
        d_b1_logits_accum: *mut f32,
        n_segs: i32,
        dim: i32,
    );
    fn g04_ice_phrase_slot_pack_gated_dev_fwd_f32(
        src: *const f32,
        b2_logits: *const f32,
        starts_dev: *const i32,
        lens_dev: *const i32,
        dst: *mut f32,
        n_parents: i32,
        max_slots: i32,
        dim: i32,
    );
    fn g04_ice_phrase_slot_pack_gated_dev_bwd_f32(
        d_dst: *const f32,
        src: *const f32,
        b2_logits: *const f32,
        starts_dev: *const i32,
        lens_dev: *const i32,
        d_src_accum: *mut f32,
        d_b2_logits_accum: *mut f32,
        n_parents: i32,
        max_slots: i32,
        dim: i32,
    );
    fn g04_embed_dev_i32_fwd_f32(
        table: *const f32,
        tok_ids_dev: *const i32,
        out: *mut f32,
        n_toks: i32,
        dim: i32,
    );
    fn g04_embed_dev_i32_bwd_f32(
        d_out: *const f32,
        tok_ids_dev: *const i32,
        d_table_accum: *mut f32,
        n_toks: i32,
        dim: i32,
    );
}

pub(crate) fn embed_dev_i32_fwd(
    table: &Buf,
    tok_ids_dev: &Buf,
    raw_bytes_fallback: &[u8],
    n_toks: usize,
    dim: usize,
) -> Buf {
    let mut out = Buf::uninit(n_toks * dim);
    if n_toks == 0 {
        return out;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = raw_bytes_fallback;
        g04_embed_dev_i32_fwd_f32(
            table.as_ptr(),
            tok_ids_dev.as_ptr() as *const i32,
            out.as_mut_ptr(),
            n_toks as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = tok_ids_dev;
        let toks: Vec<usize> = if !raw_bytes_fallback.is_empty() {
            raw_bytes_fallback.iter().map(|&b| b as usize).collect()
        } else {
            tok_ids_dev
                .to_vec()
                .into_iter()
                .map(|f| (f.to_bits() as i32) as usize)
                .collect()
        };
        out = backend::embed_lookup(table, &toks, dim);
    }
    out
}

pub(super) fn embed_dev_i32_bwd(
    d_out: &Buf,
    tok_ids_dev: &Buf,
    raw_bytes_fallback: &[u8],
    d_table: &mut Buf,
    n_toks: usize,
    dim: usize,
) {
    if n_toks == 0 {
        return;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = raw_bytes_fallback;
        g04_embed_dev_i32_bwd_f32(
            d_out.as_ptr(),
            tok_ids_dev.as_ptr() as *const i32,
            d_table.as_mut_ptr(),
            n_toks as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let toks: Vec<usize> = if !raw_bytes_fallback.is_empty() {
            raw_bytes_fallback.iter().map(|&b| b as usize).collect()
        } else {
            tok_ids_dev
                .to_vec()
                .into_iter()
                .map(|f| (f.to_bits() as i32) as usize)
                .collect()
        };
        backend::embed_backward(d_out, &toks, d_table, dim);
    }
}

pub(crate) fn seg_conv5_opt_fwd(
    x: &Buf,
    w: &Buf,
    scale: &Buf,
    seq_ids_dev: Option<&Buf>,
    seq_offs: &[i32],
    total_rows: usize,
    dim: usize,
) -> Buf {
    let mut out = Buf::uninit(total_rows * dim);
    if total_rows == 0 {
        return out;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = seq_offs;
        let ids_ptr = seq_ids_dev.map_or(std::ptr::null(), |b| b.as_ptr() as *const i32);
        g04_ice_seg_conv5_fwd_f32(
            x.as_ptr(),
            w.as_ptr(),
            scale.as_ptr(),
            ids_ptr,
            out.as_mut_ptr(),
            total_rows as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = seq_ids_dev;
        let xv = x.to_vec();
        let wv = w.to_vec();
        let sv = scale.to_vec();
        let mut dst = vec![0.0f32; total_rows * dim];
        for b in 0..seq_offs.len().saturating_sub(1) {
            let st = seq_offs[b] as usize;
            let en = seq_offs[b + 1] as usize;
            for t in st..en {
                for d in 0..dim {
                    let mut sum = 0.0f32;
                    for k in 0..5usize {
                        let lag = 4 - k;
                        if t >= st + lag {
                            sum += xv[(t - lag) * dim + d] * wv[d * 5 + k];
                        }
                    }
                    dst[t * dim + d] = xv[t * dim + d] + sv[d] * sum;
                }
            }
        }
        out = Buf::from_slice(&dst);
    }
    out
}

#[allow(clippy::too_many_arguments)]
pub(super) fn seg_conv5_opt_bwd(
    x: &Buf,
    w: &Buf,
    scale: &Buf,
    dy: &Buf,
    seq_offs_dev: &Buf,
    seq_offs: &[i32],
    dw: &mut Buf,
    dscale: &mut Buf,
    total_rows: usize,
    dim: usize,
) -> Buf {
    let mut dx = Buf::zeros(total_rows * dim);
    let n_seqs = seq_offs.len().saturating_sub(1);
    if total_rows == 0 || n_seqs == 0 {
        return dx;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_ice_seg_conv5_bwd_f32(
            x.as_ptr(),
            w.as_ptr(),
            scale.as_ptr(),
            dy.as_ptr(),
            seq_offs_dev.as_ptr() as *const i32,
            dx.as_mut_ptr(),
            dw.as_mut_ptr(),
            dscale.as_mut_ptr(),
            n_seqs as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = seq_offs_dev;
        let xv = x.to_vec();
        let wv = w.to_vec();
        let sv = scale.to_vec();
        let dyv = dy.to_vec();
        let mut dwv = dw.to_vec();
        let mut dsv = dscale.to_vec();
        let mut dxv = vec![0.0f32; total_rows * dim];
        for b in 0..n_seqs {
            let st = seq_offs[b] as usize;
            let en = seq_offs[b + 1] as usize;
            for d in 0..dim {
                let s = sv[d];
                for t in st..en {
                    let g = dyv[t * dim + d];
                    let mut conv_raw = 0.0f32;
                    for k in 0..5usize {
                        let lag = 4 - k;
                        if t >= st + lag {
                            let val = xv[(t - lag) * dim + d];
                            conv_raw += val * wv[d * 5 + k];
                            dwv[d * 5 + k] += s * g * val;
                        }
                    }
                    dsv[d] += g * conv_raw;
                    let mut acc_dx = g;
                    for k in 0..5usize {
                        let dst_t = t + (4 - k);
                        if dst_t < en {
                            acc_dx += s * wv[d * 5 + k] * dyv[dst_t * dim + d];
                        }
                    }
                    dxv[t * dim + d] = acc_dx;
                }
            }
        }
        *dw = Buf::from_slice(&dwv);
        *dscale = Buf::from_slice(&dsv);
        dx = Buf::from_slice(&dxv);
    }
    dx
}

pub(crate) fn word_pool2_gated_dev_fwd(
    src: &Buf,
    b1_logits_dev: &Buf,
    starts_dev: &Buf,
    lens_dev: &Buf,
    starts_host: &[i32],
    lens_host: &[i32],
    dim: usize,
) -> Buf {
    let n_segs = starts_host.len();
    if n_segs == 0 {
        return Buf::zeros(0);
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = lens_host;
        let mut dst = Buf::uninit(n_segs * 2 * dim);
        g04_ice_word_pool2_gated_dev_fwd_f32(
            src.as_ptr(),
            b1_logits_dev.as_ptr(),
            starts_dev.as_ptr() as *const i32,
            lens_dev.as_ptr() as *const i32,
            dst.as_mut_ptr(),
            n_segs as i32,
            dim as i32,
        );
        dst
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (starts_dev, lens_dev);
        let sv = src.to_vec();
        let bv = b1_logits_dev.to_vec();
        let mut out = vec![0.0f32; n_segs * 2 * dim];
        for seg in 0..n_segs {
            let st = starts_host[seg] as usize;
            let ln = lens_host[seg] as usize;
            if ln == 0 {
                continue;
            }
            let inv_ln = 1.0 / (ln as f32);
            let last_row = st + ln - 1;
            let gate = 1.0 + 0.25 * bv[last_row].tanh();
            let dst_row = &mut out[seg * 2 * dim..(seg + 1) * 2 * dim];
            for d in 0..dim {
                let mut acc = 0.0f32;
                for i in 0..ln {
                    acc += sv[(st + i) * dim + d];
                }
                dst_row[d] = acc * inv_ln;
                dst_row[dim + d] = gate * sv[last_row * dim + d];
            }
        }
        Buf::from_slice(&out)
    }
}

#[allow(clippy::too_many_arguments)]
fn word_pool2_gated_dev_bwd(
    d_dst: &Buf,
    src: &Buf,
    b1_logits_dev: &Buf,
    starts_dev: &Buf,
    lens_dev: &Buf,
    starts_host: &[WordSpan],
    total_src_rows: usize,
    dim: usize,
) -> (Buf, Buf) {
    let mut d_src = Buf::zeros(total_src_rows * dim);
    let mut d_b1 = Buf::zeros(total_src_rows);
    let n_segs = starts_host.len();
    if n_segs == 0 || total_src_rows == 0 {
        return (d_src, d_b1);
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_ice_word_pool2_gated_dev_bwd_f32(
            d_dst.as_ptr(),
            src.as_ptr(),
            b1_logits_dev.as_ptr(),
            starts_dev.as_ptr() as *const i32,
            lens_dev.as_ptr() as *const i32,
            d_src.as_mut_ptr(),
            d_b1.as_mut_ptr(),
            n_segs as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (starts_dev, lens_dev);
        let ddv = d_dst.to_vec();
        let sv = src.to_vec();
        let bv = b1_logits_dev.to_vec();
        let mut dsv = vec![0.0f32; total_src_rows * dim];
        let mut dbv = vec![0.0f32; total_src_rows];
        for (seg, ws) in starts_host.iter().enumerate() {
            let st = ws.byte_start;
            let ln = ws.byte_len;
            if ln == 0 {
                continue;
            }
            let inv_ln = 1.0 / (ln as f32);
            let last_row = st + ln - 1;
            let th = bv[last_row].tanh();
            let gate = 1.0 + 0.25 * th;
            let dd_row = &ddv[seg * 2 * dim..(seg + 1) * 2 * dim];
            let mut dot = 0.0f32;
            for d in 0..dim {
                let g_mean = dd_row[d] * inv_ln;
                let g_end = dd_row[dim + d];
                dot += g_end * sv[last_row * dim + d];
                for i in 0..(ln - 1) {
                    dsv[(st + i) * dim + d] += g_mean;
                }
                dsv[last_row * dim + d] += g_mean + gate * g_end;
            }
            dbv[last_row] += dot * 0.25 * (1.0 - th * th);
        }
        d_src = Buf::from_slice(&dsv);
        d_b1 = Buf::from_slice(&dbv);
    }
    (d_src, d_b1)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn phrase_slot_pack_gated_dev_fwd(
    src: &Buf,
    b2_logits_dev: &Buf,
    starts_dev: &Buf,
    lens_dev: &Buf,
    starts_host: &[i32],
    lens_host: &[i32],
    max_slots: usize,
    dim: usize,
) -> Buf {
    let n_parents = starts_host.len();
    if n_parents == 0 {
        return Buf::zeros(0);
    }
    #[cfg(feature = "cuda")]
    unsafe {
        let _ = lens_host;
        let mut dst = Buf::uninit(n_parents * max_slots * dim);
        g04_ice_phrase_slot_pack_gated_dev_fwd_f32(
            src.as_ptr(),
            b2_logits_dev.as_ptr(),
            starts_dev.as_ptr() as *const i32,
            lens_dev.as_ptr() as *const i32,
            dst.as_mut_ptr(),
            n_parents as i32,
            max_slots as i32,
            dim as i32,
        );
        dst
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (starts_dev, lens_dev);
        let sv = src.to_vec();
        let bv = b2_logits_dev.to_vec();
        let mut out = vec![0.0f32; n_parents * max_slots * dim];
        for p in 0..n_parents {
            let st = starts_host[p] as usize;
            let ln = (lens_host[p] as usize).min(max_slots);
            if ln == 0 {
                continue;
            }
            let inv_sqrt_ln = 1.0 / (ln as f32).sqrt();
            let last_w = st + ln - 1;
            let end_gate = 1.0 + 0.25 * bv[last_w].tanh();
            for s in 0..ln {
                let mult = inv_sqrt_ln * if s + 1 == ln { end_gate } else { 1.0 };
                let dst_slot = &mut out[(p * max_slots + s) * dim..(p * max_slots + s + 1) * dim];
                let src_row = &sv[(st + s) * dim..(st + s + 1) * dim];
                for d in 0..dim {
                    dst_slot[d] = mult * src_row[d];
                }
            }
        }
        Buf::from_slice(&out)
    }
}

#[allow(clippy::too_many_arguments)]
fn phrase_slot_pack_gated_dev_bwd(
    d_dst: &Buf,
    src: &Buf,
    b2_logits_dev: &Buf,
    starts_dev: &Buf,
    lens_dev: &Buf,
    phrases_host: &[PhraseSpan],
    total_words: usize,
    max_slots: usize,
    dim: usize,
) -> (Buf, Buf) {
    let mut d_src = Buf::zeros(total_words * dim);
    let mut d_b2 = Buf::zeros(total_words);
    let n_parents = phrases_host.len();
    if n_parents == 0 || total_words == 0 {
        return (d_src, d_b2);
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_ice_phrase_slot_pack_gated_dev_bwd_f32(
            d_dst.as_ptr(),
            src.as_ptr(),
            b2_logits_dev.as_ptr(),
            starts_dev.as_ptr() as *const i32,
            lens_dev.as_ptr() as *const i32,
            d_src.as_mut_ptr(),
            d_b2.as_mut_ptr(),
            n_parents as i32,
            max_slots as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let _ = (starts_dev, lens_dev);
        let ddv = d_dst.to_vec();
        let sv = src.to_vec();
        let bv = b2_logits_dev.to_vec();
        let mut dsv = vec![0.0f32; total_words * dim];
        let mut dbv = vec![0.0f32; total_words];
        for (p, ps) in phrases_host.iter().enumerate() {
            let st = ps.word_start;
            let ln = ps.word_len.min(max_slots);
            if ln == 0 {
                continue;
            }
            let inv_sqrt_ln = 1.0 / (ln as f32).sqrt();
            let last_w = st + ln - 1;
            let th = bv[last_w].tanh();
            let end_gate = 1.0 + 0.25 * th;
            let mut dot = 0.0f32;
            for s in 0..ln {
                let dd_slot = &ddv[(p * max_slots + s) * dim..(p * max_slots + s + 1) * dim];
                if s + 1 < ln {
                    for d in 0..dim {
                        dsv[(st + s) * dim + d] += inv_sqrt_ln * dd_slot[d];
                    }
                } else {
                    let mult = inv_sqrt_ln * end_gate;
                    for d in 0..dim {
                        let g = dd_slot[d];
                        dsv[last_w * dim + d] += mult * g;
                        dot += g * (inv_sqrt_ln * sv[last_w * dim + d]);
                    }
                }
            }
            dbv[last_w] += dot * 0.25 * (1.0 - th * th);
        }
        d_src = Buf::from_slice(&dsv);
        d_b2 = Buf::from_slice(&dbv);
    }
    (d_src, d_b2)
}

pub fn segment_pool_fwd(src: &Buf, starts: &[i32], lens: &[i32], dim: usize) -> Buf {
    let n_segs = starts.len();
    assert_eq!(n_segs, lens.len());
    let mut dst = Buf::zeros(n_segs * dim);
    if n_segs == 0 {
        return dst;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_ice_segment_pool_fwd_f32(
            src.as_ptr(),
            starts.as_ptr(),
            lens.as_ptr(),
            dst.as_mut_ptr(),
            n_segs as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let s_vec = src.to_vec();
        let mut out = vec![0.0f32; n_segs * dim];
        for seg in 0..n_segs {
            let st = starts[seg] as usize;
            let ln = lens[seg] as usize;
            if ln == 0 {
                continue;
            }
            let inv = 1.0 / (ln as f32);
            let last = st + ln - 1;
            for d in 0..dim {
                let mut acc = 0.0f32;
                for i in 0..ln {
                    acc += s_vec[(st + i) * dim + d];
                }
                out[seg * dim + d] =
                    (2.0 / 3.0) * (acc * inv) + (1.0 / 3.0) * s_vec[last * dim + d];
            }
        }
        dst = Buf::from_slice(&out);
    }
    dst
}

pub fn segment_pool_bwd(
    d_dst: &Buf,
    starts: &[i32],
    lens: &[i32],
    total_src_rows: usize,
    dim: usize,
) -> Buf {
    let n_segs = starts.len();
    let mut d_src = Buf::zeros(total_src_rows * dim);
    if n_segs == 0 {
        return d_src;
    }
    #[cfg(feature = "cuda")]
    unsafe {
        g04_ice_segment_pool_bwd_f32(
            d_dst.as_ptr(),
            starts.as_ptr(),
            lens.as_ptr(),
            d_src.as_mut_ptr(),
            n_segs as i32,
            dim as i32,
        );
    }
    #[cfg(not(feature = "cuda"))]
    {
        let g_vec = d_dst.to_vec();
        let mut out = vec![0.0f32; total_src_rows * dim];
        for seg in 0..n_segs {
            let st = starts[seg] as usize;
            let ln = lens[seg] as usize;
            if ln == 0 {
                continue;
            }
            let w_mean = (2.0 / 3.0) / (ln as f32);
            let w_tail = 1.0 / 3.0;
            let last = st + ln - 1;
            for d in 0..dim {
                let g = g_vec[seg * dim + d];
                for i in 0..ln {
                    let r = st + i;
                    let c = if r == last { w_mean + w_tail } else { w_mean };
                    out[r * dim + d] += g * c;
                }
            }
        }
        d_src = Buf::from_slice(&out);
    }
    d_src
}

#[inline]
fn is_utf8_continuation(b: u8) -> bool {
    (b & 0xC0) == 0x80
}

#[inline]
fn utf8_char_width_at(bytes: &[u8], pos: usize) -> usize {
    let b = bytes[pos];
    let w = if b < 0x80 {
        1
    } else if (b & 0xE0) == 0xC0 {
        2
    } else if (b & 0xF0) == 0xE0 {
        3
    } else if (b & 0xF8) == 0xF0 {
        4
    } else {
        1
    };
    w.min(bytes.len() - pos)
}

#[inline]
fn classify_utf8_codepoint(bytes: &[u8], c_st: usize, c_en: usize) -> u8 {
    let b0 = bytes[c_st];
    let len = c_en - c_st;
    if b0.is_ascii_whitespace() {
        return 0;
    }
    if b0.is_ascii_alphanumeric() || b0 == b'_' {
        return 1;
    }
    if b0 < 0x80 {
        return 2;
    }
    if len == 3 {
        let (b1, b2) = (bytes[c_st + 1], bytes[c_st + 2]);
        // U+3000 Ideographic Space
        if b0 == 0xE3 && b1 == 0x80 && b2 == 0x80 {
            return 0;
        }
        // CJK Symbols & Punctuation (U+3001..U+303F: 、。「」『』【】) or Katakana middle dot ・ (U+30FB)
        if (b0 == 0xE3 && b1 == 0x80 && (0x81..=0xBF).contains(&b2))
            || (b0 == 0xE3 && b1 == 0x83 && b2 == 0xBB)
        {
            return 2;
        }
        // Fullwidth ASCII Punctuation (U+FF01..U+FF0F: ！＂＃...／, U+FF1A..U+FF20: ：；＜＝＞？＠)
        if b0 == 0xEF && b1 == 0xBC && ((0x81..=0x8F).contains(&b2) || (0x9A..=0xA0).contains(&b2))
        {
            return 2;
        }
        // Hiragana (U+3041..U+309F)
        if b0 == 0xE3 && ((b1 == 0x81 && b2 >= 0x81) || (b1 == 0x82 && b2 <= 0x9F)) {
            return 3;
        }
    }
    4
}

#[inline]
fn ends_with_clause_delim(bytes: &[u8], end_pos: usize, cur_w_len: usize) -> bool {
    if end_pos == 0 {
        return false;
    }
    let last_b = bytes[end_pos - 1];
    if matches!(last_b, b'\n' | b'.' | b';' | b'{' | b'}')
        || (cur_w_len >= 2 && matches!(last_b, b',' | b':' | b')'))
    {
        return true;
    }
    if end_pos >= 3 {
        let (b0, b1, b2) = (bytes[end_pos - 3], bytes[end_pos - 2], bytes[end_pos - 1]);
        // Sentence-final CJK punctuation: 。(E3 80 82), 」(E3 80 8D), 』(E3 80 8F), ！(EF BC 81), ？(EF BC 9F)
        if (b0 == 0xE3 && b1 == 0x80 && matches!(b2, 0x82 | 0x8D | 0x8F))
            || (b0 == 0xEF && b1 == 0xBC && matches!(b2, 0x81 | 0x9F))
        {
            return true;
        }
        // Clause-medial CJK comma/colon when >= 2 words: 、(E3 80 81), ：(EF BC 9A), ；(EF BC 9B), ）(EF BC 89)
        if cur_w_len >= 2
            && ((b0 == 0xE3 && b1 == 0x80 && b2 == 0x81)
                || (b0 == 0xEF && b1 == 0xBC && matches!(b2, 0x89 | 0x9A | 0x9B)))
        {
            return true;
        }
    }
    false
}

pub struct IceLocalLayer {
    pub rms_w: Buf,
    pub g_rms_w: Buf,
    pub conv_w: Buf,
    pub g_conv_w: Buf,
    pub conv_scale: Buf,
    pub g_conv_scale: Buf,
    pub w_up: Buf,
    pub g_w_up: Buf,
    pub w_down: Buf,
    pub g_w_down: Buf,
    pub dim: usize,
    pub inter: usize,
}

impl IceLocalLayer {
    pub fn new(dim: usize, rng: &mut Rng) -> Self {
        let inter = dim * 2;
        let std_d = (1.0 / (dim as f32)).sqrt() * 0.5;
        let std_i = (1.0 / (inter as f32)).sqrt() * 0.5;
        Self {
            rms_w: Buf::from_slice(&vec![1.0; dim]),
            g_rms_w: Buf::zeros(dim),
            conv_w: rng.normal_buf(5 * dim, 0.2),
            g_conv_w: Buf::zeros(5 * dim),
            conv_scale: Buf::from_slice(&vec![0.25; dim]),
            g_conv_scale: Buf::zeros(dim),
            w_up: rng.normal_buf(2 * inter * dim, std_d),
            g_w_up: Buf::zeros(2 * inter * dim),
            w_down: rng.normal_buf(dim * inter, std_i),
            g_w_down: Buf::zeros(dim * inter),
            dim,
            inter,
        }
    }
}

/// 2-Stage Hierarchical ICENet (`ICE 1: UTF-8 Byte -> Word`, `ICE 2: Word -> Phrase`).
/// Deliberately holds ZERO Whiteboard `S`.
pub struct HierarchicalIceEncoder {
    pub d1: usize,
    pub d2: usize,
    pub d3: usize,
    pub max_bytes_per_word: usize,
    pub max_words_per_phrase: usize,
    pub toll_bias: f32,
    pub byte_emb_table: Buf,
    pub g_byte_emb_table: Buf,
    pub ice1_layers: Vec<IceLocalLayer>,
    pub w_bound1: Buf,
    pub g_w_bound1: Buf,
    pub w_proj_1to2: Buf,
    pub g_w_proj_1to2: Buf,
    pub ice2_layers: Vec<IceLocalLayer>,
    pub w_bound2: Buf,
    pub g_w_bound2: Buf,
    pub w_proj_2to3: Buf,
    pub g_w_proj_2to3: Buf,
}

pub(crate) struct PackedByteBatch {
    pub(crate) n_seqs: usize,
    pub(crate) raw_bytes: Vec<u8>,
    pub(crate) seq_byte_offs: Vec<i32>,
    pub(crate) byte_seq_ids: Vec<i32>,
    pub(crate) seq_byte_offs_dev: Buf,
    pub(crate) byte_seq_ids_dev: Buf,
    pub(crate) raw_byte_ids_dev: Buf,
    pub(crate) prev_byte_ids_dev: Buf,
}

pub(crate) struct SegmentedWords {
    pub(crate) word_spans: Vec<WordSpan>,
    pub(crate) word_seq_ids: Vec<i32>,
    pub(crate) seq_word_offs_usize: Vec<usize>,
    pub(crate) seq_word_offs: Vec<i32>,
    pub(crate) w_starts: Vec<i32>,
    pub(crate) w_lens: Vec<i32>,
    pub(crate) w_starts_dev: Buf,
    pub(crate) w_lens_dev: Buf,
    pub(crate) word_seq_ids_dev: Buf,
    pub(crate) seq_word_offs_dev: Buf,
}

pub(crate) struct SegmentedPhrases {
    pub(crate) phrase_spans: Vec<PhraseSpan>,
    pub(crate) phrase_seq_ids: Vec<i32>,
    pub(crate) phrase_chunk_ids: Vec<i32>,
    pub(crate) phrase_chunk_pos: Vec<i32>,
    pub(crate) phrase_pred_ids: Vec<i32>,
    pub(crate) word_phrase_ids: Vec<i32>,
    pub(crate) byte_phrase_ids: Vec<i32>,
    pub(crate) word_pred_phrase_ids: Vec<i32>,
    pub(crate) seq_phrase_offs: Vec<i32>,
    pub(crate) total_wy_chunks: usize,
    pub(crate) p_starts: Vec<i32>,
    pub(crate) p_lens: Vec<i32>,
    pub(crate) p_starts_dev: Buf,
    pub(crate) p_lens_dev: Buf,
    pub(crate) phrase_seq_ids_dev: Buf,
    pub(crate) byte_phrase_ids_dev: Buf,
    pub(crate) word_phrase_ids_dev: Buf,
    pub(crate) phrase_chunk_ids_dev: Buf,
    pub(crate) phrase_chunk_pos_dev: Buf,
    pub(crate) word_pred_phrase_ids_dev: Buf,
    pub(crate) seq_phrase_offs_dev: Buf,
    pub(crate) seq_chunk_offs_dev: Buf,
    pub(crate) identity_phrase_ids_dev: Buf,
}

impl HierarchicalIceEncoder {
    pub(crate) fn pack_byte_batch(seqs: &[&[u8]]) -> PackedByteBatch {
        assert!(!seqs.is_empty(), "ICENet batch must contain >= 1 sequence");
        let n_seqs = seqs.len();
        let total_bytes: usize = seqs.iter().map(|s| s.len()).sum();
        assert!(total_bytes > 0, "ICENet input must be non-empty");

        let mut raw_bytes = Vec::with_capacity(total_bytes);
        let mut seq_byte_offs = Vec::with_capacity(n_seqs + 1);
        let mut byte_seq_ids = Vec::with_capacity(total_bytes);
        seq_byte_offs.push(0i32);
        for (b_idx, &s) in seqs.iter().enumerate() {
            assert!(!s.is_empty(), "Sequence {b_idx} in ICENet batch is empty");
            raw_bytes.extend_from_slice(s);
            byte_seq_ids.resize(raw_bytes.len(), b_idx as i32);
            seq_byte_offs.push(raw_bytes.len() as i32);
        }

        let seq_byte_offs_dev = i32_slice_to_buf(&seq_byte_offs);
        let byte_seq_ids_dev = i32_slice_to_buf(&byte_seq_ids);
        let nb = raw_bytes.len();
        let raw_byte_ids: Vec<i32> = raw_bytes.iter().map(|&b| b as i32).collect();
        let mut prev_byte_ids = Vec::with_capacity(nb);
        for b in 0..n_seqs {
            let b_st = seq_byte_offs[b] as usize;
            let b_en = seq_byte_offs[b + 1] as usize;
            if b_en > b_st {
                prev_byte_ids.push(256i32);
                for t in (b_st + 1)..b_en {
                    prev_byte_ids.push(raw_bytes[t - 1] as i32);
                }
            }
        }
        PackedByteBatch {
            n_seqs,
            raw_bytes,
            seq_byte_offs,
            byte_seq_ids,
            seq_byte_offs_dev,
            byte_seq_ids_dev,
            raw_byte_ids_dev: i32_slice_to_buf(&raw_byte_ids),
            prev_byte_ids_dev: i32_slice_to_buf(&prev_byte_ids),
        }
    }

    pub(crate) fn segment_words_from_logits(
        &self,
        batch: &PackedByteBatch,
        b1_logits_dev: &Buf,
    ) -> SegmentedWords {
        let b1_logits = b1_logits_dev.to_vec();
        let nb = batch.raw_bytes.len();
        let mut word_spans = Vec::with_capacity(nb / 3 + batch.n_seqs);
        let mut word_seq_ids = Vec::with_capacity(nb / 3 + batch.n_seqs);
        let mut seq_word_offs_usize = Vec::with_capacity(batch.n_seqs + 1);
        let mut seq_word_offs = Vec::with_capacity(batch.n_seqs + 1);
        seq_word_offs_usize.push(0usize);
        seq_word_offs.push(0i32);

        for b in 0..batch.n_seqs {
            let b_st = batch.seq_byte_offs[b] as usize;
            let b_en = batch.seq_byte_offs[b + 1] as usize;
            let local_ws =
                self.detect_word_spans_local(&batch.raw_bytes[b_st..b_en], &b1_logits[b_st..b_en]);
            for ws in local_ws {
                word_spans.push(WordSpan {
                    byte_start: b_st + ws.byte_start,
                    byte_len: ws.byte_len,
                });
                word_seq_ids.push(b as i32);
            }
            seq_word_offs_usize.push(word_spans.len());
            seq_word_offs.push(word_spans.len() as i32);
        }

        let w_starts: Vec<i32> = word_spans.iter().map(|s| s.byte_start as i32).collect();
        let w_lens: Vec<i32> = word_spans.iter().map(|s| s.byte_len as i32).collect();
        SegmentedWords {
            word_spans,
            w_starts_dev: i32_slice_to_buf(&w_starts),
            w_lens_dev: i32_slice_to_buf(&w_lens),
            word_seq_ids_dev: i32_slice_to_buf(&word_seq_ids),
            seq_word_offs_dev: i32_slice_to_buf(&seq_word_offs),
            word_seq_ids,
            seq_word_offs_usize,
            seq_word_offs,
            w_starts,
            w_lens,
        }
    }

    pub(crate) fn segment_phrases_from_logits(
        &self,
        batch: &PackedByteBatch,
        words: &SegmentedWords,
        b2_logits_dev: &Buf,
    ) -> SegmentedPhrases {
        let b2_logits = b2_logits_dev.to_vec();
        let nb = batch.raw_bytes.len();
        let nw = words.word_spans.len();
        let mut phrase_spans = Vec::with_capacity(nw / 3 + batch.n_seqs);
        let mut phrase_seq_ids = Vec::with_capacity(nw / 3 + batch.n_seqs);
        let mut phrase_chunk_ids = Vec::with_capacity(nw / 3 + batch.n_seqs);
        let mut phrase_chunk_pos = Vec::with_capacity(nw / 3 + batch.n_seqs);
        let mut phrase_pred_ids = Vec::with_capacity(nw / 3 + batch.n_seqs);
        let mut word_phrase_ids = vec![0i32; nw];
        let mut byte_phrase_ids = vec![0i32; nb];
        let mut seq_phrase_offs = Vec::with_capacity(batch.n_seqs + 1);
        let mut seq_chunk_offs = Vec::with_capacity(batch.n_seqs + 1);
        seq_phrase_offs.push(0i32);
        seq_chunk_offs.push(0i32);
        let mut cum_chunks = 0usize;

        for b in 0..batch.n_seqs {
            let w_st = words.seq_word_offs_usize[b];
            let w_en = words.seq_word_offs_usize[b + 1];
            let ps_b = self.detect_phrase_spans_for_seq(
                &batch.raw_bytes,
                &words.word_spans[w_st..w_en],
                w_st,
                &b2_logits[w_st..w_en],
            );
            let np_b = ps_b.len();
            for (local_p, ps) in ps_b.into_iter().enumerate() {
                let global_p = phrase_spans.len() as i32;
                let pred_p = if local_p == 0 { -1 } else { global_p - 1 };
                for slot in word_phrase_ids
                    .iter_mut()
                    .skip(ps.word_start)
                    .take(ps.word_len)
                {
                    *slot = global_p;
                }
                for slot in byte_phrase_ids
                    .iter_mut()
                    .skip(ps.byte_start)
                    .take(ps.byte_len)
                {
                    *slot = global_p;
                }
                phrase_chunk_ids.push((cum_chunks + local_p / WY_CHUNK_W) as i32);
                phrase_chunk_pos.push((local_p % WY_CHUNK_W) as i32);
                phrase_pred_ids.push(pred_p);
                phrase_spans.push(ps);
                phrase_seq_ids.push(b as i32);
            }
            seq_phrase_offs.push(phrase_spans.len() as i32);
            cum_chunks += np_b.div_ceil(WY_CHUNK_W);
            seq_chunk_offs.push(cum_chunks as i32);
        }

        let np = phrase_spans.len();
        let word_pred_phrase_ids: Vec<i32> = word_phrase_ids
            .iter()
            .map(|&pid| phrase_pred_ids[pid as usize])
            .collect();
        let p_starts: Vec<i32> = phrase_spans.iter().map(|s| s.word_start as i32).collect();
        let p_lens: Vec<i32> = phrase_spans.iter().map(|s| s.word_len as i32).collect();
        let identity_phrase_ids: Vec<i32> = (0..np as i32).collect();

        SegmentedPhrases {
            phrase_spans,
            p_starts_dev: i32_slice_to_buf(&p_starts),
            p_lens_dev: i32_slice_to_buf(&p_lens),
            phrase_seq_ids_dev: i32_slice_to_buf(&phrase_seq_ids),
            byte_phrase_ids_dev: i32_slice_to_buf(&byte_phrase_ids),
            word_phrase_ids_dev: i32_slice_to_buf(&word_phrase_ids),
            phrase_chunk_ids_dev: i32_slice_to_buf(&phrase_chunk_ids),
            phrase_chunk_pos_dev: i32_slice_to_buf(&phrase_chunk_pos),
            word_pred_phrase_ids_dev: i32_slice_to_buf(&word_pred_phrase_ids),
            seq_phrase_offs_dev: i32_slice_to_buf(&seq_phrase_offs),
            seq_chunk_offs_dev: i32_slice_to_buf(&seq_chunk_offs),
            identity_phrase_ids_dev: i32_slice_to_buf(&identity_phrase_ids),
            phrase_seq_ids,
            phrase_chunk_ids,
            phrase_chunk_pos,
            phrase_pred_ids,
            word_phrase_ids,
            byte_phrase_ids,
            word_pred_phrase_ids,
            seq_phrase_offs,
            total_wy_chunks: cum_chunks,
            p_starts,
            p_lens,
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn assemble_tape(
        batch: PackedByteBatch,
        words: SegmentedWords,
        phrases: SegmentedPhrases,
        byte_emb: Buf,
        ice1_conv_in: Vec<Buf>,
        ice1_ffn_in: Vec<Buf>,
        ice1_ab: Vec<Buf>,
        byte_h: Buf,
        b1_logits_dev: Buf,
        word_pooled_d1: Buf,
        ice2_conv_in: Vec<Buf>,
        ice2_ffn_in: Vec<Buf>,
        ice2_ab: Vec<Buf>,
        word_h: Buf,
        b2_logits_dev: Buf,
        phrase_pooled_d2: Buf,
        phrase_z0: Buf,
    ) -> IceHierarchyTape {
        IceHierarchyTape {
            n_seqs: batch.n_seqs,
            raw_bytes: batch.raw_bytes,
            word_spans: words.word_spans,
            phrase_spans: phrases.phrase_spans,
            seq_byte_offs: batch.seq_byte_offs,
            seq_word_offs: words.seq_word_offs,
            seq_phrase_offs: phrases.seq_phrase_offs,
            byte_seq_ids: batch.byte_seq_ids,
            word_seq_ids: words.word_seq_ids,
            phrase_seq_ids: phrases.phrase_seq_ids,
            byte_phrase_ids: phrases.byte_phrase_ids,
            word_phrase_ids: phrases.word_phrase_ids,
            phrase_chunk_ids: phrases.phrase_chunk_ids,
            phrase_chunk_pos: phrases.phrase_chunk_pos,
            phrase_pred_ids: phrases.phrase_pred_ids,
            word_pred_phrase_ids: phrases.word_pred_phrase_ids,
            total_wy_chunks: phrases.total_wy_chunks,
            seq_byte_offs_dev: batch.seq_byte_offs_dev,
            seq_word_offs_dev: words.seq_word_offs_dev,
            seq_phrase_offs_dev: phrases.seq_phrase_offs_dev,
            seq_chunk_offs_dev: phrases.seq_chunk_offs_dev,
            byte_seq_ids_dev: batch.byte_seq_ids_dev,
            word_seq_ids_dev: words.word_seq_ids_dev,
            phrase_seq_ids_dev: phrases.phrase_seq_ids_dev,
            byte_phrase_ids_dev: phrases.byte_phrase_ids_dev,
            word_phrase_ids_dev: phrases.word_phrase_ids_dev,
            phrase_chunk_ids_dev: phrases.phrase_chunk_ids_dev,
            phrase_chunk_pos_dev: phrases.phrase_chunk_pos_dev,
            word_pred_phrase_ids_dev: phrases.word_pred_phrase_ids_dev,
            w_starts_dev: words.w_starts_dev,
            w_lens_dev: words.w_lens_dev,
            p_starts_dev: phrases.p_starts_dev,
            p_lens_dev: phrases.p_lens_dev,
            raw_byte_ids_dev: batch.raw_byte_ids_dev,
            prev_byte_ids_dev: batch.prev_byte_ids_dev,
            identity_phrase_ids_dev: phrases.identity_phrase_ids_dev,
            byte_emb,
            ice1_conv_in,
            ice1_ffn_in,
            ice1_ab,
            byte_h,
            b1_logits_dev,
            word_pooled_d1,
            ice2_conv_in,
            ice2_ffn_in,
            ice2_ab,
            word_h,
            b2_logits_dev,
            phrase_pooled_d2,
            phrase_z0,
        }
    }
    pub fn new(cfg: &Galois04Config, rng: &mut Rng) -> Self {
        let d1 = cfg.d1_byte;
        let d2 = cfg.d2_word;
        let d3 = cfg.d3_phrase;
        let mw = cfg.de_ice2_max_words;
        let ice1_layers = (0..cfg.ice1_layers)
            .map(|_| IceLocalLayer::new(d1, rng))
            .collect();
        let ice2_layers = (0..cfg.ice2_layers)
            .map(|_| IceLocalLayer::new(d2, rng))
            .collect();
        Self {
            d1,
            d2,
            d3,
            max_bytes_per_word: cfg.de_ice1_max_bytes,
            max_words_per_phrase: mw,
            toll_bias: -0.15,
            byte_emb_table: rng.normal_buf(256 * d1, 0.04),
            g_byte_emb_table: Buf::zeros(256 * d1),
            ice1_layers,
            w_bound1: rng.normal_buf(d1, 0.05),
            g_w_bound1: Buf::zeros(d1),
            w_proj_1to2: rng.normal_buf(d2 * 2 * d1, (1.0 / ((2 * d1) as f32)).sqrt()),
            g_w_proj_1to2: Buf::zeros(d2 * 2 * d1),
            ice2_layers,
            w_bound2: rng.normal_buf(d2, 0.05),
            g_w_bound2: Buf::zeros(d2),
            w_proj_2to3: rng.normal_buf(d3 * mw * d2, (1.0 / (d2 as f32)).sqrt()),
            g_w_proj_2to3: Buf::zeros(d3 * mw * d2),
        }
    }

    /// Segments a single UTF-8 sequence into UTF-8 codepoint-safe `WordSpan`s (`1..=max_bytes_per_word` B)
    /// with 0-byte lookahead: closing at `c_en` depends strictly on `bytes[..c_en]` and `bound1_logits[c_en - 1]`.
    fn detect_word_spans_local(&self, bytes: &[u8], bound1_logits: &[f32]) -> Vec<WordSpan> {
        let n = bytes.len();
        if n == 0 {
            return Vec::new();
        }
        let max_bw = self.max_bytes_per_word.max(4);
        let mut spans = Vec::with_capacity(n / 3 + 2);
        let mut cur_start = 0usize;
        let mut c_st = 0usize;

        while c_st < n {
            let c_w = if is_utf8_continuation(bytes[c_st]) {
                1
            } else {
                utf8_char_width_at(bytes, c_st)
            };
            let c_en = (c_st + c_w).min(n);
            let new_len = c_en - cur_start;
            let cls = classify_utf8_codepoint(bytes, c_st, c_en);

            // Safe against any subsequent 1..=4 byte UTF-8 codepoint without peeking at `bytes[c_en]`!
            let cap_end = new_len + 4 > max_bw;
            let ws_end = cls == 0 && (c_w >= 3 || new_len >= 2);
            let punct_end = cls == 2 && (c_w >= 3 || new_len >= 2);
            let learned_prob = 1.0 / (1.0 + (-bound1_logits[c_en - 1]).exp());
            let learned_end = new_len >= 4 && learned_prob > 0.58;

            if cap_end || ws_end || punct_end || learned_end {
                spans.push(WordSpan {
                    byte_start: cur_start,
                    byte_len: new_len,
                });
                cur_start = c_en;
            }
            c_st = c_en;
        }
        if cur_start < n {
            spans.push(WordSpan {
                byte_start: cur_start,
                byte_len: n - cur_start,
            });
        }
        spans
    }

    /// Segments a single sequence's `WordSpan` slice into `PhraseSpan`s with 0-word lookahead:
    /// closing after word `w` depends strictly on `seq_words[..=w]` and `bound2_logits_seq[w]`.
    fn detect_phrase_spans_for_seq(
        &self,
        all_bytes: &[u8],
        seq_words: &[WordSpan],
        word_base: usize,
        bound2_logits_seq: &[f32],
    ) -> Vec<PhraseSpan> {
        let nw = seq_words.len();
        if nw == 0 {
            return Vec::new();
        }
        let mut phrases = Vec::with_capacity(nw / 3 + 2);
        let mut w_start = 0usize;
        for w in 0..nw {
            let cur_w_len = w + 1 - w_start;
            let ws = seq_words[w];
            let clause_end =
                ends_with_clause_delim(all_bytes, ws.byte_start + ws.byte_len, cur_w_len);
            let logit = (bound2_logits_seq[w] + self.toll_bias).clamp(-20.0, 20.0);
            let prob = 1.0 / (1.0 + (-logit).exp());
            // Multi-tier causal ICENet-Toll adaptive stride (`1..=5` words/phrase):
            // Immediately closes 1-word (`prob > 0.66`) or 2-word (`prob > 0.54`) phrases before high-surprise
            // next words so the 200M Trunk fires directly on hard tokens, while bundling predictable spans up to 5 words.
            let learned_end = (cur_w_len >= 1 && prob > 0.66)
                || (cur_w_len >= 2 && prob > 0.54)
                || (cur_w_len >= 3 && prob > 0.44)
                || (cur_w_len >= 4 && prob > 0.34);
            if cur_w_len >= self.max_words_per_phrase || clause_end || learned_end {
                let first_b = seq_words[w_start].byte_start;
                let end_b = ws.byte_start + ws.byte_len;
                phrases.push(PhraseSpan {
                    word_start: word_base + w_start,
                    word_len: cur_w_len,
                    byte_start: first_b,
                    byte_len: end_b - first_b,
                });
                w_start = w + 1;
            }
        }
        if w_start < nw {
            let first_b = seq_words[w_start].byte_start;
            let last_ws = seq_words[nw - 1];
            let end_b = last_ws.byte_start + last_ws.byte_len;
            phrases.push(PhraseSpan {
                word_start: word_base + w_start,
                word_len: nw - w_start,
                byte_start: first_b,
                byte_len: end_b - first_b,
            });
        }
        phrases
    }

    /// Encodes a single `O(1)` sliding window of bytes with explicit `WordSpan`s into exact `ICE 2` `word_h [nw, d2]`.
    pub fn encode_words_with_spans(&self, window_bytes: &[u8], word_spans: &[WordSpan]) -> Buf {
        let nb = window_bytes.len();
        let nw = word_spans.len();
        if nb == 0 || nw == 0 {
            return Buf::zeros(0);
        }
        let raw_byte_ids: Vec<i32> = window_bytes.iter().map(|&b| b as i32).collect();
        let raw_byte_ids_dev = i32_slice_to_buf(&raw_byte_ids);
        let mut h1 = embed_dev_i32_fwd(
            &self.byte_emb_table,
            &raw_byte_ids_dev,
            window_bytes,
            nb,
            self.d1,
        );
        let b_offs = [0i32, nb as i32];
        for lyr in &self.ice1_layers {
            let h_mid = seg_conv5_opt_fwd(
                &h1,
                &lyr.conv_w,
                &lyr.conv_scale,
                None,
                &b_offs,
                nb,
                self.d1,
            );
            let h_norm = backend::rmsnorm(&h_mid, &lyr.rms_w, nb, self.d1, 1e-5);
            let ab = backend::linear(&h_norm, &lyr.w_up, nb, self.d1, 2 * lyr.inter);
            let act = backend::swiglu(&ab, nb, lyr.inter);
            let ffn_out = backend::linear(&act, &lyr.w_down, nb, lyr.inter, self.d1);
            h1 = backend::axpy(&h_mid, &ffn_out, 1.0);
        }
        let b1_logits_dev = backend::linear(&h1, &self.w_bound1, nb, self.d1, 1);
        let w_starts: Vec<i32> = word_spans.iter().map(|s| s.byte_start as i32).collect();
        let w_lens: Vec<i32> = word_spans.iter().map(|s| s.byte_len as i32).collect();
        let w_starts_dev = i32_slice_to_buf(&w_starts);
        let w_lens_dev = i32_slice_to_buf(&w_lens);
        let word_pooled_d1 = word_pool2_gated_dev_fwd(
            &h1,
            &b1_logits_dev,
            &w_starts_dev,
            &w_lens_dev,
            &w_starts,
            &w_lens,
            self.d1,
        );
        let mut h2 = backend::linear(&word_pooled_d1, &self.w_proj_1to2, nw, 2 * self.d1, self.d2);
        let w_offs = [0i32, nw as i32];
        for lyr in &self.ice2_layers {
            let h_mid = seg_conv5_opt_fwd(
                &h2,
                &lyr.conv_w,
                &lyr.conv_scale,
                None,
                &w_offs,
                nw,
                self.d2,
            );
            let h_norm = backend::rmsnorm(&h_mid, &lyr.rms_w, nw, self.d2, 1e-5);
            let ab = backend::linear(&h_norm, &lyr.w_up, nw, self.d2, 2 * lyr.inter);
            let act = backend::swiglu(&ab, nw, lyr.inter);
            let ffn_out = backend::linear(&act, &lyr.w_down, nw, lyr.inter, self.d2);
            h2 = backend::axpy(&h_mid, &ffn_out, 1.0);
        }
        h2
    }

    pub fn forward(&self, utf8_bytes: &[u8]) -> IceHierarchyTape {
        self.forward_slices(&[utf8_bytes])
    }

    pub fn forward_batch(&self, seqs: &[Vec<u8>]) -> IceHierarchyTape {
        let refs: Vec<&[u8]> = seqs.iter().map(|v| v.as_slice()).collect();
        self.forward_slices(&refs)
    }

    /// Packed multi-sequence 2-Stage Hierarchical ICENet forward (`B` sequences in 1 GPU sweep, 0% boundary leakage).
    pub fn forward_slices(&self, seqs: &[&[u8]]) -> IceHierarchyTape {
        super::blueprint::icenet_pyramid_forward(self, seqs)
    }

    pub fn backward(
        &mut self,
        tape: &IceHierarchyTape,
        d_phrase_z0: &Buf,
        d_word_h_extra: Option<&Buf>,
        d_b2_toll_extra: Option<&Buf>,
    ) {
        self.backward_with_byte_extra(tape, d_phrase_z0, d_word_h_extra, d_b2_toll_extra, None);
    }

    pub fn backward_with_byte_extra(
        &mut self,
        tape: &IceHierarchyTape,
        d_phrase_z0: &Buf,
        d_word_h_extra: Option<&Buf>,
        d_b2_toll_extra: Option<&Buf>,
        d_byte_h_extra: Option<&Buf>,
    ) {
        let nb = tape.raw_bytes.len();
        let nw = tape.word_spans.len();
        let np = tape.phrase_spans.len();
        let mw = self.max_words_per_phrase;

        let d_phrase_pooled = backend::linear_backward(
            d_phrase_z0,
            &tape.phrase_pooled_d2,
            &self.w_proj_2to3,
            &mut self.g_w_proj_2to3,
            np,
            mw * self.d2,
            self.d3,
        );
        let (mut dh2, mut d_b2_logits) = phrase_slot_pack_gated_dev_bwd(
            &d_phrase_pooled,
            &tape.word_h,
            &tape.b2_logits_dev,
            &tape.p_starts_dev,
            &tape.p_lens_dev,
            &tape.phrase_spans,
            nw,
            mw,
            self.d2,
        );
        if let Some(dw_ext) = d_word_h_extra {
            dh2 = backend::axpy(&dh2, dw_ext, 1.0);
        }
        if let Some(db2_ext) = d_b2_toll_extra {
            d_b2_logits = backend::axpy(&d_b2_logits, db2_ext, 1.0);
        }
        let dh2_b2 = backend::linear_backward(
            &d_b2_logits,
            &tape.word_h,
            &self.w_bound2,
            &mut self.g_w_bound2,
            nw,
            self.d2,
            1,
        );
        dh2 = backend::axpy(&dh2, &dh2_b2, 1.0);

        for idx in (0..self.ice2_layers.len()).rev() {
            let lyr = &mut self.ice2_layers[idx];
            let h_mid = &tape.ice2_ffn_in[idx];
            let ab = &tape.ice2_ab[idx];
            let h_norm = backend::rmsnorm(h_mid, &lyr.rms_w, nw, self.d2, 1e-5);
            let act = backend::swiglu(ab, nw, lyr.inter);
            let d_act = backend::linear_backward(
                &dh2,
                &act,
                &lyr.w_down,
                &mut lyr.g_w_down,
                nw,
                lyr.inter,
                self.d2,
            );
            let d_ab = backend::swiglu_backward(ab, &d_act, nw, lyr.inter);
            let d_hnorm = backend::linear_backward(
                &d_ab,
                &h_norm,
                &lyr.w_up,
                &mut lyr.g_w_up,
                nw,
                self.d2,
                2 * lyr.inter,
            );
            let d_hmid_ffn = backend::rmsnorm_backward(
                h_mid,
                &lyr.rms_w,
                &d_hnorm,
                &mut lyr.g_rms_w,
                nw,
                self.d2,
                1e-5,
            );
            let d_hmid = backend::axpy(&dh2, &d_hmid_ffn, 1.0);
            let x_in = &tape.ice2_conv_in[idx];
            dh2 = seg_conv5_opt_bwd(
                x_in,
                &lyr.conv_w,
                &lyr.conv_scale,
                &d_hmid,
                &tape.seq_word_offs_dev,
                &tape.seq_word_offs,
                &mut lyr.g_conv_w,
                &mut lyr.g_conv_scale,
                nw,
                self.d2,
            );
        }

        let d_word_pooled = backend::linear_backward(
            &dh2,
            &tape.word_pooled_d1,
            &self.w_proj_1to2,
            &mut self.g_w_proj_1to2,
            nw,
            2 * self.d1,
            self.d2,
        );
        let (mut dh1, d_b1_logits) = word_pool2_gated_dev_bwd(
            &d_word_pooled,
            &tape.byte_h,
            &tape.b1_logits_dev,
            &tape.w_starts_dev,
            &tape.w_lens_dev,
            &tape.word_spans,
            nb,
            self.d1,
        );
        let dh1_b1 = backend::linear_backward(
            &d_b1_logits,
            &tape.byte_h,
            &self.w_bound1,
            &mut self.g_w_bound1,
            nb,
            self.d1,
            1,
        );
        dh1 = backend::axpy(&dh1, &dh1_b1, 1.0);
        if let Some(db_ext) = d_byte_h_extra {
            dh1 = backend::axpy(&dh1, db_ext, 1.0);
        }

        for idx in (0..self.ice1_layers.len()).rev() {
            let lyr = &mut self.ice1_layers[idx];
            let h_mid = &tape.ice1_ffn_in[idx];
            let ab = &tape.ice1_ab[idx];
            let h_norm = backend::rmsnorm(h_mid, &lyr.rms_w, nb, self.d1, 1e-5);
            let act = backend::swiglu(ab, nb, lyr.inter);
            let d_act = backend::linear_backward(
                &dh1,
                &act,
                &lyr.w_down,
                &mut lyr.g_w_down,
                nb,
                lyr.inter,
                self.d1,
            );
            let d_ab = backend::swiglu_backward(ab, &d_act, nb, lyr.inter);
            let d_hnorm = backend::linear_backward(
                &d_ab,
                &h_norm,
                &lyr.w_up,
                &mut lyr.g_w_up,
                nb,
                self.d1,
                2 * lyr.inter,
            );
            let d_hmid_ffn = backend::rmsnorm_backward(
                h_mid,
                &lyr.rms_w,
                &d_hnorm,
                &mut lyr.g_rms_w,
                nb,
                self.d1,
                1e-5,
            );
            let d_hmid = backend::axpy(&dh1, &d_hmid_ffn, 1.0);
            let x_in = &tape.ice1_conv_in[idx];
            dh1 = seg_conv5_opt_bwd(
                x_in,
                &lyr.conv_w,
                &lyr.conv_scale,
                &d_hmid,
                &tape.seq_byte_offs_dev,
                &tape.seq_byte_offs,
                &mut lyr.g_conv_w,
                &mut lyr.g_conv_scale,
                nb,
                self.d1,
            );
        }

        embed_dev_i32_bwd(
            &dh1,
            &tape.raw_byte_ids_dev,
            &tape.raw_bytes,
            &mut self.g_byte_emb_table,
            nb,
            self.d1,
        );
    }

    pub fn zero_grad(&mut self) {
        self.g_byte_emb_table.zero_fill();
        self.g_w_bound1.zero_fill();
        self.g_w_proj_1to2.zero_fill();
        self.g_w_bound2.zero_fill();
        self.g_w_proj_2to3.zero_fill();
        for l in &mut self.ice1_layers {
            l.g_rms_w.zero_fill();
            l.g_conv_w.zero_fill();
            l.g_conv_scale.zero_fill();
            l.g_w_up.zero_fill();
            l.g_w_down.zero_fill();
        }
        for l in &mut self.ice2_layers {
            l.g_rms_w.zero_fill();
            l.g_conv_w.zero_fill();
            l.g_conv_scale.zero_fill();
            l.g_w_up.zero_fill();
            l.g_w_down.zero_fill();
        }
    }

    pub fn collect_params<'a>(&'a mut self, out: &mut Vec<ParamGradRef<'a>>) {
        let d1 = self.d1;
        let d2 = self.d2;
        let d3 = self.d3;
        let mw = self.max_words_per_phrase;
        out.push(ParamGradRef {
            w: &mut self.byte_emb_table,
            g: &mut self.g_byte_emb_table,
            rows: 256,
            cols: d1,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.w_bound1,
            g: &mut self.g_w_bound1,
            rows: 1,
            cols: d1,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.w_proj_1to2,
            g: &mut self.g_w_proj_1to2,
            rows: d2,
            cols: 2 * d1,
            kind: ParamKind::DenseMatrix,
        });
        out.push(ParamGradRef {
            w: &mut self.w_bound2,
            g: &mut self.g_w_bound2,
            rows: 1,
            cols: d2,
            kind: ParamKind::VectorAdamW,
        });
        out.push(ParamGradRef {
            w: &mut self.w_proj_2to3,
            g: &mut self.g_w_proj_2to3,
            rows: d3,
            cols: mw * d2,
            kind: ParamKind::DenseMatrix,
        });
        for l in &mut self.ice1_layers {
            let inter = l.inter;
            out.push(ParamGradRef {
                w: &mut l.w_up,
                g: &mut l.g_w_up,
                rows: 2 * inter,
                cols: d1,
                kind: ParamKind::DenseMatrix,
            });
            out.push(ParamGradRef {
                w: &mut l.w_down,
                g: &mut l.g_w_down,
                rows: d1,
                cols: inter,
                kind: ParamKind::DenseMatrix,
            });
            out.push(ParamGradRef {
                w: &mut l.rms_w,
                g: &mut l.g_rms_w,
                rows: 1,
                cols: d1,
                kind: ParamKind::VectorAdamW,
            });
            out.push(ParamGradRef {
                w: &mut l.conv_w,
                g: &mut l.g_conv_w,
                rows: 5,
                cols: d1,
                kind: ParamKind::VectorAdamW,
            });
            out.push(ParamGradRef {
                w: &mut l.conv_scale,
                g: &mut l.g_conv_scale,
                rows: 1,
                cols: d1,
                kind: ParamKind::VectorAdamW,
            });
        }
        for l in &mut self.ice2_layers {
            let inter = l.inter;
            out.push(ParamGradRef {
                w: &mut l.w_up,
                g: &mut l.g_w_up,
                rows: 2 * inter,
                cols: d2,
                kind: ParamKind::DenseMatrix,
            });
            out.push(ParamGradRef {
                w: &mut l.w_down,
                g: &mut l.g_w_down,
                rows: d2,
                cols: inter,
                kind: ParamKind::DenseMatrix,
            });
            out.push(ParamGradRef {
                w: &mut l.rms_w,
                g: &mut l.g_rms_w,
                rows: 1,
                cols: d2,
                kind: ParamKind::VectorAdamW,
            });
            out.push(ParamGradRef {
                w: &mut l.conv_w,
                g: &mut l.g_conv_w,
                rows: 5,
                cols: d2,
                kind: ParamKind::VectorAdamW,
            });
            out.push(ParamGradRef {
                w: &mut l.conv_scale,
                g: &mut l.g_conv_scale,
                rows: 1,
                cols: d2,
                kind: ParamKind::VectorAdamW,
            });
        }
    }
}

pub fn run_gate_g4_0(cfg: &Galois04Config) -> GateReport {
    let t0 = Instant::now();
    let mut rng = Rng::new(0x0400_2026);
    let mut enc = HierarchicalIceEncoder::new(cfg, &mut rng);
    let sample = load_open_utf8_sample(4096, 0);
    let tape = enc.forward(&sample);

    // 1. Verify contiguous coverage & UTF-8 codepoint safety across EVERY WordSpan and PhraseSpan
    let mut covered_b = 0usize;
    let mut utf8_ok = true;
    for ws in &tape.word_spans {
        if ws.byte_start != covered_b || ws.byte_len == 0 || ws.byte_len > cfg.de_ice1_max_bytes {
            utf8_ok = false;
            break;
        }
        if std::str::from_utf8(&sample[ws.byte_start..ws.byte_start + ws.byte_len]).is_err() {
            utf8_ok = false;
            break;
        }
        covered_b += ws.byte_len;
    }
    if covered_b != sample.len() {
        utf8_ok = false;
    }

    let mut covered_w = 0usize;
    for ps in &tape.phrase_spans {
        if ps.word_start != covered_w || ps.word_len == 0 || ps.word_len > cfg.de_ice2_max_words {
            utf8_ok = false;
            break;
        }
        if std::str::from_utf8(&sample[ps.byte_start..ps.byte_start + ps.byte_len]).is_err() {
            utf8_ok = false;
            break;
        }
        covered_w += ps.word_len;
    }
    if covered_w != tape.word_spans.len() {
        utf8_ok = false;
    }

    // 2. Verify multi-sequence batch boundary isolation (0% cross-document word/phrase spans & identical counts)
    let sample2 = load_open_utf8_sample(1024, 4096);
    let tape_b = enc.forward_slices(&[&sample, &sample2]);
    let batch_isolated =
        tape_b.n_seqs == 2 && tape_b.seq_phrase_offs[1] as usize == tape.phrase_spans.len();

    let nb = sample.len() as f32;
    let nw = tape.word_spans.len() as f32;
    let np = tape.phrase_spans.len() as f32;
    let bytes_per_word = nb / nw.max(1.0);
    let words_per_phrase = nw / np.max(1.0);
    let bytes_per_phrase = nb / np.max(1.0);

    // 3. Verify backward gradient health on multi-sequence batch
    let dz0 = rng.normal_buf(tape_b.phrase_spans.len() * cfg.d3_phrase, 0.1);
    enc.zero_grad();
    enc.backward(&tape_b, &dz0, None, None);
    let g_proj_norm: f32 = enc
        .g_w_proj_2to3
        .to_vec()
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();
    let g_emb_norm: f32 = enc
        .g_byte_emb_table
        .to_vec()
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();
    let g_b1_norm: f32 = enc
        .g_w_bound1
        .to_vec()
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();
    let g_b2_norm: f32 = enc
        .g_w_bound2
        .to_vec()
        .iter()
        .map(|x| x * x)
        .sum::<f32>()
        .sqrt();
    backend::sync();

    let passed = utf8_ok
        && batch_isolated
        && (2.5..=8.0).contains(&bytes_per_word)
        && (1.8..=4.5).contains(&words_per_phrase)
        && bytes_per_phrase >= 7.0
        && g_proj_norm.is_finite()
        && g_proj_norm > 0.0
        && g_emb_norm.is_finite()
        && g_emb_norm > 0.0
        && g_b1_norm.is_finite()
        && g_b1_norm > 0.0
        && g_b2_norm.is_finite()
        && g_b2_norm > 0.0;

    GateReport {
        gate_id: "G4-0",
        title: "2-Stage ICENet Compression & Boundary",
        passed,
        metrics_summary: format!(
            "{}B -> {}w ({:.2} B/w) -> {}p ({:.2} w/p, {:.2} B/phrase = {:.2}x Trunk reduction), utf8_ok={}, batch_iso={}",
            sample.len(),
            tape.word_spans.len(),
            bytes_per_word,
            tape.phrase_spans.len(),
            words_per_phrase,
            bytes_per_phrase,
            bytes_per_phrase / 4.0,
            utf8_ok,
            batch_isolated
        ),
        elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
    }
}
