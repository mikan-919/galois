//! Shared data structures, open-corpus test loaders, and memory layout contracts across Galois-04.

use std::fs::File;
use std::io::Read;

use crate::backend::Buf;

/// Contiguous UTF-8 word span produced by `ICE 1` (always aligned to UTF-8 codepoint boundaries).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WordSpan {
    pub byte_start: usize,
    pub byte_len: usize,
}

/// Contiguous phrase/clause span produced by `ICE 2` (`1..=de_ice2_max_words` words).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhraseSpan {
    pub word_start: usize,
    pub word_len: usize,
    pub byte_start: usize,
    pub byte_len: usize,
}

/// Forward activation & segmentation tape emitted by 2-Stage Hierarchical ICENet (`ICE 1 -> ICE 2`).
/// Supports `n_seqs >= 1` packed sequences with strict per-sequence boundary isolation.
pub struct IceHierarchyTape {
    pub n_seqs: usize,
    pub raw_bytes: Vec<u8>,
    pub word_spans: Vec<WordSpan>,
    pub phrase_spans: Vec<PhraseSpan>,
    pub seq_byte_offs: Vec<i32>,
    pub seq_word_offs: Vec<i32>,
    pub seq_phrase_offs: Vec<i32>,
    pub byte_seq_ids: Vec<i32>,
    pub word_seq_ids: Vec<i32>,
    pub phrase_seq_ids: Vec<i32>,
    pub byte_phrase_ids: Vec<i32>,
    pub word_phrase_ids: Vec<i32>,
    pub phrase_chunk_ids: Vec<i32>,
    pub phrase_chunk_pos: Vec<i32>,
    pub phrase_pred_ids: Vec<i32>,
    pub word_pred_phrase_ids: Vec<i32>,
    pub total_wy_chunks: usize,
    pub seq_byte_offs_dev: Buf,
    pub seq_word_offs_dev: Buf,
    pub seq_phrase_offs_dev: Buf,
    pub seq_chunk_offs_dev: Buf,
    pub byte_seq_ids_dev: Buf,
    pub word_seq_ids_dev: Buf,
    pub phrase_seq_ids_dev: Buf,
    pub byte_phrase_ids_dev: Buf,
    pub word_phrase_ids_dev: Buf,
    pub phrase_chunk_ids_dev: Buf,
    pub phrase_chunk_pos_dev: Buf,
    pub word_pred_phrase_ids_dev: Buf,
    pub w_starts_dev: Buf,
    pub w_lens_dev: Buf,
    pub p_starts_dev: Buf,
    pub p_lens_dev: Buf,
    pub raw_byte_ids_dev: Buf,
    pub prev_byte_ids_dev: Buf,
    pub identity_phrase_ids_dev: Buf,
    pub byte_emb: Buf,
    pub ice1_conv_in: Vec<Buf>,
    pub ice1_ffn_in: Vec<Buf>,
    pub ice1_ab: Vec<Buf>,
    /// `[n_bytes, d1_byte]`
    pub byte_h: Buf,
    /// `[n_bytes]` boundary logits `w_bound1 @ byte_h`
    pub b1_logits_dev: Buf,
    /// `[n_words, 2 * d1_byte]` (`[mean_pool, gated_end_byte]`)
    pub word_pooled_d1: Buf,
    pub ice2_conv_in: Vec<Buf>,
    pub ice2_ffn_in: Vec<Buf>,
    pub ice2_ab: Vec<Buf>,
    /// `[n_words, d2_word]`
    pub word_h: Buf,
    /// `[n_words]` boundary logits `w_bound2 @ word_h`
    pub b2_logits_dev: Buf,
    /// `[n_phrases, max_words * d2_word]` slot-preserving packed phrase words
    pub phrase_pooled_d2: Buf,
    /// `[n_phrases, d3_phrase]` — initial phrase fiber `z^{(0)}` entering Recurrent Trunk.
    pub phrase_z0: Buf,
}

/// `O(1)` Constant-Memory Context Whiteboard `S` (`n_seqs` independent streams × `n_heads` matrices of `[head_dim, head_dim]`).
///
/// Row-major `[v_idx, k_idx]` per `(seq_id, head h)`:
/// - Readout: `mem_out_h = S_{seq_id, h} @ q_h`
/// - Old-value probe: `old_v_h = (alpha * S_{seq_id, h}) @ k_h`
/// - Delta update: `S_{seq_id, h} <- alpha * S_{seq_id, h} + beta * (v_h - old_v_h) * k_h^T`
pub struct WhiteboardBank {
    pub n_seqs: usize,
    pub n_heads: usize,
    pub head_dim: usize,
    pub s_f32: Buf,
    pub s_bf16_packed: Buf,
}

impl WhiteboardBank {
    pub fn new_zeros(n_heads: usize, head_dim: usize) -> Self {
        Self::new_batched_zeros(1, n_heads, head_dim)
    }

    pub fn new_batched_zeros(n_seqs: usize, n_heads: usize, head_dim: usize) -> Self {
        let ns = n_seqs.max(1);
        let elems = ns * n_heads * head_dim * head_dim;
        let packed_f32_words = elems.div_ceil(2);
        Self {
            n_seqs: ns,
            n_heads,
            head_dim,
            s_f32: Buf::zeros(elems),
            s_bf16_packed: Buf::zeros(packed_f32_words),
        }
    }

    /// Constant `O(1)` per-stream BF16 state footprint in bytes (`16 * 64 * 64 * 2 = 131_072` B = `128 KiB`).
    pub fn bf16_state_bytes(&self) -> usize {
        self.n_heads * self.head_dim * self.head_dim * 2
    }

    pub fn reset(&mut self) {
        self.s_f32.zero_fill();
        self.s_bf16_packed.zero_fill();
    }
}

/// Fast device-to-device `Buf` clone (avoids PCIe `D2H` + `H2D` roundtrip of `Buf::from_slice(&x.to_vec())`).
#[inline]
pub fn clone_buf_d2d(src: &Buf) -> Buf {
    let mut dst = Buf::uninit(src.len());
    dst.copy_range_from(0, src, 0, src.len());
    dst
}

/// Uploads non-negative `i32` index slices into a `4-byte/elem` device `Buf` (`as_ptr() as *const i32`).
#[inline]
pub fn i32_slice_to_buf(xs: &[i32]) -> Buf {
    let words: Vec<f32> = xs.iter().map(|&v| f32::from_bits(v as u32)).collect();
    Buf::from_slice(&words)
}

/// Explicit parameter category for deterministic optimizer assignment (`blueprint::optimizer_routing`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ParamKind {
    /// Standard 2D projection/FFN matrix (`min(rows, cols) >= 16` -> `8 B/param` V-Free `RC-Muon`).
    DenseMatrix,
    /// Grouped 2D expert bank (`n_groups = n_routed_experts`, independent Newton-Schulz per expert).
    RoutedExperts { n_groups: usize },
    /// Embedding table, 1D RMSNorm/bias/gate, depthwise conv kernel, or small router/head projection (`AdamW`).
    VectorAdamW,
}

/// Matrix/vector parameter descriptor `(master_f32, grad_f32, rows, cols, kind)` for V-Free RC-Muon / AdamW.
pub struct ParamGradRef<'a> {
    pub w: &'a mut Buf,
    pub g: &'a mut Buf,
    pub rows: usize,
    pub cols: usize,
    pub kind: ParamKind,
}

/// Standardized verification gate report (`G4-0..G4-6`).
#[derive(Clone, Debug)]
pub struct GateReport {
    pub gate_id: &'static str,
    pub title: &'static str,
    pub passed: bool,
    pub metrics_summary: String,
    pub elapsed_ms: f64,
}

impl GateReport {
    pub fn print_line(&self) {
        let tag = if self.passed { "PASS" } else { "FAIL" };
        println!(
            "  [{tag}] {:<4} ({:>6.1} ms) {} — {}",
            self.gate_id, self.elapsed_ms, self.title, self.metrics_summary
        );
    }
}

/// Loads a UTF-8 codepoint-aligned slice from the open-licensed heldout lock if available,
/// or generates a deterministic programmatic multi-script UTF-8 buffer (`0.0%` closed-LLM text).
pub fn load_open_utf8_sample(target_bytes: usize, offset_bytes: usize) -> Vec<u8> {
    let lock_path = "data/galois_03/eval_locks/heldout_hd_mix_val.utf8";
    if let Ok(mut f) = File::open(lock_path) {
        let mut raw = vec![0u8; offset_bytes + target_bytes + 8];
        if let Ok(n) = f.read(&mut raw) {
            if n > offset_bytes + 32 {
                let mut st = offset_bytes;
                while st < n && (raw[st] & 0xC0) == 0x80 {
                    st += 1;
                }
                let mut en = (st + target_bytes).min(n);
                while en > st && en < n && (raw[en] & 0xC0) == 0x80 {
                    en -= 1;
                }
                if let Ok(valid) = std::str::from_utf8(&raw[st..en]) {
                    if !valid.is_empty() {
                        return valid.as_bytes().to_vec();
                    }
                }
            }
        }
    }
    // Deterministic programmatic multi-script UTF-8 stream (ASCII code + math + Unicode Hiragana/CJK ranges)
    let mut s = String::with_capacity(target_bytes + 64);
    let mut k: u32 = (offset_bytes as u32).wrapping_add(1);
    while s.len() < target_bytes {
        let c_hira = char::from_u32(0x3042 + (k % 50)).unwrap_or('あ');
        let c_kanji = char::from_u32(0x4E00 + ((k * 17) % 200)).unwrap_or('一');
        s.push_str(&format!(
            "fn f_{} (x: i32) -> i32 {{ x + {} }} {}{}{} = {};\n",
            k % 97,
            (k * 7) % 31,
            c_hira,
            c_kanji,
            c_hira,
            k % 13
        ));
        k = k.wrapping_add(1);
    }
    let mut end = target_bytes.min(s.len());
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    s.as_bytes()[..end].to_vec()
}
