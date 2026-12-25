//! IME span-masked causal training utilities, synthetic micro stream builder,
//! UTF-8 DFA validity checker, and WSD LR schedule.

use std::fs;
use std::path::Path;

/// IME control delimiter: starts romaji/kana input keystroke span (`0x1C`).
pub const BYTE_IN: u8 = 0x1C;
/// IME control delimiter: ends input span and starts UTF-8 target candidate span (`0x1D`).
pub const BYTE_OUT: u8 = 0x1D;
/// IME control delimiter: ends and commits UTF-8 target span (`0x1E`).
pub const BYTE_COMMIT: u8 = 0x1E;
/// IME control delimiter: requests alternative conversion candidate (`0x1F`).
pub const BYTE_ALT: u8 = 0x1F;

/// Builds a per-byte cross-entropy loss mask for a stream containing
/// `<IN> keys <OUT> utf8_target <COMMIT>` segments.
///
/// - Bytes inside `<IN> ..= <OUT>` drive causal state transitions with loss weight `0.0`.
/// - Target bytes strictly after `<OUT>` up to and including `<COMMIT>` receive `1.0`.
/// - Raw pretraining fallback: if a sequence contains no `BYTE_OUT` (`0x1D`),
///   every byte receives weight `1.0`.
pub fn build_ime_span_loss_mask(bytes: &[u8]) -> Vec<f32> {
    if bytes.is_empty() {
        return Vec::new();
    }
    if !bytes.contains(&BYTE_OUT) {
        return vec![1.0f32; bytes.len()];
    }

    let mut mask = vec![0.0f32; bytes.len()];
    let mut in_target = false;
    for (i, &b) in bytes.iter().enumerate() {
        if b == BYTE_IN {
            in_target = false;
            mask[i] = 0.0;
        } else if b == BYTE_OUT {
            in_target = true;
            mask[i] = 0.0;
        } else if in_target {
            mask[i] = 1.0;
            if b == BYTE_COMMIT {
                in_target = false;
            }
        } else {
            mask[i] = 0.0;
        }
    }
    mask
}

/// Normalizes a loss mask so active weights sum to `1.0` (returns `(weights, active_sum)`).
pub fn normalize_loss_weights(mask: &[f32]) -> (Vec<f32>, f32) {
    let active_sum: f32 = mask.iter().copied().sum();
    if active_sum <= 0.0 {
        return (vec![0.0; mask.len()], 0.0);
    }
    let inv = 1.0 / active_sum;
    (mask.iter().map(|&m| m * inv).collect(), active_sum)
}

/// Encodes a single `<IN>{keys}<OUT>{target}<COMMIT>` IME record.
pub fn encode_ime_record(keys: &str, target: &str) -> Vec<u8> {
    let mut out = Vec::with_capacity(keys.len() + target.len() + 3);
    out.push(BYTE_IN);
    out.extend_from_slice(keys.as_bytes());
    out.push(BYTE_OUT);
    out.extend_from_slice(target.as_bytes());
    out.push(BYTE_COMMIT);
    out
}

/// Builds a repeated synthetic `.hcstream` micro byte stream of at least `min_bytes`.
pub fn build_synthetic_micro_stream(pairs: &[(&str, &str)], min_bytes: usize) -> Vec<u8> {
    let default_pairs = [
        ("kntw", "こんにちは"),
        ("tky", "東京"),
        ("nhng", "日本語"),
        ("imfk", "今福"),
    ];
    let src = if pairs.is_empty() {
        &default_pairs[..]
    } else {
        pairs
    };
    let mut stream = Vec::with_capacity(min_bytes.max(64));
    while stream.len() < min_bytes {
        for &(k, t) in src {
            stream.extend_from_slice(&encode_ime_record(k, t));
        }
    }
    stream
}

/// Warmup-Stable-Decay (WSD) learning rate schedule.
#[derive(Clone, Copy, Debug)]
pub struct WsdSchedule {
    pub peak_lr: f32,
    pub min_lr: f32,
    pub total_steps: usize,
    pub warmup_steps: usize,
    pub decay_steps: usize,
}

impl WsdSchedule {
    pub fn new(peak_lr: f32, total_steps: usize) -> Self {
        let warmup_steps = (total_steps / 10).max(1).min(total_steps.max(1));
        let decay_steps = (total_steps / 5).max(1).min(total_steps.max(1));
        Self {
            peak_lr,
            min_lr: peak_lr * 0.1,
            total_steps: total_steps.max(1),
            warmup_steps,
            decay_steps,
        }
    }

    pub fn lr_at(&self, step: usize) -> f32 {
        if step < self.warmup_steps {
            let frac = (step as f32 + 1.0) / (self.warmup_steps as f32);
            return self.peak_lr * frac;
        }
        let decay_start = self.total_steps.saturating_sub(self.decay_steps);
        if step < decay_start {
            return self.peak_lr;
        }
        let prog = ((step - decay_start) as f32 / (self.decay_steps.max(1) as f32)).clamp(0.0, 1.0);
        self.peak_lr + (self.min_lr - self.peak_lr) * prog
    }
}

/// RFC-3629 UTF-8 state validator used during greedy `convert` decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct Utf8Dfa {
    state: u8,
}

impl Utf8Dfa {
    /// Returns true if `byte` is a legal RFC-3629 transition (or `BYTE_COMMIT` at codepoint boundary).
    pub fn allows(&self, byte: u8) -> bool {
        self.next_state(byte).is_some()
    }

    fn next_state(&self, b: u8) -> Option<u8> {
        if self.state == 0 {
            if b == BYTE_COMMIT || matches!(b, 0x09 | 0x0A | 0x20..=0x7E) {
                return Some(0);
            }
            if b < 0x80 {
                return None;
            }
        }
        let ns = crate::shared::utf8_dfa::UTF8_TRANSITIONS
            .get(self.state as usize)
            .and_then(|row| row.get(b as usize))
            .copied()
            .unwrap_or(-1);
        (ns >= 0).then_some(ns as u8)
    }

    pub fn is_boundary(&self) -> bool {
        self.state == 0
    }

    pub fn step(&mut self, byte: u8) -> Result<(), String> {
        match self.next_state(byte) {
            Some(ns) => {
                self.state = ns;
                Ok(())
            }
            None => Err(format!(
                "invalid UTF-8 DFA transition: state={} byte=0x{:02x}",
                self.state, byte
            )),
        }
    }
}

/// Training hyperparameters for `train-ime`.
#[derive(Clone, Debug)]
pub struct TrainImeConfig {
    pub preset: String,
    pub data_path: Option<String>,
    pub warm_start_g03: Option<String>,
    pub warm_start_g02: Option<String>,
    pub steps: usize,
    pub batch: usize,
    pub seq_bytes: usize,
    pub lr: f32,
    pub wd: f32,
    pub grad_clip: f32,
    pub ckpt_path: Option<String>,
    pub export_hcpt_path: Option<String>,
    pub dtype: String,
}

impl Default for TrainImeConfig {
    fn default() -> Self {
        Self {
            preset: "micro-gradcheck".to_string(),
            data_path: None,
            warm_start_g03: None,
            warm_start_g02: None,
            steps: 50,
            batch: 4,
            seq_bytes: 256,
            lr: 1.0e-3,
            wd: 0.05,
            grad_clip: 1.0,
            ckpt_path: None,
            export_hcpt_path: None,
            dtype: "bf16".to_string(),
        }
    }
}

/// Loads `.hcstream` or `.utf8` corpus bytes, falling back to a synthetic micro stream if `path` is `None`.
pub fn load_corpus_or_synthetic(path: Option<&str>, min_bytes: usize) -> Result<Vec<u8>, String> {
    match path {
        Some(p) => {
            let bytes = fs::read(Path::new(p))
                .map_err(|e| format!("failed to read corpus '{}': {}", p, e))?;
            if bytes.is_empty() {
                return Err(format!("corpus '{}' is empty", p));
            }
            Ok(bytes)
        }
        None => Ok(build_synthetic_micro_stream(&[], min_bytes)),
    }
}

/// Advances `idx` forward to the next `<IN>` (`0x1C`) record start if one appears within 512 bytes,
/// falling back to a UTF-8 codepoint boundary for raw UTF-8 corpora.
fn align_record_or_utf8_start(corpus: &[u8], idx: usize) -> usize {
    let n = corpus.len();
    if n == 0 {
        return 0;
    }
    let base = idx % n;
    let scan_limit = n.min(512);
    for off in 0..scan_limit {
        let p = (base + off) % n;
        if corpus[p] == BYTE_IN {
            return p;
        }
    }
    align_utf8_start(corpus, base)
}

/// Advances `idx` forward to a UTF-8 / record boundary so batch slices never start mid-codepoint.
fn align_utf8_start(corpus: &[u8], mut idx: usize) -> usize {
    let n = corpus.len();
    if n == 0 {
        return 0;
    }
    idx %= n;
    for _ in 0..4 {
        let b = corpus[idx];
        if !(0x80..=0xBF).contains(&b) {
            return idx;
        }
        idx = (idx + 1) % n;
    }
    idx
}

/// Trims trailing incomplete multi-byte UTF-8 lead/continuation bytes so every batch slice is valid UTF-8.
fn trim_incomplete_utf8_tail(seq: &mut Vec<u8>) {
    while !seq.is_empty() {
        if std::str::from_utf8(seq).is_ok() {
            return;
        }
        seq.pop();
    }
}

/// Samples a UTF-8-clean, `<IN>`-record-aligned batch of `batch` sequences uniformly across `corpus`.
/// - On `2/3` of steps (`step % 3 != 2`), extracts single standalone `<IN>{keys}<OUT>{target}<COMMIT>`
///   records at byte `0` so fresh-session IME conversion and `<COMMIT>` termination train at exact `pos = 0`.
/// - On `1/3` of steps (`step % 3 == 2`), packs multi-clause chains up to `seq_bytes` ending cleanly on
///   `<COMMIT>` so cross-clause context and delayed `U-MES-KV` copy train simultaneously.
pub fn sample_ime_batch(
    corpus: &[u8],
    step: usize,
    batch: usize,
    seq_bytes: usize,
) -> (Vec<Vec<u8>>, Vec<f32>, f32) {
    let n = corpus.len().max(1);
    let mut seqs = Vec::with_capacity(batch);
    let mut raw_masks = Vec::with_capacity(batch);
    let mut total_active = 0.0f32;
    let single_clause_mode = (step % 3) != 2;

    for b in 0..batch {
        let mix = (step as u64)
            .wrapping_add(1)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15)
            .wrapping_add(
                (b as u64)
                    .wrapping_add(1)
                    .wrapping_mul(0xBF58_476D_1CE4_E5B9),
            );
        let raw_start = ((mix >> 11) as usize) % n;
        let start = align_record_or_utf8_start(corpus, raw_start);

        let mut seq = Vec::with_capacity(seq_bytes);
        let mut cur = start;
        while seq.len() < seq_bytes {
            let take = (n - cur).min(seq_bytes - seq.len());
            seq.extend_from_slice(&corpus[cur..cur + take]);
            cur = 0;
        }
        trim_incomplete_utf8_tail(&mut seq);

        if seq.first() == Some(&BYTE_IN) {
            if single_clause_mode {
                if let Some(cpos) = seq.iter().position(|&x| x == BYTE_COMMIT) {
                    seq.truncate(cpos + 1);
                }
            } else if let Some(last_commit) = seq.iter().rposition(|&x| x == BYTE_COMMIT) {
                if last_commit >= 8 {
                    seq.truncate(last_commit + 1);
                }
            }
        }

        if seq.is_empty() {
            seq = encode_ime_record("kntw", "こんにちは");
        }
        let mut m = build_ime_span_loss_mask(&seq);
        let active: f32 = m.iter().copied().sum();
        if active <= 0.0 {
            m.fill(1.0);
        }
        total_active += m.iter().copied().sum::<f32>();
        seqs.push(seq);
        raw_masks.push(m);
    }

    let inv = if total_active > 0.0 {
        1.0 / total_active
    } else {
        0.0
    };
    let mut flat_weights = Vec::with_capacity(batch * seq_bytes);
    for m in raw_masks {
        for w in m {
            flat_weights.push(w * inv);
        }
    }
    (seqs, flat_weights, total_active)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ime_span_loss_mask_exact() {
        let rec = encode_ime_record("kntw", "こんにちは");
        let mask = build_ime_span_loss_mask(&rec);
        assert_eq!(mask.len(), rec.len());
        assert!(mask[..6].iter().all(|&m| m == 0.0));
        assert!(mask[6..].iter().all(|&m| m == 1.0));
        let (weights, active) = normalize_loss_weights(&mask);
        assert!((active - 16.0).abs() < 1e-6);
        let sum: f32 = weights.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_raw_fallback_all_ones() {
        let raw = "日本語テキスト".as_bytes();
        let mask = build_ime_span_loss_mask(raw);
        assert_eq!(mask.len(), raw.len());
        assert!(mask.iter().all(|&m| m == 1.0));
    }

    #[test]
    fn test_synthetic_stream_and_rfc3629_utf8_dfa() {
        let stream = build_synthetic_micro_stream(&[("kntw", "こんにちは")], 128);
        assert!(stream.len() >= 128);
        assert_eq!(stream[0], BYTE_IN);
        assert!(stream.contains(&BYTE_OUT));
        assert!(stream.contains(&BYTE_COMMIT));

        let mut dfa = Utf8Dfa::default();
        for &b in "こんにちは".as_bytes() {
            assert!(dfa.allows(b));
            dfa.step(b).unwrap();
        }
        assert!(dfa.is_boundary());
        assert!(dfa.allows(BYTE_COMMIT));
        assert!(!dfa.allows(0x80));
        assert!(!dfa.allows(0xC0));
        assert!(!dfa.allows(0xF5));
    }

    #[test]
    fn test_sample_ime_batch_utf8_aligned() {
        let stream = build_synthetic_micro_stream(&[], 512);
        let (seqs, flat_w, active) = sample_ime_batch(&stream, 3, 4, 96);
        assert_eq!(seqs.len(), 4);
        assert!(active > 0.0);
        let total_len: usize = seqs.iter().map(|s| s.len()).sum();
        assert_eq!(flat_w.len(), total_len);
        for s in &seqs {
            assert!(std::str::from_utf8(s).is_ok());
        }
        let sum: f32 = flat_w.iter().sum();
        assert!((sum - 1.0).abs() < 1e-4);
    }
}
