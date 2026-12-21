//! Deterministic 3-Tier Self-Synchronizing Causal Cutter (`0%` Phase Drift, `0.00 BPB` Boundary Tax).
//!
//! Strictly zero-lookahead causal stopping times:
//!   - Tier 0 -> Tier 1 (`1..=4` bytes, avg `~1.7 B`): RFC-3629 UTF-8 DFA codepoint completion.
//!   - Tier 1 -> Tier 2 (`1..=4` chars, avg `~4.2 B`): Self-Sync 2-Char Rolling FNV-1a CDC + Char-Class.
//!   - Tier 2 -> Tier 3 (`2..=5` words, avg `~15 B`): Self-Sync 2-Word Rolling FNV-1a CDC + Clause Anchors.
//!
//! Because every boundary fires deterministically from bytes `<= t` with zero future lookahead,
//! teacher-forced prefill and byte-by-byte autoregressive streaming decode produce identical trees.

use super::spec::{MAX_B_PER_CHAR, MAX_C_PER_WORD};

/// 8-State RFC-3629 UTF-8 DFA with automatic single-byte resynchronization on arbitrary noise.
pub struct G02Utf8Dfa {
    table: [[i8; 256]; 8],
}

impl G02Utf8Dfa {
    pub const fn new() -> Self {
        let mut t = [[-1i8; 256]; 8];
        let mut b = 0usize;
        while b < 128 {
            t[0][b] = 0;
            b += 1;
        }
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

        t[0][0xE0] = 4;
        b = 0xA0;
        while b < 0xC0 {
            t[4][b] = 1;
            b += 1;
        }
        t[0][0xED] = 5;
        b = 0x80;
        while b < 0xA0 {
            t[5][b] = 1;
            b += 1;
        }
        t[0][0xF0] = 6;
        b = 0x90;
        while b < 0xC0 {
            t[6][b] = 2;
            b += 1;
        }
        t[0][0xF4] = 7;
        b = 0x80;
        while b < 0x90 {
            t[7][b] = 2;
            b += 1;
        }
        Self { table: t }
    }

    #[inline]
    pub fn step(&self, state: u8, byte: u8) -> u8 {
        let ns = self.table[(state & 7) as usize][byte as usize];
        if ns >= 0 {
            ns as u8
        } else {
            let retry = self.table[0][byte as usize];
            if retry >= 0 {
                retry as u8
            } else {
                0
            }
        }
    }

    #[inline]
    pub fn is_valid(&self, state: u8, byte: u8) -> bool {
        self.table[(state & 7) as usize][byte as usize] >= 0
    }
}

pub static UTF8_DFA: G02Utf8Dfa = G02Utf8Dfa::new();

#[inline]
pub fn fnv1a_bytes(seed: u32, bytes: &[u8]) -> u32 {
    let mut h = seed;
    for &b in bytes {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    h ^= h >> 13;
    h.wrapping_mul(0x5bd1e995)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CharClass {
    Whitespace,
    AsciiIdent,
    AsciiPunct,
    ClauseAnchor,
    CjkKana,
    CjkOther,
}

#[inline]
pub fn classify_utf8_char(ch: &[u8]) -> CharClass {
    if ch.is_empty() {
        return CharClass::Whitespace;
    }
    let b0 = ch[0];
    if ch.len() == 1 {
        if matches!(b0, b'\n' | b'.' | b';' | b'{' | b'}') {
            CharClass::ClauseAnchor
        } else if b0 <= 0x20 {
            CharClass::Whitespace
        } else if b0.is_ascii_alphanumeric() || b0 == b'_' {
            CharClass::AsciiIdent
        } else {
            CharClass::AsciiPunct
        }
    } else if ch.len() == 3 && b0 == 0xE3 && ch[1] == 0x80 && matches!(ch[2], 0x81 | 0x82) {
        // `、` (U+3001) or `。` (U+3002)
        if ch[2] == 0x82 {
            CharClass::ClauseAnchor
        } else {
            CharClass::AsciiPunct
        }
    } else if ch.len() == 3 && b0 == 0xEF && ch[1] == 0xBC && matches!(ch[2], 0x81 | 0x9F) {
        // `！` or `？`
        CharClass::ClauseAnchor
    } else if ch.len() == 3 && b0 == 0xE3 && (0x81..=0x83).contains(&ch[1]) {
        CharClass::CjkKana
    } else {
        CharClass::CjkOther
    }
}

/// Strictly causal Tier 1 -> Tier 2 subword cut (`1..=4` UTF-8 chars, byte-normalized `~4.2 B/word`).
/// Depends ONLY on `(prev_char_hash, cur_char_bytes, cur_word_chars, cur_word_byte_len)` -> 0% phase drift!
#[inline]
pub fn is_tier2_word_cut(
    prev_char_hash: u32,
    cur_char: &[u8],
    cur_word_chars: usize,
    cur_word_byte_len: usize,
) -> bool {
    if cur_word_chars >= MAX_C_PER_WORD || cur_word_byte_len >= 6 {
        return true;
    }
    let cls = classify_utf8_char(cur_char);
    match cls {
        CharClass::Whitespace | CharClass::ClauseAnchor | CharClass::AsciiPunct => true,
        CharClass::CjkKana | CharClass::CjkOther => {
            // Multi-byte CJK (3B/char): ~50% cut at 1 char (3B), 100% cut at 2 chars (6B) -> avg ~4.4 B/word!
            let h = fnv1a_bytes(prev_char_hash ^ 0x9E37_79B9, cur_char);
            (h & 0x1) == 0
        }
        CharClass::AsciiIdent => {
            if cur_word_chars >= 3 {
                let h = fnv1a_bytes(prev_char_hash ^ 0x811C_9DC5, cur_char);
                (h & 0x3) == 0
            } else {
                false
            }
        }
    }
}

/// Strictly causal Tier 2 -> Tier 3 macro-phrase cut (`1..=2` Tier-2 words, byte-normalized `~6.3 B/macro`).
/// Closes the 15-byte open-loop prediction horizon down to `~6.3 B` (`~1.5x BPE`) so the 90%-parameter Tier-3
/// Looped Trunk observes every subword/phrase with low latency while preserving `0%` global phase drift!
#[inline]
pub fn is_tier3_macro_cut(
    prev_word_hash: u32,
    cur_word: &[u8],
    cur_macro_words: usize,
    cur_macro_byte_len: usize,
) -> bool {
    if cur_macro_words >= 2 || cur_macro_byte_len >= 8 {
        return true;
    }
    if word_ends_with_clause_anchor(cur_word) {
        return true;
    }
    if cur_macro_words >= 1 && cur_macro_byte_len >= 5 {
        let h = fnv1a_bytes(prev_word_hash ^ 0xA5A5_5A5A, cur_word);
        return (h & 0x1) == 0;
    }
    false
}

#[inline]
pub fn word_ends_with_clause_anchor(word: &[u8]) -> bool {
    let n = word.len();
    if n == 0 {
        return false;
    }
    let last = word[n - 1];
    if matches!(last, b'\n' | b'.' | b';' | b'{' | b'}') {
        return true;
    }
    if n >= 3 {
        let tail = &word[n - 3..n];
        if tail == [0xE3, 0x80, 0x82] || tail == [0xEF, 0xBC, 0x81] || tail == [0xEF, 0xBC, 0x9F] {
            return true;
        }
    }
    false
}

/// Incremental byte-by-byte streaming cutter used identically in prefill and autoregressive decode.
#[derive(Clone, Debug)]
pub struct StreamCutterState {
    pub dfa_state: u8,
    pub cur_char_bytes: Vec<u8>,
    pub cur_word_bytes: Vec<u8>,
    pub cur_word_chars: usize,
    pub cur_macro_words: usize,
    pub cur_macro_bytes: usize,
    pub prev_char_hash: u32,
    pub prev_word_hash: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct StepBoundary {
    pub dfa_before: u8,
    pub byte_slot_in_char: usize,
    pub char_completed: bool,
    pub word_completed: bool,
    pub macro_completed: bool,
}

impl Default for StreamCutterState {
    fn default() -> Self {
        Self::new()
    }
}

impl StreamCutterState {
    pub fn new() -> Self {
        Self {
            dfa_state: 0,
            cur_char_bytes: Vec::with_capacity(MAX_B_PER_CHAR),
            cur_word_bytes: Vec::with_capacity(16),
            cur_word_chars: 0,
            cur_macro_words: 0,
            cur_macro_bytes: 0,
            prev_char_hash: 0x811C_9DC5,
            prev_word_hash: 0x811C_9DC5,
        }
    }

    #[inline]
    pub fn push_byte(&mut self, byte: u8) -> StepBoundary {
        let dfa_before = self.dfa_state;
        let byte_slot_in_char = self.cur_char_bytes.len();
        self.cur_char_bytes.push(byte);
        let next_dfa = UTF8_DFA.step(dfa_before, byte);
        self.dfa_state = next_dfa;

        let char_completed = next_dfa == 0 || self.cur_char_bytes.len() >= MAX_B_PER_CHAR;
        if !char_completed {
            return StepBoundary {
                dfa_before,
                byte_slot_in_char,
                char_completed: false,
                word_completed: false,
                macro_completed: false,
            };
        }
        self.dfa_state = 0;
        self.cur_word_chars += 1;
        self.cur_word_bytes.extend_from_slice(&self.cur_char_bytes);

        let cur_ch_hash = fnv1a_bytes(0x811C_9DC5, &self.cur_char_bytes);
        let word_completed = is_tier2_word_cut(
            self.prev_char_hash,
            &self.cur_char_bytes,
            self.cur_word_chars,
            self.cur_word_bytes.len(),
        );
        self.prev_char_hash = cur_ch_hash;
        self.cur_char_bytes.clear();

        if !word_completed {
            return StepBoundary {
                dfa_before,
                byte_slot_in_char,
                char_completed: true,
                word_completed: false,
                macro_completed: false,
            };
        }

        self.cur_macro_words += 1;
        self.cur_macro_bytes += self.cur_word_bytes.len();
        let cur_w_hash = fnv1a_bytes(0x811C_9DC5, &self.cur_word_bytes);
        let macro_completed = is_tier3_macro_cut(
            self.prev_word_hash,
            &self.cur_word_bytes,
            self.cur_macro_words,
            self.cur_macro_bytes,
        );
        self.prev_word_hash = cur_w_hash;
        self.cur_word_bytes.clear();
        self.cur_word_chars = 0;

        if macro_completed {
            self.cur_macro_words = 0;
            self.cur_macro_bytes = 0;
        }

        StepBoundary {
            dfa_before,
            byte_slot_in_char,
            char_completed: true,
            word_completed: true,
            macro_completed,
        }
    }
}

/// Complete 3-Tier hierarchical index tree for a batch of byte sequences.
#[derive(Clone, Debug)]
pub struct TreeBatch {
    pub batch_size: usize,
    pub total_bytes: usize,
    pub total_chars: usize,
    pub total_words: usize,
    pub total_macros: usize,

    pub flat_bytes: Vec<u8>,
    pub flat_dfa_states: Vec<u8>,

    pub seq_byte_offs: Vec<i32>,
    pub seq_char_offs: Vec<i32>,
    pub seq_word_offs: Vec<i32>,
    pub seq_macro_offs: Vec<i32>,
    pub macro_word_offs: Vec<i32>,

    pub byte_to_char: Vec<i32>,
    pub byte_slot: Vec<i32>,
    pub byte_to_word: Vec<i32>,
    pub byte_word_slot: Vec<i32>,
    /// Sequence-continuous causal preceding bytes `[b[t-1], b[t-2], b[t-3]]` (`0..=255`, or `256` at sequence start `t < 1..3`), length `3 * total_bytes`.
    pub byte_prev012_u16: Vec<u16>,

    pub char_to_word: Vec<i32>,
    pub char_slot: Vec<i32>,

    pub word_to_macro: Vec<i32>,
    pub word_macro_local: Vec<i32>,
    pub word_slot: Vec<i32>,
}

impl TreeBatch {
    pub fn from_sequences(seqs: &[&[u8]]) -> Self {
        let bsz = seqs.len();
        let total_bytes_est: usize = seqs.iter().map(|s| s.len()).sum();

        let mut flat_bytes = Vec::with_capacity(total_bytes_est);
        let mut flat_dfa_states = Vec::with_capacity(total_bytes_est);

        let mut seq_byte_offs = Vec::with_capacity(bsz + 1);
        let mut seq_char_offs = Vec::with_capacity(bsz + 1);
        let mut seq_word_offs = Vec::with_capacity(bsz + 1);
        let mut seq_macro_offs = Vec::with_capacity(bsz + 1);
        let mut macro_word_offs = Vec::new();

        let mut byte_to_char = Vec::with_capacity(total_bytes_est);
        let mut byte_slot = Vec::with_capacity(total_bytes_est);
        let mut byte_to_word = Vec::with_capacity(total_bytes_est);
        let mut byte_word_slot = Vec::with_capacity(total_bytes_est);
        let mut byte_prev012_u16 = Vec::with_capacity(3 * total_bytes_est);

        let mut char_to_word = Vec::with_capacity(total_bytes_est / 2 + 8);
        let mut char_slot = Vec::with_capacity(total_bytes_est / 2 + 8);

        let mut word_to_macro = Vec::with_capacity(total_bytes_est / 3 + 8);
        let mut word_macro_local = Vec::with_capacity(total_bytes_est / 3 + 8);
        let mut word_slot = Vec::with_capacity(total_bytes_est / 3 + 8);

        seq_byte_offs.push(0);
        seq_char_offs.push(0);
        seq_word_offs.push(0);
        seq_macro_offs.push(0);
        macro_word_offs.push(0);

        let mut g_char = 0i32;
        let mut g_word = 0i32;
        let mut g_macro = 0i32;

        for seq in seqs {
            assert!(!seq.is_empty(), "TreeBatch sequence cannot be empty");
            let mut st = StreamCutterState::new();
            let seq_macro_start = g_macro;
            let mut b_slot_in_word = 0i32;
            let mut c_slot_in_word = 0i32;
            let mut w_slot_in_macro = 0i32;
            let mut seq_byte_hist = [256u16; 3];

            for (idx, &b) in seq.iter().enumerate() {
                let is_last = idx + 1 == seq.len();
                let step = st.push_byte(b);

                flat_bytes.push(b);
                flat_dfa_states.push(step.dfa_before);
                byte_to_char.push(g_char);
                byte_slot.push(step.byte_slot_in_char as i32);
                byte_to_word.push(g_word);
                byte_word_slot.push(b_slot_in_word);
                b_slot_in_word += 1;
                byte_prev012_u16.extend_from_slice(&seq_byte_hist);
                seq_byte_hist = [b as u16, seq_byte_hist[0], seq_byte_hist[1]];

                let force_char_end = step.char_completed || is_last;
                if force_char_end {
                    char_to_word.push(g_word);
                    char_slot.push(c_slot_in_word);
                    g_char += 1;

                    let force_word_end = step.word_completed || is_last;
                    if force_word_end {
                        b_slot_in_word = 0;
                        c_slot_in_word = 0;
                        word_to_macro.push(g_macro);
                        word_macro_local.push(g_macro - seq_macro_start);
                        word_slot.push(w_slot_in_macro);
                        g_word += 1;

                        let force_macro_end = step.macro_completed || is_last;
                        if force_macro_end {
                            w_slot_in_macro = 0;
                            g_macro += 1;
                            macro_word_offs.push(g_word);
                        } else {
                            w_slot_in_macro += 1;
                        }
                    } else {
                        c_slot_in_word += 1;
                    }
                }
            }

            seq_byte_offs.push(flat_bytes.len() as i32);
            seq_char_offs.push(g_char);
            seq_word_offs.push(g_word);
            seq_macro_offs.push(g_macro);
        }

        Self {
            batch_size: bsz,
            total_bytes: flat_bytes.len(),
            total_chars: g_char as usize,
            total_words: g_word as usize,
            total_macros: g_macro as usize,
            flat_bytes,
            flat_dfa_states,
            seq_byte_offs,
            seq_char_offs,
            seq_word_offs,
            seq_macro_offs,
            macro_word_offs,
            byte_to_char,
            byte_slot,
            byte_to_word,
            byte_word_slot,
            byte_prev012_u16,
            char_to_word,
            char_slot,
            word_to_macro,
            word_macro_local,
            word_slot,
        }
    }

    pub fn avg_bytes_per_char(&self) -> f64 {
        (self.total_bytes as f64) / (self.total_chars.max(1) as f64)
    }

    pub fn avg_bytes_per_word(&self) -> f64 {
        (self.total_bytes as f64) / (self.total_words.max(1) as f64)
    }

    pub fn avg_bytes_per_macro(&self) -> f64 {
        (self.total_bytes as f64) / (self.total_macros.max(1) as f64)
    }
}
