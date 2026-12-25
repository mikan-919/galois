//! Exact 8-State RFC-3629 UTF-8 DFA (Boundary Constraint & Autoregressive Sampling Mask).
//!
//! Attribution: The 8-state RFC-3629 state assignment (`0`: boundary, `1..3`: remaining
//! continuation bytes, `4..7`: `0xE0`/`0xED`/`0xF0`/`0xF4` second-byte guards) and
//! autoregressive sampling logit mask (`< 0 -> -inf`) are adapted from `PixelOmni`
//! (`pixel_omni/omni.py:_utf8_transitions`, Copyright (c) 2026 Summer110622 / SummerAIO
//! Research, MIT License, <https://github.com/Summer110622/PixelOmni>).

const fn build_utf8_transitions() -> [[i8; 256]; 8] {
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
    // Reject overlong 3-byte (0xE0), UTF-16 surrogates (0xED), overlong 4-byte (0xF0), >U+10FFFF (0xF4)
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
    t
}

/// Compile-time 8-state RFC-3629 UTF-8 transition table (`-1` = invalid byte).
pub const UTF8_TRANSITIONS: [[i8; 256]; 8] = build_utf8_transitions();

#[derive(Clone, Copy, Debug)]
pub struct Utf8Dfa {
    pub table: [[i8; 256]; 8],
}

impl Utf8Dfa {
    pub const fn new() -> Self {
        Self {
            table: UTF8_TRANSITIONS,
        }
    }

    #[inline]
    pub fn next_state(&self, state: u8, byte_val: u8) -> i8 {
        if state >= 8 {
            -1
        } else {
            self.table[state as usize][byte_val as usize]
        }
    }

    /// Advance DFA with recovery to state 0 on malformed external binary input.
    #[inline]
    pub fn step_stream(&self, state: u8, byte_val: u8) -> u8 {
        let ns = self.next_state(state, byte_val);
        if ns >= 0 {
            ns as u8
        } else {
            let ns0 = self.next_state(0, byte_val);
            if ns0 >= 0 {
                ns0 as u8
            } else {
                0
            }
        }
    }
}

impl Default for Utf8Dfa {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_utf8_dfa_rfc3629_validity() {
        let dfa = Utf8Dfa::new();
        // Valid ASCII, 2-byte, 3-byte Japanese, 4-byte emoji
        for s in ["Hello, world!", "éñ", "日本語テスト", "🚀✨"] {
            let mut st = 0u8;
            for &b in s.as_bytes() {
                let ns = dfa.next_state(st, b);
                assert!(
                    ns >= 0,
                    "valid UTF-8 byte 0x{:02x} rejected from state {}",
                    b,
                    st
                );
                st = ns as u8;
            }
            assert_eq!(st, 0, "valid UTF-8 string must end at boundary state 0");
        }
        // Invalid sequences: overlong 2-byte, overlong 3-byte, UTF-16 surrogate, >U+10FFFF
        assert_eq!(dfa.next_state(0, 0xC0), -1);
        assert_eq!(dfa.next_state(0, 0xC1), -1);
        assert_eq!(dfa.next_state(0, 0xF5), -1);
        let s_e0 = dfa.next_state(0, 0xE0) as u8;
        assert_eq!(dfa.next_state(s_e0, 0x9F), -1);
        assert!(dfa.next_state(s_e0, 0xA0) >= 0);
        let s_ed = dfa.next_state(0, 0xED) as u8;
        assert_eq!(dfa.next_state(s_ed, 0xA0), -1);
        assert!(dfa.next_state(s_ed, 0x9F) >= 0);
        let s_f0 = dfa.next_state(0, 0xF0) as u8;
        assert_eq!(dfa.next_state(s_f0, 0x8F), -1);
        assert!(dfa.next_state(s_f0, 0x90) >= 0);
        let s_f4 = dfa.next_state(0, 0xF4) as u8;
        assert_eq!(dfa.next_state(s_f4, 0x90), -1);
        assert!(dfa.next_state(s_f4, 0x8F) >= 0);
    }
}
