//! Zero-dependency pure-Rust Byte-Level BPE tokenizer loader for HuggingFace `tokenizer.json`.
//! Supports GPT-2 ByteLevel encoding/decoding, streaming incremental UTF-8 decode,
//! and special tokens (`<|endoftext|>`).

use std::collections::HashMap;
use std::fs;
use std::path::Path;

pub struct BpeTokenizer {
    vocab: HashMap<String, u32>,
    id_to_bytes: Vec<Vec<u8>>,
    /// (left_id, right_id) -> (merge_rank, merged_id)
    merges: HashMap<(u32, u32), (u32, u32)>,
    byte_to_char: [char; 256],
    byte_to_id: [u32; 256],
    pub eot_id: Option<u32>,
}

fn build_gpt2_byte_maps() -> ([char; 256], HashMap<char, u8>) {
    let mut bs: Vec<u8> = Vec::with_capacity(256);
    for b in b'!'..=b'~' {
        bs.push(b);
    }
    for b in 0xA1u8..=0xACu8 {
        bs.push(b);
    }
    for b in 0xAEu8..=0xFFu8 {
        bs.push(b);
    }
    let mut cs: Vec<u32> = bs.iter().map(|&b| b as u32).collect();
    let mut n = 0u32;
    for b in 0u16..=255u16 {
        let b8 = b as u8;
        if !bs.contains(&b8) {
            bs.push(b8);
            cs.push(256 + n);
            n += 1;
        }
    }
    let mut b2c = ['\0'; 256];
    let mut c2b = HashMap::with_capacity(256);
    for (b, c) in bs.into_iter().zip(cs.into_iter()) {
        let ch = char::from_u32(c).unwrap();
        b2c[b as usize] = ch;
        c2b.insert(ch, b);
    }
    (b2c, c2b)
}

// =============================================================================
// Minimal Zero-Dependency JSON Cursor (only what tokenizer.json needs)
// =============================================================================
struct JsonCursor<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonCursor<'a> {
    fn new(s: &'a str) -> Self {
        Self {
            bytes: s.as_bytes(),
            pos: 0,
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.bytes.len() {
            match self.bytes[self.pos] {
                b' ' | b'\t' | b'\r' | b'\n' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn peek(&mut self) -> Option<u8> {
        self.skip_ws();
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) -> Result<(), String> {
        self.skip_ws();
        if self.bytes.get(self.pos) == Some(&ch) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("Expected '{}' at byte {}", ch as char, self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("Unexpected EOF in \\u escape".into());
        }
        let s =
            std::str::from_utf8(&self.bytes[self.pos..self.pos + 4]).map_err(|e| e.to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|e| e.to_string())
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                if self.pos >= self.bytes.len() {
                    return Err("Unexpected EOF after '\\'".into());
                }
                let esc = self.bytes[self.pos];
                self.pos += 1;
                match esc {
                    b'"' => out.push('"'),
                    b'\\' => out.push('\\'),
                    b'/' => out.push('/'),
                    b'b' => out.push('\u{0008}'),
                    b'f' => out.push('\u{000C}'),
                    b'n' => out.push('\n'),
                    b'r' => out.push('\r'),
                    b't' => out.push('\t'),
                    b'u' => {
                        let code = self.parse_hex4()?;
                        if (0xD800..=0xDBFF).contains(&code) {
                            if self.pos + 2 <= self.bytes.len()
                                && self.bytes[self.pos] == b'\\'
                                && self.bytes[self.pos + 1] == b'u'
                            {
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                            } else {
                                out.push('\u{FFFD}');
                            }
                        } else {
                            out.push(char::from_u32(code as u32).unwrap_or('\u{FFFD}'));
                        }
                    }
                    other => out.push(other as char),
                }
            } else {
                // Fast UTF-8 slice copy until next '"' or '\\'
                let start = self.pos;
                while self.pos < self.bytes.len()
                    && self.bytes[self.pos] != b'"'
                    && self.bytes[self.pos] != b'\\'
                {
                    self.pos += 1;
                }
                let slice =
                    std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
                out.push_str(slice);
            }
        }
        Err("Unterminated JSON string".into())
    }

    fn parse_u32(&mut self) -> Result<u32, String> {
        self.skip_ws();
        let start = self.pos;
        while self.pos < self.bytes.len() && self.bytes[self.pos].is_ascii_digit() {
            self.pos += 1;
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos]).map_err(|e| e.to_string())?;
        s.parse::<u32>()
            .map_err(|e| format!("Invalid u32 '{}': {}", s, e))
    }

    fn skip_value(&mut self) -> Result<(), String> {
        match self.peek() {
            Some(b'"') => {
                let _ = self.parse_string()?;
                Ok(())
            }
            Some(b'{') => {
                self.pos += 1;
                if self.peek() == Some(b'}') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    let _ = self.parse_string()?;
                    self.expect(b':')?;
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b'}') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(format!("Expected ',' or '}}' at {}", self.pos)),
                    }
                }
            }
            Some(b'[') => {
                self.pos += 1;
                if self.peek() == Some(b']') {
                    self.pos += 1;
                    return Ok(());
                }
                loop {
                    self.skip_value()?;
                    match self.peek() {
                        Some(b',') => self.pos += 1,
                        Some(b']') => {
                            self.pos += 1;
                            return Ok(());
                        }
                        _ => return Err(format!("Expected ',' or ']' at {}", self.pos)),
                    }
                }
            }
            Some(_) => {
                while self.pos < self.bytes.len() {
                    match self.bytes[self.pos] {
                        b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n' => break,
                        _ => self.pos += 1,
                    }
                }
                Ok(())
            }
            None => Err("Unexpected EOF in skip_value".into()),
        }
    }
}

/// Lightweight GPT-2-style pre-tokenizer splitting text into chunks before ByteLevel BPE.
/// Preserves every UTF-8 byte losslessly (exact concatenation == input).
fn pretokenize_chunks(text: &str) -> Vec<&str> {
    let mut chunks = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let mut i = 0;

    while i < n {
        let start = chars[i].0;
        let c = chars[i].1;

        // 1. Newlines
        if c == '\r' || c == '\n' {
            i += 1;
            while i < n && (chars[i].1 == '\r' || chars[i].1 == '\n') {
                i += 1;
            }
            let end = if i < n { chars[i].0 } else { text.len() };
            chunks.push(&text[start..end]);
            continue;
        }

        // 2. Leading single space attached to letters or numbers (GPT-2 style)
        if c == ' ' && i + 1 < n {
            let next = chars[i + 1].1;
            if next.is_alphabetic() {
                i += 2;
                while i < n && chars[i].1.is_alphabetic() {
                    i += 1;
                }
                let end = if i < n { chars[i].0 } else { text.len() };
                chunks.push(&text[start..end]);
                continue;
            } else if next.is_numeric() {
                i += 2;
                while i < n && chars[i].1.is_numeric() {
                    i += 1;
                }
                let end = if i < n { chars[i].0 } else { text.len() };
                chunks.push(&text[start..end]);
                continue;
            } else if !next.is_whitespace() {
                i += 2;
                while i < n && !chars[i].1.is_whitespace() && !chars[i].1.is_alphanumeric() {
                    i += 1;
                }
                let end = if i < n { chars[i].0 } else { text.len() };
                chunks.push(&text[start..end]);
                continue;
            }
        }

        // 3. Whitespace runs
        if c.is_whitespace() {
            i += 1;
            while i < n && chars[i].1.is_whitespace() && chars[i].1 != '\r' && chars[i].1 != '\n' {
                i += 1;
            }
            let end = if i < n { chars[i].0 } else { text.len() };
            chunks.push(&text[start..end]);
            continue;
        }

        // 4. Letters (ASCII + Japanese Kana/Kanji/etc.)
        if c.is_alphabetic() {
            i += 1;
            while i < n && chars[i].1.is_alphabetic() {
                i += 1;
            }
            let end = if i < n { chars[i].0 } else { text.len() };
            chunks.push(&text[start..end]);
            continue;
        }

        // 5. Numbers
        if c.is_numeric() {
            i += 1;
            while i < n && chars[i].1.is_numeric() {
                i += 1;
            }
            let end = if i < n { chars[i].0 } else { text.len() };
            chunks.push(&text[start..end]);
            continue;
        }

        // 6. Punctuation / symbols
        i += 1;
        while i < n && !chars[i].1.is_whitespace() && !chars[i].1.is_alphanumeric() {
            i += 1;
        }
        let end = if i < n { chars[i].0 } else { text.len() };
        chunks.push(&text[start..end]);
    }
    chunks
}

impl BpeTokenizer {
    pub fn load_from_json<P: AsRef<Path>>(path: P) -> Result<Self, String> {
        let content = fs::read_to_string(path.as_ref()).map_err(|e| {
            format!(
                "Failed to read tokenizer {}: {}",
                path.as_ref().display(),
                e
            )
        })?;
        let mut cur = JsonCursor::new(&content);
        let mut vocab: HashMap<String, u32> = HashMap::new();
        let mut raw_merges: Vec<(String, String)> = Vec::new();
        let mut eot_id: Option<u32> = None;

        cur.expect(b'{')?;
        loop {
            if cur.peek() == Some(b'}') {
                let _ = cur.pos + 1;
                break;
            }
            let key = cur.parse_string()?;
            cur.expect(b':')?;
            if key == "model" {
                cur.expect(b'{')?;
                loop {
                    if cur.peek() == Some(b'}') {
                        cur.pos += 1;
                        break;
                    }
                    let mkey = cur.parse_string()?;
                    cur.expect(b':')?;
                    if mkey == "vocab" {
                        cur.expect(b'{')?;
                        loop {
                            if cur.peek() == Some(b'}') {
                                cur.pos += 1;
                                break;
                            }
                            let tok = cur.parse_string()?;
                            cur.expect(b':')?;
                            let id = cur.parse_u32()?;
                            if tok == "<|endoftext|>" {
                                eot_id = Some(id);
                            }
                            vocab.insert(tok, id);
                            if cur.peek() == Some(b',') {
                                cur.pos += 1;
                            }
                        }
                    } else if mkey == "merges" {
                        cur.expect(b'[')?;
                        loop {
                            if cur.peek() == Some(b']') {
                                cur.pos += 1;
                                break;
                            }
                            if cur.peek() == Some(b'[') {
                                cur.pos += 1;
                                let a = cur.parse_string()?;
                                cur.expect(b',')?;
                                let b = cur.parse_string()?;
                                cur.expect(b']')?;
                                raw_merges.push((a, b));
                            } else {
                                let pair = cur.parse_string()?;
                                if let Some((a, b)) = pair.split_once(' ') {
                                    raw_merges.push((a.to_string(), b.to_string()));
                                }
                            }
                            if cur.peek() == Some(b',') {
                                cur.pos += 1;
                            }
                        }
                    } else {
                        cur.skip_value()?;
                    }
                    if cur.peek() == Some(b',') {
                        cur.pos += 1;
                    }
                }
            } else {
                cur.skip_value()?;
            }
            if cur.peek() == Some(b',') {
                cur.pos += 1;
            }
        }

        let max_id = vocab.values().copied().max().unwrap_or(0) as usize;
        let (byte_to_char, char_to_byte) = build_gpt2_byte_maps();

        let mut id_to_bytes = vec![Vec::new(); max_id + 1];
        for (tok, &id) in &vocab {
            if tok == "<|endoftext|>" {
                id_to_bytes[id as usize] = Vec::new();
            } else {
                let mut bs = Vec::with_capacity(tok.len());
                for ch in tok.chars() {
                    if let Some(&b) = char_to_byte.get(&ch) {
                        bs.push(b);
                    }
                }
                id_to_bytes[id as usize] = bs;
            }
        }

        let mut byte_to_id = [0u32; 256];
        for b in 0..256 {
            let s = byte_to_char[b].to_string();
            if let Some(&id) = vocab.get(&s) {
                byte_to_id[b] = id;
            }
        }

        let mut merges = HashMap::with_capacity(raw_merges.len());
        for (rank, (a, b)) in raw_merges.into_iter().enumerate() {
            if let (Some(&ia), Some(&ib)) = (vocab.get(&a), vocab.get(&b)) {
                let mut combined = String::with_capacity(a.len() + b.len());
                combined.push_str(&a);
                combined.push_str(&b);
                if let Some(&im) = vocab.get(&combined) {
                    merges.insert((ia, ib), (rank as u32, im));
                }
            }
        }

        Ok(Self {
            vocab,
            id_to_bytes,
            merges,
            byte_to_char,
            byte_to_id,
            eot_id,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_bytes.len()
    }

    fn encode_piece(&self, piece: &str, out: &mut Vec<usize>) {
        if piece.is_empty() {
            return;
        }
        // Fast path: whole piece already in vocab
        let mut mapped = String::with_capacity(piece.len() * 2);
        for &b in piece.as_bytes() {
            mapped.push(self.byte_to_char[b as usize]);
        }
        if let Some(&id) = self.vocab.get(&mapped) {
            out.push(id as usize);
            return;
        }

        let mut ids: Vec<u32> = piece
            .as_bytes()
            .iter()
            .map(|&b| self.byte_to_id[b as usize])
            .collect();
        while ids.len() >= 2 {
            let mut best_rank = u32::MAX;
            let mut best_pos = usize::MAX;
            let mut best_merged = 0u32;

            for i in 0..(ids.len() - 1) {
                if let Some(&(rank, merged)) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = i;
                        best_merged = merged;
                    }
                }
            }
            if best_pos == usize::MAX {
                break;
            }
            ids[best_pos] = best_merged;
            ids.remove(best_pos + 1);
        }
        for id in ids {
            out.push(id as usize);
        }
    }

    pub fn encode(&self, text: &str) -> Vec<usize> {
        let mut out = Vec::new();
        let eot_str = "<|endoftext|>";
        let mut rest = text;
        while let Some(idx) = rest.find(eot_str) {
            let before = &rest[..idx];
            for chunk in pretokenize_chunks(before) {
                self.encode_piece(chunk, &mut out);
            }
            if let Some(eid) = self.eot_id {
                out.push(eid as usize);
            }
            rest = &rest[idx + eot_str.len()..];
        }
        for chunk in pretokenize_chunks(rest) {
            self.encode_piece(chunk, &mut out);
        }
        out
    }

    pub fn decode(&self, ids: &[usize]) -> String {
        let mut bytes = Vec::new();
        for &id in ids {
            if id < self.id_to_bytes.len() {
                bytes.extend_from_slice(&self.id_to_bytes[id]);
            }
        }
        String::from_utf8_lossy(&bytes).into_owned()
    }

    pub fn token_bytes(&self, id: usize) -> &[u8] {
        if id < self.id_to_bytes.len() {
            &self.id_to_bytes[id]
        } else {
            &[]
        }
    }
}

/// Streaming UTF-8 decoder that buffers incomplete multi-byte Japanese characters
/// until the next token completes the UTF-8 sequence.
pub struct StreamUtf8Decoder {
    pending: Vec<u8>,
}

impl StreamUtf8Decoder {
    pub fn new() -> Self {
        Self {
            pending: Vec::new(),
        }
    }

    pub fn push_bytes(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(e) => {
                    let valid_up_to = e.valid_up_to();
                    if valid_up_to > 0 {
                        out.push_str(unsafe {
                            std::str::from_utf8_unchecked(&self.pending[..valid_up_to])
                        });
                        self.pending.drain(..valid_up_to);
                    }
                    if e.error_len().is_none() {
                        // Incomplete multi-byte sequence at the end; wait for next token
                        break;
                    } else {
                        // Invalid byte sequence; emit replacement and skip 1 byte
                        out.push('\u{FFFD}');
                        self.pending.remove(0);
                    }
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tokenizer_ja_roundtrip() {
        let path = "data/tokenizer_ja.json";
        if !Path::new(path).exists() {
            return;
        }
        let tok = BpeTokenizer::load_from_json(path).expect("load tokenizer_ja.json");
        assert_eq!(tok.vocab_size(), 32768);
        assert_eq!(tok.eot_id, Some(0));

        let samples = [
            "日本の歴史において、江戸時代は約260年間続いた。",
            "Project GaloisはRustとCUDAでゼロ依存のLLM推論エンジンを実装します！12345",
            "改行と\nスペース  および記号！？「テスト」",
        ];
        for s in samples {
            let ids = tok.encode(s);
            assert!(!ids.is_empty());
            let dec = tok.decode(&ids);
            assert_eq!(dec, s, "Roundtrip mismatch for '{}'", s);

            // Verify streaming UTF-8 decoder matches exact string
            let mut stream = StreamUtf8Decoder::new();
            let mut streamed = String::new();
            for &id in &ids {
                streamed.push_str(&stream.push_bytes(tok.token_bytes(id)));
            }
            assert_eq!(streamed, s, "Streaming decode mismatch for '{}'", s);
        }
    }
}
