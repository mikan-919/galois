//! Zero-dependency (`std`-only) Hugging Face `tokenizer.json` BPE loader,
//! Llama-3/LFM3 pre-tokenizer, ByteLevel encoder/decoder, LFM3 chat template
//! renderer, and assistant output parser for `LiquidAI/LFM3-1.7B`.

use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::Path;
use std::sync::Mutex;

/// Well-known special token IDs for `LiquidAI/LFM3-1.7B`.
pub const LFM3_PAD_TOKEN_ID: u32 = 124_893;
pub const LFM3_BOS_TOKEN_ID: u32 = 124_894;
pub const LFM3_EOS_TOKEN_ID: u32 = 124_900;

/// Soft cap on the word-level BPE encoding cache so memory stays bounded.
const WORD_CACHE_MAX_ENTRIES: usize = 65_536;

/// Minimal, zero-dependency JSON parser supporting the subset needed for
/// `tokenizer.json`, chat template tool JSON validation, and parameter typing.
pub mod mini_json {
    use std::collections::HashMap;

    #[derive(Debug, Clone, PartialEq)]
    pub enum Value {
        Null,
        Bool(bool),
        Number(f64),
        String(String),
        Array(Vec<Value>),
        Object(HashMap<String, Value>),
    }

    impl Value {
        pub fn as_str(&self) -> Option<&str> {
            match self {
                Value::String(s) => Some(s.as_str()),
                _ => None,
            }
        }

        pub fn as_u64(&self) -> Option<u64> {
            match self {
                Value::Number(n) if *n >= 0.0 && n.is_finite() => Some(*n as u64),
                _ => None,
            }
        }

        pub fn as_bool(&self) -> Option<bool> {
            match self {
                Value::Bool(b) => Some(*b),
                _ => None,
            }
        }

        pub fn as_array(&self) -> Option<&[Value]> {
            match self {
                Value::Array(a) => Some(a.as_slice()),
                _ => None,
            }
        }

        pub fn as_object(&self) -> Option<&HashMap<String, Value>> {
            match self {
                Value::Object(m) => Some(m),
                _ => None,
            }
        }

        pub fn to_json_string(&self) -> String {
            let mut out = String::new();
            self.write_json(&mut out);
            out
        }

        fn write_json(&self, out: &mut String) {
            match self {
                Value::Null => out.push_str("null"),
                Value::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
                Value::Number(n) => {
                    if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                        out.push_str(&format!("{}", *n as i64));
                    } else {
                        out.push_str(&format!("{n}"));
                    }
                }
                Value::String(s) => write_escaped_string(s, out),
                Value::Array(arr) => {
                    out.push('[');
                    for (i, v) in arr.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        v.write_json(out);
                    }
                    out.push(']');
                }
                Value::Object(map) => {
                    out.push('{');
                    let mut keys: Vec<&String> = map.keys().collect();
                    keys.sort();
                    for (i, k) in keys.iter().enumerate() {
                        if i > 0 {
                            out.push(',');
                        }
                        write_escaped_string(k, out);
                        out.push(':');
                        map[*k].write_json(out);
                    }
                    out.push('}');
                }
            }
        }
    }

    pub fn write_escaped_string(s: &str, out: &mut String) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                '\x08' => out.push_str("\\b"),
                '\x0C' => out.push_str("\\f"),
                c if (c as u32) < 0x20 => {
                    out.push_str(&format!("\\u{:04x}", c as u32));
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    pub fn parse(input: &str) -> Result<Value, String> {
        let mut p = Parser {
            bytes: input.as_bytes(),
            pos: 0,
        };
        p.skip_ws();
        let val = p.parse_value()?;
        p.skip_ws();
        if p.pos != p.bytes.len() {
            return Err(format!("trailing characters at byte {}", p.pos));
        }
        Ok(val)
    }

    struct Parser<'a> {
        bytes: &'a [u8],
        pos: usize,
    }

    impl<'a> Parser<'a> {
        fn peek(&self) -> Option<u8> {
            self.bytes.get(self.pos).copied()
        }

        fn next(&mut self) -> Option<u8> {
            let b = self.bytes.get(self.pos).copied()?;
            self.pos += 1;
            Some(b)
        }

        fn skip_ws(&mut self) {
            while let Some(b) = self.peek() {
                if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                    self.pos += 1;
                } else {
                    break;
                }
            }
        }

        fn parse_value(&mut self) -> Result<Value, String> {
            self.skip_ws();
            match self.peek() {
                Some(b'"') => self.parse_string().map(Value::String),
                Some(b'{') => self.parse_object(),
                Some(b'[') => self.parse_array(),
                Some(b't') => self.parse_literal(b"true", Value::Bool(true)),
                Some(b'f') => self.parse_literal(b"false", Value::Bool(false)),
                Some(b'n') => self.parse_literal(b"null", Value::Null),
                Some(b'-') | Some(b'0'..=b'9') => self.parse_number(),
                Some(c) => Err(format!("unexpected byte '{}' at {}", c as char, self.pos)),
                None => Err("unexpected EOF".to_string()),
            }
        }

        fn parse_literal(&mut self, lit: &[u8], val: Value) -> Result<Value, String> {
            if self.bytes.get(self.pos..self.pos + lit.len()) == Some(lit) {
                self.pos += lit.len();
                Ok(val)
            } else {
                Err(format!("invalid literal at byte {}", self.pos))
            }
        }

        fn parse_string(&mut self) -> Result<String, String> {
            if self.next() != Some(b'"') {
                return Err(format!("expected '\"' at byte {}", self.pos));
            }
            let mut out = String::new();
            while let Some(b) = self.next() {
                match b {
                    b'"' => return Ok(out),
                    b'\\' => {
                        let esc = self.next().ok_or("unterminated escape sequence")?;
                        match esc {
                            b'"' => out.push('"'),
                            b'\\' => out.push('\\'),
                            b'/' => out.push('/'),
                            b'b' => out.push('\x08'),
                            b'f' => out.push('\x0C'),
                            b'n' => out.push('\n'),
                            b'r' => out.push('\r'),
                            b't' => out.push('\t'),
                            b'u' => {
                                let code = self.parse_hex4()?;
                                if (0xD800..=0xDBFF).contains(&code) {
                                    if self.bytes.get(self.pos..self.pos + 2) == Some(b"\\u") {
                                        self.pos += 2;
                                        let low = self.parse_hex4()?;
                                        if (0xDC00..=0xDFFF).contains(&low) {
                                            let cp = 0x10000
                                                + (((code as u32 - 0xD800) << 10)
                                                    | (low as u32 - 0xDC00));
                                            if let Some(ch) = char::from_u32(cp) {
                                                out.push(ch);
                                            }
                                            continue;
                                        }
                                    }
                                    out.push(char::REPLACEMENT_CHARACTER);
                                } else if let Some(ch) = char::from_u32(code as u32) {
                                    out.push(ch);
                                } else {
                                    out.push(char::REPLACEMENT_CHARACTER);
                                }
                            }
                            other => return Err(format!("invalid escape \\{}", other as char)),
                        }
                    }
                    b if b < 0x80 => out.push(b as char),
                    _ => {
                        let start = self.pos - 1;
                        let mut end = start + 1;
                        while end < self.bytes.len() && (self.bytes[end] & 0xC0) == 0x80 {
                            end += 1;
                        }
                        let s = std::str::from_utf8(&self.bytes[start..end])
                            .map_err(|_| format!("invalid UTF-8 at byte {start}"))?;
                        out.push_str(s);
                        self.pos = end;
                    }
                }
            }
            Err("unterminated string".to_string())
        }

        fn parse_hex4(&mut self) -> Result<u16, String> {
            let slice = self
                .bytes
                .get(self.pos..self.pos + 4)
                .ok_or("incomplete \\u escape")?;
            let s = std::str::from_utf8(slice).map_err(|_| "invalid hex escape")?;
            let val = u16::from_str_radix(s, 16).map_err(|_| "invalid hex digits")?;
            self.pos += 4;
            Ok(val)
        }

        fn parse_number(&mut self) -> Result<Value, String> {
            let start = self.pos;
            if self.peek() == Some(b'-') {
                self.pos += 1;
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
            if self.peek() == Some(b'.') {
                self.pos += 1;
                while let Some(b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                }
            }
            if matches!(self.peek(), Some(b'e') | Some(b'E')) {
                self.pos += 1;
                if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                    self.pos += 1;
                }
                while let Some(b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                }
            }
            let s = std::str::from_utf8(&self.bytes[start..self.pos])
                .map_err(|_| "invalid number utf8")?;
            let n: f64 = s.parse().map_err(|_| format!("invalid number '{s}'"))?;
            Ok(Value::Number(n))
        }

        fn parse_array(&mut self) -> Result<Value, String> {
            self.pos += 1;
            let mut items = Vec::new();
            self.skip_ws();
            if self.peek() == Some(b']') {
                self.pos += 1;
                return Ok(Value::Array(items));
            }
            loop {
                items.push(self.parse_value()?);
                self.skip_ws();
                match self.next() {
                    Some(b',') => continue,
                    Some(b']') => return Ok(Value::Array(items)),
                    _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
                }
            }
        }

        fn parse_object(&mut self) -> Result<Value, String> {
            self.pos += 1;
            let mut map = HashMap::new();
            self.skip_ws();
            if self.peek() == Some(b'}') {
                self.pos += 1;
                return Ok(Value::Object(map));
            }
            loop {
                self.skip_ws();
                let key = self.parse_string()?;
                self.skip_ws();
                if self.next() != Some(b':') {
                    return Err(format!("expected ':' at byte {}", self.pos));
                }
                let val = self.parse_value()?;
                map.insert(key, val);
                self.skip_ws();
                match self.next() {
                    Some(b',') => continue,
                    Some(b'}') => return Ok(Value::Object(map)),
                    _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
                }
            }
        }
    }
}

/// Builds the GPT-2 / Llama-3 / LFM3 reversible 256-entry ByteLevel table.
pub fn build_byte_level_tables() -> ([char; 256], HashMap<char, u8>) {
    let mut byte_to_char = ['\0'; 256];
    let mut is_direct = [false; 256];

    for b in b'!'..=b'~' {
        is_direct[b as usize] = true;
    }
    for b in 0xA1u8..=0xACu8 {
        is_direct[b as usize] = true;
    }
    for b in 0xAEu8..=0xFFu8 {
        is_direct[b as usize] = true;
    }

    let mut extra = 0u32;
    let mut char_to_byte = HashMap::with_capacity(256);
    for b in 0u16..256 {
        let ch = if is_direct[b as usize] {
            char::from_u32(b as u32).unwrap()
        } else {
            let c = char::from_u32(256 + extra).unwrap();
            extra += 1;
            c
        };
        byte_to_char[b as usize] = ch;
        char_to_byte.insert(ch, b as u8);
    }

    (byte_to_char, char_to_byte)
}

/// Unicode-aware Llama-3 / LFM3 pre-tokenizer splitting.
pub fn pre_tokenize_llama3(text: &str) -> Vec<&str> {
    let mut pieces = Vec::new();
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let len = chars.len();
    let mut i = 0usize;

    let byte_end = |idx: usize| -> usize {
        if idx < len {
            chars[idx].0
        } else {
            text.len()
        }
    };

    while i < len {
        let start_byte = chars[i].0;

        if chars[i].1 == '\'' && i + 1 < len {
            let c1 = chars[i + 1].1.to_ascii_lowercase();
            let matched = if matches!(c1, 's' | 't' | 'm' | 'd') {
                Some(2)
            } else if i + 2 < len {
                let c2 = chars[i + 2].1.to_ascii_lowercase();
                if (c1 == 'r' && c2 == 'e')
                    || (c1 == 'v' && c2 == 'e')
                    || (c1 == 'l' && c2 == 'l')
                {
                    Some(3)
                } else {
                    None
                }
            } else {
                None
            };
            if let Some(step) = matched {
                i += step;
                pieces.push(&text[start_byte..byte_end(i)]);
                continue;
            }
        }

        let c = chars[i].1;

        if c.is_alphabetic() {
            i += 1;
            while i < len && chars[i].1.is_alphabetic() {
                i += 1;
            }
            pieces.push(&text[start_byte..byte_end(i)]);
            continue;
        }
        if c != '\r'
            && c != '\n'
            && !c.is_numeric()
            && i + 1 < len
            && chars[i + 1].1.is_alphabetic()
        {
            i += 2;
            while i < len && chars[i].1.is_alphabetic() {
                i += 1;
            }
            pieces.push(&text[start_byte..byte_end(i)]);
            continue;
        }

        if c.is_numeric() {
            let mut count = 0usize;
            while i < len && chars[i].1.is_numeric() && count < 3 {
                i += 1;
                count += 1;
            }
            pieces.push(&text[start_byte..byte_end(i)]);
            continue;
        }

        let is_punct = |ch: char| !ch.is_whitespace() && !ch.is_alphabetic() && !ch.is_numeric();
        if is_punct(c) || (c == ' ' && i + 1 < len && is_punct(chars[i + 1].1)) {
            if c == ' ' {
                i += 1;
            }
            while i < len && is_punct(chars[i].1) {
                i += 1;
            }
            while i < len && matches!(chars[i].1, '\r' | '\n') {
                i += 1;
            }
            pieces.push(&text[start_byte..byte_end(i)]);
            continue;
        }

        if c.is_whitespace() {
            let mut j = i;
            let mut last_nl_end = None;
            while j < len && chars[j].1.is_whitespace() {
                if matches!(chars[j].1, '\r' | '\n') {
                    last_nl_end = Some(j + 1);
                }
                j += 1;
            }
            if let Some(nl_end) = last_nl_end {
                i = nl_end;
                pieces.push(&text[start_byte..byte_end(i)]);
                continue;
            }

            if j == len {
                i = j;
                pieces.push(&text[start_byte..byte_end(i)]);
            } else if j - i > 1 {
                i = j - 1;
                pieces.push(&text[start_byte..byte_end(i)]);
            } else {
                i = j;
                pieces.push(&text[start_byte..byte_end(i)]);
            }
            continue;
        }

        i += 1;
        pieces.push(&text[start_byte..byte_end(i)]);
    }

    pieces
}

/// Zero-dependency Hugging Face `tokenizer.json` BPE tokenizer for `LFM3-1.7B`.
pub struct Lfm3Tokenizer {
    vocab: HashMap<String, u32>,
    id_to_token: HashMap<u32, String>,
    merges: HashMap<(u32, u32), (u32, u32)>,
    added_tokens: HashMap<String, u32>,
    added_token_ids: HashSet<u32>,
    special_token_ids: HashSet<u32>,
    sorted_added_tokens: Vec<(String, u32)>,
    byte_to_char: [char; 256],
    char_to_byte: HashMap<char, u8>,
    bos_token_id: Option<u32>,
    eos_token_id: Option<u32>,
    pad_token_id: Option<u32>,
    word_cache: Mutex<HashMap<String, Vec<u32>>>,
}

impl Lfm3Tokenizer {
    pub fn from_tokenizer_json_path(path: &Path) -> io::Result<Self> {
        let content = fs::read_to_string(path)?;
        Self::from_tokenizer_json_str(&content)
            .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
    }

    pub fn from_tokenizer_json_str(json: &str) -> Result<Self, String> {
        let root = mini_json::parse(json)?;
        let root_obj = root
            .as_object()
            .ok_or("tokenizer.json root must be an object")?;

        let model = root_obj
            .get("model")
            .and_then(|v| v.as_object())
            .ok_or("missing 'model' object in tokenizer.json")?;

        if let Some(mtype) = model.get("type").and_then(|v| v.as_str()) {
            if mtype != "BPE" {
                return Err(format!("unsupported model.type '{mtype}', expected 'BPE'"));
            }
        }

        let vocab_obj = model
            .get("vocab")
            .and_then(|v| v.as_object())
            .ok_or("missing 'model.vocab' object")?;

        let mut vocab = HashMap::with_capacity(vocab_obj.len());
        for (tok, id_val) in vocab_obj {
            let id = id_val
                .as_u64()
                .ok_or_else(|| format!("non-integer id for vocab token '{tok}'"))?
                as u32;
            vocab.insert(tok.clone(), id);
        }

        let merges_arr = model
            .get("merges")
            .and_then(|v| v.as_array())
            .ok_or("missing 'model.merges' array")?;

        let mut merges = Vec::with_capacity(merges_arr.len());
        for entry in merges_arr {
            match entry {
                mini_json::Value::String(s) => {
                    if let Some((l, r)) = s.split_once(' ') {
                        merges.push((l.to_string(), r.to_string()));
                    } else {
                        return Err(format!("invalid merge string '{s}'"));
                    }
                }
                mini_json::Value::Array(pair) if pair.len() == 2 => {
                    let l = pair[0]
                        .as_str()
                        .ok_or("merge pair left element must be string")?;
                    let r = pair[1]
                        .as_str()
                        .ok_or("merge pair right element must be string")?;
                    merges.push((l.to_string(), r.to_string()));
                }
                _ => {
                    return Err(
                        "merge entry must be 'left right' string or [left, right] array"
                            .to_string(),
                    )
                }
            }
        }

        let mut added_tokens = Vec::new();
        if let Some(added_arr) = root_obj.get("added_tokens").and_then(|v| v.as_array()) {
            for item in added_arr {
                let obj = item
                    .as_object()
                    .ok_or("added_tokens entry must be an object")?;
                let id = obj
                    .get("id")
                    .and_then(|v| v.as_u64())
                    .ok_or("added_tokens entry missing integer 'id'")?
                    as u32;
                let content = obj
                    .get("content")
                    .and_then(|v| v.as_str())
                    .ok_or("added_tokens entry missing string 'content'")?;
                let special = obj
                    .get("special")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false);
                added_tokens.push((id, content.to_string(), special));
            }
        }

        Ok(Self::from_vocab_and_merges(vocab, merges, added_tokens))
    }

    pub fn from_vocab_and_merges(
        mut vocab: HashMap<String, u32>,
        merge_pairs: Vec<(String, String)>,
        added: Vec<(u32, String, bool)>,
    ) -> Self {
        let mut id_to_token: HashMap<u32, String> =
            vocab.iter().map(|(k, &v)| (v, k.clone())).collect();

        let mut added_tokens = HashMap::with_capacity(added.len());
        let mut added_token_ids = HashSet::with_capacity(added.len());
        let mut special_token_ids = HashSet::new();
        let mut sorted_added_tokens = Vec::with_capacity(added.len());

        for (id, content, special) in added {
            vocab.entry(content.clone()).or_insert(id);
            id_to_token.insert(id, content.clone());
            added_tokens.insert(content.clone(), id);
            added_token_ids.insert(id);
            if special {
                special_token_ids.insert(id);
            }
            sorted_added_tokens.push((content, id));
        }
        sorted_added_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()).then_with(|| a.0.cmp(&b.0)));

        let mut merges = HashMap::with_capacity(merge_pairs.len());
        let mut merged_buf = String::new();
        for (rank, (left, right)) in merge_pairs.into_iter().enumerate() {
            if let (Some(&lid), Some(&rid)) = (vocab.get(&left), vocab.get(&right)) {
                merged_buf.clear();
                merged_buf.push_str(&left);
                merged_buf.push_str(&right);
                if let Some(&mid) = vocab.get(&merged_buf) {
                    merges.insert((lid, rid), (rank as u32, mid));
                }
            }
        }

        let bos_token_id = added_tokens
            .get("<|startoftext|>")
            .or_else(|| vocab.get("<|startoftext|>"))
            .copied();
        let eos_token_id = added_tokens
            .get("<|im_end|>")
            .or_else(|| vocab.get("<|im_end|>"))
            .copied();
        let pad_token_id = added_tokens
            .get("<|pad|>")
            .or_else(|| vocab.get("<|pad|>"))
            .copied();

        let (byte_to_char, char_to_byte) = build_byte_level_tables();

        Self {
            vocab,
            id_to_token,
            merges,
            added_tokens,
            added_token_ids,
            special_token_ids,
            sorted_added_tokens,
            byte_to_char,
            char_to_byte,
            bos_token_id,
            eos_token_id,
            pad_token_id,
            word_cache: Mutex::new(HashMap::new()),
        }
    }

    pub fn vocab_size(&self) -> usize {
        self.id_to_token.len()
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.bos_token_id
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.eos_token_id
    }

    pub fn pad_token_id(&self) -> Option<u32> {
        self.pad_token_id
    }

    pub fn is_special_token(&self, id: u32) -> bool {
        self.special_token_ids.contains(&id)
    }

    pub fn token_to_id(&self, token: &str) -> Option<u32> {
        self.added_tokens
            .get(token)
            .or_else(|| self.vocab.get(token))
            .copied()
    }

    pub fn id_to_token(&self, id: u32) -> Option<&str> {
        self.id_to_token.get(&id).map(|s| s.as_str())
    }

    pub fn cache_len(&self) -> usize {
        self.word_cache.lock().map(|c| c.len()).unwrap_or(0)
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_token_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        let mut cursor = 0usize;
        let mut plain_start = 0usize;

        while cursor < text.len() {
            if let Some((tok, id)) = self.match_added_token_at(&text[cursor..]) {
                if plain_start < cursor {
                    self.encode_plain_segment(&text[plain_start..cursor], &mut out);
                }
                out.push(id);
                cursor += tok.len();
                plain_start = cursor;
            } else {
                let step = text[cursor..]
                    .chars()
                    .next()
                    .map(|c| c.len_utf8())
                    .unwrap_or(1);
                cursor += step;
            }
        }

        if plain_start < text.len() {
            self.encode_plain_segment(&text[plain_start..], &mut out);
        }

        out
    }

    fn match_added_token_at(&self, s: &str) -> Option<(&str, u32)> {
        if self.sorted_added_tokens.is_empty() {
            return None;
        }
        for (tok, id) in &self.sorted_added_tokens {
            if !tok.is_empty() && s.starts_with(tok.as_str()) {
                return Some((tok.as_str(), *id));
            }
        }
        None
    }

    fn encode_plain_segment(&self, segment: &str, out: &mut Vec<u32>) {
        for piece in pre_tokenize_llama3(segment) {
            if let Ok(cache) = self.word_cache.lock() {
                if let Some(cached) = cache.get(piece) {
                    out.extend_from_slice(cached);
                    continue;
                }
            }
            let encoded = self.bpe_encode_piece(piece);
            out.extend_from_slice(&encoded);
            if let Ok(mut cache) = self.word_cache.lock() {
                if cache.len() < WORD_CACHE_MAX_ENTRIES {
                    cache.insert(piece.to_string(), encoded);
                }
            }
        }
    }

    fn bpe_encode_piece(&self, piece: &str) -> Vec<u32> {
        let mut ids = Vec::with_capacity(piece.len());
        let mut ch_buf = [0u8; 4];

        for &b in piece.as_bytes() {
            let mapped = self.byte_to_char[b as usize];
            let s = mapped.encode_utf8(&mut ch_buf);
            if let Some(&id) = self.vocab.get(s) {
                ids.push(id);
            }
        }

        if ids.len() <= 1 || self.merges.is_empty() {
            return ids;
        }

        loop {
            let mut best_rank = u32::MAX;
            let mut best_pos = None;
            let mut best_merged_id = 0u32;

            for i in 0..ids.len() - 1 {
                if let Some(&(rank, mid)) = self.merges.get(&(ids[i], ids[i + 1])) {
                    if rank < best_rank {
                        best_rank = rank;
                        best_pos = Some(i);
                        best_merged_id = mid;
                    }
                }
            }

            match best_pos {
                Some(pos) => {
                    ids[pos] = best_merged_id;
                    ids.remove(pos + 1);
                    if ids.len() <= 1 {
                        break;
                    }
                }
                None => break,
            }
        }

        ids
    }

    pub fn decode(&self, ids: &[u32], skip_special: bool) -> String {
        let mut out = String::new();
        let mut byte_buf: Vec<u8> = Vec::new();

        let flush_bytes = |buf: &mut Vec<u8>, dst: &mut String| {
            if !buf.is_empty() {
                dst.push_str(&String::from_utf8_lossy(buf));
                buf.clear();
            }
        };

        for &id in ids {
            if self.added_token_ids.contains(&id) {
                if skip_special && self.special_token_ids.contains(&id) {
                    continue;
                }
                flush_bytes(&mut byte_buf, &mut out);
                if let Some(tok) = self.id_to_token.get(&id) {
                    out.push_str(tok);
                }
                continue;
            }
            if let Some(tok) = self.id_to_token.get(&id) {
                for ch in tok.chars() {
                    if let Some(&b) = self.char_to_byte.get(&ch) {
                        byte_buf.push(b);
                    } else {
                        flush_bytes(&mut byte_buf, &mut out);
                        out.push(ch);
                    }
                }
            }
        }

        flush_bytes(&mut byte_buf, &mut out);
        out
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallMessage {
    pub id: Option<String>,
    pub name: String,
    pub arguments_json: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub tool_calls: Vec<ToolCallMessage>,
}

impl ChatMessage {
    pub fn new(role: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: role.into(),
            content: content.into(),
            tool_calls: Vec::new(),
        }
    }

    pub fn assistant_with_tools(
        content: impl Into<String>,
        tool_calls: Vec<ToolCallMessage>,
    ) -> Self {
        Self {
            role: "assistant".to_string(),
            content: content.into(),
            tool_calls,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ChatTemplateOptions {
    pub add_generation_prompt: bool,
    pub enable_thinking: bool,
    pub preserve_thinking: bool,
}

impl Default for ChatTemplateOptions {
    fn default() -> Self {
        Self {
            add_generation_prompt: true,
            enable_thinking: true,
            preserve_thinking: false,
        }
    }
}

pub struct Lfm3ChatTemplate;

impl Lfm3ChatTemplate {
    pub fn render(
        messages: &[ChatMessage],
        tools_json: &[String],
        opts: &ChatTemplateOptions,
    ) -> String {
        let mut out = String::new();
        out.push_str("<|startoftext|>");

        let mut start_idx = 0usize;
        let has_leading_system = messages
            .first()
            .map(|m| m.role == "system")
            .unwrap_or(false);

        if has_leading_system || !tools_json.is_empty() {
            out.push_str("<|im_start|>system\n");
            let mut wrote_content = false;
            if has_leading_system {
                let sys = &messages[0].content;
                if !sys.is_empty() {
                    out.push_str(sys);
                    wrote_content = true;
                }
                start_idx = 1;
            }
            if !tools_json.is_empty() {
                if wrote_content {
                    out.push_str("\n\n");
                }
                out.push_str("<tools>\n");
                for tool in tools_json {
                    out.push_str(tool.trim());
                    out.push('\n');
                }
                out.push_str("</tools>");
            }
            out.push_str("<|im_end|>\n");
        }

        for msg in &messages[start_idx..] {
            match msg.role.as_str() {
                "system" | "user" => {
                    out.push_str("<|im_start|>");
                    out.push_str(&msg.role);
                    out.push('\n');
                    out.push_str(&msg.content);
                    out.push_str("<|im_end|>\n");
                }
                "assistant" => {
                    out.push_str("<|im_start|>assistant\n");
                    let body = if opts.preserve_thinking {
                        msg.content.clone()
                    } else {
                        strip_thinking_to_empty_tag(&msg.content)
                    };
                    out.push_str(&body);
                    for tc in &msg.tool_calls {
                        out.push_str(&format_tool_call_xml(&tc.name, &tc.arguments_json));
                    }
                    out.push_str("<|im_end|>\n");
                }
                "tool" => {
                    out.push_str("<|im_start|>tool\n<tool_response>\n");
                    out.push_str(&msg.content);
                    out.push_str("\n</tool_response><|im_end|>\n");
                }
                other => {
                    out.push_str("<|im_start|>");
                    out.push_str(other);
                    out.push('\n');
                    out.push_str(&msg.content);
                    out.push_str("<|im_end|>\n");
                }
            }
        }

        if opts.add_generation_prompt {
            if opts.enable_thinking {
                out.push_str("<|im_start|>assistant\n<think>");
            } else {
                out.push_str("<|im_start|>assistant\n<think></think>");
            }
        }

        out
    }
}

fn strip_thinking_to_empty_tag(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while let Some(open) = rest.find("<think>") {
        out.push_str(&rest[..open]);
        let after_open = &rest[open + "<think>".len()..];
        if let Some(close) = after_open.find("</think>") {
            out.push_str("<think></think>");
            rest = &after_open[close + "</think>".len()..];
        } else {
            out.push_str("<think></think>");
            rest = "";
            break;
        }
    }
    out.push_str(rest);
    out
}

fn format_tool_call_xml(name: &str, arguments_json: &str) -> String {
    let mut out = String::new();
    out.push_str("<tool_call>\n<function=");
    out.push_str(name);
    out.push_str(">\n");
    if let Ok(mini_json::Value::Object(map)) = mini_json::parse(arguments_json) {
        let mut keys: Vec<&String> = map.keys().collect();
        keys.sort();
        for k in keys {
            out.push_str("<parameter=");
            out.push_str(k);
            out.push_str(">\n");
            match &map[k] {
                mini_json::Value::String(s) => out.push_str(s),
                other => out.push_str(&other.to_json_string()),
            }
            out.push_str("\n</parameter>\n");
        }
    }
    out.push_str("</function>\n</tool_call>");
    out
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedToolCall {
    pub name: String,
    pub arguments: String,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedAssistantTurn {
    pub reasoning_content: Option<String>,
    pub content: String,
    pub thinking_closed: bool,
    pub tool_calls: Vec<ParsedToolCall>,
}

pub fn parse_lfm3_assistant_output(raw_text: &str, started_in_think: bool) -> ParsedAssistantTurn {
    let text = raw_text.split("<|im_end|>").next().unwrap_or(raw_text);

    let (reasoning_content, thinking_closed, remainder) = if started_in_think {
        if let Some(close_idx) = text.find("</think>") {
            let reasoning = text[..close_idx].trim();
            let reasoning_opt = if reasoning.is_empty() {
                None
            } else {
                Some(reasoning.to_string())
            };
            (reasoning_opt, true, &text[close_idx + "</think>".len()..])
        } else {
            let reasoning = text.trim();
            let reasoning_opt = if reasoning.is_empty() {
                None
            } else {
                Some(reasoning.to_string())
            };
            return ParsedAssistantTurn {
                reasoning_content: reasoning_opt,
                content: String::new(),
                thinking_closed: false,
                tool_calls: Vec::new(),
            };
        }
    } else if let Some(open_idx) = text.find("<think>") {
        let after_open = &text[open_idx + "<think>".len()..];
        if let Some(close_idx) = after_open.find("</think>") {
            let reasoning = after_open[..close_idx].trim();
            let reasoning_opt = if reasoning.is_empty() {
                None
            } else {
                Some(reasoning.to_string())
            };
            let after_close = &after_open[close_idx + "</think>".len()..];
            let (content, tool_calls) =
                extract_tool_calls(&format!("{}{}", &text[..open_idx], after_close));
            return ParsedAssistantTurn {
                reasoning_content: reasoning_opt,
                content,
                thinking_closed: true,
                tool_calls,
            };
        } else {
            let reasoning = after_open.trim();
            let reasoning_opt = if reasoning.is_empty() {
                None
            } else {
                Some(reasoning.to_string())
            };
            return ParsedAssistantTurn {
                reasoning_content: reasoning_opt,
                content: text[..open_idx].trim().to_string(),
                thinking_closed: false,
                tool_calls: Vec::new(),
            };
        }
    } else {
        (None, true, text)
    };

    let (content, tool_calls) = extract_tool_calls(remainder);
    ParsedAssistantTurn {
        reasoning_content,
        content,
        thinking_closed,
        tool_calls,
    }
}

fn extract_tool_calls(input: &str) -> (String, Vec<ParsedToolCall>) {
    let mut clean = String::new();
    let mut tool_calls = Vec::new();
    let mut rest = input;

    while let Some(open_idx) = rest.find("<tool_call>") {
        clean.push_str(&rest[..open_idx]);
        let after_open = &rest[open_idx + "<tool_call>".len()..];
        if let Some(close_idx) = after_open.find("</tool_call>") {
            let block = &after_open[..close_idx];
            if let Some(tc) = parse_tool_call_block(block) {
                tool_calls.push(tc);
            }
            rest = &after_open[close_idx + "</tool_call>".len()..];
        } else {
            rest = "";
            break;
        }
    }
    clean.push_str(rest);

    (clean.trim().to_string(), tool_calls)
}

fn parse_tool_call_block(block: &str) -> Option<ParsedToolCall> {
    let fn_open_start = block.find("<function=")?;
    let after_eq = &block[fn_open_start + "<function=".len()..];
    let fn_open_end = after_eq.find('>')?;
    let name = after_eq[..fn_open_end].trim().to_string();
    let fn_body_start = &after_eq[fn_open_end + 1..];
    let fn_body = fn_body_start
        .find("</function>")
        .map(|i| &fn_body_start[..i])
        .unwrap_or(fn_body_start);

    let mut params_json = String::from("{");
    let mut first = true;
    let mut rest = fn_body;

    while let Some(p_open) = rest.find("<parameter=") {
        let after_p_eq = &rest[p_open + "<parameter=".len()..];
        let Some(p_open_end) = after_p_eq.find('>') else {
            break;
        };
        let key = after_p_eq[..p_open_end].trim();
        let val_start = &after_p_eq[p_open_end + 1..];
        let Some(p_close) = val_start.find("</parameter>") else {
            break;
        };
        let raw_val = val_start[..p_close].trim_matches(|c| c == '\n' || c == '\r');

        if !first {
            params_json.push(',');
        }
        first = false;
        mini_json::write_escaped_string(key, &mut params_json);
        params_json.push(':');

        if !raw_val.is_empty() && mini_json::parse(raw_val).is_ok() {
            params_json.push_str(raw_val);
        } else {
            mini_json::write_escaped_string(raw_val, &mut params_json);
        }

        rest = &val_start[p_close + "</parameter>".len()..];
    }
    params_json.push('}');

    Some(ParsedToolCall {
        name,
        arguments: params_json,
    })
}
