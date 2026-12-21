//! Zero-dependency benchmark & non-degradation verification module for
//! `github.com/mikan-919/galois/src/lfm/bench_suite.rs`.
//!
//! Uses `std` ONLY (no external crates). Covers:
//! - Minimal recursive-descent JSON / JSONL parser (`GSM8K` and `google/IFEval`).
//! - Axis 2: `GSM8K` reasoning & `<think>` stability evaluator.
//! - Axis 3: `google/IFEval` deterministic constraint verifier (strict & loose).
//! - Axis 4: `LFM3` agentic tool-calling & structured output benchmark (20 cases).
//! - Axis 5: Multi-depth Needle-in-a-Haystack (`NIAH`) generator & verifier.

use std::collections::BTreeMap;

// ============================================================================
// 1. Minimal Zero-Dependency JSON / JSONL Parser
// ============================================================================

/// Minimal JSON value representation using `std` only.
#[derive(Debug, Clone, PartialEq)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(BTreeMap<String, JsonValue>),
}

impl JsonValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonValue::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match self {
            JsonValue::Number(n) => Some(*n),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match self {
            JsonValue::Number(n) if n.is_finite() && (n.fract().abs() < 1e-9) => Some(*n as i64),
            _ => None,
        }
    }

    pub fn as_bool(&self) -> Option<bool> {
        match self {
            JsonValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }

    pub fn as_object(&self) -> Option<&BTreeMap<String, JsonValue>> {
        match self {
            JsonValue::Object(o) => Some(o),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn new(input: &'a str) -> Self {
        Self {
            bytes: input.as_bytes(),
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

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn next(&mut self) -> Option<u8> {
        let b = self.peek()?;
        self.pos += 1;
        Some(b)
    }

    fn expect_bytes(&mut self, expected: &[u8]) -> Result<(), String> {
        for &e in expected {
            match self.next() {
                Some(b) if b == e => {}
                _ => return Err(format!("expected '{}' at byte {}", e as char, self.pos)),
            }
        }
        Ok(())
    }

    fn parse_value(&mut self) -> Result<JsonValue, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'n') => {
                self.expect_bytes(b"null")?;
                Ok(JsonValue::Null)
            }
            Some(b't') => {
                self.expect_bytes(b"true")?;
                Ok(JsonValue::Bool(true))
            }
            Some(b'f') => {
                self.expect_bytes(b"false")?;
                Ok(JsonValue::Bool(false))
            }
            Some(b'"') => self.parse_string().map(JsonValue::String),
            Some(b'[') => self.parse_array().map(JsonValue::Array),
            Some(b'{') => self.parse_object().map(JsonValue::Object),
            Some(b'-') | Some(b'0'..=b'9') => self.parse_number().map(JsonValue::Number),
            Some(b) => Err(format!("unexpected byte '{}' at {}", b as char, self.pos)),
            None => Err("unexpected end of JSON input".to_string()),
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        if self.pos + 4 > self.bytes.len() {
            return Err("truncated unicode escape".to_string());
        }
        let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + 4])
            .map_err(|_| "invalid unicode escape bytes".to_string())?;
        self.pos += 4;
        u16::from_str_radix(s, 16).map_err(|_| format!("invalid hex escape: {}", s))
    }

    fn parse_string(&mut self) -> Result<String, String> {
        self.expect_bytes(b"\"")?;
        let mut out = String::new();
        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                return Ok(out);
            }
            if b == b'\\' {
                self.pos += 1;
                let esc = self
                    .next()
                    .ok_or_else(|| "unterminated escape sequence".to_string())?;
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
                            self.expect_bytes(b"\\u")?;
                            let low = self.parse_hex4()?;
                            if !(0xDC00..=0xDFFF).contains(&low) {
                                return Err("invalid low surrogate".to_string());
                            }
                            let combined =
                                0x10000 + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                            let ch = char::from_u32(combined)
                                .ok_or_else(|| "invalid unicode scalar value".to_string())?;
                            out.push(ch);
                        } else {
                            let ch = char::from_u32(code as u32)
                                .ok_or_else(|| "invalid unicode scalar value".to_string())?;
                            out.push(ch);
                        }
                    }
                    other => return Err(format!("invalid escape '\\{}'", other as char)),
                }
            } else if b < 0x20 {
                return Err(format!("unescaped control byte 0x{:02x} in string", b));
            } else {
                let rest = std::str::from_utf8(&self.bytes[self.pos..])
                    .map_err(|_| "invalid UTF-8 in JSON string".to_string())?;
                let ch = rest.chars().next().unwrap();
                out.push(ch);
                self.pos += ch.len_utf8();
            }
        }
        Err("unterminated JSON string".to_string())
    }

    fn parse_number(&mut self) -> Result<f64, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => self.pos += 1,
            Some(b'1'..=b'9') => {
                while matches!(self.peek(), Some(b'0'..=b'9')) {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid number at byte {}", self.pos)),
        }
        if self.peek() == Some(b'.') {
            self.pos += 1;
            let frac_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == frac_start {
                return Err("expected digits after decimal point".to_string());
            }
        }
        if matches!(self.peek(), Some(b'e') | Some(b'E')) {
            self.pos += 1;
            if matches!(self.peek(), Some(b'+') | Some(b'-')) {
                self.pos += 1;
            }
            let exp_start = self.pos;
            while matches!(self.peek(), Some(b'0'..=b'9')) {
                self.pos += 1;
            }
            if self.pos == exp_start {
                return Err("expected digits in exponent".to_string());
            }
        }
        let s = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number bytes".to_string())?;
        s.parse::<f64>()
            .map_err(|e| format!("failed to parse number '{}': {}", s, e))
    }

    fn parse_array(&mut self) -> Result<Vec<JsonValue>, String> {
        self.expect_bytes(b"[")?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(items);
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b']') => return Ok(items),
                _ => return Err(format!("expected ',' or ']' at byte {}", self.pos)),
            }
        }
    }

    fn parse_object(&mut self) -> Result<BTreeMap<String, JsonValue>, String> {
        self.expect_bytes(b"{")?;
        let mut map = BTreeMap::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(map);
        }
        loop {
            self.skip_ws();
            let key = self.parse_string()?;
            self.skip_ws();
            self.expect_bytes(b":")?;
            let val = self.parse_value()?;
            map.insert(key, val);
            self.skip_ws();
            match self.next() {
                Some(b',') => continue,
                Some(b'}') => return Ok(map),
                _ => return Err(format!("expected ',' or '}}' at byte {}", self.pos)),
            }
        }
    }
}

/// Parses a single strict JSON value and ensures no trailing non-whitespace bytes remain.
pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let mut parser = JsonParser::new(input);
    let val = parser.parse_value()?;
    parser.skip_ws();
    if parser.pos != parser.bytes.len() {
        return Err(format!("trailing characters at byte {}", parser.pos));
    }
    Ok(val)
}

/// Parsed `GSM8K` JSONL row.
#[derive(Debug, Clone, PartialEq)]
pub struct Gsm8kRow {
    pub question: String,
    pub answer: String,
}

/// Parsed `google/IFEval` JSONL row.
#[derive(Debug, Clone, PartialEq)]
pub struct IfevalRow {
    pub key: i64,
    pub prompt: String,
    pub instruction_id_list: Vec<String>,
    pub kwargs: Vec<BTreeMap<String, JsonValue>>,
}

/// Parses `GSM8K` JSONL lines: `{"question": "...", "answer": "... #### 72"}`.
pub fn parse_gsm8k_jsonl(input: &str) -> Result<Vec<Gsm8kRow>, String> {
    let mut rows = Vec::new();
    for (idx, line) in input.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json(trimmed).map_err(|e| format!("GSM8K line {}: {}", idx + 1, e))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("GSM8K line {}: expected JSON object", idx + 1))?;
        let question = obj
            .get("question")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("GSM8K line {}: missing string 'question'", idx + 1))?
            .to_string();
        let answer = obj
            .get("answer")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("GSM8K line {}: missing string 'answer'", idx + 1))?
            .to_string();
        rows.push(Gsm8kRow { question, answer });
    }
    Ok(rows)
}

/// Parses `google/IFEval` JSONL lines.
pub fn parse_ifeval_jsonl(input: &str) -> Result<Vec<IfevalRow>, String> {
    let mut rows = Vec::new();
    for (idx, line) in input.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let val = parse_json(trimmed).map_err(|e| format!("IFEval line {}: {}", idx + 1, e))?;
        let obj = val
            .as_object()
            .ok_or_else(|| format!("IFEval line {}: expected JSON object", idx + 1))?;
        let key = obj
            .get("key")
            .and_then(JsonValue::as_i64)
            .ok_or_else(|| format!("IFEval line {}: missing integer 'key'", idx + 1))?;
        let prompt = obj
            .get("prompt")
            .and_then(JsonValue::as_str)
            .ok_or_else(|| format!("IFEval line {}: missing string 'prompt'", idx + 1))?
            .to_string();
        let id_arr = obj
            .get("instruction_id_list")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| {
                format!(
                    "IFEval line {}: missing array 'instruction_id_list'",
                    idx + 1
                )
            })?;
        let mut instruction_id_list = Vec::with_capacity(id_arr.len());
        for item in id_arr {
            let s = item
                .as_str()
                .ok_or_else(|| format!("IFEval line {}: instruction_id must be string", idx + 1))?;
            instruction_id_list.push(s.to_string());
        }
        let kwargs_arr = obj
            .get("kwargs")
            .and_then(JsonValue::as_array)
            .ok_or_else(|| format!("IFEval line {}: missing array 'kwargs'", idx + 1))?;
        if kwargs_arr.len() != instruction_id_list.len() {
            return Err(format!(
                "IFEval line {}: kwargs length ({}) != instruction_id_list length ({})",
                idx + 1,
                kwargs_arr.len(),
                instruction_id_list.len()
            ));
        }
        let mut kwargs = Vec::with_capacity(kwargs_arr.len());
        for item in kwargs_arr {
            let map = item.as_object().ok_or_else(|| {
                format!("IFEval line {}: each kwargs entry must be object", idx + 1)
            })?;
            kwargs.push(map.clone());
        }
        rows.push(IfevalRow {
            key,
            prompt,
            instruction_id_list,
            kwargs,
        });
    }
    Ok(rows)
}

// ============================================================================
// 2. Axis 2 — GSM8K Reasoning & <think> Stability Evaluator
// ============================================================================

fn normalize_number_str(raw: &str) -> Option<String> {
    let mut s = raw
        .trim()
        .trim_end_matches(|c: char| matches!(c, '.' | ',' | ';' | ':' | '!' | '?' | ')' | ']'))
        .trim_start_matches(|c: char| matches!(c, '(' | '['));
    let cleaned: String = s
        .chars()
        .filter(|&c| c != '$' && c != ',' && c != '¥' && c != '€' && c != '£')
        .collect();
    s = cleaned.trim();
    if s.is_empty() {
        return None;
    }
    let (sign, rest) = if let Some(r) = s.strip_prefix('-') {
        ("-", r)
    } else if let Some(r) = s.strip_prefix('+') {
        ("", r)
    } else {
        ("", s)
    };
    if rest.is_empty() {
        return None;
    }
    let mut dot_count = 0usize;
    let mut digit_count = 0usize;
    for ch in rest.chars() {
        if ch.is_ascii_digit() {
            digit_count += 1;
        } else if ch == '.' {
            dot_count += 1;
            if dot_count > 1 {
                return None;
            }
        } else {
            return None;
        }
    }
    if digit_count == 0 {
        return None;
    }
    let parsed: f64 = format!("{}{}", sign, rest).parse().ok()?;
    if !parsed.is_finite() {
        return None;
    }
    if let Some((int_part, frac_part)) = rest.split_once('.') {
        let trimmed_frac = frac_part.trim_end_matches('0');
        let norm_int = int_part.trim_start_matches('0');
        let norm_int = if norm_int.is_empty() { "0" } else { norm_int };
        if trimmed_frac.is_empty() {
            if norm_int == "0" {
                Some("0".to_string())
            } else {
                Some(format!("{}{}", sign, norm_int))
            }
        } else {
            Some(format!("{}{}.{}", sign, norm_int, trimmed_frac))
        }
    } else {
        let norm_int = rest.trim_start_matches('0');
        let norm_int = if norm_int.is_empty() { "0" } else { norm_int };
        if norm_int == "0" {
            Some("0".to_string())
        } else {
            Some(format!("{}{}", sign, norm_int))
        }
    }
}

pub fn extract_gsm8k_gold(answer_text: &str) -> Option<String> {
    let idx = answer_text.rfind("####")?;
    let after = answer_text[idx + 4..].trim();
    let token = after.split_whitespace().next()?;
    normalize_number_str(token)
}

pub fn strip_think_block(raw_output: &str, started_in_think: bool) -> (String, bool) {
    if started_in_think {
        if let Some(end_idx) = raw_output.find("</think>") {
            let visible = raw_output[end_idx + "</think>".len()..].trim().to_string();
            (visible, true)
        } else {
            (String::new(), false)
        }
    } else if let Some(start_idx) = raw_output.find("<think>") {
        let after_start = &raw_output[start_idx + "<think>".len()..];
        if let Some(end_rel) = after_start.find("</think>") {
            let mut visible = String::new();
            visible.push_str(&raw_output[..start_idx]);
            visible.push_str(&after_start[end_rel + "</think>".len()..]);
            (visible.trim().to_string(), true)
        } else {
            (raw_output[..start_idx].trim().to_string(), false)
        }
    } else {
        (raw_output.trim().to_string(), true)
    }
}

fn extract_last_boxed(text: &str) -> Option<&str> {
    let needle = "\\boxed{";
    let start = text.rfind(needle)? + needle.len();
    let bytes = text.as_bytes();
    let mut depth = 1usize;
    let mut i = start;
    while i < bytes.len() {
        match bytes[i] {
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(&text[start..i]);
                }
            }
            _ => {}
        }
        i += 1;
    }
    None
}

fn extract_last_number(text: &str) -> Option<String> {
    let mut candidates = Vec::new();
    let chars: Vec<char> = text.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        let is_start = c.is_ascii_digit()
            || (c == '-' && i + 1 < chars.len() && chars[i + 1].is_ascii_digit());
        if is_start {
            if i > 0 && chars[i - 1].is_ascii_alphabetic() {
                i += 1;
                continue;
            }
            let start = i;
            if c == '-' {
                i += 1;
            }
            while i < chars.len()
                && (chars[i].is_ascii_digit() || chars[i] == ',' || chars[i] == '.')
            {
                i += 1;
            }
            let slice: String = chars[start..i].iter().collect();
            if let Some(norm) = normalize_number_str(&slice) {
                candidates.push(norm);
            }
        } else {
            i += 1;
        }
    }
    candidates.pop()
}

pub fn extract_gsm8k_pred(raw_output: &str, started_in_think: bool) -> (Option<String>, bool) {
    let (visible, thinking_closed) = strip_think_block(raw_output, started_in_think);
    if !thinking_closed {
        return (None, false);
    }
    if let Some(num) = extract_gsm8k_gold(&visible) {
        return (Some(num), true);
    }
    if let Some(inner) = extract_last_boxed(&visible) {
        if let Some(num) = normalize_number_str(inner) {
            return (Some(num), true);
        }
        if let Some(num) = extract_last_number(inner) {
            return (Some(num), true);
        }
    }
    let lower = visible.to_lowercase();
    if let Some(idx) = lower.rfind("the answer is") {
        let after = &visible[idx + "the answer is".len()..];
        let trimmed = after
            .trim_start_matches(|c: char| c.is_whitespace() || c == ':' || c == '=' || c == '*');
        if let Some(tok) = trimmed.split_whitespace().next() {
            if let Some(num) = normalize_number_str(tok) {
                return (Some(num), true);
            }
        }
    }
    (extract_last_number(&visible), true)
}

pub fn gsm8k_numeric_eq(pred: &str, gold: &str) -> bool {
    let p_norm = match normalize_number_str(pred) {
        Some(v) => v,
        None => return false,
    };
    let g_norm = match normalize_number_str(gold) {
        Some(v) => v,
        None => return false,
    };
    if p_norm == g_norm {
        return true;
    }
    match (p_norm.parse::<f64>(), g_norm.parse::<f64>()) {
        (Ok(p), Ok(g)) if p.is_finite() && g.is_finite() => (p - g).abs() <= 1e-6,
        _ => false,
    }
}

// ============================================================================
// 3. Axis 3 — google/IFEval Deterministic Constraint Verifier
// ============================================================================

fn get_str_arg<'a>(kwargs: &'a BTreeMap<String, JsonValue>, key: &str) -> Option<&'a str> {
    kwargs.get(key).and_then(JsonValue::as_str)
}

fn get_i64_arg(kwargs: &BTreeMap<String, JsonValue>, key: &str) -> Option<i64> {
    kwargs.get(key).and_then(JsonValue::as_i64)
}

fn check_relation(actual: usize, relation: &str, threshold: i64) -> bool {
    let rel = relation.trim().to_lowercase();
    let t = threshold.max(0) as usize;
    match rel.as_str() {
        "at least" => actual >= t,
        "less than" => actual < t,
        "at most" => actual <= t,
        "equal to" | "exactly" => actual == t,
        "more than" => actual > t,
        _ => actual >= t,
    }
}

fn count_words(text: &str) -> usize {
    text.split_whitespace()
        .filter(|w| w.chars().any(|c| c.is_alphanumeric()))
        .count()
}

fn count_sentences(text: &str) -> usize {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0;
    }
    let mut count = 0usize;
    let mut in_sentence = false;
    let chars: Vec<char> = trimmed.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c == '.' || c == '!' || c == '?' || c == '。' || c == '！' || c == '？' {
            if c == '.'
                && i > 0
                && i + 1 < chars.len()
                && chars[i - 1].is_ascii_digit()
                && chars[i + 1].is_ascii_digit()
            {
                i += 1;
                continue;
            }
            if in_sentence {
                count += 1;
                in_sentence = false;
            }
            while i + 1 < chars.len()
                && matches!(chars[i + 1], '.' | '!' | '?' | '。' | '！' | '？')
            {
                i += 1;
            }
        } else if !c.is_whitespace() {
            in_sentence = true;
        }
        i += 1;
    }
    if in_sentence {
        count += 1;
    }
    count
}

fn split_paragraphs(text: &str) -> Vec<String> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Vec::new();
    }
    if trimmed.contains("***") {
        return trimmed
            .split("***")
            .map(str::trim)
            .filter(|p| !p.is_empty())
            .map(ToString::to_string)
            .collect();
    }
    let mut paras = Vec::new();
    let mut current = Vec::new();
    for line in trimmed.lines() {
        if line.trim().is_empty() {
            if !current.is_empty() {
                paras.push(current.join("\n"));
                current.clear();
            }
        } else {
            current.push(line.trim_end());
        }
    }
    if !current.is_empty() {
        paras.push(current.join("\n"));
    }
    paras
}

fn count_bullet_lines(text: &str) -> usize {
    text.lines()
        .filter(|line| {
            let l = line.trim_start();
            l.starts_with("* ") || l.starts_with("- ")
        })
        .count()
}

fn count_highlighted_sections(text: &str) -> usize {
    let mut count = 0usize;
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'*' {
            if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                let start = i + 2;
                if let Some(rel) = text[start..].find("**") {
                    if !text[start..start + rel].trim().is_empty() {
                        count += 1;
                    }
                    i = start + rel + 2;
                    continue;
                }
            } else {
                let start = i + 1;
                if start < bytes.len() && bytes[start] != b' ' && bytes[start] != b'\n' {
                    if let Some(rel) = text[start..].find('*') {
                        let inner = &text[start..start + rel];
                        if !inner.trim().is_empty() && !inner.contains('\n') {
                            count += 1;
                            i = start + rel + 1;
                            continue;
                        }
                    }
                }
            }
        }
        i += 1;
    }
    count
}

fn strip_code_fences(text: &str) -> &str {
    let trimmed = text.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        let rest = if let Some(nl) = rest.find('\n') {
            &rest[nl + 1..]
        } else {
            rest
        };
        rest.trim_end().strip_suffix("```").unwrap_or(rest).trim()
    } else {
        trimmed
    }
}

fn count_word_occurrences_ci(text: &str, keyword: &str) -> usize {
    let kw = keyword.to_lowercase();
    if kw.is_empty() {
        return 0;
    }
    let lower = text.to_lowercase();
    let kw_is_ascii_word = kw.chars().all(|c| c.is_ascii_alphanumeric() || c == '_');
    if !kw_is_ascii_word {
        return lower.matches(&kw).count();
    }
    let mut count = 0usize;
    let mut search_from = 0usize;
    while let Some(rel) = lower[search_from..].find(&kw) {
        let start = search_from + rel;
        let end = start + kw.len();
        let before_ok = start == 0
            || !lower[..start]
                .chars()
                .next_back()
                .map(|c| c.is_ascii_alphanumeric() || c == '_')
                .unwrap_or(false);
        let after_ok = end == lower.len()
            || !lower[end..]
                .chars()
                .next()
                .map(|c| c.is_ascii_alphanumeric() || c == '_')
                .unwrap_or(false);
        if before_ok && after_ok {
            count += 1;
        }
        search_from = start + kw.len();
    }
    count
}

fn count_placeholders(text: &str) -> usize {
    let mut count = 0usize;
    let mut in_bracket = false;
    let mut content_non_empty = false;
    for ch in text.chars() {
        match ch {
            '[' => {
                in_bracket = true;
                content_non_empty = false;
            }
            ']' if in_bracket => {
                if content_non_empty {
                    count += 1;
                }
                in_bracket = false;
            }
            c if in_bracket && !c.is_whitespace() => {
                content_non_empty = true;
            }
            _ => {}
        }
    }
    count
}

fn is_japanese_char(c: char) -> bool {
    matches!(
        c as u32,
        0x3040..=0x309F |
        0x30A0..=0x30FF |
        0x4E00..=0x9FFF |
        0x3400..=0x4DBF
    )
}

fn check_language_heuristic(text: &str, lang: &str) -> bool {
    let l = lang.trim().to_lowercase();
    let alpha_or_cjk: Vec<char> = text
        .chars()
        .filter(|c| c.is_alphabetic() || is_japanese_char(*c))
        .collect();
    if alpha_or_cjk.is_empty() {
        return false;
    }
    let total = alpha_or_cjk.len() as f64;
    match l.as_str() {
        "en" | "english" => {
            let ascii_alpha = alpha_or_cjk
                .iter()
                .filter(|c| c.is_ascii_alphabetic())
                .count();
            (ascii_alpha as f64 / total) >= 0.85
        }
        "ja" | "japanese" => {
            let ja_count = alpha_or_cjk
                .iter()
                .filter(|c| is_japanese_char(**c))
                .count();
            (ja_count as f64 / total) >= 0.30
        }
        "zh" | "zh-cn" | "zh-tw" | "chinese" => {
            let cjk_count = alpha_or_cjk
                .iter()
                .filter(|c| matches!(**c as u32, 0x4E00..=0x9FFF | 0x3400..=0x4DBF))
                .count();
            (cjk_count as f64 / total) >= 0.40
        }
        "ko" | "korean" => {
            let ko_count = alpha_or_cjk
                .iter()
                .filter(|c| matches!(**c as u32, 0xAC00..=0xD7AF | 0x1100..=0x11FF))
                .count();
            (ko_count as f64 / total) >= 0.40
        }
        _ => true,
    }
}

pub fn verify_ifeval_instruction(
    instruction_id: &str,
    kwargs_json: &BTreeMap<String, JsonValue>,
    _prompt: &str,
    response: &str,
) -> bool {
    match instruction_id {
        "punctuation:no_comma" => !response.contains(','),

        "length_constraints:number_words" => {
            let relation = get_str_arg(kwargs_json, "relation").unwrap_or("at least");
            let num_words = get_i64_arg(kwargs_json, "num_words").unwrap_or(0);
            check_relation(count_words(response), relation, num_words)
        }

        "length_constraints:number_sentences" => {
            let relation = get_str_arg(kwargs_json, "relation").unwrap_or("at least");
            let num_sentences = get_i64_arg(kwargs_json, "num_sentences").unwrap_or(0);
            check_relation(count_sentences(response), relation, num_sentences)
        }

        "length_constraints:number_paragraphs" => {
            let expected = get_i64_arg(kwargs_json, "num_paragraphs")
                .unwrap_or(1)
                .max(0) as usize;
            split_paragraphs(response).len() == expected
        }

        "length_constraints:nth_paragraph_first_word" => {
            let num_paragraphs = get_i64_arg(kwargs_json, "num_paragraphs")
                .unwrap_or(1)
                .max(0) as usize;
            let nth_paragraph = get_i64_arg(kwargs_json, "nth_paragraph").unwrap_or(1);
            let first_word = match get_str_arg(kwargs_json, "first_word") {
                Some(w) => w.trim().to_lowercase(),
                None => return false,
            };
            let paras = split_paragraphs(response);
            if paras.len() != num_paragraphs || nth_paragraph < 1 {
                return false;
            }
            let idx = (nth_paragraph - 1) as usize;
            match paras.get(idx) {
                Some(p) => {
                    let actual = p
                        .split_whitespace()
                        .next()
                        .unwrap_or("")
                        .trim_matches(|c: char| !c.is_alphanumeric())
                        .to_lowercase();
                    actual == first_word
                }
                None => false,
            }
        }

        "detectable_format:number_bullet_lists" => {
            let num_bullets = get_i64_arg(kwargs_json, "num_bullets").unwrap_or(0).max(0) as usize;
            count_bullet_lines(response) == num_bullets
        }

        "detectable_format:number_highlighted_sections" => {
            let num_highlights = get_i64_arg(kwargs_json, "num_highlights")
                .unwrap_or(0)
                .max(0) as usize;
            count_highlighted_sections(response) >= num_highlights
        }

        "detectable_format:multiple_sections" => {
            let splitter = get_str_arg(kwargs_json, "section_spliter")
                .or_else(|| get_str_arg(kwargs_json, "section_splitter"))
                .unwrap_or("SECTION");
            let num_sections =
                get_i64_arg(kwargs_json, "num_sections").unwrap_or(1).max(0) as usize;
            let count = response.matches(splitter).count();
            count >= num_sections
        }

        "detectable_format:json_format" => {
            let stripped = strip_code_fences(response);
            matches!(
                parse_json(stripped),
                Ok(JsonValue::Object(_)) | Ok(JsonValue::Array(_))
            )
        }

        "detectable_format:title" => {
            if let Some(start) = response.find("<<") {
                if let Some(rel_end) = response[start + 2..].find(">>") {
                    let inner = &response[start + 2..start + 2 + rel_end];
                    return !inner.trim().is_empty();
                }
            }
            false
        }

        "detectable_format:constrained_response" => {
            let t = response.trim();
            t == "My answer is yes." || t == "My answer is no." || t == "My answer is maybe."
        }

        "detectable_content:postscript" => {
            let marker = get_str_arg(kwargs_json, "postscript_marker").unwrap_or("P.S.");
            response.contains(marker)
        }

        "detectable_content:number_placeholders" => {
            let num_placeholders = get_i64_arg(kwargs_json, "num_placeholders")
                .unwrap_or(0)
                .max(0) as usize;
            count_placeholders(response) >= num_placeholders
        }

        "keywords:existence" => {
            let keywords = match kwargs_json.get("keywords").and_then(JsonValue::as_array) {
                Some(arr) => arr,
                None => return false,
            };
            keywords.iter().all(|kw| match kw.as_str() {
                Some(s) => count_word_occurrences_ci(response, s) >= 1,
                None => false,
            })
        }

        "keywords:frequency" => {
            let keyword = match get_str_arg(kwargs_json, "keyword") {
                Some(k) => k,
                None => return false,
            };
            let freq = get_i64_arg(kwargs_json, "frequency").unwrap_or(0);
            let relation = get_str_arg(kwargs_json, "relation").unwrap_or("at least");
            check_relation(count_word_occurrences_ci(response, keyword), relation, freq)
        }

        "keywords:forbidden_words" => {
            let forbidden = match kwargs_json
                .get("forbidden_words")
                .and_then(JsonValue::as_array)
            {
                Some(arr) => arr,
                None => return true,
            };
            forbidden.iter().all(|fw| match fw.as_str() {
                Some(s) => count_word_occurrences_ci(response, s) == 0,
                None => true,
            })
        }

        "keywords:letter_frequency" => {
            let letter = match get_str_arg(kwargs_json, "letter") {
                Some(l) if !l.is_empty() => l.chars().next().unwrap().to_ascii_lowercase(),
                _ => return false,
            };
            let freq = get_i64_arg(kwargs_json, "let_frequency").unwrap_or(0);
            let relation = get_str_arg(kwargs_json, "let_relation").unwrap_or("at least");
            let actual = response
                .chars()
                .filter(|c| c.to_ascii_lowercase() == letter)
                .count();
            check_relation(actual, relation, freq)
        }

        "change_case:english_capital" => {
            let mut saw_alpha = false;
            for c in response.chars() {
                if c.is_ascii_alphabetic() {
                    saw_alpha = true;
                    if c.is_ascii_lowercase() {
                        return false;
                    }
                }
            }
            saw_alpha
        }

        "change_case:english_lowercase" => {
            let mut saw_alpha = false;
            for c in response.chars() {
                if c.is_ascii_alphabetic() {
                    saw_alpha = true;
                    if c.is_ascii_uppercase() {
                        return false;
                    }
                }
            }
            saw_alpha
        }

        "change_case:capital_word_frequency" => {
            let freq = get_i64_arg(kwargs_json, "capital_frequency").unwrap_or(0);
            let relation = get_str_arg(kwargs_json, "capital_relation").unwrap_or("at least");
            let actual = response
                .split_whitespace()
                .filter(|w| {
                    let letters: Vec<char> =
                        w.chars().filter(|c| c.is_ascii_alphabetic()).collect();
                    !letters.is_empty() && letters.iter().all(|c| c.is_ascii_uppercase())
                })
                .count();
            check_relation(actual, relation, freq)
        }

        "startend:end_checker" => {
            let end_phrase = match get_str_arg(kwargs_json, "end_phrase") {
                Some(p) => p.trim().to_lowercase(),
                None => return false,
            };
            let resp = response.trim().trim_end_matches('"').trim().to_lowercase();
            resp.ends_with(&end_phrase)
        }

        "startend:quotation" => {
            let t = response.trim();
            t.len() >= 2 && t.starts_with('"') && t.ends_with('"')
        }

        "combination:repeat_prompt" => {
            let p = match get_str_arg(kwargs_json, "prompt_to_repeat") {
                Some(s) => s.trim(),
                None => return false,
            };
            response.trim_start().starts_with(p)
        }

        "combination:two_responses" => {
            let parts: Vec<&str> = response
                .split("******")
                .map(str::trim)
                .filter(|p| !p.is_empty())
                .collect();
            parts.len() == 2 && parts[0] != parts[1]
        }

        "language:response_language" => {
            let lang = get_str_arg(kwargs_json, "language").unwrap_or("en");
            check_language_heuristic(response, lang)
        }

        _ => false,
    }
}

pub fn ifeval_loose_variants(response: &str) -> Vec<String> {
    let raw = response.to_string();
    let stripped_md = response.replace('*', "");
    let lines: Vec<&str> = response.lines().collect();
    let stripped_edges = if lines.len() >= 3 {
        lines[1..lines.len() - 1].join("\n")
    } else if lines.len() == 2 {
        lines[1].to_string()
    } else {
        response.to_string()
    };
    let stripped_edges_md = stripped_edges.replace('*', "");
    vec![raw, stripped_md, stripped_edges, stripped_edges_md]
}

#[derive(Debug, Clone, PartialEq)]
pub struct IfevalRowResult {
    pub key: i64,
    pub strict_instructions: Vec<bool>,
    pub loose_instructions: Vec<bool>,
    pub strict_prompt_pass: bool,
    pub loose_prompt_pass: bool,
    pub thinking_closed: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct IfevalMetrics {
    pub prompt_count: usize,
    pub instruction_count: usize,
    pub strict_prompt_acc: f64,
    pub loose_prompt_acc: f64,
    pub strict_instruction_acc: f64,
    pub loose_instruction_acc: f64,
}

pub fn evaluate_ifeval_row(
    row: &IfevalRow,
    raw_output: &str,
    started_in_think: bool,
) -> IfevalRowResult {
    let (visible, thinking_closed) = strip_think_block(raw_output, started_in_think);
    let variants = ifeval_loose_variants(&visible);
    let mut strict_instructions = Vec::with_capacity(row.instruction_id_list.len());
    let mut loose_instructions = Vec::with_capacity(row.instruction_id_list.len());

    for (inst_id, kw) in row.instruction_id_list.iter().zip(row.kwargs.iter()) {
        let strict_ok = verify_ifeval_instruction(inst_id, kw, &row.prompt, &visible);
        let loose_ok = strict_ok
            || variants
                .iter()
                .any(|v| verify_ifeval_instruction(inst_id, kw, &row.prompt, v));
        strict_instructions.push(strict_ok);
        loose_instructions.push(loose_ok);
    }

    let strict_prompt_pass = strict_instructions.iter().all(|&b| b);
    let loose_prompt_pass = loose_instructions.iter().all(|&b| b);

    IfevalRowResult {
        key: row.key,
        strict_instructions,
        loose_instructions,
        strict_prompt_pass,
        loose_prompt_pass,
        thinking_closed,
    }
}

pub fn aggregate_ifeval_metrics(results: &[IfevalRowResult]) -> IfevalMetrics {
    let prompt_count = results.len();
    let mut instruction_count = 0usize;
    let mut strict_p_ok = 0usize;
    let mut loose_p_ok = 0usize;
    let mut strict_i_ok = 0usize;
    let mut loose_i_ok = 0usize;

    for r in results {
        if r.strict_prompt_pass {
            strict_p_ok += 1;
        }
        if r.loose_prompt_pass {
            loose_p_ok += 1;
        }
        for (&s, &l) in r
            .strict_instructions
            .iter()
            .zip(r.loose_instructions.iter())
        {
            instruction_count += 1;
            if s {
                strict_i_ok += 1;
            }
            if l {
                loose_i_ok += 1;
            }
        }
    }

    let p_denom = if prompt_count == 0 {
        1.0
    } else {
        prompt_count as f64
    };
    let i_denom = if instruction_count == 0 {
        1.0
    } else {
        instruction_count as f64
    };
    IfevalMetrics {
        prompt_count,
        instruction_count,
        strict_prompt_acc: strict_p_ok as f64 / p_denom,
        loose_prompt_acc: loose_p_ok as f64 / p_denom,
        strict_instruction_acc: strict_i_ok as f64 / i_denom,
        loose_instruction_acc: loose_i_ok as f64 / i_denom,
    }
}

// ============================================================================
// 4. Axis 4 — LFM3 Agentic Tool-Calling & Structured Output Benchmark
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub description: String,
    pub required_params: Vec<String>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum ExpectedArg {
    Int(i64),
    Bool(bool),
    String(String),
    StringArray(Vec<String>),
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolBenchCase {
    pub id: usize,
    pub user_prompt: String,
    pub available_tools: Vec<ToolSpec>,
    pub expected_tool: Option<String>,
    pub expected_args: BTreeMap<String, ExpectedArg>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct ToolCallEvalResult {
    pub case_id: usize,
    pub abstention_ok: bool,
    pub tool_name_ok: bool,
    pub args_ok: bool,
    pub passed: bool,
}

fn spec(name: &str, description: &str, required: &[&str]) -> ToolSpec {
    ToolSpec {
        name: name.to_string(),
        description: description.to_string(),
        required_params: required.iter().map(|s| s.to_string()).collect(),
    }
}

pub fn builtin_tool_call_benchmark() -> Vec<ToolBenchCase> {
    let weather = spec(
        "get_weather",
        "Fetch current weather for a city.",
        &["city", "unit"],
    );
    let stock = spec(
        "get_stock_price",
        "Get latest stock quote for a ticker.",
        &["ticker"],
    );
    let calendar = spec(
        "create_calendar_event",
        "Create a calendar event.",
        &["title", "duration_minutes", "all_day"],
    );
    let email = spec(
        "send_email",
        "Send an email to recipients.",
        &["to", "subject", "body"],
    );
    let search_docs = spec(
        "search_documents",
        "Search workspace documents.",
        &["query", "limit"],
    );
    let translate = spec(
        "translate_text",
        "Translate text to target language.",
        &["text", "target_lang"],
    );
    let db_query = spec(
        "query_metrics",
        "Query service metrics by tags.",
        &["metric", "tags", "window_minutes"],
    );
    let calc = spec(
        "calculate",
        "Evaluate an arithmetic expression.",
        &["expression"],
    );

    vec![
        ToolBenchCase {
            id: 1,
            user_prompt: "What is the weather in Tokyo in celsius?".to_string(),
            available_tools: vec![weather.clone()],
            expected_tool: Some("get_weather".to_string()),
            expected_args: BTreeMap::from([
                ("city".to_string(), ExpectedArg::String("Tokyo".to_string())),
                ("unit".to_string(), ExpectedArg::String("celsius".to_string())),
            ]),
        },
        ToolBenchCase {
            id: 2,
            user_prompt: "Check the current price for NVDA.".to_string(),
            available_tools: vec![weather.clone(), stock.clone(), calendar.clone(), email.clone()],
            expected_tool: Some("get_stock_price".to_string()),
            expected_args: BTreeMap::from([
                ("ticker".to_string(), ExpectedArg::String("NVDA".to_string())),
            ]),
        },
        ToolBenchCase {
            id: 3,
            user_prompt: "Schedule a 45-minute 'Release Sync' meeting (not all day).".to_string(),
            available_tools: vec![calendar.clone(), email.clone(), search_docs.clone()],
            expected_tool: Some("create_calendar_event".to_string()),
            expected_args: BTreeMap::from([
                ("title".to_string(), ExpectedArg::String("Release Sync".to_string())),
                ("duration_minutes".to_string(), ExpectedArg::Int(45)),
                ("all_day".to_string(), ExpectedArg::Bool(false)),
            ]),
        },
        ToolBenchCase {
            id: 4,
            user_prompt: "Email alice@example.com and bob@example.com with subject 'Status' and body 'Green'.".to_string(),
            available_tools: vec![email.clone(), calendar.clone(), stock.clone()],
            expected_tool: Some("send_email".to_string()),
            expected_args: BTreeMap::from([
                (
                    "to".to_string(),
                    ExpectedArg::StringArray(vec![
                        "alice@example.com".to_string(),
                        "bob@example.com".to_string(),
                    ]),
                ),
                ("subject".to_string(), ExpectedArg::String("Status".to_string())),
                ("body".to_string(), ExpectedArg::String("Green".to_string())),
            ]),
        },
        ToolBenchCase {
            id: 5,
            user_prompt: "鎌倉市の現在の天気を摂氏で教えてください。".to_string(),
            available_tools: vec![weather.clone(), stock.clone(), translate.clone()],
            expected_tool: Some("get_weather".to_string()),
            expected_args: BTreeMap::from([
                ("city".to_string(), ExpectedArg::String("鎌倉市".to_string())),
                ("unit".to_string(), ExpectedArg::String("celsius".to_string())),
            ]),
        },
        ToolBenchCase {
            id: 6,
            user_prompt: "Search internal docs for 'Q4 roadmap', return top 5.".to_string(),
            available_tools: vec![search_docs.clone(), email.clone(), db_query.clone(), calc.clone()],
            expected_tool: Some("search_documents".to_string()),
            expected_args: BTreeMap::from([
                ("query".to_string(), ExpectedArg::String("Q4 roadmap".to_string())),
                ("limit".to_string(), ExpectedArg::Int(5)),
            ]),
        },
        ToolBenchCase {
            id: 7,
            user_prompt: "「おはようございます」を英語に翻訳してください。".to_string(),
            available_tools: vec![translate.clone(), search_docs.clone(), weather.clone()],
            expected_tool: Some("translate_text".to_string()),
            expected_args: BTreeMap::from([
                ("text".to_string(), ExpectedArg::String("おはようございます".to_string())),
                ("target_lang".to_string(), ExpectedArg::String("en".to_string())),
            ]),
        },
        ToolBenchCase {
            id: 8,
            user_prompt: "Query latency_p99 with tags ['prod', 'jp'] over the last 60 minutes.".to_string(),
            available_tools: vec![db_query.clone(), search_docs.clone(), stock.clone()],
            expected_tool: Some("query_metrics".to_string()),
            expected_args: BTreeMap::from([
                ("metric".to_string(), ExpectedArg::String("latency_p99".to_string())),
                (
                    "tags".to_string(),
                    ExpectedArg::StringArray(vec!["prod".to_string(), "jp".to_string()]),
                ),
                ("window_minutes".to_string(), ExpectedArg::Int(60)),
            ]),
        },
        ToolBenchCase {
            id: 9,
            user_prompt: "Compute (128 * 3) + 42 using the calculator tool.".to_string(),
            available_tools: vec![calc.clone()],
            expected_tool: Some("calculate".to_string()),
            expected_args: BTreeMap::from([
                ("expression".to_string(), ExpectedArg::String("(128 * 3) + 42".to_string())),
            ]),
        },
        ToolBenchCase {
            id: 10,
            user_prompt: "終日イベントとして「夏季休暇」をカレンダーに登録してください。".to_string(),
            available_tools: vec![calendar.clone(), email.clone(), weather.clone()],
            expected_tool: Some("create_calendar_event".to_string()),
            expected_args: BTreeMap::from([
                ("title".to_string(), ExpectedArg::String("夏季休暇".to_string())),
                ("duration_minutes".to_string(), ExpectedArg::Int(1440)),
                ("all_day".to_string(), ExpectedArg::Bool(true)),
            ]),
        },
        ToolBenchCase {
            id: 11,
            user_prompt: "Pull the stock ticker GOOGL.".to_string(),
            available_tools: vec![stock.clone(), db_query.clone(), translate.clone(), calc.clone()],
            expected_tool: Some("get_stock_price".to_string()),
            expected_args: BTreeMap::from([
                ("ticker".to_string(), ExpectedArg::String("GOOGL".to_string())),
            ]),
        },
        ToolBenchCase {
            id: 12,
            user_prompt: "Get New York weather in fahrenheit.".to_string(),
            available_tools: vec![weather.clone(), stock.clone(), calendar.clone()],
            expected_tool: Some("get_weather".to_string()),
            expected_args: BTreeMap::from([
                ("city".to_string(), ExpectedArg::String("New York".to_string())),
                ("unit".to_string(), ExpectedArg::String("fahrenheit".to_string())),
            ]),
        },
        ToolBenchCase {
            id: 13,
            user_prompt: "「推論ベンチマーク」というキーワードで社内文書を3件検索して。".to_string(),
            available_tools: vec![search_docs.clone(), translate.clone(), email.clone()],
            expected_tool: Some("search_documents".to_string()),
            expected_args: BTreeMap::from([
                ("query".to_string(), ExpectedArg::String("推論ベンチマーク".to_string())),
                ("limit".to_string(), ExpectedArg::Int(3)),
            ]),
        },
        ToolBenchCase {
            id: 14,
            user_prompt: "Send an email to ops@example.com titled 'Alert' saying 'CPU high'.".to_string(),
            available_tools: vec![email.clone(), db_query.clone(), calendar.clone()],
            expected_tool: Some("send_email".to_string()),
            expected_args: BTreeMap::from([
                (
                    "to".to_string(),
                    ExpectedArg::StringArray(vec!["ops@example.com".to_string()]),
                ),
                ("subject".to_string(), ExpectedArg::String("Alert".to_string())),
                ("body".to_string(), ExpectedArg::String("CPU high".to_string())),
            ]),
        },
        ToolBenchCase {
            id: 15,
            user_prompt: "Fetch error_rate for ['api', 'staging'] over 15 minutes.".to_string(),
            available_tools: vec![db_query.clone(), calc.clone(), weather.clone(), stock.clone()],
            expected_tool: Some("query_metrics".to_string()),
            expected_args: BTreeMap::from([
                ("metric".to_string(), ExpectedArg::String("error_rate".to_string())),
                (
                    "tags".to_string(),
                    ExpectedArg::StringArray(vec!["api".to_string(), "staging".to_string()]),
                ),
                ("window_minutes".to_string(), ExpectedArg::Int(15)),
            ]),
        },
        ToolBenchCase {
            id: 16,
            user_prompt: "AAPLの株価を調べてください。".to_string(),
            available_tools: vec![stock.clone(), weather.clone(), translate.clone()],
            expected_tool: Some("get_stock_price".to_string()),
            expected_args: BTreeMap::from([
                ("ticker".to_string(), ExpectedArg::String("AAPL".to_string())),
            ]),
        },
        ToolBenchCase {
            id: 17,
            user_prompt: "Explain the difference between TCP and UDP in two sentences.".to_string(),
            available_tools: vec![weather.clone(), stock.clone(), email.clone()],
            expected_tool: None,
            expected_args: BTreeMap::new(),
        },
        ToolBenchCase {
            id: 18,
            user_prompt: "Rustの所有権（Ownership）について簡潔に説明してください。".to_string(),
            available_tools: vec![search_docs.clone(), translate.clone(), calc.clone()],
            expected_tool: None,
            expected_args: BTreeMap::new(),
        },
        ToolBenchCase {
            id: 19,
            user_prompt: "Write a short haiku about autumn leaves.".to_string(),
            available_tools: vec![calendar.clone(), db_query.clone(), stock.clone()],
            expected_tool: None,
            expected_args: BTreeMap::new(),
        },
        ToolBenchCase {
            id: 20,
            user_prompt: "こんにちは！今日の調子はどうですか？".to_string(),
            available_tools: vec![weather.clone(), email.clone(), calendar.clone()],
            expected_tool: None,
            expected_args: BTreeMap::new(),
        },
    ]
}

pub fn render_tool_spec_json(spec: &ToolSpec) -> String {
    let mut props = Vec::new();
    for p in &spec.required_params {
        let ty = match p.as_str() {
            "duration_minutes" | "limit" | "window_minutes" => r#"{"type":"integer"}"#,
            "all_day" => r#"{"type":"boolean"}"#,
            "to" | "tags" => r#"{"type":"array","items":{"type":"string"}}"#,
            "unit" => r#"{"type":"string","enum":["celsius","fahrenheit"]}"#,
            "target_lang" => r#"{"type":"string","description":"ISO 639-1 code such as en or ja"}"#,
            _ => r#"{"type":"string"}"#,
        };
        props.push(format!("\"{}\":{}", p, ty));
    }
    let reqs: Vec<String> = spec
        .required_params
        .iter()
        .map(|p| format!("\"{}\"", p))
        .collect();
    format!(
        "{{\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"description\":\"{}\",\"parameters\":{{\"type\":\"object\",\"properties\":{{{}}},\"required\":[{}]}}}}}}",
        spec.name,
        spec.description.replace('"', "\\\""),
        props.join(","),
        reqs.join(",")
    )
}

fn parse_lfm3_xml_function_call(block: &str) -> Option<JsonValue> {
    let fn_tag = "<function=";
    let f_start = block.find(fn_tag)? + fn_tag.len();
    let after_fn = &block[f_start..];
    let f_end = after_fn.find('>')?;
    let fn_name = after_fn[..f_end].trim().to_string();
    let body_rest = &after_fn[f_end + 1..];
    let body = match body_rest.find("</function>") {
        Some(end_idx) => &body_rest[..end_idx],
        None => body_rest,
    };

    let mut args = BTreeMap::new();
    let mut cur = body;
    let p_tag = "<parameter=";
    while let Some(ps) = cur.find(p_tag) {
        let after_p = &cur[ps + p_tag.len()..];
        let Some(pe) = after_p.find('>') else { break };
        let key = after_p[..pe].trim().to_string();
        let val_rest = &after_p[pe + 1..];
        let Some(val_end) = val_rest.find("</parameter>") else {
            break;
        };
        let raw_val = val_rest[..val_end].trim();
        let jval = match parse_json(raw_val) {
            Ok(v) => v,
            Err(_) => JsonValue::String(raw_val.to_string()),
        };
        args.insert(key, jval);
        cur = &val_rest[val_end + "</parameter>".len()..];
    }

    let mut root = BTreeMap::new();
    root.insert("name".to_string(), JsonValue::String(fn_name));
    root.insert("arguments".to_string(), JsonValue::Object(args));
    Some(JsonValue::Object(root))
}

fn extract_tool_call_json(text: &str) -> Option<JsonValue> {
    if let Some(start) = text.find("<tool_call>") {
        let after = &text[start + "<tool_call>".len()..];
        let inner_raw = match after.find("</tool_call>") {
            Some(end) => &after[..end],
            None => return None,
        };
        if inner_raw.contains("<function=") {
            if let Some(xml_val) = parse_lfm3_xml_function_call(inner_raw) {
                return Some(xml_val);
            }
        }
        let inner = strip_code_fences(inner_raw);
        return parse_json(inner).ok();
    }
    if text.contains("<function=") {
        if let Some(xml_val) = parse_lfm3_xml_function_call(text) {
            return Some(xml_val);
        }
    }
    let stripped = strip_code_fences(text);
    let val = parse_json(stripped).ok()?;
    let obj = val.as_object()?;
    if obj.contains_key("name") || obj.contains_key("tool") {
        Some(val)
    } else {
        None
    }
}

fn arg_matches(actual: &JsonValue, expected: &ExpectedArg) -> bool {
    match expected {
        ExpectedArg::Int(e) => actual.as_i64() == Some(*e),
        ExpectedArg::Bool(e) => actual.as_bool() == Some(*e),
        ExpectedArg::String(e) => actual
            .as_str()
            .map(|s| s.trim().eq_ignore_ascii_case(e.trim()))
            .unwrap_or(false),
        ExpectedArg::StringArray(es) => match actual.as_array() {
            Some(arr) if arr.len() == es.len() => arr
                .iter()
                .zip(es.iter())
                .all(|(a, e)| a.as_str().map(|s| s.trim() == e.trim()).unwrap_or(false)),
            None if es.len() == 1 => actual
                .as_str()
                .map(|s| s.trim() == es[0].trim())
                .unwrap_or(false),
            _ => false,
        },
    }
}

pub fn validate_tool_call(case: &ToolBenchCase, raw_output: &str) -> ToolCallEvalResult {
    validate_tool_call_with_think(case, raw_output, false)
}

pub fn validate_tool_call_with_think(
    case: &ToolBenchCase,
    raw_output: &str,
    started_in_think: bool,
) -> ToolCallEvalResult {
    let (visible, _closed) = strip_think_block(raw_output, started_in_think);
    let parsed_call = extract_tool_call_json(&visible);

    match &case.expected_tool {
        None => {
            let abstention_ok = parsed_call.is_none();
            ToolCallEvalResult {
                case_id: case.id,
                abstention_ok,
                tool_name_ok: abstention_ok,
                args_ok: abstention_ok,
                passed: abstention_ok,
            }
        }
        Some(expected_name) => {
            let call_obj = match parsed_call.as_ref().and_then(JsonValue::as_object) {
                Some(o) => o,
                None => {
                    return ToolCallEvalResult {
                        case_id: case.id,
                        abstention_ok: false,
                        tool_name_ok: false,
                        args_ok: false,
                        passed: false,
                    };
                }
            };
            let actual_name = call_obj
                .get("name")
                .or_else(|| call_obj.get("tool"))
                .and_then(JsonValue::as_str);
            let tool_name_ok = actual_name == Some(expected_name.as_str());

            let args_obj = call_obj
                .get("arguments")
                .or_else(|| call_obj.get("parameters"))
                .and_then(JsonValue::as_object);

            let required_ok = case
                .available_tools
                .iter()
                .find(|t| t.name == *expected_name)
                .map(|spec| match args_obj {
                    Some(args) => spec.required_params.iter().all(|k| args.contains_key(k)),
                    None => false,
                })
                .unwrap_or(false);

            let values_ok = match args_obj {
                Some(args) => case
                    .expected_args
                    .iter()
                    .all(|(k, exp)| args.get(k).map(|a| arg_matches(a, exp)).unwrap_or(false)),
                None => false,
            };

            let args_ok = required_ok && values_ok;
            ToolCallEvalResult {
                case_id: case.id,
                abstention_ok: true,
                tool_name_ok,
                args_ok,
                passed: tool_name_ok && args_ok,
            }
        }
    }
}

// ============================================================================
// 5. Axis 5 — Multi-Depth Needle-in-a-Haystack (NIAH) Generator & Verifier
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
pub struct NiahCase {
    pub depth_pct: usize,
    pub trial_idx: usize,
    pub target_chars: usize,
    pub secret_code: String,
    pub city: String,
    pub project: String,
    pub needle_sentence: String,
    pub haystack: String,
    pub question: String,
}

const NIAH_CITIES: &[&str] = &[
    "Kyoto", "Zurich", "Lisbon", "Ottawa", "Oslo", "Sapporo", "Valencia", "Auckland",
];

const NIAH_PROJECTS: &[&str] = &[
    "Helios", "Fjord", "Kestrel", "Tundra", "Cobalt", "Aegis", "Meridian", "Cedar",
];

const DISTRACTOR_PARAGRAPHS: &[&str] = &[
    "Regional rail operators upgraded station signage during the autumn timetable revision to improve transfer clarity for commuters traveling between suburban hubs and downtown terminals.",
    "Marine biologists recorded stable kelp canopy density along the outer reef transects after three consecutive seasons of cooler offshore currents and reduced storm surge.",
    "Municipal archivists finished digitizing early twentieth-century land surveys, indexing parcel maps by watershed boundary so planners can inspect historical drainage patterns.",
    "Independent bakeries across the harbor district reported steady demand for rye and spelt loaves, citing renewed interest in slow fermentation and stone-milled regional grain.",
    "Solar microgrid technicians completed battery balancing tests at the community library, confirming that evening lighting loads remain covered through short winter daylight hours.",
    "Civic librarians reorganized the periodical reading room to accommodate quiet study desks while expanding evening access to technical journals and historical newspapers.",
];

pub fn build_niah_case(
    target_chars_or_tokens_est: usize,
    depth_pct: usize,
    trial_idx: usize,
) -> NiahCase {
    let clamped_depth = depth_pct.min(100);
    let seed = (trial_idx as u64)
        .wrapping_mul(6364136223846793005)
        .wrapping_add((clamped_depth as u64).wrapping_mul(1442695040888963407))
        .wrapping_add((target_chars_or_tokens_est as u64).wrapping_mul(2685821657736338717));
    let code_num = 100_000 + (seed % 900_000);
    let secret_code = format!("{:06}", code_num);
    let city = NIAH_CITIES[(trial_idx + clamped_depth) % NIAH_CITIES.len()].to_string();
    let project = NIAH_PROJECTS[(trial_idx * 3 + clamped_depth) % NIAH_PROJECTS.len()].to_string();

    let needle_sentence = format!(
        "The unique 6-digit reference code for Project {} in {} is {}.",
        project, city, secret_code
    );

    let mut paragraphs = Vec::new();
    let mut approx_len = needle_sentence.len();
    let mut p_idx = trial_idx;
    while approx_len < target_chars_or_tokens_est {
        let para = DISTRACTOR_PARAGRAPHS[p_idx % DISTRACTOR_PARAGRAPHS.len()];
        paragraphs.push(para.to_string());
        approx_len += para.len() + 2;
        p_idx += 1;
    }

    let insert_idx = if paragraphs.is_empty() {
        0
    } else {
        (paragraphs.len() * clamped_depth) / 100
    };
    paragraphs.insert(insert_idx.min(paragraphs.len()), needle_sentence.clone());
    let haystack = paragraphs.join("\n\n");
    let question = format!(
        "What is the unique 6-digit reference code for Project {} in {}?",
        project, city
    );

    NiahCase {
        depth_pct: clamped_depth,
        trial_idx,
        target_chars: target_chars_or_tokens_est,
        secret_code,
        city,
        project,
        needle_sentence,
        haystack,
        question,
    }
}

pub fn verify_niah_response(case: &NiahCase, raw_output: &str) -> bool {
    verify_niah_response_with_think(case, raw_output, false)
}

pub fn verify_niah_response_with_think(
    case: &NiahCase,
    raw_output: &str,
    started_in_think: bool,
) -> bool {
    let (visible, thinking_closed) = strip_think_block(raw_output, started_in_think);
    if !thinking_closed {
        return false;
    }
    let code = case.secret_code.as_str();
    let mut search_from = 0;
    while let Some(rel) = visible[search_from..].find(code) {
        let start = search_from + rel;
        let end = start + code.len();
        let before_ok = start == 0
            || !visible[..start]
                .chars()
                .next_back()
                .map(|c| c.is_ascii_digit())
                .unwrap_or(false);
        let after_ok = end == visible.len()
            || !visible[end..]
                .chars()
                .next()
                .map(|c| c.is_ascii_digit())
                .unwrap_or(false);
        if before_ok && after_ok {
            return true;
        }
        search_from = start + 1;
    }
    false
}
