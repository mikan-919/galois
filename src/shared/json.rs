//! Minimal zero-dependency JSON escaping and flat-field extraction helpers.

/// Escape a Rust string for safe inclusion inside a JSON string literal (excluding outer quotes).
pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 16);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                out.push_str(&format!("\\u{:04x}", c as u32));
            }
            c => out.push(c),
        }
    }
    out
}

/// Decode a JSON string literal starting at byte offset `start` (which must point to `'"'`).
/// Returns `(decoded_string, byte_offset_after_closing_quote)`.
pub fn decode_json_string_at(s: &str, start: usize) -> Option<(String, usize)> {
    let bytes = s.as_bytes();
    if start >= bytes.len() || bytes[start] != b'"' {
        return None;
    }
    let mut out = String::new();
    let mut i = start + 1;
    while i < s.len() {
        let b = bytes[i];
        if b == b'"' {
            return Some((out, i + 1));
        }
        if b == b'\\' {
            i += 1;
            if i >= bytes.len() {
                break;
            }
            match bytes[i] {
                b'"' => {
                    out.push('"');
                    i += 1;
                }
                b'\\' => {
                    out.push('\\');
                    i += 1;
                }
                b'/' => {
                    out.push('/');
                    i += 1;
                }
                b'n' => {
                    out.push('\n');
                    i += 1;
                }
                b'r' => {
                    out.push('\r');
                    i += 1;
                }
                b't' => {
                    out.push('\t');
                    i += 1;
                }
                b'b' => {
                    out.push('\u{0008}');
                    i += 1;
                }
                b'f' => {
                    out.push('\u{000c}');
                    i += 1;
                }
                b'u' if i + 4 < bytes.len() => {
                    let hex = &s[i + 1..i + 5];
                    if let Ok(code) = u16::from_str_radix(hex, 16) {
                        if let Some(ch) = char::from_u32(code as u32) {
                            out.push(ch);
                        }
                    }
                    i += 5;
                }
                _ => {
                    let ch = s[i..].chars().next().unwrap_or(' ');
                    out.push(ch);
                    i += ch.len_utf8();
                }
            }
        } else {
            let ch = s[i..].chars().next()?;
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    None
}

/// Find the byte slice immediately after `"key" : ` in `json`, preferring top-level (`depth == 1`)
/// object keys over nested sub-object keys and ignoring string-literal contents.
fn find_json_value_slice<'a>(json: &'a str, key: &str) -> Option<(&'a str, usize)> {
    let bytes = json.as_bytes();
    let mut i = 0usize;
    let mut brace_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut nested_fallback: Option<(&'a str, usize)> = None;

    while i < bytes.len() {
        match bytes[i] {
            b'{' => {
                brace_depth += 1;
                i += 1;
            }
            b'}' => {
                brace_depth = brace_depth.saturating_sub(1);
                i += 1;
            }
            b'[' => {
                bracket_depth += 1;
                i += 1;
            }
            b']' => {
                bracket_depth = bracket_depth.saturating_sub(1);
                i += 1;
            }
            b'"' => {
                let Some((decoded, after_quote)) = decode_json_string_at(json, i) else {
                    break;
                };
                let rest = json[after_quote..].trim_start();
                if let Some(after_colon) = rest.strip_prefix(':') {
                    if decoded == key {
                        let val_trimmed = after_colon.trim_start();
                        let offset = json.len() - val_trimmed.len();
                        if brace_depth == 1 && bracket_depth == 0 {
                            return Some((val_trimmed, offset));
                        }
                        if nested_fallback.is_none() {
                            nested_fallback = Some((val_trimmed, offset));
                        }
                    }
                    i = json.len() - after_colon.len();
                } else {
                    i = after_quote;
                }
            }
            _ => {
                i += 1;
            }
        }
    }
    nested_fallback
}

/// Extract a JSON string field (`"key": "value"`), decoding standard escape sequences.
pub fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let (val_trimmed, offset) = find_json_value_slice(json, key)?;
    if !val_trimmed.starts_with('"') {
        return None;
    }
    decode_json_string_at(json, offset).map(|(v, _)| v)
}

/// Extract a JSON numeric field (`"key": 1.5e-3` or quoted `"key": "1.5e-3"`).
pub fn extract_json_f64(json: &str, key: &str) -> Option<f64> {
    let (rest, _) = find_json_value_slice(json, key)?;
    if rest.starts_with("null") {
        return None;
    }
    let rest = rest.trim_start_matches('"');
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<f64>().ok()
}

/// Extract an unsigned 64-bit integer JSON field (`"key": 17179943659`).
pub fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    let (rest, _) = find_json_value_slice(json, key)?;
    if rest.starts_with("null") {
        return None;
    }
    let rest = rest.trim_start_matches('"');
    let end = rest
        .find(|c: char| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<u64>().ok()
}

/// Extract a JSON boolean field (`"key": true` / `"key": false`).
pub fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let (rest, _) = find_json_value_slice(json, key)?;
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_json_escape_and_decode_roundtrip() {
        let raw = "hello \"world\" \\ line1\nline2\t\x07日本語";
        let esc = json_escape(raw);
        let wrapped = format!("\"{}\"", esc);
        let (decoded, end) = decode_json_string_at(&wrapped, 0).expect("decode");
        assert_eq!(decoded, raw);
        assert_eq!(end, wrapped.len());
    }

    #[test]
    fn test_extract_json_fields() {
        let payload = r#"{"msg": "say \"name\"", "name": "galois\n02", "lr": 1.5e-3, "quoted": "42", "nullv": null, "flag": true, "off": false}"#;
        assert_eq!(
            extract_json_str(payload, "name").as_deref(),
            Some("galois\n02")
        );
        assert_eq!(extract_json_f64(payload, "lr"), Some(1.5e-3));
        assert_eq!(extract_json_f64(payload, "quoted"), Some(42.0));
        assert_eq!(extract_json_f64(payload, "nullv"), None);
        assert_eq!(extract_json_bool(payload, "flag"), Some(true));
        assert_eq!(extract_json_bool(payload, "off"), Some(false));
        assert_eq!(extract_json_str(payload, "missing"), None);
    }

    #[test]
    fn test_extract_top_level_over_nested_domains() {
        let manifest =
            r#"{"domains":{"sub":{"train_bytes":1315334829}},"train_bytes":17179943659}"#;
        assert_eq!(extract_json_u64(manifest, "train_bytes"), Some(17179943659));
        assert_eq!(
            extract_json_f64(manifest, "train_bytes"),
            Some(17179943659.0)
        );
    }
}
