//! Shared bounded HTTP/1.1 framing and safe filesystem path validation helpers.

use std::io::{Read, Write};
use std::net::TcpStream;
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

pub const MAX_STUDIO_BODY_BYTES: usize = 4 * 1024 * 1024;
const MAX_HTTP_HEADER_BYTES: usize = 16 * 1024;

#[derive(Debug)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub body: String,
}

#[derive(Debug)]
pub enum HttpReadError {
    Io(std::io::Error),
    Empty,
    BadContentLength,
    PayloadTooLarge,
}

/// Validate a user-supplied filesystem path from an HTTP API before passing it to child CLI flags.
/// Rejects empty strings, control characters, leading `'-'` (CLI flag injection), and `'..'` traversal.
pub fn validate_safe_studio_path(raw: &str) -> Result<PathBuf, &'static str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("path must not be empty");
    }
    if trimmed.contains('\0') || trimmed.contains('\n') || trimmed.contains('\r') {
        return Err("path contains illegal control characters");
    }
    if trimmed.starts_with('-') {
        return Err("path must not start with '-'");
    }
    let p = Path::new(trimmed);
    for comp in p.components() {
        if matches!(comp, Component::ParentDir) {
            return Err("path must not contain '..' traversal");
        }
    }
    Ok(p.to_path_buf())
}

pub fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

/// Read an HTTP/1.1 request with bounded header/body sizes and a read timeout.
pub fn read_bounded_http_request(
    stream: &mut TcpStream,
    max_body_bytes: usize,
    timeout_secs: u64,
) -> Result<HttpRequest, HttpReadError> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(timeout_secs)));
    let mut buf = [0u8; MAX_HTTP_HEADER_BYTES];
    let mut n_read = 0usize;
    let mut header_end = None;

    loop {
        let n = stream.read(&mut buf[n_read..]).map_err(HttpReadError::Io)?;
        if n == 0 {
            break;
        }
        n_read += n;
        if let Some(pos) = find_subslice(&buf[..n_read], b"\r\n\r\n") {
            header_end = Some(pos + 4);
            break;
        }
        if n_read >= buf.len() {
            break;
        }
    }
    if n_read == 0 {
        return Err(HttpReadError::Empty);
    }

    let h_end = header_end.unwrap_or(n_read);
    let head_str = String::from_utf8_lossy(&buf[..h_end]);
    let first_line = head_str.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let content_len: usize = match head_str.lines().find_map(|l| {
        let low = l.to_ascii_lowercase();
        low.strip_prefix("content-length:")
            .map(|v| v.trim().to_string())
    }) {
        Some(raw) => match raw.parse::<usize>() {
            Ok(v) if v <= max_body_bytes => v,
            Ok(_) => return Err(HttpReadError::PayloadTooLarge),
            Err(_) => return Err(HttpReadError::BadContentLength),
        },
        None => 0,
    };

    let mut body_bytes = buf[h_end..n_read].to_vec();
    if body_bytes.len() > max_body_bytes {
        return Err(HttpReadError::PayloadTooLarge);
    }
    while body_bytes.len() < content_len {
        let remaining = content_len - body_bytes.len();
        let mut chunk = [0u8; 4096];
        let to_read = remaining.min(chunk.len());
        let n = stream
            .read(&mut chunk[..to_read])
            .map_err(HttpReadError::Io)?;
        if n == 0 {
            break;
        }
        body_bytes.extend_from_slice(&chunk[..n]);
    }
    body_bytes.truncate(content_len);
    let body = String::from_utf8_lossy(&body_bytes).into_owned();
    Ok(HttpRequest { method, path, body })
}

pub fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        413 => "Payload Too Large",
        _ => "Error",
    };
    let hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: close\r\n\r\n",
        status,
        reason,
        content_type,
        body.len()
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_validate_safe_studio_path() {
        assert!(validate_safe_studio_path("checkpoints_galois_02/studio_run").is_ok());
        assert!(validate_safe_studio_path("data/flagship/train.utf8").is_ok());
        assert!(validate_safe_studio_path("").is_err());
        assert!(validate_safe_studio_path("../etc/passwd").is_err());
        assert!(validate_safe_studio_path("checkpoints/../../tmp").is_err());
        assert!(validate_safe_studio_path("--evil-flag").is_err());
        assert!(validate_safe_studio_path("bad\0path").is_err());
    }

    #[test]
    fn test_find_subslice() {
        assert_eq!(
            find_subslice(b"GET / HTTP/1.1\r\n\r\nbody", b"\r\n\r\n"),
            Some(14)
        );
        assert_eq!(find_subslice(b"short", b"\r\n\r\n"), None);
        assert_eq!(find_subslice(b"abc", b""), None);
    }
}
