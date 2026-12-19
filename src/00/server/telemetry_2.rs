#[allow(unused_imports)]
use super::*;

pub(crate) fn send_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
    let header = format!(
        "HTTP/1.1 {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        status,
        content_type,
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

pub(crate) fn url_decode(s: &str) -> String {
    let mut bytes = Vec::with_capacity(s.len());
    let raw = s.as_bytes();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%' && i + 2 < raw.len() {
            if let Ok(hex) = std::str::from_utf8(&raw[i + 1..i + 3]) {
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    bytes.push(v);
                    i += 3;
                    continue;
                }
            }
        } else if raw[i] == b'+' {
            bytes.push(b' ');
            i += 1;
            continue;
        }
        bytes.push(raw[i]);
        i += 1;
    }
    String::from_utf8_lossy(&bytes).into_owned()
}

pub(crate) fn handle_client(
    mut stream: TcpStream,
    cfg: Arc<ServerConfig>,
    gpu_cache: Arc<Mutex<CachedGpu>>,
) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
    let mut buf = [0u8; 4096];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let first_line = req.lines().next().unwrap_or("");
    let full_path = first_line.split_whitespace().nth(1).unwrap_or("/");
    let (path, query) = match full_path.split_once('?') {
        Some((p, q)) => (p, q),
        None => (full_path, ""),
    };

    if path == "/api/state" || path == "/api/data" {
        let mut req_log: Option<String> = None;
        for kv in query.split('&') {
            if let Some((k, v)) = kv.split_once('=') {
                if k == "log" && !v.is_empty() {
                    req_log = Some(url_decode(v));
                }
            }
        }
        let json = build_state_json(&cfg, req_log.as_deref(), &gpu_cache);
        send_response(
            &mut stream,
            "200 OK",
            "application/json; charset=utf-8",
            json.as_bytes(),
        );
    } else if path == "/health" {
        send_response(
            &mut stream,
            "200 OK",
            "application/json; charset=utf-8",
            b"{\"ok\":true}",
        );
    } else {
        let _ = &cfg.csv_paths;
        send_response(
            &mut stream,
            "200 OK",
            "text/html; charset=utf-8",
            DASHBOARD_HTML.as_bytes(),
        );
    }
}
