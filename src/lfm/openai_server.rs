//! Zero-dependency (`std`-only) OpenAI-compatible HTTP/1.1 + SSE streaming server
//! and `SessionPrefixCache` for `galois lfm serve`.

use std::collections::HashMap;
use std::io::{self, BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

const MAX_HTTP_HEADER_LINES: usize = 128;
const MAX_HTTP_HEADER_LINE_BYTES: usize = 16 * 1024;
const MAX_HTTP_BODY_BYTES: usize = 32 * 1024 * 1024;
const HTTP_READ_TIMEOUT_SECS: u64 = 30;

/// Sampling and decoding parameters passed to [`Lfm3Backend`].
#[derive(Debug, Clone)]
pub struct SamplingParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub repetition_penalty: f32,
    pub presence_penalty: f32,
    pub stop: Vec<String>,
    pub json_mode: bool,
    pub enable_thinking: bool,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            temperature: 0.1,
            top_p: 0.95,
            top_k: 50,
            repetition_penalty: 1.05,
            presence_penalty: 0.0,
            stop: Vec::new(),
            json_mode: false,
            enable_thinking: true,
        }
    }
}

/// Statistics returned by [`Lfm3Backend::generate_with_session`].
#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub reused_prefix_tokens: usize,
    pub finish_reason: String,
    pub raw_output: String,
}

/// Thread-safe inference backend trait decoupling the HTTP server from the model.
pub trait Lfm3Backend: Send + Sync {
    fn model_id(&self) -> &str;
    fn state_memory_mib(&self) -> f64;
    fn bank_cap(&self) -> usize;
    fn loc_window(&self) -> usize;
    fn tokenize(&self, text: &str, add_bos: bool) -> Vec<u32>;
    fn decode_tokens(&self, ids: &[u32], skip_special: bool) -> String;
    fn eos_token_id(&self) -> u32;
    fn generate_with_session(
        &self,
        session_key: Option<&str>,
        prompt_ids: &[u32],
        params: &SamplingParams,
        on_token: &mut dyn FnMut(u32, &str) -> bool,
    ) -> GenerationStats;
}

#[derive(Debug, Clone)]
struct CacheEntry<S> {
    session_key: String,
    tokens: Vec<u32>,
    state: S,
    last_used: u64,
}

/// Fixed-capacity LRU cache of `(prompt_tokens, state_snapshot)` entries for
/// incremental O(1) multi-turn prefix reuse.
pub struct SessionPrefixCache<S: Clone> {
    max_sessions: usize,
    tick: u64,
    entries: Vec<CacheEntry<S>>,
}

impl<S: Clone> SessionPrefixCache<S> {
    pub fn new(max_sessions: usize) -> Self {
        Self {
            max_sessions: max_sessions.max(1),
            tick: 0,
            entries: Vec::new(),
        }
    }

    pub fn capacity(&self) -> usize {
        self.max_sessions
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn lookup_prefix(
        &mut self,
        session_key: Option<&str>,
        prompt_ids: &[u32],
    ) -> Option<(usize, S)> {
        if prompt_ids.is_empty() || self.entries.is_empty() {
            return None;
        }

        let mut best_idx = None;
        let mut best_len = 0usize;

        if let Some(key) = session_key {
            if let Some((idx, entry)) = self
                .entries
                .iter()
                .enumerate()
                .find(|(_, e)| e.session_key == key)
            {
                let lcp = longest_common_prefix(&entry.tokens, prompt_ids);
                if lcp > 0 {
                    best_idx = Some(idx);
                    best_len = lcp;
                }
            }
        }

        if best_idx.is_none() {
            for (idx, entry) in self.entries.iter().enumerate() {
                let lcp = longest_common_prefix(&entry.tokens, prompt_ids);
                if lcp > best_len {
                    best_len = lcp;
                    best_idx = Some(idx);
                }
            }
        }

        if let Some(idx) = best_idx {
            self.tick += 1;
            self.entries[idx].last_used = self.tick;
            Some((best_len, self.entries[idx].state.clone()))
        } else {
            None
        }
    }

    pub fn insert(&mut self, session_key: impl Into<String>, tokens: Vec<u32>, state: S) {
        let key = session_key.into();
        self.tick += 1;
        let now = self.tick;

        if let Some(existing) = self.entries.iter_mut().find(|e| e.session_key == key) {
            existing.tokens = tokens;
            existing.state = state;
            existing.last_used = now;
            return;
        }

        if self.entries.len() >= self.max_sessions {
            if let Some((evict_idx, _)) = self
                .entries
                .iter()
                .enumerate()
                .min_by_key(|(_, e)| e.last_used)
            {
                self.entries.swap_remove(evict_idx);
            }
        }

        self.entries.push(CacheEntry {
            session_key: key,
            tokens,
            state,
            last_used: now,
        });
    }
}

fn longest_common_prefix(a: &[u32], b: &[u32]) -> usize {
    a.iter().zip(b.iter()).take_while(|(x, y)| x == y).count()
}

use super::tokenizer::mini_json::{self, Value as Json};
use super::tokenizer::{parse_lfm3_assistant_output, ParsedToolCall};

fn push_json_str(s: &str, out: &mut String) {
    mini_json::write_escaped_string(s, out);
}

fn json_quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    push_json_str(s, &mut out);
    out
}

fn parse_json(input: &str) -> Result<Json, String> {
    mini_json::parse(input)
}

fn render_chat_prompt(messages: &[Json], tools: &[Json], enable_thinking: bool) -> String {
    let mut out = String::from("<|startoftext|>");
    let mut idx = 0usize;
    let first_is_system = messages
        .first()
        .and_then(|m| m.as_object())
        .and_then(|o| o.get("role"))
        .and_then(|v| v.as_str())
        == Some("system");

    if first_is_system || !tools.is_empty() {
        out.push_str("<|im_start|>system\n");
        let mut wrote = false;
        if first_is_system {
            if let Some(c) = messages[0]
                .as_object()
                .and_then(|o| o.get("content"))
                .and_then(|v| v.as_str())
            {
                if !c.is_empty() {
                    out.push_str(c);
                    wrote = true;
                }
            }
            idx = 1;
        }
        if !tools.is_empty() {
            if wrote {
                out.push_str("\n\n");
            }
            out.push_str("<tools>\n");
            for t in tools {
                let fn_obj = t.as_object().and_then(|o| o.get("function")).unwrap_or(t);
                out.push_str(&fn_obj.to_json_string());
                out.push('\n');
            }
            out.push_str("</tools>");
        }
        out.push_str("<|im_end|>\n");
    }

    for msg in &messages[idx..] {
        let Some(obj) = msg.as_object() else { continue };
        let role = obj.get("role").and_then(|v| v.as_str()).unwrap_or("user");
        let content = obj.get("content").and_then(|v| v.as_str()).unwrap_or("");
        match role {
            "tool" => {
                out.push_str("<|im_start|>tool\n<tool_response>\n");
                out.push_str(content);
                out.push_str("\n</tool_response><|im_end|>\n");
            }
            _ => {
                out.push_str("<|im_start|>");
                out.push_str(role);
                out.push('\n');
                out.push_str(content);
                out.push_str("<|im_end|>\n");
            }
        }
    }

    if enable_thinking {
        out.push_str("<|im_start|>assistant\n<think>");
    } else {
        out.push_str("<|im_start|>assistant\n<think></think>");
    }
    out
}

pub struct OpenAiServer {
    listener: TcpListener,
    backend: Arc<dyn Lfm3Backend>,
}

impl OpenAiServer {
    pub fn bind(addr: &str, backend: Arc<dyn Lfm3Backend>) -> io::Result<Self> {
        let listener = TcpListener::bind(addr)?;
        Ok(Self { listener, backend })
    }

    pub fn local_addr(&self) -> io::Result<SocketAddr> {
        self.listener.local_addr()
    }

    pub fn serve_forever(&self) -> io::Result<()> {
        for incoming in self.listener.incoming() {
            match incoming {
                Ok(stream) => {
                    let backend = Arc::clone(&self.backend);
                    thread::spawn(move || {
                        let _ = handle_connection(stream, backend);
                    });
                }
                Err(e) => return Err(e),
            }
        }
        Ok(())
    }

    pub fn spawn_background(self) -> thread::JoinHandle<io::Result<()>> {
        thread::spawn(move || self.serve_forever())
    }
}

struct HttpRequest {
    method: String,
    path: String,
    headers: HashMap<String, String>,
    body: String,
}

enum HttpReadError {
    Io(io::Error),
    BadRequest(&'static str),
    HeadersTooLarge,
    PayloadTooLarge,
}

impl From<io::Error> for HttpReadError {
    fn from(e: io::Error) -> Self {
        Self::Io(e)
    }
}

fn read_bounded_line<R: BufRead>(
    reader: &mut R,
    max_bytes: usize,
) -> Result<Option<String>, HttpReadError> {
    let mut raw = Vec::new();
    let n = reader
        .by_ref()
        .take((max_bytes + 1) as u64)
        .read_until(b'\n', &mut raw)?;
    if n == 0 {
        return Ok(None);
    }
    if raw.len() > max_bytes {
        return Err(HttpReadError::HeadersTooLarge);
    }
    Ok(Some(String::from_utf8_lossy(&raw).into_owned()))
}

fn read_http_request(stream: &mut TcpStream) -> Result<HttpRequest, HttpReadError> {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(HTTP_READ_TIMEOUT_SECS)));
    let mut reader = BufReader::new(stream.try_clone()?);
    let request_line = match read_bounded_line(&mut reader, MAX_HTTP_HEADER_LINE_BYTES)? {
        Some(line) => line,
        None => {
            return Err(HttpReadError::Io(io::Error::new(
                io::ErrorKind::UnexpectedEof,
                "empty request",
            )));
        }
    };
    let parts: Vec<&str> = request_line.trim().split_whitespace().collect();
    if parts.len() < 2 {
        return Err(HttpReadError::BadRequest("malformed request line"));
    }
    let method = parts[0].to_string();
    let path = parts[1].split('?').next().unwrap_or(parts[1]).to_string();

    let mut headers = HashMap::new();
    let mut content_length = 0usize;
    let mut header_count = 0usize;
    loop {
        let Some(line) = read_bounded_line(&mut reader, MAX_HTTP_HEADER_LINE_BYTES)? else {
            break;
        };
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        header_count += 1;
        if header_count > MAX_HTTP_HEADER_LINES {
            return Err(HttpReadError::HeadersTooLarge);
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let vt = v.trim().to_string();
            if kl == "content-length" {
                content_length = vt
                    .parse::<usize>()
                    .map_err(|_| HttpReadError::BadRequest("invalid content-length"))?;
                if content_length > MAX_HTTP_BODY_BYTES {
                    return Err(HttpReadError::PayloadTooLarge);
                }
            }
            headers.insert(kl, vt);
        }
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body_bytes)?;
    }
    let body = String::from_utf8_lossy(&body_bytes).to_string();

    Ok(HttpRequest {
        method,
        path,
        headers,
        body,
    })
}

fn unix_timestamp() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn write_cors_headers(buf: &mut String) {
    buf.push_str("Access-Control-Allow-Origin: *\r\n");
    buf.push_str("Access-Control-Allow-Methods: GET, POST, OPTIONS\r\n");
    buf.push_str("Access-Control-Allow-Headers: Content-Type, Authorization, X-Session-Id\r\n");
}

fn send_json(stream: &mut TcpStream, status: &str, json_body: &str) -> io::Result<()> {
    let mut head = format!("HTTP/1.1 {status}\r\nContent-Type: application/json\r\n");
    write_cors_headers(&mut head);
    head.push_str(&format!(
        "Content-Length: {}\r\nConnection: close\r\n\r\n",
        json_body.len()
    ));
    stream.write_all(head.as_bytes())?;
    stream.write_all(json_body.as_bytes())?;
    stream.flush()
}

fn send_sse_headers(stream: &mut TcpStream) -> io::Result<()> {
    let mut head = String::from(
        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n",
    );
    write_cors_headers(&mut head);
    head.push_str("\r\n");
    stream.write_all(head.as_bytes())?;
    stream.flush()
}

fn send_sse_data(stream: &mut TcpStream, data: &str) -> io::Result<()> {
    stream.write_all(b"data: ")?;
    stream.write_all(data.as_bytes())?;
    stream.write_all(b"\n\n")?;
    stream.flush()
}

fn handle_connection(mut stream: TcpStream, backend: Arc<dyn Lfm3Backend>) -> io::Result<()> {
    let req = match read_http_request(&mut stream) {
        Ok(r) => r,
        Err(HttpReadError::PayloadTooLarge) => {
            return send_json(
                &mut stream,
                "413 Payload Too Large",
                "{\"error\":{\"message\":\"request body exceeds maximum allowed size\",\"type\":\"invalid_request_error\"}}",
            );
        }
        Err(HttpReadError::HeadersTooLarge) => {
            return send_json(
                &mut stream,
                "431 Request Header Fields Too Large",
                "{\"error\":{\"message\":\"request headers exceed maximum allowed size\",\"type\":\"invalid_request_error\"}}",
            );
        }
        Err(HttpReadError::BadRequest(msg)) => {
            let body = format!(
                "{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}",
                json_quote(msg)
            );
            return send_json(&mut stream, "400 Bad Request", &body);
        }
        Err(HttpReadError::Io(e)) => return Err(e),
    };

    if req.method == "OPTIONS" {
        let mut resp = String::from("HTTP/1.1 204 No Content\r\n");
        write_cors_headers(&mut resp);
        resp.push_str("Content-Length: 0\r\nConnection: close\r\n\r\n");
        stream.write_all(resp.as_bytes())?;
        return stream.flush();
    }

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/health") => {
            let body = format!(
                "{{\"status\":\"ok\",\"model\":{},\"constant_memory\":true,\"state_mib\":{:.3},\"bank_cap\":{},\"loc_window\":{}}}",
                json_quote(backend.model_id()),
                backend.state_memory_mib(),
                backend.bank_cap(),
                backend.loc_window()
            );
            send_json(&mut stream, "200 OK", &body)
        }
        ("GET", "/v1/models") => {
            let body = format!(
                "{{\"object\":\"list\",\"data\":[{{\"id\":{},\"object\":\"model\",\"created\":{},\"owned_by\":\"galois\"}}]}}",
                json_quote(backend.model_id()),
                unix_timestamp()
            );
            send_json(&mut stream, "200 OK", &body)
        }
        ("POST", "/v1/chat/completions") => handle_chat_completions(&mut stream, &req, &*backend),
        ("POST", "/v1/completions") => handle_completions(&mut stream, &req, &*backend),
        _ => send_json(
            &mut stream,
            "404 Not Found",
            "{\"error\":{\"message\":\"not found\",\"type\":\"invalid_request_error\"}}",
        ),
    }
}

fn as_num_f64(v: &Json) -> Option<f64> {
    match v {
        Json::Number(n) => Some(*n),
        _ => None,
    }
}

fn parse_sampling_params(obj: &HashMap<String, Json>) -> SamplingParams {
    let mut p = SamplingParams::default();
    if let Some(n) = obj
        .get("max_completion_tokens")
        .or_else(|| obj.get("max_tokens"))
        .and_then(as_num_f64)
    {
        p.max_tokens = (n as isize).max(1) as usize;
    }
    if let Some(v) = obj.get("temperature").and_then(as_num_f64) {
        p.temperature = v as f32;
    }
    if let Some(v) = obj.get("top_p").and_then(as_num_f64) {
        p.top_p = v as f32;
    }
    if let Some(v) = obj.get("top_k").and_then(as_num_f64) {
        p.top_k = (v as isize).max(0) as usize;
    }
    if let Some(v) = obj.get("repetition_penalty").and_then(as_num_f64) {
        p.repetition_penalty = v as f32;
    }
    if let Some(v) = obj.get("presence_penalty").and_then(as_num_f64) {
        p.presence_penalty = v as f32;
    }
    if let Some(stop_val) = obj.get("stop") {
        match stop_val {
            Json::String(s) => p.stop.push(s.clone()),
            Json::Array(arr) => {
                for item in arr {
                    if let Some(s) = item.as_str() {
                        p.stop.push(s.to_string());
                    }
                }
            }
            _ => {}
        }
    }
    if let Some(rf) = obj.get("response_format").and_then(|v| v.as_object()) {
        if rf.get("type").and_then(|v| v.as_str()) == Some("json_object") {
            p.json_mode = true;
        }
    }
    if let Some(kwargs) = obj.get("chat_template_kwargs").and_then(|v| v.as_object()) {
        if let Some(b) = kwargs.get("enable_thinking").and_then(|v| v.as_bool()) {
            p.enable_thinking = b;
        }
    }
    p
}

fn extract_session_key<'a>(
    obj: &'a HashMap<String, Json>,
    headers: &'a HashMap<String, String>,
) -> Option<&'a str> {
    headers
        .get("x-session-id")
        .map(|s| s.as_str())
        .or_else(|| obj.get("session_id").and_then(|v| v.as_str()))
        .or_else(|| obj.get("user").and_then(|v| v.as_str()))
}

fn format_tool_calls_json(tool_calls: &[ParsedToolCall], is_delta: bool) -> String {
    let mut out = String::from("[");
    for (i, tc) in tool_calls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        if is_delta {
            out.push_str(&format!(
                "{{\"index\":{i},\"id\":\"call_{i}\",\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                json_quote(&tc.name),
                json_quote(&tc.arguments)
            ));
        } else {
            out.push_str(&format!(
                "{{\"id\":\"call_{i}\",\"type\":\"function\",\"function\":{{\"name\":{},\"arguments\":{}}}}}",
                json_quote(&tc.name),
                json_quote(&tc.arguments)
            ));
        }
    }
    out.push(']');
    out
}

fn handle_chat_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    backend: &dyn Lfm3Backend,
) -> io::Result<()> {
    let parsed = match parse_json(&req.body) {
        Ok(v) => v,
        Err(e) => {
            return send_json(
                stream,
                "400 Bad Request",
                &format!(
                    "{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}",
                    json_quote(&e)
                ),
            );
        }
    };
    let Some(obj) = parsed.as_object() else {
        return send_json(
            stream,
            "400 Bad Request",
            "{\"error\":{\"message\":\"request body must be a JSON object\",\"type\":\"invalid_request_error\"}}",
        );
    };

    let messages = obj
        .get("messages")
        .and_then(|v| v.as_array())
        .unwrap_or(&[]);
    let tools = obj.get("tools").and_then(|v| v.as_array()).unwrap_or(&[]);
    let is_stream = obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let params = parse_sampling_params(obj);
    let session_key = extract_session_key(obj, &req.headers);

    let prompt = render_chat_prompt(messages, tools, params.enable_thinking);
    let prompt_ids = backend.tokenize(&prompt, false);
    let created = unix_timestamp();
    let req_id = format!("chatcmpl-{created}");
    let model = backend.model_id();

    if !is_stream {
        let mut raw_buf = String::new();
        let eos_id = backend.eos_token_id();
        let stats =
            backend.generate_with_session(session_key, &prompt_ids, &params, &mut |id, piece| {
                if id == eos_id {
                    return false;
                }
                raw_buf.push_str(piece);
                true
            });

        let full_raw = if raw_buf.is_empty() && !stats.raw_output.is_empty() {
            stats.raw_output.as_str()
        } else {
            raw_buf.as_str()
        };
        let parsed_out = parse_lfm3_assistant_output(full_raw, params.enable_thinking);
        let finish_reason = if !parsed_out.tool_calls.is_empty() {
            "tool_calls"
        } else if stats.finish_reason == "length" {
            "length"
        } else {
            "stop"
        };

        let reasoning_field = match &parsed_out.reasoning_content {
            Some(r) => json_quote(r),
            None => "null".to_string(),
        };
        let tool_calls_field = if parsed_out.tool_calls.is_empty() {
            "null".to_string()
        } else {
            format_tool_calls_json(&parsed_out.tool_calls, false)
        };
        let prompt_tok = if stats.prompt_tokens > 0 {
            stats.prompt_tokens
        } else {
            prompt_ids.len()
        };
        let total_tok = prompt_tok + stats.completion_tokens;

        let body = format!(
            "{{\"id\":{},\"object\":\"chat.completion\",\"created\":{created},\"model\":{},\
\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{},\"reasoning_content\":{reasoning_field},\"tool_calls\":{tool_calls_field}}},\"finish_reason\":{}}}],\
\"usage\":{{\"prompt_tokens\":{prompt_tok},\"completion_tokens\":{},\"total_tokens\":{total_tok},\"reused_prefix_tokens\":{}}}}}",
            json_quote(&req_id),
            json_quote(model),
            json_quote(&parsed_out.content),
            json_quote(finish_reason),
            stats.completion_tokens,
            stats.reused_prefix_tokens
        );
        return send_json(stream, "200 OK", &body);
    }

    send_sse_headers(stream)?;
    let role_chunk = format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"role\":\"assistant\"}},\"finish_reason\":null}}]}}",
        json_quote(&req_id),
        json_quote(model)
    );
    send_sse_data(stream, &role_chunk)?;

    let mut raw_buf = String::new();
    let mut emitted_reasoning = 0usize;
    let mut emitted_content = 0usize;
    let mut in_think = params.enable_thinking;
    let mut in_tool_call = false;
    let mut stream_err = false;
    let eos_id = backend.eos_token_id();

    let stats =
        backend.generate_with_session(session_key, &prompt_ids, &params, &mut |id, piece| {
            if id == eos_id {
                return false;
            }
            raw_buf.push_str(piece);

            let text = raw_buf.split("<|im_end|>").next().unwrap_or(&raw_buf);
            if in_think {
                if let Some(close) = text.find("</think>") {
                    let reasoning = &text[..close];
                    if reasoning.len() > emitted_reasoning {
                        let delta = &reasoning[emitted_reasoning..];
                        emitted_reasoning = reasoning.len();
                        let chunk = format!(
                            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}",
                            json_quote(&req_id),
                            json_quote(model),
                            json_quote(delta)
                        );
                        if send_sse_data(stream, &chunk).is_err() {
                            stream_err = true;
                            return false;
                        }
                    }
                    in_think = false;
                    let after = &text[close + "</think>".len()..];
                    if let Some(tc_pos) = after.find("<tool_call>") {
                        let content_slice = &after[..tc_pos];
                        if content_slice.len() > emitted_content {
                            let delta = &content_slice[emitted_content..];
                            emitted_content = content_slice.len();
                            let chunk = format!(
                                "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}",
                                json_quote(&req_id),
                                json_quote(model),
                                json_quote(delta)
                            );
                            if send_sse_data(stream, &chunk).is_err() {
                                stream_err = true;
                                return false;
                            }
                        }
                        in_tool_call = true;
                    } else if after.len() > emitted_content && !after.contains("<tool_call") {
                        let delta = &after[emitted_content..];
                        emitted_content = after.len();
                        let chunk = format!(
                            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}",
                            json_quote(&req_id),
                            json_quote(model),
                            json_quote(delta)
                        );
                        if send_sse_data(stream, &chunk).is_err() {
                            stream_err = true;
                            return false;
                        }
                    }
                } else if !text.ends_with('<')
                    && !text.ends_with("</")
                    && !text.ends_with("</t")
                    && !text.ends_with("</th")
                    && !text.ends_with("</thi")
                    && !text.ends_with("</thin")
                    && !text.ends_with("</think")
                    && text.len() > emitted_reasoning
                {
                    let delta = &text[emitted_reasoning..];
                    emitted_reasoning = text.len();
                    let chunk = format!(
                        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":{}}},\"finish_reason\":null}}]}}",
                        json_quote(&req_id),
                        json_quote(model),
                        json_quote(delta)
                    );
                    if send_sse_data(stream, &chunk).is_err() {
                        stream_err = true;
                        return false;
                    }
                }
            } else if !in_tool_call {
                let after = if params.enable_thinking {
                    text.find("</think>")
                        .map(|c| &text[c + "</think>".len()..])
                        .unwrap_or(text)
                } else {
                    text
                };
                if let Some(tc_pos) = after.find("<tool_call>") {
                    let content_slice = &after[..tc_pos];
                    if content_slice.len() > emitted_content {
                        let delta = &content_slice[emitted_content..];
                        emitted_content = content_slice.len();
                        let chunk = format!(
                            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}",
                            json_quote(&req_id),
                            json_quote(model),
                            json_quote(delta)
                        );
                        if send_sse_data(stream, &chunk).is_err() {
                            stream_err = true;
                            return false;
                        }
                    }
                    in_tool_call = true;
                } else if !after.contains('<') && after.len() > emitted_content {
                    let delta = &after[emitted_content..];
                    emitted_content = after.len();
                    let chunk = format!(
                        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"content\":{}}},\"finish_reason\":null}}]}}",
                        json_quote(&req_id),
                        json_quote(model),
                        json_quote(delta)
                    );
                    if send_sse_data(stream, &chunk).is_err() {
                        stream_err = true;
                        return false;
                    }
                }
            }
            true
        });

    if stream_err {
        return Ok(());
    }

    let final_parsed = parse_lfm3_assistant_output(&raw_buf, params.enable_thinking);
    if !final_parsed.tool_calls.is_empty() {
        let tc_chunk = format!(
            "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":{}}},\"finish_reason\":null}}]}}",
            json_quote(&req_id),
            json_quote(model),
            format_tool_calls_json(&final_parsed.tool_calls, true)
        );
        send_sse_data(stream, &tc_chunk)?;
    }

    let finish_reason = if !final_parsed.tool_calls.is_empty() {
        "tool_calls"
    } else if stats.finish_reason == "length" {
        "length"
    } else {
        "stop"
    };

    let final_chunk = format!(
        "{{\"id\":{},\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":{}}}]}}",
        json_quote(&req_id),
        json_quote(model),
        json_quote(finish_reason)
    );
    send_sse_data(stream, &final_chunk)?;
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}

fn handle_completions(
    stream: &mut TcpStream,
    req: &HttpRequest,
    backend: &dyn Lfm3Backend,
) -> io::Result<()> {
    let parsed = match parse_json(&req.body) {
        Ok(v) => v,
        Err(e) => {
            return send_json(
                stream,
                "400 Bad Request",
                &format!(
                    "{{\"error\":{{\"message\":{},\"type\":\"invalid_request_error\"}}}}",
                    json_quote(&e)
                ),
            );
        }
    };
    let Some(obj) = parsed.as_object() else {
        return send_json(
            stream,
            "400 Bad Request",
            "{\"error\":{\"message\":\"request body must be a JSON object\",\"type\":\"invalid_request_error\"}}",
        );
    };

    let prompt = obj.get("prompt").and_then(|v| v.as_str()).unwrap_or("");
    let is_stream = obj.get("stream").and_then(|v| v.as_bool()).unwrap_or(false);
    let params = parse_sampling_params(obj);
    let session_key = extract_session_key(obj, &req.headers);

    let prompt_ids = backend.tokenize(prompt, true);
    let created = unix_timestamp();
    let req_id = format!("cmpl-{created}");
    let model = backend.model_id();
    let eos_id = backend.eos_token_id();

    if !is_stream {
        let mut text = String::new();
        let stats =
            backend.generate_with_session(session_key, &prompt_ids, &params, &mut |id, piece| {
                if id == eos_id {
                    return false;
                }
                text.push_str(piece);
                true
            });
        let finish_reason = if stats.finish_reason == "length" {
            "length"
        } else {
            "stop"
        };
        let prompt_tok = if stats.prompt_tokens > 0 {
            stats.prompt_tokens
        } else {
            prompt_ids.len()
        };
        let body = format!(
            "{{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\
\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":{}}}],\
\"usage\":{{\"prompt_tokens\":{prompt_tok},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
            json_quote(&req_id),
            json_quote(model),
            json_quote(&text),
            json_quote(finish_reason),
            stats.completion_tokens,
            prompt_tok + stats.completion_tokens
        );
        return send_json(stream, "200 OK", &body);
    }

    send_sse_headers(stream)?;
    let stats =
        backend.generate_with_session(session_key, &prompt_ids, &params, &mut |id, piece| {
            if id == eos_id {
                return false;
            }
            let chunk = format!(
                "{{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"text\":{},\"finish_reason\":null}}]}}",
                json_quote(&req_id),
                json_quote(model),
                json_quote(piece)
            );
            send_sse_data(stream, &chunk).is_ok()
        });
    let finish_reason = if stats.finish_reason == "length" {
        "length"
    } else {
        "stop"
    };
    let final_chunk = format!(
        "{{\"id\":{},\"object\":\"text_completion\",\"created\":{created},\"model\":{},\"choices\":[{{\"index\":0,\"text\":\"\",\"finish_reason\":{}}}]}}",
        json_quote(&req_id),
        json_quote(model),
        json_quote(finish_reason)
    );
    send_sse_data(stream, &final_chunk)?;
    stream.write_all(b"data: [DONE]\n\n")?;
    stream.flush()
}
