//! Ephemeral Process-Bound Live Studio HUD Server for `galois_03_runner` (`0` External Crates).
//!
//! Bound strictly to the lifetime of an active `galois_03_runner train` execution:
//!   - Starts automatically in-process when training begins (probing `:8086..=8105` by default,
//!     or an explicit `--hud-port <port>` / `--hud-addr <ip:port>`; disable with `--no-hud`).
//!   - Zero GPU / training-loop overhead: idle step-boundary control check is a single `AtomicBool`
//!     load (`< 1 ns`), `nvidia-smi` + checkpoint directory polling runs asynchronously on a 2s
//!     background thread, and SSE JSON serialization is skipped when 0 browser tabs are connected.
//!   - Automatic teardown via RAII `Drop`: broadcasts final state (`event: shutdown`) to all active
//!     SSE tabs, closes sockets, wakes `TcpListener::accept`, and joins background threads so the
//!     server disappears the instant the runner finishes or pauses.

use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{Shutdown, SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::super::artifacts::{now_unix_secs, sidecar_path_for_ckpt};
use super::super::model::Galois03Model;
use super::ipc::{
    extract_json_f64, extract_json_str, json_escape, G03HotKnobs, G03TelemetryPoint, StudioCommand,
};
use super::live_hud_html::LIVE_HUD_INDEX_HTML;

pub const DEFAULT_HUD_BASE_PORT: u16 = 8086;
pub const DEFAULT_HUD_PORT_SPAN: u16 = 20;
const MAX_TELEMETRY_HISTORY: usize = 640;

#[derive(Clone, Debug)]
pub struct LiveHudMeta {
    pub pid: u32,
    pub started_unix: u64,
    pub git_head: String,
    pub preset: String,
    pub unique_params: usize,
    pub effective_params: usize,
    pub stage: String,
    pub run_id: String,
    pub ckpt_dir: PathBuf,
    pub active_corpus_path: String,
    pub active_corpus_bytes: u64,
    pub active_corpus_fp: String,
    pub dataset_cursor: u64,
    pub total_bytes_seen: u64,
    pub cooldown_corpus_path: Option<String>,
    pub cooldown_switched: bool,
    pub val_corpus_path: String,
    pub val_corpus_fp: String,
    pub seq_bytes: usize,
    pub batch_size: usize,
    pub micro_batch_size: usize,
    pub warmup_steps: usize,
    pub decay_start_step: usize,
    pub state: String,
    pub step: usize,
    pub total_steps: usize,
    pub active_loops: usize,
    pub wsd_phase: String,
    pub train_mode: String,
    pub base_lr: f32,
    pub current_lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub best_val_bpb: f64,
    pub best_biblock_bpb: f64,
    pub last_ckpt: String,
    pub message: String,
    pub sample_prompt: String,
    pub sample_anchor: String,
}

#[derive(Clone, Debug, Default)]
pub struct LiveGpuStats {
    pub name: String,
    pub mem_used_mib: u64,
    pub mem_total_mib: u64,
    pub util_pct: u64,
    pub temp_c: u64,
    pub power_w: f64,
    pub est_kwh: f64,
}

#[derive(Clone, Debug)]
pub struct LiveCkptEntry {
    pub name: String,
    pub size_mib: f64,
    pub step: Option<usize>,
    pub best_val_bpb: Option<f64>,
    pub modified_unix: u64,
}

#[derive(Default)]
pub struct LiveHudStepControls {
    pub knobs: Option<G03HotKnobs>,
    pub command: Option<StudioCommand>,
    pub sample_now: bool,
}

struct LiveHudInner {
    meta: LiveHudMeta,
    gpu: LiveGpuStats,
    last_power_instant: Instant,
    checkpoints: Vec<LiveCkptEntry>,
    telemetry: Vec<G03TelemetryPoint>,
    pending_knobs: Option<G03HotKnobs>,
    pending_cmd: Option<StudioCommand>,
    sample_now: bool,
}

struct LiveHudShared {
    shutdown: AtomicBool,
    closed: AtomicBool,
    has_pending_control: AtomicBool,
    ckpt_refresh_needed: AtomicBool,
    inner: Mutex<LiveHudInner>,
    sse_clients: Mutex<Vec<TcpStream>>,
}

pub struct LiveHudServer {
    local_addr: SocketAddr,
    shared: Arc<LiveHudShared>,
    accept_thread: Option<JoinHandle<()>>,
    poller_thread: Option<JoinHandle<()>>,
}

impl LiveHudServer {
    /// Starts the ephemeral in-process HTTP + SSE Live Studio HUD server.
    /// If `explicit_port` is `None`, probes `DEFAULT_HUD_BASE_PORT..` for a free port.
    /// If `explicit_port` is `Some(0)`, lets the OS assign an ephemeral free port (useful for tests).
    pub fn start(
        bind_ip: &str,
        explicit_port: Option<u16>,
        initial_meta: LiveHudMeta,
    ) -> std::io::Result<Self> {
        let listener = match explicit_port {
            Some(p) => TcpListener::bind(format!("{}:{}", bind_ip, p))?,
            None => {
                let mut bound = None;
                let mut last_err = None;
                for offset in 0..DEFAULT_HUD_PORT_SPAN {
                    let cand = DEFAULT_HUD_BASE_PORT + offset;
                    match TcpListener::bind(format!("{}:{}", bind_ip, cand)) {
                        Ok(l) => {
                            bound = Some(l);
                            break;
                        }
                        Err(e) => last_err = Some(e),
                    }
                }
                match bound {
                    Some(l) => l,
                    None => {
                        return Err(last_err.unwrap_or_else(|| {
                            std::io::Error::new(
                                std::io::ErrorKind::AddrInUse,
                                "No free HUD port in 8086..8106",
                            )
                        }))
                    }
                }
            }
        };

        let local_addr = listener.local_addr()?;
        let mut init_gpu = query_nvidia_smi();
        init_gpu.est_kwh = 0.0;
        let init_ckpts = scan_run_checkpoints(&initial_meta.ckpt_dir);

        let shared = Arc::new(LiveHudShared {
            shutdown: AtomicBool::new(false),
            closed: AtomicBool::new(false),
            has_pending_control: AtomicBool::new(false),
            ckpt_refresh_needed: AtomicBool::new(false),
            inner: Mutex::new(LiveHudInner {
                meta: initial_meta,
                gpu: init_gpu,
                last_power_instant: Instant::now(),
                checkpoints: init_ckpts,
                telemetry: Vec::with_capacity(256),
                pending_knobs: None,
                pending_cmd: None,
                sample_now: false,
            }),
            sse_clients: Mutex::new(Vec::new()),
        });

        let sh_accept = Arc::clone(&shared);
        let accept_thread = thread::Builder::new()
            .name("g03-live-hud-http".to_string())
            .spawn(move || run_accept_loop(listener, sh_accept))?;

        let sh_poll = Arc::clone(&shared);
        let poller_thread = thread::Builder::new()
            .name("g03-live-hud-poll".to_string())
            .spawn(move || run_hw_poller_loop(sh_poll))?;

        println!(
            "========================================================================================="
        );
        println!(
            "  [Galois-03 Live HUD] Ephemeral Runner Studio active -> http://127.0.0.1:{}",
            local_addr.port()
        );
        if bind_ip == "0.0.0.0" {
            println!(
                "                       (LAN / Tailscale reachable on port {}; auto-closes on exit)",
                local_addr.port()
            );
        }
        println!(
            "========================================================================================="
        );

        Ok(Self {
            local_addr,
            shared,
            accept_thread: Some(accept_thread),
            poller_thread: Some(poller_thread),
        })
    }

    pub fn port(&self) -> u16 {
        self.local_addr.port()
    }

    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}", self.local_addr.port())
    }

    /// Lock-free `< 1 ns` fast path when no browser commands/hot-knobs were submitted.
    pub fn poll_step_controls(&self) -> LiveHudStepControls {
        if !self
            .shared
            .has_pending_control
            .swap(false, Ordering::AcqRel)
        {
            return LiveHudStepControls::default();
        }
        let mut guard = self.shared.inner.lock().expect("live_hud lock");
        LiveHudStepControls {
            knobs: guard.pending_knobs.take(),
            command: guard.pending_cmd.take(),
            sample_now: std::mem::replace(&mut guard.sample_now, false),
        }
    }

    pub fn mark_checkpoints_dirty(&self) {
        self.shared
            .ckpt_refresh_needed
            .store(true, Ordering::Release);
    }

    /// Updates runner metadata and optional step telemetry point, pushing real-time SSE updates
    /// only if at least one browser client is connected.
    pub fn record_step<F>(&self, update_meta: F, point: Option<G03TelemetryPoint>)
    where
        F: FnOnce(&mut LiveHudMeta),
    {
        let refresh_ckpts = self
            .shared
            .ckpt_refresh_needed
            .swap(false, Ordering::AcqRel);
        let new_ckpts = if refresh_ckpts {
            let dir = {
                let g = self.shared.inner.lock().expect("live_hud lock");
                g.meta.ckpt_dir.clone()
            };
            Some(scan_run_checkpoints(&dir))
        } else {
            None
        };

        let has_sse = {
            let clients = self.shared.sse_clients.lock().expect("sse lock");
            !clients.is_empty()
        };

        let sse_payload = {
            let mut guard = self.shared.inner.lock().expect("live_hud lock");
            update_meta(&mut guard.meta);
            if let Some(ck) = new_ckpts {
                guard.checkpoints = ck;
            }
            let pt_clone = point.clone();
            if let Some(pt) = point {
                push_telemetry_bounded(&mut guard.telemetry, pt);
            }
            if has_sse {
                Some(serialize_incremental_event(&guard, pt_clone.as_ref()))
            } else {
                None
            }
        };

        if let Some(json) = sse_payload {
            broadcast_sse(&self.shared, "state", &json);
        }
    }

    /// Broadcasts final runner completion/pause snapshot and immediately shuts down the HUD server.
    pub fn finish_and_close(&mut self, final_state: &str, final_message: &str, reason: &str) {
        let dir = {
            let g = self.shared.inner.lock().expect("live_hud lock");
            g.meta.ckpt_dir.clone()
        };
        let final_ckpts = scan_run_checkpoints(&dir);
        {
            let mut guard = self.shared.inner.lock().expect("live_hud lock");
            guard.meta.state = final_state.to_string();
            guard.meta.message = final_message.to_string();
            guard.checkpoints = final_ckpts;
        }
        self.shutdown_internal(reason);
    }

    fn shutdown_internal(&mut self, reason: &str) {
        if self.shared.closed.swap(true, Ordering::SeqCst) {
            return;
        }
        self.shared.shutdown.store(true, Ordering::SeqCst);

        let shutdown_json = {
            let guard = self.shared.inner.lock().expect("live_hud lock");
            let full = serialize_full_state(&guard);
            format!(
                "{{\"reason\":\"{}\",\"state\":{}}}",
                json_escape(reason),
                full
            )
        };
        broadcast_sse(&self.shared, "shutdown", &shutdown_json);

        {
            let mut clients = self.shared.sse_clients.lock().expect("sse lock");
            for s in clients.drain(..) {
                let _ = s.shutdown(Shutdown::Both);
            }
        }

        // Self-connect wakeup to unblock `listener.accept()` immediately
        let wake_addr = SocketAddr::from(([127, 0, 0, 1], self.local_addr.port()));
        let _ = TcpStream::connect_timeout(&wake_addr, Duration::from_millis(50));

        if let Some(h) = self.accept_thread.take() {
            let _ = h.join();
        }
        if let Some(h) = self.poller_thread.take() {
            let _ = h.join();
        }
        println!(
            "[Galois-03 Live HUD] Closed http://127.0.0.1:{} (runner lifecycle ended: {}).",
            self.local_addr.port(),
            reason
        );
    }
}

impl Drop for LiveHudServer {
    fn drop(&mut self) {
        self.shutdown_internal("EXITED");
    }
}

fn push_telemetry_bounded(buf: &mut Vec<G03TelemetryPoint>, pt: G03TelemetryPoint) {
    buf.push(pt);
    if buf.len() > MAX_TELEMETRY_HISTORY {
        // Retain first point, all eval/sample points, and every 2nd intermediate point
        let len = buf.len();
        let mut compacted = Vec::with_capacity(MAX_TELEMETRY_HISTORY);
        for (idx, item) in buf.drain(..).enumerate() {
            let is_important = idx == 0
                || idx + 1 == len
                || item.val_bpb.is_some()
                || item.causal_sample.is_some()
                || item.biblock_sample.is_some();
            if is_important || idx % 2 == 0 {
                compacted.push(item);
            }
        }
        // If every point was an eval point and still > MAX, thin older half evenly
        if compacted.len() > MAX_TELEMETRY_HISTORY {
            let mut thinned = Vec::with_capacity(MAX_TELEMETRY_HISTORY);
            for (idx, item) in compacted.into_iter().enumerate() {
                if idx % 2 == 0 {
                    thinned.push(item);
                }
            }
            *buf = thinned;
        } else {
            *buf = compacted;
        }
    }
}

fn run_hw_poller_loop(shared: Arc<LiveHudShared>) {
    while !shared.shutdown.load(Ordering::Relaxed) {
        for _ in 0..20 {
            if shared.shutdown.load(Ordering::Relaxed) {
                return;
            }
            thread::sleep(Duration::from_millis(100));
        }
        if shared.shutdown.load(Ordering::Relaxed) {
            return;
        }
        let mut hw = query_nvidia_smi();
        let ckpt_dir = {
            let g = shared.inner.lock().expect("live_hud lock");
            g.meta.ckpt_dir.clone()
        };
        let ckpts = scan_run_checkpoints(&ckpt_dir);
        let mut guard = shared.inner.lock().expect("live_hud lock");
        let dt_hr = guard.last_power_instant.elapsed().as_secs_f64() / 3600.0;
        guard.last_power_instant = Instant::now();
        let prev_kwh = guard.gpu.est_kwh;
        hw.est_kwh = prev_kwh + (hw.power_w / 1000.0) * dt_hr;
        guard.gpu = hw;
        guard.checkpoints = ckpts;
    }
}

fn run_accept_loop(listener: TcpListener, shared: Arc<LiveHudShared>) {
    for incoming in listener.incoming() {
        if shared.shutdown.load(Ordering::SeqCst) {
            break;
        }
        let Ok(stream) = incoming else {
            continue;
        };
        if shared.shutdown.load(Ordering::SeqCst) {
            let _ = stream.shutdown(Shutdown::Both);
            break;
        }
        let sh = Arc::clone(&shared);
        thread::spawn(move || {
            let _ = handle_client_connection(stream, &sh);
        });
    }
}

fn handle_client_connection(stream: TcpStream, shared: &Arc<LiveHudShared>) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(15)));
    // Single BufReader reused across HTTP/1.1 Keep-Alive requests on this connection
    let mut reader = BufReader::new(stream);

    for _req_idx in 0..64 {
        if shared.shutdown.load(Ordering::Relaxed) {
            break;
        }
        let mut request_line = String::new();
        match reader.read_line(&mut request_line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(_) => break,
        }
        let req_trimmed = request_line.trim();
        if req_trimmed.is_empty() {
            continue;
        }
        let mut parts = req_trimmed.split_whitespace();
        let method = parts.next().unwrap_or("GET").to_string();
        let raw_path = parts.next().unwrap_or("/");
        let path = raw_path.split('?').next().unwrap_or("/");

        let mut content_len = 0usize;
        let mut want_close = false;
        loop {
            let mut hdr_line = String::new();
            let n = reader.read_line(&mut hdr_line)?;
            if n == 0 || hdr_line == "\r\n" || hdr_line == "\n" {
                break;
            }
            let low = hdr_line.to_ascii_lowercase();
            if let Some(rest) = low.strip_prefix("content-length:") {
                content_len = rest.trim().parse::<usize>().unwrap_or(0);
            } else if let Some(rest) = low.strip_prefix("connection:") {
                if rest.trim().contains("close") {
                    want_close = true;
                }
            }
        }

        let mut body_buf = vec![0u8; content_len.min(65536)];
        if !body_buf.is_empty() {
            reader.read_exact(&mut body_buf)?;
        }
        let body_str = String::from_utf8_lossy(&body_buf);

        if method == "GET" && path == "/api/events" {
            let mut raw_stream = reader.into_inner();
            let _ = raw_stream.set_read_timeout(None);
            let _ = raw_stream.set_write_timeout(Some(Duration::from_secs(3)));
            let init_json = {
                let guard = shared.inner.lock().expect("live_hud lock");
                serialize_full_state(&guard)
            };
            let hdr = concat!(
                "HTTP/1.1 200 OK\r\n",
                "Content-Type: text/event-stream; charset=utf-8\r\n",
                "Cache-Control: no-cache, no-store\r\n",
                "Connection: keep-alive\r\n",
                "X-Accel-Buffering: no\r\n\r\n"
            );
            let init_frame = format!("event: state\ndata: {}\n\n", init_json);
            if !shared.shutdown.load(Ordering::SeqCst) {
                let mut clients = shared.sse_clients.lock().expect("sse lock");
                raw_stream.write_all(hdr.as_bytes())?;
                raw_stream.write_all(init_frame.as_bytes())?;
                raw_stream.flush()?;
                clients.push(raw_stream);
            } else {
                raw_stream.write_all(hdr.as_bytes())?;
                raw_stream.write_all(init_frame.as_bytes())?;
                raw_stream.flush()?;
            }
            return Ok(());
        }

        let (status, ctype, resp_body) = match (method.as_str(), path) {
            ("GET", "/") | ("GET", "/index.html") => (
                200,
                "text/html; charset=utf-8",
                LIVE_HUD_INDEX_HTML.to_string(),
            ),
            ("GET", "/health") => {
                let pid = {
                    let g = shared.inner.lock().expect("live_hud lock");
                    g.meta.pid
                };
                (
                    200,
                    "application/json",
                    format!(
                        "{{\"ok\":true,\"service\":\"galois-03-live-hud\",\"pid\":{}}}",
                        pid
                    ),
                )
            }
            ("GET", "/api/state") => {
                let guard = shared.inner.lock().expect("live_hud lock");
                (200, "application/json", serialize_full_state(&guard))
            }
            ("POST", "/api/command") => (
                200,
                "application/json",
                handle_post_command(shared, &body_str),
            ),
            ("POST", "/api/knobs") => (
                200,
                "application/json",
                handle_post_knobs(shared, &body_str),
            ),
            _ => (
                404,
                "application/json",
                "{\"ok\":false,\"error\":\"not_found\"}".to_string(),
            ),
        };

        let stream_mut = reader.get_mut();
        write_http_reply(stream_mut, status, ctype, &resp_body, want_close)?;
        if want_close {
            break;
        }
    }
    Ok(())
}

fn handle_post_command(shared: &Arc<LiveHudShared>, body: &str) -> String {
    let Some(cmd_name) = extract_json_str(body, "cmd") else {
        return "{\"ok\":false,\"message\":\"Missing cmd\"}".to_string();
    };
    let mut guard = shared.inner.lock().expect("live_hud lock");
    match cmd_name.as_str() {
        "pause_and_save" => {
            guard.pending_cmd = Some(StudioCommand::PauseAndSave);
            shared.has_pending_control.store(true, Ordering::Release);
            "{\"ok\":true,\"message\":\"現ステップ完了後に latest.g03.ckpt を保存して安全停止します\"}"
                .to_string()
        }
        "save_snapshot" => {
            guard.pending_cmd = Some(StudioCommand::SaveSnapshot);
            shared.has_pending_control.store(true, Ordering::Release);
            "{\"ok\":true,\"message\":\"次ステップ境界でのスナップショット保存を予約しました\"}"
                .to_string()
        }
        "fork_wsd_decay" => {
            let ds = (extract_json_f64(body, "decay_steps").unwrap_or(400.0) as usize).max(10);
            guard.pending_cmd = Some(StudioCommand::ForkWsdDecay { decay_steps: ds });
            shared.has_pending_control.store(true, Ordering::Release);
            format!(
                "{{\"ok\":true,\"message\":\"WSD Decay Fork ({} steps) を次ステップ境界に予約しました\"}}",
                ds
            )
        }
        "sample_now" => {
            guard.sample_now = true;
            shared.has_pending_control.store(true, Ordering::Release);
            "{\"ok\":true,\"message\":\"次ステップで UTF-8 対話・並列生成プレビューを実行します\"}"
                .to_string()
        }
        other => format!(
            "{{\"ok\":false,\"message\":\"Unknown command: {}\"}}",
            json_escape(other)
        ),
    }
}

fn handle_post_knobs(shared: &Arc<LiveHudShared>, body: &str) -> String {
    let knobs = G03HotKnobs {
        base_lr: extract_json_f64(body, "base_lr").map(|v| v as f32),
        weight_decay: extract_json_f64(body, "weight_decay").map(|v| v as f32),
        grad_clip: extract_json_f64(body, "grad_clip").map(|v| v as f32),
        active_loops: extract_json_f64(body, "active_loops").map(|v| v as usize),
        total_steps: extract_json_f64(body, "total_steps").map(|v| v as usize),
        force_wsd_phase: extract_json_str(body, "force_wsd_phase"),
        train_mode: extract_json_str(body, "train_mode"),
        sample_prompt: extract_json_str(body, "sample_prompt"),
        sample_anchor: extract_json_str(body, "sample_anchor"),
    };
    let mut guard = shared.inner.lock().expect("live_hud lock");
    if let Some(ref p) = knobs.sample_prompt {
        if !p.is_empty() {
            guard.meta.sample_prompt = p.clone();
        }
    }
    if let Some(ref a) = knobs.sample_anchor {
        guard.meta.sample_anchor = a.clone();
    }
    guard.pending_knobs = Some(knobs);
    shared.has_pending_control.store(true, Ordering::Release);
    "{\"ok\":true,\"message\":\"Hot-Knobs を反映予約しました（次ステップから無停止適用）\"}"
        .to_string()
}

fn broadcast_sse(shared: &Arc<LiveHudShared>, event_name: &str, json_data: &str) {
    let frame = format!("event: {}\ndata: {}\n\n", event_name, json_data);
    let bytes = frame.as_bytes();
    let mut clients = shared.sse_clients.lock().expect("sse lock");
    clients.retain_mut(|stream| stream.write_all(bytes).and_then(|_| stream.flush()).is_ok());
}

fn write_http_reply(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
    close: bool,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        404 => "Not Found",
        _ => "Error",
    };
    let conn_hdr = if close { "close" } else { "keep-alive" };
    let hdr = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nConnection: {}\r\n\r\n",
        status,
        reason,
        content_type,
        body.len(),
        conn_hdr
    );
    stream.write_all(hdr.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn serialize_meta_json(m: &LiveHudMeta) -> String {
    let best_v = if m.best_val_bpb < 90.0 && m.best_val_bpb.is_finite() {
        format!("{:.6}", m.best_val_bpb)
    } else {
        "null".to_string()
    };
    let best_b = if m.best_biblock_bpb < 90.0 && m.best_biblock_bpb.is_finite() {
        format!("{:.6}", m.best_biblock_bpb)
    } else {
        "null".to_string()
    };
    let cd_str = m
        .cooldown_corpus_path
        .as_ref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());

    format!(
        "{{\"pid\":{},\"started_unix\":{},\"git_head\":\"{}\",\"preset\":\"{}\",\"unique_params\":{},\"effective_params\":{},\"stage\":\"{}\",\"run_id\":\"{}\",\"ckpt_dir\":\"{}\",\"active_corpus_path\":\"{}\",\"active_corpus_bytes\":{},\"active_corpus_fp\":\"{}\",\"dataset_cursor\":{},\"total_bytes_seen\":{},\"cooldown_corpus_path\":{},\"cooldown_switched\":{},\"val_corpus_path\":\"{}\",\"val_corpus_fp\":\"{}\",\"seq_bytes\":{},\"batch_size\":{},\"micro_batch_size\":{},\"warmup_steps\":{},\"decay_start_step\":{},\"state\":\"{}\",\"step\":{},\"total_steps\":{},\"active_loops\":{},\"wsd_phase\":\"{}\",\"train_mode\":\"{}\",\"base_lr\":{:.6e},\"current_lr\":{:.6e},\"weight_decay\":{:.5},\"grad_clip\":{:.4},\"best_val_bpb\":{},\"best_biblock_bpb\":{},\"last_ckpt\":\"{}\",\"message\":\"{}\",\"sample_prompt\":\"{}\",\"sample_anchor\":\"{}\"}}",
        m.pid,
        m.started_unix,
        json_escape(&m.git_head),
        json_escape(&m.preset),
        m.unique_params,
        m.effective_params,
        json_escape(&m.stage),
        json_escape(&m.run_id),
        json_escape(&m.ckpt_dir.display().to_string()),
        json_escape(&m.active_corpus_path),
        m.active_corpus_bytes,
        json_escape(&m.active_corpus_fp),
        m.dataset_cursor,
        m.total_bytes_seen,
        cd_str,
        m.cooldown_switched,
        json_escape(&m.val_corpus_path),
        json_escape(&m.val_corpus_fp),
        m.seq_bytes,
        m.batch_size,
        m.micro_batch_size,
        m.warmup_steps,
        m.decay_start_step,
        json_escape(&m.state),
        m.step,
        m.total_steps,
        m.active_loops,
        json_escape(&m.wsd_phase),
        json_escape(&m.train_mode),
        m.base_lr,
        m.current_lr,
        m.weight_decay,
        m.grad_clip,
        best_v,
        best_b,
        json_escape(&m.last_ckpt),
        json_escape(&m.message),
        json_escape(&m.sample_prompt),
        json_escape(&m.sample_anchor),
    )
}

fn serialize_gpu_json(g: &LiveGpuStats) -> String {
    format!(
        "{{\"name\":\"{}\",\"mem_used_mib\":{},\"mem_total_mib\":{},\"util_pct\":{},\"temp_c\":{},\"power_w\":{:.2},\"est_kwh\":{:.6}}}",
        json_escape(&g.name),
        g.mem_used_mib,
        g.mem_total_mib,
        g.util_pct,
        g.temp_c,
        g.power_w,
        g.est_kwh
    )
}

fn serialize_point_json(pt: &G03TelemetryPoint) -> String {
    let val_str = pt
        .val_bpb
        .filter(|v| v.is_finite())
        .map(|v| format!("{:.6}", v))
        .unwrap_or_else(|| "null".to_string());
    let vloop_str = if let Some(vl) = pt.val_bpb_by_loop {
        format!("[{:.5},{:.5},{:.5},{:.5}]", vl[0], vl[1], vl[2], vl[3])
    } else {
        "null".to_string()
    };
    let c_samp = pt
        .causal_sample
        .as_ref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());
    let b_samp = pt
        .biblock_sample
        .as_ref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());

    format!(
        "{{\"step\":{},\"elapsed_s\":{:.3},\"train_bpb\":{:.6},\"val_bpb\":{},\"val_bpb_by_loop\":{},\"biblock_bpb\":{:.6},\"l_op\":{:.5},\"l_shortcut\":{:.5},\"l_sigreg\":{:.5},\"lr\":{:.6e},\"grad_norm\":{:.4},\"wsd_phase\":\"{}\",\"train_mode\":\"{}\",\"active_loops\":{},\"kb_per_sec\":{:.2},\"tflops\":{:.3},\"b_word\":{:.3},\"experts\":[{:.4},{:.4},{:.4},{:.4}],\"modes\":[{:.4},{:.4},{:.4},{:.4}],\"vram_mb\":{:.1},\"causal_sample\":{},\"biblock_sample\":{}}}",
        pt.step,
        pt.elapsed_s,
        pt.train_bpb,
        val_str,
        vloop_str,
        pt.biblock_bpb,
        pt.l_op,
        pt.l_shortcut,
        pt.l_sigreg,
        pt.lr,
        pt.grad_norm,
        json_escape(&pt.wsd_phase),
        json_escape(&pt.train_mode),
        pt.active_loops,
        pt.kb_per_sec,
        pt.tflops,
        pt.bytes_per_word,
        pt.expert_util[0],
        pt.expert_util[1],
        pt.expert_util[2],
        pt.expert_util[3],
        pt.mode_util[0],
        pt.mode_util[1],
        pt.mode_util[2],
        pt.mode_util[3],
        pt.vram_used_mb,
        c_samp,
        b_samp,
    )
}

fn serialize_ckpts_json(ckpts: &[LiveCkptEntry]) -> String {
    let mut out = String::from("[");
    for (idx, c) in ckpts.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        let st_str = c
            .step
            .map(|v| v.to_string())
            .unwrap_or_else(|| "null".to_string());
        let bv_str = c
            .best_val_bpb
            .filter(|v| v.is_finite() && *v < 90.0)
            .map(|v| format!("{:.6}", v))
            .unwrap_or_else(|| "null".to_string());
        out.push_str(&format!(
            "{{\"name\":\"{}\",\"size_mib\":{:.2},\"step\":{},\"best_val_bpb\":{},\"modified_unix\":{}}}",
            json_escape(&c.name),
            c.size_mib,
            st_str,
            bv_str,
            c.modified_unix
        ));
    }
    out.push(']');
    out
}

fn serialize_full_state(inner: &LiveHudInner) -> String {
    let mut telem = String::from("[");
    for (idx, pt) in inner.telemetry.iter().enumerate() {
        if idx > 0 {
            telem.push(',');
        }
        telem.push_str(&serialize_point_json(pt));
    }
    telem.push(']');

    format!(
        "{{\"ok\":true,\"meta\":{},\"gpu\":{},\"checkpoints\":{},\"telemetry\":{}}}",
        serialize_meta_json(&inner.meta),
        serialize_gpu_json(&inner.gpu),
        serialize_ckpts_json(&inner.checkpoints),
        telem,
    )
}

fn serialize_incremental_event(inner: &LiveHudInner, pt: Option<&G03TelemetryPoint>) -> String {
    let pt_json = pt
        .map(serialize_point_json)
        .unwrap_or_else(|| "null".to_string());
    format!(
        "{{\"ok\":true,\"meta\":{},\"gpu\":{},\"checkpoints\":{},\"point\":{}}}",
        serialize_meta_json(&inner.meta),
        serialize_gpu_json(&inner.gpu),
        serialize_ckpts_json(&inner.checkpoints),
        pt_json,
    )
}

fn query_nvidia_smi() -> LiveGpuStats {
    let hw = crate::shared::gpu::query_nvidia_smi();
    LiveGpuStats {
        name: hw.name,
        mem_used_mib: hw.mem_used_mib,
        mem_total_mib: hw.mem_total_mib,
        util_pct: hw.util_pct,
        temp_c: hw.temp_c,
        power_w: hw.power_w,
        est_kwh: 0.0,
    }
}

fn scan_run_checkpoints(ckpt_dir: &Path) -> Vec<LiveCkptEntry> {
    let Ok(rd) = fs::read_dir(ckpt_dir) else {
        return Vec::new();
    };
    let mut list = Vec::new();
    for entry in rd.flatten() {
        let p = entry.path();
        let Some(fname) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if !fname.ends_with(".g03.ckpt") {
            continue;
        }
        let Ok(md) = entry.metadata() else {
            continue;
        };
        let size_mib = (md.len() as f64) / (1024.0 * 1024.0);
        let modified_unix = md
            .modified()
            .ok()
            .and_then(|t| t.duration_since(std::time::UNIX_EPOCH).ok())
            .map(|d| d.as_secs())
            .unwrap_or_else(now_unix_secs);

        let mut step_opt = Galois03Model::peek_checkpoint_header(&p).map(|(_, st)| st);
        let mut best_val_opt = None;
        let sidecar = sidecar_path_for_ckpt(&p);
        if let Ok(raw) = fs::read_to_string(&sidecar) {
            if step_opt.is_none() {
                step_opt = extract_json_f64(&raw, "step").map(|v| v as usize);
            }
            best_val_opt = extract_json_f64(&raw, "best_val_bpb");
        }
        list.push(LiveCkptEntry {
            name: fname.to_string(),
            size_mib,
            step: step_opt,
            best_val_bpb: best_val_opt,
            modified_unix,
        });
    }
    list.sort_by(|a, b| {
        b.modified_unix
            .cmp(&a.modified_unix)
            .then_with(|| a.name.cmp(&b.name))
    });
    list
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_meta(tmp_dir: &Path) -> LiveHudMeta {
        LiveHudMeta {
            pid: std::process::id(),
            started_unix: 1797868500,
            git_head: "20d8c3f".to_string(),
            preset: "base-145m".to_string(),
            unique_params: 150_000_000,
            effective_params: 327_000_000,
            stage: "s1a_pretrain".to_string(),
            run_id: "unit_test".to_string(),
            ckpt_dir: tmp_dir.to_path_buf(),
            active_corpus_path: "data/galois_03/s1a_pretrain/galois03_s1a_base_16g_train.utf8"
                .to_string(),
            active_corpus_bytes: 17_179_870_727,
            active_corpus_fp: "mw256:17179870727:6e7c1d9f9ca80ea82c2a52e5".to_string(),
            dataset_cursor: 0,
            total_bytes_seen: 0,
            cooldown_corpus_path: Some(
                "data/galois_03/s1b_cooldown/galois03_s1b_cooldown_3p5g_train.utf8".to_string(),
            ),
            cooldown_switched: false,
            val_corpus_path: "data/galois_03/eval_locks/heldout_hd_mix_val.utf8".to_string(),
            val_corpus_fp: "mw256:8007544:22f2037a43a8d0298a804fa4".to_string(),
            seq_bytes: 1024,
            batch_size: 8,
            micro_batch_size: 2,
            warmup_steps: 50,
            decay_start_step: 1600,
            state: "running".to_string(),
            step: 0,
            total_steps: 2000,
            active_loops: 3,
            wsd_phase: "warmup".to_string(),
            train_mode: "joint".to_string(),
            base_lr: 1.5e-3,
            current_lr: 1.5e-4,
            weight_decay: 0.04,
            grad_clip: 1.0,
            best_val_bpb: 99.0,
            best_biblock_bpb: 99.0,
            last_ckpt: String::new(),
            message: "Unit test HUD booting".to_string(),
            sample_prompt: "日本語の階層型モデルは、".to_string(),
            sample_anchor: "を実現する。".to_string(),
        }
    }

    fn http_raw_req(port: u16, req: &str) -> String {
        let mut s = TcpStream::connect(("127.0.0.1", port)).expect("connect hud");
        s.set_read_timeout(Some(Duration::from_secs(3))).unwrap();
        s.write_all(req.as_bytes()).unwrap();
        s.flush().unwrap();
        let mut out = String::new();
        s.read_to_string(&mut out).unwrap();
        out
    }

    #[test]
    fn live_hud_serves_telemetry_controls_sse_and_closes_on_drop() {
        let tmp = std::env::temp_dir().join(format!("g03_live_hud_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&tmp);
        fs::create_dir_all(&tmp).unwrap();

        let mut hud = LiveHudServer::start("127.0.0.1", Some(0), dummy_meta(&tmp)).unwrap();
        let port = hud.port();
        assert!(port > 0);

        // 1. Health & Index HTML
        let h_resp = http_raw_req(
            port,
            "GET /health HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(h_resp.contains("200 OK") && h_resp.contains("galois-03-live-hud"));

        let idx_resp = http_raw_req(
            port,
            "GET / HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n",
        );
        assert!(idx_resp.contains("Galois-03 Runner Live HUD"));

        // 2. Open SSE stream and verify live step push
        let mut sse_stream = TcpStream::connect(("127.0.0.1", port)).unwrap();
        sse_stream
            .set_read_timeout(Some(Duration::from_secs(3)))
            .unwrap();
        sse_stream
            .write_all(b"GET /api/events HTTP/1.1\r\nHost: localhost\r\n\r\n")
            .unwrap();
        let mut sse_reader = BufReader::new(sse_stream);
        let mut init_chunk = String::new();
        loop {
            let mut line = String::new();
            let n = sse_reader.read_line(&mut line).unwrap();
            assert!(n > 0);
            init_chunk.push_str(&line);
            if init_chunk.contains("data: ") && line.trim().is_empty() {
                break;
            }
        }
        assert!(init_chunk.contains("event: state"));
        assert!(init_chunk.contains("base-145m"));

        // Push a step telemetry point and verify SSE client receives it immediately
        hud.record_step(
            |m| {
                m.step = 7;
                m.dataset_cursor = 57344;
                m.total_bytes_seen = 57344;
                m.best_val_bpb = 1.4321;
                m.message = "Step 7/2000".to_string();
            },
            Some(G03TelemetryPoint {
                step: 7,
                elapsed_s: 1.25,
                train_bpb: 1.512,
                val_bpb: Some(1.4321),
                val_bpb_by_loop: Some([1.60, 1.48, 1.4321, 1.430]),
                biblock_bpb: 1.62,
                l_op: 0.11,
                l_shortcut: 0.04,
                l_sigreg: 0.01,
                lr: 1.5e-3,
                grad_norm: 0.85,
                wsd_phase: "warmup".to_string(),
                train_mode: "joint".to_string(),
                active_loops: 3,
                kb_per_sec: 45.2,
                tflops: 12.4,
                bytes_per_word: 4.18,
                expert_util: [0.25, 0.25, 0.25, 0.25],
                mode_util: [0.25, 0.25, 0.25, 0.25],
                vram_used_mb: 4096.0,
                causal_sample: Some("テスト生成".to_string()),
                biblock_sample: None,
            }),
        );

        let mut step_chunk = String::new();
        loop {
            let mut line = String::new();
            let n = sse_reader.read_line(&mut line).unwrap();
            assert!(n > 0);
            step_chunk.push_str(&line);
            if step_chunk.contains("data: ") && line.trim().is_empty() {
                break;
            }
        }
        assert!(step_chunk.contains("\"step\":7"));
        assert!(step_chunk.contains("1.4321"));

        // 3. Hot-knobs & command queueing
        assert!(hud.poll_step_controls().command.is_none());
        let body = "{\"cmd\":\"sample_now\"}";
        let c_resp = http_raw_req(
            port,
            &format!(
                "POST /api/command HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            ),
        );
        assert!(c_resp.contains("\"ok\":true"));
        let ctrl = hud.poll_step_controls();
        assert!(ctrl.sample_now);

        // 4. Finish & drop server -> port MUST refuse new connections immediately
        hud.finish_and_close("completed", "Done 7 steps", "COMPLETED");
        drop(hud);

        let addr = SocketAddr::from(([127, 0, 0, 1], port));
        let post_drop = TcpStream::connect_timeout(&addr, Duration::from_millis(150));
        assert!(
            post_drop.is_err(),
            "Ephemeral Live HUD port must close immediately when runner finishes"
        );

        let _ = fs::remove_dir_all(&tmp);
    }
}
