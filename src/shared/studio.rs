//! Shared Process-Decoupled Web Studio IPC & Pure-CPU HTTP Supervisor Framework (`0` External Crates).
//!
//! Used by both `Galois-02 Studio` (`src/02/galois_02/studio`) and `Galois-03 Studio`
//! (`src/next/galois_03/studio`) so each generation only defines its own telemetry/status schema
//! and GPU worker CLI launch parameters.

use std::fs;
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::gpu::query_nvidia_smi;
use super::http::{
    read_bounded_http_request, write_http_response, HttpReadError, MAX_STUDIO_BODY_BYTES,
};
use super::json::{extract_json_f64, extract_json_str, json_escape};

#[derive(Clone, Debug)]
pub enum StudioCommand {
    PauseAndSave,
    ForkWsdDecay { decay_steps: usize },
    SaveSnapshot,
}

/// Atomically write UTF-8 text to `path` via a sibling temporary file + rename.
pub fn atomic_write_str(path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, content.as_bytes())?;
    fs::rename(&tmp, path)
}

/// Read up to `max_points` strided + live-tail telemetry JSON lines as a JSON array string.
pub fn read_recent_telemetry_json_array(studio_dir: &Path, max_points: usize) -> String {
    let Ok(raw) = fs::read_to_string(studio_dir.join("telemetry.jsonl")) else {
        return "[]".to_string();
    };
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    let n = lines.len();
    if n <= max_points || max_points < 16 {
        return format!("[{}]", lines.join(","));
    }
    // Preserve full-trajectory curve from Step 1..N + all strided val_bpb points + high-res live tail.
    let tail_keep = 48usize.min(max_points / 4);
    let hist_end = n.saturating_sub(tail_keep);
    let val_indices: Vec<usize> = (0..hist_end)
        .filter(|&i| !lines[i].contains("\"val_bpb\":null"))
        .collect();
    let mut picked: Vec<usize> = Vec::with_capacity(max_points + 16);
    picked.push(0);
    let val_budget = (max_points / 2).max(16);
    if val_indices.len() <= val_budget {
        picked.extend_from_slice(&val_indices);
    } else {
        let v_stride = (val_indices.len() as f64) / (val_budget as f64);
        for k in 0..val_budget {
            let vi = ((k as f64 * v_stride) as usize).min(val_indices.len() - 1);
            picked.push(val_indices[vi]);
        }
        if let Some(&last_v) = val_indices.last() {
            picked.push(last_v);
        }
    }
    let train_budget = max_points
        .saturating_sub(tail_keep + picked.len().min(val_budget))
        .max(16);
    let t_stride = (hist_end.max(1) as f64) / (train_budget as f64);
    for k in 0..train_budget {
        let idx = ((k as f64 * t_stride) as usize).min(hist_end.saturating_sub(1));
        picked.push(idx);
    }
    for idx in hist_end..n {
        picked.push(idx);
    }
    picked.sort_unstable();
    picked.dedup();
    let joined: Vec<&str> = picked.into_iter().map(|i| lines[i]).collect();
    format!("[{}]", joined.join(","))
}

pub fn push_worker_command(studio_dir: &Path, cmd: &StudioCommand) -> std::io::Result<()> {
    let json = match cmd {
        StudioCommand::PauseAndSave => "{\"cmd\":\"pause_and_save\"}".to_string(),
        StudioCommand::ForkWsdDecay { decay_steps } => {
            format!(
                "{{\"cmd\":\"fork_wsd_decay\",\"decay_steps\":{}}}",
                decay_steps
            )
        }
        StudioCommand::SaveSnapshot => "{\"cmd\":\"save_snapshot\"}".to_string(),
    };
    atomic_write_str(&studio_dir.join("command.json"), &json)
}

pub fn pop_worker_command(studio_dir: &Path) -> Option<StudioCommand> {
    let p = studio_dir.join("command.json");
    let raw = fs::read_to_string(&p).ok()?;
    let _ = fs::remove_file(&p);
    let cmd_name = extract_json_str(&raw, "cmd")?;
    match cmd_name.as_str() {
        "pause_and_save" => Some(StudioCommand::PauseAndSave),
        "fork_wsd_decay" => {
            let ds = extract_json_f64(&raw, "decay_steps").unwrap_or(200.0) as usize;
            Some(StudioCommand::ForkWsdDecay {
                decay_steps: ds.max(10),
            })
        }
        "save_snapshot" => Some(StudioCommand::SaveSnapshot),
        _ => None,
    }
}

pub fn write_hot_knobs_raw(studio_dir: &Path, raw_json: &str) -> std::io::Result<()> {
    atomic_write_str(&studio_dir.join("hot_knobs.json"), raw_json)
}

/// Resolve the current executable path, stripping Linux's `" (deleted)"` suffix when a newer
/// binary has been rebuilt at the same path while the supervisor is running.
pub fn resolve_current_exe_clean() -> PathBuf {
    let raw_exe = std::env::current_exe().expect("current_exe");
    let raw_str = raw_exe.to_string_lossy();
    if let Some(clean) = raw_str.strip_suffix(" (deleted)") {
        let p = PathBuf::from(clean);
        if p.exists() {
            return p;
        }
    }
    raw_exe
}

/// Generation-specific hooks supplied to the shared process-decoupled Studio HTTP supervisor.
pub trait StudioBackend: Send + Sync + 'static {
    fn title(&self) -> &'static str;
    fn service_id(&self) -> &'static str;
    fn index_html(&self) -> &'static str;
    fn read_worker_status_raw(&self, studio_dir: &Path) -> String;
    /// Parse the `/api/start` JSON payload, prepare IPC/checkpoint state, and return
    /// `(worker_command, human_readable_start_mode)` or `Err(message)`.
    fn prepare_worker_command(
        &self,
        studio_dir: &Path,
        default_ckpt_dir: &Path,
        body: &str,
    ) -> Result<(Command, String), String>;
    fn write_force_stopped_status(&self, studio_dir: &Path, pid: u32);
}

struct SupervisorState {
    studio_dir: PathBuf,
    default_ckpt_dir: PathBuf,
    child: Option<Child>,
    cumulative_kwh: f64,
    last_power_poll: Instant,
}

/// Run the 0-VRAM pure-CPU HTTP supervisor daemon for any `StudioBackend`.
pub fn run_studio_server<B: StudioBackend>(
    backend: B,
    host: &str,
    port: u16,
    studio_dir: PathBuf,
    default_ckpt_dir: PathBuf,
) {
    let _ = fs::create_dir_all(&studio_dir);
    let _ = fs::create_dir_all(&default_ckpt_dir);

    let bind_addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&bind_addr).unwrap_or_else(|e| {
        panic!(
            "Failed to bind {} Studio on {}: {}",
            backend.title(),
            bind_addr,
            e
        )
    });

    println!(
        "========================================================================================="
    );
    println!(
        "  {} Process-Decoupled Web Studio GUI (0 MB Supervisor VRAM)",
        backend.title()
    );
    println!("  Bind       : {}", bind_addr);
    println!("  URL        : http://{}:{}", host, port);
    if host == "0.0.0.0" || host == "::" {
        println!(
            "  WARNING    : Bound to all interfaces without authentication; restrict with a firewall or use --host 127.0.0.1"
        );
    }
    println!("  Studio IPC : {}", studio_dir.display());
    println!("  Checkpoints: {}", default_ckpt_dir.display());
    println!(
        "========================================================================================="
    );

    let backend = Arc::new(backend);
    let state = Arc::new(Mutex::new(SupervisorState {
        studio_dir,
        default_ckpt_dir,
        child: None,
        cumulative_kwh: 0.0,
        last_power_poll: Instant::now(),
    }));

    for stream_res in listener.incoming() {
        let Ok(stream) = stream_res else {
            continue;
        };
        let st = Arc::clone(&state);
        let be = Arc::clone(&backend);
        std::thread::spawn(move || {
            let _ = handle_http_conn(stream, &st, be.as_ref());
        });
    }
}

fn handle_http_conn<B: StudioBackend>(
    mut stream: TcpStream,
    state: &Arc<Mutex<SupervisorState>>,
    backend: &B,
) -> std::io::Result<()> {
    let req = match read_bounded_http_request(&mut stream, MAX_STUDIO_BODY_BYTES, 5) {
        Ok(r) => r,
        Err(HttpReadError::Empty) => return Ok(()),
        Err(HttpReadError::Io(e)) => return Err(e),
        Err(HttpReadError::PayloadTooLarge) => {
            return write_http_response(
                &mut stream,
                413,
                "application/json",
                "{\"ok\":false,\"error\":\"payload_too_large\"}",
            );
        }
        Err(HttpReadError::BadContentLength) => {
            return write_http_response(
                &mut stream,
                400,
                "application/json",
                "{\"ok\":false,\"error\":\"invalid_content_length\"}",
            );
        }
    };

    match (req.method.as_str(), req.path.as_str()) {
        ("GET", "/") | ("GET", "/index.html") => write_http_response(
            &mut stream,
            200,
            "text/html; charset=utf-8",
            backend.index_html(),
        ),
        ("GET", "/health") => {
            let health = format!(
                "{{\"ok\":true,\"service\":\"{}\"}}",
                json_escape(backend.service_id())
            );
            write_http_response(&mut stream, 200, "application/json", &health)
        }
        ("GET", "/api/state") => {
            let json = build_api_state_json(state, backend);
            write_http_response(&mut stream, 200, "application/json", &json)
        }
        ("POST", "/api/start") => {
            let resp = handle_start_worker(state, backend, &req.body);
            write_http_response(&mut stream, 200, "application/json", &resp)
        }
        ("POST", "/api/command") => {
            let resp = handle_worker_command(state, &req.body);
            write_http_response(&mut stream, 200, "application/json", &resp)
        }
        ("POST", "/api/knobs") => {
            let resp = handle_hot_knobs(state, &req.body);
            write_http_response(&mut stream, 200, "application/json", &resp)
        }
        ("POST", "/api/stop_force") => {
            let resp = handle_force_stop(state, backend);
            write_http_response(&mut stream, 200, "application/json", &resp)
        }
        _ => write_http_response(
            &mut stream,
            404,
            "application/json",
            "{\"ok\":false,\"error\":\"not_found\"}",
        ),
    }
}

fn build_api_state_json<B: StudioBackend>(
    state: &Arc<Mutex<SupervisorState>>,
    backend: &B,
) -> String {
    let gpu = query_nvidia_smi();
    let mut guard = state.lock().expect("supervisor lock");

    let dt_hr = guard.last_power_poll.elapsed().as_secs_f64() / 3600.0;
    guard.last_power_poll = Instant::now();

    let mut worker_alive = false;
    if let Some(ref mut ch) = guard.child {
        match ch.try_wait() {
            Ok(Some(_exit)) => {
                guard.child = None;
            }
            Ok(None) => {
                worker_alive = true;
            }
            Err(_) => {
                guard.child = None;
            }
        }
    }
    if worker_alive {
        guard.cumulative_kwh += (gpu.power_w / 1000.0) * dt_hr;
    }

    let worker_raw = backend.read_worker_status_raw(&guard.studio_dir);
    let launch_raw = fs::read_to_string(guard.studio_dir.join("last_launch.json"))
        .unwrap_or_else(|_| "null".to_string());
    let telem_arr = read_recent_telemetry_json_array(&guard.studio_dir, 320);
    format!(
        "{{\"ok\":true,\"worker_alive\":{},\"worker\":{},\"launch_cfg\":{},\"gpu\":{{\"name\":\"{}\",\"mem_used_mib\":{},\"mem_total_mib\":{},\"util_pct\":{},\"temp_c\":{},\"power_w\":{:.2},\"est_kwh\":{:.6}}},\"telemetry\":{}}}",
        worker_alive,
        worker_raw,
        launch_raw,
        json_escape(&gpu.name),
        gpu.mem_used_mib,
        gpu.mem_total_mib,
        gpu.util_pct,
        gpu.temp_c,
        gpu.power_w,
        guard.cumulative_kwh,
        telem_arr,
    )
}

fn handle_start_worker<B: StudioBackend>(
    state: &Arc<Mutex<SupervisorState>>,
    backend: &B,
    body: &str,
) -> String {
    let mut guard = state.lock().expect("supervisor lock");
    if let Some(ref mut ch) = guard.child {
        if ch.try_wait().ok().flatten().is_none() {
            return "{\"ok\":false,\"message\":\"GPU Worker is already running\"}".to_string();
        }
        guard.child = None;
    }

    let (mut cmd, mode_msg) =
        match backend.prepare_worker_command(&guard.studio_dir, &guard.default_ckpt_dir, body) {
            Ok(v) => v,
            Err(err_msg) => {
                return format!("{{\"ok\":false,\"message\":\"{}\"}}", json_escape(&err_msg));
            }
        };

    match cmd.spawn() {
        Ok(child) => {
            let pid = child.id();
            guard.child = Some(child);
            guard.last_power_poll = Instant::now();
            format!(
                "{{\"ok\":true,\"pid\":{},\"message\":\"{} (PID {})\"}}",
                pid,
                json_escape(&mode_msg),
                pid
            )
        }
        Err(e) => format!(
            "{{\"ok\":false,\"message\":\"Failed to spawn GPU worker: {}\"}}",
            json_escape(&e.to_string())
        ),
    }
}

fn handle_worker_command(state: &Arc<Mutex<SupervisorState>>, body: &str) -> String {
    let guard = state.lock().expect("supervisor lock");
    let Some(cmd_name) = extract_json_str(body, "cmd") else {
        return "{\"ok\":false,\"message\":\"Missing cmd\"}".to_string();
    };
    let cmd = match cmd_name.as_str() {
        "pause_and_save" => StudioCommand::PauseAndSave,
        "fork_wsd_decay" => {
            let ds = (extract_json_f64(body, "decay_steps").unwrap_or(200.0) as usize).max(10);
            StudioCommand::ForkWsdDecay { decay_steps: ds }
        }
        "save_snapshot" => StudioCommand::SaveSnapshot,
        other => {
            return format!(
                "{{\"ok\":false,\"message\":\"Unknown command {}\"}}",
                json_escape(other)
            )
        }
    };
    match push_worker_command(&guard.studio_dir, &cmd) {
        Ok(()) => format!(
            "{{\"ok\":true,\"message\":\"Queued `{}` for next step boundary\"}}",
            json_escape(&cmd_name)
        ),
        Err(e) => format!(
            "{{\"ok\":false,\"message\":\"IPC write error: {}\"}}",
            json_escape(&e.to_string())
        ),
    }
}

fn handle_hot_knobs(state: &Arc<Mutex<SupervisorState>>, body: &str) -> String {
    let guard = state.lock().expect("supervisor lock");
    match write_hot_knobs_raw(&guard.studio_dir, body) {
        Ok(()) => {
            "{\"ok\":true,\"message\":\"Live hot-knobs saved (applied at next step without restart)\"}"
                .to_string()
        }
        Err(e) => format!(
            "{{\"ok\":false,\"message\":\"Failed to save hot-knobs: {}\"}}",
            json_escape(&e.to_string())
        ),
    }
}

fn handle_force_stop<B: StudioBackend>(state: &Arc<Mutex<SupervisorState>>, backend: &B) -> String {
    let mut guard = state.lock().expect("supervisor lock");
    if let Some(mut ch) = guard.child.take() {
        let pid = ch.id();
        let _ = ch.kill();
        let _ = ch.wait();
        backend.write_force_stopped_status(&guard.studio_dir, pid);
        format!(
            "{{\"ok\":true,\"message\":\"Terminated GPU worker PID {} & released VRAM\"}}",
            pid
        )
    } else {
        "{\"ok\":true,\"message\":\"No active GPU worker running\"}".to_string()
    }
}
