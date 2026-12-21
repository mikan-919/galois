//! Process-Decoupled Pure-CPU HTTP Supervisor Daemon for `Galois-02` Web Studio GUI (`0` External Crates).
//!
//! Runs with `0 MB` GPU VRAM footprint on `:8084` (avoiding `:8081/:8082/:8083`), spawning & supervising
//! a separate child GPU worker process so `[Pause & Save]` exits the GPU worker and frees 100% of VRAM.

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use super::super::model::Galois02Model;
use super::super::spec::resolve_preset;
use super::ipc::{
    self, extract_json_bool, extract_json_f64, extract_json_str, json_escape, StudioCommand,
    WorkerStatus,
};
use super::ui_html::STUDIO_INDEX_HTML;

struct SupervisorState {
    studio_dir: PathBuf,
    default_ckpt_dir: PathBuf,
    child: Option<Child>,
    cumulative_kwh: f64,
    last_power_poll: Instant,
}

#[derive(Clone, Debug, Default)]
struct GpuHwStats {
    name: String,
    mem_used_mib: u64,
    mem_total_mib: u64,
    util_pct: u64,
    temp_c: u64,
    power_w: f64,
}

fn query_nvidia_smi() -> GpuHwStats {
    let out = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw",
            "--format=csv,noheader,nounits",
        ])
        .output();
    let Ok(o) = out else {
        return GpuHwStats {
            name: "CUDA GPU".to_string(),
            ..Default::default()
        };
    };
    let line = String::from_utf8_lossy(&o.stdout);
    let first = line.lines().next().unwrap_or("");
    let parts: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
    if parts.len() < 6 {
        return GpuHwStats {
            name: "CUDA GPU".to_string(),
            ..Default::default()
        };
    }
    GpuHwStats {
        name: parts[0].to_string(),
        mem_used_mib: parts[1].parse().unwrap_or(0),
        mem_total_mib: parts[2].parse().unwrap_or(0),
        util_pct: parts[3].parse().unwrap_or(0),
        temp_c: parts[4].parse().unwrap_or(0),
        power_w: parts[5].parse().unwrap_or(0.0),
    }
}

pub fn run_studio_server(port: u16, studio_dir: PathBuf, default_ckpt_dir: PathBuf) {
    let _ = fs::create_dir_all(&studio_dir);
    let _ = fs::create_dir_all(&default_ckpt_dir);

    let bind_addr = format!("0.0.0.0:{}", port);
    let listener = TcpListener::bind(&bind_addr)
        .unwrap_or_else(|e| panic!("Failed to bind Galois-02 Studio on {}: {}", bind_addr, e));

    println!(
        "========================================================================================="
    );
    println!("  Galois-02 Process-Decoupled Web Studio GUI (0 MB Supervisor VRAM)");
    println!("  URL        : http://127.0.0.1:{}", port);
    println!("  Studio IPC : {}", studio_dir.display());
    println!("  Checkpoints: {}", default_ckpt_dir.display());
    println!(
        "========================================================================================="
    );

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
        std::thread::spawn(move || {
            let _ = handle_http_conn(stream, &st);
        });
    }
}

fn handle_http_conn(
    mut stream: TcpStream,
    state: &Arc<Mutex<SupervisorState>>,
) -> std::io::Result<()> {
    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(5)));
    let mut buf = [0u8; 16384];
    let mut n_read = 0usize;
    let mut header_end = None;

    loop {
        let n = stream.read(&mut buf[n_read..])?;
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
        return Ok(());
    }
    let h_end = header_end.unwrap_or(n_read);
    let head_str = String::from_utf8_lossy(&buf[..h_end]);
    let first_line = head_str.lines().next().unwrap_or("");
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("GET");
    let path = parts.next().unwrap_or("/");

    let content_len: usize = head_str
        .lines()
        .find_map(|l| {
            let low = l.to_ascii_lowercase();
            low.strip_prefix("content-length:")
                .and_then(|v| v.trim().parse::<usize>().ok())
        })
        .unwrap_or(0);

    let mut body_bytes = buf[h_end..n_read].to_vec();
    while body_bytes.len() < content_len {
        let mut chunk = [0u8; 4096];
        let n = stream.read(&mut chunk)?;
        if n == 0 {
            break;
        }
        body_bytes.extend_from_slice(&chunk[..n]);
    }
    let body_str = String::from_utf8_lossy(&body_bytes).into_owned();

    match (method, path) {
        ("GET", "/") | ("GET", "/index.html") => write_http_response(
            &mut stream,
            200,
            "text/html; charset=utf-8",
            STUDIO_INDEX_HTML,
        ),
        ("GET", "/health") => write_http_response(
            &mut stream,
            200,
            "application/json",
            "{\"ok\":true,\"service\":\"galois-02-studio\"}",
        ),
        ("GET", "/api/state") => {
            let json = build_api_state_json(state);
            write_http_response(&mut stream, 200, "application/json", &json)
        }
        ("POST", "/api/start") => {
            let resp = handle_start_worker(state, &body_str);
            write_http_response(&mut stream, 200, "application/json", &resp)
        }
        ("POST", "/api/command") => {
            let resp = handle_worker_command(state, &body_str);
            write_http_response(&mut stream, 200, "application/json", &resp)
        }
        ("POST", "/api/knobs") => {
            let resp = handle_hot_knobs(state, &body_str);
            write_http_response(&mut stream, 200, "application/json", &resp)
        }
        ("POST", "/api/stop_force") => {
            let resp = handle_force_stop(state);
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

fn build_api_state_json(state: &Arc<Mutex<SupervisorState>>) -> String {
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

    let worker_raw = ipc::read_worker_status_raw(&guard.studio_dir);
    let launch_raw = fs::read_to_string(guard.studio_dir.join("last_launch.json"))
        .unwrap_or_else(|_| "null".to_string());
    let telem_arr = ipc::read_recent_telemetry_json_array(&guard.studio_dir, 320);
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

fn handle_start_worker(state: &Arc<Mutex<SupervisorState>>, body: &str) -> String {
    let mut guard = state.lock().expect("supervisor lock");
    if let Some(ref mut ch) = guard.child {
        if ch.try_wait().ok().flatten().is_none() {
            return "{\"ok\":false,\"message\":\"GPU Worker is already running\"}".to_string();
        }
        guard.child = None;
    }

    let preset = extract_json_str(body, "preset").unwrap_or_else(|| "mini-8m".to_string());
    let batch_size = (extract_json_f64(body, "batch_size").unwrap_or(4.0) as usize).max(1);
    let seq_bytes = (extract_json_f64(body, "seq_bytes").unwrap_or(256.0) as usize).max(32);
    let total_steps = (extract_json_f64(body, "total_steps").unwrap_or(2000.0) as usize).max(1);
    let base_lr = extract_json_f64(body, "base_lr").unwrap_or(1.5e-3) as f32;
    let weight_decay = extract_json_f64(body, "weight_decay").unwrap_or(0.05) as f32;
    let grad_clip = extract_json_f64(body, "grad_clip").unwrap_or(1.0) as f32;
    let active_loops = extract_json_f64(body, "active_loops").unwrap_or(0.0) as usize;
    let breaker = extract_json_bool(body, "breaker").unwrap_or(false);
    let fresh = extract_json_bool(body, "fresh").unwrap_or(false);

    let ckpt_dir = extract_json_str(body, "ckpt_dir")
        .filter(|s| !s.trim().is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(|| guard.default_ckpt_dir.clone());
    let train_corpus = extract_json_str(body, "train_corpus")
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| {
            if Path::new("data/flagship/galois02_chinchilla_11g_train.utf8").exists() {
                "data/flagship/galois02_chinchilla_11g_train.utf8".to_string()
            } else if Path::new("data/flagship/galois02_high_density_mix_train.utf8").exists() {
                "data/flagship/galois02_high_density_mix_train.utf8".to_string()
            } else if Path::new("data/flagship/fineweb2_ja_chinchilla_train.utf8").exists() {
                "data/flagship/fineweb2_ja_chinchilla_train.utf8".to_string()
            } else {
                "data/flagship/fineweb2_ja_train.utf8".to_string()
            }
        });

    let launch_json = format!(
        "{{\"preset\":\"{}\",\"batch_size\":{},\"seq_bytes\":{},\"total_steps\":{},\"base_lr\":{:.6e},\"weight_decay\":{:.4},\"grad_clip\":{:.3},\"active_loops\":{},\"breaker\":{},\"ckpt_dir\":\"{}\",\"train_corpus\":\"{}\"}}",
        json_escape(&preset),
        batch_size,
        seq_bytes,
        total_steps,
        base_lr,
        weight_decay,
        grad_clip,
        active_loops,
        breaker,
        json_escape(&ckpt_dir.display().to_string()),
        json_escape(&train_corpus),
    );
    let _ = fs::write(guard.studio_dir.join("last_launch.json"), launch_json);

    if fresh {
        let _ = fs::remove_file(guard.studio_dir.join("telemetry.jsonl"));
    }
    let _ = fs::remove_file(guard.studio_dir.join("command.json"));

    let latest_ckpt = ckpt_dir.join("latest.galois02.ckpt");
    let target_spec_name = resolve_preset(&preset).name;
    let mut effective_total_steps = total_steps;
    let resume_opt = if !fresh && latest_ckpt.exists() {
        match Galois02Model::peek_checkpoint_header(&latest_ckpt) {
            Some((ckpt_preset, ckpt_step)) if ckpt_preset == target_spec_name => {
                if effective_total_steps <= ckpt_step {
                    effective_total_steps = ckpt_step + total_steps;
                }
                Some(latest_ckpt)
            }
            Some((old_preset, _)) => {
                let bak = ckpt_dir.join(format!("prev_{}.galois02.ckpt", old_preset));
                let _ = fs::rename(&latest_ckpt, &bak);
                let _ = fs::remove_file(guard.studio_dir.join("telemetry.jsonl"));
                None
            }
            None => {
                let bak = ckpt_dir.join("prev_incompatible.galois02.ckpt");
                let _ = fs::rename(&latest_ckpt, &bak);
                let _ = fs::remove_file(guard.studio_dir.join("telemetry.jsonl"));
                None
            }
        }
    } else {
        None
    };

    let prev_prompt = ipc::read_hot_knobs(&guard.studio_dir)
        .and_then(|k| k.sample_prompt)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "Galois-02は、".to_string());
    let synced_knobs = format!(
        "{{\"base_lr\":{:.6e},\"weight_decay\":{:.4},\"grad_clip\":{:.3},\"active_loops\":{},\"total_steps\":{},\"force_wsd_phase\":\"auto\",\"sample_prompt\":\"{}\"}}",
        base_lr,
        weight_decay,
        grad_clip,
        active_loops,
        effective_total_steps,
        json_escape(&prev_prompt),
    );
    let _ = ipc::write_hot_knobs_raw(&guard.studio_dir, &synced_knobs);

    let raw_exe = std::env::current_exe().expect("current_exe");
    let raw_str = raw_exe.to_string_lossy();
    let exe = if let Some(clean) = raw_str.strip_suffix(" (deleted)") {
        let p = PathBuf::from(clean);
        if p.exists() {
            p
        } else {
            raw_exe
        }
    } else {
        raw_exe
    };
    let exe_name = exe.file_name().and_then(|s| s.to_str()).unwrap_or("galois");
    let mut cmd = Command::new(&exe);
    if !exe_name.contains("galois_02_runner") {
        cmd.arg("02");
    }
    cmd.arg("worker")
        .arg("--preset")
        .arg(&preset)
        .arg("--batch")
        .arg(batch_size.to_string())
        .arg("--seq-bytes")
        .arg(seq_bytes.to_string())
        .arg("--steps")
        .arg(effective_total_steps.to_string())
        .arg("--lr")
        .arg(format!("{:.6e}", base_lr))
        .arg("--wd")
        .arg(format!("{:.4}", weight_decay))
        .arg("--clip")
        .arg(format!("{:.3}", grad_clip))
        .arg("--ckpt-dir")
        .arg(&ckpt_dir)
        .arg("--train-corpus")
        .arg(&train_corpus)
        .arg("--studio-dir")
        .arg(&guard.studio_dir);

    if breaker {
        cmd.arg("--breaker");
    }
    if active_loops > 0 {
        cmd.arg("--loops").arg(active_loops.to_string());
    }
    if let Some(ref rk) = resume_opt {
        cmd.arg("--resume").arg(rk);
    }

    match cmd.spawn() {
        Ok(child) => {
            let pid = child.id();
            guard.child = Some(child);
            guard.last_power_poll = Instant::now();
            let mode = if resume_opt.is_some() {
                "Resumed from latest checkpoint"
            } else {
                "Started fresh GPU worker"
            };
            format!(
                "{{\"ok\":true,\"pid\":{},\"message\":\"{} (PID {})\"}}",
                pid, mode, pid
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
    match ipc::push_worker_command(&guard.studio_dir, &cmd) {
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
    match ipc::write_hot_knobs_raw(&guard.studio_dir, body) {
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

fn handle_force_stop(state: &Arc<Mutex<SupervisorState>>) -> String {
    let mut guard = state.lock().expect("supervisor lock");
    if let Some(mut ch) = guard.child.take() {
        let pid = ch.id();
        let _ = ch.kill();
        let _ = ch.wait();
        let _ = ipc::write_worker_status(
            &guard.studio_dir,
            &WorkerStatus {
                state: "paused".to_string(),
                pid: 0,
                preset: "-".to_string(),
                unique_params: 0,
                effective_params: 0,
                step: 0,
                total_steps: 0,
                active_loops: 0,
                wsd_phase: "stopped".to_string(),
                lr: 0.0,
                last_ckpt: String::new(),
                message: format!("Force-stopped PID {} & freed GPU VRAM", pid),
            },
        );
        format!(
            "{{\"ok\":true,\"message\":\"Terminated GPU worker PID {} & released VRAM\"}}",
            pid
        )
    } else {
        "{\"ok\":true,\"message\":\"No active GPU worker running\"}".to_string()
    }
}

fn write_http_response(
    stream: &mut TcpStream,
    status: u16,
    content_type: &str,
    body: &str,
) -> std::io::Result<()> {
    let reason = match status {
        200 => "OK",
        404 => "Not Found",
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

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    haystack.windows(needle.len()).position(|w| w == needle)
}

#[allow(dead_code)]
fn _touch_path(p: &Path) -> bool {
    p.exists()
}
