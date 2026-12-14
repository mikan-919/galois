//! Zero-dependency real-time Flagship training dashboard HTTP server (pure Rust `std::net::TcpListener`).
//! Serves interactive learning curves (`checkpoints_flagship/*/pretrain_log.jsonl` + legacy `.csv`),
//! fine-grained 15s live step curves & generated samples (`/tmp/galois_*.log`), live scrolling console logs,
//! RTX GPU telemetry (`nvidia-smi`), and 1-click standalone HTML snapshot export.
//!
//! Usage:
//!   galois serve [--port 8080] [--host 0.0.0.0] [--ckpt-root checkpoints_flagship] [--log /tmp/galois_255m_2s.log]

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant, SystemTime};

#[derive(Clone)]
struct ServerConfig {
    ckpt_root: String,
    explicit_logs: Vec<String>,
    csv_paths: Vec<String>,
}

struct CachedGpu {
    last_fetch: Instant,
    json: String,
}

fn json_escape(s: &str) -> String {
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

/// Extract a numeric field `"key":123.45` from a flat JSONL line without external crates.
fn extract_json_f64(line: &str, key: &str) -> Option<f64> {
    let pat = format!("\"{}\":", key);
    let idx = line.find(&pat)? + pat.len();
    let rest = line[idx..].trim_start();
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E'))
        .unwrap_or(rest.len());
    rest[..end].parse::<f64>().ok()
}

fn extract_json_gates(line: &str) -> [f64; 4] {
    let mut out = [0.0; 4];
    if let Some(idx) = line.find("\"gates\":[") {
        let rest = &line[idx + 9..];
        if let Some(end) = rest.find(']') {
            for (i, part) in rest[..end].split(',').take(4).enumerate() {
                out[i] = part.trim().parse::<f64>().unwrap_or(0.0);
            }
        }
    }
    out
}

#[derive(Clone)]
struct EvalRow {
    step: u64,
    raw_elapsed_s: f64,
    cum_elapsed_s: f64,
    raw_mb: f64,
    cum_mb: f64,
    kb_s: f64,
    train_ema_bpb: f64,
    val_all: f64,
    val_en: f64,
    val_ja: f64,
    val_code: f64,
    chunk_b: f64,
    gates: [f64; 4],
}

fn parse_pretrain_jsonl(path: &Path) -> (Vec<EvalRow>, u64) {
    let mtime_secs = fs::metadata(path)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| t.duration_since(SystemTime::UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let text = match fs::read_to_string(path) {
        Ok(t) => t,
        Err(_) => return (Vec::new(), mtime_secs),
    };

    let mut rows: Vec<EvalRow> = Vec::new();
    let mut base_elapsed = 0.0f64;
    let mut base_mb = 0.0f64;
    let mut prev_raw_elapsed = 0.0f64;
    let mut prev_raw_mb = 0.0f64;
    let mut prev_step = 0u64;

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || !line.starts_with('{') {
            continue;
        }
        let Some(step_f) = extract_json_f64(line, "step") else { continue };
        let step = step_f as u64;
        let elapsed_s = extract_json_f64(line, "elapsed_s").unwrap_or(0.0);
        let mb_seen = extract_json_f64(line, "mb_seen").unwrap_or(0.0);
        let train_ema_bpb = extract_json_f64(line, "train_ema_bpb").unwrap_or(0.0);
        let val_all = extract_json_f64(line, "val_all").unwrap_or(0.0);
        let val_en = extract_json_f64(line, "val_en").unwrap_or(0.0);
        let val_ja = extract_json_f64(line, "val_ja").unwrap_or(0.0);
        let val_code = extract_json_f64(line, "val_code").unwrap_or(0.0);
        let chunk_b = extract_json_f64(line, "chunk_b").unwrap_or(0.0);
        let gates = extract_json_gates(line);

        // If the log contains a fresh restart from step < prev_step, reset trajectory to the latest lineage
        if !rows.is_empty() && step <= prev_step {
            rows.retain(|r| r.step < step);
            if let Some(last) = rows.last() {
                base_elapsed = last.cum_elapsed_s - last.raw_elapsed_s;
                base_mb = last.cum_mb - last.raw_mb;
                prev_raw_elapsed = last.raw_elapsed_s;
                prev_raw_mb = last.raw_mb;
            } else {
                base_elapsed = 0.0;
                base_mb = 0.0;
                prev_raw_elapsed = 0.0;
                prev_raw_mb = 0.0;
            }
        }

        // Detect `--resume` session boundary where session `elapsed_s` / `mb_seen` reset near 0
        if !rows.is_empty() && (elapsed_s + 1.0 < prev_raw_elapsed || mb_seen + 0.05 < prev_raw_mb) {
            base_elapsed += prev_raw_elapsed;
            base_mb += prev_raw_mb;
        }

        let cum_elapsed_s = base_elapsed + elapsed_s;
        let cum_mb = base_mb + mb_seen;

        let kb_s = if let Some(prev) = rows.last() {
            let dt = (cum_elapsed_s - prev.cum_elapsed_s).max(1e-3);
            let dmb = (cum_mb - prev.cum_mb).max(0.0);
            if dmb > 0.0 && dt > 0.5 {
                (dmb * 1_000_000.0 / 1024.0) / dt
            } else if elapsed_s > 0.5 {
                (mb_seen * 1_000_000.0 / 1024.0) / elapsed_s
            } else {
                0.0
            }
        } else if elapsed_s > 0.5 {
            (mb_seen * 1_000_000.0 / 1024.0) / elapsed_s
        } else {
            0.0
        };

        prev_raw_elapsed = elapsed_s;
        prev_raw_mb = mb_seen;
        prev_step = step;

        rows.push(EvalRow {
            step,
            raw_elapsed_s: elapsed_s,
            cum_elapsed_s,
            raw_mb: mb_seen,
            cum_mb,
            kb_s,
            train_ema_bpb,
            val_all,
            val_en,
            val_ja,
            val_code,
            chunk_b,
            gates,
        });
    }
    (rows, mtime_secs)
}

fn discover_runs(ckpt_root: &str) -> Vec<(String, PathBuf)> {
    let mut out: Vec<(String, PathBuf)> = Vec::new();
    let root = Path::new(ckpt_root);
    if let Ok(entries) = fs::read_dir(root) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.is_dir() {
                let log_p = p.join("pretrain_log.jsonl");
                if log_p.exists() {
                    let name = p
                        .file_name()
                        .and_then(|s| s.to_str())
                        .unwrap_or("run")
                        .to_string();
                    out.push((name, log_p));
                }
            }
        }
    }
    out.sort_by(|a, b| {
        let ma = fs::metadata(&a.1).and_then(|m| m.modified()).ok();
        let mb = fs::metadata(&b.1).and_then(|m| m.modified()).ok();
        mb.cmp(&ma).then_with(|| a.0.cmp(&b.0))
    });
    out
}

fn discover_live_logs(cfg: &ServerConfig) -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();
    for p in &cfg.explicit_logs {
        let pb = PathBuf::from(p);
        if pb.exists() && !paths.contains(&pb) {
            paths.push(pb);
        }
    }
    for dir in ["/tmp", &cfg.ckpt_root] {
        if let Ok(entries) = fs::read_dir(dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.is_file() {
                    let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                    if (fname.starts_with("galois") && fname.ends_with(".log"))
                        || fname == "train.log"
                        || fname == "pretrain.log"
                    {
                        if !paths.contains(&p) {
                            paths.push(p);
                        }
                    }
                }
            }
        }
    }
    paths.sort_by(|a, b| {
        let ma = fs::metadata(a).and_then(|m| m.modified()).ok();
        let mb = fs::metadata(b).and_then(|m| m.modified()).ok();
        mb.cmp(&ma)
    });
    paths
}

struct LiveStepPoint {
    step: u64,
    min: f64,
    mb: f64,
    kb_s: f64,
    train_bpb: f64,
    ema_bpb: f64,
    lr: f64,
    gn: f64,
    c1: f64,
    c2: f64,
    core_m: u64,
}

struct SampleEvent {
    step: u64,
    min: f64,
    val_bpb: f64,
    en: f64,
    ja: f64,
    code: f64,
    is_best: bool,
    stream_bps: f64,
    skip_pct: f64,
    sample: String,
}

fn after_prefix<'a>(s: &'a str, pat: &str) -> Option<&'a str> {
    let i = s.find(pat)?;
    Some(&s[i + pat.len()..])
}

fn parse_leading_f64(s: &str) -> Option<f64> {
    let t = s.trim_start();
    let end = t
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+' || c == 'e' || c == 'E'))
        .unwrap_or(t.len());
    if end == 0 {
        None
    } else {
        t[..end].parse::<f64>().ok()
    }
}

fn parse_live_stdout(path: &Path, tail_max_lines: usize) -> (String, Vec<LiveStepPoint>, Vec<SampleEvent>, Vec<String>) {
    let mut tier_hint = String::new();
    let mut steps: Vec<LiveStepPoint> = Vec::new();
    let mut samples: Vec<SampleEvent> = Vec::new();

    let raw = match fs::read_to_string(path) {
        Ok(s) => s,
        Err(_) => return (tier_hint, steps, samples, Vec::new()),
    };

    let all_lines: Vec<&str> = raw.lines().collect();
    let mut pending_eval: Option<SampleEvent> = None;

    for &line in &all_lines {
        let trimmed = line.trim();
        if trimmed.contains("GALOIS FLAGSHIP PRETRAIN | Tier=") {
            if let Some(rest) = after_prefix(trimmed, "Tier=") {
                let end = rest.find(|c: char| c.is_whitespace() || c == '(').unwrap_or(rest.len());
                tier_hint = rest[..end].to_lowercase();
            }
        } else if trimmed.starts_with("[step ") {
            // Example:
            // [step  4981 |   7.8m |   17.8 MB |  37.3 KB/s] train_bpb=1.5268 (ema=1.4729) | lr=4.20e-4 gn=0.25 | c1=3.26B c2=10.55B (4t M2=3106) | MoE=[...]
            if let Some(bracket_end) = trimmed.find(']') {
                let head = &trimmed[1..bracket_end];
                let parts: Vec<&str> = head.split('|').collect();
                if parts.len() >= 4 {
                    let step = after_prefix(parts[0], "step")
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0) as u64;
                    let min = parse_leading_f64(parts[1]).unwrap_or(0.0);
                    let mb = parse_leading_f64(parts[2]).unwrap_or(0.0);
                    let kb_s = parse_leading_f64(parts[3]).unwrap_or(0.0);
                    let body = &trimmed[bracket_end + 1..];
                    let train_bpb = after_prefix(body, "train_bpb=").and_then(parse_leading_f64).unwrap_or(0.0);
                    let ema_bpb = after_prefix(body, "ema=").and_then(parse_leading_f64).unwrap_or(train_bpb);
                    let lr = after_prefix(body, "lr=").and_then(parse_leading_f64).unwrap_or(0.0);
                    let gn = after_prefix(body, "gn=").and_then(parse_leading_f64).unwrap_or(0.0);
                    let c1 = after_prefix(body, "c1=")
                        .or_else(|| after_prefix(body, "chunk="))
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0);
                    let c2 = after_prefix(body, "c2=").and_then(parse_leading_f64).unwrap_or(0.0);
                    let core_m = after_prefix(body, "M2=")
                        .or_else(|| after_prefix(body, "M1="))
                        .and_then(parse_leading_f64)
                        .unwrap_or(0.0) as u64;
                    if step > 0 {
                        steps.push(LiveStepPoint {
                            step,
                            min,
                            mb,
                            kb_s,
                            train_bpb,
                            ema_bpb,
                            lr,
                            gn,
                            c1,
                            c2,
                            core_m,
                        });
                    }
                }
            }
        } else if trimmed.starts_with(">>> [EVAL step ") {
            if let Some(ev) = pending_eval.take() {
                samples.push(ev);
            }
            let step = after_prefix(trimmed, "[EVAL step ")
                .and_then(parse_leading_f64)
                .unwrap_or(0.0) as u64;
            let min = after_prefix(trimmed, "@ ").and_then(parse_leading_f64).unwrap_or(0.0);
            let val_bpb = after_prefix(trimmed, "Val BPB=").and_then(parse_leading_f64).unwrap_or(0.0);
            let en = after_prefix(trimmed, "EN=").and_then(parse_leading_f64).unwrap_or(0.0);
            let ja = after_prefix(trimmed, "JA=").and_then(parse_leading_f64).unwrap_or(0.0);
            let code = after_prefix(trimmed, "Code=").and_then(parse_leading_f64).unwrap_or(0.0);
            let is_best = trimmed.contains("*BEST*");
            let stream_bps = after_prefix(trimmed, "Stream ").and_then(parse_leading_f64).unwrap_or(0.0);
            let skip_pct = after_prefix(trimmed, "B/s (").and_then(parse_leading_f64).unwrap_or(0.0);
            pending_eval = Some(SampleEvent {
                step,
                min,
                val_bpb,
                en,
                ja,
                code,
                is_best,
                stream_bps,
                skip_pct,
                sample: String::new(),
            });
        } else if trimmed.starts_with("Sample:") {
            if let Some(mut ev) = pending_eval.take() {
                ev.sample = trimmed.trim_start_matches("Sample:").trim().to_string();
                samples.push(ev);
            }
        }
    }
    if let Some(ev) = pending_eval.take() {
        samples.push(ev);
    }

    let start_idx = all_lines.len().saturating_sub(tail_max_lines);
    let tail_lines: Vec<String> = all_lines[start_idx..].iter().map(|s| (*s).to_string()).collect();
    (tier_hint, steps, samples, tail_lines)
}

fn query_gpu_and_proc(cache: &Mutex<CachedGpu>) -> String {
    if let Ok(guard) = cache.lock() {
        if guard.last_fetch.elapsed() < Duration::from_millis(1800) && !guard.json.is_empty() {
            return guard.json.clone();
        }
    }

    let mut gpu_json = String::from("null");
    if let Ok(out) = Command::new("nvidia-smi")
        .args([
            "--query-gpu=name,power.draw,power.limit,utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu,clocks.sm",
            "--format=csv,noheader,nounits",
        ])
        .output()
    {
        if out.status.success() {
            let line = String::from_utf8_lossy(&out.stdout);
            let first = line.lines().next().unwrap_or("").trim();
            let cols: Vec<&str> = first.split(',').map(|s| s.trim()).collect();
            if cols.len() >= 9 {
                gpu_json = format!(
                    "{{\"name\":\"{}\",\"power_w\":{},\"power_limit_w\":{},\"gpu_util\":{},\"mem_util\":{},\"vram_used_mib\":{},\"vram_total_mib\":{},\"temp_c\":{},\"clock_mhz\":{}}}",
                    json_escape(cols[0]),
                    cols[1].parse::<f64>().unwrap_or(0.0),
                    cols[2].parse::<f64>().unwrap_or(0.0),
                    cols[3].parse::<f64>().unwrap_or(0.0),
                    cols[4].parse::<f64>().unwrap_or(0.0),
                    cols[5].parse::<f64>().unwrap_or(0.0),
                    cols[6].parse::<f64>().unwrap_or(0.0),
                    cols[7].parse::<f64>().unwrap_or(0.0),
                    cols[8].parse::<f64>().unwrap_or(0.0),
                );
            }
        }
    }

    // Check active training process via /proc without spawning ps
    let mut active_pid: u32 = 0;
    let mut active_cmd = String::new();
    if let Ok(proc_entries) = fs::read_dir("/proc") {
        for entry in proc_entries.flatten() {
            let fname = entry.file_name();
            let Some(pid_str) = fname.to_str() else { continue };
            let Ok(pid) = pid_str.parse::<u32>() else { continue };
            if let Ok(cmdline_bytes) = fs::read(entry.path().join("cmdline")) {
                if cmdline_bytes.is_empty() {
                    continue;
                }
                let cmdline: String = cmdline_bytes
                    .split(|&b| b == 0)
                    .filter(|s| !s.is_empty())
                    .map(|s| String::from_utf8_lossy(s).into_owned())
                    .collect::<Vec<_>>()
                    .join(" ");
                if cmdline.contains("flagship pretrain") && !cmdline.contains("sh -c") && !cmdline.contains("tee ") {
                    active_pid = pid;
                    active_cmd = cmdline;
                    break;
                }
            }
        }
    }

    let combined = format!(
        "{{\"gpu\":{},\"proc\":{{\"running\":{},\"pid\":{},\"cmd\":\"{}\"}}}}",
        gpu_json,
        if active_pid > 0 { "true" } else { "false" },
        active_pid,
        json_escape(&active_cmd)
    );

    if let Ok(mut guard) = cache.lock() {
        guard.last_fetch = Instant::now();
        guard.json = combined.clone();
    }
    combined
}

fn build_state_json(cfg: &ServerConfig, selected_log: Option<&str>, gpu_cache: &Mutex<CachedGpu>) -> String {
    let runs = discover_runs(&cfg.ckpt_root);
    let logs = discover_live_logs(cfg);
    let chosen_log: Option<PathBuf> = if let Some(req_log) = selected_log {
        logs.iter().find(|p| p.to_string_lossy() == req_log).cloned().or_else(|| logs.first().cloned())
    } else {
        logs.first().cloned()
    };

    let (live_tier, live_steps, live_samples, live_lines) = if let Some(ref lp) = chosen_log {
        parse_live_stdout(lp, 400)
    } else {
        (String::new(), Vec::new(), Vec::new(), Vec::new())
    };

    let sys_json = query_gpu_and_proc(gpu_cache);

    let mut out = String::with_capacity(65536);
    out.push_str("{\"sys\":");
    out.push_str(&sys_json);

    // Runs array
    out.push_str(",\"runs\":[");
    let mut base_offset_for_live = (0.0f64, 0.0f64); // (base_min, base_mb) for live session alignment

    for (ri, (name, path)) in runs.iter().enumerate() {
        if ri > 0 {
            out.push(',');
        }
        let (rows, mtime) = parse_pretrain_jsonl(path);

        // If this run matches live_tier, compute the resume offset so live 15s step points align on cumulative axes!
        if (!live_tier.is_empty() && name.eq_ignore_ascii_case(&live_tier)) || (live_tier.is_empty() && ri == 0) {
            if let (Some(first_live), Some(_last_eval)) = (live_steps.first(), rows.last()) {
                // Find the last eval row strictly prior to first_live.step
                let prior = rows.iter().rev().find(|r| r.step < first_live.step);
                if let Some(pr) = prior {
                    base_offset_for_live = (pr.cum_elapsed_s / 60.0, pr.cum_mb);
                }
            }
        }

        out.push_str("{\"name\":\"");
        out.push_str(&json_escape(name));
        out.push_str("\",\"path\":\"");
        out.push_str(&json_escape(&path.to_string_lossy()));
        out.push_str("\",\"mtime\":");
        out.push_str(&mtime.to_string());
        out.push_str(",\"rows\":[");
        for (i, r) in rows.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "[{},{:.2},{:.3},{:.2},{:.5},{:.5},{:.5},{:.5},{:.5},{:.3},[{:.4},{:.4},{:.4},{:.4}]]",
                r.step,
                r.cum_elapsed_s,
                r.cum_mb,
                r.kb_s,
                r.train_ema_bpb,
                r.val_all,
                r.val_en,
                r.val_ja,
                r.val_code,
                r.chunk_b,
                r.gates[0],
                r.gates[1],
                r.gates[2],
                r.gates[3]
            ));
        }
        out.push_str("]}");
    }
    out.push(']');

    // Available log files
    out.push_str(",\"log_files\":[");
    for (i, lp) in logs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(&lp.to_string_lossy()));
        out.push('"');
    }
    out.push(']');

    // Active live log payload
    out.push_str(",\"live\":{");
    out.push_str("\"path\":\"");
    if let Some(ref lp) = chosen_log {
        out.push_str(&json_escape(&lp.to_string_lossy()));
    }
    out.push_str("\",\"tier\":\"");
    out.push_str(&json_escape(&live_tier));
    out.push_str(&format!(
        "\",\"base_min\":{:.3},\"base_mb\":{:.3},\"steps\":[",
        base_offset_for_live.0, base_offset_for_live.1
    ));
    for (i, s) in live_steps.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "[{},{:.3},{:.3},{:.2},{:.5},{:.5},{:.3e},{:.3},{:.3},{:.3},{}]",
            s.step,
            base_offset_for_live.0 + s.min,
            base_offset_for_live.1 + s.mb,
            s.kb_s,
            s.train_bpb,
            s.ema_bpb,
            s.lr,
            s.gn,
            s.c1,
            s.c2,
            s.core_m
        ));
    }
    out.push_str("],\"samples\":[");
    for (i, ev) in live_samples.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"step\":{},\"min\":{:.2},\"val_bpb\":{:.4},\"en\":{:.4},\"ja\":{:.4},\"code\":{:.4},\"best\":{},\"bps\":{:.1},\"skip\":{:.1},\"text\":\"{}\"}}",
            ev.step,
            base_offset_for_live.0 + ev.min,
            ev.val_bpb,
            ev.en,
            ev.ja,
            ev.code,
            if ev.is_best { "true" } else { "false" },
            ev.stream_bps,
            ev.skip_pct,
            json_escape(&ev.sample)
        ));
    }
    out.push_str("],\"lines\":[");
    for (i, ln) in live_lines.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(&json_escape(ln));
        out.push('"');
    }
    out.push_str("]}}");
    out
}

fn send_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &[u8]) {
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

fn url_decode(s: &str) -> String {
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

fn handle_client(mut stream: TcpStream, cfg: Arc<ServerConfig>, gpu_cache: Arc<Mutex<CachedGpu>>) {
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
        send_response(&mut stream, "200 OK", "application/json; charset=utf-8", json.as_bytes());
    } else if path == "/health" {
        send_response(&mut stream, "200 OK", "application/json; charset=utf-8", b"{\"ok\":true}");
    } else {
        let _ = &cfg.csv_paths;
        send_response(&mut stream, "200 OK", "text/html; charset=utf-8", DASHBOARD_HTML.as_bytes());
    }
}

pub fn run_serve_cli(args: &[String]) {
    let mut port: u16 = 8080;
    let mut host = "0.0.0.0".to_string();
    let mut ckpt_root = "checkpoints_flagship".to_string();
    let mut explicit_logs: Vec<String> = Vec::new();
    let mut csv_paths: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--port" | "-p" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8080);
                i += 2;
            }
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--ckpt-root" if i + 1 < args.len() => {
                ckpt_root = args[i + 1].clone();
                i += 2;
            }
            "--log" if i + 1 < args.len() => {
                for p in args[i + 1].split(',') {
                    let t = p.trim();
                    if !t.is_empty() {
                        explicit_logs.push(t.to_string());
                    }
                }
                i += 2;
            }
            "--csv" if i + 1 < args.len() => {
                for p in args[i + 1].split(',') {
                    let t = p.trim();
                    if !t.is_empty() {
                        csv_paths.push(t.to_string());
                    }
                }
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr)
        .unwrap_or_else(|e| panic!("Failed to bind dashboard server on {}: {}", addr, e));

    let cfg = Arc::new(ServerConfig {
        ckpt_root,
        explicit_logs,
        csv_paths,
    });
    let runs = discover_runs(&cfg.ckpt_root);
    let logs = discover_live_logs(&cfg);
    let run_names: Vec<&str> = runs.iter().map(|(n, _)| n.as_str()).collect();
    let log_str = logs
        .first()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_else(|| "(auto-detecting)".to_string());

    println!("======================================================================");
    println!("  Project Galois — Live Flagship Training Dashboard Server");
    println!("  Local URL : http://localhost:{}", port);
    println!("  Bind      : {}", addr);
    println!("  Runs      : {}", if run_names.is_empty() { "(none yet)".into() } else { run_names.join(", ") });
    println!("  Live Log  : {}", log_str);
    println!("======================================================================");
    let _ = std::io::stdout().flush();

    let gpu_cache = Arc::new(Mutex::new(CachedGpu {
        last_fetch: Instant::now() - Duration::from_secs(10),
        json: String::new(),
    }));

    for stream in listener.incoming().flatten() {
        let cfg_c = Arc::clone(&cfg);
        let gpu_c = Arc::clone(&gpu_cache);
        thread::spawn(move || handle_client(stream, cfg_c, gpu_c));
    }
}

const DASHBOARD_HTML: &str = r##"<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Project Galois — Live Training Monitor</title>
<style>
  :root {
    --bg: #090d16;
    --panel: #111726;
    --panel-alt: #0d1220;
    --border: #1e293b;
    --border-hi: #334155;
    --text: #e2e8f0;
    --muted: #94a3b8;
    --dim: #64748b;
    --accent: #38bdf8;
    --emerald: #34d399;
    --amber: #fbbf24;
    --rose: #fb7185;
    --violet: #a78bfa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg);
    color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;
    padding: 16px 20px 28px;
    line-height: 1.45;
  }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding-bottom: 14px;
    margin-bottom: 14px;
    border-bottom: 1px solid var(--border);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    flex-wrap: wrap;
  }
  .brand h1 {
    font-size: 18px;
    font-weight: 700;
    letter-spacing: -0.02em;
  }
  .status-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    font-size: 12px;
    font-weight: 600;
    padding: 4px 10px;
    border-radius: 999px;
    background: rgba(52, 211, 153, 0.12);
    border: 1px solid rgba(52, 211, 153, 0.35);
    color: var(--emerald);
  }
  .status-pill.idle {
    background: rgba(148, 163, 184, 0.12);
    border-color: rgba(148, 163, 184, 0.3);
    color: var(--muted);
  }
  .dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    background: currentColor;
    box-shadow: 0 0 8px currentColor;
  }
  .gpu-bar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 10px;
    font-size: 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 6px 12px;
    border-radius: 8px;
    color: #cbd5e1;
  }
  .gpu-chip { display: inline-flex; align-items: center; gap: 5px; }
  .gpu-chip span { color: var(--muted); }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 14px;
  }
  .run-toggles, .controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
    font-size: 12px;
    color: var(--muted);
  }
  .run-pill {
    display: inline-flex;
    align-items: center;
    gap: 7px;
    padding: 5px 11px;
    border-radius: 8px;
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--text);
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
    user-select: none;
    transition: border-color 0.15s, opacity 0.15s;
  }
  .run-pill.off { opacity: 0.42; }
  .run-pill:hover { border-color: var(--border-hi); }
  .swatch { width: 10px; height: 10px; border-radius: 3px; display: inline-block; }
  .btn-group {
    display: inline-flex;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 8px;
    overflow: hidden;
  }
  .btn-group button, .btn {
    background: var(--panel);
    border: 1px solid var(--border);
    color: var(--muted);
    padding: 5px 11px;
    cursor: pointer;
    font-size: 12px;
    font-weight: 600;
    border-radius: 8px;
  }
  .btn-group button { border: none; border-radius: 0; }
  .btn-group button.active, .btn.active {
    background: #1e293b;
    color: #fff;
  }
  .btn:hover { border-color: var(--border-hi); color: #fff; }
  .cards {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(310px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 13px 15px;
  }
  .card-head {
    display: flex;
    align-items: center;
    justify-content: space-between;
    margin-bottom: 10px;
  }
  .card-title { display: inline-flex; align-items: center; gap: 8px; font-weight: 700; font-size: 14px; }
  .badge-live {
    font-size: 10px;
    padding: 2px 6px;
    border-radius: 4px;
    background: rgba(56, 189, 248, 0.16);
    color: var(--accent);
    font-weight: 700;
  }
  .metrics {
    display: grid;
    grid-template-columns: repeat(4, 1fr);
    gap: 8px;
    font-size: 12px;
  }
  .metric label { display: block; color: var(--muted); font-size: 11px; margin-bottom: 2px; }
  .metric strong { font-size: 14px; font-variant-numeric: tabular-nums; font-family: ui-monospace, monospace; }
  .sub-domains {
    margin-top: 9px;
    padding-top: 8px;
    border-top: 1px solid var(--border);
    display: flex;
    justify-content: space-between;
    font-size: 11.5px;
    color: var(--muted);
    font-family: ui-monospace, monospace;
  }
  .charts-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 14px;
    margin-bottom: 16px;
  }
  @media (max-width: 980px) {
    .charts-grid { grid-template-columns: 1fr; }
    .bottom-grid { grid-template-columns: 1fr !important; }
  }
  .panel {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 13px 14px;
  }
  .panel-head {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    margin-bottom: 8px;
  }
  .panel-title { font-size: 13.5px; font-weight: 700; color: #cbd5e1; }
  .legend-inline {
    display: flex;
    flex-wrap: wrap;
    gap: 10px;
    font-size: 11px;
    color: var(--muted);
    font-family: ui-monospace, monospace;
  }
  canvas { width: 100%; height: 270px; display: block; cursor: crosshair; }
  .bottom-grid {
    display: grid;
    grid-template-columns: 1.35fr 1fr;
    gap: 14px;
  }
  .log-controls {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  input[type="text"], select {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    color: var(--text);
    border-radius: 6px;
    padding: 4px 8px;
    font-size: 12px;
  }
  .log-box {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    height: 390px;
    overflow-y: auto;
    padding: 10px 12px;
    font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    font-size: 11.8px;
    line-height: 1.55;
    white-space: pre-wrap;
    word-break: break-all;
  }
  .ln-eval { color: var(--emerald); font-weight: 700; }
  .ln-best { color: var(--amber); font-weight: 700; }
  .ln-sample { color: #93c5fd; }
  .ln-step { color: #cbd5e1; }
  .ln-dim { color: var(--dim); }
  .samples-box {
    height: 390px;
    overflow-y: auto;
    display: flex;
    flex-direction: column;
    gap: 9px;
    padding-right: 4px;
  }
  .sample-card {
    background: var(--panel-alt);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    font-size: 12px;
  }
  .sample-meta {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    gap: 6px;
    font-family: ui-monospace, monospace;
    font-size: 11px;
    color: var(--muted);
    margin-bottom: 6px;
  }
  .sample-text {
    color: #e2e8f0;
    font-size: 12.5px;
    line-height: 1.5;
  }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(9, 13, 22, 0.96);
    border: 1px solid var(--border-hi);
    border-radius: 8px;
    padding: 8px 10px;
    font-size: 11.5px;
    font-family: ui-monospace, monospace;
    color: var(--text);
    display: none;
    z-index: 100;
    box-shadow: 0 10px 26px rgba(0, 0, 0, 0.5);
  }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>Project Galois — Live Training Dashboard</h1>
    <div class="status-pill" id="procBadge"><span class="dot"></span><span id="procText">Connecting...</span></div>
  </div>
  <div class="gpu-bar" id="gpuBar">GPU telemetry loading...</div>
</header>

<div class="toolbar">
  <div class="run-toggles" id="runToggles"></div>
  <div class="controls">
    <span>横軸:</span>
    <div class="btn-group" id="xMode">
      <button data-mode="mb" class="active">累積データ量 (MB)</button>
      <button data-mode="time">学習時間 (min)</button>
      <button data-mode="step">Step</button>
    </div>
    <span>ドメイン対象:</span>
    <select id="focusRun"></select>
    <button class="btn" id="btnPause">自動更新: ON (2s)</button>
    <button class="btn" id="btnExport">HTML保存</button>
  </div>
</div>

<div class="cards" id="cards"></div>

<div class="charts-grid">
  <div class="panel">
    <div class="panel-head">
      <span class="panel-title">Validation BPB &amp; Train EMA (全Tier比較)</span>
      <span class="legend-inline">実線●=Val BPB / 破線=Train EMA / ★=Best</span>
    </div>
    <canvas id="cVal"></canvas>
  </div>
  <div class="panel">
    <div class="panel-head">
      <span class="panel-title" id="domainTitle">ドメイン別 Val BPB (EN / JA / Code)</span>
      <div class="legend-inline">
        <span><b style="color:#fbbf24">●</b> EN</span>
        <span><b style="color:#38bdf8">●</b> JA</span>
        <span><b style="color:#34d399">●</b> Code</span>
        <span><b style="color:#e2e8f0">●</b> Overall</span>
      </div>
    </div>
    <canvas id="cDomain"></canvas>
  </div>
  <div class="panel">
    <div class="panel-head">
      <span class="panel-title">Live Step Train BPB (15秒粒度ログ)</span>
      <span class="legend-inline">薄線=Raw step BPB / 太線=EMA BPB</span>
    </div>
    <canvas id="cLiveStep"></canvas>
  </div>
  <div class="panel">
    <div class="panel-head">
      <span class="panel-title">スループット (KB/s) &amp; チャンク圧縮率 (Bytes/Token)</span>
      <div class="btn-group" id="auxMode">
        <button data-aux="kbs" class="active">速度 (KB/s)</button>
        <button data-aux="chunk">Chunk長 (B/tok)</button>
        <button data-aux="gates">MoE Gates (%)</button>
      </div>
    </div>
    <canvas id="cAux"></canvas>
  </div>
</div>

<div class="bottom-grid">
  <div class="panel">
    <div class="panel-head">
      <span class="panel-title">リアルタイム学習ログ <span id="logPathLabel" style="color:var(--muted);font-weight:400;font-size:11.5px"></span></span>
      <div class="log-controls">
        <select id="logFileSelect" style="display:none"></select>
        <div class="btn-group" id="logFilter">
          <button data-f="all" class="active">すべて</button>
          <button data-f="eval">EVAL / Sampleのみ</button>
          <button data-f="step">Stepのみ</button>
        </div>
        <input type="text" id="logSearch" placeholder="フィルタ文字列..." style="width:130px" />
        <label style="font-size:11.5px;color:var(--muted);cursor:pointer"><input type="checkbox" id="autoScroll" checked /> 末尾追従</label>
      </div>
    </div>
    <div class="log-box" id="logBox">Loading log...</div>
  </div>
  <div class="panel">
    <div class="panel-head">
      <span class="panel-title">生成サンプル推移 (2分ごとのEVALプレビュー)</span>
      <span class="legend-inline" id="sampleCount"></span>
    </div>
    <div class="samples-box" id="samplesBox"></div>
  </div>
</div>

<div class="tooltip" id="tooltip"></div>

<script>
const RUN_COLORS = ['#38bdf8', '#f472b6', '#34d399', '#fbbf24', '#a78bfa', '#fb7185'];
let state = window.__INITIAL_STATE__ || null;
let xMode = 'mb';
let auxMode = 'kbs';
let logFilter = 'all';
let paused = false;
let selectedLogFile = '';
let enabledRuns = {};
let focusRunName = '';
const chartMeta = {};

// EvalRow tuple indices:
// [0:step, 1:cum_elapsed_s, 2:cum_mb, 3:kb_s, 4:train_ema_bpb, 5:val_all, 6:val_en, 7:val_ja, 8:val_code, 9:chunk_b, 10:gates[4]]
function evalX(r) {
  if (xMode === 'mb') return r[2];
  if (xMode === 'time') return r[1] / 60.0;
  return r[0];
}
// LiveStep tuple indices:
// [0:step, 1:cum_min, 2:cum_mb, 3:kb_s, 4:train_bpb, 5:ema_bpb, 6:lr, 7:gn, 8:c1, 9:c2, 10:core_m]
function liveX(s) {
  if (xMode === 'mb') return s[2];
  if (xMode === 'time') return s[1];
  return s[0];
}
function xUnit() {
  if (xMode === 'mb') return ' MB';
  if (xMode === 'time') return 'm';
  return '';
}

document.querySelectorAll('#xMode button').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('#xMode button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    xMode = btn.dataset.mode;
    renderAll();
  };
});
document.querySelectorAll('#auxMode button').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('#auxMode button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    auxMode = btn.dataset.aux;
    renderCharts();
  };
});
document.querySelectorAll('#logFilter button').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('#logFilter button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    logFilter = btn.dataset.f;
    renderLogs();
  };
});
document.getElementById('logSearch').oninput = () => renderLogs();
document.getElementById('focusRun').onchange = e => {
  focusRunName = e.target.value;
  renderCharts();
};
document.getElementById('logFileSelect').onchange = e => {
  selectedLogFile = e.target.value;
  pollOnce();
};
document.getElementById('btnPause').onclick = e => {
  paused = !paused;
  e.target.textContent = paused ? '自動更新: 一時停止中' : '自動更新: ON (2s)';
  e.target.classList.toggle('active', paused);
};
document.getElementById('btnExport').onclick = () => {
  if (!state) return;
  const clone = document.documentElement.outerHTML.replace(
    'let state = window.__INITIAL_STATE__ || null;',
    'window.__INITIAL_STATE__ = ' + JSON.stringify(state) + ';\nlet state = window.__INITIAL_STATE__;'
  );
  const blob = new Blob(['<!DOCTYPE html>\n' + clone], { type: 'text/html;charset=utf-8' });
  const a = document.createElement('a');
  a.href = URL.createObjectURL(blob);
  const ts = new Date().toISOString().slice(0, 19).replace(/[:T]/g, '-');
  a.download = `galois-dashboard-${ts}.html`;
  a.click();
};

function drawChart(canvasId, seriesList, yFmt, emptyMsg) {
  const canvas = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth || 480;
  const H = canvas.clientHeight || 270;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 54, r: 16, t: 14, b: 26 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  seriesList.forEach(s => s.pts.forEach(p => {
    if (isFinite(p.x) && isFinite(p.y)) {
      if (p.x < xmin) xmin = p.x;
      if (p.x > xmax) xmax = p.x;
      if (p.y < ymin) ymin = p.y;
      if (p.y > ymax) ymax = p.y;
    }
  }));

  if (!isFinite(xmin)) {
    ctx.fillStyle = '#64748b';
    ctx.font = '12.5px sans-serif';
    ctx.fillText(emptyMsg || 'データ待機中...', pad.l + 10, pad.t + 30);
    chartMeta[canvasId] = null;
    return;
  }
  if (xmax <= xmin) xmax = xmin + 1;
  if (ymax <= ymin) { ymin -= 0.1; ymax += 0.1; }
  const ypad = (ymax - ymin) * 0.08;
  ymin = Math.max(0, ymin - ypad);
  ymax += ypad;

  const sx = x => pad.l + ((x - xmin) / (xmax - xmin)) * pw;
  const sy = y => pad.t + ph - ((y - ymin) / (ymax - ymin)) * ph;

  ctx.strokeStyle = '#1a2234';
  ctx.lineWidth = 1;
  ctx.font = '11px ui-monospace, monospace';
  ctx.fillStyle = '#8a97b1';
  for (let i = 0; i <= 4; i++) {
    const f = i / 4;
    const yv = ymin + (ymax - ymin) * (1 - f);
    const yp = pad.t + ph * f;
    ctx.beginPath(); ctx.moveTo(pad.l, yp); ctx.lineTo(W - pad.r, yp); ctx.stroke();
    ctx.fillText(yFmt(yv), 4, yp + 4);

    const xv = xmin + (xmax - xmin) * f;
    const xp = pad.l + pw * f;
    ctx.beginPath(); ctx.moveTo(xp, pad.t); ctx.lineTo(xp, pad.t + ph); ctx.stroke();
    const lbl = (xMode === 'step' ? Math.round(xv).toString() : xv.toFixed(1)) + xUnit();
    ctx.fillText(lbl, Math.max(pad.l - 10, Math.min(W - 48, xp - 16)), H - 7);
  }

  seriesList.forEach(s => {
    if (!s.pts.length) return;
    ctx.save();
    ctx.strokeStyle = s.color;
    ctx.globalAlpha = s.alpha || 1.0;
    ctx.lineWidth = s.width || 2.0;
    if (s.dashed) ctx.setLineDash([4, 4]);
    ctx.beginPath();
    s.pts.forEach((p, idx) => {
      const x = sx(p.x), y = sy(p.y);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.setLineDash([]);

    if (s.dots) {
      ctx.fillStyle = s.color;
      s.pts.forEach(p => {
        ctx.beginPath();
        ctx.arc(sx(p.x), sy(p.y), 2.8, 0, Math.PI * 2);
        ctx.fill();
      });
    }
    if (s.markMin && s.pts.length > 0) {
      let best = s.pts[0];
      for (const p of s.pts) if (p.y < best.y) best = p;
      const bx = sx(best.x), by = sy(best.y);
      ctx.fillStyle = '#fbbf24';
      ctx.beginPath();
      ctx.arc(bx, by, 4.8, 0, Math.PI * 2);
      ctx.fill();
      ctx.strokeStyle = '#090d16';
      ctx.lineWidth = 1.5;
      ctx.stroke();
    }
    ctx.restore();
  });

  chartMeta[canvasId] = { pad, pw, ph, xmin, xmax, ymin, ymax, seriesList, yFmt };
}

function attachHover(canvasId) {
  const canvas = document.getElementById(canvasId);
  const tip = document.getElementById('tooltip');
  canvas.onmousemove = e => {
    const m = chartMeta[canvasId];
    if (!m) { tip.style.display = 'none'; return; }
    const rect = canvas.getBoundingClientRect();
    const mx = e.clientX - rect.left;
    if (mx < m.pad.l || mx > rect.width - m.pad.r) { tip.style.display = 'none'; return; }
    const xVal = m.xmin + ((mx - m.pad.l) / m.pw) * (m.xmax - m.xmin);

    let html = `<div style="color:#94a3b8;margin-bottom:4px">x = ${xMode === 'step' ? Math.round(xVal) : xVal.toFixed(2)}${xUnit()}</div>`;
    m.seriesList.forEach(s => {
      if (!s.pts.length || s.hideTip) return;
      let best = s.pts[0], bd = Infinity;
      for (const p of s.pts) {
        const d = Math.abs(p.x - xVal);
        if (d < bd) { bd = d; best = p; }
      }
      const stepTag = best.step ? ` <span style="color:#64748b">(step ${best.step})</span>` : '';
      html += `<div><span style="color:${s.color}">●</span> <b>${s.name}</b>: ${m.yFmt(best.y)}${stepTag}</div>`;
    });
    tip.innerHTML = html;
    tip.style.display = 'block';
    tip.style.left = Math.min(window.innerWidth - 260, e.clientX + 14) + 'px';
    tip.style.top = Math.max(10, e.clientY - 16) + 'px';
  };
  canvas.onmouseleave = () => { tip.style.display = 'none'; };
}
['cVal', 'cDomain', 'cLiveStep', 'cAux'].forEach(attachHover);

function renderHeaderAndCards() {
  if (!state) return;
  const proc = (state.sys && state.sys.proc) || { running: false, pid: 0 };
  const gpu = state.sys && state.sys.gpu;
  const badge = document.getElementById('procBadge');
  const ptxt = document.getElementById('procText');
  if (proc.running) {
    badge.classList.remove('idle');
    ptxt.textContent = `TRAINING LIVE · PID ${proc.pid}`;
  } else {
    badge.classList.add('idle');
    ptxt.textContent = 'IDLE (プロセス停止中)';
  }

  const gpuBar = document.getElementById('gpuBar');
  if (gpu) {
    gpuBar.innerHTML = `
      <span class="gpu-chip"><b>${gpu.name.replace('NVIDIA GeForce ', '')}</b></span>
      <span class="gpu-chip"><span>GPU</span> <b>${gpu.gpu_util}%</b></span>
      <span class="gpu-chip"><span>Power</span> <b>${gpu.power_w.toFixed(1)}W</b>/${gpu.power_limit_w.toFixed(0)}W</span>
      <span class="gpu-chip"><span>VRAM</span> <b>${gpu.vram_used_mib}</b>/${gpu.vram_total_mib} MiB</span>
      <span class="gpu-chip"><span>Temp</span> <b>${gpu.temp_c}°C</b></span>
      <span class="gpu-chip"><span>Clock</span> <b>${gpu.clock_mhz} MHz</b></span>
    `;
  } else {
    gpuBar.textContent = 'GPU telemetry unavailable';
  }

  const runs = state.runs || [];
  const hasLongRun = runs.some(r => (r.rows || []).length > 3);
  runs.forEach(r => {
    if (!(r.name in enabledRuns)) {
      enabledRuns[r.name] = !hasLongRun || (r.rows || []).length > 3;
    }
  });
  if (!focusRunName && runs.length > 0) {
    const liveTier = (state.live && state.live.tier) || '';
    const match = runs.find(r => r.name.toLowerCase() === liveTier.toLowerCase());
    focusRunName = match ? match.name : runs[0].name;
  }

  // Run toggle pills
  const togglesEl = document.getElementById('runToggles');
  togglesEl.innerHTML = runs.map((r, i) => {
    const col = RUN_COLORS[i % RUN_COLORS.length];
    const on = enabledRuns[r.name] !== false;
    return `<div class="run-pill ${on ? '' : 'off'}" data-run="${r.name}">
      <span class="swatch" style="background:${col}"></span>
      <span>${r.name}</span>
      <span style="color:var(--muted);font-weight:400">(${r.rows.length})</span>
    </div>`;
  }).join('');
  togglesEl.querySelectorAll('.run-pill').forEach(el => {
    el.onclick = () => {
      const name = el.dataset.run;
      enabledRuns[name] = !enabledRuns[name];
      renderHeaderAndCards();
      renderCharts();
    };
  });

  // Focus select
  const sel = document.getElementById('focusRun');
  const prevVal = focusRunName;
  sel.innerHTML = runs.map(r => `<option value="${r.name}" ${r.name === prevVal ? 'selected' : ''}>${r.name}</option>`).join('');

  // Log file selector if >1
  const lsel = document.getElementById('logFileSelect');
  const lfiles = state.log_files || [];
  if (lfiles.length > 1) {
    lsel.style.display = '';
    const cur = (state.live && state.live.path) || '';
    lsel.innerHTML = lfiles.map(f => `<option value="${f}" ${f === cur ? 'selected' : ''}>${f.split('/').pop()}</option>`).join('');
  } else {
    lsel.style.display = 'none';
  }

  // Summary cards
  const liveTier = (state.live && state.live.tier) || '';
  const liveSteps = (state.live && state.live.steps) || [];
  const lastLive = liveSteps.length ? liveSteps[liveSteps.length - 1] : null;
  const liveSamples = (state.live && state.live.samples) || [];
  const lastSample = liveSamples.length ? liveSamples[liveSamples.length - 1] : null;

  document.getElementById('cards').innerHTML = runs.filter(r => enabledRuns[r.name] !== false).map((r) => {
    const idx = runs.findIndex(x => x.name === r.name);
    const col = RUN_COLORS[idx % RUN_COLORS.length];
    const rows = r.rows || [];
    if (!rows.length) return '';
    const last = rows[rows.length - 1];
    const bestVal = Math.min(...rows.map(x => x[5]));
    const isLiveRun = proc.running && (r.name.toLowerCase() === liveTier.toLowerCase() || (!liveTier && idx === 0));
    const curStep = (isLiveRun && lastLive && lastLive[0] > last[0]) ? lastLive[0] : last[0];
    const curMb = (isLiveRun && lastLive && lastLive[2] > last[2]) ? lastLive[2] : last[2];
    const curMin = (isLiveRun && lastLive && lastLive[1] > last[1] / 60.0) ? lastLive[1] : (last[1] / 60.0);
    const curKbs = (isLiveRun && lastLive) ? lastLive[3] : last[3];
    const streamTag = (isLiveRun && lastSample && lastSample.bps > 0)
      ? `Stream ${Math.round(lastSample.bps)} B/s (${lastSample.skip.toFixed(1)}% skip)`
      : `Chunk ${last[9].toFixed(2)} B/tok`;

    return `<div class="card">
      <div class="card-head">
        <span class="card-title"><span class="swatch" style="background:${col}"></span>${r.name} ${isLiveRun ? '<span class="badge-live">LIVE</span>' : ''}</span>
        <span style="font-size:12px;color:var(--muted);font-family:ui-monospace,monospace">step ${curStep.toLocaleString()} · ${curMin.toFixed(1)}m · ${curMb.toFixed(1)} MB</span>
      </div>
      <div class="metrics">
        <div class="metric"><label>Val BPB</label><strong>${last[5].toFixed(4)}</strong></div>
        <div class="metric"><label>Best BPB</label><strong style="color:var(--emerald)">${bestVal.toFixed(4)}</strong></div>
        <div class="metric"><label>Train EMA</label><strong>${(isLiveRun && lastLive ? lastLive[5] : last[4]).toFixed(4)}</strong></div>
        <div class="metric"><label>Speed</label><strong>${curKbs.toFixed(1)} KB/s</strong></div>
      </div>
      <div class="sub-domains">
        <span>EN <b>${last[6].toFixed(4)}</b> · JA <b>${last[7].toFixed(4)}</b> · Code <b style="color:var(--emerald)">${last[8].toFixed(4)}</b></span>
        <span>${streamTag}</span>
      </div>
    </div>`;
  }).join('');
}

function renderCharts() {
  if (!state) return;
  const runs = (state.runs || []).filter(r => enabledRuns[r.name] !== false);
  const allRuns = state.runs || [];

  // 1. Val BPB + Train EMA overlay across runs
  const valSeries = [];
  runs.forEach(r => {
    const idx = allRuns.findIndex(x => x.name === r.name);
    const col = RUN_COLORS[idx % RUN_COLORS.length];
    valSeries.push({
      name: `${r.name} Val`,
      color: col,
      width: 2.3,
      dots: true,
      markMin: true,
      pts: r.rows.map(row => ({ x: evalX(row), y: row[5], step: row[0] }))
    });
    valSeries.push({
      name: `${r.name} TrainEMA`,
      color: col,
      width: 1.4,
      alpha: 0.45,
      dashed: true,
      hideTip: false,
      pts: r.rows.map(row => ({ x: evalX(row), y: row[4], step: row[0] }))
    });
  });
  drawChart('cVal', valSeries, v => v.toFixed(3), 'pretrain_log.jsonl 待機中...');

  // 2. Domain breakdown for focused run
  const fRun = allRuns.find(r => r.name === focusRunName) || runs[0];
  document.getElementById('domainTitle').textContent = fRun
    ? `ドメイン別 Val BPB — ${fRun.name}`
    : 'ドメイン別 Val BPB';
  const domSeries = fRun ? [
    { name: 'EN', color: '#fbbf24', width: 2.0, dots: true, pts: fRun.rows.map(r => ({ x: evalX(r), y: r[6], step: r[0] })) },
    { name: 'JA', color: '#38bdf8', width: 2.0, dots: true, pts: fRun.rows.map(r => ({ x: evalX(r), y: r[7], step: r[0] })) },
    { name: 'Code', color: '#34d399', width: 2.2, dots: true, markMin: true, pts: fRun.rows.map(r => ({ x: evalX(r), y: r[8], step: r[0] })) },
    { name: 'Overall', color: '#e2e8f0', width: 1.5, dashed: true, alpha: 0.7, pts: fRun.rows.map(r => ({ x: evalX(r), y: r[5], step: r[0] })) },
  ] : [];
  drawChart('cDomain', domSeries, v => v.toFixed(3), 'ドメイン評価データなし');

  // 3. Fine-grained 15s live step curve
  const liveSteps = (state.live && state.live.steps) || [];
  const liveSeries = [];
  if (liveSteps.length > 0) {
    liveSeries.push({
      name: 'Raw Step BPB',
      color: '#38bdf8',
      width: 1.2,
      alpha: 0.35,
      pts: liveSteps.map(s => ({ x: liveX(s), y: s[4], step: s[0] }))
    });
    liveSeries.push({
      name: 'EMA Train BPB',
      color: '#38bdf8',
      width: 2.4,
      pts: liveSteps.map(s => ({ x: liveX(s), y: s[5], step: s[0] }))
    });
    const liveSamples = (state.live && state.live.samples) || [];
    if (liveSamples.length > 0 && xMode === 'time') {
      liveSeries.push({
        name: 'Session Val BPB',
        color: '#34d399',
        width: 2.2,
        dots: true,
        markMin: true,
        pts: liveSamples.map(ev => ({ x: ev.min, y: ev.val_bpb, step: ev.step }))
      });
    }
  }
  drawChart('cLiveStep', liveSeries, v => v.toFixed(3), 'ライブログ (/tmp/galois_*.log) 待機中...');

  // 4. Aux chart: KB/s or Chunk bytes or MoE Gates
  const auxSeries = [];
  if (auxMode === 'kbs') {
    runs.forEach(r => {
      const idx = allRuns.findIndex(x => x.name === r.name);
      const col = RUN_COLORS[idx % RUN_COLORS.length];
      auxSeries.push({
        name: `${r.name} Eval KB/s`,
        color: col,
        width: 1.8,
        dots: true,
        pts: r.rows.filter(row => row[3] > 0 && row[3] < 200).map(row => ({ x: evalX(row), y: row[3], step: row[0] }))
      });
    });
    if (liveSteps.length > 0) {
      auxSeries.push({
        name: 'Live Session KB/s',
        color: '#fbbf24',
        width: 2.3,
        pts: liveSteps.map(s => ({ x: liveX(s), y: s[3], step: s[0] }))
      });
    }
    drawChart('cAux', auxSeries, v => v.toFixed(1), 'スループットデータなし');
  } else if (auxMode === 'chunk') {
    if (liveSteps.length > 0) {
      auxSeries.push({
        name: 'Stage-1 c1 (B/tok)',
        color: '#38bdf8',
        width: 2.0,
        pts: liveSteps.filter(s => s[8] > 0).map(s => ({ x: liveX(s), y: s[8], step: s[0] }))
      });
      if (liveSteps.some(s => s[9] > 0)) {
        auxSeries.push({
          name: 'Stage-2 c2 (B/tok)',
          color: '#a78bfa',
          width: 2.2,
          pts: liveSteps.filter(s => s[9] > 0).map(s => ({ x: liveX(s), y: s[9], step: s[0] }))
        });
      }
    } else if (fRun) {
      auxSeries.push({
        name: `${fRun.name} c1 (B/tok)`,
        color: '#38bdf8',
        width: 2.0,
        dots: true,
        pts: fRun.rows.map(r => ({ x: evalX(r), y: r[9], step: r[0] }))
      });
    }
    drawChart('cAux', auxSeries, v => v.toFixed(2), 'チャンク長データなし');
  } else {
    if (fRun) {
      const gNames = ['KV Gate 0', 'KV Gate 1', 'TPR Gate 0', 'TPR Gate 1'];
      const gCols = ['#38bdf8', '#818cf8', '#34d399', '#fbbf24'];
      for (let g = 0; g < 4; g++) {
        auxSeries.push({
          name: gNames[g],
          color: gCols[g],
          width: 1.9,
          pts: fRun.rows.map(r => ({ x: evalX(r), y: (r[10][g] || 0) * 100.0, step: r[0] }))
        });
      }
    }
    drawChart('cAux', auxSeries, v => v.toFixed(0) + '%', 'MoE Gateデータなし');
  }
}

function escapeHtml(s) {
  return s.replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;');
}

function renderLogs() {
  if (!state || !state.live) return;
  document.getElementById('logPathLabel').textContent = state.live.path ? `(${state.live.path})` : '';
  const lines = state.live.lines || [];
  const q = document.getElementById('logSearch').value.trim().toLowerCase();
  const box = document.getElementById('logBox');

  const filtered = lines.filter(ln => {
    const t = ln.trim();
    if (logFilter === 'eval' && !(t.starts_with('>>> [EVAL') || t.starts_with('Sample:'))) return false;
    if (logFilter === 'step' && !t.starts_with('[step ')) return false;
    if (q && !ln.toLowerCase().includes(q)) return false;
    return true;
  });

  box.innerHTML = filtered.map(ln => {
    const t = ln.trim();
    let cls = 'ln-dim';
    if (t.includes('*BEST*')) cls = 'ln-best';
    else if (t.starts_with('>>> [EVAL')) cls = 'ln-eval';
    else if (t.starts_with('Sample:')) cls = 'ln-sample';
    else if (t.starts_with('[step ')) cls = 'ln-step';
    return `<div class="${cls}">${escapeHtml(ln)}</div>`;
  }).join('');

  if (document.getElementById('autoScroll').checked) {
    box.scrollTop = box.scrollHeight;
  }

  // Samples panel (newest first)
  const samples = (state.live.samples || []).slice().reverse();
  document.getElementById('sampleCount').textContent = `${samples.length} evals`;
  const sbox = document.getElementById('samplesBox');
  if (!samples.length) {
    sbox.innerHTML = '<div style="color:var(--dim);font-size:12px;padding:10px">次の2分EVALで生成サンプルが表示されます...</div>';
  } else {
    sbox.innerHTML = samples.map(ev => `
      <div class="sample-card">
        <div class="sample-meta">
          <span><b style="color:${ev.best ? 'var(--amber)' : 'var(--emerald)'}">step ${ev.step}</b> ${ev.best ? '★BEST' : ''} · Val <b>${ev.val_bpb.toFixed(4)}</b> (Code ${ev.code.toFixed(4)})</span>
          <span>${ev.bps.toFixed(0)} B/s (${ev.skip.toFixed(1)}% skip)</span>
        </div>
        <div class="sample-text">${escapeHtml(ev.text)}</div>
      </div>
    `).join('');
  }
}

function renderAll() {
  renderHeaderAndCards();
  renderCharts();
  renderLogs();
}

async function pollOnce() {
  if (window.__INITIAL_STATE__ && location.protocol === 'file:') {
    renderAll();
    return;
  }
  try {
    const qs = selectedLogFile ? ('?log=' + encodeURIComponent(selectedLogFile)) : '';
    const res = await fetch('/api/state' + qs, { cache: 'no-store' });
    state = await res.json();
    renderAll();
  } catch (e) {
    document.getElementById('procBadge').classList.add('idle');
    document.getElementById('procText').textContent = 'Server Disconnected';
  }
}

window.addEventListener('resize', () => renderCharts());
pollOnce();
setInterval(() => { if (!paused) pollOnce(); }, 2000);
</script>
</body>
</html>
"##;
