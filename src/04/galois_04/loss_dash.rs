//! Zero-dependency (`std`-only, `#![forbid(unsafe_code)]`) Live Loss Curve & WSD Telemetry Web Server
//! for `Galois-04` (`checkpoints_galois_04/runs/<preset>/<run_id>/metrics.jsonl`).
//!
//! Compile standalone: `rustc -O --edition=2021 src/04/galois_04/loss_dash.rs -o /tmp/g04_loss_dash`
//! Run: `/tmp/g04_loss_dash --addr 127.0.0.1:8788 --root checkpoints_galois_04/runs`

#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::time::{Duration, UNIX_EPOCH};

#[derive(Clone, Debug)]
struct RunEntry {
    id: String,
    mtime_secs: u64,
    line_count: usize,
    has_best: bool,
    has_latest: bool,
    latest_size_mb: f64,
}

fn is_safe_run_id(s: &str) -> bool {
    if s.is_empty() || s.contains("..") || s.starts_with('/') || s.ends_with('/') {
        return false;
    }
    let parts: Vec<&str> = s.split('/').collect();
    if parts.len() != 2 {
        return false;
    }
    parts.iter().all(|p| {
        !p.is_empty()
            && p.chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_' || c == '.')
    })
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 4);
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn discover_runs(runs_root: &Path) -> Vec<RunEntry> {
    let mut out = Vec::new();
    let Ok(presets) = fs::read_dir(runs_root) else {
        return out;
    };
    for p_ent in presets.flatten() {
        let p_path = p_ent.path();
        if !p_path.is_dir() {
            continue;
        }
        let Some(preset_name) = p_path.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        let Ok(runs) = fs::read_dir(&p_path) else {
            continue;
        };
        for r_ent in runs.flatten() {
            let r_path = r_ent.path();
            if !r_path.is_dir() {
                continue;
            }
            let Some(run_name) = r_path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let metrics_file = r_path.join("metrics.jsonl");
            if !metrics_file.is_file() {
                continue;
            }
            let id = format!("{preset_name}/{run_name}");
            if !is_safe_run_id(&id) {
                continue;
            }
            let mtime_secs = fs::metadata(&metrics_file)
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map(|d| d.as_secs())
                .unwrap_or(0);
            let line_count = fs::read_to_string(&metrics_file)
                .map(|txt| txt.lines().filter(|l| !l.trim().is_empty()).count())
                .unwrap_or(0);
            let has_best = r_path.join("best.g04.ckpt").is_file();
            let latest_path = r_path.join("latest.g04.ckpt");
            let has_latest = latest_path.is_file();
            let latest_size_mb = fs::metadata(&latest_path)
                .map(|m| m.len() as f64 / (1024.0 * 1024.0))
                .unwrap_or(0.0);
            out.push(RunEntry {
                id,
                mtime_secs,
                line_count,
                has_best,
                has_latest,
                latest_size_mb,
            });
        }
    }
    out.sort_by(|a, b| {
        b.mtime_secs
            .cmp(&a.mtime_secs)
            .then_with(|| a.id.cmp(&b.id))
    });
    out
}

fn build_runs_json(runs_root: &Path) -> String {
    let runs = discover_runs(runs_root);
    let mut buf = String::from("{\"runs\":[");
    for (i, r) in runs.iter().enumerate() {
        if i > 0 {
            buf.push(',');
        }
        buf.push_str(&format!(
            "{{\"id\":\"{}\",\"mtime\":{},\"records\":{},\"has_best\":{},\"has_latest\":{},\"ckpt_mb\":{:.1}}}",
            json_escape(&r.id),
            r.mtime_secs,
            r.line_count,
            r.has_best,
            r.has_latest,
            r.latest_size_mb
        ));
    }
    buf.push_str("]}");
    buf
}

fn build_metrics_json(runs_root: &Path, requested_run: Option<&str>) -> (u16, String) {
    let runs = discover_runs(runs_root);
    let target_id = match requested_run.filter(|s| !s.is_empty()) {
        Some(id) => {
            if !is_safe_run_id(id) {
                return (400, "{\"error\":\"invalid run id\"}".to_string());
            }
            id.to_string()
        }
        None => match runs.first() {
            Some(first) => first.id.clone(),
            None => return (200, "{\"run\":null,\"rows\":[]}".to_string()),
        },
    };

    let run_dir = runs_root.join(&target_id);
    let metrics_path = run_dir.join("metrics.jsonl");
    let Ok(raw) = fs::read_to_string(&metrics_path) else {
        return (404, "{\"error\":\"metrics.jsonl not found\"}".to_string());
    };
    let mtime = fs::metadata(&metrics_path)
        .ok()
        .and_then(|m| m.modified().ok())
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map(|d| d.as_secs())
        .unwrap_or(0);

    let mut ckpts = Vec::new();
    if let Ok(rd) = fs::read_dir(&run_dir) {
        for ent in rd.flatten() {
            if let Some(name) = ent.file_name().to_str() {
                if name.ends_with(".g04.ckpt") {
                    ckpts.push(name.to_string());
                }
            }
        }
    }
    ckpts.sort();

    let mut body = format!(
        "{{\"run\":\"{}\",\"mtime\":{},\"ckpts\":[",
        json_escape(&target_id),
        mtime
    );
    for (i, c) in ckpts.iter().enumerate() {
        if i > 0 {
            body.push(',');
        }
        body.push('"');
        body.push_str(&json_escape(c));
        body.push('"');
    }
    body.push_str("],\"rows\":[");

    let mut first = true;
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with('{') && trimmed.ends_with('}') {
            if !first {
                body.push(',');
            }
            body.push_str(trimmed);
            first = false;
        }
    }
    body.push_str("]}");
    (200, body)
}

fn hex_val(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let (Some(hi), Some(lo)) = (hex_val(bytes[i + 1]), hex_val(bytes[i + 2])) {
                out.push((hi << 4) | lo);
                i += 3;
                continue;
            }
        } else if bytes[i] == b'+' {
            out.push(b' ');
            i += 1;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn parse_query_param(query: &str, key: &str) -> Option<String> {
    for pair in query.split('&') {
        if let Some((k, v)) = pair.split_once('=') {
            if k == key {
                return Some(percent_decode(v));
            }
        }
    }
    None
}

fn write_http_response(stream: &mut TcpStream, status: u16, content_type: &str, body: &[u8]) {
    let reason = match status {
        200 => "OK",
        400 => "Bad Request",
        404 => "Not Found",
        _ => "Error",
    };
    let header = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.write_all(body);
    let _ = stream.flush();
}

fn handle_client(mut stream: TcpStream, runs_root: &Path) {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(3)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(5)));
    let mut buf = [0u8; 4096];
    let Ok(n) = stream.read(&mut buf) else {
        return;
    };
    if n == 0 {
        return;
    }
    let req = String::from_utf8_lossy(&buf[..n]);
    let Some(first_line) = req.lines().next() else {
        return;
    };
    let mut parts = first_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    if method != "GET" {
        write_http_response(&mut stream, 400, "text/plain; charset=utf-8", b"GET only");
        return;
    }

    let (path, query) = target.split_once('?').unwrap_or((target, ""));
    match path {
        "/" | "/loss" | "/index.html" => {
            write_http_response(
                &mut stream,
                200,
                "text/html; charset=utf-8",
                INDEX_HTML.as_bytes(),
            );
        }
        "/api/runs" => {
            let json = build_runs_json(runs_root);
            write_http_response(
                &mut stream,
                200,
                "application/json; charset=utf-8",
                json.as_bytes(),
            );
        }
        "/api/metrics" => {
            let run_q = parse_query_param(query, "run");
            let (code, json) = build_metrics_json(runs_root, run_q.as_deref());
            write_http_response(
                &mut stream,
                code,
                "application/json; charset=utf-8",
                json.as_bytes(),
            );
        }
        _ => {
            write_http_response(&mut stream, 404, "text/plain; charset=utf-8", b"Not Found");
        }
    }
}

fn main() {
    let mut addr = "127.0.0.1:8788".to_string();
    let mut runs_root = PathBuf::from("checkpoints_galois_04/runs");
    let args: Vec<String> = env::args().collect();
    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--addr" if i + 1 < args.len() => {
                addr = args[i + 1].clone();
                i += 2;
            }
            "--root" if i + 1 < args.len() => {
                runs_root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let listener = TcpListener::bind(&addr).unwrap_or_else(|e| {
        eprintln!("[g04-loss-dash] failed to bind {addr}: {e}");
        std::process::exit(1);
    });
    println!(
        "[g04-loss-dash] serving Galois-04 Live Loss Dashboard on http://{addr} (root={})",
        runs_root.display()
    );
    for incoming in listener.incoming().flatten() {
        handle_client(incoming, &runs_root);
    }
}

const INDEX_HTML: &str = r##"<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Galois-04 Live Loss & WSD Telemetry</title>
<style>
  :root {
    --bg: #090d16;
    --panel: #101726;
    --panel-2: #151e31;
    --border: #23304a;
    --text: #e6edf7;
    --muted: #8b9bb7;
    --cyan: #38bdf8;
    --cyan-dim: rgba(56, 189, 248, 0.24);
    --amber: #fbbf24;
    --green: #34d399;
    --purple: #a78bfa;
    --rose: #fb7185;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;
    line-height: 1.45;
  }
  .mono { font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace; }
  header {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px;
    padding: 12px 20px;
    background: rgba(16, 23, 38, 0.92);
    border-bottom: 1px solid var(--border);
    position: sticky;
    top: 0;
    z-index: 20;
    backdrop-filter: blur(8px);
  }
  .brand {
    display: flex;
    align-items: center;
    gap: 10px;
    font-weight: 700;
    font-size: 15px;
  }
  .live-dot {
    width: 9px;
    height: 9px;
    border-radius: 50%;
    background: var(--green);
    box-shadow: 0 0 10px var(--green);
    animation: pulse 1.8s infinite;
  }
  .live-dot.paused { background: var(--amber); box-shadow: none; animation: none; }
  @keyframes pulse {
    0%, 100% { opacity: 1; transform: scale(1); }
    50% { opacity: 0.45; transform: scale(0.88); }
  }
  .toolbar {
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 8px;
  }
  select, button, a.nav-btn {
    background: var(--panel-2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 6px 10px;
    font-size: 12.5px;
    cursor: pointer;
    text-decoration: none;
  }
  button:hover, a.nav-btn:hover, select:hover { border-color: var(--cyan); }
  button.active { background: rgba(56, 189, 248, 0.16); border-color: var(--cyan); color: var(--cyan); }
  main { max-width: 1440px; margin: 0 auto; padding: 16px 20px 36px; }
  .kpi-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
    gap: 12px;
    margin-bottom: 14px;
  }
  .card {
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 13px 15px;
  }
  .kpi-label { font-size: 11.5px; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }
  .kpi-val { font-size: 23px; font-weight: 700; margin: 4px 0 3px; letter-spacing: -0.02em; }
  .kpi-sub { font-size: 11.5px; color: var(--muted); }
  .badge {
    display: inline-block;
    padding: 1px 7px;
    border-radius: 999px;
    font-size: 10.5px;
    font-weight: 700;
    letter-spacing: 0.03em;
  }
  .b-warmup { background: rgba(251, 191, 36, 0.16); color: var(--amber); border: 1px solid rgba(251, 191, 36, 0.4); }
  .b-stable { background: rgba(56, 189, 248, 0.16); color: var(--cyan); border: 1px solid rgba(56, 189, 248, 0.4); }
  .b-cool   { background: rgba(52, 211, 153, 0.16); color: var(--green); border: 1px solid rgba(52, 211, 153, 0.4); }
  .prog-track {
    height: 6px;
    background: #0b101b;
    border-radius: 999px;
    overflow: hidden;
    margin-top: 7px;
    position: relative;
  }
  .prog-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--cyan), var(--green));
    border-radius: 999px;
    transition: width 0.3s ease;
  }
  .chart-header {
    display: flex;
    flex-wrap: wrap;
    justify-content: space-between;
    align-items: center;
    gap: 10px;
    margin-bottom: 10px;
  }
  .chart-title { font-size: 13.5px; font-weight: 600; display: flex; align-items: center; gap: 14px; }
  .legend { display: flex; gap: 14px; font-size: 12px; color: var(--muted); font-weight: 400; }
  .leg-item { display: flex; align-items: center; gap: 5px; }
  .swatch { width: 11px; height: 3px; border-radius: 2px; display: inline-block; }
  .swatch.diamond { width: 8px; height: 8px; transform: rotate(45deg); border-radius: 1px; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: 12px; color: var(--muted); }
  .canvas-wrap { position: relative; width: 100%; }
  canvas { width: 100%; display: block; border-radius: 6px; background: #0b101c; }
  #mainChart { height: 370px; }
  .sub-grid {
    display: grid;
    grid-template-columns: repeat(auto-fit, minmax(420px, 1fr));
    gap: 12px;
    margin-top: 12px;
  }
  .sub-canvas { height: 210px; }
  .tooltip {
    position: fixed;
    pointer-events: none;
    background: rgba(9, 13, 22, 0.95);
    border: 1px solid var(--cyan);
    border-radius: 8px;
    padding: 9px 11px;
    font-size: 12px;
    z-index: 50;
    display: none;
    box-shadow: 0 8px 24px rgba(0, 0, 0, 0.55);
  }
  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th, td { padding: 6px 9px; text-align: right; border-bottom: 1px solid rgba(35, 48, 74, 0.65); }
  th:first-child, td:first-child { text-align: left; }
  th { color: var(--muted); font-weight: 600; font-size: 11px; }
  tr.eval-row td { color: var(--amber); font-weight: 600; background: rgba(251, 191, 36, 0.05); }
</style>
</head>
<body>
<header>
  <div class="brand">
    <span id="liveDot" class="live-dot"></span>
    <span>Galois-04 Live Loss &amp; WSD Telemetry</span>
    <span id="runTag" class="mono" style="font-size:12px;color:var(--cyan);"></span>
  </div>
  <div class="toolbar">
    <label style="font-size:12px;color:var(--muted);">Run:</label>
    <select id="runSelect" class="mono"></select>
    <button id="pauseBtn">自動更新: ON (3s)</button>
    <a class="nav-btn mono" href="http://localhost:8787/gpu" target="_blank" rel="noopener">GPU Queue (:8787/gpu)</a>
    <a class="nav-btn mono" href="http://localhost:8787/anatomy" target="_blank" rel="noopener">Anatomy (:8787/anatomy)</a>
  </div>
</header>

<main>
  <section class="kpi-grid">
    <div class="card">
      <div class="kpi-label"><span>進捗 Step / WSD Phase</span><span id="phaseBadge" class="badge b-warmup">WARMUP</span></div>
      <div id="kpiStep" class="kpi-val mono">--</div>
      <div id="kpiBytes" class="kpi-sub mono">--</div>
      <div class="prog-track"><div id="progFill" class="prog-fill" style="width:0%"></div></div>
    </div>
    <div class="card">
      <div class="kpi-label"><span>Train Loss (bits/byte)</span><span class="mono">EMA / Raw</span></div>
      <div id="kpiTrain" class="kpi-val mono" style="color:var(--cyan)">--</div>
      <div id="kpiTrainSub" class="kpi-sub mono">--</div>
    </div>
    <div class="card">
      <div class="kpi-label"><span>Heldout Val Loss (bpb)</span><span class="mono">eval_lock 7.63 MiB</span></div>
      <div id="kpiVal" class="kpi-val mono" style="color:var(--amber)">--</div>
      <div id="kpiValSub" class="kpi-sub mono">--</div>
    </div>
    <div class="card">
      <div class="kpi-label"><span>実測速度 (Throughput)</span><span class="mono">Rolling / Avg</span></div>
      <div id="kpiSpeed" class="kpi-val mono" style="color:var(--green)">--</div>
      <div id="kpiSpeedSub" class="kpi-sub mono">--</div>
    </div>
    <div class="card">
      <div class="kpi-label"><span>残り時間 ETA (実測ベース)</span><span class="mono">MoE / Chinchilla</span></div>
      <div id="kpiEta" class="kpi-val mono">--</div>
      <div id="kpiEtaSub" class="kpi-sub mono">--</div>
    </div>
    <div class="card">
      <div class="kpi-label"><span>ARL 反復深度 / LR / |g|</span><span class="mono">R &ge; 2.00</span></div>
      <div id="kpiArl" class="kpi-val mono" style="color:var(--purple)">--</div>
      <div id="kpiLrSub" class="kpi-sub mono">--</div>
    </div>
  </section>

  <section class="card">
    <div class="chart-header">
      <div class="chart-title">
        <span>Loss Curve (`train_bpb` &amp; `heldout val_bpb`)</span>
        <div class="legend">
          <span class="leg-item"><span class="swatch" style="background:var(--cyan)"></span>Train EMA</span>
          <span class="leg-item"><span class="swatch" style="background:var(--cyan-dim)"></span>Train Raw</span>
          <span class="leg-item"><span class="swatch diamond" style="background:var(--amber)"></span>Heldout Val (`val_bpb`)</span>
        </div>
      </div>
      <div class="controls">
        <span>X軸:</span>
        <button data-x="step" class="xbtn active">Step</button>
        <button data-x="mb" class="xbtn">Data (MiB)</button>
        <button data-x="min" class="xbtn">Time (min)</button>
        <span style="margin-left:8px;">Y軸:</span>
        <button id="zoomBtn">Focus (&lt;5.5 bpb)</button>
        <label style="margin-left:8px;">EMA平滑: <input id="emaRange" type="range" min="0" max="90" value="65" style="vertical-align:middle;width:80px;"></label>
      </div>
    </div>
    <div class="canvas-wrap">
      <canvas id="mainChart"></canvas>
    </div>
  </section>

  <section class="sub-grid">
    <div class="card">
      <div class="chart-header">
        <div class="chart-title">
          <span>ARL Recurrent Depth &amp; Speed (`KB/s`)</span>
          <div class="legend">
            <span class="leg-item"><span class="swatch" style="background:var(--purple)"></span>ARL Depth (R&ge;2)</span>
            <span class="leg-item"><span class="swatch" style="background:var(--green)"></span>Speed (KB/s)</span>
          </div>
        </div>
      </div>
      <canvas id="arlChart" class="sub-canvas"></canvas>
    </div>

    <div class="card">
      <div class="chart-header">
        <div class="chart-title">
          <span>WSD Learning Rate &amp; Gradient Norm `|g|`</span>
          <div class="legend">
            <span class="leg-item"><span class="swatch" style="background:var(--amber)"></span>LR Muon (1e-3)</span>
            <span class="leg-item"><span class="swatch" style="background:var(--rose)"></span>Grad Norm |g|</span>
          </div>
        </div>
      </div>
      <canvas id="lrChart" class="sub-canvas"></canvas>
    </div>
  </section>

  <section class="sub-grid" style="margin-top:12px;">
    <div class="card">
      <div class="chart-header"><div class="chart-title">Heldout Evaluation History (`eval_every = 250`)</div></div>
      <div style="max-height:220px;overflow:auto;">
        <table class="mono">
          <thead><tr><th>Step</th><th>Data Seen</th><th>Train bpb</th><th>Heldout Val bpb</th><th>ARL</th><th>LR</th></tr></thead>
          <tbody id="evalTableBody"></tbody>
        </table>
      </div>
    </div>
    <div class="card">
      <div class="chart-header"><div class="chart-title">Latest Logged Steps &amp; Checkpoints</div><span id="ckptInfo" class="mono" style="font-size:11.5px;color:var(--muted)"></span></div>
      <div style="max-height:220px;overflow:auto;">
        <table class="mono">
          <thead><tr><th>Step</th><th>MiB</th><th>Train bpb</th><th>KB/s</th><th>ARL</th><th>|g|</th></tr></thead>
          <tbody id="recentTableBody"></tbody>
        </table>
      </div>
    </div>
  </section>
</main>

<div id="tooltip" class="tooltip mono"></div>

<script>
const TOTAL_STEPS = 131072;
const WARMUP_STEPS = 1000;
const DECAY_START = 131072 - 19660;
const CHINCHILLA_BYTES = 8.0 * 1024 * 1024 * 1024;
const MOE_LINE_BYTES = (8.0 / 1.4) * 1024 * 1024 * 1024;

let state = {
  currentRun: null,
  paused: false,
  xMode: 'step',
  focusY: false,
  emaWeight: 0.65,
  rows: [],
  ckpts: [],
  hoverIdx: -1,
};

const runSelect = document.getElementById('runSelect');
const pauseBtn = document.getElementById('pauseBtn');
const zoomBtn = document.getElementById('zoomBtn');
const emaRange = document.getElementById('emaRange');
const tooltip = document.getElementById('tooltip');

function fmtDur(sec) {
  if (!isFinite(sec) || sec <= 0) return '--';
  const h = sec / 3600;
  if (h >= 24) return (h / 24).toFixed(1) + '日 (' + h.toFixed(0) + 'h)';
  if (h >= 1) return h.toFixed(1) + '時間';
  return Math.round(sec / 60) + '分';
}

async function fetchRuns() {
  const res = await fetch('/api/runs');
  const data = await res.json();
  const prev = state.currentRun;
  runSelect.innerHTML = '';
  for (const r of data.runs) {
    const opt = document.createElement('option');
    opt.value = r.id;
    opt.textContent = `${r.id} (${r.records} pts)`;
    runSelect.appendChild(opt);
  }
  if (prev && data.runs.some(r => r.id === prev)) {
    state.currentRun = prev;
  } else if (data.runs.length > 0) {
    const causal = data.runs.find(r => r.id.includes('causal'));
    state.currentRun = causal ? causal.id : data.runs[0].id;
  }
  if (state.currentRun) runSelect.value = state.currentRun;
}

async function fetchMetrics() {
  if (!state.currentRun) await fetchRuns();
  if (!state.currentRun) return;
  const res = await fetch('/api/metrics?run=' + encodeURIComponent(state.currentRun));
  if (!res.ok) return;
  const data = await res.json();
  state.ckpts = data.ckpts || [];
  const raw = data.rows || [];
  if (raw.length === 0) { state.rows = []; renderAll(); return; }

  const t0 = raw[0].ts;
  let ema = raw[0].train_bpb;
  const a = state.emaWeight;
  const enriched = [];
  for (let i = 0; i < raw.length; i++) {
    const r = raw[i];
    ema = (i === 0) ? r.train_bpb : (a * ema + (1 - a) * r.train_bpb);
    let kbs = null;
    if (i > 0) {
      const dt = r.ts - raw[i - 1].ts;
      const db = r.bytes_seen - raw[i - 1].bytes_seen;
      if (dt > 0 && db > 0) kbs = (db / 1024.0) / dt;
    }
    enriched.push({
      ...r,
      ema_bpb: ema,
      elapsed_min: Math.max(0, (r.ts - t0) / 60.0),
      mib_seen: r.bytes_seen / (1024.0 * 1024.0),
      kbs,
    });
  }
  state.rows = enriched;
  renderAll();
}

function recomputeEma() {
  let ema = 0;
  const a = state.emaWeight;
  for (let i = 0; i < state.rows.length; i++) {
    const v = state.rows[i].train_bpb;
    ema = (i === 0) ? v : (a * ema + (1 - a) * v);
    state.rows[i].ema_bpb = ema;
  }
}

function xVal(r) {
  if (state.xMode === 'mb') return r.mib_seen;
  if (state.xMode === 'min') return r.elapsed_min;
  return r.step;
}

function xLabel(v) {
  if (state.xMode === 'mb') return v >= 1024 ? (v / 1024).toFixed(2) + ' GiB' : v.toFixed(0) + ' MiB';
  if (state.xMode === 'min') return v >= 120 ? (v / 60).toFixed(1) + 'h' : v.toFixed(0) + 'm';
  return 'step ' + Math.round(v);
}

function setupCanvas(canvas) {
  const dpr = window.devicePixelRatio || 1;
  const rect = canvas.getBoundingClientRect();
  const w = Math.max(300, Math.floor(rect.width));
  const h = Math.max(160, Math.floor(rect.height));
  if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
    canvas.width = w * dpr;
    canvas.height = h * dpr;
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  return { ctx, w, h };
}

function drawMainChart() {
  const canvas = document.getElementById('mainChart');
  const { ctx, w, h } = setupCanvas(canvas);
  const rows = state.rows;
  if (rows.length === 0) return;

  const pad = { l: 52, r: 22, t: 18, b: 30 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;

  const xs = rows.map(xVal);
  const xMin = xs[0];
  const xMax = Math.max(xMin + 1e-6, xs[xs.length - 1]);

  let yVals = [];
  for (const r of rows) {
    if (!state.focusY || r.train_bpb <= 5.6) yVals.push(r.train_bpb);
    if (!state.focusY || r.ema_bpb <= 5.6) yVals.push(r.ema_bpb);
    if (r.val_bpb !== null && (!state.focusY || r.val_bpb <= 5.6)) yVals.push(r.val_bpb);
  }
  if (yVals.length === 0) yVals = rows.map(r => r.train_bpb);
  let yMin = Math.max(0, Math.min(...yVals) - 0.22);
  let yMax = Math.max(...yVals) + 0.25;
  if (state.focusY) yMax = Math.min(Math.max(yMax, yMin + 0.8), 5.6);

  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * pw;
  const sy = y => pad.t + (1 - (y - yMin) / Math.max(1e-6, yMax - yMin)) * ph;

  // Grid
  ctx.strokeStyle = 'rgba(35, 48, 74, 0.7)';
  ctx.lineWidth = 1;
  ctx.font = '11px ui-monospace, monospace';
  ctx.fillStyle = '#8b9bb7';
  const yTicks = 6;
  for (let i = 0; i <= yTicks; i++) {
    const v = yMin + (yMax - yMin) * (i / yTicks);
    const py = sy(v);
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
    ctx.textAlign = 'right';
    ctx.fillText(v.toFixed(2), pad.l - 7, py + 4);
  }
  const xTicks = Math.min(7, rows.length);
  for (let i = 0; i <= xTicks; i++) {
    const v = xMin + (xMax - xMin) * (i / Math.max(1, xTicks));
    const px = sx(v);
    ctx.beginPath(); ctx.moveTo(px, pad.t); ctx.lineTo(px, h - pad.b); ctx.stroke();
    ctx.textAlign = i === xTicks ? 'right' : (i === 0 ? 'left' : 'center');
    ctx.fillText(xLabel(v), px, h - 9);
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.l, pad.t, pw, ph);
  ctx.clip();

  // Raw train_bpb
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.27)';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  rows.forEach((r, i) => {
    const px = sx(xs[i]), py = sy(r.train_bpb);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  // EMA train_bpb
  ctx.strokeStyle = '#38bdf8';
  ctx.lineWidth = 2.3;
  ctx.beginPath();
  rows.forEach((r, i) => {
    const px = sx(xs[i]), py = sy(r.ema_bpb);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();

  // Heldout val_bpb line + diamonds
  const valPts = rows.map((r, i) => ({ r, x: xs[i] })).filter(o => o.r.val_bpb !== null);
  if (valPts.length > 0) {
    ctx.strokeStyle = '#fbbf24';
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    valPts.forEach((o, idx) => {
      const px = sx(o.x), py = sy(o.r.val_bpb);
      if (idx === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
    });
    ctx.stroke();

    for (const o of valPts) {
      const px = sx(o.x), py = sy(o.r.val_bpb);
      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(Math.PI / 4);
      ctx.fillStyle = '#fbbf24';
      ctx.fillRect(-4.5, -4.5, 9, 9);
      ctx.strokeStyle = '#090d16';
      ctx.lineWidth = 1.5;
      ctx.strokeRect(-4.5, -4.5, 9, 9);
      ctx.restore();
    }
  }

  // Hover crosshair
  if (state.hoverIdx >= 0 && state.hoverIdx < rows.length) {
    const hr = rows[state.hoverIdx];
    const hx = sx(xs[state.hoverIdx]);
    const hy = sy(hr.ema_bpb);
    ctx.strokeStyle = 'rgba(230, 237, 247, 0.45)';
    ctx.setLineDash([4, 4]);
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(hx, pad.t); ctx.lineTo(hx, h - pad.b); ctx.stroke();
    ctx.setLineDash([]);
    ctx.fillStyle = '#38bdf8';
    ctx.beginPath(); ctx.arc(hx, hy, 4.5, 0, Math.PI * 2); ctx.fill();
  }
  ctx.restore();

  canvas._chartGeom = { pad, pw, ph, xs, xMin, xMax };
}

function drawDualChart(canvasId, leftFn, rightFn, leftColor, rightColor, leftMinFloor) {
  const canvas = document.getElementById(canvasId);
  const { ctx, w, h } = setupCanvas(canvas);
  const rows = state.rows;
  if (rows.length === 0) return;

  const pad = { l: 44, r: 46, t: 14, b: 26 };
  const pw = w - pad.l - pad.r;
  const ph = h - pad.t - pad.b;
  const xs = rows.map(xVal);
  const xMin = xs[0], xMax = Math.max(xMin + 1e-6, xs[xs.length - 1]);
  const sx = x => pad.l + ((x - xMin) / (xMax - xMin)) * pw;

  const lVals = rows.map(leftFn).filter(v => v !== null && isFinite(v));
  const rVals = rows.map(rightFn).filter(v => v !== null && isFinite(v));
  const lMin = leftMinFloor !== null ? Math.min(leftMinFloor, ...lVals) : Math.min(...lVals) * 0.92;
  const lMax = Math.max(lMin + 1e-5, Math.max(...lVals) * 1.05);
  const rMin = 0;
  const rMax = Math.max(1e-5, (rVals.length ? Math.max(...rVals) : 1) * 1.12);

  const syL = y => pad.t + (1 - (y - lMin) / (lMax - lMin)) * ph;
  const syR = y => pad.t + (1 - (y - rMin) / (rMax - rMin)) * ph;

  ctx.strokeStyle = 'rgba(35, 48, 74, 0.65)';
  ctx.font = '10.5px ui-monospace, monospace';
  for (let i = 0; i <= 4; i++) {
    const frac = i / 4;
    const py = pad.t + (1 - frac) * ph;
    ctx.beginPath(); ctx.moveTo(pad.l, py); ctx.lineTo(w - pad.r, py); ctx.stroke();
    ctx.fillStyle = leftColor;
    ctx.textAlign = 'right';
    ctx.fillText((lMin + (lMax - lMin) * frac).toFixed(2), pad.l - 5, py + 3);
    ctx.fillStyle = rightColor;
    ctx.textAlign = 'left';
    ctx.fillText((rMin + (rMax - rMin) * frac).toFixed(1), w - pad.r + 5, py + 3);
  }

  // Right series
  ctx.strokeStyle = rightColor;
  ctx.lineWidth = 1.6;
  ctx.beginPath();
  let startedR = false;
  rows.forEach((r, i) => {
    const rv = rightFn(r);
    if (rv === null || !isFinite(rv)) return;
    const px = sx(xs[i]), py = syR(rv);
    if (!startedR) { ctx.moveTo(px, py); startedR = true; } else ctx.lineTo(px, py);
  });
  ctx.stroke();

  // Left series
  ctx.strokeStyle = leftColor;
  ctx.lineWidth = 2.0;
  ctx.beginPath();
  rows.forEach((r, i) => {
    const lv = leftFn(r);
    const px = sx(xs[i]), py = syL(lv);
    if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
  });
  ctx.stroke();
}

function renderKpisAndTables() {
  document.getElementById('runTag').textContent = state.currentRun ? `[${state.currentRun}]` : '';
  const rows = state.rows;
  if (rows.length === 0) return;
  const last = rows[rows.length - 1];
  const first = rows[0];

  // Phase
  const badge = document.getElementById('phaseBadge');
  if (last.step <= WARMUP_STEPS) {
    badge.textContent = 'WARMUP'; badge.className = 'badge b-warmup';
  } else if (last.step > DECAY_START) {
    badge.textContent = 'COOLDOWN (S1B)'; badge.className = 'badge b-cool';
  } else {
    badge.textContent = 'STABLE (S1A)'; badge.className = 'badge b-stable';
  }

  const pct = (last.bytes_seen / CHINCHILLA_BYTES) * 100;
  const pctMoe = (last.bytes_seen / MOE_LINE_BYTES) * 100;
  document.getElementById('kpiStep').textContent = `${last.step.toLocaleString()} / ${TOTAL_STEPS.toLocaleString()}`;
  document.getElementById('kpiBytes').textContent =
    `${last.mib_seen.toFixed(1)} MiB (${pct.toFixed(2)}% Chin / ${pctMoe.toFixed(2)}% MoE)`;
  document.getElementById('progFill').style.width = `${Math.min(100, pct).toFixed(2)}%`;

  document.getElementById('kpiTrain').textContent = `${last.ema_bpb.toFixed(4)}`;
  document.getElementById('kpiTrainSub').textContent =
    `Raw: ${last.train_bpb.toFixed(4)} (初期 ${first.train_bpb.toFixed(2)} → Δ${(last.ema_bpb - first.train_bpb).toFixed(2)})`;

  const evals = rows.filter(r => r.val_bpb !== null);
  if (evals.length > 0) {
    const bestVal = Math.min(...evals.map(e => e.val_bpb));
    const latestEval = evals[evals.length - 1];
    const nextEval = Math.ceil((last.step + 1) / 250) * 250;
    document.getElementById('kpiVal').textContent = bestVal.toFixed(4);
    document.getElementById('kpiValSub').textContent =
      `直近 step ${latestEval.step}: ${latestEval.val_bpb.toFixed(4)} (次評価 step ${nextEval})`;
  } else {
    document.getElementById('kpiVal').textContent = '待機中';
    document.getElementById('kpiValSub').textContent = `初回評価 step 250 まで残り ${Math.max(0, 250 - last.step)} step`;
  }

  // Rolling speed over last up to 6 points
  let rollKbs = 0;
  if (rows.length >= 2) {
    const k0 = Math.max(0, rows.length - 6);
    const dt = last.ts - rows[k0].ts;
    const db = last.bytes_seen - rows[k0].bytes_seen;
    if (dt > 0) rollKbs = (db / 1024.0) / dt;
  }
  const totDt = Math.max(1, last.ts - first.ts);
  const avgKbs = ((last.bytes_seen - first.bytes_seen) / 1024.0) / totDt;
  const effKbs = rollKbs > 0 ? rollKbs : avgKbs;
  const gibDay = (effKbs * 86400) / (1024 * 1024);
  document.getElementById('kpiSpeed').textContent = `${effKbs.toFixed(1)} KB/s`;
  document.getElementById('kpiSpeedSub').textContent =
    `通し平均 ${avgKbs.toFixed(1)} KB/s (~${Math.round((effKbs * 1024) / 3.9).toLocaleString()} tok/s, ${gibDay.toFixed(2)} GiB/日)`;

  const remMoeSec = Math.max(0, MOE_LINE_BYTES - last.bytes_seen) / Math.max(1, effKbs * 1024);
  const remChinSec = Math.max(0, CHINCHILLA_BYTES - last.bytes_seen) / Math.max(1, effKbs * 1024);
  document.getElementById('kpiEta').textContent = fmtDur(remMoeSec);
  document.getElementById('kpiEtaSub').textContent =
    `MoE補正 (5.7GiB) / フルChin (8.0GiB): ${fmtDur(remChinSec)}`;

  document.getElementById('kpiArl').textContent = `ARL ${last.arl_depth.toFixed(2)}`;
  document.getElementById('kpiLrSub').textContent =
    `lr=${last.lr_muon.toExponential(2)} | |g|=${last.grad_norm.toFixed(3)}`;

  // Tables
  const evalTbody = document.getElementById('evalTableBody');
  evalTbody.innerHTML = evals.slice().reverse().map(e => `
    <tr class="eval-row">
      <td>${e.step}</td>
      <td>${e.mib_seen.toFixed(1)} MiB</td>
      <td>${e.train_bpb.toFixed(4)}</td>
      <td>${e.val_bpb.toFixed(4)}</td>
      <td>${e.arl_depth.toFixed(2)}</td>
      <td>${e.lr_muon.toExponential(2)}</td>
    </tr>`).join('') || '<tr><td colspan="6" style="text-align:center;color:var(--muted)">step 250 で初回評価が記録されます</td></tr>';

  document.getElementById('ckptInfo').textContent = `Checkpoints: ${state.ckpts.length} files`;
  const recTbody = document.getElementById('recentTableBody');
  recTbody.innerHTML = rows.slice(-12).reverse().map(r => `
    <tr class="${r.val_bpb !== null ? 'eval-row' : ''}">
      <td>${r.step}</td>
      <td>${r.mib_seen.toFixed(1)}</td>
      <td>${r.train_bpb.toFixed(4)}</td>
      <td>${r.kbs ? r.kbs.toFixed(1) : '--'}</td>
      <td>${r.arl_depth.toFixed(2)}</td>
      <td>${r.grad_norm.toFixed(3)}</td>
    </tr>`).join('');
}

function renderAll() {
  renderKpisAndTables();
  drawMainChart();
  drawDualChart('arlChart', r => r.arl_depth, r => r.kbs, '#a78bfa', '#34d399', 1.95);
  drawDualChart('lrChart', r => r.lr_muon * 1000.0, r => r.grad_norm, '#fbbf24', '#fb7185', 0.0);
}

// Interactions
runSelect.addEventListener('change', () => {
  state.currentRun = runSelect.value;
  fetchMetrics();
});
pauseBtn.addEventListener('click', () => {
  state.paused = !state.paused;
  pauseBtn.textContent = state.paused ? '自動更新: 一時停止中' : '自動更新: ON (3s)';
  document.getElementById('liveDot').classList.toggle('paused', state.paused);
});
zoomBtn.addEventListener('click', () => {
  state.focusY = !state.focusY;
  zoomBtn.classList.toggle('active', state.focusY);
  drawMainChart();
});
emaRange.addEventListener('input', () => {
  state.emaWeight = Number(emaRange.value) / 100.0;
  recomputeEma();
  renderAll();
});
document.querySelectorAll('.xbtn').forEach(btn => {
  btn.addEventListener('click', () => {
    document.querySelectorAll('.xbtn').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    state.xMode = btn.dataset.x;
    renderAll();
  });
});

const mainCanvas = document.getElementById('mainChart');
mainCanvas.addEventListener('mousemove', e => {
  const g = mainCanvas._chartGeom;
  if (!g || state.rows.length === 0) return;
  const rect = mainCanvas.getBoundingClientRect();
  const mx = e.clientX - rect.left;
  const xTarget = g.xMin + ((mx - g.pad.l) / g.pw) * (g.xMax - g.xMin);
  let best = 0, bestDist = Infinity;
  for (let i = 0; i < g.xs.length; i++) {
    const d = Math.abs(g.xs[i] - xTarget);
    if (d < bestDist) { bestDist = d; best = i; }
  }
  state.hoverIdx = best;
  drawMainChart();
  const r = state.rows[best];
  tooltip.style.display = 'block';
  tooltip.style.left = Math.min(window.innerWidth - 250, e.clientX + 14) + 'px';
  tooltip.style.top = Math.max(12, e.clientY - 24) + 'px';
  tooltip.innerHTML = `
    <div style="color:var(--cyan);font-weight:700;">Step ${r.step.toLocaleString()} (${r.mib_seen.toFixed(1)} MiB / ${r.elapsed_min.toFixed(1)}m)</div>
    <div>Train EMA : <b>${r.ema_bpb.toFixed(4)}</b> (Raw ${r.train_bpb.toFixed(4)})</div>
    ${r.val_bpb !== null ? `<div style="color:var(--amber)">Heldout Val: <b>${r.val_bpb.toFixed(4)}</b></div>` : ''}
    <div>ARL Depth : ${r.arl_depth.toFixed(2)} | Speed: ${r.kbs ? r.kbs.toFixed(1) + ' KB/s' : '--'}</div>
    <div>LR: ${r.lr_muon.toExponential(2)} | |g|: ${r.grad_norm.toFixed(3)}</div>
  `;
});
mainCanvas.addEventListener('mouseleave', () => {
  state.hoverIdx = -1;
  tooltip.style.display = 'none';
  drawMainChart();
});
window.addEventListener('resize', renderAll);

(async () => {
  await fetchRuns();
  await fetchMetrics();
  setInterval(() => { if (!state.paused) fetchMetrics(); }, 3000);
})();
</script>
</body>
</html>
"##;
