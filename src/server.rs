//! Zero-dependency real-time training dashboard HTTP server (pure Rust std::net::TcpListener).
//! Usage: galois-rs serve --csv galois_125m.csv,llama_125m.csv --port 8080

use std::fs;
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::Arc;
use std::thread;

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            _ => out.push(ch),
        }
    }
    out
}

fn build_api_json(csv_paths: &[String]) -> String {
    let mut json = String::from("{\"runs\":[");
    for (idx, path) in csv_paths.iter().enumerate() {
        if idx > 0 {
            json.push(',');
        }
        let name = Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or(path);
        json.push_str("{\"name\":\"");
        json.push_str(&json_escape(name));
        json.push_str("\",\"path\":\"");
        json.push_str(&json_escape(path));
        json.push_str("\",\"rows\":[");

        if let Ok(text) = fs::read_to_string(path) {
            let mut first_row = true;
            for line in text.lines().skip(1) {
                let cols: Vec<&str> = line.split(',').collect();
                if cols.len() < 7 {
                    continue;
                }
                let step = cols[0].trim();
                let tokens = cols[1].trim();
                let loss = cols[2].trim();
                let vloss = cols[3].trim();
                let lr = cols[4].trim();
                let tok_s = cols[5].trim();
                let elapsed = cols[6].trim();
                if step.is_empty() || loss.is_empty() {
                    continue;
                }
                if !first_row {
                    json.push(',');
                }
                first_row = false;
                let v_json = if vloss.is_empty() { "null" } else { vloss };
                json.push('[');
                json.push_str(step);
                json.push(',');
                json.push_str(tokens);
                json.push(',');
                json.push_str(loss);
                json.push(',');
                json.push_str(v_json);
                json.push(',');
                json.push_str(lr);
                json.push(',');
                json.push_str(tok_s);
                json.push(',');
                json.push_str(elapsed);
                json.push(']');
            }
        }
        json.push_str("]}");
    }
    json.push_str("]}");
    json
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

fn handle_client(mut stream: TcpStream, csv_paths: Arc<Vec<String>>) {
    let mut buf = [0u8; 4096];
    let n = match stream.read(&mut buf) {
        Ok(n) if n > 0 => n,
        _ => return,
    };
    let req = String::from_utf8_lossy(&buf[..n]);
    let first_line = req.lines().next().unwrap_or("");
    let path = first_line.split_whitespace().nth(1).unwrap_or("/");

    if path.starts_with("/api/data") {
        let json = build_api_json(&csv_paths);
        send_response(&mut stream, "200 OK", "application/json; charset=utf-8", json.as_bytes());
    } else {
        send_response(&mut stream, "200 OK", "text/html; charset=utf-8", DASHBOARD_HTML.as_bytes());
    }
}

pub fn run_serve_cli(args: &[String]) {
    let mut port: u16 = 8080;
    let mut host = "0.0.0.0".to_string();
    let mut csv_paths: Vec<String> = Vec::new();

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8080);
                i += 2;
            }
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--csv" if i + 1 < args.len() => {
                for p in args[i + 1].split(',') {
                    let trimmed = p.trim();
                    if !trimmed.is_empty() {
                        csv_paths.push(trimmed.to_string());
                    }
                }
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    if csv_paths.is_empty() {
        csv_paths.push("galois_125m.csv".to_string());
        csv_paths.push("llama_125m.csv".to_string());
    }

    let addr = format!("{}:{}", host, port);
    let listener = TcpListener::bind(&addr).expect("Failed to bind dashboard server port");
    println!("╭───────────────── Project Galois Live Dashboard ────────────────────╮");
    println!("│ URL      : http://localhost:{:<38} │", port);
    println!("│ Watching : {:<55} │", csv_paths.join(", "));
    println!("│ Refresh  : auto-polls every 2s (Ctrl+C to stop)                    │");
    println!("╰────────────────────────────────────────────────────────────────────╯");

    let shared = Arc::new(csv_paths);
    for stream in listener.incoming().flatten() {
        let paths = Arc::clone(&shared);
        thread::spawn(move || handle_client(stream, paths));
    }
}

const DASHBOARD_HTML: &str = r#"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Project Galois — Live Training Dashboard</title>
<style>
  :root {
    --bg: #0b0e14; --panel: #131823; --border: #232b3d;
    --text: #e6edf7; --muted: #8a97b1; --accent: #60a5fa;
  }
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body {
    background: var(--bg); color: var(--text);
    font-family: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
    padding: 20px; line-height: 1.4;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    gap: 12px; margin-bottom: 18px; padding-bottom: 14px; border-bottom: 1px solid var(--border);
  }
  .title { font-size: 20px; font-weight: 700; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .dot { width: 10px; height: 10px; border-radius: 50%; background: #34d399; box-shadow: 0 0 10px #34d399; }
  .controls { display: flex; flex-wrap: wrap; align-items: center; gap: 12px; font-size: 13px; color: var(--muted); }
  .btn-group { display: inline-flex; background: var(--panel); border: 1px solid var(--border); border-radius: 8px; overflow: hidden; }
  .btn-group button {
    background: transparent; border: none; color: var(--muted); padding: 6px 12px;
    cursor: pointer; font-size: 12px; font-weight: 600;
  }
  .btn-group button.active { background: #1e293b; color: #fff; }
  input[type=range] { accent-color: var(--accent); vertical-align: middle; }
  .cards { display: grid; grid-template-columns: repeat(auto-fit, minmax(260px, 1fr)); gap: 12px; margin-bottom: 18px; }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 14px 16px;
  }
  .card-head { display: flex; align-items: center; justify-content: space-between; margin-bottom: 8px; }
  .run-badge { display: inline-flex; align-items: center; gap: 8px; font-weight: 700; font-size: 15px; }
  .swatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }
  .metrics { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; font-size: 12px; }
  .metric label { display: block; color: var(--muted); font-size: 11px; }
  .metric strong { font-size: 15px; font-variant-numeric: tabular-nums; }
  .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(460px, 1fr)); gap: 16px; }
  .chart-box {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 14px;
    position: relative;
  }
  .chart-title { font-size: 14px; font-weight: 600; margin-bottom: 8px; color: #cbd5e1; display: flex; justify-content: space-between; }
  canvas { width: 100%; height: 280px; display: block; cursor: crosshair; }
  .tooltip {
    position: fixed; pointer-events: none; background: rgba(11,14,20,0.95);
    border: 1px solid #334155; border-radius: 8px; padding: 8px 10px; font-size: 12px;
    color: var(--text); display: none; z-index: 100; white-space: nowrap;
    box-shadow: 0 8px 24px rgba(0,0,0,0.45);
  }
</style>
</head>
<body>
<header>
  <div class="title"><span class="dot" id="statusDot"></span> Project Galois — Live Training Monitor</div>
  <div class="controls">
    <span>X-Axis:</span>
    <div class="btn-group" id="xMode">
      <button data-mode="time" class="active">Wall-Clock (min)</button>
      <button data-mode="tokens">Tokens (M)</button>
      <button data-mode="step">Steps</button>
    </div>
    <label>EMA Smooth: <input id="smooth" type="range" min="0" max="0.95" step="0.05" value="0.6" /> <span id="smoothVal">0.60</span></label>
    <span id="lastUpdate">Connecting...</span>
  </div>
</header>

<div class="cards" id="cards"></div>

<div class="grid">
  <div class="chart-box"><div class="chart-title"><span>Train Loss</span><span id="metaTrain"></span></div><canvas id="cTrain"></canvas></div>
  <div class="chart-box"><div class="chart-title"><span>Validation Loss</span><span id="metaVal"></span></div><canvas id="cVal"></canvas></div>
  <div class="chart-box"><div class="chart-title"><span>Throughput (tok/s)</span><span id="metaTok"></span></div><canvas id="cTok"></canvas></div>
  <div class="chart-box"><div class="chart-title"><span>Learning Rate</span><span id="metaLr"></span></div><canvas id="cLr"></canvas></div>
</div>
<div class="tooltip" id="tooltip"></div>

<script>
const COLORS = ['#38bdf8', '#f472b6', '#34d399', '#fbbf24', '#a78bfa', '#fb7185'];
let xMode = 'time';
let smoothAlpha = 0.6;
let latestData = { runs: [] };
const chartMeta = {};

document.querySelectorAll('#xMode button').forEach(btn => {
  btn.onclick = () => {
    document.querySelectorAll('#xMode button').forEach(b => b.classList.remove('active'));
    btn.classList.add('active');
    xMode = btn.dataset.mode;
    renderAll();
  };
});
document.getElementById('smooth').oninput = e => {
  smoothAlpha = parseFloat(e.target.value);
  document.getElementById('smoothVal').textContent = smoothAlpha.toFixed(2);
  renderAll();
};

function getX(r) {
  if (xMode === 'time') return r[6] / 60.0;
  if (xMode === 'tokens') return r[1] / 1e6;
  return r[0];
}
function xUnit() {
  if (xMode === 'time') return 'm';
  if (xMode === 'tokens') return 'M';
  return '';
}

function ema(pts, alpha) {
  if (alpha <= 0 || pts.length === 0) return pts;
  let s = pts[0].y;
  return pts.map(p => { s = alpha * s + (1 - alpha) * p.y; return { x: p.x, y: s, raw: p.y }; });
}

function drawChart(canvasId, seriesList, yFmt, isDots) {
  const canvas = document.getElementById(canvasId);
  const dpr = window.devicePixelRatio || 1;
  const W = canvas.clientWidth, H = canvas.clientHeight;
  if (canvas.width !== Math.round(W * dpr) || canvas.height !== Math.round(H * dpr)) {
    canvas.width = Math.round(W * dpr);
    canvas.height = Math.round(H * dpr);
  }
  const ctx = canvas.getContext('2d');
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, W, H);

  const pad = { l: 58, r: 16, t: 12, b: 28 };
  const pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;

  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  seriesList.forEach(s => s.pts.forEach(p => {
    if (p.x < xmin) xmin = p.x;
    if (p.x > xmax) xmax = p.x;
    if (p.y < ymin) ymin = p.y;
    if (p.y > ymax) ymax = p.y;
  }));

  if (!isFinite(xmin)) {
    ctx.fillStyle = '#64748b';
    ctx.font = '13px sans-serif';
    ctx.fillText('Waiting for CSV data...', pad.l + 10, pad.t + 30);
    chartMeta[canvasId] = null;
    return;
  }
  if (xmax === xmin) xmax = xmin + 1;
  if (ymax === ymin) { ymin -= 0.1; ymax += 0.1; }
  const ypad = (ymax - ymin) * 0.08;
  ymin -= ypad; ymax += ypad;

  const sx = x => pad.l + ((x - xmin) / (xmax - xmin)) * pw;
  const sy = y => pad.t + ph - ((y - ymin) / (ymax - ymin)) * ph;

  // Grid
  ctx.strokeStyle = '#1e2638';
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
    ctx.fillText(xv.toFixed(xMode === 'step' ? 0 : 1) + xUnit(), xp - 14, H - 8);
  }

  // Lines
  seriesList.forEach(s => {
    if (s.pts.length === 0) return;
    ctx.strokeStyle = s.color;
    ctx.lineWidth = 2;
    ctx.beginPath();
    s.pts.forEach((p, idx) => {
      const x = sx(p.x), y = sy(p.y);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    if (isDots) {
      ctx.fillStyle = s.color;
      s.pts.forEach(p => {
        ctx.beginPath(); ctx.arc(sx(p.x), sy(p.y), 3.2, 0, Math.PI * 2); ctx.fill();
      });
    }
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
    const xVal = m.xmin + ((mx - m.pad.l) / m.pw) * (m.xmax - m.xmin);
    if (mx < m.pad.l || mx > rect.width - m.pad.r) { tip.style.display = 'none'; return; }

    let html = `<div style="color:#94a3b8;margin-bottom:4px">x = ${xVal.toFixed(2)}${xUnit()}</div>`;
    m.seriesList.forEach(s => {
      if (!s.pts.length) return;
      let best = s.pts[0], bd = Infinity;
      for (const p of s.pts) {
        const d = Math.abs(p.x - xVal);
        if (d < bd) { bd = d; best = p; }
      }
      html += `<div><span style="color:${s.color}">●</span> <b>${s.name}</b>: ${m.yFmt(best.y)}</div>`;
    });
    tip.innerHTML = html;
    tip.style.display = 'block';
    tip.style.left = Math.min(window.innerWidth - 220, e.clientX + 14) + 'px';
    tip.style.top = (e.clientY - 12) + 'px';
  };
  canvas.onmouseleave = () => { tip.style.display = 'none'; };
}
['cTrain', 'cVal', 'cTok', 'cLr'].forEach(attachHover);

function renderAll() {
  const runs = latestData.runs || [];
  const cardsEl = document.getElementById('cards');
  cardsEl.innerHTML = runs.map((run, idx) => {
    const color = COLORS[idx % COLORS.length];
    const rows = run.rows || [];
    if (!rows.length) {
      return `<div class="card"><div class="card-head"><span class="run-badge"><span class="swatch" style="background:${color}"></span>${run.name}</span><span style="color:#64748b;font-size:12px">Waiting...</span></div></div>`;
    }
    const last = rows[rows.length - 1];
    const valRows = rows.filter(r => r[3] !== null);
    const lastVal = valRows.length ? valRows[valRows.length - 1][3].toFixed(4) : '—';
    const bestVal = valRows.length ? Math.min(...valRows.map(r => r[3])).toFixed(4) : '—';
    const mins = (last[6] / 60).toFixed(1);
    const toks = (last[1] / 1e6).toFixed(1);
    return `<div class="card">
      <div class="card-head">
        <span class="run-badge"><span class="swatch" style="background:${color}"></span>${run.name}</span>
        <span style="color:#94a3b8;font-size:12px">step ${last[0]} · ${mins}m</span>
      </div>
      <div class="metrics">
        <div class="metric"><label>Train Loss</label><strong>${last[2].toFixed(4)}</strong></div>
        <div class="metric"><label>Val (Best)</label><strong>${lastVal} <span style="color:#34d399;font-size:11px">(${bestVal})</span></strong></div>
        <div class="metric"><label>Speed / Tok</label><strong>${Math.round(last[5]).toLocaleString()}/s <span style="color:#94a3b8;font-size:11px">${toks}M</span></strong></div>
      </div>
    </div>`;
  }).join('');

  const trainS = runs.map((r, i) => ({
    name: r.name, color: COLORS[i % COLORS.length],
    pts: ema(r.rows.filter(x => x[3] === null).map(x => ({ x: getX(x), y: x[2] })), smoothAlpha)
  }));
  const valS = runs.map((r, i) => ({
    name: r.name, color: COLORS[i % COLORS.length],
    pts: r.rows.filter(x => x[3] !== null).map(x => ({ x: getX(x), y: x[3] }))
  }));
  const tokS = runs.map((r, i) => ({
    name: r.name, color: COLORS[i % COLORS.length],
    pts: ema(r.rows.filter(x => x[3] === null).map(x => ({ x: getX(x), y: x[5] })), smoothAlpha)
  }));
  const lrS = runs.map((r, i) => ({
    name: r.name, color: COLORS[i % COLORS.length],
    pts: r.rows.filter(x => x[3] === null).map(x => ({ x: getX(x), y: x[4] }))
  }));

  drawChart('cTrain', trainS, v => v.toFixed(3), false);
  drawChart('cVal', valS, v => v.toFixed(3), true);
  drawChart('cTok', tokS, v => Math.round(v).toLocaleString(), false);
  drawChart('cLr', lrS, v => v.toExponential(1), false);
}

async function poll() {
  try {
    const res = await fetch('/api/data', { cache: 'no-store' });
    latestData = await res.json();
    document.getElementById('statusDot').style.background = '#34d399';
    document.getElementById('lastUpdate').textContent = 'Updated ' + new Date().toLocaleTimeString();
    renderAll();
  } catch (e) {
    document.getElementById('statusDot').style.background = '#ef4444';
    document.getElementById('lastUpdate').textContent = 'Disconnected';
  }
}
window.addEventListener('resize', renderAll);
poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"#;
