#[allow(unused_imports)]
use super::*;

pub fn run_serve_cli(args: &[String]) {
    let mut port: u16 = 8080;
    let mut host = "127.0.0.1".to_string();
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
    println!(
        "  Runs      : {}",
        if run_names.is_empty() {
            "(none yet)".into()
        } else {
            run_names.join(", ")
        }
    );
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

pub(crate) const DASHBOARD_HTML: &str = r##"<!DOCTYPE html>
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
    <span id="focusRunLabel">ドメイン対象:</span>
    <select id="focusRun"></select>
    <button class="btn" id="btnPause">自動更新: ON (2s)</button>
    <button class="btn" id="btnExport">HTML保存</button>
  </div>
</div>

<div class="cards" id="cards"></div>

<div class="charts-grid">
  <div class="panel">
    <div class="panel-head">
      <span class="panel-title" id="valTitle">Validation BPB &amp; Train EMA (全Tier比較)</span>
      <span class="legend-inline" id="valLegend">実線●=Val BPB / 破線=Train EMA / ★=Best</span>
    </div>
    <canvas id="cVal"></canvas>
  </div>
  <div class="panel">
    <div class="panel-head">
      <span class="panel-title" id="domainTitle">ドメイン別 Val BPB (EN / JA / Code)</span>
      <div class="legend-inline" id="domainLegend">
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
      <span class="panel-title" id="liveStepTitle">Live Step Train BPB (15秒粒度ログ)</span>
      <span class="legend-inline" id="liveStepLegend">薄線=Raw step BPB / 太線=EMA BPB</span>
    </div>
    <canvas id="cLiveStep"></canvas>
  </div>
  <div class="panel">
    <div class="panel-head">
      <span class="panel-title" id="auxTitle">スループット (KB/s) &amp; チャンク圧縮率 (Bytes/Token)</span>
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
          <button data-f="eval">EVAL / Auditのみ</button>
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
      <span class="panel-title" id="samplesTitle">生成サンプル推移 (2分ごとのEVALプレビュー)</span>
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
let swarmAuxMode = 'words';
let autoSwitchedSwarmX = false;
let logFilter = 'all';
let paused = false;
let selectedLogFile = '';
let enabledRuns = {};
let focusRunName = '';
const chartMeta = {};

function isSwarmActive() {
  return !!(state && state.live && state.live.swarm && state.live.swarm.is_swarm);
}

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
// SwarmStep tuple indices:
// [0:step, 1:min, 2:target_min, 3:mb, 4:kb_s, 5:train_bpb, 6:prag_mi, 7:gate_pct, 8:lr]
function swarmStepX(s) {
  if (xMode === 'mb') return s[3];
  if (xMode === 'time') return s[1];
  return s[0];
}
function swarmAuditX(a) {
  if (xMode === 'mb') return a.mb;
  if (xMode === 'time') return a.min;
  return a.step;
}
function xUnit() {
  if (xMode === 'mb') return ' MB';
  if (xMode === 'time') return 'm';
  return '';
}

function setXMode(mode) {
  xMode = mode;
  document.querySelectorAll('#xMode button').forEach(b => {
    b.classList.toggle('active', b.dataset.mode === mode);
  });
}

document.querySelectorAll('#xMode button').forEach(btn => {
  btn.onclick = () => {
    setXMode(btn.dataset.mode);
    renderAll();
  };
});

function bindAuxButtons() {
  document.querySelectorAll('#auxMode button').forEach(btn => {
    btn.onclick = () => {
      document.querySelectorAll('#auxMode button').forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      if (isSwarmActive()) {
        swarmAuxMode = btn.dataset.aux;
      } else {
        auxMode = btn.dataset.aux;
      }
      renderCharts();
    };
  });
}
bindAuxButtons();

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
  autoSwitchedSwarmX = false;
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

function drawChart(canvasId, seriesList, yFmt, emptyMsg, refLines) {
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

  const pad = { l: 58, r: 16, t: 14, b: 26 };
  const pw = W - pad.l - pad.r;
  const ph = H - pad.t - pad.b;

  let xmin = Infinity, xmax = -Infinity, ymin = Infinity, ymax = -Infinity;
  seriesList.forEach(s => {
    const skipInitSpike = s.pts.length >= 3 && isFinite(s.pts[0].y) && isFinite(s.pts[1].y) && s.pts[0].y > 4.5 && s.pts[1].y < 3.6;
    s.pts.forEach((p, idx) => {
      if (isFinite(p.x) && isFinite(p.y)) {
        if (p.x < xmin) xmin = p.x;
        if (p.x > xmax) xmax = p.x;
        if (!(skipInitSpike && idx === 0)) {
          if (p.y < ymin) ymin = p.y;
          if (p.y > ymax) ymax = p.y;
        }
      }
    });
  });
  if (refLines && isFinite(xmin)) {
    refLines.forEach(rl => {
      if (isFinite(rl.y)) {
        if (rl.y < ymin) ymin = rl.y;
        if (rl.y > ymax) ymax = rl.y;
      }
    });
  }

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
  if (ymin >= 0) {
    ymin = Math.max(0, ymin - ypad);
  } else {
    ymin -= ypad;
  }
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

  if (ymin < 0 && ymax > 0) {
    const y0 = sy(0);
    ctx.save();
    ctx.strokeStyle = '#334155';
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(pad.l, y0); ctx.lineTo(W - pad.r, y0); ctx.stroke();
    ctx.restore();
  }

  if (refLines) {
    refLines.forEach(rl => {
      if (rl.y >= ymin && rl.y <= ymax) {
        const yr = sy(rl.y);
        ctx.save();
        ctx.strokeStyle = rl.color || '#fbbf24';
        ctx.globalAlpha = 0.65;
        ctx.lineWidth = 1.2;
        ctx.setLineDash([5, 4]);
        ctx.beginPath(); ctx.moveTo(pad.l, yr); ctx.lineTo(W - pad.r, yr); ctx.stroke();
        ctx.setLineDash([]);
        if (rl.label) {
          ctx.fillStyle = rl.color || '#fbbf24';
          ctx.font = '10.5px ui-monospace, monospace';
          ctx.fillText(rl.label, pad.l + 6, Math.max(pad.t + 11, yr - 4));
        }
        ctx.restore();
      }
    });
  }

  ctx.save();
  ctx.beginPath();
  ctx.rect(pad.l, pad.t, pw, ph);
  ctx.clip();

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
        ctx.arc(sx(p.x), sy(p.y), 3.0, 0, Math.PI * 2);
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
    if (s.markMax && s.pts.length > 0) {
      let best = s.pts[0];
      for (const p of s.pts) if (p.y > best.y) best = p;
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
  ctx.restore();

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
      const stepTag = best.step !== undefined ? ` <span style="color:#64748b">(step ${best.step})</span>` : '';
      html += `<div><span style="color:${s.color}">●</span> <b>${s.name}</b>: ${m.yFmt(best.y)}${stepTag}</div>`;
    });
    tip.innerHTML = html;
    tip.style.display = 'block';
    tip.style.left = Math.min(window.innerWidth - 280, e.clientX + 14) + 'px';
    tip.style.top = Math.max(10, e.clientY - 16) + 'px';
  };
  canvas.onmouseleave = () => { tip.style.display = 'none'; };
}
['cVal', 'cDomain', 'cLiveStep', 'cAux'].forEach(attachHover);

function syncModeControls() {
  const swarmOn = isSwarmActive();
  const auxGroup = document.getElementById('auxMode');
  const curTag = auxGroup.dataset.modeKind || 'flagship';
  if (swarmOn && curTag !== 'swarm') {
    auxGroup.dataset.modeKind = 'swarm';
    auxGroup.innerHTML = `
      <button data-aux="words" class="${swarmAuxMode === 'words' ? 'active' : ''}">語彙数 (/729)</button>
      <button data-aux="entropy" class="${swarmAuxMode === 'entropy' ? 'active' : ''}">Entropy (bits)</button>
      <button data-aux="concept" class="${swarmAuxMode === 'concept' ? 'active' : ''}">ConceptMargin</button>
      <button data-aux="kbs" class="${swarmAuxMode === 'kbs' ? 'active' : ''}">速度 (KB/s)</button>
    `;
    bindAuxButtons();
  } else if (!swarmOn && curTag !== 'flagship') {
    auxGroup.dataset.modeKind = 'flagship';
    auxGroup.innerHTML = `
      <button data-aux="kbs" class="${auxMode === 'kbs' ? 'active' : ''}">速度 (KB/s)</button>
      <button data-aux="chunk" class="${auxMode === 'chunk' ? 'active' : ''}">Chunk長 (B/tok)</button>
      <button data-aux="gates" class="${auxMode === 'gates' ? 'active' : ''}">MoE Gates (%)</button>
    `;
    bindAuxButtons();
  }
  document.getElementById('focusRunLabel').style.display = swarmOn ? 'none' : '';
  document.getElementById('focusRun').style.display = swarmOn ? 'none' : '';
  document.getElementById('runToggles').style.display = swarmOn ? 'none' : '';
  if (swarmOn && !autoSwitchedSwarmX) {
    autoSwitchedSwarmX = true;
    setXMode('time');
  }
}

function renderHeaderAndCards() {
  if (!state) return;
  syncModeControls();
  const proc = (state.sys && state.sys.proc) || { running: false, pid: 0 };
  const gpu = state.sys && state.sys.gpu;
  const badge = document.getElementById('procBadge');
  const ptxt = document.getElementById('procText');
  const swarmOn = isSwarmActive();
  document.querySelector('.brand h1').textContent = swarmOn
    ? 'Project Galois — Galois-Swarm Emergent Protocol Monitor'
    : 'Project Galois — Live Training Dashboard';

  if (proc.running) {
    badge.classList.remove('idle');
    ptxt.textContent = `${swarmOn ? 'SWARM LIVE' : 'TRAINING LIVE'} · PID ${proc.pid}`;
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

  if (swarmOn) {
    const sw = state.live.swarm;
    const sSteps = sw.steps || [];
    const sAudits = sw.audits || [];
    const lastS = sSteps.length ? sSteps[sSteps.length - 1] : null;
    const lastA = sAudits.length ? sAudits[sAudits.length - 1] : null;
    const bestReal = sAudits.length ? Math.min(...sAudits.map(a => a.real_bpb)) : (lastS ? lastS[5] : 0);
    const curMin = lastS ? lastS[1] : (lastA ? lastA.min : 0);
    const tgtMin = (lastS ? lastS[2] : sw.duration_min) || 60.0;
    const pct = Math.min(100, Math.max(0, (curMin / tgtMin) * 100));
    const curStep = lastS ? lastS[0] : (lastA ? lastA.step : 0);
    const curMb = lastS ? lastS[3] : (lastA ? lastA.mb : 0);
    const curKbs = lastS ? lastS[4] : 0;
    const curTrain = lastS ? lastS[5] : 0;
    const curPrag = lastS ? lastS[6] : (lastA ? lastA.shuf_delta : 0);
    const curGate = lastS ? lastS[7] : (lastA ? lastA.gate_pct : 0);
    const curLr = lastS ? lastS[8] : 0;

    document.getElementById('cards').innerHTML = `
      <div class="card">
        <div class="card-head">
          <span class="card-title"><span class="swatch" style="background:#38bdf8"></span>${sw.agents || 8} × 3M Galois-Swarm (${(sw.total_params_m || 24.41).toFixed(2)}M) ${proc.running ? '<span class="badge-live">LIVE</span>' : ''}</span>
          <span style="font-size:12px;color:var(--muted);font-family:ui-monospace,monospace">step ${curStep.toLocaleString()} · ${curMin.toFixed(1)}m / ${tgtMin.toFixed(0)}m (${pct.toFixed(1)}%)</span>
        </div>
        <div style="height:6px;background:#0d1220;border:1px solid var(--border);border-radius:999px;overflow:hidden;margin-bottom:10px">
          <div style="height:100%;width:${pct.toFixed(2)}%;background:linear-gradient(90deg,#38bdf8,#34d399)"></div>
        </div>
        <div class="metrics">
          <div class="metric"><label>Train BPB</label><strong>${curTrain ? curTrain.toFixed(4) : '—'}</strong></div>
          <div class="metric"><label>Best Real Val</label><strong style="color:var(--emerald)">${bestReal ? bestReal.toFixed(4) : '—'}</strong></div>
          <div class="metric"><label>Speed</label><strong>${curKbs.toFixed(1)} KB/s</strong></div>
          <div class="metric"><label>Data Seen</label><strong>${curMb.toFixed(1)} MB</strong></div>
        </div>
        <div class="sub-domains">
          <span>Ckpt: <b>${escapeHtml(sw.ckpt_dir || 'checkpoints_swarm/8x3m')}</b></span>
          <span>LR <b>${curLr ? curLr.toExponential(2) : '—'}</b></span>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <span class="card-title"><span class="swatch" style="background:#34d399"></span>創発通信ゲイン (PragMI &amp; Counterfactual Ablation)</span>
          <span style="font-size:11.5px;color:var(--muted);font-family:ui-monospace,monospace">${curPrag >= 0.1154 ? '★ 自律維持領域 (Hinge OFF)' : 'Hinge誘導中 (<0.1154)'}</span>
        </div>
        <div class="metrics">
          <div class="metric"><label>Live PragMI</label><strong style="color:var(--emerald)">${curPrag >= 0 ? '+' : ''}${curPrag.toFixed(4)}</strong></div>
          <div class="metric"><label>Val Real BPB</label><strong>${lastA ? lastA.real_bpb.toFixed(4) : '—'}</strong></div>
          <div class="metric"><label>Val Shuf (Δ)</label><strong style="color:var(--amber)">${lastA ? `${lastA.shuf_bpb.toFixed(3)} (${lastA.shuf_delta >= 0 ? '+' : ''}${lastA.shuf_delta.toFixed(3)})` : '—'}</strong></div>
          <div class="metric"><label>Val Mute (Δ)</label><strong style="color:var(--rose)">${lastA ? `${lastA.mute_bpb.toFixed(3)} (+${lastA.mute_delta.toFixed(3)})` : '—'}</strong></div>
        </div>
        <div class="sub-domains">
          <span>PragMI = (L_shuf − L_real) / ln2 [bits/byte]</span>
          <span>Target ≥ <b>0.1154 BPB</b></span>
        </div>
      </div>

      <div class="card">
        <div class="card-head">
          <span class="card-title"><span class="swatch" style="background:#a78bfa"></span>729語 離散FSQ辞書 &amp; Spin(4) 概念整列</span>
          <span style="font-size:11.5px;color:var(--muted);font-family:ui-monospace,monospace">3^6 = 729 Ternary Symbols</span>
        </div>
        <div class="metrics">
          <div class="metric"><label>Send-Gate 発話率</label><strong style="color:var(--violet)">${curGate.toFixed(1)}%</strong></div>
          <div class="metric"><label>有効語彙数</label><strong>${lastA ? `${lastA.words_used} / ${lastA.words_cap}` : '—'}</strong></div>
          <div class="metric"><label>辞書Entropy H</label><strong>${lastA ? `${lastA.entropy_b.toFixed(2)}b` : '—'}</strong></div>
          <div class="metric"><label>ConceptMargin</label><strong>${lastA ? (lastA.concept_margin >= 0 ? '+' : '') + lastA.concept_margin.toFixed(3) : '—'}</strong></div>
        </div>
        <div class="sub-domains">
          <span>Spin(4) EN↔JA↔Rust: in=<b>${lastA ? lastA.cos_in.toFixed(3) : '—'}</b> vs out=<b>${lastA ? lastA.cos_out.toFixed(3) : '—'}</b></span>
          <span>Val Gate <b>${lastA ? lastA.gate_pct.toFixed(1) + '%' : '—'}</b></span>
        </div>
      </div>
    `;
    return;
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
  if (isSwarmActive()) {
    const sw = state.live.swarm;
    const sSteps = sw.steps || [];
    const sAudits = sw.audits || [];

    // 1. Swarm BPB & Counterfactual Ablation (Real vs Shuf vs Mute + Train)
    document.getElementById('valTitle').textContent = 'Swarm BPB & 反事実通信アブレーション (Real vs Shuf vs Mute)';
    document.getElementById('valLegend').innerHTML = `
      <span><b style="color:#38bdf8">―</b> Train</span>
      <span><b style="color:#34d399">●</b> Val Real</span>
      <span><b style="color:#fbbf24">●</b> Val Shuf</span>
      <span><b style="color:#fb7185">●</b> Val Mute</span>
    `;
    const bpbSeries = [];
    if (sSteps.length > 0) {
      bpbSeries.push({
        name: 'Train BPB',
        color: '#38bdf8',
        width: 2.1,
        alpha: 0.85,
        pts: sSteps.map(s => ({ x: swarmStepX(s), y: s[5], step: s[0] }))
      });
    }
    if (sAudits.length > 0) {
      bpbSeries.push({
        name: 'Val Real BPB (正常通信)',
        color: '#34d399',
        width: 2.5,
        dots: true,
        markMin: true,
        pts: sAudits.map(a => ({ x: swarmAuditX(a), y: a.real_bpb, step: a.step }))
      });
      bpbSeries.push({
        name: 'Val Shuf BPB (別文書シャッフル)',
        color: '#fbbf24',
        width: 1.9,
        dots: true,
        dashed: true,
        pts: sAudits.map(a => ({ x: swarmAuditX(a), y: a.shuf_bpb, step: a.step }))
      });
      bpbSeries.push({
        name: 'Val Mute BPB (通信遮断=0)',
        color: '#fb7185',
        width: 1.9,
        dots: true,
        dashed: true,
        pts: sAudits.map(a => ({ x: swarmAuditX(a), y: a.mute_bpb, step: a.step }))
      });
    }
    drawChart('cVal', bpbSeries, v => v.toFixed(3), 'Swarm BPB ログ待機中...');

    // 2. PragMI (Pragmatic Mutual Information Gain in BPB)
    document.getElementById('domainTitle').textContent = 'PragMI — 語用論的相互情報量ゲイン (Shuf − Real BPB)';
    document.getElementById('domainLegend').innerHTML = `
      <span><b style="color:#34d399">―</b> Train PragMI</span>
      <span><b style="color:#38bdf8">●</b> Val PragMI</span>
      <span><b style="color:#fbbf24">--</b> Hinge閾値 (0.1154)</span>
    `;
    const pragSeries = [];
    if (sSteps.length > 0) {
      pragSeries.push({
        name: 'Train PragMI (EMA BPB)',
        color: '#34d399',
        width: 2.4,
        markMax: true,
        pts: sSteps.map(s => ({ x: swarmStepX(s), y: s[6], step: s[0] }))
      });
    }
    if (sAudits.length > 0) {
      pragSeries.push({
        name: 'Val PragMI (Shuf − Real)',
        color: '#38bdf8',
        width: 2.1,
        dots: true,
        pts: sAudits.map(a => ({ x: swarmAuditX(a), y: a.shuf_delta, step: a.step }))
      });
    }
    drawChart(
      'cDomain',
      pragSeries,
      v => (v >= 0 ? '+' : '') + v.toFixed(4),
      'PragMI データ待機中...',
      [{ y: 0.11542, color: '#fbbf24', label: 'Hinge Target 0.1154 BPB (0.08 nats)' }]
    );

    // 3. Bandwidth Toll & Send-Gate %
    document.getElementById('liveStepTitle').textContent = 'Bandwidth Toll & Send-Gate 発話率 (%)';
    document.getElementById('liveStepLegend').innerHTML = '太線=Train Gate (%) / ●=Val Audit Gate (%)';
    const gateSeries = [];
    if (sSteps.length > 0) {
      gateSeries.push({
        name: 'Train Send-Gate (%)',
        color: '#a78bfa',
        width: 2.4,
        pts: sSteps.map(s => ({ x: swarmStepX(s), y: s[7], step: s[0] }))
      });
    }
    if (sAudits.length > 0) {
      gateSeries.push({
        name: 'Val Send-Gate (%)',
        color: '#fbbf24',
        width: 2.0,
        dots: true,
        pts: sAudits.map(a => ({ x: swarmAuditX(a), y: a.gate_pct, step: a.step }))
      });
    }
    drawChart('cLiveStep', gateSeries, v => v.toFixed(1) + '%', 'Send-Gate データ待機中...');

    // 4. Aux Protocol Telemetry
    document.getElementById('auxTitle').textContent = '離散語彙・Spin(4)概念整列・スループット';
    if (swarmAuxMode === 'words') {
      const ws = sAudits.length ? [{
        name: 'Active Discrete Words (/729)',
        color: '#38bdf8',
        width: 2.4,
        dots: true,
        pts: sAudits.map(a => ({ x: swarmAuditX(a), y: a.words_used, step: a.step }))
      }] : [];
      drawChart('cAux', ws, v => Math.round(v) + '語', 'VAL AUDIT 待機中...');
    } else if (swarmAuxMode === 'entropy') {
      const es = sAudits.length ? [{
        name: 'Lexicon Entropy H(W) (bits)',
        color: '#34d399',
        width: 2.4,
        dots: true,
        pts: sAudits.map(a => ({ x: swarmAuditX(a), y: a.entropy_b, step: a.step }))
      }] : [];
      drawChart('cAux', es, v => v.toFixed(2) + 'b', 'VAL AUDIT 待機中...', [{ y: 9.5098, color: '#64748b', label: 'Max log2(729) = 9.51b' }]);
    } else if (swarmAuxMode === 'concept') {
      const cs = sAudits.length ? [
        {
          name: 'ConceptMargin (in − out)',
          color: '#34d399',
          width: 2.4,
          dots: true,
          pts: sAudits.map(a => ({ x: swarmAuditX(a), y: a.concept_margin, step: a.step }))
        },
        {
          name: 'Same-Concept Cos (EN↔JA↔Rust)',
          color: '#38bdf8',
          width: 1.8,
          dashed: true,
          dots: true,
          pts: sAudits.map(a => ({ x: swarmAuditX(a), y: a.cos_in, step: a.step }))
        },
        {
          name: 'Diff-Concept Cos',
          color: '#fb7185',
          width: 1.8,
          dashed: true,
          dots: true,
          pts: sAudits.map(a => ({ x: swarmAuditX(a), y: a.cos_out, step: a.step }))
        }
      ] : [];
      drawChart('cAux', cs, v => (v >= 0 ? '+' : '') + v.toFixed(3), 'ConceptMargin 待機中...');
    } else {
      const ks = sSteps.length ? [{
        name: 'Swarm Stream KB/s',
        color: '#fbbf24',
        width: 2.3,
        pts: sSteps.map(s => ({ x: swarmStepX(s), y: s[4], step: s[0] }))
      }] : [];
      drawChart('cAux', ks, v => v.toFixed(1), 'スループットデータなし');
    }
    return;
  }

  document.getElementById('valTitle').textContent = 'Validation BPB & Train EMA (全Tier比較)';
  document.getElementById('valLegend').textContent = '実線●=Val BPB / 破線=Train EMA / ★=Best';
  document.getElementById('domainLegend').innerHTML = `
    <span><b style="color:#fbbf24">●</b> EN</span>
    <span><b style="color:#38bdf8">●</b> JA</span>
    <span><b style="color:#34d399">●</b> Code</span>
    <span><b style="color:#e2e8f0">●</b> Overall</span>
  `;
  document.getElementById('liveStepTitle').textContent = 'Live Step Train BPB (15秒粒度ログ)';
  document.getElementById('liveStepLegend').textContent = '薄線=Raw step BPB / 太線=EMA BPB';
  document.getElementById('auxTitle').textContent = 'スループット (KB/s) & チャンク圧縮率 (Bytes/Token)';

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
    const isEvalLine = t.startsWith('>>> [EVAL') || t.startsWith('Sample:')
      || t.startsWith('[VAL AUDIT]') || t.includes('Saved new BEST') || t.startsWith('Concept [');
    const isStepLine = t.startsWith('[step ') || (t.startsWith('[') && t.includes('Train BPB=') && t.includes('PragMI='));
    if (logFilter === 'eval' && !isEvalLine) return false;
    if (logFilter === 'step' && !isStepLine) return false;
    if (q && !ln.toLowerCase().includes(q)) return false;
    return true;
  });

  box.innerHTML = filtered.map(ln => {
    const t = ln.trim();
    let cls = 'ln-dim';
    if (t.includes('*BEST*') || t.includes('Saved new BEST') || t.includes('[Gate S1 PASS')) cls = 'ln-best';
    else if (t.startsWith('>>> [EVAL') || t.startsWith('[VAL AUDIT]')) cls = 'ln-eval';
    else if (t.startsWith('Sample:') || t.startsWith('Concept [')) cls = 'ln-sample';
    else if (t.startsWith('[step ') || (t.startsWith('[') && t.includes('Train BPB='))) cls = 'ln-step';
    return `<div class="${cls}">${escapeHtml(ln)}</div>`;
  }).join('');

  if (document.getElementById('autoScroll').checked) {
    box.scrollTop = box.scrollHeight;
  }

  const sbox = document.getElementById('samplesBox');
  if (isSwarmActive()) {
    document.getElementById('samplesTitle').textContent = '創発プロトコル監査履歴 (3分ごとの VAL AUDIT)';
    const sw = state.live.swarm;
    const audits = (sw.audits || []).slice().reverse();
    const concepts = sw.concepts || [];
    document.getElementById('sampleCount').textContent = `${audits.length} audits`;
    let html = '';
    if (concepts.length) {
      html += `<div class="sample-card" style="border-color:rgba(56,189,248,0.4)">
        <div class="sample-meta"><b style="color:var(--accent)">Cross-Lingual Discrete Concept Lexicon (EN ↔ JA ↔ Rust)</b></div>
        <div class="sample-text" style="font-family:ui-monospace,monospace;font-size:11.5px">${concepts.map(escapeHtml).join('<br/>')}</div>
      </div>`;
    }
    if (!audits.length) {
      html += '<div style="color:var(--dim);font-size:12px;padding:10px">次の3分VAL AUDITを待機中...</div>';
    } else {
      html += audits.map(a => `
        <div class="sample-card">
          <div class="sample-meta">
            <span><b style="color:${a.best ? 'var(--amber)' : 'var(--emerald)'}">step ${a.step} (${a.min.toFixed(1)}m)</b> ${a.best ? '★BEST' : ''} · Real <b>${a.real_bpb.toFixed(4)}</b></span>
            <span>Words <b>${a.words_used}/${a.words_cap}</b> (H=${a.entropy_b.toFixed(2)}b, gate=${a.gate_pct.toFixed(1)}%)</span>
          </div>
          <div class="sample-text" style="font-family:ui-monospace,monospace;font-size:11.8px">
            Mute=<b>${a.mute_bpb.toFixed(4)}</b> (<span style="color:var(--rose)">Δ=${a.mute_delta >= 0 ? '+' : ''}${a.mute_delta.toFixed(4)}</span>) ·
            Shuf=<b>${a.shuf_bpb.toFixed(4)}</b> (<span style="color:var(--emerald)">PragMI=${a.shuf_delta >= 0 ? '+' : ''}${a.shuf_delta.toFixed(4)}</span>) ·
            ConceptMargin=<b>${a.concept_margin >= 0 ? '+' : ''}${a.concept_margin.toFixed(4)}</b>
          </div>
        </div>
      `).join('');
    }
    sbox.innerHTML = html;
    return;
  }

  document.getElementById('samplesTitle').textContent = '生成サンプル推移 (2分ごとのEVALプレビュー)';
  const samples = (state.live.samples || []).slice().reverse();
  document.getElementById('sampleCount').textContent = `${samples.length} evals`;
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
