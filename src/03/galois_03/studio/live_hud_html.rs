//! Embedded Single-Page HTML/CSS/JS Frontend for `Galois-03` Runner-Attached Ephemeral Live HUD.
//! Zero external dependencies; connects via SSE (`/api/events`) with `/api/state` fallback and
//! automatically transitions to an offline final-snapshot view when `galois_03_runner` exits.

pub const LIVE_HUD_INDEX_HTML: &str = r#"<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Galois-03 Live Runner HUD — Ephemeral Training Telemetry</title>
<style>
  :root {
    --bg: #0b1120;
    --panel: #111827;
    --panel-2: #1e293b;
    --border: #334155;
    --txt: #f1f5f9;
    --muted: #94a3b8;
    --teal: #06b6d4;
    --indigo: #6366f1;
    --amber: #f59e0b;
    --violet: #a855f7;
    --emerald: #10b981;
    --rose: #f43f5e;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    font-family: Inter, 'Noto Sans JP', -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg);
    color: var(--txt);
    line-height: 1.45;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    padding: 13px 22px; background: #0f172a; border-bottom: 1px solid var(--border); gap: 12px;
  }
  .brand h1 { margin: 0; font-size: 17.5px; font-weight: 800; letter-spacing: -0.01em; }
  .brand p { margin: 2px 0 0; font-size: 12px; color: var(--muted); }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .badge {
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 700;
    background: var(--panel-2); border: 1px solid var(--border);
  }
  .badge.live { background: rgba(16,185,129,0.16); border-color: var(--emerald); color: #6ee7b7; }
  .badge.decay { background: rgba(168,85,247,0.18); border-color: var(--violet); color: #d8b4fe; }
  .badge.offline { background: rgba(244,63,94,0.16); border-color: var(--rose); color: #fda4af; }
  .badge.done { background: rgba(6,182,212,0.16); border-color: var(--teal); color: #67e8f9; }

  #exit-banner {
    display: none;
    padding: 10px 22px;
    font-size: 12.5px;
    font-weight: 700;
    background: rgba(6,182,212,0.14);
    border-bottom: 1px solid var(--teal);
    color: #a5f3fc;
  }
  #exit-banner.dropped {
    background: rgba(245,158,11,0.14);
    border-bottom-color: var(--amber);
    color: #fde68a;
  }

  .lineage-strip {
    max-width: 1720px; margin: 14px auto 0; padding: 0 20px;
  }
  .lineage-card {
    background: linear-gradient(180deg, #111827 0%, #0f172a 100%);
    border: 1px solid var(--border); border-radius: 12px; padding: 12px 16px;
    display: grid; grid-template-columns: 1.4fr 1.6fr 1.2fr; gap: 16px; align-items: center;
  }
  @media (max-width: 1100px) { .lineage-card { grid-template-columns: 1fr; gap: 10px; } }
  .lin-lbl { font-size: 10.5px; text-transform: uppercase; letter-spacing: 0.06em; color: var(--muted); font-weight: 700; }
  .lin-val { font-family: 'JetBrains Mono', monospace; font-size: 12.5px; font-weight: 700; margin-top: 2px; word-break: break-all; }
  .lin-sub { font-size: 11.5px; color: var(--muted); margin-top: 2px; font-family: 'JetBrains Mono', monospace; }
  .prog-bg { height: 9px; background: #1e293b; border-radius: 999px; overflow: hidden; margin-top: 6px; }
  .prog-fill { height: 100%; background: linear-gradient(90deg, var(--teal), var(--indigo)); transition: width 0.25s; }

  main {
    display: grid; grid-template-columns: 350px 1fr; gap: 16px;
    padding: 14px 20px 24px; max-width: 1720px; margin: 0 auto;
  }
  @media (max-width: 1100px) { main { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 14px 15px; margin-bottom: 14px;
  }
  .card h2 {
    margin: 0 0 10px; font-size: 12px; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted); display: flex; justify-content: space-between; align-items: center;
  }
  .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px; }
  button {
    cursor: pointer; border: 1px solid transparent; border-radius: 8px;
    padding: 9px 11px; font-size: 12px; font-weight: 700; color: #fff;
    transition: opacity 0.15s, transform 0.05s;
  }
  button:hover:not(:disabled) { opacity: 0.92; }
  button:active:not(:disabled) { transform: translateY(1px); }
  button:disabled { opacity: 0.42; cursor: not-allowed; }
  .btn-pause { background: var(--amber); color: #0f172a; }
  .btn-snap  { background: #0284c7; }
  .btn-fork  { background: var(--violet); }
  .btn-samp  { background: var(--teal); color: #082f49; }
  .btn-hot   { background: var(--indigo); width: 100%; margin-top: 6px; }

  .field { margin-bottom: 8px; }
  .field label { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 3px; font-weight: 600; }
  .field input, .field select {
    width: 100%; padding: 7px 9px; border-radius: 7px; border: 1px solid var(--border);
    background: #0f172a; color: var(--txt); font-size: 12.5px; font-family: inherit;
  }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(162px, 1fr));
    gap: 10px; margin-bottom: 14px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px;
  }
  .kpi .k-lbl { font-size: 10.5px; color: var(--muted); font-weight: 700; text-transform: uppercase; }
  .kpi .k-val { font-size: 18.5px; font-weight: 800; margin-top: 3px; font-family: 'JetBrains Mono', monospace; }
  .kpi .k-sub { font-size: 11px; color: var(--muted); margin-top: 2px; font-family: 'JetBrains Mono', monospace; }

  .charts-grid { display: grid; grid-template-columns: 1.45fr 1fr; gap: 14px; }
  @media (max-width: 1280px) { .charts-grid { grid-template-columns: 1fr; } }
  canvas { width: 100%; height: 268px; background: #0b1324; border-radius: 8px; border: 1px solid #1e293b; }

  .bar-row { margin-bottom: 7px; }
  .bar-hdr { display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 2px; font-weight: 600; }
  .bar-bg { height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; transition: width 0.25s; }

  .samples-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 1100px) { .samples-grid { grid-template-columns: 1fr; } }
  .sample-box {
    font-family: 'JetBrains Mono', monospace; font-size: 12px; background: #090e1a;
    border: 1px solid #1e293b; border-radius: 8px; padding: 11px; white-space: pre-wrap;
    min-height: 82px; max-height: 220px; overflow-y: auto; color: #e2e8f0;
  }

  table.ckpt-tbl { width: 100%; border-collapse: collapse; font-size: 11.5px; font-family: 'JetBrains Mono', monospace; }
  table.ckpt-tbl th { text-align: left; color: var(--muted); padding: 5px 6px; border-bottom: 1px solid var(--border); font-size: 10.5px; text-transform: uppercase; }
  table.ckpt-tbl td { padding: 5px 6px; border-bottom: 1px solid #1e293b; }
  .toast { font-size: 12px; color: #6ee7b7; min-height: 18px; margin-top: 6px; }
</style>
</head>
<body>
<div id="exit-banner"></div>
<header>
  <div class="brand">
    <h1>Galois-03 Runner Live HUD — Ephemeral Process-Bound Studio</h1>
    <p id="hdr-sub">In-Process Zero-Overhead Telemetry · Auto-Closes When Runner Exits · 2-Tier Plan-A × GOPA × Bi-UICE v0.4 × ARL</p>
  </div>
  <div class="badges">
    <span id="conn-badge" class="badge live">● LIVE SSE</span>
    <span id="wsd-badge" class="badge">WSD: -</span>
    <span id="gpu-badge" class="badge">GPU: -</span>
  </div>
</header>

<div class="lineage-strip">
  <div class="lineage-card">
    <div>
      <div class="lin-lbl">Preset · Stage · Isolated Run Dir</div>
      <div class="lin-val" id="lin-stage">-</div>
      <div class="lin-sub" id="lin-rundir">-</div>
    </div>
    <div>
      <div class="lin-lbl">Active Corpus · Provenance Fingerprint</div>
      <div class="lin-val" id="lin-corpus">-</div>
      <div class="lin-sub" id="lin-fp">-</div>
    </div>
    <div>
      <div style="display:flex;justify-content:space-between;align-items:baseline;">
        <span class="lin-lbl">Step &amp; Corpus Cursor Progress</span>
        <span class="lin-sub" id="lin-eta">ETA: -</span>
      </div>
      <div class="prog-bg"><div class="prog-fill" id="lin-prog" style="width:0%;"></div></div>
      <div class="lin-sub" id="lin-cursor" style="margin-top:4px;">Cursor: 0 B · Seen: 0 MiB</div>
    </div>
  </div>
</div>

<main>
  <section>
    <div class="card">
      <h2>Step-Boundary Runner Control</h2>
      <div class="btn-row">
        <button id="btn-pause" class="btn-pause" onclick="confirmPauseSave()">⏸ Save &amp; Stop</button>
        <button id="btn-snap" class="btn-snap" onclick="sendCmd('save_snapshot')">📸 Save Snapshot</button>
      </div>
      <div class="btn-row">
        <button id="btn-fork" class="btn-fork" onclick="forkDecay()">↘ Fork WSD Decay</button>
        <button id="btn-samp" class="btn-samp" onclick="triggerSampleNow()">🧪 Sample Next Step</button>
      </div>
      <div style="font-size:11.5px; color:var(--muted); margin-top:4px;" id="worker-msg">Connecting to live runner...</div>
      <div class="toast" id="toast"></div>
    </div>

    <div class="card">
      <h2>Live Hot-Knobs (Applied at Next Step)</h2>
      <div class="grid-2">
        <div class="field">
          <label>Base LR (RC-Muon/AdamW)</label>
          <input id="hk-lr" type="number" step="0.0001" value="0.0015"/>
        </div>
        <div class="field">
          <label>Loop Depth R (0=Auto)</label>
          <select id="hk-loops">
            <option value="0">0 (Auto R=2→3)</option>
            <option value="1">R = 1</option>
            <option value="2">R = 2</option>
            <option value="3">R = 3 (Default)</option>
            <option value="4">R = 4 (Deep)</option>
            <option value="6">R = 6 (Max)</option>
          </select>
        </div>
      </div>
      <div class="grid-2">
        <div class="field">
          <label>Training Objective</label>
          <select id="hk-mode">
            <option value="graft">Graft 1-Day (85% Causal → 15% Joint)</option>
            <option value="joint">Joint (Causal + BiBlock)</option>
            <option value="causal">Causal + GOPA Only</option>
            <option value="biblock">Bi-UICE Turbo Only</option>
          </select>
        </div>
        <div class="field">
          <label>WSD Phase Override</label>
          <select id="hk-phase">
            <option value="auto">Auto WSD Schedule</option>
            <option value="stable">Hold Stable</option>
            <option value="decay">Enter Cosine Decay</option>
          </select>
        </div>
      </div>
      <div class="grid-2">
        <div class="field">
          <label>Weight Decay</label>
          <input id="hk-wd" type="number" step="0.01" value="0.04"/>
        </div>
        <div class="field">
          <label>Grad Clip Norm</label>
          <input id="hk-clip" type="number" step="0.1" value="1.0"/>
        </div>
      </div>
      <div class="field">
        <label>Total Target Steps</label>
        <input id="hk-steps" type="number" step="500" value="2000"/>
      </div>
      <div class="field">
        <label>Live UTF-8 Sample Prompt</label>
        <input id="hk-prompt" type="text" value="日本語の階層型モデルは、"/>
      </div>
      <div class="field">
        <label>Bi-Block Suffix Anchor (Optional)</label>
        <input id="hk-anchor" type="text" value="を実現する。"/>
      </div>
      <button id="btn-hot" class="btn-hot" onclick="applyHotKnobs()">⚡ Apply Hot-Knobs Immediately</button>
    </div>

    <div class="card">
      <h2>Run Checkpoints (<span id="ckpt-count">0</span>)</h2>
      <div style="overflow-x:auto;">
        <table class="ckpt-tbl">
          <thead><tr><th>File</th><th>Step</th><th>MiB</th><th>Best Val</th></tr></thead>
          <tbody id="ckpt-tbody">
            <tr><td colspan="4" style="color:var(--muted);">No checkpoints written yet</td></tr>
          </tbody>
        </table>
      </div>
    </div>
  </section>

  <section>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="k-lbl">Step &amp; Schedule</div>
        <div class="k-val" id="k-step">0 / 0</div>
        <div class="k-sub" id="k-scale">Warm: - · Decay@: -</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">Causal Train / Val BPB</div>
        <div class="k-val" id="k-bpb">- / -</div>
        <div class="k-sub" id="k-lr">Best Val: - · LR: -</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">Bi-Block Turbo v0.4</div>
        <div class="k-val" id="k-bibpb">-</div>
        <div class="k-sub" id="k-sc">L_shortcut: -</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">GOPA Spin(4) &amp; Norm</div>
        <div class="k-val" id="k-lop">L_op: -</div>
        <div class="k-sub" id="k-sig">SIGReg: - · |g|: -</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">Throughput</div>
        <div class="k-val" id="k-speed">- KB/s</div>
        <div class="k-sub" id="k-tflops">- TFLOPS · - B/w</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">GPU VRAM &amp; Power</div>
        <div class="k-val" id="k-vram">- MiB</div>
        <div class="k-sub" id="k-pwr">- W · - °C · - kWh</div>
      </div>
    </div>

    <div class="charts-grid">
      <div class="card">
        <h2>Live BPB Trajectory <span id="chart-meta" style="font-size:11px;text-transform:none;font-weight:600;"></span></h2>
        <canvas id="bpb-canvas" width="780" height="268"></canvas>
      </div>

      <div class="card">
        <h2>Shared-Bank 4-Expert MoE &amp; GOPA Spin(4) Utilization</h2>
        <div class="bar-row">
          <div class="bar-hdr"><span>E1: MES-KV Fast (Episodic)</span><span id="e0-txt">25.0%</span></div>
          <div class="bar-bg"><div id="e0-bar" class="bar-fill" style="width:25%;background:var(--teal);"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-hdr"><span>E2: MES-KV Slow (Semantic)</span><span id="e1-txt">25.0%</span></div>
          <div class="bar-bg"><div id="e1-bar" class="bar-fill" style="width:25%;background:var(--indigo);"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-hdr"><span>E3: MES-TPR Fast (Delta Rel)</span><span id="e2-txt">25.0%</span></div>
          <div class="bar-bg"><div id="e2-bar" class="bar-fill" style="width:25%;background:var(--violet);"></div></div>
        </div>
        <div class="bar-row">
          <div class="bar-hdr"><span>E4: MES-TPR Slow (Overflow)</span><span id="e3-txt">25.0%</span></div>
          <div class="bar-bg"><div id="e3-bar" class="bar-fill" style="width:25%;background:var(--amber);"></div></div>
        </div>
        <div style="margin-top:11px;padding-top:9px;border-top:1px solid #1e293b;font-size:11.5px;">
          <div style="color:var(--muted);font-weight:700;margin-bottom:4px;">GOPA SPIN(4) ST 1-HOT MODE COMMITMENT (K_hyp = 4)</div>
          <div id="gopa-modes-row" style="font-family:'JetBrains Mono',monospace;font-size:12px;">M0: 25.0% | M1: 25.0% | M2: 25.0% | M3: 25.0%</div>
          <div style="color:var(--muted);font-weight:700;margin:8px 0 4px;">HELD-OUT STRIDED VAL BPB BY LOOP DEPTH (R = 1..4)</div>
          <div id="loop-bpb-row" style="font-family:'JetBrains Mono',monospace;font-size:12px;">R1: - | R2: - | R3: - | R4: -</div>
        </div>
      </div>
    </div>

    <div class="samples-grid">
      <div class="card">
        <h2>[Mode A] Causal Undo-Orbit Planned UTF-8 Preview</h2>
        <div class="sample-box" id="causal-sample-box">Waiting for first eval step or [🧪 Sample Next Step]...</div>
      </div>
      <div class="card">
        <h2>[Mode B] Suffix-Anchored 3+3 Phase-Cascade Parallel UTF-8</h2>
        <div class="sample-box" id="biblock-sample-box">Waiting for first eval step or [🧪 Sample Next Step]...</div>
      </div>
    </div>
  </section>
</main>

<script>
let hudOffline = false;
let syncedInitialKnobs = false;
let telemetryPoints = [];
let latestState = null;

function fmtBytes(b) {
  if (!b || b <= 0) return '0 B';
  if (b >= 1073741824) return (b / 1073741824).toFixed(2) + ' GiB';
  if (b >= 1048576) return (b / 1048576).toFixed(1) + ' MiB';
  if (b >= 1024) return (b / 1024).toFixed(1) + ' KiB';
  return b + ' B';
}

function fmtDuration(sec) {
  if (!isFinite(sec) || sec < 0) return '-';
  const s = Math.round(sec);
  const h = Math.floor(s / 3600);
  const m = Math.floor((s % 3600) / 60);
  const r = s % 60;
  if (h > 0) return h + 'h ' + m + 'm ' + r + 's';
  if (m > 0) return m + 'm ' + r + 's';
  return r + 's';
}

function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  setTimeout(() => { if (el.textContent === msg) el.textContent = ''; }, 4200);
}

function markHudClosed(cleanReason) {
  if (hudOffline) return;
  hudOffline = true;
  const banner = document.getElementById('exit-banner');
  banner.style.display = 'block';
  const cb = document.getElementById('conn-badge');
  if (cleanReason) {
    banner.className = '';
    banner.textContent = '✓ ランナー終了 (' + cleanReason + ') に伴い、付随 Live HUD サーバーは自動クローズしました（最終スナップショットを表示中）';
    cb.className = 'badge done';
    cb.textContent = '✓ RUNNER FINISHED (HUD CLOSED)';
  } else {
    banner.className = 'dropped';
    banner.textContent = '⏹ ランナープロセスの終了に伴い、付随 Live HUD サーバーが閉じました（最終受信スナップショットを表示中）';
    cb.className = 'badge offline';
    cb.textContent = '⏹ RUNNER EXITED';
  }
  for (const id of ['btn-pause', 'btn-snap', 'btn-fork', 'btn-samp', 'btn-hot']) {
    const b = document.getElementById(id);
    if (b) b.disabled = true;
  }
}

async function postJson(url, body) {
  if (hudOffline) return {ok: false, message: 'Runner already exited'};
  const res = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  return await res.json();
}

async function confirmPauseSave() {
  if (!confirm('現在のステップ完了後に latest.g03.ckpt (+ .meta.json) を保存してランナーを安全停止しますか？')) return;
  const r = await postJson('/api/command', {cmd: 'pause_and_save'});
  showToast(r.message || 'Queued graceful save & stop');
}

async function sendCmd(cmd) {
  const r = await postJson('/api/command', {cmd});
  showToast(r.message || ('Queued ' + cmd));
}

async function triggerSampleNow() {
  await applyHotKnobs(true);
  const r = await postJson('/api/command', {cmd: 'sample_now'});
  showToast(r.message || 'Queued live UTF-8 sample preview for next step');
}

async function forkDecay() {
  const stepsStr = prompt('現在の Stable trunk を保存して WSD Cosine Decay (+ Stage 1B Cooldown) に移行するステップ数:', '400');
  if (!stepsStr) return;
  const ds = parseInt(stepsStr, 10) || 400;
  const r = await postJson('/api/command', {cmd: 'fork_wsd_decay', decay_steps: ds});
  showToast(r.message || 'Queued WSD Decay Fork');
}

async function applyHotKnobs(silent) {
  const payload = {
    base_lr: parseFloat(document.getElementById('hk-lr').value || '0.0015'),
    weight_decay: parseFloat(document.getElementById('hk-wd').value || '0.04'),
    grad_clip: parseFloat(document.getElementById('hk-clip').value || '1.0'),
    active_loops: parseInt(document.getElementById('hk-loops').value || '0', 10),
    total_steps: parseInt(document.getElementById('hk-steps').value || '2000', 10),
    force_wsd_phase: document.getElementById('hk-phase').value,
    train_mode: document.getElementById('hk-mode').value,
    sample_prompt: document.getElementById('hk-prompt').value,
    sample_anchor: document.getElementById('hk-anchor').value
  };
  const r = await postJson('/api/knobs', payload);
  if (!silent) showToast(r.message || 'Hot-knobs updated');
}

function drawChart(pts, decayStartStep) {
  const cv = document.getElementById('bpb-canvas');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!pts || pts.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.font = '13px sans-serif';
    ctx.fillText('Step 1 の完了を待機中 — リアルタイム BPB 曲線をプロットします...', 24, H / 2);
    return;
  }
  const padL = 48, padR = 18, padT = 24, padB = 28;
  let minY = Infinity, maxY = -Infinity;
  const hasPostWarmup = pts.some(p => (p.train_bpb > 0 && p.train_bpb < 3.2) || (p.val_bpb != null && p.val_bpb < 3.2));
  const spikeCap = hasPostWarmup ? 4.2 : Infinity;
  for (const p of pts) {
    if (p.train_bpb != null && p.train_bpb > 0) {
      minY = Math.min(minY, p.train_bpb);
      if (p.train_bpb <= spikeCap) maxY = Math.max(maxY, p.train_bpb);
    }
    if (p.biblock_bpb != null && p.biblock_bpb > 0) {
      minY = Math.min(minY, p.biblock_bpb);
      if (p.biblock_bpb <= spikeCap) maxY = Math.max(maxY, p.biblock_bpb);
    }
    if (p.val_bpb != null && p.val_bpb > 0) {
      minY = Math.min(minY, p.val_bpb);
      if (p.val_bpb <= spikeCap) maxY = Math.max(maxY, p.val_bpb);
    }
  }
  if (!isFinite(minY)) return;
  if (!isFinite(maxY) || maxY <= minY) maxY = minY + 0.5;
  const spanY = Math.max(0.05, maxY - minY);
  minY = Math.max(0, minY - spanY * 0.08);
  maxY = maxY + spanY * 0.08;
  const minS = pts[0].step, maxS = Math.max(minS + 1, pts[pts.length - 1].step);

  const xOf = s => padL + ((s - minS) / (maxS - minS)) * (W - padL - padR);
  const yOf = v => {
    const raw = padT + (1.0 - (v - minY) / (maxY - minY)) * (H - padT - padB);
    return Math.max(padT, Math.min(H - padB, raw));
  };

  ctx.strokeStyle = '#1e293b';
  ctx.lineWidth = 1;
  ctx.fillStyle = '#94a3b8';
  ctx.font = '11px monospace';
  for (let i = 0; i <= 4; i++) {
    const val = minY + (maxY - minY) * (i / 4);
    const y = yOf(val);
    ctx.beginPath(); ctx.moveTo(padL, y); ctx.lineTo(W - padR, y); ctx.stroke();
    ctx.fillText(val.toFixed(2), 6, y + 4);
  }
  ctx.fillText('step ' + minS, padL, H - 8);
  const endLbl = 'step ' + pts[pts.length - 1].step;
  ctx.fillText(endLbl, W - padR - endLbl.length * 6.8, H - 8);

  if (decayStartStep && decayStartStep >= minS && decayStartStep <= maxS) {
    const dx = xOf(decayStartStep);
    ctx.save();
    ctx.strokeStyle = '#a855f7';
    ctx.setLineDash([4, 4]);
    ctx.beginPath(); ctx.moveTo(dx, padT); ctx.lineTo(dx, H - padB); ctx.stroke();
    ctx.fillStyle = '#d8b4fe';
    ctx.fillText('Cooldown@' + decayStartStep, Math.min(dx + 4, W - 115), padT + 12);
    ctx.restore();
  }

  const bpts = pts.filter(p => p.biblock_bpb != null && p.biblock_bpb > 0);
  if (bpts.length > 0) {
    ctx.strokeStyle = '#a855f7';
    ctx.lineWidth = 1.8;
    ctx.beginPath();
    bpts.forEach((p, idx) => {
      const x = xOf(p.step), y = yOf(p.biblock_bpb);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  const cpts = pts.filter(p => p.train_bpb != null && p.train_bpb > 0);
  if (cpts.length > 0) {
    ctx.strokeStyle = '#06b6d4';
    ctx.lineWidth = 2.0;
    ctx.beginPath();
    cpts.forEach((p, idx) => {
      const x = xOf(p.step), y = yOf(p.train_bpb);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  }

  const vpts = pts.filter(p => p.val_bpb != null && p.val_bpb > 0);
  if (vpts.length > 0) {
    ctx.strokeStyle = '#f59e0b';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    vpts.forEach((p, idx) => {
      const x = xOf(p.step), y = yOf(p.val_bpb);
      if (idx === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = '#f59e0b';
    for (const p of vpts) {
      ctx.beginPath(); ctx.arc(xOf(p.step), yOf(p.val_bpb), 3.3, 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.fillStyle = '#06b6d4'; ctx.fillText('━ Causal BPB', padL + 6, padT - 7);
  ctx.fillStyle = '#a855f7'; ctx.fillText('━ Bi-Block BPB', padL + 112, padT - 7);
  ctx.fillStyle = '#f59e0b'; ctx.fillText('● Heldout Val BPB', padL + 230, padT - 7);
}

function renderFullState(d) {
  latestState = d;
  const m = d.meta || {};
  const g = d.gpu || {};
  if (Array.isArray(d.telemetry)) {
    telemetryPoints = d.telemetry;
  } else if (d.point) {
    if (telemetryPoints.length === 0 || telemetryPoints[telemetryPoints.length - 1].step < d.point.step) {
      telemetryPoints.push(d.point);
    } else if (telemetryPoints[telemetryPoints.length - 1].step === d.point.step) {
      telemetryPoints[telemetryPoints.length - 1] = d.point;
    }
  }

  if (!syncedInitialKnobs && m.preset) {
    syncedInitialKnobs = true;
    if (m.base_lr) document.getElementById('hk-lr').value = String(m.base_lr);
    if (m.weight_decay != null) document.getElementById('hk-wd').value = String(m.weight_decay);
    if (m.grad_clip != null) document.getElementById('hk-clip').value = String(m.grad_clip);
    if (m.total_steps) document.getElementById('hk-steps').value = String(m.total_steps);
    if (m.train_mode) document.getElementById('hk-mode').value = m.train_mode;
    if (m.sample_prompt) document.getElementById('hk-prompt').value = m.sample_prompt;
    if (m.sample_anchor != null) document.getElementById('hk-anchor').value = m.sample_anchor;
  }

  if (!hudOffline) {
    const cb = document.getElementById('conn-badge');
    cb.className = 'badge live';
    cb.textContent = '● LIVE · PID ' + (m.pid || '-');
  }

  const wb = document.getElementById('wsd-badge');
  const ph = (m.wsd_phase || '-');
  wb.textContent = 'WSD: ' + ph.toUpperCase() + ' · ' + (m.train_mode || 'joint').toUpperCase() + ' · R=' + (m.active_loops || '-');
  wb.className = 'badge' + (ph === 'decay' ? ' decay' : '');

  document.getElementById('gpu-badge').textContent =
    (g.name || 'CUDA GPU') + ' · ' + (g.util_pct != null ? g.util_pct + '%' : '-');
  document.getElementById('worker-msg').textContent = m.message || '';

  const uM = m.unique_params ? (m.unique_params / 1e6).toFixed(2) + 'M' : '-';
  const eM = m.effective_params ? (m.effective_params / 1e6).toFixed(2) + 'M' : '-';
  const cdTag = m.cooldown_switched ? ' [HOT-SWAPPED COOLDOWN]' : '';
  document.getElementById('lin-stage').textContent =
    (m.preset || '-') + ' (' + uM + ' → ' + eM + ') · ' + (m.stage || '-') + cdTag;
  document.getElementById('lin-rundir').textContent =
    'dir: ' + (m.ckpt_dir || '-') + ' · git:' + (m.git_head || '-');

  const cBase = (m.active_corpus_path || '-').split('/').pop();
  const bsz = m.batch_size || 0;
  const mbsz = m.micro_batch_size || bsz;
  const bszTxt = (bsz > 0 && mbsz > 0 && mbsz < bsz)
    ? (bsz + ' [micro ' + mbsz + '×' + Math.ceil(bsz / mbsz) + ']')
    : String(bsz || '-');
  document.getElementById('lin-corpus').textContent =
    cBase + ' (' + fmtBytes(m.active_corpus_bytes || 0) + ') · batch=' + bszTxt + ' × seq=' + (m.seq_bytes || '-') + 'B';
  document.getElementById('lin-fp').textContent =
    'fp: ' + (m.active_corpus_fp || '-') + ' | val: ' + ((m.val_corpus_path || '-').split('/').pop());

  const step = m.step || 0;
  const tot = Math.max(1, m.total_steps || 1);
  const stepPct = Math.min(100, (step / tot) * 100);
  document.getElementById('lin-prog').style.width = stepPct.toFixed(2) + '%';

  const curPct = m.active_corpus_bytes > 0 ? ((m.dataset_cursor || 0) / m.active_corpus_bytes * 100).toFixed(2) + '%' : '-';
  document.getElementById('lin-cursor').textContent =
    'Step ' + stepPct.toFixed(1) + '% · Cursor: ' + fmtBytes(m.dataset_cursor || 0) + ' (' + curPct + ') · Total Seen: ' + fmtBytes(m.total_bytes_seen || 0);

  let etaTxt = 'ETA: -';
  if (telemetryPoints.length >= 2 && step < tot) {
    const p0 = telemetryPoints[Math.max(0, telemetryPoints.length - 12)];
    const p1 = telemetryPoints[telemetryPoints.length - 1];
    const ds = p1.step - p0.step;
    const dt = p1.elapsed_s - p0.elapsed_s;
    if (ds > 0 && dt > 0.001) {
      const sps = ds / dt;
      etaTxt = 'Elapsed: ' + fmtDuration(p1.elapsed_s) + ' · ETA: ' + fmtDuration((tot - step) / sps);
    }
  } else if (telemetryPoints.length >= 1) {
    etaTxt = 'Elapsed: ' + fmtDuration(telemetryPoints[telemetryPoints.length - 1].elapsed_s);
  }
  document.getElementById('lin-eta').textContent = etaTxt;

  document.getElementById('k-step').textContent = step + ' / ' + (m.total_steps || 0);
  document.getElementById('k-scale').textContent =
    'Warm: ' + (m.warmup_steps || 0) + ' · Decay@: ' + (m.decay_start_step || 0);

  if (g.mem_used_mib != null) {
    document.getElementById('k-vram').textContent = g.mem_used_mib + ' / ' + g.mem_total_mib + ' MiB';
    document.getElementById('k-pwr').textContent =
      (g.power_w || 0).toFixed(1) + ' W · ' + (g.temp_c || 0) + ' °C · ' + (g.est_kwh || 0).toFixed(4) + ' kWh';
  }

  if (Array.isArray(d.checkpoints)) {
    document.getElementById('ckpt-count').textContent = String(d.checkpoints.length);
    const tb = document.getElementById('ckpt-tbody');
    if (d.checkpoints.length === 0) {
      tb.innerHTML = '<tr><td colspan="4" style="color:var(--muted);">No checkpoints saved yet</td></tr>';
    } else {
      tb.innerHTML = d.checkpoints.map(c => {
        const bv = (c.best_val_bpb != null && c.best_val_bpb < 90) ? Number(c.best_val_bpb).toFixed(4) : '-';
        return '<tr><td>' + c.name + '</td><td>' + (c.step != null ? c.step : '-') +
               '</td><td>' + Number(c.size_mib || 0).toFixed(1) + '</td><td>' + bv + '</td></tr>';
      }).join('');
    }
  }

  const pts = telemetryPoints;
  document.getElementById('chart-meta').textContent = '(' + pts.length + ' pts)';
  if (pts.length > 0) {
    const last = pts[pts.length - 1];
    let lastVal = null, lastValLoops = null, lastCSamp = null, lastBSamp = null;
    for (let i = pts.length - 1; i >= 0; i--) {
      if (lastVal === null && pts[i].val_bpb != null) lastVal = pts[i].val_bpb;
      if (lastValLoops === null && pts[i].val_bpb_by_loop != null) lastValLoops = pts[i].val_bpb_by_loop;
      if (lastCSamp === null && pts[i].causal_sample != null) lastCSamp = pts[i].causal_sample;
      if (lastBSamp === null && pts[i].biblock_sample != null) lastBSamp = pts[i].biblock_sample;
    }
    const cStr = last.train_bpb > 0 ? last.train_bpb.toFixed(3) : '-';
    document.getElementById('k-bpb').textContent =
      cStr + ' / ' + (lastVal != null ? lastVal.toFixed(3) : '-');
    const bestV = (m.best_val_bpb != null && m.best_val_bpb < 90) ? Number(m.best_val_bpb).toFixed(4) : '-';
    document.getElementById('k-lr').textContent =
      'Best: ' + bestV + ' · LR: ' + Number(last.lr).toExponential(2);
    document.getElementById('k-bibpb').textContent =
      last.biblock_bpb > 0 ? (last.biblock_bpb.toFixed(3) + ' BPB') : '-';
    document.getElementById('k-sc').textContent =
      'L_shortcut: ' + Number(last.l_shortcut || 0).toFixed(4);
    document.getElementById('k-lop').textContent = 'L_op: ' + Number(last.l_op || 0).toFixed(3);
    document.getElementById('k-sig').textContent =
      'SIG: ' + Number(last.l_sigreg || 0).toFixed(4) + ' · |g|=' + Number(last.grad_norm || 0).toFixed(2);
    document.getElementById('k-speed').textContent = last.kb_per_sec.toFixed(1) + ' KB/s';
    document.getElementById('k-tflops').textContent =
      last.tflops.toFixed(2) + ' TFLOPS · ' + last.b_word.toFixed(2) + ' B/w';

    if (last.experts && last.experts.length === 4) {
      for (let e = 0; e < 4; e++) {
        const pct = (last.experts[e] * 100);
        document.getElementById('e' + e + '-txt').textContent = pct.toFixed(1) + '%';
        document.getElementById('e' + e + '-bar').style.width = Math.min(100, pct).toFixed(1) + '%';
      }
    }
    if (last.modes && last.modes.length === 4) {
      document.getElementById('gopa-modes-row').textContent =
        last.modes.map((mv, i) => 'M' + i + ': ' + (mv * 100).toFixed(1) + '%').join(' | ');
    }
    if (lastValLoops && lastValLoops.length === 4) {
      document.getElementById('loop-bpb-row').textContent =
        'R1: ' + lastValLoops[0].toFixed(3) + ' | R2: ' + lastValLoops[1].toFixed(3) +
        ' | R3: ' + lastValLoops[2].toFixed(3) + ' | R4: ' + lastValLoops[3].toFixed(3);
    }
    if (lastCSamp) document.getElementById('causal-sample-box').textContent = lastCSamp;
    if (lastBSamp) document.getElementById('biblock-sample-box').textContent = lastBSamp;
  }
  drawChart(pts, m.decay_start_step || 0);

  if (m.state === 'completed' || m.state === 'paused') {
    markHudClosed(m.state.toUpperCase());
  }
}

async function fetchInitialState() {
  try {
    const res = await fetch('/api/state', {cache: 'no-store'});
    if (!res.ok) throw new Error('HTTP ' + res.status);
    const d = await res.json();
    renderFullState(d);
  } catch (e) {
    if (latestState) markHudClosed(null);
  }
}

function connectSse() {
  if (typeof EventSource === 'undefined') {
    setInterval(fetchInitialState, 1500);
    return;
  }
  const es = new EventSource('/api/events');
  es.addEventListener('state', ev => {
    try { renderFullState(JSON.parse(ev.data)); } catch (_) {}
  });
  es.addEventListener('shutdown', ev => {
    try {
      const p = JSON.parse(ev.data);
      if (p && p.state) renderFullState(p);
      markHudClosed((p && p.reason) ? p.reason : 'COMPLETED');
    } catch (_) {
      markHudClosed('COMPLETED');
    }
    es.close();
  });
  es.onerror = async () => {
    if (hudOffline) { es.close(); return; }
    try {
      const r = await fetch('/health', {cache: 'no-store'});
      if (!r.ok) throw new Error('offline');
    } catch (_) {
      es.close();
      markHudClosed(null);
    }
  };
}

fetchInitialState().then(connectSse);
</script>
</body>
</html>
"#;
