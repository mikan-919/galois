//! Single-Page Embedded Web Studio GUI for `Galois-03` (Zero External Dependencies).

pub const STUDIO_G03_INDEX_HTML: &str = r#"<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Galois-03 Web Studio — 2-Tier Plan-A × GOPA Spin(4) × Bi-UICE Turbo v0.4 × ZBT</title>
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
    margin: 0; font-family: Inter, 'Noto Sans JP', -apple-system, BlinkMacSystemFont, sans-serif;
    background: var(--bg); color: var(--txt); line-height: 1.45;
  }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between;
    padding: 14px 22px; background: #0f172a; border-bottom: 1px solid var(--border); gap: 12px;
  }
  .brand h1 { margin: 0; font-size: 18px; font-weight: 800; letter-spacing: -0.01em; }
  .brand p { margin: 2px 0 0; font-size: 12px; color: var(--muted); }
  .badges { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
  .badge {
    padding: 5px 11px; border-radius: 999px; font-size: 12px; font-weight: 700;
    background: var(--panel-2); border: 1px solid var(--border);
  }
  .badge.running { background: rgba(16,185,129,0.16); border-color: var(--emerald); color: #6ee7b7; }
  .badge.paused { background: rgba(245,158,11,0.16); border-color: var(--amber); color: #fcd34d; }
  .badge.idle { background: rgba(148,163,184,0.15); border-color: var(--border); color: var(--muted); }

  main {
    display: grid; grid-template-columns: 370px 1fr; gap: 16px;
    padding: 16px 20px; max-width: 1680px; margin: 0 auto;
  }
  @media (max-width: 1100px) { main { grid-template-columns: 1fr; } }

  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 15px; margin-bottom: 14px;
  }
  .card h2 {
    margin: 0 0 11px; font-size: 12.5px; text-transform: uppercase; letter-spacing: 0.06em;
    color: var(--muted); display: flex; justify-content: space-between; align-items: center;
  }
  .btn-row { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; margin-bottom: 8px; }
  button {
    cursor: pointer; border: 1px solid transparent; border-radius: 8px;
    padding: 9px 12px; font-size: 12.5px; font-weight: 700; color: #fff;
    transition: opacity 0.15s, transform 0.05s;
  }
  button:hover { opacity: 0.92; }
  button:active { transform: translateY(1px); }
  .btn-start { background: var(--emerald); }
  .btn-pause { background: var(--amber); color: #0f172a; }
  .btn-fork  { background: var(--violet); }
  .btn-snap  { background: #0284c7; }
  .btn-hot   { background: var(--indigo); width: 100%; margin-top: 6px; }
  .btn-kill  { background: rgba(244,63,94,0.2); border-color: var(--rose); color: #fda4af; width: 100%; }

  .field { margin-bottom: 9px; }
  .field label { display: block; font-size: 11.5px; color: var(--muted); margin-bottom: 3px; font-weight: 600; }
  .field input, .field select {
    width: 100%; padding: 7px 9px; border-radius: 7px; border: 1px solid var(--border);
    background: #0f172a; color: var(--txt); font-size: 12.5px; font-family: inherit;
  }
  .grid-2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }

  .kpi-grid {
    display: grid; grid-template-columns: repeat(auto-fit, minmax(158px, 1fr));
    gap: 10px; margin-bottom: 14px;
  }
  .kpi {
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px; padding: 12px 14px;
  }
  .kpi .k-lbl { font-size: 11px; color: var(--muted); font-weight: 700; text-transform: uppercase; }
  .kpi .k-val { font-size: 19px; font-weight: 800; margin-top: 3px; font-family: 'JetBrains Mono', monospace; }
  .kpi .k-sub { font-size: 11px; color: var(--muted); margin-top: 2px; }

  .charts-grid { display: grid; grid-template-columns: 1.45fr 1fr; gap: 14px; }
  @media (max-width: 1280px) { .charts-grid { grid-template-columns: 1fr; } }
  canvas { width: 100%; height: 265px; background: #0b1324; border-radius: 8px; border: 1px solid #1e293b; }

  .bar-row { margin-bottom: 7px; }
  .bar-hdr { display: flex; justify-content: space-between; font-size: 11.5px; margin-bottom: 2px; font-weight: 600; }
  .bar-bg { height: 8px; background: #1e293b; border-radius: 999px; overflow: hidden; }
  .bar-fill { height: 100%; transition: width 0.25s; }

  .samples-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }
  @media (max-width: 1100px) { .samples-grid { grid-template-columns: 1fr; } }
  .sample-box {
    font-family: 'JetBrains Mono', monospace; font-size: 12px; background: #090e1a;
    border: 1px solid #1e293b; border-radius: 8px; padding: 11px; white-space: pre-wrap;
    min-height: 78px; color: #e2e8f0;
  }
  .toast { font-size: 12px; color: #6ee7b7; min-height: 18px; margin-top: 6px; }
</style>
</head>
<body>
<header>
  <div class="brand">
    <h1>Galois-03 Control Studio — 2-Tier Plan-A × GOPA Spin(4) × Bi-UICE Turbo v0.4 × ZBT</h1>
    <p>Process-Decoupled Zero-Dependency Supervisor (Pause Frees 100% of 16GB GPU VRAM) · Active-Byte Compacted BF16 · RC-Muon + WSD</p>
  </div>
  <div class="badges">
    <span id="st-badge" class="badge idle">STATE: IDLE</span>
    <span id="wsd-badge" class="badge">WSD: -</span>
    <span id="gpu-badge" class="badge">GPU: -</span>
  </div>
</header>

<main>
  <section>
    <div class="card">
      <h2>Worker Lifecycle &amp; VRAM Control</h2>
      <div class="btn-row">
        <button class="btn-start" onclick="startOrResume(false)">▶ Start / Resume</button>
        <button class="btn-pause" onclick="sendCmd('pause_and_save')">⏸ Pause &amp; Free VRAM</button>
      </div>
      <div class="btn-row">
        <button class="btn-fork" onclick="forkDecay()">↘ 1-Click WSD Decay Fork</button>
        <button class="btn-snap" onclick="sendCmd('save_snapshot')">📸 Save Ckpt Snapshot</button>
      </div>
      <button class="btn-kill" onclick="emergencyStop()">⏹ Force Stop Worker</button>
      <div style="font-size:11.5px; color:var(--muted); margin-top:6px;" id="worker-msg">Waiting for status...</div>
      <div class="toast" id="toast"></div>
    </div>

    <div class="card">
      <h2>Live Hot-Knobs (Next-Step Zero-Restart)</h2>
      <div class="grid-2">
        <div class="field">
          <label>Base LR (RC-Muon/AdamW)</label>
          <input id="hk-lr" type="number" step="0.0001" value="0.0015"/>
        </div>
        <div class="field">
          <label>Loop Depth R_M (0=Auto)</label>
          <select id="hk-loops">
            <option value="0">0 (Auto R=2→3 Non-Collapse)</option>
            <option value="1">R = 1 (Fast)</option>
            <option value="2">R = 2</option>
            <option value="3">R = 3 (Default)</option>
            <option value="4">R = 4 (Deep Think)</option>
            <option value="6">R = 6 (Max Ponder)</option>
          </select>
        </div>
      </div>
      <div class="grid-2">
        <div class="field">
          <label>Training Objective Mode</label>
          <select id="hk-mode">
            <option value="graft">Graft 1-Day (85% Causal → 15% Joint)</option>
            <option value="joint">Joint (Mode A + BiBlock v0.4)</option>
            <option value="causal">Mode A Only (Causal + GOPA)</option>
            <option value="biblock">Mode B Only (Bi-UICE Turbo v0.4)</option>
          </select>
        </div>
        <div class="field">
          <label>WSD Phase Override</label>
          <select id="hk-phase">
            <option value="auto">Auto WSD</option>
            <option value="stable">Hold Stable</option>
            <option value="decay">Cosine Decay</option>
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
        <input id="hk-steps" type="number" step="500" value="25000"/>
      </div>
      <div class="grid-2">
        <div class="field">
          <label>Live UTF-8 Sample Prompt</label>
          <input id="hk-prompt" type="text" value="日本語の階層型モデルは、"/>
        </div>
        <div class="field">
          <label>Bi-Block Suffix Anchor (Optional)</label>
          <input id="hk-anchor" type="text" value="を実現する。"/>
        </div>
      </div>
      <button class="btn-hot" onclick="applyHotKnobs()">⚡ Apply Hot-Knobs Immediately</button>
    </div>

    <div class="card">
      <h2>Launch Configuration (For New / Resume Run)</h2>
      <div class="grid-2">
        <div class="field">
          <label>Architecture Preset</label>
          <select id="cfg-preset" onchange="onPresetChange(this.value)">
            <option value="pro-385m">pro-385m (489.2M → 1130.3M Eff)</option>
            <option value="base-145m">base-145m (197.0M → 421.2M Eff)</option>
            <option value="gate-48m">gate-48m (62.5M → 134.2M Eff)</option>
            <option value="mini-8m" selected>mini-8m (11.26M → 23.15M Eff · Chinchilla)</option>
            <option value="micro">micro-gradcheck (0.58M Debug)</option>
          </select>
        </div>
        <div class="field">
          <label>Batch × Seq Bytes</label>
          <div class="grid-2">
            <input id="cfg-bsz" type="number" value="12" title="Batch Size"/>
            <input id="cfg-seq" type="number" value="1024" title="Seq Bytes"/>
          </div>
        </div>
      </div>
      <div class="field">
        <label>Checkpoint Directory</label>
        <input id="cfg-ckpt" type="text" value="checkpoints_galois_03/studio_run"/>
      </div>
      <div class="field">
        <label>Train UTF-8 Corpus Path</label>
        <input id="cfg-train" type="text" value="data/flagship/galois02_high_density_mix_train.utf8"/>
      </div>
      <button class="btn-hot" style="background:#334155;" onclick="startOrResume(true)">↻ Start Fresh Run (Ignore Existing Ckpt)</button>
    </div>
  </section>

  <section>
    <div class="kpi-grid">
      <div class="kpi">
        <div class="k-lbl">Step &amp; Progress</div>
        <div class="k-val" id="k-step">0 / 0</div>
        <div class="k-sub" id="k-scale">Preset: -</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">Causal Train / Val BPB</div>
        <div class="k-val" id="k-bpb">- / -</div>
        <div class="k-sub" id="k-lr">LR: -</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">Bi-Block Turbo v0.4 BPB</div>
        <div class="k-val" id="k-bibpb">-</div>
        <div class="k-sub" id="k-sc">L_shortcut: -</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">GOPA Spin(4) Operators</div>
        <div class="k-val" id="k-lop">L_op: -</div>
        <div class="k-sub" id="k-sig">SIGReg: -</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">Throughput &amp; Word Rate</div>
        <div class="k-val" id="k-speed">- KB/s</div>
        <div class="k-sub" id="k-tflops">- TFLOPS · - B/word</div>
      </div>
      <div class="kpi">
        <div class="k-lbl">RTX VRAM &amp; Power</div>
        <div class="k-val" id="k-vram">- MiB</div>
        <div class="k-sub" id="k-pwr">- W · - °C · - kWh</div>
      </div>
    </div>

    <div class="charts-grid">
      <div class="card">
        <h2>Dual-Mode BPB Trajectory (Causal + Bi-UICE Turbo v0.4 + Strided Val)</h2>
        <canvas id="bpb-canvas" width="760" height="265"></canvas>
      </div>

      <div class="card">
        <h2>Shared-Bank 4-Expert MoE &amp; GOPA Spin(4) K=4 Mode Utilization</h2>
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
          <div style="color:var(--muted);font-weight:700;margin:8px 0 4px;">STRIDED VAL BPB BY LOOP DEPTH (R = 1..4)</div>
          <div id="loop-bpb-row" style="font-family:'JetBrains Mono',monospace;font-size:12px;">R1: - | R2: - | R3: - | R4: -</div>
        </div>
      </div>
    </div>

    <div class="samples-grid">
      <div class="card">
        <h2>[Mode A] Causal Undo-Orbit Planned UTF-8 Preview</h2>
        <div class="sample-box" id="causal-sample-box">Start or resume a worker to stream ReversibleSharedBank orbit-planned UTF-8 completions...</div>
      </div>
      <div class="card">
        <h2>[Mode B] Suffix-Anchored 3+3 Phase-Cascade Parallel UTF-8</h2>
        <div class="sample-box" id="biblock-sample-box">Start or resume a worker to stream Zero-AR Parallel Bi-Block UTF-8 completions...</div>
      </div>
    </div>
  </section>
</main>

<script>
function showToast(msg) {
  const el = document.getElementById('toast');
  el.textContent = msg;
  setTimeout(() => { if (el.textContent === msg) el.textContent = ''; }, 4000);
}

async function postJson(url, body) {
  const res = await fetch(url, {
    method: 'POST',
    headers: {'Content-Type': 'application/json'},
    body: JSON.stringify(body)
  });
  return await res.json();
}

async function startOrResume(fresh) {
  const payload = {
    preset: document.getElementById('cfg-preset').value,
    batch_size: parseInt(document.getElementById('cfg-bsz').value || '12', 10),
    seq_bytes: parseInt(document.getElementById('cfg-seq').value || '1024', 10),
    total_steps: parseInt(document.getElementById('hk-steps').value || '25000', 10),
    base_lr: parseFloat(document.getElementById('hk-lr').value || '0.0015'),
    weight_decay: parseFloat(document.getElementById('hk-wd').value || '0.04'),
    grad_clip: parseFloat(document.getElementById('hk-clip').value || '1.0'),
    active_loops: parseInt(document.getElementById('hk-loops').value || '0', 10),
    train_mode: document.getElementById('hk-mode').value,
    ckpt_dir: document.getElementById('cfg-ckpt').value,
    train_corpus: document.getElementById('cfg-train').value,
    fresh: !!fresh
  };
  const r = await postJson('/api/start', payload);
  showToast(r.message || 'Launched Galois-03 GPU worker');
  pollState();
}

function onPresetChange(preset) {
  const bszEl = document.getElementById('cfg-bsz');
  const seqEl = document.getElementById('cfg-seq');
  const stpEl = document.getElementById('hk-steps');
  if (preset === 'pro-385m') { bszEl.value = '4'; seqEl.value = '1024'; stpEl.value = '150000'; }
  else if (preset === 'base-145m') { bszEl.value = '6'; seqEl.value = '1024'; stpEl.value = '120000'; }
  else if (preset === 'gate-48m') { bszEl.value = '8'; seqEl.value = '1024'; stpEl.value = '60000'; }
  else if (preset === 'mini-8m') { bszEl.value = '12'; seqEl.value = '1024'; stpEl.value = '25000'; }
  else { bszEl.value = '8'; seqEl.value = '512'; stpEl.value = '1000'; }
}

async function sendCmd(cmd) {
  const r = await postJson('/api/command', {cmd});
  showToast(r.message || ('Sent ' + cmd));
  pollState();
}

async function forkDecay() {
  const stepsStr = prompt('WSD Cosine Decay steps to fork from current Stable trunk:', '200');
  if (!stepsStr) return;
  const ds = parseInt(stepsStr, 10) || 200;
  const r = await postJson('/api/command', {cmd: 'fork_wsd_decay', decay_steps: ds});
  showToast(r.message || 'Forked WSD decay');
  pollState();
}

async function emergencyStop() {
  const r = await postJson('/api/stop_force', {});
  showToast(r.message || 'Stopped worker');
  pollState();
}

async function applyHotKnobs() {
  const payload = {
    base_lr: parseFloat(document.getElementById('hk-lr').value || '0.0015'),
    weight_decay: parseFloat(document.getElementById('hk-wd').value || '0.04'),
    grad_clip: parseFloat(document.getElementById('hk-clip').value || '1.0'),
    active_loops: parseInt(document.getElementById('hk-loops').value || '0', 10),
    total_steps: parseInt(document.getElementById('hk-steps').value || '25000', 10),
    force_wsd_phase: document.getElementById('hk-phase').value,
    train_mode: document.getElementById('hk-mode').value,
    sample_prompt: document.getElementById('hk-prompt').value,
    sample_anchor: document.getElementById('hk-anchor').value
  };
  const r = await postJson('/api/knobs', payload);
  showToast(r.message || 'Hot-knobs updated');
}

function drawChart(pts) {
  const cv = document.getElementById('bpb-canvas');
  const ctx = cv.getContext('2d');
  const W = cv.width, H = cv.height;
  ctx.clearRect(0, 0, W, H);
  if (!pts || pts.length === 0) {
    ctx.fillStyle = '#64748b';
    ctx.font = '13px sans-serif';
    ctx.fillText('No telemetry points yet — start training to plot live Causal & Bi-Block BPB.', 24, H / 2);
    return;
  }
  const padL = 48, padR = 18, padT = 22, padB = 28;
  let minY = Infinity, maxY = -Infinity;
  const hasPostWarmup = pts.some(p => (p.train_bpb > 0 && p.train_bpb < 3.0) || (p.val_bpb != null && p.val_bpb < 3.0));
  const spikeCap = hasPostWarmup ? 3.8 : Infinity;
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

  // Bi-Block Parallel BPB (violet)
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

  // Causal Train BPB (cyan)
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

  // Strided Val BPB (amber)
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
      ctx.beginPath(); ctx.arc(xOf(p.step), yOf(p.val_bpb), 3.2, 0, Math.PI * 2); ctx.fill();
    }
  }
  ctx.fillStyle = '#06b6d4'; ctx.fillText('━ Causal BPB', padL + 8, padT - 6);
  ctx.fillStyle = '#a855f7'; ctx.fillText('━ Bi-Block Turbo BPB', padL + 115, padT - 6);
  ctx.fillStyle = '#f59e0b'; ctx.fillText('● Strided Val BPB', padL + 275, padT - 6);
}

async function pollState() {
  try {
    const res = await fetch('/api/state');
    const d = await res.json();
    const w = d.worker || {};
    const g = d.gpu || {};
    const pts = d.telemetry || [];
    const lc = d.launch_cfg || null;
    if (!window._syncedLaunch && (lc || w.preset)) {
      window._syncedLaunch = true;
      if (lc) {
        if (lc.preset) document.getElementById('cfg-preset').value = lc.preset;
        if (lc.batch_size) document.getElementById('cfg-bsz').value = String(lc.batch_size);
        if (lc.seq_bytes) document.getElementById('cfg-seq').value = String(lc.seq_bytes);
        if (lc.total_steps) document.getElementById('hk-steps').value = String(lc.total_steps);
        if (lc.base_lr) document.getElementById('hk-lr').value = String(lc.base_lr);
        if (lc.train_mode) document.getElementById('hk-mode').value = lc.train_mode;
        if (lc.ckpt_dir) document.getElementById('cfg-ckpt').value = lc.ckpt_dir;
        if (lc.train_corpus) document.getElementById('cfg-train').value = lc.train_corpus;
      } else if (w.total_steps) {
        document.getElementById('hk-steps').value = String(w.total_steps);
      }
    }

    const st = (w.state || 'idle').toLowerCase();
    const sb = document.getElementById('st-badge');
    sb.textContent = 'STATE: ' + st.toUpperCase() + (w.pid ? (' (PID ' + w.pid + ')') : '');
    sb.className = 'badge ' + (st === 'running' ? 'running' : (st === 'paused' ? 'paused' : 'idle'));

    document.getElementById('wsd-badge').textContent =
      'WSD: ' + (w.wsd_phase || '-') + ' · ' + (w.train_mode || 'joint').toUpperCase() + ' · R=' + (w.active_loops || '-');
    document.getElementById('gpu-badge').textContent =
      (g.name || 'GPU') + ' · ' + (g.util_pct != null ? g.util_pct + '%' : '-');
    document.getElementById('worker-msg').textContent = w.message || '';

    document.getElementById('k-step').textContent = (w.step || 0) + ' / ' + (w.total_steps || 0);
    const uM = w.unique_params ? (w.unique_params / 1e6).toFixed(2) + 'M' : '-';
    const eM = w.effective_params ? (w.effective_params / 1e6).toFixed(2) + 'M' : '-';
    document.getElementById('k-scale').textContent = (w.preset || '-') + ' (' + uM + ' → ' + eM + ' Eff)';

    if (g.mem_used_mib != null) {
      document.getElementById('k-vram').textContent = g.mem_used_mib + ' / ' + g.mem_total_mib + ' MiB';
      document.getElementById('k-pwr').textContent =
        (g.power_w || 0).toFixed(1) + ' W · ' + (g.temp_c || 0) + ' °C · ' + (g.est_kwh || 0).toFixed(4) + ' kWh';
    }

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
      document.getElementById('k-lr').textContent =
        'LR: ' + Number(last.lr).toExponential(2) + ' · |g|=' + Number(last.grad_norm).toFixed(2);
      document.getElementById('k-bibpb').textContent =
        last.biblock_bpb > 0 ? (last.biblock_bpb.toFixed(3) + ' BPB') : '-';
      document.getElementById('k-sc').textContent =
        'L_shortcut: ' + Number(last.l_shortcut || 0).toFixed(4);
      document.getElementById('k-lop').textContent = 'L_op: ' + Number(last.l_op || 0).toFixed(3);
      document.getElementById('k-sig').textContent = 'SIGReg: ' + Number(last.l_sigreg || 0).toFixed(4);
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
          last.modes.map((m, i) => 'M' + i + ': ' + (m * 100).toFixed(1) + '%').join(' | ');
      }
      if (lastValLoops && lastValLoops.length === 4) {
        document.getElementById('loop-bpb-row').textContent =
          'R1: ' + lastValLoops[0].toFixed(3) + ' | R2: ' + lastValLoops[1].toFixed(3) +
          ' | R3: ' + lastValLoops[2].toFixed(3) + ' | R4: ' + lastValLoops[3].toFixed(3);
      }
      if (lastCSamp) document.getElementById('causal-sample-box').textContent = lastCSamp;
      if (lastBSamp) document.getElementById('biblock-sample-box').textContent = lastBSamp;
    }
    drawChart(pts);
  } catch (e) {
    console.error(e);
  }
}

setInterval(pollState, 1500);
pollState();
</script>
</body>
</html>
"#;
