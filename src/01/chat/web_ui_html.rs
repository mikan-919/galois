#[allow(unused_imports)]
use super::*;

pub(crate) const CHAT_HTML: &str = r#"<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Galois Waterfall-Council v3.2-1M (8x8 Swarm) Chat Studio</title>
<style>
  :root {
    --bg: #090b10;
    --panel: #11151f;
    --panel2: #171c29;
    --border: #252d40;
    --text: #e8ecf4;
    --muted: #8f9bb3;
    --accent: #6ee7b7;
    --accent2: #60a5fa;
    --user-bg: #1e3a5f;
    --bot-bg: #151b28;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0;
    background: var(--bg);
    color: var(--text);
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", "Hiragino Sans", "Noto Sans JP", sans-serif;
    height: 100vh;
    display: flex;
    flex-direction: column;
  }
  header {
    padding: 12px 20px;
    background: var(--panel);
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
  }
  .title-wrap { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .title { font-weight: 700; font-size: 16px; letter-spacing: 0.2px; }
  .badge {
    font-size: 12px;
    padding: 3px 9px;
    border-radius: 999px;
    background: rgba(110, 231, 183, 0.12);
    color: var(--accent);
    border: 1px solid rgba(110, 231, 183, 0.3);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  .badge-blue {
    background: rgba(96, 165, 250, 0.12);
    color: var(--accent2);
    border-color: rgba(96, 165, 250, 0.3);
  }
  .layout {
    flex: 1;
    display: grid;
    grid-template-columns: 330px 1fr;
    min-height: 0;
  }
  @media (max-width: 860px) {
    .layout { grid-template-columns: 1fr; }
    .sidebar { max-height: 230px; border-right: none; border-bottom: 1px solid var(--border); }
  }
  .sidebar {
    background: var(--panel);
    border-right: 1px solid var(--border);
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 12px;
    overflow-y: auto;
  }
  .side-label {
    font-size: 12px;
    font-weight: 600;
    color: var(--muted);
    display: flex;
    justify-content: space-between;
    align-items: center;
  }
  textarea.doc-box {
    width: 100%;
    min-height: 120px;
    resize: vertical;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px;
    font-size: 13px;
    line-height: 1.55;
  }
  textarea.doc-box:focus, textarea.chat-input:focus {
    outline: none;
    border-color: var(--accent2);
  }
  .ctrl-group {
    background: var(--panel2);
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 8px;
  }
  .ctrl-row {
    display: flex;
    flex-direction: column;
    gap: 3px;
    font-size: 12px;
  }
  .ctrl-head {
    display: flex;
    justify-content: space-between;
    color: var(--muted);
  }
  .ctrl-val {
    color: var(--text);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  input[type="range"] { width: 100%; accent-color: var(--accent2); }
  .preset-list { display: flex; flex-direction: column; gap: 6px; }
  button.chip {
    text-align: left;
    background: var(--panel2);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 8px 10px;
    font-size: 12px;
    cursor: pointer;
    transition: border-color 0.15s, background 0.15s;
  }
  button.chip:hover { border-color: var(--accent2); background: #1d2436; }
  .main-pane {
    display: flex;
    flex-direction: column;
    min-height: 0;
  }
  .messages {
    flex: 1;
    overflow-y: auto;
    padding: 18px 22px;
    display: flex;
    flex-direction: column;
    gap: 14px;
  }
  .empty-hint {
    margin: auto;
    max-width: 560px;
    text-align: center;
    color: var(--muted);
    font-size: 13.5px;
    line-height: 1.75;
  }
  .msg {
    max-width: 85%;
    padding: 11px 14px;
    border-radius: 12px;
    font-size: 14px;
    line-height: 1.65;
    white-space: pre-wrap;
    word-break: break-word;
  }
  .msg.user {
    align-self: flex-end;
    background: var(--user-bg);
    border: 1px solid rgba(96, 165, 250, 0.35);
  }
  .msg.bot {
    align-self: flex-start;
    background: var(--bot-bg);
    border: 1px solid var(--border);
  }
  .meta {
    margin-top: 7px;
    padding-top: 6px;
    border-top: 1px solid rgba(255,255,255,0.07);
    font-size: 11px;
    color: var(--muted);
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
  }
  details.swarm-box {
    margin-top: 8px;
    background: rgba(9, 11, 16, 0.65);
    border: 1px solid var(--border);
    border-radius: 7px;
    padding: 6px 10px;
    font-size: 11.5px;
    color: var(--muted);
  }
  details.swarm-box summary {
    cursor: pointer;
    color: var(--accent2);
    font-weight: 600;
    user-select: none;
  }
  .swarm-sec {
    margin-top: 7px;
    display: flex;
    flex-direction: column;
    gap: 4px;
    font-family: ui-monospace, SFMono-Regular, Menlo, monospace;
    line-height: 1.45;
  }
  .swarm-win { color: var(--accent); font-weight: 600; }
  .quick-bar {
    padding: 6px 18px 0 18px;
    display: flex;
    gap: 7px;
    flex-wrap: wrap;
  }
  .quick-btn {
    background: var(--panel2);
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 4px 11px;
    font-size: 12px;
    cursor: pointer;
  }
  .quick-btn:hover { color: var(--text); border-color: var(--accent); }
  .composer {
    padding: 10px 18px 14px 18px;
    display: flex;
    gap: 10px;
    align-items: flex-end;
    border-top: 1px solid var(--border);
    background: var(--panel);
  }
  textarea.chat-input {
    flex: 1;
    background: var(--bg);
    color: var(--text);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 10px 12px;
    font-size: 14px;
    line-height: 1.5;
    resize: none;
    height: 46px;
    max-height: 130px;
  }
  button.send-btn {
    background: var(--accent);
    color: #062118;
    border: none;
    border-radius: 10px;
    padding: 0 18px;
    height: 46px;
    font-weight: 700;
    font-size: 14px;
    cursor: pointer;
  }
  button.send-btn:disabled { opacity: 0.45; cursor: not-allowed; }
  button.clear-btn {
    background: transparent;
    color: var(--muted);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 0 13px;
    height: 46px;
    font-size: 13px;
    cursor: pointer;
  }
  button.clear-btn:hover { color: var(--text); border-color: #ef4444; }
</style>
</head>
<body>
<header>
  <div class="title-wrap">
    <span class="title">Waterfall-Council v3.2-1M (8-Clone × 8-Seat Waterfall Swarm)</span>
    <span class="badge" id="param-badge">989,802 alloc / 983,658 active (&lt; 993,905)</span>
    <span class="badge badge-blue" id="bpb-badge">8台同一重みスワーム · 自動ローカル検索 Seats 1..7</span>
  </div>
</header>

<div class="layout">
  <aside class="sidebar">
    <div class="side-label">
      <span>手動参考テキスト (空欄なら自動検索!)</span>
      <span class="ctrl-val" id="doc-count">自動検索モード</span>
    </div>
    <textarea id="doc-box" class="doc-box" style="min-height:110px;" placeholder="空欄のままでOK！ローカル日本語知識ベースから自動で Seats 1..7 に参考文が装填されます。"></textarea>

    <div class="ctrl-group">
      <div class="ctrl-row">
        <div class="ctrl-head"><span>🐝 スワーム台数 (Swarm Clones B)</span><span class="ctrl-val" id="swarm-val">8 台並列</span></div>
        <input type="range" id="swarm-slider" min="1" max="32" step="1" value="8" />
      </div>
      <div class="ctrl-row">
        <div class="ctrl-head"><span>Council PMI λ (Real - Mute)</span><span class="ctrl-val" id="pmi-val">0.00</span></div>
        <input type="range" id="pmi-slider" min="0" max="0.25" step="0.02" value="0.00" />
      </div>
      <div class="ctrl-row">
        <div class="ctrl-head"><span>Adaptive Early-Exit τ (U_j)</span><span class="ctrl-val" id="tau-val">0.00 (全席)</span></div>
        <input type="range" id="tau-slider" min="0" max="0.25" step="0.05" value="0.00" />
      </div>
      <div class="ctrl-row">
        <div class="ctrl-head"><span>最大生成バイト数</span><span class="ctrl-val" id="max-val">420 B</span></div>
        <input type="range" id="max-slider" min="144" max="864" step="48" value="420" />
      </div>
    </div>

    <div class="side-label"><span>ワンクリック検証プリセット</span></div>
    <div class="preset-list">
      <button class="chip" onclick="loadPreset('hello')">👋 日常会話：「こんにちは！元気ですか？」</button>
      <button class="chip" onclick="loadPreset('seasons')">🌸 一般知識：「日本の四季の特徴を教えて」</button>
      <button class="chip" onclick="loadPreset('benelli')">🏍️ 手動記事読解：ベネリ＆マン島TTレース</button>
    </div>
  </aside>

  <section class="main-pane">
    <div class="messages" id="messages">
      <div class="empty-hint" id="empty-hint">
        <strong>再学習ゼロ・同一モデル（989,802 params &lt; 993,905）の 8台並列 × 8席ウォーターフォール合議</strong> が稼働中です。<br/>
        質問を投げると、ローカル知識ベースから自動で <code>Seats 1..7</code> が装填され、8台のクローンが1回のGPUバッチで並列推論・合議して返答します。<br/>
        各返答の下にある「🌊 8-Seat Waterfall &amp; 8-Clone Swarm 合議詳細」を開くと裏側の全席・全クローン出力を確認できます。
      </div>
    </div>

    <div class="quick-bar">
      <button class="quick-btn" onclick="quickSend('もう少し詳しく教えてください。')">↳ もう少し詳しく教えてください。</button>
      <button class="quick-btn" onclick="quickSend('ここまでの要点だけを短くまとめてください。')">↳ ここまでの要点だけを短くまとめて。</button>
      <button class="quick-btn" onclick="quickSend('ありがとう！とてもわかりやすかったです。')">↳ ありがとう！</button>
    </div>

    <div class="composer">
      <textarea id="chat-input" class="chat-input" placeholder="日本語でメッセージを入力… (Enterで送信 / Shift+Enterで改行、IME変換確定のEnterでは誤送信しません)"></textarea>
      <button class="send-btn" id="send-btn" onclick="sendChat()">送信</button>
      <button class="clear-btn" onclick="clearChat()">履歴クリア</button>
    </div>
  </section>
</div>

<script>
  const historyPairs = [];
  const msgEl = document.getElementById('messages');
  const inputEl = document.getElementById('chat-input');
  const docEl = document.getElementById('doc-box');
  const sendBtn = document.getElementById('send-btn');

  function updateDocBadge() {
    const t = docEl.value.trim();
    if (!t) {
      document.getElementById('doc-count').textContent = '自動検索モード';
      return;
    }
    const bytes = new TextEncoder().encode(t).length;
    const seats = Math.min(5, Math.max(1, Math.ceil(bytes / 170)));
    document.getElementById('doc-count').textContent = `手動 ${bytes} B (~${seats} Seats)`;
  }
  docEl.addEventListener('input', updateDocBadge);

  let kbPassages = 0;
  let valBpbStr = '1.2007';

  function refreshHeaderSwarmBadge() {
    const n = Number(document.getElementById('swarm-slider').value);
    document.getElementById('bpb-badge').textContent =
      `${n === 1 ? '1台 (単騎)' : n + '台スワーム'} · KB ${kbPassages.toLocaleString()}件 · Val BPB ${valBpbStr}`;
  }

  document.getElementById('swarm-slider').addEventListener('input', e => {
    const v = Number(e.target.value);
    document.getElementById('swarm-val').textContent = v === 1 ? '1 台 (単騎)' : `${v} 台並列`;
    refreshHeaderSwarmBadge();
  });
  document.getElementById('pmi-slider').addEventListener('input', e => {
    document.getElementById('pmi-val').textContent = Number(e.target.value).toFixed(2);
  });
  document.getElementById('tau-slider').addEventListener('input', e => {
    const v = Number(e.target.value);
    document.getElementById('tau-val').textContent = v === 0 ? '0.00 (全席)' : v.toFixed(2);
  });
  document.getElementById('max-slider').addEventListener('input', e => {
    document.getElementById('max-val').textContent = `${e.target.value} B`;
  });

  inputEl.addEventListener('keydown', e => {
    if (e.key === 'Enter' && !e.shiftKey && !e.isComposing && e.keyCode !== 229) {
      e.preventDefault();
      sendChat();
    }
  });

  fetch('/api/info').then(r => r.json()).then(info => {
    if (info && info.allocated_params) {
      kbPassages = info.kb_passages || 0;
      valBpbStr = Number(info.val_bpb).toFixed(4);
      document.getElementById('param-badge').textContent =
        `${info.allocated_params.toLocaleString()} alloc / ${info.active_params.toLocaleString()} active (< 993,905)`;
      refreshHeaderSwarmBadge();
    }
  }).catch(() => {});

  function appendBubble(role, text) {
    const hint = document.getElementById('empty-hint');
    if (hint) hint.remove();
    const div = document.createElement('div');
    div.className = `msg ${role}`;
    div.textContent = text;
    msgEl.appendChild(div);
    msgEl.scrollTop = msgEl.scrollHeight;
    return div;
  }

  function clearChat() {
    historyPairs.length = 0;
    msgEl.innerHTML = '<div class="empty-hint" id="empty-hint">会話履歴をクリアしました。挨拶でも質問でもどうぞ！</div>';
  }

  function quickSend(q) {
    inputEl.value = q;
    sendChat();
  }

  function loadPreset(kind) {
    docEl.value = '';
    if (kind === 'hello') {
      clearChat();
      inputEl.value = 'こんにちは！元気ですか？';
    } else if (kind === 'seasons') {
      clearChat();
      inputEl.value = '日本の四季の特徴を教えてください。';
    } else if (kind === 'benelli') {
      clearChat();
      docEl.value = 'ベネリは創業から100年以上の歴史を持つ、イタリアのバイクメーカーです。1911年に修理工場として創業し、1920年には自社製の単気筒エンジンを発売しました。\nその後、マン島TTレースでチャンピオンとなるなど、レースで優秀な成績を収めていましたが、第2次世界大戦の影響から戦後の1949年までバイクを生産できない時期が生じました。';
      inputEl.value = '参考テキストによれば、レースにはどのような特徴や内容がありますか？';
    }
    updateDocBadge();
    inputEl.focus();
  }

  async function sendChat() {
    const prompt = inputEl.value.trim();
    if (!prompt || sendBtn.disabled) return;
    inputEl.value = '';
    sendBtn.disabled = true;

    const nClones = Number(document.getElementById('swarm-slider').value);
    appendBubble('user', prompt);
    const pending = appendBubble('bot', `${nClones}台スワーム × ウォーターフォール合議中...`);

    const packed = historyPairs.map(([u, a]) => `${u}\u001f${a}`).join('\u001e');
    const payload = {
      prompt,
      doc_text: docEl.value.trim(),
      history_packed: packed,
      swarm_clones: nClones,
      pmi_lambda: Number(document.getElementById('pmi-slider').value),
      early_exit_tau: Number(document.getElementById('tau-slider').value),
      max_bytes: Number(document.getElementById('max-slider').value),
    };

    try {
      const res = await fetch('/api/chat', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(payload),
      });
      const data = await res.json();
      if (data.error) {
        pending.textContent = `エラー: ${data.error}`;
      } else {
        pending.textContent = data.reply || '(空応答)';
        const scUsed = data.swarm_clones || nClones;

        if (Array.isArray(data.seats) || Array.isArray(data.clones)) {
          const det = document.createElement('details');
          det.className = 'swarm-box';
          const sum = document.createElement('summary');
          sum.textContent = `🌊 Waterfall (${(data.seats || []).length}席) & ${scUsed}-Clone Swarm 合議詳細 (Winner: Clone #${data.winning_clone})`;
          det.appendChild(sum);

          const s1 = document.createElement('div');
          s1.className = 'swarm-sec';
          (data.seats || []).forEach(st => {
            const line = document.createElement('div');
            line.textContent = `• ${st}`;
            s1.appendChild(line);
          });
          det.appendChild(s1);

          const s2 = document.createElement('div');
          s2.className = 'swarm-sec';
          s2.style.borderTop = '1px solid #252d40';
          s2.style.paddingTop = '6px';
          (data.clones || []).forEach(cl => {
            const line = document.createElement('div');
            if (cl.clone === data.winning_clone) line.className = 'swarm-win';
            line.textContent = `[Clone #${cl.clone} | score=${Number(cl.score).toFixed(2)}] ${cl.text}`;
            s2.appendChild(line);
          });
          det.appendChild(s2);
          pending.appendChild(det);
        }

        const m = document.createElement('div');
        m.className = 'meta';
        m.textContent = `${data.latency_ms} ms · ${scUsed} Clones × K=${data.council_k} Waterfall (Winner #${data.winning_clone}, AvgSpk ${data.avg_speakers}/${data.council_k}) · ${data.chars}字 · EOS ${data.has_eos ? '✓' : 'max'} · UTF-8 ${data.valid_utf8 ? '✓' : '!'}`;
        pending.appendChild(m);
        historyPairs.push([prompt, data.reply || '']);
      }
    } catch (err) {
      pending.textContent = `通信エラー: ${err}`;
    } finally {
      sendBtn.disabled = false;
      msgEl.scrollTop = msgEl.scrollHeight;
      inputEl.focus();
    }
  }
</script>
</body>
</html>
"#;
