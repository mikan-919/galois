//! Zero-Dependency Atomic JSON / JSONL IPC Protocol between Web Studio Supervisor (CPU) and GPU Worker.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

#[derive(Clone, Debug)]
pub enum StudioCommand {
    PauseAndSave,
    ForkWsdDecay { decay_steps: usize },
    SaveSnapshot,
}

#[derive(Clone, Debug, Default)]
pub struct HotKnobs {
    pub base_lr: Option<f32>,
    pub weight_decay: Option<f32>,
    pub grad_clip: Option<f32>,
    pub active_loops: Option<usize>, // 0 = progressive auto, 1..=6 = fixed override
    pub total_steps: Option<usize>,
    pub force_wsd_phase: Option<String>,
    pub sample_prompt: Option<String>,
}

#[derive(Clone, Debug)]
pub struct WorkerStatus {
    pub state: String,
    pub pid: u32,
    pub preset: String,
    pub unique_params: usize,
    pub effective_params: usize,
    pub step: usize,
    pub total_steps: usize,
    pub active_loops: usize,
    pub wsd_phase: String,
    pub lr: f32,
    pub last_ckpt: String,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct TelemetryPoint {
    pub step: usize,
    pub elapsed_s: f64,
    pub train_bpb: f64,
    pub val_bpb: Option<f64>,
    pub val_bpb_by_loop: Option<[f64; 4]>,
    pub lr: f32,
    pub grad_norm: f32,
    pub wsd_phase: String,
    pub active_loops: usize,
    pub kb_per_sec: f64,
    pub tflops: f64,
    pub bytes_per_char: f64,
    pub bytes_per_word: f64,
    pub bytes_per_macro: f64,
    pub expert_util: [f32; 4],
    pub loop_rel_residuals: Vec<f32>,
    pub vram_used_mb: f32,
    pub sample_text: Option<String>,
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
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

fn atomic_write_str(path: &Path, content: &str) -> std::io::Result<()> {
    if let Some(p) = path.parent() {
        fs::create_dir_all(p)?;
    }
    let tmp = path.with_extension("json.tmp");
    fs::write(&tmp, content.as_bytes())?;
    fs::rename(&tmp, path)
}

pub fn write_worker_status(studio_dir: &Path, st: &WorkerStatus) -> std::io::Result<()> {
    let json = format!(
        "{{\"state\":\"{}\",\"pid\":{},\"preset\":\"{}\",\"unique_params\":{},\"effective_params\":{},\"step\":{},\"total_steps\":{},\"active_loops\":{},\"wsd_phase\":\"{}\",\"lr\":{:.6e},\"last_ckpt\":\"{}\",\"message\":\"{}\"}}",
        json_escape(&st.state),
        st.pid,
        json_escape(&st.preset),
        st.unique_params,
        st.effective_params,
        st.step,
        st.total_steps,
        st.active_loops,
        json_escape(&st.wsd_phase),
        st.lr,
        json_escape(&st.last_ckpt),
        json_escape(&st.message),
    );
    atomic_write_str(&studio_dir.join("worker_status.json"), &json)
}

pub fn read_worker_status_raw(studio_dir: &Path) -> String {
    fs::read_to_string(studio_dir.join("worker_status.json")).unwrap_or_else(|_| {
        "{\"state\":\"idle\",\"pid\":0,\"preset\":\"gate-48m\",\"unique_params\":0,\"effective_params\":0,\"step\":0,\"total_steps\":0,\"active_loops\":3,\"wsd_phase\":\"idle\",\"lr\":0.0,\"last_ckpt\":\"\",\"message\":\"Ready (0 MB GPU VRAM used)\"}".to_string()
    })
}

pub fn append_telemetry(studio_dir: &Path, pt: &TelemetryPoint) -> std::io::Result<()> {
    fs::create_dir_all(studio_dir)?;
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
    let res_str = pt
        .loop_rel_residuals
        .iter()
        .map(|r| format!("{:.5}", r))
        .collect::<Vec<_>>()
        .join(",");
    let sample_str = pt
        .sample_text
        .as_ref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());

    let line = format!(
        "{{\"step\":{},\"elapsed_s\":{:.3},\"train_bpb\":{:.6},\"val_bpb\":{},\"val_bpb_by_loop\":{},\"lr\":{:.6e},\"grad_norm\":{:.4},\"wsd_phase\":\"{}\",\"active_loops\":{},\"kb_per_sec\":{:.2},\"tflops\":{:.3},\"b_char\":{:.3},\"b_word\":{:.3},\"b_macro\":{:.3},\"experts\":[{:.4},{:.4},{:.4},{:.4}],\"loop_res\":[{}],\"vram_mb\":{:.1},\"sample\":{}}}\n",
        pt.step,
        pt.elapsed_s,
        pt.train_bpb,
        val_str,
        vloop_str,
        pt.lr,
        pt.grad_norm,
        json_escape(&pt.wsd_phase),
        pt.active_loops,
        pt.kb_per_sec,
        pt.tflops,
        pt.bytes_per_char,
        pt.bytes_per_word,
        pt.bytes_per_macro,
        pt.expert_util[0],
        pt.expert_util[1],
        pt.expert_util[2],
        pt.expert_util[3],
        res_str,
        pt.vram_used_mb,
        sample_str,
    );
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(studio_dir.join("telemetry.jsonl"))?;
    f.write_all(line.as_bytes())
}

pub fn read_recent_telemetry_json_array(studio_dir: &Path, max_points: usize) -> String {
    let Ok(raw) = fs::read_to_string(studio_dir.join("telemetry.jsonl")) else {
        return "[]".to_string();
    };
    let lines: Vec<&str> = raw.lines().filter(|l| !l.trim().is_empty()).collect();
    let n = lines.len();
    if n <= max_points || max_points < 16 {
        return format!("[{}]", lines.join(","));
    }
    // Preserve full-trajectory Chinchilla curve from Step 1..N + all strided val_bpb points + high-res live tail!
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

/// Synchronizes `hot_knobs.json` when `ForkWsdDecay` mutates `total_steps` in the GPU worker,
/// ensuring a stale `"total_steps"` or `"force_wsd_phase": "stable"` entry in `hot_knobs.json`
/// never reverts the newly forked WSD decay back to `"stable"`.
pub fn sync_hot_knobs_on_decay_fork(studio_dir: &Path, new_total_steps: usize) {
    let Some(knobs) = read_hot_knobs(studio_dir) else {
        return;
    };
    let mut parts = Vec::new();
    if let Some(v) = knobs.base_lr {
        parts.push(format!("\"base_lr\":{:.6e}", v));
    }
    if let Some(v) = knobs.weight_decay {
        parts.push(format!("\"weight_decay\":{:.6e}", v));
    }
    if let Some(v) = knobs.grad_clip {
        parts.push(format!("\"grad_clip\":{:.4}", v));
    }
    if let Some(v) = knobs.active_loops {
        parts.push(format!("\"active_loops\":{}", v));
    }
    parts.push(format!("\"total_steps\":{}", new_total_steps));
    if let Some(ref s) = knobs.sample_prompt {
        parts.push(format!("\"sample_prompt\":\"{}\"", json_escape(s)));
    }
    let json = format!("{{{}}}", parts.join(","));
    let _ = write_hot_knobs_raw(studio_dir, &json);
}

pub fn read_hot_knobs(studio_dir: &Path) -> Option<HotKnobs> {
    let raw = fs::read_to_string(studio_dir.join("hot_knobs.json")).ok()?;
    Some(HotKnobs {
        base_lr: extract_json_f64(&raw, "base_lr").map(|v| v as f32),
        weight_decay: extract_json_f64(&raw, "weight_decay").map(|v| v as f32),
        grad_clip: extract_json_f64(&raw, "grad_clip").map(|v| v as f32),
        active_loops: extract_json_f64(&raw, "active_loops").map(|v| v as usize),
        total_steps: extract_json_f64(&raw, "total_steps").map(|v| v as usize),
        force_wsd_phase: extract_json_str(&raw, "force_wsd_phase"),
        sample_prompt: extract_json_str(&raw, "sample_prompt"),
    })
}

/// Minimal zero-dependency JSON string field extractor (`"key": "value"`).
pub fn extract_json_str(json: &str, key: &str) -> Option<String> {
    let needle = format!("\"{}\"", key);
    let pos = json.find(&needle)?;
    let after_key = &json[pos + needle.len()..];
    let colon = after_key.find(':')?;
    let rest = after_key[colon + 1..].trim_start();
    if !rest.starts_with('"') {
        return None;
    }
    let mut out = String::new();
    let mut chars = rest[1..].chars();
    while let Some(c) = chars.next() {
        if c == '"' {
            return Some(out);
        } else if c == '\\' {
            if let Some(esc) = chars.next() {
                match esc {
                    'n' => out.push('\n'),
                    'r' => out.push('\r'),
                    't' => out.push('\t'),
                    '"' => out.push('"'),
                    '\\' => out.push('\\'),
                    other => out.push(other),
                }
            }
        } else {
            out.push(c);
        }
    }
    None
}

/// Minimal zero-dependency JSON numeric field extractor (`"key": 1.5e-3`).
pub fn extract_json_f64(json: &str, key: &str) -> Option<f64> {
    let needle = format!("\"{}\"", key);
    let pos = json.find(&needle)?;
    let after_key = &json[pos + needle.len()..];
    let colon = after_key.find(':')?;
    let rest = after_key[colon + 1..].trim_start();
    if rest.starts_with("null") {
        return None;
    }
    let rest = rest.trim_start_matches('"');
    let end = rest
        .find(|c: char| !(c.is_ascii_digit() || matches!(c, '.' | '-' | '+' | 'e' | 'E')))
        .unwrap_or(rest.len());
    if end == 0 {
        return None;
    }
    rest[..end].parse::<f64>().ok()
}

/// Minimal zero-dependency JSON boolean field extractor (`"key": true`).
pub fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    let needle = format!("\"{}\"", key);
    let pos = json.find(&needle)?;
    let after_key = &json[pos + needle.len()..];
    let colon = after_key.find(':')?;
    let rest = after_key[colon + 1..].trim_start();
    if rest.starts_with("true") {
        Some(true)
    } else if rest.starts_with("false") {
        Some(false)
    } else {
        None
    }
}
