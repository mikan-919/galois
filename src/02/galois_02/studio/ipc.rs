//! Zero-Dependency Atomic JSON / JSONL IPC Protocol between `Galois-02` Web Studio Supervisor (CPU) and GPU Worker.

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

pub use crate::shared::json::{extract_json_bool, extract_json_f64, extract_json_str, json_escape};
pub use crate::shared::studio::{
    atomic_write_str, pop_worker_command, push_worker_command, read_recent_telemetry_json_array,
    write_hot_knobs_raw, StudioCommand,
};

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
