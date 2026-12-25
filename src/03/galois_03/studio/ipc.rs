//! Zero-Dependency Atomic JSON / JSONL IPC Protocol between `Galois-03` Web Studio Supervisor (0 MB VRAM)
//! and GPU Dual-Mode Training Worker (`src/next/galois_03/studio/ipc.rs`).

use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::Path;

pub use crate::shared::json::{extract_json_bool, extract_json_f64, extract_json_str, json_escape};
pub use crate::shared::studio::{
    atomic_write_str, pop_worker_command, push_worker_command, read_recent_telemetry_json_array,
    write_hot_knobs_raw, StudioCommand,
};

#[derive(Clone, Debug, Default)]
pub struct G03HotKnobs {
    pub base_lr: Option<f32>,
    pub weight_decay: Option<f32>,
    pub grad_clip: Option<f32>,
    pub active_loops: Option<usize>, // 0 = progressive R=2->3 auto, 1..=6 = fixed override
    pub total_steps: Option<usize>,
    pub force_wsd_phase: Option<String>,
    pub train_mode: Option<String>, // "joint" | "causal" | "biblock"
    pub sample_prompt: Option<String>,
    pub sample_anchor: Option<String>,
}

#[derive(Clone, Debug)]
pub struct G03WorkerStatus {
    pub state: String,
    pub pid: u32,
    pub preset: String,
    pub unique_params: usize,
    pub effective_params: usize,
    pub step: usize,
    pub total_steps: usize,
    pub active_loops: usize,
    pub wsd_phase: String,
    pub train_mode: String,
    pub lr: f32,
    pub best_val_bpb: f64,
    pub best_biblock_bpb: f64,
    pub last_ckpt: String,
    pub message: String,
}

#[derive(Clone, Debug)]
pub struct G03TelemetryPoint {
    pub step: usize,
    pub elapsed_s: f64,
    pub train_bpb: f64,
    pub val_bpb: Option<f64>,
    pub val_bpb_by_loop: Option<[f64; 4]>,
    pub biblock_bpb: f64,
    pub l_op: f64,
    pub l_shortcut: f64,
    pub l_sigreg: f64,
    pub lr: f32,
    pub grad_norm: f32,
    pub wsd_phase: String,
    pub train_mode: String,
    pub active_loops: usize,
    pub kb_per_sec: f64,
    pub tflops: f64,
    pub bytes_per_word: f64,
    pub expert_util: [f32; 4],
    pub mode_util: [f32; 4],
    pub vram_used_mb: f32,
    pub causal_sample: Option<String>,
    pub biblock_sample: Option<String>,
}

pub fn write_worker_status(studio_dir: &Path, st: &G03WorkerStatus) -> std::io::Result<()> {
    let best_v = if st.best_val_bpb < 90.0 && st.best_val_bpb.is_finite() {
        format!("{:.6}", st.best_val_bpb)
    } else {
        "null".to_string()
    };
    let best_b = if st.best_biblock_bpb < 90.0 && st.best_biblock_bpb.is_finite() {
        format!("{:.6}", st.best_biblock_bpb)
    } else {
        "null".to_string()
    };
    let json = format!(
        "{{\"state\":\"{}\",\"pid\":{},\"preset\":\"{}\",\"unique_params\":{},\"effective_params\":{},\"step\":{},\"total_steps\":{},\"active_loops\":{},\"wsd_phase\":\"{}\",\"train_mode\":\"{}\",\"lr\":{:.6e},\"best_val_bpb\":{},\"best_biblock_bpb\":{},\"last_ckpt\":\"{}\",\"message\":\"{}\"}}",
        json_escape(&st.state),
        st.pid,
        json_escape(&st.preset),
        st.unique_params,
        st.effective_params,
        st.step,
        st.total_steps,
        st.active_loops,
        json_escape(&st.wsd_phase),
        json_escape(&st.train_mode),
        st.lr,
        best_v,
        best_b,
        json_escape(&st.last_ckpt),
        json_escape(&st.message),
    );
    atomic_write_str(&studio_dir.join("worker_status.json"), &json)
}

pub fn read_worker_status_raw(studio_dir: &Path) -> String {
    fs::read_to_string(studio_dir.join("worker_status.json")).unwrap_or_else(|_| {
        "{\"state\":\"idle\",\"pid\":0,\"preset\":\"mini-8m\",\"unique_params\":11260000,\"effective_params\":23150000,\"step\":0,\"total_steps\":0,\"active_loops\":3,\"wsd_phase\":\"idle\",\"train_mode\":\"joint\",\"lr\":0.0,\"best_val_bpb\":null,\"best_biblock_bpb\":null,\"last_ckpt\":\"\",\"message\":\"Ready (0 MB Supervisor GPU VRAM)\"}".to_string()
    })
}

pub fn append_telemetry(studio_dir: &Path, pt: &G03TelemetryPoint) -> std::io::Result<()> {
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
    let c_samp = pt
        .causal_sample
        .as_ref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());
    let b_samp = pt
        .biblock_sample
        .as_ref()
        .map(|s| format!("\"{}\"", json_escape(s)))
        .unwrap_or_else(|| "null".to_string());

    let line = format!(
        "{{\"step\":{},\"elapsed_s\":{:.3},\"train_bpb\":{:.6},\"val_bpb\":{},\"val_bpb_by_loop\":{},\"biblock_bpb\":{:.6},\"l_op\":{:.5},\"l_shortcut\":{:.5},\"l_sigreg\":{:.5},\"lr\":{:.6e},\"grad_norm\":{:.4},\"wsd_phase\":\"{}\",\"train_mode\":\"{}\",\"active_loops\":{},\"kb_per_sec\":{:.2},\"tflops\":{:.3},\"b_word\":{:.3},\"experts\":[{:.4},{:.4},{:.4},{:.4}],\"modes\":[{:.4},{:.4},{:.4},{:.4}],\"vram_mb\":{:.1},\"causal_sample\":{},\"biblock_sample\":{}}}\n",
        pt.step,
        pt.elapsed_s,
        pt.train_bpb,
        val_str,
        vloop_str,
        pt.biblock_bpb,
        pt.l_op,
        pt.l_shortcut,
        pt.l_sigreg,
        pt.lr,
        pt.grad_norm,
        json_escape(&pt.wsd_phase),
        json_escape(&pt.train_mode),
        pt.active_loops,
        pt.kb_per_sec,
        pt.tflops,
        pt.bytes_per_word,
        pt.expert_util[0],
        pt.expert_util[1],
        pt.expert_util[2],
        pt.expert_util[3],
        pt.mode_util[0],
        pt.mode_util[1],
        pt.mode_util[2],
        pt.mode_util[3],
        pt.vram_used_mb,
        c_samp,
        b_samp,
    );
    let mut f = OpenOptions::new()
        .create(true)
        .append(true)
        .open(studio_dir.join("telemetry.jsonl"))?;
    f.write_all(line.as_bytes())
}

pub fn read_hot_knobs(studio_dir: &Path) -> Option<G03HotKnobs> {
    let raw = fs::read_to_string(studio_dir.join("hot_knobs.json")).ok()?;
    Some(G03HotKnobs {
        base_lr: extract_json_f64(&raw, "base_lr").map(|v| v as f32),
        weight_decay: extract_json_f64(&raw, "weight_decay").map(|v| v as f32),
        grad_clip: extract_json_f64(&raw, "grad_clip").map(|v| v as f32),
        active_loops: extract_json_f64(&raw, "active_loops").map(|v| v as usize),
        total_steps: extract_json_f64(&raw, "total_steps").map(|v| v as usize),
        force_wsd_phase: extract_json_str(&raw, "force_wsd_phase"),
        train_mode: extract_json_str(&raw, "train_mode"),
        sample_prompt: extract_json_str(&raw, "sample_prompt"),
        sample_anchor: extract_json_str(&raw, "sample_anchor"),
    })
}
