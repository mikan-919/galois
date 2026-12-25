//! Process-Decoupled Pure-CPU HTTP Supervisor Daemon for `Galois-02` Web Studio GUI (`0` External Crates).
//!
//! Delegates generic HTTP/IPC/GPU supervision to [`crate::shared::studio`], defining only
//! `Galois-02` checkpoint inspection and GPU worker launch arguments.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::shared::http::validate_safe_studio_path;
use crate::shared::json::{extract_json_bool, extract_json_f64, extract_json_str, json_escape};
use crate::shared::studio::{resolve_current_exe_clean, StudioBackend};

use super::super::model::Galois02Model;
use super::super::spec::resolve_preset;
use super::ipc::{self, WorkerStatus};
use super::ui_html::STUDIO_INDEX_HTML;

struct Galois02StudioBackend;

impl StudioBackend for Galois02StudioBackend {
    fn title(&self) -> &'static str {
        "Galois-02"
    }

    fn service_id(&self) -> &'static str {
        "galois-02-studio"
    }

    fn index_html(&self) -> &'static str {
        STUDIO_INDEX_HTML
    }

    fn read_worker_status_raw(&self, studio_dir: &Path) -> String {
        ipc::read_worker_status_raw(studio_dir)
    }

    fn prepare_worker_command(
        &self,
        studio_dir: &Path,
        default_ckpt_dir: &Path,
        body: &str,
    ) -> Result<(Command, String), String> {
        let preset = extract_json_str(body, "preset").unwrap_or_else(|| "mini-8m".to_string());
        let batch_size = (extract_json_f64(body, "batch_size").unwrap_or(4.0) as usize).max(1);
        let seq_bytes = (extract_json_f64(body, "seq_bytes").unwrap_or(256.0) as usize).max(32);
        let total_steps = (extract_json_f64(body, "total_steps").unwrap_or(2000.0) as usize).max(1);
        let base_lr = extract_json_f64(body, "base_lr").unwrap_or(1.5e-3) as f32;
        let weight_decay = extract_json_f64(body, "weight_decay").unwrap_or(0.05) as f32;
        let grad_clip = extract_json_f64(body, "grad_clip").unwrap_or(1.0) as f32;
        let active_loops = extract_json_f64(body, "active_loops").unwrap_or(0.0) as usize;
        let breaker = extract_json_bool(body, "breaker").unwrap_or(false);
        let fresh = extract_json_bool(body, "fresh").unwrap_or(false);

        let ckpt_dir = match extract_json_str(body, "ckpt_dir").filter(|s| !s.trim().is_empty()) {
            Some(raw) => validate_safe_studio_path(&raw)
                .map_err(|msg| format!("Invalid ckpt_dir: {}", msg))?,
            None => default_ckpt_dir.to_path_buf(),
        };
        let train_corpus = match extract_json_str(body, "train_corpus")
            .filter(|s| !s.trim().is_empty())
        {
            Some(raw) => validate_safe_studio_path(&raw)
                .map(|p| p.to_string_lossy().into_owned())
                .map_err(|msg| format!("Invalid train_corpus: {}", msg))?,
            None => {
                if Path::new("data/flagship/galois02_chinchilla_11g_train.utf8").exists() {
                    "data/flagship/galois02_chinchilla_11g_train.utf8".to_string()
                } else if Path::new("data/flagship/galois02_high_density_mix_train.utf8").exists() {
                    "data/flagship/galois02_high_density_mix_train.utf8".to_string()
                } else if Path::new("data/flagship/fineweb2_ja_chinchilla_train.utf8").exists() {
                    "data/flagship/fineweb2_ja_chinchilla_train.utf8".to_string()
                } else {
                    "data/flagship/fineweb2_ja_train.utf8".to_string()
                }
            }
        };

        let launch_json = format!(
            "{{\"preset\":\"{}\",\"batch_size\":{},\"seq_bytes\":{},\"total_steps\":{},\"base_lr\":{:.6e},\"weight_decay\":{:.4},\"grad_clip\":{:.3},\"active_loops\":{},\"breaker\":{},\"ckpt_dir\":\"{}\",\"train_corpus\":\"{}\"}}",
            json_escape(&preset),
            batch_size,
            seq_bytes,
            total_steps,
            base_lr,
            weight_decay,
            grad_clip,
            active_loops,
            breaker,
            json_escape(&ckpt_dir.display().to_string()),
            json_escape(&train_corpus),
        );
        let _ = fs::write(studio_dir.join("last_launch.json"), launch_json);

        if fresh {
            let _ = fs::remove_file(studio_dir.join("telemetry.jsonl"));
        }
        let _ = fs::remove_file(studio_dir.join("command.json"));

        let latest_ckpt = ckpt_dir.join("latest.galois02.ckpt");
        let target_spec_name = resolve_preset(&preset).name;
        let mut effective_total_steps = total_steps;
        let resume_opt = if !fresh && latest_ckpt.exists() {
            match Galois02Model::peek_checkpoint_header(&latest_ckpt) {
                Some((ckpt_preset, ckpt_step)) if ckpt_preset == target_spec_name => {
                    if effective_total_steps <= ckpt_step {
                        effective_total_steps = ckpt_step + total_steps;
                    }
                    Some(latest_ckpt)
                }
                Some((old_preset, _)) => {
                    let bak = ckpt_dir.join(format!("prev_{}.galois02.ckpt", old_preset));
                    let _ = fs::rename(&latest_ckpt, &bak);
                    let _ = fs::remove_file(studio_dir.join("telemetry.jsonl"));
                    None
                }
                None => {
                    let bak = ckpt_dir.join("prev_incompatible.galois02.ckpt");
                    let _ = fs::rename(&latest_ckpt, &bak);
                    let _ = fs::remove_file(studio_dir.join("telemetry.jsonl"));
                    None
                }
            }
        } else {
            None
        };

        let prev_prompt = ipc::read_hot_knobs(studio_dir)
            .and_then(|k| k.sample_prompt)
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "Galois-02は、".to_string());
        let synced_knobs = format!(
            "{{\"base_lr\":{:.6e},\"weight_decay\":{:.4},\"grad_clip\":{:.3},\"active_loops\":{},\"total_steps\":{},\"force_wsd_phase\":\"auto\",\"sample_prompt\":\"{}\"}}",
            base_lr,
            weight_decay,
            grad_clip,
            active_loops,
            effective_total_steps,
            json_escape(&prev_prompt),
        );
        let _ = ipc::write_hot_knobs_raw(studio_dir, &synced_knobs);

        let exe = resolve_current_exe_clean();
        let mut cmd = Command::new(&exe);
        cmd.arg("02")
            .arg("worker")
            .arg("--preset")
            .arg(&preset)
            .arg("--batch")
            .arg(batch_size.to_string())
            .arg("--seq-bytes")
            .arg(seq_bytes.to_string())
            .arg("--steps")
            .arg(effective_total_steps.to_string())
            .arg("--lr")
            .arg(format!("{:.6e}", base_lr))
            .arg("--wd")
            .arg(format!("{:.4}", weight_decay))
            .arg("--clip")
            .arg(format!("{:.3}", grad_clip))
            .arg("--ckpt-dir")
            .arg(&ckpt_dir)
            .arg("--train-corpus")
            .arg(&train_corpus)
            .arg("--studio-dir")
            .arg(studio_dir);

        if breaker {
            cmd.arg("--breaker");
        }
        if active_loops > 0 {
            cmd.arg("--loops").arg(active_loops.to_string());
        }
        if let Some(ref rk) = resume_opt {
            cmd.arg("--resume").arg(rk);
        }

        let mode = if resume_opt.is_some() {
            "Resumed from latest checkpoint"
        } else {
            "Started fresh GPU worker"
        };
        Ok((cmd, mode.to_string()))
    }

    fn write_force_stopped_status(&self, studio_dir: &Path, pid: u32) {
        let _ = ipc::write_worker_status(
            studio_dir,
            &WorkerStatus {
                state: "paused".to_string(),
                pid: 0,
                preset: "-".to_string(),
                unique_params: 0,
                effective_params: 0,
                step: 0,
                total_steps: 0,
                active_loops: 0,
                wsd_phase: "stopped".to_string(),
                lr: 0.0,
                last_ckpt: String::new(),
                message: format!("Force-stopped PID {} & freed GPU VRAM", pid),
            },
        );
    }
}

pub fn run_studio_server(host: &str, port: u16, studio_dir: PathBuf, default_ckpt_dir: PathBuf) {
    crate::shared::studio::run_studio_server(
        Galois02StudioBackend,
        host,
        port,
        studio_dir,
        default_ckpt_dir,
    );
}
