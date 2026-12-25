//! NVMe Streaming Open-Corpus WSD Trainer & Heldout Validation Runner (`galois 04 train` / `eval`).
//!
//! Streams directly from the verified open-licensed UTF-8 corpora on NVMe (`0.0%` closed-LLM synthetic text):
//!   - Pretrain : `data/galois_03/s1a_pretrain/galois03_s1a_base_16g_train.utf8` (`16.000 GiB`)
//!   - Cooldown : `data/galois_03/s1b_cooldown/galois03_s1b_cooldown_3p5g_train.utf8` (`3.500 GiB`)
//!   - Heldout  : `data/galois_03/eval_locks/heldout_hd_mix_val.utf8` (`8.00 MiB`)

use std::fs::{self, File, OpenOptions};
use std::io::{self, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::thread;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use crate::backend;

use super::ckpt::{load_g04_checkpoint, save_g04_checkpoint, G04CkptMeta};
use super::engine::Galois04Engine;
use super::spec::Galois04Config;

pub const DEFAULT_S1A_CORPUS: &str = "data/galois_03/s1a_pretrain/galois03_s1a_base_16g_train.utf8";
pub const DEFAULT_S1B_COOLDOWN: &str =
    "data/galois_03/s1b_cooldown/galois03_s1b_cooldown_3p5g_train.utf8";
pub const DEFAULT_VAL_LOCK: &str = "data/galois_03/eval_locks/heldout_hd_mix_val.utf8";
pub const G04_CKPT_ROOT: &str = "checkpoints_galois_04";

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn g04_install_stop_signal_handler();
    fn g04_stop_signal_received() -> i32;
}

fn install_stop_handler() {
    #[cfg(feature = "cuda")]
    unsafe {
        g04_install_stop_signal_handler();
    }
}

fn stop_requested() -> bool {
    #[cfg(feature = "cuda")]
    unsafe {
        g04_stop_signal_received() != 0
    }
    #[cfg(not(feature = "cuda"))]
    {
        false
    }
}

#[derive(Clone, Debug)]
pub struct G04TrainArgs {
    pub preset: String,
    pub run_id: String,
    pub train_corpus: PathBuf,
    pub cooldown_corpus: Option<PathBuf>,
    pub val_corpus: PathBuf,
    pub ckpt_root: PathBuf,
    pub resume_ckpt: Option<PathBuf>,
    pub total_steps: usize,
    pub warmup_steps: usize,
    pub decay_steps: usize,
    pub batch_size: usize,
    pub grad_accum: usize,
    pub expert_update_every: usize,
    pub seq_bytes: usize,
    pub lr_muon: f32,
    pub lr_vec: f32,
    pub min_lr_ratio: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub tau_exit: f32,
    pub log_every: usize,
    pub eval_every: usize,
    pub eval_windows: usize,
    pub save_every: usize,
    pub keep_local_steps: usize,
    pub seed: u64,
}

impl Default for G04TrainArgs {
    fn default() -> Self {
        let cd = PathBuf::from(DEFAULT_S1B_COOLDOWN);
        let cooldown_corpus = if cd.exists() { Some(cd) } else { None };
        Self {
            preset: "base-200m".to_string(),
            run_id: "main".to_string(),
            train_corpus: PathBuf::from(DEFAULT_S1A_CORPUS),
            cooldown_corpus,
            val_corpus: PathBuf::from(DEFAULT_VAL_LOCK),
            ckpt_root: PathBuf::from(G04_CKPT_ROOT),
            resume_ckpt: None,
            total_steps: 2000,
            warmup_steps: 100,
            decay_steps: 300,
            batch_size: 32,
            grad_accum: 1,
            expert_update_every: 6,
            seq_bytes: 2048,
            lr_muon: 4e-3,
            lr_vec: 1.2e-3,
            min_lr_ratio: 0.10,
            weight_decay: 0.02,
            grad_clip: 1.0,
            tau_exit: 0.50,
            log_every: 10,
            eval_every: 100,
            eval_windows: 8,
            save_every: 200,
            keep_local_steps: 3,
            seed: 0x2026_0400,
        }
    }
}

pub fn parse_train_args(args: &[String]) -> G04TrainArgs {
    let mut cfg = G04TrainArgs::default();
    let mut explicit_warmup = false;
    let mut explicit_decay = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                cfg.preset = args[i + 1].clone();
                i += 2;
            }
            "--run-id" if i + 1 < args.len() => {
                cfg.run_id = args[i + 1].clone();
                i += 2;
            }
            "--train-corpus" | "--corpus" if i + 1 < args.len() => {
                cfg.train_corpus = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--cooldown-corpus" if i + 1 < args.len() => {
                cfg.cooldown_corpus = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--val-corpus" if i + 1 < args.len() => {
                cfg.val_corpus = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--ckpt-dir" if i + 1 < args.len() => {
                cfg.ckpt_root = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--resume" if i + 1 < args.len() => {
                cfg.resume_ckpt = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--steps" | "--total-steps" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse() {
                    cfg.total_steps = v;
                }
                i += 2;
            }
            "--warmup-steps" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse() {
                    cfg.warmup_steps = v;
                    explicit_warmup = true;
                }
                i += 2;
            }
            "--decay-steps" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse() {
                    cfg.decay_steps = v;
                    explicit_decay = true;
                }
                i += 2;
            }
            "--batch-size" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.batch_size = v.max(1);
                }
                i += 2;
            }
            "--grad-accum" | "--accum" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.grad_accum = v.max(1);
                }
                i += 2;
            }
            "--expert-every" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.expert_update_every = v.max(1);
                }
                i += 2;
            }
            "--seq-bytes" | "--bytes" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.seq_bytes = v.max(64);
                }
                i += 2;
            }
            "--lr" | "--lr-muon" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse() {
                    cfg.lr_muon = v;
                }
                i += 2;
            }
            "--lr-vec" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse() {
                    cfg.lr_vec = v;
                }
                i += 2;
            }
            "--wd" | "--weight-decay" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse() {
                    cfg.weight_decay = v;
                }
                i += 2;
            }
            "--tau" | "--tau-exit" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse() {
                    cfg.tau_exit = v;
                }
                i += 2;
            }
            "--log-every" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.log_every = v.max(1);
                }
                i += 2;
            }
            "--eval-every" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.eval_every = v;
                }
                i += 2;
            }
            "--eval-windows" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.eval_windows = v.max(1);
                }
                i += 2;
            }
            "--save-every" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.save_every = v;
                }
                i += 2;
            }
            "--keep-local-steps" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse::<usize>() {
                    cfg.keep_local_steps = v.max(1);
                }
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse() {
                    cfg.seed = v;
                }
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    if !explicit_warmup {
        cfg.warmup_steps = (cfg.total_steps / 20).clamp(1, 200);
    }
    if !explicit_decay {
        cfg.decay_steps = (cfg.total_steps * 15 / 100).max(1);
    }
    cfg
}

/// WSD (Warmup-Stable-Decay) LR multiplier in `[min_lr_ratio, 1.0]` + `(in_cooldown_phase)`.
pub fn wsd_lr_multiplier(
    step: usize,
    total_steps: usize,
    warmup_steps: usize,
    decay_steps: usize,
    min_ratio: f32,
) -> (f32, bool) {
    if step <= warmup_steps && warmup_steps > 0 {
        let frac = (step as f32) / (warmup_steps as f32);
        return (frac.clamp(0.05, 1.0), false);
    }
    let decay_start = total_steps.saturating_sub(decay_steps);
    if decay_steps > 0 && step > decay_start {
        let prog = ((step - decay_start) as f32 / (decay_steps as f32)).clamp(0.0, 1.0);
        // Smooth cosine cooldown from 1.0 -> min_ratio
        let cos_w = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        let mult = min_ratio + (1.0 - min_ratio) * cos_w;
        return (mult, true);
    }
    (1.0, false)
}

/// O(1)-RAM NVMe UTF-8 Streaming Reader using deterministic 64-bit golden-ratio Weyl jumps.
pub struct Utf8StreamCorpus {
    file: File,
    file_len: u64,
    scratch: Vec<u8>,
}

impl Utf8StreamCorpus {
    pub fn open(path: &Path, max_seq_bytes: usize) -> io::Result<Self> {
        let file = File::open(path)?;
        let file_len = file.metadata()?.len();
        if file_len < 128 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Corpus {} is too small ({file_len} bytes)", path.display()),
            ));
        }
        Ok(Self {
            file,
            file_len,
            scratch: vec![0u8; max_seq_bytes + 16],
        })
    }

    pub fn file_len(&self) -> u64 {
        self.file_len
    }

    /// Reads a UTF-8 codepoint-aligned slice of `~seq_bytes` at deterministic index `sample_idx`.
    pub fn read_window(
        &mut self,
        sample_idx: u64,
        seq_bytes: usize,
        seed: u64,
    ) -> io::Result<Vec<u8>> {
        let need = (seq_bytes + 12).min(self.file_len as usize);
        if self.scratch.len() < need {
            self.scratch.resize(need, 0);
        }
        let span = self.file_len.saturating_sub(need as u64).max(1);
        // 64-bit Weyl stride (`0x9E3779B97F4A7C15` odd golden-ratio constant) covers the entire 16 GiB corpus!
        let offset = (seed
            .wrapping_mul(0x517CC1B727220A95)
            .wrapping_add(sample_idx.wrapping_mul(0x9E3779B97F4A7C15)))
            % span;

        self.file.seek(SeekFrom::Start(offset))?;
        self.file.read_exact(&mut self.scratch[..need])?;

        // Trim leading UTF-8 continuation bytes (`10xxxxxx`)
        let mut st = 0usize;
        while st < need && (self.scratch[st] & 0xC0) == 0x80 {
            st += 1;
        }
        let mut en = (st + seq_bytes).min(need);
        // Trim incomplete trailing multi-byte UTF-8 sequence
        while en > st && en < need && (self.scratch[en] & 0xC0) == 0x80 {
            en -= 1;
        }
        // Validate UTF-8 (trim up to 3 trailing bytes if EOF landed mid-codepoint)
        while en > st && std::str::from_utf8(&self.scratch[st..en]).is_err() {
            en -= 1;
        }
        if en <= st + 16 {
            return Ok(b"fn main() {}\n".to_vec());
        }
        Ok(self.scratch[st..en].to_vec())
    }
}

pub fn evaluate_heldout_bpb(
    eng: &mut Galois04Engine,
    val_stream: &mut Utf8StreamCorpus,
    windows: usize,
    seq_bytes: usize,
    tau_exit: f32,
) -> io::Result<(f32, f32)> {
    let mut bpb_sum = 0.0f64;
    let mut depth_sum = 0.0f64;
    let mut total_b = 0usize;
    let mut w = 0usize;
    let chunk_b = 16usize;
    while w < windows {
        let cur = (windows - w).min(chunk_b);
        let mut seqs = Vec::with_capacity(cur);
        let mut batch_bytes = 0usize;
        for k in 0..cur {
            let chunk = val_stream.read_window((w + k) as u64, seq_bytes, 0x0404_7777)?;
            batch_bytes += chunk.len();
            seqs.push(chunk);
        }
        let (bpb, depth) = eng.eval_batch(&seqs, tau_exit);
        bpb_sum += (bpb as f64) * (batch_bytes as f64);
        depth_sum += (depth as f64) * (batch_bytes as f64);
        total_b += batch_bytes;
        w += cur;
    }
    let denom = (total_b.max(1)) as f64;
    Ok(((bpb_sum / denom) as f32, (depth_sum / denom) as f32))
}

fn prune_old_step_ckpts(run_dir: &Path, keep_newest: usize) {
    let Ok(entries) = fs::read_dir(run_dir) else {
        return;
    };
    let mut step_files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .map(|s| s.starts_with("step_") && s.ends_with(".g04.ckpt"))
                .unwrap_or(false)
        })
        .collect();
    step_files.sort();
    if step_files.len() > keep_newest {
        let n_del = step_files.len() - keep_newest;
        for old in step_files.into_iter().take(n_del) {
            let _ = fs::remove_file(old);
        }
    }
}

pub fn run_train_cli(args: &[String]) {
    let t_args = parse_train_args(args);
    let Some(model_cfg) = Galois04Config::from_preset(&t_args.preset) else {
        eprintln!(
            "[galois-04] unknown preset '{}' (expected: mini | base-200m | base-145m | gate | base-1b)",
            t_args.preset
        );
        std::process::exit(1);
    };
    model_cfg
        .validate_invariants()
        .expect("Galois-04 architectural invariant check failed");
    let est = model_cfg.estimate_params_and_vram();

    let run_dir = t_args
        .ckpt_root
        .join("runs")
        .join(model_cfg.preset)
        .join(&t_args.run_id);
    fs::create_dir_all(&run_dir).expect("failed to create checkpoint directory");

    let mut train_stream = Utf8StreamCorpus::open(&t_args.train_corpus, t_args.seq_bytes)
        .unwrap_or_else(|e| {
            panic!(
                "[galois-04] failed to open train corpus '{}': {e}",
                t_args.train_corpus.display()
            )
        });
    let mut cooldown_stream = t_args
        .cooldown_corpus
        .as_ref()
        .and_then(|p| Utf8StreamCorpus::open(p, t_args.seq_bytes).ok());
    let mut val_stream = Utf8StreamCorpus::open(&t_args.val_corpus, t_args.seq_bytes)
        .unwrap_or_else(|e| {
            panic!(
                "[galois-04] failed to open heldout val corpus '{}': {e}",
                t_args.val_corpus.display()
            )
        });

    let mut eng = Galois04Engine::new(model_cfg.clone(), t_args.seed);
    let live_params = eng.actual_total_unique_params();

    let mut start_step = 1usize;
    let mut bytes_seen: u64 = 0;
    let mut best_val_bpb: f32 = f32::INFINITY;

    if let Some(ref ckpt_path) = t_args.resume_ckpt {
        let meta = load_g04_checkpoint(ckpt_path, &mut eng).unwrap_or_else(|e| {
            panic!(
                "[galois-04] failed to resume from '{}': {e}",
                ckpt_path.display()
            )
        });
        start_step = meta.step + 1;
        bytes_seen = meta.bytes_seen;
        best_val_bpb = meta.best_val_bpb;
        println!(
            "[galois-04] resumed from '{}' at step={} (bytes_seen={}, best_val_bpb={:.4})",
            ckpt_path.display(),
            meta.step,
            bytes_seen,
            best_val_bpb
        );
    }

    println!(
        "=== Galois-04 WSD Streaming Pretrain (Preset '{}' | Active {:.2}M / Total {:.2}M | Model+Optim {:.2} GiB @ 8B/p) ===",
        model_cfg.preset,
        est.active_unique_params as f64 / 1e6,
        live_params as f64 / 1e6,
        est.rc_muon_8b_model_optim_bytes as f64 / (1024.0_f64).powi(3),
    );
    println!(
        "  train_corpus : {} ({:.3} GiB) | cooldown: {:?} | val_lock: {} ({:.2} MiB)",
        t_args.train_corpus.display(),
        train_stream.file_len() as f64 / (1024.0_f64).powi(3),
        t_args.cooldown_corpus,
        t_args.val_corpus.display(),
        val_stream.file_len() as f64 / (1024.0 * 1024.0)
    );
    let seqs_per_step = t_args.batch_size * t_args.grad_accum;
    println!(
        "  schedule     : steps={}..={} (warmup={}, decay={}) | gpu_batch={} x accum={} x {}B = {} B/step ({:.1} KiB/step, K_exp={}) | lr_muon={:.2e} lr_vec={:.2e}",
        start_step,
        t_args.total_steps,
        t_args.warmup_steps,
        t_args.decay_steps,
        t_args.batch_size,
        t_args.grad_accum,
        t_args.seq_bytes,
        seqs_per_step * t_args.seq_bytes,
        (seqs_per_step * t_args.seq_bytes) as f64 / 1024.0,
        t_args.expert_update_every,
        t_args.lr_muon,
        t_args.lr_vec
    );
    println!("  run_dir      : {}", run_dir.display());

    let metrics_path = run_dir.join("metrics.jsonl");
    install_stop_handler();

    // Background NVMe Corpus Prefetcher (`sync_channel(3)`): overlaps 32 random NVMe seek+read+UTF8-align
    // calls on CPU while the GPU asynchronously executes `forward_backward_accum_batch_async` + `RC-Muon`!
    let pf_train_path = t_args.train_corpus.clone();
    let pf_cd_path = t_args.cooldown_corpus.clone();
    let pf_start = start_step;
    let pf_total = t_args.total_steps;
    let pf_warmup = t_args.warmup_steps;
    let pf_decay = t_args.decay_steps;
    let pf_min_lr = t_args.min_lr_ratio;
    let pf_bs = t_args.batch_size;
    let pf_ga = t_args.grad_accum;
    let pf_seq_b = t_args.seq_bytes;
    let pf_seed = t_args.seed;
    let _ = (&mut train_stream, &mut cooldown_stream);

    let (pf_tx, pf_rx) = mpsc::sync_channel::<(usize, Vec<Vec<Vec<u8>>>)>(3);
    let pf_handle = thread::spawn(move || {
        let mut t_str =
            Utf8StreamCorpus::open(&pf_train_path, pf_seq_b).expect("prefetch open train failed");
        let mut cd_str = pf_cd_path
            .as_ref()
            .and_then(|p| Utf8StreamCorpus::open(p, pf_seq_b).ok());
        for step in pf_start..=pf_total {
            let (_, in_cd) = wsd_lr_multiplier(step, pf_total, pf_warmup, pf_decay, pf_min_lr);
            let mut ga_batches = Vec::with_capacity(pf_ga);
            for ga in 0..pf_ga {
                let mut batch_seqs = Vec::with_capacity(pf_bs);
                for mb in 0..pf_bs {
                    let sample_idx = (((step - 1) * pf_ga + ga) * pf_bs + mb) as u64;
                    let chunk = if in_cd {
                        if let Some(ref mut cd) = cd_str {
                            cd.read_window(sample_idx, pf_seq_b, pf_seed ^ 0xCD04)
                                .expect("cooldown read failed")
                        } else {
                            t_str
                                .read_window(sample_idx, pf_seq_b, pf_seed)
                                .expect("train read failed")
                        }
                    } else {
                        t_str
                            .read_window(sample_idx, pf_seq_b, pf_seed)
                            .expect("train read failed")
                    };
                    batch_seqs.push(chunk);
                }
                ga_batches.push(batch_seqs);
            }
            if pf_tx.send((step, ga_batches)).is_err() {
                break;
            }
        }
    });

    let t_run = Instant::now();
    let mut win_bytes = 0usize;
    let mut win_steps = 0usize;
    let mut t_win = Instant::now();
    eng.reset_async_loss();

    for step in start_step..=t_args.total_steps {
        let (lr_mult, in_cooldown) = wsd_lr_multiplier(
            step,
            t_args.total_steps,
            t_args.warmup_steps,
            t_args.decay_steps,
            t_args.min_lr_ratio,
        );
        let cur_lr_muon = t_args.lr_muon * lr_mult;
        let cur_lr_vec = t_args.lr_vec * lr_mult;

        let should_log =
            step == start_step || step % t_args.log_every == 0 || step == t_args.total_steps;
        let should_eval =
            (t_args.eval_every > 0 && step % t_args.eval_every == 0) || step == t_args.total_steps;
        let should_save =
            (t_args.save_every > 0 && step % t_args.save_every == 0) || step == t_args.total_steps;
        let flush_experts = (step % t_args.expert_update_every == 0)
            || should_eval
            || should_save
            || (step == t_args.total_steps);

        let zero_experts = eng.expert_accum_steps == 0;
        eng.zero_grad_selective(zero_experts);
        let mut depth_acc = 0.0f32;
        let mut step_b = 0usize;
        let mut step_p = 0usize;
        let inv_ga = 1.0 / (t_args.grad_accum as f32);

        let (pf_step, ga_batches) = pf_rx.recv().expect("NVMe prefetch channel closed early");
        debug_assert_eq!(pf_step, step);

        for batch_seqs in &ga_batches {
            let m = eng.forward_backward_accum_batch_async(
                batch_seqs,
                t_args.tau_exit,
                false,
                false,
                inv_ga,
            );
            depth_acc += m.mean_loop_depth;
            step_b += m.n_bytes;
            step_p += m.n_phrases;
        }

        let gnorm = eng.step_optimizers_multirate(
            cur_lr_muon,
            cur_lr_vec,
            t_args.weight_decay,
            inv_ga,
            t_args.grad_clip,
            flush_experts,
        );

        bytes_seen += step_b as u64;
        win_bytes += step_b;
        win_steps += 1;

        let graceful_stop = stop_requested();
        let need_loss_read = should_log || should_eval || graceful_stop;
        let mean_train_bpb = if need_loss_read {
            let acc_bpb = eng.read_async_loss_bpb() / (win_steps.max(1) as f32);
            eng.reset_async_loss();
            win_steps = 0;
            acc_bpb
        } else {
            0.0
        };

        if should_log || graceful_stop {
            backend::sync();
            let kb_s = (win_bytes as f64 / 1024.0) / t_win.elapsed().as_secs_f64().max(1e-6);
            win_bytes = 0;
            t_win = Instant::now();
            let phase = if in_cooldown { "CD" } else { "S1A" };
            println!(
                "  [{}] step {:>5}/{} | train_bpb={:.4} | lr={:.2e} | |g|={:.3} | {}B->{}p ({:.1} B/p) | ARL={:.2} | {:.1} KB/s | VRAM={:.0} MiB",
                phase,
                step,
                t_args.total_steps,
                mean_train_bpb,
                cur_lr_muon,
                gnorm,
                step_b,
                step_p,
                step_b as f32 / (step_p.max(1) as f32),
                depth_acc * inv_ga,
                kb_s,
                backend::vram_used_mb()
            );
        }

        let mut cur_val_bpb: Option<f32> = None;
        if should_eval {
            let (vbpb, vdepth) = evaluate_heldout_bpb(
                &mut eng,
                &mut val_stream,
                t_args.eval_windows,
                t_args.seq_bytes,
                t_args.tau_exit,
            )
            .expect("heldout eval failed");
            backend::sync();
            cur_val_bpb = Some(vbpb);
            let is_best = vbpb < best_val_bpb;
            if is_best {
                best_val_bpb = vbpb;
                let meta = G04CkptMeta {
                    preset: model_cfg.preset.to_string(),
                    step,
                    bytes_seen,
                    best_val_bpb,
                };
                save_g04_checkpoint(&run_dir.join("best.g04.ckpt"), &mut eng, &meta)
                    .expect("failed to save best.g04.ckpt");
            }
            println!(
                "  >>> [EVAL step {}] heldout val_bpb={:.4} (best={:.4}{}) | eval_ARL_depth={:.2} | elapsed={:.1}s",
                step,
                vbpb,
                best_val_bpb,
                if is_best { " *NEW BEST*" } else { "" },
                vdepth,
                t_run.elapsed().as_secs_f64()
            );
            eng.reset_async_loss();
            win_steps = 0;
            t_win = Instant::now();
        }

        if should_save || graceful_stop {
            let meta = G04CkptMeta {
                preset: model_cfg.preset.to_string(),
                step,
                bytes_seen,
                best_val_bpb,
            };
            let step_file = run_dir.join(format!("step_{step:06}.g04.ckpt"));
            save_g04_checkpoint(&step_file, &mut eng, &meta)
                .expect("failed to save step checkpoint");
            save_g04_checkpoint(&run_dir.join("latest.g04.ckpt"), &mut eng, &meta)
                .expect("failed to save latest.g04.ckpt");
            prune_old_step_ckpts(&run_dir, t_args.keep_local_steps);
            eng.reset_async_loss();
            win_steps = 0;
            t_win = Instant::now();
        }

        if should_log || should_eval || graceful_stop {
            let ts = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_secs())
                .unwrap_or(0);
            if let Ok(mut mf) = OpenOptions::new()
                .create(true)
                .append(true)
                .open(&metrics_path)
            {
                let val_str = cur_val_bpb
                    .map(|v| format!("{v:.6}"))
                    .unwrap_or_else(|| "null".to_string());
                let _ = writeln!(
                    mf,
                    "{{\"step\":{},\"ts\":{},\"bytes_seen\":{},\"train_bpb\":{:.6},\"val_bpb\":{},\"lr_muon\":{:.6e},\"grad_norm\":{:.4},\"arl_depth\":{:.3}}}",
                    step,
                    ts,
                    bytes_seen,
                    mean_train_bpb,
                    val_str,
                    cur_lr_muon,
                    gnorm,
                    depth_acc * inv_ga
                );
            }
        }

        if graceful_stop {
            println!("[galois-04] graceful stop signal received; saved checkpoint at step={step} and exiting cleanly.");
            break;
        }
    }
    drop(pf_rx);
    let _ = pf_handle.join();
}

pub fn run_eval_cli(args: &[String]) {
    let mut preset = "base-200m";
    let mut ckpt_path: Option<PathBuf> = None;
    let mut val_path = PathBuf::from(DEFAULT_VAL_LOCK);
    let mut windows = 12usize;
    let mut seq_bytes = 2048usize;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = &args[i + 1];
                i += 2;
            }
            "--ckpt" if i + 1 < args.len() => {
                ckpt_path = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--val-corpus" if i + 1 < args.len() => {
                val_path = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--windows" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse() {
                    windows = v;
                }
                i += 2;
            }
            "--seq-bytes" if i + 1 < args.len() => {
                if let Ok(v) = args[i + 1].parse() {
                    seq_bytes = v;
                }
                i += 2;
            }
            _ => i += 1,
        }
    }
    let cfg = Galois04Config::from_preset(preset).expect("unknown preset");
    let mut eng = Galois04Engine::new(cfg, 0x2026_0400);
    if let Some(ref p) = ckpt_path {
        let meta = load_g04_checkpoint(p, &mut eng).expect("failed to load checkpoint");
        println!(
            "[galois-04 eval] loaded '{}' (step={}, bytes_seen={}, best_val_bpb={:.4})",
            p.display(),
            meta.step,
            meta.bytes_seen,
            meta.best_val_bpb
        );
    }
    let mut val_stream =
        Utf8StreamCorpus::open(&val_path, seq_bytes).expect("failed to open val corpus");
    let (vbpb, vdepth) = evaluate_heldout_bpb(&mut eng, &mut val_stream, windows, seq_bytes, 0.45)
        .expect("eval failed");
    println!(
        "[galois-04 eval] preset={} windows={}x{}B | heldout val_bpb={:.4} | mean_ARL_depth={:.2}",
        preset, windows, seq_bytes, vbpb, vdepth
    );
}
