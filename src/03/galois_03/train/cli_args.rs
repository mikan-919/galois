//! CLI argument parser and training configuration for `galois 03 train`.

use std::path::{Path, PathBuf};

use crate::v03::galois_03::artifacts::{
    default_corpus_for_stage, discover_default_cooldown_corpus, G03_CKPT_ROOT, G03_DATA_ROOT,
};

#[derive(Clone, Debug)]
pub struct G03WsdTrainConfig {
    pub preset: String,
    pub stage: String,
    pub run_id: String,
    pub train_corpus: PathBuf,
    pub explicit_train_corpus: bool,
    pub cooldown_corpus: Option<PathBuf>,
    pub cooldown_seq_bytes: Option<usize>,
    pub val_corpus: PathBuf,
    pub ckpt_dir: PathBuf,
    pub explicit_ckpt_dir: bool,
    pub single_ckpt_out: Option<PathBuf>,
    pub resume_ckpt: Option<PathBuf>,
    pub batch_size: usize,
    pub explicit_batch_size: bool,
    pub micro_batch_size: Option<usize>,
    pub seq_bytes: usize,
    pub total_steps: usize,
    pub warmup_steps: usize,
    pub decay_steps: usize,
    pub base_lr: f32,
    pub weight_decay: f32,
    pub grad_clip: f32,
    pub progressive_loops: bool,
    pub fixed_loops: Option<usize>,
    pub train_mode: String, // "joint" | "causal" | "biblock" | "graft"
    pub graft_start_frac: f32,
    pub r2_until_frac: f32,
    pub oracle_period: usize,
    pub biblock_every: usize,
    pub eval_every: usize,
    pub save_every: usize,
    pub keep_local_steps: usize,
    pub seed: u64,
    pub studio_dir: Option<PathBuf>,
    pub hud_enabled: bool,
    pub hud_explicit: bool,
    pub hud_bind: String,
    pub hud_port: Option<u16>,
}

impl Default for G03WsdTrainConfig {
    fn default() -> Self {
        let stage = "s1a_pretrain".to_string();
        let train_corpus = default_corpus_for_stage(&stage);
        let locked_val = Path::new(G03_DATA_ROOT)
            .join("eval_locks")
            .join("heldout_hd_mix_val.utf8");
        let val_corpus = if locked_val.exists() {
            locked_val
        } else if Path::new("data/flagship/galois02_high_density_mix_val.utf8").exists() {
            PathBuf::from("data/flagship/galois02_high_density_mix_val.utf8")
        } else {
            PathBuf::from("data/flagship/fineweb2_ja_val.utf8")
        };
        Self {
            preset: "mini-8m".to_string(),
            stage,
            run_id: "main".to_string(),
            train_corpus,
            explicit_train_corpus: false,
            cooldown_corpus: discover_default_cooldown_corpus(),
            cooldown_seq_bytes: None,
            val_corpus,
            ckpt_dir: PathBuf::from(G03_CKPT_ROOT),
            explicit_ckpt_dir: false,
            single_ckpt_out: None,
            resume_ckpt: None,
            batch_size: 12,
            explicit_batch_size: false,
            micro_batch_size: None,
            seq_bytes: 1024,
            total_steps: 2000,
            warmup_steps: 0,
            decay_steps: 0,
            base_lr: 1.5e-3,
            weight_decay: 0.04,
            grad_clip: 1.0,
            progressive_loops: true,
            fixed_loops: None,
            train_mode: "joint".to_string(),
            graft_start_frac: 0.85,
            r2_until_frac: 0.50,
            oracle_period: 16,
            biblock_every: 1,
            eval_every: 0,
            save_every: 0,
            keep_local_steps: 3,
            seed: 20260377,
            studio_dir: None,
            hud_enabled: true,
            hud_explicit: false,
            hud_bind: "0.0.0.0".to_string(),
            hud_port: None,
        }
    }
}

pub fn parse_g03_train_args(args: &[String]) -> G03WsdTrainConfig {
    let mut cfg = G03WsdTrainConfig::default();
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                cfg.preset = args[i + 1].clone();
                i += 2;
            }
            "--stage" if i + 1 < args.len() => {
                cfg.stage = args[i + 1].clone();
                if !cfg.explicit_train_corpus {
                    cfg.train_corpus = default_corpus_for_stage(&cfg.stage);
                }
                i += 2;
            }
            "--run-id" if i + 1 < args.len() => {
                cfg.run_id = args[i + 1].clone();
                i += 2;
            }
            "--train-corpus" | "--corpus" if i + 1 < args.len() => {
                cfg.train_corpus = PathBuf::from(&args[i + 1]);
                cfg.explicit_train_corpus = true;
                i += 2;
            }
            "--cooldown-corpus" if i + 1 < args.len() => {
                cfg.cooldown_corpus = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--cooldown-seq-bytes" if i + 1 < args.len() => {
                cfg.cooldown_seq_bytes = args[i + 1].parse().ok();
                i += 2;
            }
            "--val-corpus" if i + 1 < args.len() => {
                cfg.val_corpus = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--ckpt-dir" if i + 1 < args.len() => {
                cfg.ckpt_dir = PathBuf::from(&args[i + 1]);
                cfg.explicit_ckpt_dir = true;
                i += 2;
            }
            "--ckpt" if i + 1 < args.len() => {
                let p = PathBuf::from(&args[i + 1]);
                if let Some(parent) = p.parent().filter(|pr| !pr.as_os_str().is_empty()) {
                    cfg.ckpt_dir = parent.to_path_buf();
                    cfg.explicit_ckpt_dir = true;
                }
                cfg.single_ckpt_out = Some(p);
                i += 2;
            }
            "--resume" if i + 1 < args.len() => {
                cfg.resume_ckpt = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                if let Ok(b) = args[i + 1].parse::<usize>() {
                    cfg.batch_size = b.max(1);
                    cfg.explicit_batch_size = true;
                }
                i += 2;
            }
            "--micro-batch" | "--micro-bsz" if i + 1 < args.len() => {
                let raw = args[i + 1].as_str();
                if raw == "0" || raw.eq_ignore_ascii_case("auto") {
                    cfg.micro_batch_size = None;
                } else if let Ok(mb) = raw.parse::<usize>() {
                    cfg.micro_batch_size = Some(mb.max(1));
                }
                i += 2;
            }
            "--seq-bytes" | "--seq" if i + 1 < args.len() => {
                cfg.seq_bytes = args[i + 1].parse().unwrap_or(cfg.seq_bytes);
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                cfg.total_steps = args[i + 1].parse().unwrap_or(cfg.total_steps);
                i += 2;
            }
            "--warmup" if i + 1 < args.len() => {
                cfg.warmup_steps = args[i + 1].parse().unwrap_or(cfg.warmup_steps);
                i += 2;
            }
            "--decay" if i + 1 < args.len() => {
                cfg.decay_steps = args[i + 1].parse().unwrap_or(cfg.decay_steps);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                cfg.base_lr = args[i + 1].parse().unwrap_or(cfg.base_lr);
                i += 2;
            }
            "--wd" if i + 1 < args.len() => {
                cfg.weight_decay = args[i + 1].parse().unwrap_or(cfg.weight_decay);
                i += 2;
            }
            "--clip" if i + 1 < args.len() => {
                cfg.grad_clip = args[i + 1].parse().unwrap_or(cfg.grad_clip);
                i += 2;
            }
            "--loops" if i + 1 < args.len() => {
                let r: usize = args[i + 1].parse().unwrap_or(0);
                cfg.fixed_loops = if r == 0 { None } else { Some(r.clamp(2, 6)) };
                i += 2;
            }
            "--train-mode" | "--mode" if i + 1 < args.len() => {
                cfg.train_mode = args[i + 1].clone();
                i += 2;
            }
            "--graft-start-frac" if i + 1 < args.len() => {
                if let Ok(f) = args[i + 1].parse::<f32>() {
                    cfg.graft_start_frac = f.clamp(0.0, 1.0);
                }
                i += 2;
            }
            "--r2-until-frac" if i + 1 < args.len() => {
                if let Ok(f) = args[i + 1].parse::<f32>() {
                    cfg.r2_until_frac = f.clamp(0.0, 0.95);
                }
                i += 2;
            }
            "--oracle-period" if i + 1 < args.len() => {
                if let Ok(p) = args[i + 1].parse::<usize>() {
                    cfg.oracle_period = p.max(2);
                }
                i += 2;
            }
            "--biblock-every" if i + 1 < args.len() => {
                if let Ok(k) = args[i + 1].parse::<usize>() {
                    cfg.biblock_every = k.max(1);
                }
                i += 2;
            }
            "--eval-every" if i + 1 < args.len() => {
                cfg.eval_every = args[i + 1].parse().unwrap_or(cfg.eval_every);
                i += 2;
            }
            "--save-every" if i + 1 < args.len() => {
                cfg.save_every = args[i + 1].parse().unwrap_or(cfg.save_every);
                i += 2;
            }
            "--keep-steps" if i + 1 < args.len() => {
                cfg.keep_local_steps = args[i + 1].parse().unwrap_or(cfg.keep_local_steps);
                i += 2;
            }
            "--studio-dir" if i + 1 < args.len() => {
                cfg.studio_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--hud" | "--live-hud" => {
                cfg.hud_enabled = true;
                cfg.hud_explicit = true;
                i += 1;
            }
            "--no-hud" => {
                cfg.hud_enabled = false;
                cfg.hud_explicit = true;
                i += 1;
            }
            "--hud-port" if i + 1 < args.len() => {
                cfg.hud_enabled = true;
                cfg.hud_explicit = true;
                cfg.hud_port = args[i + 1].parse().ok();
                i += 2;
            }
            "--hud-bind" if i + 1 < args.len() => {
                cfg.hud_enabled = true;
                cfg.hud_explicit = true;
                cfg.hud_bind = args[i + 1].clone();
                i += 2;
            }
            "--hud-addr" if i + 1 < args.len() => {
                cfg.hud_enabled = true;
                cfg.hud_explicit = true;
                let raw = &args[i + 1];
                if let Some((host, p_str)) = raw.rsplit_once(':') {
                    if !host.is_empty() {
                        cfg.hud_bind = host.to_string();
                    }
                    cfg.hud_port = p_str.parse().ok();
                } else if let Ok(p) = raw.parse::<u16>() {
                    cfg.hud_port = Some(p);
                }
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                cfg.seed = args[i + 1].parse().unwrap_or(cfg.seed);
                i += 2;
            }
            _ => i += 1,
        }
    }
    cfg
}
