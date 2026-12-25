//! `Galois-02` (`src/02/galois_02`) — 2nd-Generation Tokenizer-Free Dynamic-Token Engine:
//!   - **3-Tier Self-Synchronizing `UICE-Net`** (`~14–16 UTF-8 Bytes / Trunk Step`, `0%` Phase Drift, `0.00 BPB` Tax)
//!   - **Delayed (`m' <= M - 2`) O(1) 128-Slot `U-MES-KV` Exact Copy Bridge**
//!   - **Shared-Bank Read/Write `Looped 4-Expert MES-MoE` Trunk** (`385M` Unique -> `1.0B` Effective @ `R=3`)
//!   - **Process-Decoupled Zero-Dependency Web Studio GUI** (`RC-Muon + WSD`, 100% VRAM release on Pause)

pub mod blocks;
pub mod byte_wing;
pub mod chinchilla_break;
pub mod concept_engram;
pub mod cutter;
pub mod ffi;
pub mod minidora_eval;
pub mod model;
pub mod posttrain;
pub mod profile;
pub mod spec;
pub mod studio;
pub mod tier1_char;
pub mod tier2_word;
pub mod tier3_trunk;
pub mod train_wsd;
pub mod verify;

use std::path::PathBuf;

use self::model::Galois02Model;
use self::spec::{print_all_presets, resolve_preset};
use self::studio::supervisor::run_studio_server;
use self::train_wsd::{run_wsd_training, WsdTrainConfig};
use self::verify::run_verification_suite;

pub fn print_help() {
    println!("Galois-02: 3-Tier Self-Sync UICE-Net x Shared-Bank Looped 4-Expert MES-MoE");
    println!("Usage:");
    println!(
        "  galois 02 verify                        Run all 5 mathematical & GPU verification gates"
    );
    println!("  galois 02 spec                          Print scale presets (micro / mini-8m / gate-48m / base-145m / pro-385m)");
    println!("  galois 02 studio [--host 127.0.0.1] [--port 8084] Launch Process-Decoupled Web Studio GUI (0 MB Supervisor VRAM)");
    println!("  galois 02 train [options]               Run direct CLI WSD + RC-Muon + Progressive Loop training");
    println!("  galois 02 generate --ckpt <path> [...]  Generate valid UTF-8 text from a Galois-02 checkpoint");
    println!("  galois 02 sft [--base-ckpt <path>]      Run Stage-2 response-masked Chat SFT");
    println!("  galois 02 dpo [--sft-ckpt <path>]       Run Stage-3 DPO preference alignment");
    println!(
        "  galois 02 chat [--ckpt <path>] [...]    Interactive / multi-turn conversational chat"
    );
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("verify");
    match sub {
        "help" | "--help" | "-h" => print_help(),
        "spec" | "--spec" | "presets" => print_all_presets(),
        "verify" | "--verify" | "test" => run_verification_suite(),
        "studio" | "--studio" | "gui" => {
            let mut host = "127.0.0.1".to_string();
            let mut port = 8084u16;
            let mut studio_dir = PathBuf::from("checkpoints_galois_02/studio_ipc");
            let mut ckpt_dir = PathBuf::from("checkpoints_galois_02/studio_run");
            let mut i = 1usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--host" if i + 1 < args.len() => {
                        host = args[i + 1].clone();
                        i += 2;
                    }
                    "--port" if i + 1 < args.len() => {
                        port = args[i + 1].parse().unwrap_or(8084);
                        i += 2;
                    }
                    "--studio-dir" if i + 1 < args.len() => {
                        studio_dir = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    "--ckpt-dir" if i + 1 < args.len() => {
                        ckpt_dir = PathBuf::from(&args[i + 1]);
                        i += 2;
                    }
                    _ => i += 1,
                }
            }
            run_studio_server(&host, port, studio_dir, ckpt_dir);
        }
        "train" | "worker" => {
            let cfg = parse_train_args(&args[1..]);
            if let Err(e) = run_wsd_training(cfg) {
                eprintln!("[Galois-02] Training error: {}", e);
                std::process::exit(1);
            }
        }
        "generate" | "gen" => {
            run_generate_subcmd(&args[1..]);
        }
        "sft" => {
            posttrain::run_sft_cli(&args[1..]);
        }
        "dpo" => {
            posttrain::run_dpo_cli(&args[1..]);
        }
        "chat" => {
            posttrain::run_chat_cli(&args[1..]);
        }
        "engram-bench" | "engram" => {
            concept_engram::run_engram_bench_cli(&args[1..]);
        }
        "profile" | "bench-speed" => {
            profile::run_profile_cli(&args[1..]);
        }
        "minidora-bench" | "minidora" => {
            minidora_eval::run_minidora_bench_cli(&args[1..]);
        }
        "chinchilla-bench" | "chinchilla" => {
            chinchilla_break::run_chinchilla_bench_cli(&args[1..]);
        }
        "diagnose" | "diag" => {
            let mut ckpt = String::from("checkpoints_galois_02/studio_run/latest.galois02.ckpt");
            let mut val_path = if std::path::Path::new(
                "data/flagship/galois02_high_density_mix_val.utf8",
            )
            .exists()
            {
                PathBuf::from("data/flagship/galois02_high_density_mix_val.utf8")
            } else {
                PathBuf::from("data/flagship/fineweb2_ja_val.utf8")
            };
            let mut idx = 1usize;
            while idx < args.len() {
                match args[idx].as_str() {
                    "--ckpt" if idx + 1 < args.len() => {
                        ckpt = args[idx + 1].clone();
                        idx += 2;
                    }
                    "--val-corpus" if idx + 1 < args.len() => {
                        val_path = PathBuf::from(&args[idx + 1]);
                        idx += 2;
                    }
                    _ => idx += 1,
                }
            }
            let (mut model, meta) = Galois02Model::load_checkpoint(&PathBuf::from(&ckpt))
                .expect("Failed to load checkpoint for diagnose");
            println!(
                "[Diagnose] Loaded {} | preset={} | step={}/{} | phase={} | best_val_bpb={:.5} | total_bytes_seen={:.2} MB | val={}",
                ckpt,
                meta.preset_name,
                meta.step,
                meta.total_steps,
                meta.wsd_phase,
                meta.best_val_bpb,
                (meta.total_bytes_seen as f64) / (1024.0 * 1024.0),
                val_path.display()
            );
            let val = train_wsd::RealUtf8Corpus::load(&val_path, None).expect("load val corpus");
            let slices = val.strided_val_batch(16, 1024);
            model.diagnose_pathways(&slices, model.spec.default_loops);
        }
        _ => {
            print_help();
        }
    }
}

fn parse_train_args(args: &[String]) -> WsdTrainConfig {
    let mut cfg = WsdTrainConfig::default();
    let mut breaker_flag = false;
    let mut batch_set = false;
    let mut seq_set = false;
    let mut lr_set = false;
    let mut train_set = false;
    let mut val_set = false;
    let mut slots_set = false;
    let mut moe_set = false;
    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                cfg.preset = args[i + 1].clone();
                i += 2;
            }
            "--train-corpus" if i + 1 < args.len() => {
                cfg.train_corpus = PathBuf::from(&args[i + 1]);
                train_set = true;
                i += 2;
            }
            "--val-corpus" if i + 1 < args.len() => {
                cfg.val_corpus = PathBuf::from(&args[i + 1]);
                val_set = true;
                i += 2;
            }
            "--ckpt-dir" if i + 1 < args.len() => {
                cfg.ckpt_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--resume" if i + 1 < args.len() => {
                cfg.resume_ckpt = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                cfg.batch_size = args[i + 1].parse().unwrap_or(cfg.batch_size);
                batch_set = true;
                i += 2;
            }
            "--seq-bytes" if i + 1 < args.len() => {
                cfg.seq_bytes = args[i + 1].parse().unwrap_or(cfg.seq_bytes);
                seq_set = true;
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
                lr_set = true;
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
                cfg.fixed_loops = if r == 0 { None } else { Some(r.clamp(1, 6)) };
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
            "--studio-dir" if i + 1 < args.len() => {
                cfg.studio_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                cfg.seed = args[i + 1].parse().unwrap_or(cfg.seed);
                i += 2;
            }
            "--breaker" | "--chinchilla-breaker" => {
                breaker_flag = true;
                cfg.dynamic_multiloop = true;
                i += 1;
            }
            "--moe" if i + 1 < args.len() => {
                cfg.moe_mode = args[i + 1].to_ascii_lowercase();
                moe_set = true;
                i += 2;
            }
            "--engram-slots" | "--slots" if i + 1 < args.len() => {
                cfg.engram_slots = args[i + 1].parse().unwrap_or(0);
                slots_set = true;
                i += 2;
            }
            "--k-exp" if i + 1 < args.len() => {
                cfg.multirate_k_exp = args[i + 1].parse().unwrap_or(7).max(1);
                i += 2;
            }
            _ => i += 1,
        }
    }
    if breaker_flag {
        let sp = resolve_preset(&cfg.preset);
        if !moe_set {
            cfg.moe_mode = "lite".to_string();
        }
        if !slots_set {
            cfg.engram_slots = if sp.d2 >= 256 { 65_536 } else { 131_072 };
        }
        if !seq_set {
            cfg.seq_bytes = 1024;
        }
        if !batch_set {
            cfg.batch_size = if sp.d3 >= 1024 { 8 } else { 16 };
        }
        if !lr_set {
            cfg.base_lr = if sp.d3 >= 1024 {
                1.2e-3
            } else if sp.d3 >= 512 {
                1.5e-3
            } else {
                1.8e-3
            };
        }
        if !train_set {
            if std::path::Path::new("data/flagship/galois02_chinchilla_11g_train.utf8").exists() {
                cfg.train_corpus =
                    PathBuf::from("data/flagship/galois02_chinchilla_11g_train.utf8");
            } else if std::path::Path::new("data/flagship/galois02_high_density_mix_train.utf8")
                .exists()
            {
                cfg.train_corpus =
                    PathBuf::from("data/flagship/galois02_high_density_mix_train.utf8");
            }
        }
        if !val_set
            && std::path::Path::new("data/flagship/galois02_high_density_mix_val.utf8").exists()
        {
            cfg.val_corpus = PathBuf::from("data/flagship/galois02_high_density_mix_val.utf8");
        }
    }
    cfg
}

fn run_generate_subcmd(args: &[String]) {
    let mut ckpt_opt: Option<PathBuf> = None;
    let mut preset = String::from("mini-8m");
    let mut prompt = String::from("Galois-02: ");
    let mut max_bytes = 128usize;
    let mut loops_opt: Option<usize> = None;
    let mut temp = 0.8f32;
    let mut top_p = 0.9f32;
    let mut seed = 20261218u64;

    let mut i = 0usize;
    while i < args.len() {
        match args[i].as_str() {
            "--ckpt" if i + 1 < args.len() => {
                ckpt_opt = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--prompt" if i + 1 < args.len() => {
                prompt = args[i + 1].clone();
                i += 2;
            }
            "--bytes" if i + 1 < args.len() => {
                max_bytes = args[i + 1].parse().unwrap_or(128);
                i += 2;
            }
            "--loops" if i + 1 < args.len() => {
                loops_opt = args[i + 1].parse().ok();
                i += 2;
            }
            "--temp" if i + 1 < args.len() => {
                temp = args[i + 1].parse().unwrap_or(0.8);
                i += 2;
            }
            "--top-p" if i + 1 < args.len() => {
                top_p = args[i + 1].parse().unwrap_or(0.9);
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap_or(20261218);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let (model, default_r, eng_opt) = if let Some(ref cp) = ckpt_opt {
        let (m, meta) = Galois02Model::load_checkpoint(cp).expect("Failed to load checkpoint");
        let ep = chinchilla_break::JointSparseEngram::companion_path(cp);
        let eng = if ep.exists() {
            Some(
                chinchilla_break::JointSparseEngram::load_checkpoint(&ep)
                    .expect("Failed to load companion JointSparseEngram checkpoint"),
            )
        } else {
            None
        };
        (m, meta.active_loops, eng)
    } else {
        let sp = resolve_preset(&preset);
        let r = sp.default_loops;
        (Galois02Model::new(sp, seed), r, None)
    };
    let r = loops_opt.unwrap_or(default_r).clamp(1, 6);
    let out = if let Some(ref eng) = eng_opt {
        chinchilla_break::generate_utf8_with_engram(
            &model,
            eng,
            prompt.as_bytes(),
            max_bytes,
            r,
            temp,
            top_p,
            seed,
        )
    } else {
        model.generate_utf8(prompt.as_bytes(), max_bytes, r, temp, top_p, seed)
    };
    println!("{}", String::from_utf8_lossy(&out));
}
