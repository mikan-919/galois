//! Project Galois `Galois-03a`: Differentiated causal $O(1)$-memory neural Japanese IME
//! trainer and `.hcpt` (`HCPT03A1`) checkpoint exporter for Halfcut.

pub mod hcpt_export;
pub mod model;
pub mod spec;
pub mod train_ime;
pub mod verify;

use hcpt_export::HcptDtype;
#[cfg(not(feature = "cuda"))]
use hcpt_export::{build_synthetic_canonical_tensors, write_hcpt_file};
use spec::Galois03aSpec;
use train_ime::{load_corpus_or_synthetic, sample_ime_batch, TrainImeConfig, WsdSchedule};

/// Parses a `--key value` flag from CLI args.
fn flag_value(args: &[String], flag: &str) -> Option<String> {
    let mut i = 0;
    while i + 1 < args.len() {
        if args[i] == flag {
            return Some(args[i + 1].clone());
        }
        i += 1;
    }
    None
}

/// Prints parameter comparison table across `micro-gradcheck`, `mini-8m`, `gate-48m`.
fn cmd_spec() {
    println!("Galois-03a vs Galois-03 (Axis-2 Bi-UICE & ParallelWordSurfaceDiffuser removed)");
    for name in ["micro-gradcheck", "mini-8m", "gate-48m"] {
        let s = Galois03aSpec::from_preset(name).expect("valid preset");
        let a = s.param_accounting();
        println!(
            "  preset={:<15} g03a={:>10} g03={:>10} saved={:>10} ({:>5.2}%) bw={:>9} trunk={:>10}",
            s.preset,
            a.galois_03a_total,
            a.galois_03_total,
            a.removed_axis2_params,
            a.savings_pct(),
            a.byte_wing_params,
            a.trunk_params
        );
    }
}

/// Runs verification gates (`G3a-0`..`G3a-4` on GPU builds, CPU gates otherwise).
fn cmd_verify() -> Result<(), String> {
    #[cfg(feature = "cuda")]
    let gates = verify::run_all_gates();
    #[cfg(not(feature = "cuda"))]
    let gates = verify::run_cpu_gates();

    let mut all_ok = true;
    for g in &gates {
        println!(
            "[{}] {} ({}): {}",
            if g.passed { "PASS" } else { "FAIL" },
            g.id,
            g.name,
            g.detail
        );
        all_ok &= g.passed;
    }
    if all_ok {
        Ok(())
    } else {
        Err("one or more Galois-03a verification gates failed".to_string())
    }
}

/// Runs `train-ime` subcommand.
fn cmd_train_ime(args: &[String]) -> Result<(), String> {
    let mut cfg = TrainImeConfig::default();
    if let Some(v) = flag_value(args, "--preset") {
        cfg.preset = v;
    }
    cfg.data_path = flag_value(args, "--data");
    cfg.warm_start_g03 = flag_value(args, "--warm-start-g03");
    cfg.warm_start_g02 = flag_value(args, "--warm-start-g02");
    if let Some(v) = flag_value(args, "--steps") {
        cfg.steps = v.parse().map_err(|_| format!("invalid --steps '{}'", v))?;
    }
    if let Some(v) = flag_value(args, "--batch") {
        cfg.batch = v.parse().map_err(|_| format!("invalid --batch '{}'", v))?;
    }
    if let Some(v) = flag_value(args, "--seq-bytes") {
        cfg.seq_bytes = v
            .parse()
            .map_err(|_| format!("invalid --seq-bytes '{}'", v))?;
    }
    if let Some(v) = flag_value(args, "--lr") {
        cfg.lr = v.parse().map_err(|_| format!("invalid --lr '{}'", v))?;
    }
    cfg.ckpt_path = flag_value(args, "--ckpt");
    cfg.export_hcpt_path = flag_value(args, "--export-hcpt");
    if let Some(v) = flag_value(args, "--dtype") {
        cfg.dtype = v;
    }

    let spec = Galois03aSpec::from_preset(&cfg.preset)?;
    let dtype = HcptDtype::from_str_flag(&cfg.dtype)?;
    let corpus = load_corpus_or_synthetic(cfg.data_path.as_deref(), cfg.seq_bytes.max(128))?;
    let sched = WsdSchedule::new(cfg.lr, cfg.steps.max(1));

    println!(
        "train-ime preset={} steps={} batch={} seq_bytes={} lr={:.2e} dtype={} corpus_bytes={}",
        spec.preset,
        cfg.steps,
        cfg.batch,
        cfg.seq_bytes,
        cfg.lr,
        dtype.as_str(),
        corpus.len()
    );

    #[cfg(feature = "cuda")]
    {
        let mut model = model::Galois03aModel::new(spec.clone(), 1337)?;
        if let Some(ref p) = cfg.warm_start_g03 {
            model.load_any_checkpoint(std::path::Path::new(p))?;
            println!("warm-started from checkpoint: {}", p);
        }
        let log_every = if cfg.steps >= 500 { 100 } else { 5 };
        let multi_corpus = flag_value(args, "--multi-data")
            .map(|mp| load_corpus_or_synthetic(Some(&mp), cfg.seq_bytes.max(128)))
            .transpose()?;
        let val_corpus = flag_value(args, "--val-data")
            .map(|vp| load_corpus_or_synthetic(Some(&vp), cfg.seq_bytes.max(128)))
            .transpose()?;
        let t_train0 = std::time::Instant::now();
        for step in 0..cfg.steps {
            let lr = sched.lr_at(step);
            let src_corpus = if (step % 3) == 2 {
                multi_corpus.as_deref().unwrap_or(&corpus)
            } else {
                &corpus
            };
            let (seqs, _flat_w, _active) =
                sample_ime_batch(src_corpus, step, cfg.batch, cfg.seq_bytes);
            let refs: Vec<&[u8]> = seqs.iter().map(|s| s.as_slice()).collect();
            let (loss, bpb, gnorm) =
                model.train_batch_ime_masked(&refs, lr, cfg.wd, cfg.grad_clip, step)?;
            if step == 0 || (step + 1) % log_every == 0 || step + 1 == cfg.steps {
                println!(
                    "  step={:>5}/{} lr={:.2e} masked_nll={:.4} masked_bpb={:.4} grad_norm={:.3} elapsed={:.1}s",
                    step + 1,
                    cfg.steps,
                    lr,
                    loss,
                    bpb,
                    gnorm,
                    t_train0.elapsed().as_secs_f32()
                );
            }
        }
        if let Some(ref vc) = val_corpus {
            let mut val_bpb_sum = 0.0f64;
            let val_batches = 8usize;
            for vb in 0..val_batches {
                let (vseqs, _, _) = sample_ime_batch(vc, vb * 3 + 2, cfg.batch, cfg.seq_bytes);
                let vrefs: Vec<&[u8]> = vseqs.iter().map(|s| s.as_slice()).collect();
                val_bpb_sum += model.eval_causal_bpb(&vrefs);
            }
            model.last_val_bpb = val_bpb_sum / (val_batches as f64);
            println!("  val_causal_bpb={:.4}", model.last_val_bpb);
        }
        for sample_key in [
            "konnichiwa",
            "nihongo",
            "toukyou",
            "arigatou",
            "knnchwa",
            "knnchw",
            "nhng",
            "tkyo",
            "tky",
            "rgt",
            "kawagoe",
        ] {
            if let Ok(conv) = model.convert_ime(sample_key, 48) {
                println!("  preview <IN>{}<OUT>{}<COMMIT>", sample_key, conv);
            }
        }
        if let Some(ref ckpt) = cfg.ckpt_path {
            let tensors = model.collect_causal_hcpt_tensors()?;
            let bytes =
                model::save_g03a_ckpt(ckpt, &spec, model.step, model.last_val_bpb, &tensors)?;
            println!("saved checkpoint '{}' ({} bytes)", ckpt, bytes);
        }
        if let Some(ref out) = cfg.export_hcpt_path {
            let hash = model.export_hcpt(out, dtype)?;
            println!(
                "exported HCPT03A1 '{}' dtype={} fnv1a64=0x{:016x}",
                out,
                dtype.as_str(),
                hash
            );
        }
        if let Some(out_i8) = flag_value(args, "--export-hcpt-i8") {
            let hash = model.export_hcpt(&out_i8, HcptDtype::I8RowScale)?;
            println!(
                "exported HCPT03A1 '{}' dtype=i8 fnv1a64=0x{:016x}",
                out_i8, hash
            );
        }
        return Ok(());
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (
            sched,
            sample_ime_batch(&corpus, 0, cfg.batch, cfg.seq_bytes),
        );
        let tensors = build_synthetic_canonical_tensors(&spec);
        if let Some(ref ckpt) = cfg.ckpt_path {
            let bytes = model::save_g03a_ckpt(ckpt, &spec, cfg.steps as u64, 0.0, &tensors)?;
            println!("saved CPU-fallback checkpoint '{}' ({} bytes)", ckpt, bytes);
        }
        if let Some(ref out) = cfg.export_hcpt_path {
            let hash = write_hcpt_file(out, &spec, cfg.steps as u64, 0.0, dtype, &tensors)?;
            println!(
                "exported CPU-fallback HCPT03A1 '{}' fnv1a64=0x{:016x}",
                out, hash
            );
        }
        Ok(())
    }
}

/// Runs `export-hcpt` subcommand (supports converting live `*.g03.ckpt` or `*.g03a.ckpt` -> `.hcpt`).
fn cmd_export_hcpt(args: &[String]) -> Result<(), String> {
    let preset = flag_value(args, "--preset").unwrap_or_else(|| "micro-gradcheck".to_string());
    let out_path = flag_value(args, "--out")
        .ok_or_else(|| "export-hcpt requires --out <path.hcpt>".to_string())?;
    let dtype_str = flag_value(args, "--dtype").unwrap_or_else(|| "bf16".to_string());
    let step: u64 = flag_value(args, "--step")
        .map(|s| s.parse().unwrap_or(0))
        .unwrap_or(0);
    let val_bpb: f64 = flag_value(args, "--val-bpb")
        .map(|s| s.parse().unwrap_or(0.0))
        .unwrap_or(0.0);

    let spec = Galois03aSpec::from_preset(&preset)?;
    let dtype = HcptDtype::from_str_flag(&dtype_str)?;

    if let Some(in_path) = flag_value(args, "--in") {
        let p = std::path::Path::new(&in_path);
        if !p.exists() {
            return Err(format!("input checkpoint '{}' does not exist", in_path));
        }
        if let Ok(payload) = model::load_hcpt_payload_from_ckpt(p) {
            let (summary, tensors) = hcpt_export::decode_hcpt_tensors(&payload)?;
            let src_spec = Galois03aSpec::from_preset(&summary.preset)?;
            let hash = hcpt_export::write_hcpt_file(
                &out_path,
                &src_spec,
                summary.step,
                summary.val_bpb,
                dtype,
                &tensors,
            )?;
            println!(
                "exported '{}' from '{}' preset={} dtype={} tensors={} fnv1a64=0x{:016x}",
                out_path,
                in_path,
                src_spec.preset,
                dtype.as_str(),
                tensors.len(),
                hash
            );
            return Ok(());
        }
        #[cfg(feature = "cuda")]
        {
            let mut m = model::Galois03aModel::new(spec.clone(), 20260303)?;
            m.warm_start_from_g03(p)?;
            let hash = m.export_hcpt(&out_path, dtype)?;
            println!(
                "exported Galois-03 warm-start '{}' -> '{}' preset={} dtype={} step={} fnv1a64=0x{:016x}",
                in_path,
                out_path,
                spec.preset,
                dtype.as_str(),
                m.step,
                hash
            );
            return Ok(());
        }
    }

    #[cfg(feature = "cuda")]
    {
        let mut m = model::Galois03aModel::new(spec.clone(), 20260303)?;
        m.step = step;
        m.last_val_bpb = val_bpb;
        let hash = m.export_hcpt(&out_path, dtype)?;
        println!(
            "exported initialized Galois-03a '{}' preset={} dtype={} fnv1a64=0x{:016x}",
            out_path,
            spec.preset,
            dtype.as_str(),
            hash
        );
        return Ok(());
    }

    #[cfg(not(feature = "cuda"))]
    {
        let tensors = build_synthetic_canonical_tensors(&spec);
        let hash = write_hcpt_file(&out_path, &spec, step, val_bpb, dtype, &tensors)?;
        println!(
            "exported canonical HCPT03A1 '{}' preset={} dtype={} tensors={} fnv1a64=0x{:016x}",
            out_path,
            spec.preset,
            dtype.as_str(),
            tensors.len(),
            hash
        );
        Ok(())
    }
}

/// Runs `convert` interactive IME smoke test under `UTF8_DFA`.
fn cmd_convert(args: &[String]) -> Result<(), String> {
    let preset = flag_value(args, "--preset").unwrap_or_else(|| "micro-gradcheck".to_string());
    let keys = flag_value(args, "--keys").unwrap_or_else(|| "kntw".to_string());
    let max_bytes: usize = flag_value(args, "--max-bytes")
        .map(|s| s.parse().unwrap_or(64))
        .unwrap_or(64);
    let spec = Galois03aSpec::from_preset(&preset)?;

    #[cfg(feature = "cuda")]
    {
        let mut m = model::Galois03aModel::new(spec, 7)?;
        if let Some(ckpt) = flag_value(args, "--ckpt") {
            m.load_any_checkpoint(std::path::Path::new(&ckpt))?;
        }
        let converted = m.convert_ime(&keys, max_bytes)?;
        println!("<IN>{}<OUT>{}<COMMIT>", keys, converted);
        return Ok(());
    }

    #[cfg(not(feature = "cuda"))]
    {
        let _ = (spec, max_bytes);
        println!(
            "<IN>{}<OUT>(requires --features cuda GPU build)<COMMIT>",
            keys
        );
        Ok(())
    }
}

/// Main CLI dispatcher invoked via `galois 03a`.
pub fn run_cli(args: &[String]) {
    let cmd = args.first().map(|s| s.as_str()).unwrap_or("spec");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    let res = match cmd {
        "spec" => {
            cmd_spec();
            Ok(())
        }
        "verify" => cmd_verify(),
        "train-ime" => cmd_train_ime(rest),
        "export-hcpt" => cmd_export_hcpt(rest),
        "convert" => cmd_convert(rest),
        "help" | "--help" | "-h" => {
            println!("Usage: galois 03a <spec|verify|train-ime|export-hcpt|convert> [flags]");
            Ok(())
        }
        other => Err(format!(
            "unknown subcommand '{}'; expected spec|verify|train-ime|export-hcpt|convert",
            other
        )),
    };
    if let Err(e) = res {
        eprintln!("galois 03a error: {}", e);
        std::process::exit(1);
    }
}
