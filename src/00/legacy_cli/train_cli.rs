#[allow(unused_imports)]
use super::*;

pub(crate) fn run_train_cli(args: &[String]) {
    let mut arch = "galois".to_string();
    let mut train_path: Option<String> = None;
    let mut val_path: Option<String> = None;
    let mut save_path: Option<String> = None;
    let mut resume_path: Option<String> = None;
    let mut log_csv: Option<String> = None;
    let mut dim = 768usize;
    let mut n_heads = 12usize;
    let mut n_layers = 12usize;
    let mut vocab_size = 50257usize;
    let mut seq_len = 2048usize;
    let mut batch_size = 4usize; // micro-batch size (saturates Tensor Cores & SMs!)
    let mut grad_accum = 4usize; // 4 x 4 x 2048 = 32,768 tok/step
    let mut steps = 74500usize; // ~2.44B tokens (Chinchilla optimal for 122M!)
    let mut lr = 6.0e-4f32;
    let mut wd = 0.1f32;
    let mut grad_clip = 1.0f32;
    let mut log_every = 10usize;
    let mut eval_every = 250usize;
    let mut save_every = 1000usize;
    let mut max_minutes: Option<f64> = None;
    let mut outer_passes_opt: Option<usize> = None;
    let mut mtp_weight_opt: Option<f32> = None;
    let mut recycle_ffn_opt: Option<bool> = None;
    let mut use_relu2 = false;
    let mut use_canon = false;
    let mut use_v_res_opt: Option<bool> = None;
    let mut use_normuon = false;
    let mut adaptive_head = 0usize;
    let mut tail_rank = 192usize;
    let mut ffn_opt: Option<String> = None;
    let mut use_wsd = false;
    let mut stateful_kv = false;
    let mut train_stream = false;
    let mut grad_ckpt = false;
    let mut local_blocks = false;
    let mut surprise_scan = 0usize;
    let mut swa_prefix = 0usize;
    let mut loop_mode_str = String::from("none");
    let mut loop_iters = 1usize;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--arch" if i + 1 < args.len() => {
                arch = args[i + 1].clone();
                i += 2;
            }
            "--train" if i + 1 < args.len() => {
                train_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--val" if i + 1 < args.len() => {
                val_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--save" if i + 1 < args.len() => {
                save_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--resume" if i + 1 < args.len() => {
                resume_path = Some(args[i + 1].clone());
                i += 2;
            }
            "--log-csv" if i + 1 < args.len() => {
                log_csv = Some(args[i + 1].clone());
                i += 2;
            }
            "--dim" if i + 1 < args.len() => {
                dim = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--heads" if i + 1 < args.len() => {
                n_heads = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--layers" if i + 1 < args.len() => {
                n_layers = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--vocab" if i + 1 < args.len() => {
                vocab_size = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--seq" if i + 1 < args.len() => {
                seq_len = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch_size = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--grad-accum" if i + 1 < args.len() => {
                grad_accum = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                lr = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--wd" if i + 1 < args.len() => {
                wd = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--grad-clip" if i + 1 < args.len() => {
                grad_clip = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--log-every" if i + 1 < args.len() => {
                log_every = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--eval-every" if i + 1 < args.len() => {
                eval_every = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--save-every" if i + 1 < args.len() => {
                save_every = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--max-minutes" if i + 1 < args.len() => {
                max_minutes = Some(args[i + 1].parse().unwrap());
                i += 2;
            }
            "--outer-passes" if i + 1 < args.len() => {
                outer_passes_opt = Some(args[i + 1].parse().unwrap());
                i += 2;
            }
            "--mtp-weight" if i + 1 < args.len() => {
                mtp_weight_opt = Some(args[i + 1].parse().unwrap());
                i += 2;
            }
            "--recycle-detail-ffn" => {
                recycle_ffn_opt = Some(true);
                i += 1;
            }
            "--no-recycle-detail-ffn" => {
                recycle_ffn_opt = Some(false);
                i += 1;
            }
            "--relu2" => {
                use_relu2 = true;
                i += 1;
            }
            "--canon" => {
                use_canon = true;
                i += 1;
            }
            "--v-res" => {
                use_v_res_opt = Some(true);
                i += 1;
            }
            "--opt" if i + 1 < args.len() => {
                use_normuon = args[i + 1] == "muon" || args[i + 1] == "normuon";
                i += 2;
            }
            "--adaptive-head" if i + 1 < args.len() => {
                adaptive_head = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--tail-rank" if i + 1 < args.len() => {
                tail_rank = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--ffn" if i + 1 < args.len() => {
                ffn_opt = Some(args[i + 1].clone());
                i += 2;
            }
            "--wsd" => {
                use_wsd = true;
                i += 1;
            }
            "--stateful-kv" => {
                stateful_kv = true;
                i += 1;
            }
            "--train-stream" => {
                train_stream = true;
                i += 1;
            }
            "--grad-ckpt" => {
                grad_ckpt = true;
                i += 1;
            }
            "--local-blocks" => {
                local_blocks = true;
                i += 1;
            }
            "--surprise-scan" if i + 1 < args.len() => {
                surprise_scan = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--swa-prefix" if i + 1 < args.len() => {
                swa_prefix = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--loop-mode" if i + 1 < args.len() => {
                loop_mode_str = args[i + 1].clone();
                i += 2;
            }
            "--loop-iters" if i + 1 < args.len() => {
                loop_iters = args[i + 1].parse().unwrap();
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    let (
        n_entry,
        n_exit,
        coarse_layers,
        coarse_loops,
        lifting_phases,
        def_outer,
        def_recycle,
        def_mtp,
        use_attn_gate,
        use_v_res,
        use_detail_mlp,
    ) = if arch == "galois4" {
        // Galois v4 (All 3 Margin-Spending Ideas):
        //   1. 2-Pass Staggered Outer-Loop (φ=0 -> φ=1) sharing all 122M weights (24 effective layers!)
        //   2. Dual-Scale Coarse FFN Weight Recycling on high-freq detail stream (0 extra matrix params!)
        //   3. Multi-Token Prediction (t+2) auxiliary loss during training (0 inference cost!)
        let rem = n_layers.saturating_sub(2).max(3);
        let nl2 = (rem / 5).max(1);
        let nl4 = (rem / 5).max(1);
        let nl8 = rem.saturating_sub(nl2 + nl4).max(1);
        (
            1usize,
            1usize,
            vec![nl2, nl4, nl8],
            vec![1usize, 1usize, 1usize],
            vec![0usize],
            2usize,
            true,
            0.25f32,
            false,
            true,
            false,
        )
    } else if arch == "galois3" {
        (
            3usize,
            3usize,
            vec![2usize, 1usize],
            vec![1usize, 1usize],
            vec![0usize, 1usize],
            1usize,
            false,
            0.0f32,
            true,
            true,
            true,
        )
    } else if arch == "galois2" {
        let rem = n_layers.saturating_sub(4).max(3);
        let nl8 = (rem / 4).max(1);
        let nl4 = (rem / 4).max(1);
        let nl2 = rem.saturating_sub(nl4 + nl8).max(1);
        (
            2usize,
            2usize,
            vec![nl2, nl4, nl8],
            vec![1usize, 1usize, 3usize],
            vec![0usize],
            1usize,
            false,
            0.0f32,
            false,
            false,
            false,
        )
    } else {
        let rem = n_layers.saturating_sub(2).max(3);
        let nl2 = (rem / 5).max(1);
        let nl4 = (rem / 5).max(1);
        let nl8 = rem.saturating_sub(nl2 + nl4).max(1);
        (
            1usize,
            1usize,
            vec![nl2, nl4, nl8],
            vec![1usize, 1usize, 1usize],
            vec![0usize],
            1usize,
            false,
            0.0f32,
            false,
            false,
            false,
        )
    };

    let cfg = ModelConfig {
        vocab_size,
        dim,
        n_heads,
        n_layers,
        n_entry,
        n_exit,
        coarse_layers,
        coarse_loops,
        lifting_phases,
        outer_passes: outer_passes_opt.unwrap_or(def_outer),
        recycle_detail_ffn: recycle_ffn_opt.unwrap_or(def_recycle),
        mtp_weight: mtp_weight_opt.unwrap_or(def_mtp),
        use_attn_gate,
        use_v_res: use_v_res_opt.unwrap_or(use_v_res),
        use_detail_mlp,
        use_relu2,
        use_canon,
        use_normuon,
        adaptive_head,
        tail_rank,
        coarse_scale_init: 0.8,
        even_gate_init: 0.5,
        swa_window: Some(256),
        rope_base: 10000.0,
    };

    let is_byte_mode = vocab_size <= 256 || arch == "byte_hnet";
    let mut train_shard = train_path.as_ref().map(|p| {
        if is_byte_mode {
            TokenShard::open_u8(p).expect("Failed to open --train u8 shard")
        } else {
            TokenShard::open(p).expect("Failed to open --train shard")
        }
    });
    let mut val_shard = val_path.as_ref().map(|p| {
        if is_byte_mode {
            TokenShard::open_u8(p).expect("Failed to open --val u8 shard")
        } else {
            TokenShard::open(p).expect("Failed to open --val shard")
        }
    });
    let mut rng = Rng::new(2026);
    let tok_per_step = batch_size * seq_len * grad_accum;

    println!("╭───────────────── Project Galois Rust+CUDA Trainer ─────────────────╮");
    println!("│ Backend : {:<56} │", backend::backend_name());
    println!(
        "│ Arch    : {:<10} | d={}, H={}, L={} (coarse={:?})         │",
        arch, dim, n_heads, n_layers, cfg.coarse_layers
    );
    println!(
        "│ Batch   : B={} x GA={} x L={} = {} tok/step                │",
        batch_size, grad_accum, seq_len, tok_per_step
    );
    println!(
        "│ Budget  : {} steps = {:.2}B tokens                              │",
        steps,
        (steps * tok_per_step) as f64 / 1e9
    );
    if let Some(ref ts) = train_shard {
        println!(
            "│ Dataset : {:.2}B train tokens (u16 shard)                        │",
            ts.num_tokens as f64 / 1e9
        );
    } else {
        println!("│ Dataset : synthetic pattern (pass --train data/train.bin)        │");
    }
    if let Some(ref sp) = save_path {
        println!(
            "│ Ckpt    : {} (every {} steps, atomic save)       │",
            sp, save_every
        );
    }
    if let Some(ref cp) = log_csv {
        println!("│ CSV Log : {:<56} │", cp);
    }
    if let Some(mm) = max_minutes {
        println!(
            "│ Limit   : {:<56} │",
            format!("{:.1} minutes (Wall-Clock auto-stop)", mm)
        );
    }
    println!("╰────────────────────────────────────────────────────────────────────╯");

    let mut stdin_reader: Option<std::io::BufReader<std::io::Stdin>> = if train_stream {
        Some(std::io::BufReader::with_capacity(
            4 * 1024 * 1024,
            std::io::stdin(),
        ))
    } else {
        None
    };
    let mut read_stream_batch = |bsz: usize| -> (Vec<usize>, Vec<usize>) {
        use std::io::Read;
        let reader = stdin_reader.as_mut().expect("--train-stream stdin missing");
        let n_tok = seq_len + 1;
        let mut raw = vec![0u8; bsz * n_tok * 2];
        reader
            .read_exact(&mut raw)
            .expect("EOF or error reading --train-stream u16 tokens from stdin");
        let mut bx = Vec::with_capacity(bsz * seq_len);
        let mut by = Vec::with_capacity(bsz * seq_len);
        for b in 0..bsz {
            let base = b * n_tok * 2;
            for k in 0..seq_len {
                let x_id = u16::from_le_bytes([raw[base + k * 2], raw[base + k * 2 + 1]]) as usize;
                let y_id =
                    u16::from_le_bytes([raw[base + (k + 1) * 2], raw[base + (k + 1) * 2 + 1]])
                        as usize;
                bx.push(x_id % vocab_size);
                by.push(y_id % vocab_size);
            }
        }
        (bx, by)
    };

    let sample_batch =
        |shard: &mut Option<TokenShard>, rng: &mut Rng, bsz: usize| -> (Vec<usize>, Vec<usize>) {
            let mut bx = Vec::with_capacity(bsz * seq_len);
            let mut by = Vec::with_capacity(bsz * seq_len);
            for _ in 0..bsz {
                if let Some(s) = shard.as_mut() {
                    let max_start = s.num_tokens - (seq_len as u64) - 1;
                    let pos = rng.next_u64() % max_start.max(1);
                    let (x, y) = s.read_window(pos, seq_len).expect("shard read error");
                    bx.extend_from_slice(&x);
                    by.extend_from_slice(&y);
                } else {
                    let start = (rng.next_u64() as usize) % vocab_size;
                    for k in 0..seq_len {
                        bx.push((start + k) % vocab_size);
                        by.push((start + k + 1) % vocab_size);
                    }
                }
            }
            (bx, by)
        };

    // Fixed deterministic validation windows (16 x seq_len = 32K tokens, zero sampling jitter!)
    let mut val_rng = Rng::new(99999);
    let fixed_val_windows: Vec<(Vec<usize>, Vec<usize>)> = (0..16)
        .map(|_| sample_batch(&mut val_shard, &mut val_rng, 1))
        .collect();

    let t_run = Instant::now();
    let gscale = 1.0 / (grad_accum as f32);

    let is_ffn_grid = ffn_opt.is_some()
        && (arch == "llama"
            || arch == "gated_dsca"
            || arch == "lifting_dsca"
            || arch == "kvmerge_dsca"
            || arch == "kvmerge_unb"
            || arch == "mes_kv");
    if is_ffn_grid
        || arch == "galois_v2"
        || arch == "mhc_dsca"
        || arch == "tri_recur"
        || arch == "byte_hnet"
        || arch == "galois_engram"
        || arch == "bi_fwp"
        || arch == "gated_dsca"
        || arch == "lifting_dsca"
        || arch == "rev_mod"
        || arch == "sc_mor"
    {
        macro_rules! run_arena_loop {
            ($name:expr, $tr:expr) => {{
                let tr = $tr;
                let mut start_step = 0usize;
                if let Some(ref rp) = resume_path {
                    let mut muts = tr.state_mut();
                    let (st, rstate) = checkpoint::load_checkpoint(rp, &mut muts).expect("Failed to load --resume checkpoint");
                    tr.step_count = st;
                    start_step = st;
                    rng = Rng::from_state(rstate);
                    println!("Resumed {} from {} at step {} ({:.2}M params) [muon={}]", $name, rp, start_step, tr.num_params() as f64 / 1e6, cfg.use_normuon);
                } else {
                    println!("Initialized {} ({:.2}M params) [muon={}]", $name, tr.num_params() as f64 / 1e6, cfg.use_normuon);
                }
                let mut t_log = Instant::now();
                let mut last_log_step = start_step;
                let mut last_loss = 0.0f32;
                let mut last_tok_s = 0.0f64;
                let mut peak_vram = 0.0f32;
                for step in start_step..steps {
                    let cur_lr = if use_wsd { wsd_lr(step, steps, lr) } else { cosine_lr(step, steps, lr) };
                    let do_log = (step + 1) % log_every == 0 || step == start_step;
                    tr.zero_grad();
                    if do_log { backend::loss_reset(); }
                    let mut loss_cpu = 0.0f32;
                    let target_seqs = batch_size * grad_accum;
                    if surprise_scan > target_seqs {
                        let mut cands: Vec<(f32, Vec<usize>, Vec<usize>)> = Vec::with_capacity(surprise_scan);
                        for _ in 0..surprise_scan {
                            let (sx, sy) = if train_stream {
                                read_stream_batch(1)
                            } else {
                                sample_batch(&mut train_shard, &mut rng, 1)
                            };
                            let sl = tr.eval_loss(&sx, &sy);
                            cands.push((sl, sx, sy));
                        }
                        cands.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap_or(std::cmp::Ordering::Equal));
                        for ga in 0..grad_accum {
                            let mut bx = Vec::with_capacity(batch_size * seq_len);
                            let mut by = Vec::with_capacity(batch_size * seq_len);
                            for b in 0..batch_size {
                                let idx = ga * batch_size + b;
                                bx.extend_from_slice(&cands[idx].1);
                                by.extend_from_slice(&cands[idx].2);
                            }
                            loss_cpu += tr.forward_backward_batched_accum(&bx, &by, batch_size, seq_len, if do_log { gscale } else { 0.0 });
                        }
                    } else {
                        for _ in 0..grad_accum {
                            let (x, y) = if train_stream {
                                read_stream_batch(batch_size)
                            } else {
                                sample_batch(&mut train_shard, &mut rng, batch_size)
                            };
                            loss_cpu += tr.forward_backward_batched_accum(&x, &y, batch_size, seq_len, if do_log { gscale } else { 0.0 });
                        }
                    }
                    let gnorm = tr.step_opt(cur_lr, wd, gscale, grad_clip);
                    let cur_vram = backend::vram_used_mb();
                    if cur_vram > peak_vram { peak_vram = cur_vram; }
                    if do_log {
                        let loss_val = {
                            #[cfg(feature = "cuda")]
                            { let _ = loss_cpu; backend::loss_read() }
                            #[cfg(not(feature = "cuda"))]
                            { loss_cpu }
                        };
                        let el = t_log.elapsed().as_secs_f64();
                        let n_steps = (step + 1) - last_log_step;
                        let tok_s = ((n_steps * tok_per_step) as f64) / el.max(1e-6);
                        last_loss = loss_val;
                        last_tok_s = tok_s;
                        println!("step {:>6}/{} | loss {:.4} | gnorm {:.2} | lr {:.2e} | {:>8.0} tok/s | vram {:.0} MB", step + 1, steps, loss_val, gnorm, cur_lr, tok_s, peak_vram);
                        append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, loss_val, None, cur_lr, tok_s, t_run.elapsed().as_secs_f64());
                        t_log = Instant::now();
                        last_log_step = step + 1;
                    }
                    if (step + 1) % eval_every == 0 {
                        let mut vloss = 0.0f32;
                        let n_val = fixed_val_windows.len() as f32;
                        for (vx, vy) in &fixed_val_windows {
                            vloss += tr.eval_loss(vx, vy) / n_val;
                        }
                        if is_byte_mode {
                            println!("  [val @ step {}] val_loss = {:.4} (bpb = {:.4}) | peak_vram = {:.0} MB", step + 1, vloss, vloss / std::f32::consts::LN_2, peak_vram);
                        } else {
                            println!("  [val @ step {}] val_loss = {:.4} | peak_vram = {:.0} MB", step + 1, vloss, peak_vram);
                        }
                        append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, last_loss, Some(vloss), cur_lr, last_tok_s, t_run.elapsed().as_secs_f64());
                        t_log = Instant::now();
                        last_log_step = step + 1;
                    }
                    let time_up = max_minutes.map(|mm| t_run.elapsed().as_secs_f64() >= mm * 60.0).unwrap_or(false);
                    if (time_up || step + 1 == steps) && (step + 1) % eval_every != 0 {
                        let mut vloss = 0.0f32;
                        let n_val = fixed_val_windows.len() as f32;
                        for (vx, vy) in &fixed_val_windows {
                            vloss += tr.eval_loss(vx, vy) / n_val;
                        }
                        if is_byte_mode {
                            println!("  [final val @ step {}] val_loss = {:.4} (bpb = {:.4}, {:.1} min) | peak_vram = {:.0} MB", step + 1, vloss, vloss / std::f32::consts::LN_2, t_run.elapsed().as_secs_f64() / 60.0, peak_vram);
                        } else {
                            println!("  [final val @ step {}] val_loss = {:.4} ({:.1} min) | peak_vram = {:.0} MB", step + 1, vloss, t_run.elapsed().as_secs_f64() / 60.0, peak_vram);
                        }
                        append_csv(&log_csv, step + 1, (step + 1) * tok_per_step, last_loss, Some(vloss), cur_lr, last_tok_s, t_run.elapsed().as_secs_f64());
                    }
                    if let Some(ref sp) = save_path {
                        if (save_every > 0 && (step + 1) % save_every == 0) || step + 1 == steps || time_up {
                            backend::sync();
                            let refs = tr.state_refs();
                            checkpoint::save_checkpoint(sp, step + 1, rng.state(), &refs).expect("failed to save checkpoint");
                            println!("  [ckpt @ step {}] saved full state -> {}", step + 1, sp);
                            t_log = Instant::now();
                            last_log_step = step + 1;
                        }
                    }
                    if time_up {
                        println!("Reached --max-minutes limit ({:.1} min). Stopping cleanly.", max_minutes.unwrap());
                        break;
                    }
                }
            }};
        }
        if is_ffn_grid {
            let ffn_name = ffn_opt.as_deref().unwrap();
            let ffn_kind = ffn_grid::FfnKind::from_str(ffn_name)
                .expect("Unknown --ffn (expected relu2|shared_moe|looped_ffn|block_pkm)");
            let attn_kind = match arch.as_str() {
                "llama" => ffn_grid::AttnKind::FullCausal,
                "gated_dsca" => ffn_grid::AttnKind::GatedDsca,
                "lifting_dsca" => ffn_grid::AttnKind::LiftingDsca,
                "kvmerge_dsca" => ffn_grid::AttnKind::KvMergeDsca,
                "kvmerge_unb" => ffn_grid::AttnKind::KvMergeUnb,
                "mes_kv" => ffn_grid::AttnKind::MesKv,
                _ => unreachable!(),
            };
            let lut = if cfg.adaptive_head > 0 {
                build_or_load_freq_lut(&train_path, cfg.vocab_size)
            } else {
                (0..cfg.vocab_size).collect()
            };
            let mut tr = ffn_grid::FfnGridTrainer::new(cfg.clone(), 42, lut, attn_kind, ffn_kind);
            if grad_ckpt {
                tr.grad_ckpt = true;
            }
            if local_blocks {
                tr.local_blocks = true;
            }
            if swa_prefix > 0 {
                tr.set_swa_prefix(swa_prefix);
                println!("Enabled SWA-prefix: first {} layers pure SWA, remaining {} layers full attention/kvmerge", swa_prefix, cfg.n_layers.saturating_sub(swa_prefix));
            }
            let lm = match loop_mode_str.as_str() {
                "shared" | "shared_bank" => ffn_grid::LoopMode::SharedBank,
                "full" | "full_write" => ffn_grid::LoopMode::FullWrite,
                _ => ffn_grid::LoopMode::None,
            };
            if lm != ffn_grid::LoopMode::None && loop_iters > 1 {
                tr.loop_mode = lm;
                tr.loop_iters = loop_iters;
                println!(
                    "Enabled Looped MES-KV: mode={:?}, K_train={}",
                    lm, loop_iters
                );
            }
            if stateful_kv {
                tr.enable_stateful_kv(batch_size, 4096);
                let mut start_step = 0usize;
                if let Some(ref rp) = resume_path {
                    let mut muts = tr.state_mut();
                    let (st, rstate) = checkpoint::load_checkpoint(rp, &mut muts)
                        .expect("Failed to load --resume checkpoint");
                    tr.step_count = st;
                    start_step = st;
                    rng = Rng::from_state(rstate);
                }
                println!("Initialized Grid({}+{}) [stateful_kv=true, bank_cap=4096, muon={}] ({:.2}M params)",
                    arch, ffn_kind.as_str(), cfg.use_normuon, tr.num_params() as f64 / 1e6);
                let mut stream_pos: Vec<u64> = if let Some(ref s) = train_shard {
                    let stride = (s.num_tokens / (batch_size as u64)).max(1);
                    (0..batch_size).map(|b| (b as u64) * stride).collect()
                } else {
                    vec![0; batch_size]
                };
                let mut prev_had_eot: Vec<i32> = vec![1; batch_size];
                let mut t_log = Instant::now();
                let mut last_log_step = start_step;
                let mut last_loss = 0.0f32;
                let mut last_tok_s = 0.0f64;
                let mut peak_vram = 0.0f32;
                let mut inherit_cnt = 0usize;
                let mut total_lanes = 0usize;
                for step in start_step..steps {
                    let cur_lr = if use_wsd {
                        wsd_lr(step, steps, lr)
                    } else {
                        cosine_lr(step, steps, lr)
                    };
                    let do_log = (step + 1) % log_every == 0 || step == start_step;
                    tr.zero_grad();
                    if do_log {
                        backend::loss_reset();
                    }
                    let mut loss_cpu = 0.0f32;
                    for _ in 0..grad_accum {
                        let mut bx = Vec::with_capacity(batch_size * seq_len);
                        let mut by = Vec::with_capacity(batch_size * seq_len);
                        let reset_lanes = prev_had_eot.clone();
                        for b in 0..batch_size {
                            if reset_lanes[b] == 0 {
                                inherit_cnt += 1;
                            }
                            total_lanes += 1;
                            if let Some(s) = train_shard.as_mut() {
                                if stream_pos[b] + (seq_len as u64) + 1 > s.num_tokens {
                                    stream_pos[b] = 0;
                                }
                                let (x, y) = s
                                    .read_window(stream_pos[b], seq_len)
                                    .expect("shard read error");
                                stream_pos[b] += seq_len as u64;
                                prev_had_eot[b] = if x.iter().any(|&t| t == 50256) { 1 } else { 0 };
                                bx.extend_from_slice(&x);
                                by.extend_from_slice(&y);
                            } else {
                                for k in 0..seq_len {
                                    bx.push(((stream_pos[b] as usize) + k) % vocab_size);
                                    by.push(((stream_pos[b] as usize) + k + 1) % vocab_size);
                                }
                                stream_pos[b] += seq_len as u64;
                                prev_had_eot[b] = 0;
                            }
                        }
                        tr.set_reset_lanes(&reset_lanes);
                        loss_cpu += tr.forward_backward_batched_accum(
                            &bx,
                            &by,
                            batch_size,
                            seq_len,
                            if do_log { gscale } else { 0.0 },
                        );
                    }
                    let gnorm = tr.step_opt(cur_lr, wd, gscale, grad_clip);
                    let cur_vram = backend::vram_used_mb();
                    if cur_vram > peak_vram {
                        peak_vram = cur_vram;
                    }
                    if do_log {
                        let loss_val = {
                            #[cfg(feature = "cuda")]
                            {
                                let _ = loss_cpu;
                                backend::loss_read()
                            }
                            #[cfg(not(feature = "cuda"))]
                            {
                                loss_cpu
                            }
                        };
                        let el = t_log.elapsed().as_secs_f64();
                        let n_steps = (step + 1) - last_log_step;
                        let tok_s = ((n_steps * tok_per_step) as f64) / el.max(1e-6);
                        last_loss = loss_val;
                        last_tok_s = tok_s;
                        let inh_pct = 100.0 * (inherit_cnt as f64) / (total_lanes.max(1) as f64);
                        println!("step {:>6}/{} | loss {:.4} | gnorm {:.2} | lr {:.2e} | {:>8.0} tok/s | vram {:.0} MB | inherit {:.1}%",
                            step + 1, steps, loss_val, gnorm, cur_lr, tok_s, peak_vram, inh_pct);
                        append_csv(
                            &log_csv,
                            step + 1,
                            (step + 1) * tok_per_step,
                            loss_val,
                            None,
                            cur_lr,
                            tok_s,
                            t_run.elapsed().as_secs_f64(),
                        );
                        t_log = Instant::now();
                        last_log_step = step + 1;
                    }
                    if (step + 1) % eval_every == 0 {
                        let mut vloss = 0.0f32;
                        let n_val = fixed_val_windows.len() as f32;
                        for (vx, vy) in &fixed_val_windows {
                            vloss += tr.eval_loss(vx, vy) / n_val;
                        }
                        println!(
                            "  [val @ step {}] val_loss = {:.4} | peak_vram = {:.0} MB",
                            step + 1,
                            vloss,
                            peak_vram
                        );
                        append_csv(
                            &log_csv,
                            step + 1,
                            (step + 1) * tok_per_step,
                            last_loss,
                            Some(vloss),
                            cur_lr,
                            last_tok_s,
                            t_run.elapsed().as_secs_f64(),
                        );
                        t_log = Instant::now();
                        last_log_step = step + 1;
                    }
                    let time_up = max_minutes
                        .map(|mm| t_run.elapsed().as_secs_f64() >= mm * 60.0)
                        .unwrap_or(false);
                    if (time_up || step + 1 == steps) && (step + 1) % eval_every != 0 {
                        let mut vloss = 0.0f32;
                        let n_val = fixed_val_windows.len() as f32;
                        for (vx, vy) in &fixed_val_windows {
                            vloss += tr.eval_loss(vx, vy) / n_val;
                        }
                        println!("  [final val @ step {}] val_loss = {:.4} ({:.1} min) | peak_vram = {:.0} MB",
                            step + 1, vloss, t_run.elapsed().as_secs_f64() / 60.0, peak_vram);
                        append_csv(
                            &log_csv,
                            step + 1,
                            (step + 1) * tok_per_step,
                            last_loss,
                            Some(vloss),
                            cur_lr,
                            last_tok_s,
                            t_run.elapsed().as_secs_f64(),
                        );
                    }
                    if let Some(ref sp) = save_path {
                        if (save_every > 0 && (step + 1) % save_every == 0)
                            || step + 1 == steps
                            || time_up
                        {
                            backend::sync();
                            let refs = tr.state_refs();
                            checkpoint::save_checkpoint(sp, step + 1, rng.state(), &refs)
                                .expect("failed to save checkpoint");
                            println!("  [ckpt @ step {}] saved full state -> {}", step + 1, sp);
                            t_log = Instant::now();
                            last_log_step = step + 1;
                        }
                    }
                    if time_up {
                        println!(
                            "Reached --max-minutes limit ({:.1} min). Stopping cleanly.",
                            max_minutes.unwrap()
                        );
                        break;
                    }
                }
                return;
            }
            let label = format!("Grid({}+{})", arch, ffn_kind.as_str());
            run_arena_loop!(label, &mut tr);
            if tr.loop_mode != ffn_grid::LoopMode::None && tr.loop_iters > 1 {
                let saved_k = tr.loop_iters;
                let n_val = fixed_val_windows.len() as f32;
                print!("  [Test-Time Loop Extrapolation val_loss]:");
                for &ke in &[1usize, 2, 3, 4, 5, 6] {
                    tr.loop_iters = ke;
                    let mut vl = 0.0f32;
                    for (vx, vy) in &fixed_val_windows {
                        vl += tr.eval_loss(vx, vy) / n_val;
                    }
                    print!(" K={}={:.4}", ke, vl);
                }
                println!();
                tr.loop_iters = saved_k;
            }
            return;
        }
        panic!("Unsupported legacy arena arch: {}", arch);
    }

    if arch == "llama" {
        let lut = if cfg.adaptive_head > 0 {
            build_or_load_freq_lut(&train_path, cfg.vocab_size)
        } else {
            (0..cfg.vocab_size).collect()
        };
        let mut tr = LlamaTrainer::new(LlamaModel::new_with_lut(cfg, 42, lut));
        let mut start_step = 0usize;
        if let Some(ref rp) = resume_path {
            let mut muts = tr.state_mut();
            let (st, rstate) = checkpoint::load_checkpoint(rp, &mut muts)
                .expect("Failed to load --resume checkpoint");
            tr.step_count = st;
            start_step = st;
            rng = Rng::from_state(rstate);
            println!(
                "Resumed Llama++ from {} at step {} ({:.2}M params)",
                rp,
                start_step,
                tr.model.num_params() as f64 / 1e6
            );
        } else {
            println!("Initialized Llama++ ({:.2}M params) [relu2={}, canon={}, v_res={}, muon={}, adapt_head={}/r={}]",
                tr.model.num_params() as f64 / 1e6, tr.model.cfg.use_relu2, tr.model.cfg.use_canon,
                tr.model.cfg.use_v_res, tr.model.cfg.use_normuon, tr.model.cfg.adaptive_head, tr.model.cfg.tail_rank);
        }
        let mut t_log = Instant::now();
        let mut last_log_step = start_step;
        let mut last_loss = 0.0f32;
        let mut last_tok_s = 0.0f64;
        let mut peak_vram = 0.0f32;

        for step in start_step..steps {
            let cur_lr = cosine_lr(step, steps, lr);
            let do_log = (step + 1) % log_every == 0 || step == start_step;
            tr.zero_grad();
            if do_log {
                backend::loss_reset();
            }
            let mut loss_cpu = 0.0f32;
            for _ in 0..grad_accum {
                let (x, y) = sample_batch(&mut train_shard, &mut rng, batch_size);
                loss_cpu += tr.forward_backward_batched_accum(
                    &x,
                    &y,
                    batch_size,
                    seq_len,
                    if do_log { gscale } else { 0.0 },
                );
            }
            let gnorm = tr.step_adamw(cur_lr, wd, gscale, grad_clip);
            let cur_vram = backend::vram_used_mb();
            if cur_vram > peak_vram {
                peak_vram = cur_vram;
            }

            if do_log {
                let loss_val = {
                    #[cfg(feature = "cuda")]
                    {
                        let _ = loss_cpu;
                        backend::loss_read()
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        loss_cpu
                    }
                };
                let el = t_log.elapsed().as_secs_f64();
                let n_steps = (step + 1) - last_log_step;
                let tok_s = ((n_steps * tok_per_step) as f64) / el.max(1e-6);
                last_loss = loss_val;
                last_tok_s = tok_s;
                println!("step {:>6}/{} | loss {:.4} | gnorm {:.2} | lr {:.2e} | {:>8.0} tok/s | vram {:.0} MB", step + 1, steps, loss_val, gnorm, cur_lr, tok_s, peak_vram);
                append_csv(
                    &log_csv,
                    step + 1,
                    (step + 1) * tok_per_step,
                    loss_val,
                    None,
                    cur_lr,
                    tok_s,
                    t_run.elapsed().as_secs_f64(),
                );
                t_log = Instant::now();
                last_log_step = step + 1;
            }
            if (step + 1) % eval_every == 0 {
                let mut vloss = 0.0f32;
                let n_val = fixed_val_windows.len() as f32;
                for (vx, vy) in &fixed_val_windows {
                    vloss += tr.eval_loss(vx, vy) / n_val;
                }
                println!("  [val @ step {}] val_loss = {:.4}", step + 1, vloss);
                append_csv(
                    &log_csv,
                    step + 1,
                    (step + 1) * tok_per_step,
                    last_loss,
                    Some(vloss),
                    cur_lr,
                    last_tok_s,
                    t_run.elapsed().as_secs_f64(),
                );
                t_log = Instant::now();
                last_log_step = step + 1;
            }
            let time_up = max_minutes
                .map(|mm| t_run.elapsed().as_secs_f64() >= mm * 60.0)
                .unwrap_or(false);
            if time_up && (step + 1) % eval_every != 0 {
                let mut vloss = 0.0f32;
                let n_val = fixed_val_windows.len() as f32;
                for (vx, vy) in &fixed_val_windows {
                    vloss += tr.eval_loss(vx, vy) / n_val;
                }
                println!(
                    "  [final val @ step {}] val_loss = {:.4} ({:.1} min)",
                    step + 1,
                    vloss,
                    t_run.elapsed().as_secs_f64() / 60.0
                );
                append_csv(
                    &log_csv,
                    step + 1,
                    (step + 1) * tok_per_step,
                    last_loss,
                    Some(vloss),
                    cur_lr,
                    last_tok_s,
                    t_run.elapsed().as_secs_f64(),
                );
            }
            if let Some(ref sp) = save_path {
                if (save_every > 0 && (step + 1) % save_every == 0) || step + 1 == steps || time_up
                {
                    backend::sync();
                    let refs = tr.state_refs();
                    checkpoint::save_checkpoint(sp, step + 1, rng.state(), &refs)
                        .expect("failed to save checkpoint");
                    println!("  [ckpt @ step {}] saved full state -> {}", step + 1, sp);
                    t_log = Instant::now();
                    last_log_step = step + 1;
                }
            }
            if time_up {
                println!(
                    "Reached --max-minutes limit ({:.1} min). Stopping cleanly.",
                    max_minutes.unwrap()
                );
                break;
            }
        }
    } else {
        let mut tr = GaloisTrainer::new(GaloisModel::new(cfg, 42));
        let mut start_step = 0usize;
        if let Some(ref rp) = resume_path {
            let mut muts = tr.state_mut();
            let (st, rstate) = checkpoint::load_checkpoint(rp, &mut muts)
                .expect("Failed to load --resume checkpoint");
            tr.step_count = st;
            start_step = st;
            rng = Rng::from_state(rstate);
            println!(
                "Resumed Galois v1.0 from {} at step {} ({:.2}M params)",
                rp,
                start_step,
                tr.model.num_params() as f64 / 1e6
            );
        } else {
            println!(
                "Initialized {} ({:.2}M params, passes={}, recycle_ffn={}, mtp={}, clip={})",
                arch,
                tr.model.num_params() as f64 / 1e6,
                tr.model.cfg.outer_passes,
                tr.model.cfg.recycle_detail_ffn,
                tr.model.cfg.mtp_weight,
                grad_clip
            );
        }
        let mut t_log = Instant::now();
        let mut last_log_step = start_step;
        let mut last_loss = 0.0f32;
        let mut last_tok_s = 0.0f64;

        for step in start_step..steps {
            let cur_lr = cosine_lr(step, steps, lr);
            let do_log = (step + 1) % log_every == 0 || step == start_step;
            tr.zero_grad();
            if do_log {
                backend::loss_reset();
            }
            let mut loss_cpu = 0.0f32;
            for _ in 0..grad_accum {
                let (x, y) = sample_batch(&mut train_shard, &mut rng, batch_size);
                loss_cpu += tr.forward_backward_batched_accum(
                    &x,
                    &y,
                    batch_size,
                    seq_len,
                    if do_log { gscale } else { 0.0 },
                );
            }
            let gnorm = tr.step_adamw(cur_lr, wd, gscale, grad_clip);

            if do_log {
                let loss_val = {
                    #[cfg(feature = "cuda")]
                    {
                        let _ = loss_cpu;
                        backend::loss_read()
                    }
                    #[cfg(not(feature = "cuda"))]
                    {
                        loss_cpu
                    }
                };
                let el = t_log.elapsed().as_secs_f64();
                let n_steps = (step + 1) - last_log_step;
                let tok_s = ((n_steps * tok_per_step) as f64) / el.max(1e-6);
                last_loss = loss_val;
                last_tok_s = tok_s;
                println!(
                    "step {:>6}/{} | loss {:.4} | gnorm {:.2} | lr {:.2e} | {:>8.0} tok/s",
                    step + 1,
                    steps,
                    loss_val,
                    gnorm,
                    cur_lr,
                    tok_s
                );
                append_csv(
                    &log_csv,
                    step + 1,
                    (step + 1) * tok_per_step,
                    loss_val,
                    None,
                    cur_lr,
                    tok_s,
                    t_run.elapsed().as_secs_f64(),
                );
                t_log = Instant::now();
                last_log_step = step + 1;
            }
            if (step + 1) % eval_every == 0 {
                let mut vloss = 0.0f32;
                let n_val = fixed_val_windows.len() as f32;
                for (vx, vy) in &fixed_val_windows {
                    vloss += tr.eval_loss(vx, vy) / n_val;
                }
                println!("  [val @ step {}] val_loss = {:.4}", step + 1, vloss);
                append_csv(
                    &log_csv,
                    step + 1,
                    (step + 1) * tok_per_step,
                    last_loss,
                    Some(vloss),
                    cur_lr,
                    last_tok_s,
                    t_run.elapsed().as_secs_f64(),
                );
                t_log = Instant::now();
                last_log_step = step + 1;
            }
            let time_up = max_minutes
                .map(|mm| t_run.elapsed().as_secs_f64() >= mm * 60.0)
                .unwrap_or(false);
            if time_up && (step + 1) % eval_every != 0 {
                let mut vloss = 0.0f32;
                let n_val = fixed_val_windows.len() as f32;
                for (vx, vy) in &fixed_val_windows {
                    vloss += tr.eval_loss(vx, vy) / n_val;
                }
                println!(
                    "  [final val @ step {}] val_loss = {:.4} ({:.1} min)",
                    step + 1,
                    vloss,
                    t_run.elapsed().as_secs_f64() / 60.0
                );
                append_csv(
                    &log_csv,
                    step + 1,
                    (step + 1) * tok_per_step,
                    last_loss,
                    Some(vloss),
                    cur_lr,
                    last_tok_s,
                    t_run.elapsed().as_secs_f64(),
                );
            }
            if let Some(ref sp) = save_path {
                if (save_every > 0 && (step + 1) % save_every == 0) || step + 1 == steps || time_up
                {
                    backend::sync();
                    let refs = tr.state_refs();
                    checkpoint::save_checkpoint(sp, step + 1, rng.state(), &refs)
                        .expect("failed to save checkpoint");
                    println!("  [ckpt @ step {}] saved full state -> {}", step + 1, sp);
                    t_log = Instant::now();
                    last_log_step = step + 1;
                }
            }
            if time_up {
                println!(
                    "Reached --max-minutes limit ({:.1} min). Stopping cleanly.",
                    max_minutes.unwrap()
                );
                break;
            }
        }
    }
}
