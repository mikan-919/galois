#[allow(unused_imports)]
use super::*;

pub fn run_ratio_cli(args: &[String]) {
    let lm_only = args.iter().any(|a| a == "lm");
    let v29_mode = args.iter().any(|a| a == "v29");
    println!("==========================================================================================");
    if v29_mode {
        println!(
            "MES-KV v29 ABLATION (6L, d=256, seq=512, 1500 steps): Indep SWA-KS & Exact LSE-Merge"
        );
    } else {
        println!("MES-KV v29 FAIR +KS CHECK: FullCausal(+KS) vs MES-KV 4/6 vs 2/6 (3:1) [Shared SWA+MES KS]");
    }
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_wins = load_fixed_windows(&mut val_shard, 32, 512);

    println!("\n[1] Real-Corpus LM (d=256, H=4, 6L, seq=512, W=64, B=8, 1500 steps, all +KS):");
    let specs_v29: Vec<(&str, AttnKind, usize, Option<usize>, bool, bool)> = if v29_mode {
        vec![
            (
                "MES-KV 4/6 (IndepKS, Add)",
                AttnKind::MesKv,
                2,
                None,
                true,
                false,
            ),
            (
                "MES-KV 4/6 (SharedKS, LSE)",
                AttnKind::MesKv,
                2,
                None,
                false,
                true,
            ),
            (
                "MES-KV 4/6 (IndepKS, LSE)",
                AttnKind::MesKv,
                2,
                None,
                true,
                true,
            ),
        ]
    } else {
        vec![
            (
                "FullCausal (+KS)",
                AttnKind::FullCausal,
                0,
                None,
                false,
                false,
            ),
            (
                "MES-KV (4/6, prefix=2, +KS)",
                AttnKind::MesKv,
                2,
                None,
                false,
                false,
            ),
            (
                "MES-KV (2/6, 3:1, +KS)",
                AttnKind::MesKv,
                0,
                Some(3),
                false,
                false,
            ),
        ]
    };
    let n_v29 = specs_v29.len();
    for (spec_i, &(name, attn, swa_p, stride_opt, indep_ks, use_lse)) in
        specs_v29.iter().enumerate()
    {
        let cfg = make_cfg(256, 256, 4, 6, 64);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        if attn == AttnKind::MesKv {
            tr.set_mes_ablation(256, 0.85, true, None);
            tr.set_mes_v29(indep_ks, use_lse);
        }
        tr.set_global_key_shift(true, 99);
        let params_m = tr.num_params() as f64 / 1e6;

        let seq_len = 512usize;
        let batch = 8usize;
        let steps = 1500usize;
        let lr = 3e-3f32;
        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut val_mid = 0.0f32;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_v29, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("ratio read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);
            if step + 1 == 750 {
                pb.status("eval @mid (step 750)...");
                val_mid = eval_windows(&mut tr, &val_wins);
            }
        }
        pb.status("eval @final...");
        let val_final = eval_windows(&mut tr, &val_wins);
        pb.finish();
        let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        println!(
            "  {:<28} | {:5.2}M | {:7.0} t/s | mid={:.4} | final={:.4} ({:.1}s)",
            name,
            params_m,
            tok_s,
            val_mid,
            val_final,
            t0.elapsed().as_secs_f64()
        );
    }

    if lm_only || v29_mode {
        return;
    }
    println!("\n[2] MQAR-64 Extrapolation (d=256, H=4, 4L, W=64, train L=512, 1200 steps):");
    for &(name, swa_p, stride_opt) in &[
        ("MES-KV (3/4, prefix=1)", 1usize, None),
        ("MES-KV (1/4, 3:1 stride=4)", 0usize, Some(4)),
    ] {
        let cfg = make_cfg(MQ_VOCAB, 256, 4, 4, 64);
        let lut: Vec<usize> = (0..MQ_VOCAB).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, AttnKind::MesKv, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        tr.set_mes_ablation(256, 0.85, true, None);
        let mut rng = BenchRng::new(1337 + 64);
        let seq_len = 512usize;
        let batch = 8usize;
        let n_kv = 64usize;
        let n_queries = 12usize;
        for step in 0..1200 {
            let mut b_toks = Vec::with_capacity(batch * seq_len);
            let mut b_tgts = Vec::with_capacity(batch * seq_len);
            let mut b_qpos = Vec::with_capacity(batch * n_queries);
            for b in 0..batch {
                let (toks, tgts, qpos) = gen_mqar_seq(seq_len, n_kv, n_queries, &mut rng);
                let base = b * seq_len;
                b_toks.extend_from_slice(&toks);
                b_tgts.extend_from_slice(&tgts);
                for p in qpos {
                    b_qpos.push(base + p);
                }
            }
            tr.zero_grad();
            let _ = tr.forward_backward_masked(&b_toks, &b_tgts, &b_qpos, batch, seq_len);
            let lr = cosine_lr(step, 1200, 4e-3, 50);
            tr.step_opt(lr, 0.01, 1.0, 1.0);
        }
        let a512 = eval_mqar(&mut tr, 512, 64, 12, 32, 9101);
        let a2k = eval_mqar(&mut tr, 2048, 64, 12, 32, 9102);
        let a4k = eval_mqar(&mut tr, 4096, 64, 12, 32, 9103);
        println!(
            "  {:<28} | L=512: {:5.1}% | L=2048: {:5.1}% | L=4096: {:5.1}%",
            name, a512, a2k, a4k
        );
    }
}

/// Real-corpus zero-shot length extrapolation LM benchmark.
/// Default (6L): train at L=512 (d=256, H=4, W=64, B=8, 1500 steps), eval at 512 / 1024 / 2048 / 4096.
/// `38m` mode (12L): train at L=1024 (d=512, H=8, W=128, B=4, 1000 steps), eval at 1024 / 2048 / 4096 / 8192.
pub fn run_extrap_cli(args: &[String]) {
    let is_38m = args.iter().any(|a| a == "38m");
    let mes_only = args.iter().any(|a| a == "mes-only");
    let (dim, heads, layers, swa_w, train_len, batch, steps, lr) = if is_38m {
        (
            512usize, 8usize, 12usize, 128usize, 1024usize, 4usize, 1000usize, 2e-3f32,
        )
    } else {
        (
            256usize, 4usize, 6usize, 64usize, 512usize, 8usize, 1500usize, 3e-3f32,
        )
    };
    let eval_lens: [usize; 4] = [train_len, train_len * 2, train_len * 4, train_len * 8];
    let eval_tokens = 16384usize;

    println!("==========================================================================================");
    if is_38m {
        println!(
            "REAL-CORPUS ZERO-SHOT LENGTH EXTRAPOLATION (38M: d={}, H={}, {}L, W={}, train L={}, B={}, {} steps)",
            dim, heads, layers, swa_w, train_len, batch, steps
        );
    } else {
        println!(
            "REAL-CORPUS ZERO-SHOT LENGTH EXTRAPOLATION (6L: d={}, H={}, {}L, W={}, train L={}, B={}, {} steps)",
            dim, heads, layers, swa_w, train_len, batch, steps
        );
    }
    println!(
        "  Corpus: /home/nixos/.hyph/data/{{train,val}}.bin | All +KS | Eval: {} (1x), {} (2x), {} (4x), {} (8x) | Zero-shot C_eval: 256/512/1024",
        eval_lens[0], eval_lens[1], eval_lens[2], eval_lens[3]
    );
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let eval_sets: Vec<(usize, Vec<(Vec<usize>, Vec<usize>)>)> = eval_lens
        .iter()
        .map(|&el| {
            let n_wins = (eval_tokens / el).max(2);
            (el, load_fixed_windows(&mut val_shard, n_wins, el))
        })
        .collect();

    let mut specs: Vec<(&str, AttnKind, usize, Option<usize>)> = if is_38m {
        vec![
            ("FullCausal-38M (+KS)", AttnKind::FullCausal, 0, None),
            ("SWA-Only-38M (+KS)", AttnKind::MesKv, 12, None),
            ("Hybrid-MES-KV (10/12, +KS)", AttnKind::MesKv, 2, None),
            ("Hybrid-MES-KV (4/12, +KS)", AttnKind::MesKv, 0, Some(3)),
        ]
    } else {
        vec![
            ("FullCausal (+KS)", AttnKind::FullCausal, 0, None),
            ("SWA-Only (+KS)", AttnKind::MesKv, 6, None),
            ("MES-KV (4/6, prefix=2, +KS)", AttnKind::MesKv, 2, None),
            ("MES-KV (2/6, 3:1, +KS)", AttnKind::MesKv, 0, Some(3)),
        ]
    };
    if mes_only {
        specs.retain(|&(_, attn, swa_p, stride_opt)| {
            attn == AttnKind::MesKv && (swa_p < layers || stride_opt.is_some())
        });
    }

    let mut summary: Vec<(String, f64, f64, [f32; 4])> = Vec::new();
    let n_specs = specs.len();
    for (spec_i, &(name, attn, swa_p, stride_opt)) in specs.iter().enumerate() {
        let is_mes = attn == AttnKind::MesKv && (swa_p < layers || stride_opt.is_some());
        let cfg = make_cfg(256, dim, heads, layers, swa_w);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        if is_mes {
            tr.set_mes_ablation(256, 0.85, true, None);
        }
        tr.set_global_key_shift(true, 99);
        let params_m = tr.num_params() as f64 / 1e6;

        let mut rng = Rng::new(2026);
        let max_off = train_shard
            .num_tokens
            .saturating_sub((train_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * train_len);
            let mut b_y = Vec::with_capacity(batch * train_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard
                    .read_window(off, train_len)
                    .expect("extrap read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, train_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * train_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);
        }
        let tok_s = (steps * batch * train_len) as f64 / train_secs.max(1e-6);

        let caps: &[usize] = if is_mes { &[256, 512, 1024] } else { &[256] };
        let mut cap_rows: Vec<(String, [f32; 4])> = Vec::with_capacity(caps.len());
        for &c_eval in caps {
            if is_mes {
                tr.set_mes_ablation(c_eval, 0.85, true, None);
            }
            let mut losses = [0.0f32; 4];
            for (i, &(el, ref wins)) in eval_sets.iter().enumerate() {
                if is_mes {
                    pb.status(&format!(
                        "eval C={} {}x (L={}) [{}/4]...",
                        c_eval,
                        1usize << i,
                        el,
                        i + 1
                    ));
                } else {
                    pb.status(&format!(
                        "eval {}x (L={}) [{}/4]...",
                        1usize << i,
                        el,
                        i + 1
                    ));
                }
                losses[i] = eval_windows(&mut tr, wins);
            }
            let row_name = if is_mes && c_eval != 256 {
                format!("  -> zero-shot C={}", c_eval)
            } else {
                name.to_string()
            };
            cap_rows.push((row_name, losses));
        }
        pb.finish();
        for (idx, (row_name, losses)) in cap_rows.into_iter().enumerate() {
            let suffix = if idx == 0 {
                format!(" ({:.1}s)", t0.elapsed().as_secs_f64())
            } else {
                String::new()
            };
            println!(
                "  {:<28} | {:5.2}M | {:7.0} t/s | 1x({}): {:.4} | 2x({}): {:.4} | 4x({}): {:.4} | 8x({}): {:.4}{}",
                row_name, params_m, tok_s,
                eval_lens[0], losses[0],
                eval_lens[1], losses[1],
                eval_lens[2], losses[2],
                eval_lens[3], losses[3],
                suffix
            );
            summary.push((row_name, params_m, tok_s, losses));
        }
    }

    if let Some((base_name, _, _, base)) = summary.first().cloned() {
        println!(
            "\n--- Extrapolation Summary (Delta vs {} at 1x={}, 2x={}, 4x={}, 8x={}) ---",
            base_name, eval_lens[0], eval_lens[1], eval_lens[2], eval_lens[3]
        );
        for (name, params_m, tok_s, l) in &summary {
            println!(
                "  {:<28} | {:5.2}M | {:7.0} t/s | 1x: {:.4} ({:+.4}) | 2x: {:.4} ({:+.4}) | 4x: {:.4} ({:+.4}) | 8x: {:.4} ({:+.4})",
                name, params_m, tok_s,
                l[0], l[0] - base[0],
                l[1], l[1] - base[1],
                l[2], l[2] - base[2],
                l[3], l[3] - base[3],
            );
        }
    }
}

/// Measure per-layer and aggregate MES-KV bank compression / merge / evict / drop statistics.
/// Default (6L, ~1.5 min): d=256, H=4, W=64, train L=512, 1500 steps -> eval L={512, 2048, 4096} x C={256, 1024}.
/// `38m` mode (12L, ~4.5 min): d=512, H=8, W=128, train L=1024, 1000 steps -> eval L={1024, 4096, 8192} x C={256, 1024}.
pub fn run_merge_stats_cli(args: &[String]) {
    let is_38m = args.iter().any(|a| a == "38m");
    let (dim, heads, layers, swa_w, train_len, batch, steps, lr) = if is_38m {
        (
            512usize, 8usize, 12usize, 128usize, 1024usize, 4usize, 1000usize, 2e-3f32,
        )
    } else {
        (
            256usize, 4usize, 6usize, 64usize, 512usize, 8usize, 1500usize, 3e-3f32,
        )
    };
    let eval_lens: [usize; 3] = [train_len, train_len * 4, train_len * 8];
    let eval_tokens = 16384usize;

    println!("==========================================================================================");
    println!(
        "MES-KV LAYER-WISE MERGE & COMPRESSION ANALYSIS ({}: d={}, H={}, {}L, W={}, train L={}, {} steps)",
        if is_38m { "38M" } else { "6L" }, dim, heads, layers, swa_w, train_len, steps
    );
    println!("  Corpus: /home/nixos/.hyph/data/{{train,val}}.bin | C_train=256, tau=0.85 | Eval C={{256, 1024}}");
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let eval_sets: Vec<(usize, Vec<(Vec<usize>, Vec<usize>)>)> = eval_lens
        .iter()
        .map(|&el| {
            let n_wins = (eval_tokens / el).max(2);
            (el, load_fixed_windows(&mut val_shard, n_wins, el))
        })
        .collect();

    let specs: Vec<(&str, usize, Option<usize>)> = if is_38m {
        vec![
            ("Hybrid-MES-KV (10/12, +KS)", 2, None),
            ("Hybrid-MES-KV (4/12, +KS)", 0, Some(3)),
        ]
    } else {
        vec![
            ("MES-KV (4/6, prefix=2, +KS)", 2, None),
            ("MES-KV (2/6, 3:1, +KS)", 0, Some(3)),
        ]
    };

    let n_specs = specs.len();
    for (spec_i, &(name, swa_p, stride_opt)) in specs.iter().enumerate() {
        let cfg = make_cfg(256, dim, heads, layers, swa_w);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, AttnKind::MesKv, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        tr.set_mes_ablation(256, 0.85, true, None);
        tr.set_global_key_shift(true, 99);

        let mut rng = Rng::new(2026);
        let max_off = train_shard
            .num_tokens
            .saturating_sub((train_len + 1) as u64);
        let mut train_secs = 0.0f64;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * train_len);
            let mut b_y = Vec::with_capacity(batch * train_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, train_len).expect("merge read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, train_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * train_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);
        }
        pb.finish();

        println!("\n=== {} ===", name);
        for &c_eval in &[256usize, 1024usize] {
            tr.set_mes_ablation(c_eval, 0.85, true, None);
            for &(el, ref wins) in &eval_sets {
                let mut agg: Vec<MesLayerStat> = Vec::new();
                let mut loss_sum = 0.0f64;
                for (x, y) in wins {
                    let (l, st) = tr.eval_loss_with_mes_stats(x, y);
                    loss_sum += l as f64;
                    if agg.is_empty() {
                        agg = st;
                    } else {
                        for (a, s) in agg.iter_mut().zip(st.iter()) {
                            a.updated_tokens += s.updated_tokens;
                            a.inserts += s.inserts;
                            a.merges += s.merges;
                            a.evicts += s.evicts;
                            a.drops += s.drops;
                            a.active_slots_sum += s.active_slots_sum;
                        }
                    }
                }
                let n_w = wins.len().max(1);
                let mean_loss = loss_sum / n_w as f64;
                let tot_tok: usize = agg.iter().map(|s| s.updated_tokens).sum();
                let tot_ins: usize = agg.iter().map(|s| s.inserts).sum();
                let tot_mrg: usize = agg.iter().map(|s| s.merges).sum();
                let tot_evc: usize = agg.iter().map(|s| s.evicts).sum();
                let tot_drp: usize = agg.iter().map(|s| s.drops).sum();
                let tot_act: usize = agg.iter().map(|s| s.active_slots_sum).sum();
                let tot_h: usize = agg.iter().map(|s| s.n_heads).sum::<usize>() * n_w;
                let avg_act = tot_act as f64 / tot_h.max(1) as f64;
                let tok_per_head = tot_tok as f64 / tot_h.max(1) as f64;
                let comp_ratio = tok_per_head / avg_act.max(1e-6);
                let tf = tot_tok.max(1) as f64;
                println!(
                    "  [C={:<4} L={:<4}] val={:.4} | avg_slots={:6.1}/{} ({:5.1}x comp) | Merge={:5.1}% Insert={:5.1}% Evict={:5.1}% Drop={:5.1}%",
                    c_eval, el, mean_loss, avg_act, c_eval, comp_ratio,
                    100.0 * tot_mrg as f64 / tf,
                    100.0 * tot_ins as f64 / tf,
                    100.0 * tot_evc as f64 / tf,
                    100.0 * tot_drp as f64 / tf,
                );
                if (el == train_len || el == train_len * 8) && c_eval == 1024 {
                    for s in &agg {
                        let stf = s.updated_tokens.max(1) as f64;
                        let sh = (s.n_heads * n_w).max(1) as f64;
                        let s_act = s.active_slots_sum as f64 / sh;
                        let s_tph = s.updated_tokens as f64 / sh;
                        println!(
                            "    L{:02}: slots={:6.1}/{} ({:5.1}x) | Merge={:5.1}% | Insert={:5.1}% | Evict={:5.1}% | Drop={:5.1}%",
                            s.layer_idx, s_act, s.bank_cap, s_tph / s_act.max(1e-6),
                            100.0 * s.merges as f64 / stf,
                            100.0 * s.inserts as f64 / stf,
                            100.0 * s.evicts as f64 / stf,
                            100.0 * s.drops as f64 / stf,
                        );
                    }
                }
            }
        }
    }
}

pub fn run_plan_a_cli(args: &[String]) {
    let steps: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(600);
    let seq_len = 4096usize;
    let batch = 1usize;
    let lr = 2e-3f32;
    println!("==========================================================================================");
    println!("PLAN A: 38M LONG-CONTEXT TRAINING & RATIO SHOWDOWN (d=512, H=8 [hd=64], 12L, W=128)");
    println!("  Train: seq={}, B={} ({} tok/step), {} steps | Corpus: /home/nixos/.hyph/data/{{train,val}}.bin", seq_len, batch, batch * seq_len, steps);
    println!("  Eval : 1x (4096), 2x (8192), 4x (16384) + WC@45s | All +KS");
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_4k = load_fixed_windows(&mut val_shard, 8, 4096);
    let val_8k = load_fixed_windows(&mut val_shard, 4, 8192);
    let val_16k = load_fixed_windows(&mut val_shard, 2, 16384);

    let specs: [(&str, AttnKind, usize, Option<usize>); 5] = [
        ("FullCausal-38M (+KS)", AttnKind::FullCausal, 0, None),
        ("SWA-Only-38M (+KS)", AttnKind::MesKv, 12, None),
        ("MES-KV-38M (3/12, 4:1, +KS)", AttnKind::MesKv, 0, Some(4)),
        ("MES-KV-38M (4/12, 3:1, +KS)", AttnKind::MesKv, 0, Some(3)),
        ("MES-KV-38M (10/12, p=2,+KS)", AttnKind::MesKv, 2, None),
    ];

    let mut summary = Vec::new();
    let n_specs = specs.len();
    for (spec_i, &(name, attn, swa_p, stride_opt)) in specs.iter().enumerate() {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        if attn == AttnKind::MesKv && (swa_p < 12 || stride_opt.is_some()) {
            tr.set_mes_ablation(256, 0.85, true, None);
        }
        tr.set_global_key_shift(true, 99);
        let params_m = tr.num_params() as f64 / 1e6;

        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut wc45: Option<(usize, f32)> = None;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("plan_a read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);

            if wc45.is_none() && train_secs >= 45.0 {
                pb.status("eval @WC45s...");
                wc45 = Some((step + 1, eval_windows(&mut tr, &val_4k)));
            }
        }
        pb.status("eval 4K/8K/16K...");
        let v4k = eval_windows(&mut tr, &val_4k);
        let v8k = eval_windows(&mut tr, &val_8k);
        let v16k = eval_windows(&mut tr, &val_16k);
        pb.finish();
        let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        let s45 = wc45
            .map(|(st, v)| format!("s={:3}/{:.4}", st, v))
            .unwrap_or_else(|| format!("fin/{:.4}", v4k));
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | 1x(4K)={:.4} | 2x(8K)={:.4} | 4x(16K)={:.4} | WC45: {} ({:.1}s)",
            name, params_m, tok_s, v4k, v8k, v16k, s45, t0.elapsed().as_secs_f64()
        );
        summary.push((name, params_m, tok_s, v4k, v8k, v16k, s45));
    }

    let f4 = summary[0].3;
    let f8 = summary[0].4;
    let f16 = summary[0].5;
    println!("\n--- Plan A Summary (Delta vs FullCausal-38M +KS) ---");
    for (name, pm, tps, v4, v8, v16, s45) in &summary {
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | 4K: {:.4} ({:+.4}) | 8K: {:.4} ({:+.4}) | 16K: {:.4} ({:+.4}) | WC45: {}",
            name, pm, tps, v4, v4 - f4, v8, v8 - f8, v16, v16 - f16, s45
        );
    }
}

pub fn run_plan_b_cli(args: &[String]) {
    let steps: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(600);
    let seq_len = 4096usize;
    let batch = 1usize;
    let lr = 2e-3f32;
    println!("==========================================================================================");
    println!(
        "PLAN B: 38M MES-KV (4/12, 3:1) ARCHITECTURE ABLATION (d=512, H=8 [hd=64], 12L, W=128)"
    );
    println!(
        "  Train: seq={}, B={} ({} tok/step), {} steps | Eval: 4K / 8K / 16K (+ zero-shot C=512)",
        seq_len,
        batch,
        batch * seq_len,
        steps
    );
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_4k = load_fixed_windows(&mut val_shard, 8, 4096);
    let val_8k = load_fixed_windows(&mut val_shard, 4, 8192);
    let val_16k = load_fixed_windows(&mut val_shard, 2, 16384);

    // (name, tau, indep_ks, use_lse)
    let specs: [(&str, f32, bool, bool); 5] = [
        ("B0: Base (tau=0.85, Add)", 0.85, false, false),
        ("B1: LSE-Merge (tau=0.85)", 0.85, false, true),
        ("B2: IndepKS + Add (0.85)", 0.85, true, false),
        ("B3: AggMerge (tau=0.70,Add)", 0.70, false, false),
        ("B4: CrispEvict (tau=0.95)", 0.95, false, false),
    ];

    let mut summary = Vec::new();
    let n_specs = specs.len();
    for (spec_i, &(name, tau, indep_ks, use_lse)) in specs.iter().enumerate() {
        let cfg = make_cfg(256, 512, 8, 12, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, AttnKind::MesKv, FfnKind::Relu2);
        tr.set_global_stride(3); // 4/12 MES-KV
        tr.set_mes_ablation(256, tau, true, None);
        tr.set_mes_v29(indep_ks, use_lse);
        tr.set_global_key_shift(true, 99);
        let params_m = tr.num_params() as f64 / 1e6;

        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("plan_b read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);
        }
        pb.status("eval C=256 (4K/8K/16K)...");
        let v4k = eval_windows(&mut tr, &val_4k);
        let v8k = eval_windows(&mut tr, &val_8k);
        let v16k = eval_windows(&mut tr, &val_16k);
        pb.status("eval zero-shot C=512 (16K)...");
        tr.set_mes_ablation(512, tau, true, None);
        let v16k_512 = eval_windows(&mut tr, &val_16k);
        pb.finish();
        let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | 4K={:.4} | 8K={:.4} | 16K={:.4} | 16K(C512)={:.4} ({:.1}s)",
            name, params_m, tok_s, v4k, v8k, v16k, v16k_512, t0.elapsed().as_secs_f64()
        );
        summary.push((name, params_m, tok_s, v4k, v8k, v16k, v16k_512));
    }

    let b4 = summary[0].3;
    let b8 = summary[0].4;
    let b16 = summary[0].5;
    println!("\n--- Plan B Summary (Delta vs B0 Base) ---");
    for (name, pm, tps, v4, v8, v16, v16_512) in &summary {
        println!(
            "  {:<28} | {:5.2}M | {:6.0} t/s | 4K: {:.4} ({:+.4}) | 8K: {:.4} ({:+.4}) | 16K: {:.4} ({:+.4}) | C512@16K: {:.4}",
            name, pm, tps, v4, v4 - b4, v8, v8 - b8, v16, v16 - b16, v16_512
        );
    }
}

pub fn run_plan_c_cli(args: &[String]) {
    let steps: usize = args.first().and_then(|s| s.parse().ok()).unwrap_or(500);
    let long_mode = args.iter().any(|a| a == "long");
    let seq_len = 4096usize;
    let batch = 1usize;
    let lr = 1.5e-3f32;
    println!("==========================================================================================");
    println!("PLAN C: ~114M SCALE-UP SHOWDOWN (d=768, H=12 [hd=64], 16L, W=128)");
    println!("  Train: seq={}, B={} ({} tok/step), {} steps ({:.2}M tok) | Winner config from Plan A+B (4/16, tau=0.70)",
             seq_len, batch, batch * seq_len, steps, (steps * batch * seq_len) as f64 / 1e6);
    println!("  Eval : 1x (4096), 2x (8192), 4x (16384) + checkpoints every 500 steps | All +KS");
    println!("==========================================================================================");

    let mut train_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/train.bin").expect("open train.bin");
    let mut val_shard =
        TokenShard::open_u8("/home/nixos/.hyph/data/val.bin").expect("open val.bin");
    let val_4k = load_fixed_windows(&mut val_shard, 8, 4096);
    let val_8k = load_fixed_windows(&mut val_shard, 4, 8192);
    let val_16k = load_fixed_windows(&mut val_shard, 2, 16384);

    let specs: Vec<(&str, AttnKind, usize, Option<usize>, f32)> = if long_mode {
        vec![
            ("FullCausal-114M (+KS)", AttnKind::FullCausal, 0, None, 0.70),
            (
                "MES-KV-114M (4/16, tau=0.70,+KS)",
                AttnKind::MesKv,
                0,
                Some(4),
                0.70,
            ),
        ]
    } else {
        vec![
            ("FullCausal-114M (+KS)", AttnKind::FullCausal, 0, None, 0.70),
            ("SWA-Only-114M (+KS)", AttnKind::MesKv, 16, None, 0.70),
            (
                "MES-KV-114M (4/16, tau=0.70,+KS)",
                AttnKind::MesKv,
                0,
                Some(4),
                0.70,
            ),
        ]
    };

    let mut summary = Vec::new();
    let n_specs = specs.len();
    for (spec_i, &(name, attn, swa_p, stride_opt, tau)) in specs.iter().enumerate() {
        let cfg = make_cfg(256, 768, 12, 16, 128);
        let lut: Vec<usize> = (0..256).collect();
        let mut tr = FfnGridTrainer::new(cfg, 42, lut, attn, FfnKind::Relu2);
        if let Some(st) = stride_opt {
            tr.set_global_stride(st);
        } else {
            tr.set_swa_prefix(swa_p);
        }
        let is_mes = attn == AttnKind::MesKv && (swa_p < 16 || stride_opt.is_some());
        if is_mes {
            tr.set_mes_ablation(256, tau, true, None);
        }
        tr.set_global_key_shift(true, 99);
        let params_m = tr.num_params() as f64 / 1e6;

        let mut rng = Rng::new(2026);
        let max_off = train_shard.num_tokens.saturating_sub((seq_len + 1) as u64);
        let t0 = Instant::now();
        let mut train_secs = 0.0f64;
        let mut wc90: Option<(usize, f32)> = None;
        let mut pb = RichProgress::new(format!("[{}/{}] {}", spec_i + 1, n_specs, name), steps);

        for step in 0..steps {
            let mut b_x = Vec::with_capacity(batch * seq_len);
            let mut b_y = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = rng.next_u64() % max_off.max(1);
                let (x, y) = train_shard.read_window(off, seq_len).expect("plan_c read");
                b_x.extend_from_slice(&x);
                b_y.extend_from_slice(&y);
            }
            let ts = Instant::now();
            tr.zero_grad();
            let loss = tr.forward_backward_batched_accum(&b_x, &b_y, batch, seq_len, 1.0);
            let cur_lr = cosine_lr(step, steps, lr, 50);
            tr.step_opt(cur_lr, 0.01, 1.0, 1.0);
            backend::sync();
            train_secs += ts.elapsed().as_secs_f64();
            let cur_tps = ((step + 1) * batch * seq_len) as f64 / train_secs.max(1e-6);
            pb.update(step + 1, Some(loss), cur_tps);

            if wc90.is_none() && train_secs >= 90.0 {
                pb.status("eval @WC90s...");
                wc90 = Some((step + 1, eval_windows(&mut tr, &val_4k)));
            }
            if long_mode && (step + 1) % 500 == 0 && (step + 1) < steps {
                pb.status(&format!("eval @step {}...", step + 1));
                let v = eval_windows(&mut tr, &val_4k);
                println!(
                    "    [{}] step={:4}/{} ({:6.0} t/s, {:5.1}s) | val@4K={:.4}",
                    name,
                    step + 1,
                    steps,
                    cur_tps,
                    train_secs,
                    v
                );
            }
        }
        pb.status("eval 4K/8K/16K...");
        let v4k = eval_windows(&mut tr, &val_4k);
        let v8k = eval_windows(&mut tr, &val_8k);
        let v16k = eval_windows(&mut tr, &val_16k);
        let v16k_512 = if is_mes {
            pb.status("eval zero-shot C=512 (16K)...");
            tr.set_mes_ablation(512, tau, true, None);
            Some(eval_windows(&mut tr, &val_16k))
        } else {
            None
        };
        pb.finish();
        let tok_s = (steps * batch * seq_len) as f64 / train_secs.max(1e-6);
        let s90 = wc90
            .map(|(st, v)| format!("s={:3}/{:.4}", st, v))
            .unwrap_or_else(|| format!("fin/{:.4}", v4k));
        let c512_s = v16k_512
            .map(|v| format!(" | C512@16K={:.4}", v))
            .unwrap_or_default();
        println!(
            "  {:<32} | {:6.2}M | {:6.0} t/s | 4K={:.4} | 8K={:.4} | 16K={:.4}{} | WC90: {} ({:.1}s)",
            name, params_m, tok_s, v4k, v8k, v16k, c512_s, s90, t0.elapsed().as_secs_f64()
        );
        summary.push((name, params_m, tok_s, v4k, v8k, v16k, s90));
    }

    let f4 = summary[0].3;
    let f8 = summary[0].4;
    let f16 = summary[0].5;
    println!("\n--- Plan C Summary (Delta vs FullCausal-114M +KS) ---");
    for (name, pm, tps, v4, v8, v16, s90) in &summary {
        println!(
            "  {:<32} | {:6.2}M | {:6.0} t/s | 4K: {:.4} ({:+.4}) | 8K: {:.4} ({:+.4}) | 16K: {:.4} ({:+.4}) | WC90: {}",
            name, pm, tps, v4, v4 - f4, v8, v8 - f8, v16, v16 - f16, s90
        );
    }
}
