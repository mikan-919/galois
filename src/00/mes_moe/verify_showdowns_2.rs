#[allow(unused_imports)]
use super::*;

// =============================================================================
// Suite 4: LM & 64x Extrapolation + 50M 32K Prefill Throughput (`lm`, `profile`)
// =============================================================================

pub fn run_lm_and_profile(
    train_path: &str,
    val_path: &str,
    seconds: f64,
    fixed_steps: Option<usize>,
    eval_lens: &[usize],
    run_prof: bool,
    seed: u64,
) {
    let (dim, n_heads, n_layers, seq_len, batch, lr_max) =
        (256usize, 4usize, 6usize, 512usize, 8usize, 2.0e-3f32);
    let mut train_shard = TokenShard::open_u8(train_path).expect("open train.bin");
    let mut val_shard = TokenShard::open_u8(val_path).expect("open val.bin");

    let n_val_batches = 8usize;
    let mut val_batches = Vec::with_capacity(n_val_batches);
    let mut vrng = Rng::new(77777);
    for _ in 0..n_val_batches {
        let mut in_t = Vec::with_capacity(batch * seq_len);
        let mut tg_t = Vec::with_capacity(batch * seq_len);
        for _ in 0..batch {
            let off = vrng.next_u64() % (val_shard.num_tokens - (seq_len as u64 + 1));
            let (s, g) = val_shard.read_window(off, seq_len).unwrap();
            in_t.extend_from_slice(&s);
            tg_t.extend_from_slice(&g);
        }
        val_batches.push((in_t, tg_t));
    }

    let swa256 = LayerKind::Swa { window: 256 };
    let dtpr_dyn = LayerKind::MesTpr {
        topk: 0,
        tau: -20.0,
        cap: 0,
        attn_mode: 512 | 256 | 64 | 32 | 2,
        merge_tau: -20.0,
    };
    let mes_kv = LayerKind::MesKv {
        chunk: 64,
        cap: 64,
        tau: 0.70,
    };
    let mes_tpr = LayerKind::MesTpr {
        topk: 4,
        tau: -20.0,
        cap: 64,
        attn_mode: 64 | 32 | 2,
        merge_tau: -20.0,
    };

    let fd_base = iso_ffn_d(LayerKind::Baseline, dim, n_heads, 4);
    let fd_swa = iso_ffn_d(swa256, dim, n_heads, 4);
    let fd_dtpr = iso_ffn_d(dtpr_dyn, dim, n_heads, 4);
    let fd_mkv = iso_ffn_d(mes_kv, dim, n_heads, 4);
    let fd_mtpr = iso_ffn_d(mes_tpr, dim, n_heads, 4);

    type BLM = Box<dyn Fn() -> (AnyModel, f64)>;
    let builders: Vec<(&str, BLM)> = vec![
        (
            "Baseline (RoPE + FA2)",
            Box::new(move || {
                let c: Vec<_> = (0..n_layers)
                    .map(|_| (LayerKind::Baseline, true, fd_base))
                    .collect();
                (
                    AnyModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                    (n_layers * 2 * 32768 * dim * 2) as f64 / 1024.0,
                )
            }),
        ),
        (
            "DeltaStream v1.1 (3-Tier)",
            Box::new(move || {
                let m = DeltaStreamV11Model::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_ds11_3tier_schedule(n_layers, dim, n_heads, 1),
                    false,
                    None,
                    seed,
                );
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (AnyModel::Ds11(m), skb)
            }),
        ),
        (
            "SWA256 + MES-KV (5:1)",
            Box::new(move || {
                let c: Vec<_> = (0..n_layers)
                    .map(|l| {
                        if l == 0 {
                            (mes_kv, false, fd_mkv)
                        } else {
                            (swa256, true, fd_swa)
                        }
                    })
                    .collect();
                let skb =
                    (5 * 2 * 256 * dim * 2 + (2 * 64 * dim + 2 * 64 * dim) * 2) as f64 / 1024.0;
                (
                    AnyModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                    skb,
                )
            }),
        ),
        (
            "SWA256 + MES-TPR (5:1)",
            Box::new(move || {
                let c: Vec<_> = (0..n_layers)
                    .map(|l| {
                        if l == 0 {
                            (mes_tpr, false, fd_mtpr)
                        } else {
                            (swa256, true, fd_swa)
                        }
                    })
                    .collect();
                let skb = (5 * 2 * 256 * dim * 2 + ((dim / 16) * 4096 + (dim / 16) * 64 * 48) * 2)
                    as f64
                    / 1024.0;
                (
                    AnyModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                    skb,
                )
            }),
        ),
        (
            "SWA256 + DTPR-H (5:1 Dyn)",
            Box::new(move || {
                let c: Vec<_> = (0..n_layers)
                    .map(|l| {
                        if l == 2 {
                            (dtpr_dyn, false, fd_dtpr)
                        } else {
                            (swa256, true, fd_swa)
                        }
                    })
                    .collect();
                let skb = (5 * 2 * 256 * dim * 2 + (dim / 2 / 16) * 4096 * 2) as f64 / 1024.0;
                (
                    AnyModel::Arena(ArenaLM::new(256, 256, dim, n_heads, &c, seed)),
                    skb,
                )
            }),
        ),
        (
            "4-Exp [MESKV + MESTPR] Full",
            Box::new(move || {
                let m = MesMoeLM::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_mes_moe_full(n_layers, dim, n_heads, 64, 64, 0.70, 64),
                    None,
                    seed,
                );
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (AnyModel::Moe(m), skb)
            }),
        ),
        (
            "4-Exp [MESKV + PureDTPR-H] F",
            Box::new(move || {
                let m = MesMoeLM::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_mes_moe_full_ex(
                        n_layers, dim, n_heads, 64, 64, 0.70, 0, 0, false, false, true,
                    ),
                    None,
                    seed,
                );
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (AnyModel::Moe(m), skb)
            }),
        ),
        (
            "4-Exp [KV+QAKS + DTPR-H] F",
            Box::new(move || {
                let m = MesMoeLM::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_mes_moe_full_ex(
                        n_layers, dim, n_heads, 64, 64, 0.70, 0, 0, true, false, true,
                    ),
                    None,
                    seed,
                );
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (AnyModel::Moe(m), skb)
            }),
        ),
        (
            "SWA+[MESKV + MESTPR] (5:1)",
            Box::new(move || {
                let m = MesMoeLM::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_swa_mes_moe_hybrid(n_layers, dim, n_heads, 256, 64, 64, 0.70, 64, false),
                    None,
                    seed,
                );
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (AnyModel::Moe(m), skb)
            }),
        ),
        (
            "SWA+[MESKV + PureDTPR-H] 5:1",
            Box::new(move || {
                let m = MesMoeLM::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_swa_mes_moe_hybrid_ex(
                        n_layers, dim, n_heads, 256, 64, 64, 0.70, 0, 0, false, false, true, false,
                    ),
                    None,
                    seed,
                );
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (AnyModel::Moe(m), skb)
            }),
        ),
        (
            "SWA+[KV+QAKS + DTPR-H] (5:1)",
            Box::new(move || {
                let m = MesMoeLM::new(
                    256,
                    256,
                    dim,
                    n_heads,
                    &make_swa_mes_moe_hybrid_ex(
                        n_layers, dim, n_heads, 256, 64, 64, 0.70, 0, 0, true, false, true, false,
                    ),
                    None,
                    seed,
                );
                let skb = m.o1_state_bytes_bf16() as f64 / 1024.0;
                (AnyModel::Moe(m), skb)
            }),
        ),
    ];

    println!("==================================================================================================================");
    if let Some(st) = fixed_steps {
        println!("  4-EXPERT MEMORY MoE LM & 64x EXTRAPOLATION — EQUAL-STEP ({} steps, d=256, H=4, L=6, T=512, B=8)", st);
    } else {
        println!("  4-EXPERT MEMORY MoE LM & 64x EXTRAPOLATION — EQUAL WALL-CLOCK ({:.0}s/model, d=256, H=4, L=6, T=512, B=8)", seconds);
    }
    println!("==================================================================================================================");
    println!(
        "{:<28} | {:>6} | {:>10} | {:>6} | {:>9} | {:>8} | {:>8}",
        "Architecture", "Params", "State@32K", "Steps", "Bytes/s", "Val BPB", "Delta"
    );
    println!("{}", "-".repeat(94));

    let mut base_bpb = 0.0f32;
    for (idx, (label, build)) in builders.into_iter().enumerate() {
        backend::clear_pool();
        let (mut m, skb) = build();
        let pm = m.param_count() as f64 / 1e6;
        let mut trng = Rng::new(12345 ^ seed);
        let mut secs = 0.0f64;
        let mut step = 0usize;
        while if let Some(ms) = fixed_steps {
            step < ms
        } else {
            secs < seconds
        } {
            let t0 = Instant::now();
            step += 1;
            let frac = if let Some(ms) = fixed_steps {
                (step as f32 / ms as f32).min(1.0)
            } else {
                (secs / seconds).min(1.0) as f32
            };
            let lr = if frac < 0.05 {
                lr_max * (frac / 0.05).max(0.05)
            } else {
                let p = (frac - 0.05) / 0.95;
                lr_max * (0.1 + 0.9 * 0.5 * (1.0 + (std::f32::consts::PI * p).cos()))
            };
            let mut in_t = Vec::with_capacity(batch * seq_len);
            let mut tg_t = Vec::with_capacity(batch * seq_len);
            for _ in 0..batch {
                let off = trng.next_u64() % (train_shard.num_tokens - (seq_len as u64 + 1));
                let (s, g) = train_shard.read_window(off, seq_len).unwrap();
                in_t.extend_from_slice(&s);
                tg_t.extend_from_slice(&g);
            }
            m.train_lm(&in_t, &tg_t, batch, seq_len, lr, step);
            backend::sync();
            secs += t0.elapsed().as_secs_f64();
        }
        let mut vloss = 0.0f32;
        for (in_t, tg_t) in &val_batches {
            let logits = m.forward_eval(in_t, batch, seq_len);
            vloss += backend::cross_entropy(&logits, tg_t, batch * seq_len, 256).0;
        }
        let vbpb = (vloss / val_batches.len() as f32) / std::f32::consts::LN_2;
        if idx == 0 {
            base_bpb = vbpb;
        }
        let delta = vbpb - base_bpb;
        let bps = (step * batch * seq_len) as f64 / secs.max(1e-6);
        let st_str = if skb >= 1024.0 {
            format!("{:>7.2} MB", skb / 1024.0)
        } else {
            format!("{:>7.1} KB", skb)
        };
        println!(
            "{:<28} | {:>5.2}M | {:>10} | {:>6} | {:>9.0} | {:>8.4} | {:>+8.4}",
            label, pm, st_str, step, bps, vbpb, delta
        );
        if let AnyModel::Moe(ref mm) = m {
            let g = mm.avg_expert_gates();
            println!(
                "    [Router Gates] MESKV#0={:4.1}% | MESKV#1={:4.1}% | MESTPR#0={:4.1}% | MESTPR#1={:4.1}%",
                g[0] * 100.0, g[1] * 100.0, g[2] * 100.0, g[3] * 100.0
            );
        }
        if !eval_lens.is_empty() {
            let mut parts = Vec::with_capacity(eval_lens.len());
            for &elen in eval_lens {
                backend::clear_pool();
                let n_win = ((val_shard.num_tokens as usize).saturating_sub(1) / elen).clamp(1, 4);
                let mut erng = Rng::new(88888 ^ (elen as u64));
                let mut sum = 0.0f32;
                for _ in 0..n_win {
                    let off = erng.next_u64() % (val_shard.num_tokens - (elen as u64 + 1));
                    let (s, g) = val_shard.read_window(off, elen).unwrap();
                    let logits = m.forward_eval(&s, 1, elen);
                    sum +=
                        backend::cross_entropy(&logits, &g, elen, 256).0 / std::f32::consts::LN_2;
                }
                backend::sync();
                parts.push(format!("L={}: {:.4}", elen, sum / n_win as f32));
            }
            println!("    [Zero-Shot Extrap] {}", parts.join(" | "));
        }
        drop(m);
        backend::clear_pool();
    }
    println!();

    if run_prof {
        let (pd, ph, pl) = (512usize, 8usize, 16usize);
        let lens = [512usize, 2048, 8192, 16384, 32768];
        println!("==================================================================================================================");
        println!(
            "  50M-SCALE O(1) STATE FOOTPRINT & 32K PREFILL THROUGHPUT (`d=512, H=8, L=16, B=1`)"
        );
        println!("==================================================================================================================");
        println!(
            "{:<28} | {:>6} | {:>10} | {:>9} | {:>9} | {:>9} | {:>11}",
            "Architecture", "Params", "State@128K", "T=2048", "T=8192", "T=32768", "32K tok/s"
        );
        println!("{}", "-".repeat(98));

        let toks_all: Vec<usize> = (0..32768).map(|i| (i * 31 + 7) % 256).collect();
        type BP = Box<dyn Fn() -> (AnyModel, f64)>;
        let prof_list: Vec<(&str, BP)> = vec![
            (
                "DeltaStream v1.1 (3-Tier)",
                Box::new(move || {
                    let m = DeltaStreamV11Model::new(
                        256,
                        256,
                        pd,
                        ph,
                        &make_ds11_3tier_schedule(pl, pd, ph, 1),
                        false,
                        None,
                        42,
                    );
                    let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                    (AnyModel::Ds11(m), mb)
                }),
            ),
            (
                "4-Exp [MESKV + MESTPR] Full",
                Box::new(move || {
                    let m = MesMoeLM::new(
                        256,
                        256,
                        pd,
                        ph,
                        &make_mes_moe_full(pl, pd, ph, 64, 64, 0.70, 64),
                        None,
                        42,
                    );
                    let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                    (AnyModel::Moe(m), mb)
                }),
            ),
            (
                "4-Exp [MESKV + PureDTPR-H] F",
                Box::new(move || {
                    let m = MesMoeLM::new(
                        256,
                        256,
                        pd,
                        ph,
                        &make_mes_moe_full_ex(pl, pd, ph, 64, 64, 0.70, 0, 0, false, false, true),
                        None,
                        42,
                    );
                    let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                    (AnyModel::Moe(m), mb)
                }),
            ),
            (
                "4-Exp [KV+QAKS + DTPR-H] F",
                Box::new(move || {
                    let m = MesMoeLM::new(
                        256,
                        256,
                        pd,
                        ph,
                        &make_mes_moe_full_ex(pl, pd, ph, 64, 64, 0.70, 0, 0, true, false, true),
                        None,
                        42,
                    );
                    let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                    (AnyModel::Moe(m), mb)
                }),
            ),
            (
                "SWA+[MESKV + MESTPR] (5:1)",
                Box::new(move || {
                    let m = MesMoeLM::new(
                        256,
                        256,
                        pd,
                        ph,
                        &make_swa_mes_moe_hybrid(pl, pd, ph, 256, 64, 64, 0.70, 64, false),
                        None,
                        42,
                    );
                    let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                    (AnyModel::Moe(m), mb)
                }),
            ),
            (
                "SWA+[MESKV + PureDTPR-H] 5:1",
                Box::new(move || {
                    let m = MesMoeLM::new(
                        256,
                        256,
                        pd,
                        ph,
                        &make_swa_mes_moe_hybrid_ex(
                            pl, pd, ph, 256, 64, 64, 0.70, 0, 0, false, false, true, false,
                        ),
                        None,
                        42,
                    );
                    let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                    (AnyModel::Moe(m), mb)
                }),
            ),
            (
                "SWA+[KV+QAKS + DTPR-H] (5:1)",
                Box::new(move || {
                    let m = MesMoeLM::new(
                        256,
                        256,
                        pd,
                        ph,
                        &make_swa_mes_moe_hybrid_ex(
                            pl, pd, ph, 256, 64, 64, 0.70, 0, 0, true, false, true, false,
                        ),
                        None,
                        42,
                    );
                    let mb = m.o1_state_bytes_bf16() as f64 / (1024.0 * 1024.0);
                    (AnyModel::Moe(m), mb)
                }),
            ),
        ];

        for (label, build) in prof_list {
            backend::clear_pool();
            let (m, mb) = build();
            let pm = m.param_count() as f64 / 1e6;
            let mut ms_map = Vec::new();
            for &l in &[2048usize, 8192, 32768] {
                let sl = &toks_all[..l];
                let _ = m.forward_eval(sl, 1, l);
                backend::sync();
                let mut ts = Vec::with_capacity(3);
                for _ in 0..3 {
                    let t0 = Instant::now();
                    let _ = m.forward_eval(sl, 1, l);
                    backend::sync();
                    ts.push(t0.elapsed().as_secs_f64() * 1000.0);
                }
                ts.sort_by(|a, b| a.partial_cmp(b).unwrap());
                ms_map.push(ts[1]);
            }
            let _ = lens;
            let tok_s = 32768.0 / (ms_map[2] / 1000.0);
            println!(
                "{:<28} | {:>5.1}M | {:>7.2} MB | {:>7.1}ms | {:>7.1}ms | {:>7.1}ms | {:>11.0}",
                label, pm, mb, ms_map[0], ms_map[1], ms_map[2], tok_s
            );
            drop(m);
            backend::clear_pool();
        }
        println!();
    }
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("all");
    let mut seconds = 15.0f64;
    let mut steps_opt: Option<usize> = None;
    let mut seed = 42u64;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => {
                seconds = args[i + 1].parse().unwrap();
                i += 2;
            }
            "--steps" if i + 1 < args.len() => {
                steps_opt = Some(args[i + 1].parse().unwrap());
                i += 2;
            }
            "--seed" if i + 1 < args.len() => {
                seed = args[i + 1].parse().unwrap();
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }
    let train_p = "/home/nixos/.hyph/data/train.bin";
    let val_p = "/home/nixos/.hyph/data/val.bin";
    let _ = fs::create_dir_all("experiments/mes_moe_comparison");
    let _ = (make_deltaflow_schedule, RtcConfig::v11_default);

    match sub {
        "verify" => run_verify(),
        "mqar" => run_mqar_showdown(
            steps_opt.map(|s| s.min(600)).unwrap_or(600),
            steps_opt.unwrap_or(1000),
            seed,
        ),
        "s3-z" => run_s3_and_zloop_showdown(steps_opt.unwrap_or(900), 750, seed),
        "lm" => run_lm_and_profile(
            train_p,
            val_p,
            seconds,
            steps_opt,
            &[512, 2048, 8192, 32768],
            false,
            seed,
        ),
        "profile" => run_lm_and_profile(train_p, val_p, 1.0, Some(1), &[], true, seed),
        "all" => {
            run_verify();
            run_mqar_showdown(600, 1000, seed);
            run_s3_and_zloop_showdown(900, 750, seed);
            run_lm_and_profile(
                train_p,
                val_p,
                seconds,
                None,
                &[512, 2048, 8192, 32768],
                true,
                seed,
            );
            run_lm_and_profile(
                train_p,
                val_p,
                seconds,
                Some(400),
                &[512, 2048, 8192, 32768],
                false,
                seed,
            );
        }
        _ => println!(
            "Usage: mes_moe_runner <verify|mqar|s3-z|lm|profile|all> [--seconds F] [--steps N]"
        ),
    }
}
