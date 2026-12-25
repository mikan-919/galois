#[allow(unused_imports)]
use super::*;

pub fn run_galois1_arena(args: &[String]) {
    let mut tier = String::from("2stage_tiny");
    let mut total_tiles = 400usize; // 400 tiles * 8192 B = 3.28 MB exact Iso-Byte stream
    let mut batch = 8usize;
    let mut seq = 1024usize;
    let mut long_seq = 4096usize;
    let mut base_lr = 4.2e-4f32;
    let mut wall_secs = 25.0f64;
    let mut verify_only = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--tier" if i + 1 < args.len() => {
                tier = args[i + 1].clone();
                i += 2;
            }
            "--tiles" if i + 1 < args.len() => {
                total_tiles = (args[i + 1].parse().unwrap_or(400) / 4 * 4).max(16);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(8).max(1);
                i += 2;
            }
            "--seq" if i + 1 < args.len() => {
                seq = args[i + 1].parse().unwrap_or(1024).max(64);
                i += 2;
            }
            "--long-seq" if i + 1 < args.len() => {
                long_seq = args[i + 1].parse().unwrap_or(4096).max(256);
                i += 2;
            }
            "--lr" if i + 1 < args.len() => {
                base_lr = args[i + 1].parse().unwrap_or(4.2e-4);
                i += 2;
            }
            "--wall-secs" if i + 1 < args.len() => {
                wall_secs = args[i + 1].parse().unwrap_or(25.0);
                i += 2;
            }
            "--verify-only" => {
                verify_only = true;
                i += 1;
            }
            _ => {
                i += 1;
            }
        }
    }

    println!("==========================================================================================");
    println!("  GALOIS-1 (5-PILLAR UNIFIED SYNTHESIS & DIVISION-OF-LABOR ABLATION ARENA)");
    println!(
        "  ICENet v2 x MES-MoE x QAKS DTPR-H x RC-Muon x Non-Abelian Spin(4) RoPE / Spin-MES-KV"
    );
    println!("==========================================================================================");

    // -------------------------------------------------------------------------
    // Gate A1 & A2: FP32 Analytical FD Gradcheck, Activation Checkpointing, O(1) Stream & GALFLAG1 v3
    // -------------------------------------------------------------------------
    backend::set_tf32(false);
    {
        let seq_g = 64usize;
        let sample_g = "Hello 日本語 Rust Galois-1 Spin(4) x MES-MoE x RC-Muon!! pub fn step(&mut self) -> f32 { 42.0 } ";
        let toks_g: Vec<usize> = sample_g
            .as_bytes()
            .iter()
            .cycle()
            .take(seq_g + 1)
            .map(|&b| b as usize)
            .collect();
        let xg = &toks_g[..seq_g];
        let yg = &toks_g[1..=seq_g];

        let eval_main_ce_f64 = |m: &FlagshipModel| -> f64 {
            let (main_lg, _) = m.forward_logits(xg, 1, seq_g);
            let lg = main_lg.to_vec();
            let mut sum = 0.0f64;
            for t in 0..seq_g {
                let row = &lg[t * VOCAB_PAD..(t + 1) * VOCAB_PAD];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = mx
                    + row
                        .iter()
                        .map(|&v| ((v as f64) - mx).exp())
                        .sum::<f64>()
                        .ln();
                sum += lse - (row[yg[t]] as f64);
            }
            sum / (seq_g as f64)
        };

        for &(mode_label, mem_k) in &[
            ("Galois-1c (Spin-SWA + Spin-MES-MoE)", 1u8),
            ("Galois-1b (Spin-SWA + Pure Spin-MES-KV)", 2u8),
        ] {
            let mut cfg_g = FlagshipConfig::small_gradcheck_2stage();
            cfg_g.spin_swa = true;
            cfg_g.mem_kind = mem_k;
            cfg_g.chunk_kv = 4;
            cfg_g.mid_chunk_kv = 4;
            let dt = cfg_g.d_trunk;

            let mut tr =
                FlagshipTrainer::new(FlagshipModel::new(cfg_g.clone(), 1777), false, false);
            tr.zero_grad();
            let l_full = tr.forward_backward_accum(xg, yg, None, 1, seq_g, 1.0, false);

            let eps = 5.0e-3f32;
            let mut checks: Vec<(&str, f32, Box<dyn Fn(&mut FlagshipModel, f32)>)> = vec![
                (
                    "swa.spin_w_omega[clk]",
                    tr.g_trunk[0].spin_w_omega.as_ref().unwrap().to_vec()[3],
                    Box::new(|m, d| {
                        let b = &mut m.trunk_blocks[0].spin_conn.as_mut().unwrap().w_omega;
                        let mut v = b.to_vec();
                        v[3] += d;
                        *b = Buf::from_slice(&v);
                    }),
                ),
                (
                    "swa.spin_w_omega[na]",
                    tr.g_trunk[0].spin_w_omega.as_ref().unwrap().to_vec()[2 * dt + 3],
                    Box::new(move |m, d| {
                        let b = &mut m.trunk_blocks[0].spin_conn.as_mut().unwrap().w_omega;
                        let mut v = b.to_vec();
                        v[2 * dt + 3] += d;
                        *b = Buf::from_slice(&v);
                    }),
                ),
                (
                    "swa.spin_conv_w[2]",
                    tr.g_trunk[0].spin_conv_w.as_ref().unwrap().to_vec()[2],
                    Box::new(|m, d| {
                        let b = &mut m.trunk_blocks[0].spin_conn.as_mut().unwrap().conv_w;
                        let mut v = b.to_vec();
                        v[2] += d;
                        *b = Buf::from_slice(&v);
                    }),
                ),
                (
                    "mem.spin_w_omega[na]",
                    tr.g_trunk[1].spin_w_omega.as_ref().unwrap().to_vec()[2 * dt + 5],
                    Box::new(move |m, d| {
                        let b = &mut m.trunk_blocks[1].spin_conn.as_mut().unwrap().w_omega;
                        let mut v = b.to_vec();
                        v[2 * dt + 5] += d;
                        *b = Buf::from_slice(&v);
                    }),
                ),
            ];
            if mem_k == 1 {
                checks.push((
                    "mem.tpr_qaks[2]",
                    tr.g_trunk[1].tpr_qaks.as_ref().unwrap().to_vec()[2],
                    Box::new(|m, d| {
                        let b = m.trunk_blocks[1].tpr_qaks.as_mut().unwrap();
                        let mut v = b.to_vec();
                        v[2] += d;
                        *b = Buf::from_slice(&v);
                    }),
                ));
            } else {
                checks.push((
                    "mem.kv_ks_w[1]",
                    tr.g_trunk[1].kv_ks_w.as_ref().unwrap().to_vec()[1],
                    Box::new(|m, d| {
                        let b = m.trunk_blocks[1].kv_ks_w.as_mut().unwrap();
                        let mut v = b.to_vec();
                        v[1] += d;
                        *b = Buf::from_slice(&v);
                    }),
                ));
            }

            let mut max_err = 0.0f32;
            for (name, ana, mutate) in &checks {
                let mut mp = FlagshipModel::new(cfg_g.clone(), 1777);
                mutate(&mut mp, eps);
                let mut mm = FlagshipModel::new(cfg_g.clone(), 1777);
                mutate(&mut mm, -eps);
                let num =
                    ((eval_main_ce_f64(&mp) - eval_main_ce_f64(&mm)) / (2.0 * eps as f64)) as f32;
                let err_norm = (ana - num).abs() / ana.abs().max(num.abs()).max(1.0);
                max_err = max_err.max(err_norm);
                println!(
                    "    FD [{:<39}] {:<22} ana={:+.4e} num={:+.4e} err={:.2e}",
                    mode_label, name, ana, num, err_norm
                );
            }
            assert!(
                max_err < 1.5e-3,
                "Galois-1 FD gradcheck failed on {}: {:.3e}",
                mode_label,
                max_err
            );

            // Activation checkpointing exactness
            let mut tr_ck =
                FlagshipTrainer::new(FlagshipModel::new(cfg_g.clone(), 1777), false, true);
            tr_ck.zero_grad();
            let l_ck = tr_ck.forward_backward_accum(xg, yg, None, 1, seq_g, 1.0, false);
            let mut g1 = Vec::new();
            let mut g2 = Vec::new();
            for tg in &tr.g_trunk {
                tg.collect(&mut g1);
            }
            for tg in &tr_ck.g_trunk {
                tg.collect(&mut g2);
            }
            let mut max_gdiff = (l_full - l_ck).abs();
            for (a, b) in g1.into_iter().zip(g2.into_iter()) {
                for (&u, &v) in a.to_vec().iter().zip(b.to_vec().iter()) {
                    max_gdiff = max_gdiff.max((u - v).abs());
                }
            }
            assert!(
                max_gdiff < 1e-5,
                "Galois-1 grad_ckpt drift on {}: {:.3e}",
                mode_label,
                max_gdiff
            );

            // Gate A2: O(1) Streaming (byte-by-byte + batched prefill) vs Parallel forward + GALFLAG1 v3 roundtrip
            let mut cfg_s = cfg_g.clone();
            cfg_s.use_toll = true;
            let model_s = FlagshipModel::new(cfg_s, 4242);
            let ckpt_p = format!("/tmp/galois1_v3_test_m{}.galois", mem_k);
            model_s
                .save_weights(&ckpt_p, 77, 1.2345)
                .expect("save GALFLAG1 v3");
            let (reloaded_s, st_r, bpb_r) =
                FlagshipModel::load_weights(&ckpt_p).expect("load GALFLAG1 v3");
            let _ = fs::remove_file(&ckpt_p);
            assert_eq!(st_r, 77);
            assert!((bpb_r - 1.2345).abs() < 1e-9);

            let mut ws_a = Vec::new();
            let mut ws_b = Vec::new();
            model_s.collect_weights(&mut ws_a);
            reloaded_s.collect_weights(&mut ws_b);
            assert_eq!(ws_a.len(), ws_b.len(), "GALFLAG1 v3 weight count mismatch");
            let mut max_wdiff = 0.0f32;
            for (wa, wb) in ws_a.into_iter().zip(ws_b.into_iter()) {
                for (&u, &v) in wa.to_vec().iter().zip(wb.to_vec().iter()) {
                    max_wdiff = max_wdiff.max((u - v).abs());
                }
            }
            assert_eq!(
                max_wdiff, 0.0,
                "GALFLAG1 v3 weight tensor roundtrip diff nonzero: {:.3e}",
                max_wdiff
            );

            let stream_toks: Vec<usize> = sample_g
                .as_bytes()
                .iter()
                .cycle()
                .take(128)
                .map(|&b| b as usize)
                .collect();
            let lg_par = model_s.forward_logits(&stream_toks, 1, 128).0.to_vec();
            let lg_rel = reloaded_s.forward_logits(&stream_toks, 1, 128).0.to_vec();
            let ckpt_diff = lg_par
                .iter()
                .zip(&lg_rel)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                ckpt_diff < 1.5e-4,
                "GALFLAG1 v3 logit roundtrip diff too large: {:.3e}",
                ckpt_diff
            );

            let mut st_o1 = FlagshipStreamState::new(&model_s);
            let mut max_sdiff = 0.0f32;
            for (t, &tok) in stream_toks.iter().enumerate() {
                let (lg_step, _) = st_o1.step_byte(&model_s, tok);
                let ref_row = &lg_par[t * VOCAB_PAD..(t + 1) * VOCAB_PAD];
                for j in 0..VOCAB_PAD {
                    max_sdiff = max_sdiff.max((lg_step[j] - ref_row[j]).abs());
                }
            }
            let mut st_pf = FlagshipStreamState::new(&model_s);
            let lg_pf = st_pf.prefill(&model_s, &stream_toks);
            let ref_last = &lg_par[127 * VOCAB_PAD..128 * VOCAB_PAD];
            let pf_diff = lg_pf
                .iter()
                .zip(ref_last)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            assert!(
                max_sdiff < 2.5e-3 && pf_diff < 2.5e-3,
                "Galois-1 O(1) stream/prefill diff too large: step={:.3e} pf={:.3e}",
                max_sdiff,
                pf_diff
            );

            println!(
                "  [Gate A1/A2 PASS | {}] FD={:.2e} | CkptGrad={:.2e} | v3Weights={:.1e} (logits={:.1e}) | O(1)Stream={:.2e} | Prefill={:.2e}",
                mode_label, max_err, max_gdiff, max_wdiff, ckpt_diff, max_sdiff, pf_diff
            );
            let _ = io::stdout().flush();
        }
    }
    backend::set_tf32(true);

    if verify_only {
        println!("==========================================================================================");
        return;
    }

    // -------------------------------------------------------------------------
    // Load Multilingual + Code Data & Prepare Deterministic Shared Iso-Byte Stream
    // -------------------------------------------------------------------------
    let home_dir = std::env::var("HOME").unwrap_or_else(|_| String::from("."));
    let en_path = format!("{}/.hyph/data/train.bin", home_dir);
    let val_en_path = format!("{}/.hyph/data/val.bin", home_dir);
    let mut en_disk = DiskStreamSource::open(&en_path);
    let mut ja_disk = DiskStreamSource::open("data/flagship/ja_train.utf8");
    let mut cd_disk = DiskStreamSource::open("data/flagship/code_train.utf8");
    let ja_mem = if ja_disk.is_none() {
        load_ja_fallback()
    } else {
        Vec::new()
    };
    let cd_mem = if cd_disk.is_none() {
        load_code_corpus(false)
    } else {
        Vec::new()
    };

    let pad_for_long = |mut v: Vec<u8>, min_len: usize| -> Vec<u8> {
        if v.is_empty() {
            v = b"Constant-memory raw UTF-8 language modeling.\n".to_vec();
        }
        while v.len() < min_len {
            let clone = v.clone();
            v.extend_from_slice(&clone);
        }
        v
    };
    let min_val_bytes = (long_seq * 5).max(32768);
    let en_val = {
        let mut v = vec![0u8; 512 * 1024];
        if let Ok(mut f) = File::open(&val_en_path) {
            let n = f.read(&mut v).unwrap_or(0);
            v.truncate(n);
        } else {
            v.clear();
        }
        if v.len() < 16384 {
            v = "Constant-memory language modeling on raw UTF-8 bytes without BPE tokenization.\n"
                .repeat(512)
                .into_bytes();
        }
        pad_for_long(v, min_val_bytes)
    };
    let ja_val = pad_for_long(load_ja_val_fallback(), min_val_bytes);
    let cd_val = pad_for_long(load_code_corpus(true), min_val_bytes);

    let tile_rows = batch * seq;
    let total_bytes = total_tiles * tile_rows;
    let mut rng_data = Rng::new(20261215);
    let mut stream_x = vec![0usize; total_bytes];
    let mut stream_y = vec![0usize; total_bytes];
    for g_bi in 0..(total_tiles * batch) {
        let pick = (rng_data.next_u64() % 100) as usize;
        let dx = &mut stream_x[g_bi * seq..(g_bi + 1) * seq];
        let dy = &mut stream_y[g_bi * seq..(g_bi + 1) * seq];
        if pick < 40 {
            if let Some(ref mut d) = en_disk {
                d.sample_utf8_window(seq + 1, &mut rng_data, dx, dy);
            } else {
                sample_mem_window(&en_val, seq, &mut rng_data, dx, dy);
            }
        } else if pick < 75 {
            if let Some(ref mut d) = ja_disk {
                d.sample_utf8_window(seq + 1, &mut rng_data, dx, dy);
            } else {
                sample_mem_window(&ja_mem, seq, &mut rng_data, dx, dy);
            }
        } else if let Some(ref mut d) = cd_disk {
            d.sample_utf8_window(seq + 1, &mut rng_data, dx, dy);
        } else {
            sample_mem_window(&cd_mem, seq, &mut rng_data, dx, dy);
        }
    }

    let base_cfg = FlagshipConfig::from_tier(&tier);
    let cfg_g1a = base_cfg.clone().with_galois1_isoparam(true, 0);
    let cfg_g1b = base_cfg.clone().with_galois1_isoparam(true, 2);
    let cfg_g1c = base_cfg.clone().with_galois1_isoparam(true, 1);

    // -------------------------------------------------------------------------
    // Gate A3: Strict Iso-Parameter 5-Way Synthesis & Division-of-Labor Arena (4-Tile Packed, 3.28 MB)
    // -------------------------------------------------------------------------
    println!(
        "\n  --- Gate A3: Strict Iso-Param 5-Way Synthesis Arena (Base Tier={}, 4-Tile={} B/step, {:.2} MB, Val T={} & 4x Extrap T={}) ---",
        base_cfg.tier_name, 4 * tile_rows, total_bytes as f64 / 1e6, seq, long_seq
    );
    struct G1Variant {
        name: &'static str,
        cfg: FlagshipConfig,
        use_rc: bool,
        lr_mult: f32,
    }
    let variants = [
        G1Variant {
            name: "1. Galois-0.1 (NorMuon 4T Sqrt-2x)",
            cfg: base_cfg.clone(),
            use_rc: false,
            lr_mult: 2.0,
        },
        G1Variant {
            name: "2. Galois-0.1 (+RC-Muon 4T 1x)    ",
            cfg: base_cfg.clone(),
            use_rc: true,
            lr_mult: 1.0,
        },
        G1Variant {
            name: "3. Galois-1a  (+Spin-SWA)         ",
            cfg: cfg_g1a.clone(),
            use_rc: true,
            lr_mult: 1.0,
        },
        G1Variant {
            name: "4. Galois-1b  (+Pure Spin-KV NoTP)",
            cfg: cfg_g1b.clone(),
            use_rc: true,
            lr_mult: 1.0,
        },
        G1Variant {
            name: "5. Galois-1c  (Full Spin-MES-MoE) ",
            cfg: cfg_g1c.clone(),
            use_rc: true,
            lr_mult: 1.0,
        },
    ];

    let n_tiles_a3 = 4usize;
    let n_steps_a3 = total_tiles / n_tiles_a3;
    let step_bytes_a3 = n_tiles_a3 * tile_rows;

    for v in &variants {
        let model = FlagshipModel::new(v.cfg.clone(), 42);
        let n_p = model.num_params();
        let st_mib = model.cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
        let ffn_d = model.cfg.ffn_d;
        let mut tr = FlagshipTrainer::new(model, true, true);
        if v.use_rc {
            tr.enable_rc_muon(tile_rows);
        }
        backend::sync();
        let t0 = Instant::now();
        let mut mid_bpb = 0.0f64;
        for st in 0..n_steps_a3 {
            let frac = (st as f64) / (n_steps_a3.max(1) as f64);
            tr.toll_warmup_frac = frac as f32;
            let cur_lr = cosine_wsd_lr(frac, base_lr * v.lr_mult);
            let off = st * step_bytes_a3;
            tr.zero_grad();
            backend::fast_loss_reset();
            let _ = tr.forward_backward_tiled_core(
                &stream_x[off..off + step_bytes_a3],
                &stream_y[off..off + step_bytes_a3],
                n_tiles_a3,
                batch,
                seq,
                1.0,
                true,
                true,
            );
            let read_stat = st + 1 == n_steps_a3 || st + 1 == n_steps_a3 / 2;
            let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, read_stat);
            if st + 1 == n_steps_a3 / 2 {
                tr.sync_gpu_routers();
                backend::sync();
                let e_en = eval_domain_bpb(&tr.model, &en_val, 4, seq);
                let e_ja = eval_domain_bpb(&tr.model, &ja_val, 4, seq);
                let e_cd = eval_domain_bpb(&tr.model, &cd_val, 3, seq);
                mid_bpb = 0.40 * e_en + 0.35 * e_ja + 0.25 * e_cd;
            }
        }
        tr.sync_gpu_routers();
        backend::sync();
        let dt = t0.elapsed().as_secs_f64();
        let kb_s = (total_bytes as f64 / 1024.0) / dt.max(1e-6);

        let bpb_en = eval_domain_bpb(&tr.model, &en_val, 6, seq);
        let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, 6, seq);
        let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, 4, seq);
        let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;

        let l_en = eval_domain_bpb(&tr.model, &en_val, 3, long_seq);
        let l_ja = eval_domain_bpb(&tr.model, &ja_val, 3, long_seq);
        let l_cd = eval_domain_bpb(&tr.model, &cd_val, 2, long_seq);
        let l_all = 0.40 * l_en + 0.35 * l_ja + 0.25 * l_cd;

        println!(
            "  {} | {:>5.2}M (ffn={:>4}, {:.2}MiB) | {:>5.1} KB/s | @50%={:.4} -> T={} BPB={:.4} (EN={:.4} JA={:.4} Code={:.4}) | 4xExtrap(T={})={:.4}",
            v.name, n_p as f64 / 1e6, ffn_d, st_mib, kb_s, mid_bpb, seq, bpb_all, bpb_en, bpb_ja, bpb_cd, long_seq, l_all
        );
        let _ = io::stdout().flush();
    }

    // -------------------------------------------------------------------------
    // Gate A4: Equal Wall-Clock Dynamic Tiled-Core Showdown (`wall_secs` each, TargetCoreTokens=2048)
    // -------------------------------------------------------------------------
    if wall_secs > 1.0 {
        println!(
            "\n  --- Gate A4: Equal Wall-Clock Dynamic Tiled-Core Showdown ({:.1}s each, TargetCoreTokens=2048) ---",
            wall_secs
        );
        let g4_list = [
            ("Galois-0.1 (NoPE MES-MoE + RC-Muon)     ", base_cfg),
            ("Galois-1b  (Spin-SWA + Pure Spin-MES-KV)", cfg_g1b),
            ("Galois-1c  (Spin-SWA + Spin-MES-MoE)    ", cfg_g1c),
        ];
        for (label, cfg_w) in &g4_list {
            let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg_w.clone(), 42), true, true);
            tr.enable_rc_muon(tile_rows);
            let max_tiles = 6usize;
            let core_tokens = 2048usize;
            let mut rng = Rng::new(77777);
            let mut x_all = vec![0usize; max_tiles * tile_rows];
            let mut y_all = vec![0usize; max_tiles * tile_rows];
            let mut ema_cb = if cfg_w.is_multiscale() {
                9.0f32
            } else {
                3.0f32
            };
            let mut locked_tiles = 0usize;
            let mut bytes_seen = 0u64;
            backend::sync();
            let t0 = Instant::now();
            loop {
                let el = t0.elapsed().as_secs_f64();
                if el >= wall_secs {
                    break;
                }
                let frac = (el / wall_secs).clamp(0.0, 1.0);
                tr.toll_warmup_frac = frac as f32;
                let est_core_per_tile = ((tile_rows as f32) / ema_cb.max(1.0)).max(1.0);
                let raw_t = (((core_tokens as f32) / est_core_per_tile).round() as usize)
                    .clamp(1, max_tiles);
                if locked_tiles == 0 {
                    locked_tiles = raw_t;
                } else {
                    let cur_est = (locked_tiles as f32) * est_core_per_tile;
                    if cur_est < (core_tokens as f32) * 0.80
                        || cur_est > (core_tokens as f32) * 1.25
                    {
                        locked_tiles = raw_t;
                    }
                }
                let n_tiles = locked_tiles;
                let cur_lr = cosine_wsd_lr(frac, base_lr);
                let n_seqs = n_tiles * batch;
                let step_rows = n_tiles * tile_rows;
                for g_bi in 0..n_seqs {
                    let base_tile = ((rng.next_u64() as usize) % (total_tiles * batch)) * seq;
                    x_all[g_bi * seq..(g_bi + 1) * seq]
                        .copy_from_slice(&stream_x[base_tile..base_tile + seq]);
                    y_all[g_bi * seq..(g_bi + 1) * seq]
                        .copy_from_slice(&stream_y[base_tile..base_tile + seq]);
                }
                tr.zero_grad();
                backend::fast_loss_reset();
                let _ = tr.forward_backward_tiled_core(
                    &x_all[..step_rows],
                    &y_all[..step_rows],
                    n_tiles,
                    batch,
                    seq,
                    1.0,
                    true,
                    true,
                );
                bytes_seen += step_rows as u64;
                let obs_cb = if cfg_w.is_multiscale() {
                    tr.last_c2_bytes
                } else {
                    tr.last_c1_bytes
                };
                ema_cb = 0.85 * ema_cb + 0.15 * obs_cb.clamp(1.5, 48.0);
                let _ = tr.step_opt_ex(cur_lr, 0.05, 1.0, 1.0, false);
            }
            let _ = backend::rc_muon_read_telemetry();
            tr.sync_gpu_routers();
            backend::sync();
            let dt = t0.elapsed().as_secs_f64();
            let kb_s = (bytes_seen as f64 / 1024.0) / dt.max(1e-6);
            let bpb_en = eval_domain_bpb(&tr.model, &en_val, 6, seq);
            let bpb_ja = eval_domain_bpb(&tr.model, &ja_val, 6, seq);
            let bpb_cd = eval_domain_bpb(&tr.model, &cd_val, 4, seq);
            let bpb_all = 0.40 * bpb_en + 0.35 * bpb_ja + 0.25 * bpb_cd;

            let l_en = eval_domain_bpb(&tr.model, &en_val, 3, long_seq);
            let l_ja = eval_domain_bpb(&tr.model, &ja_val, 3, long_seq);
            let l_cd = eval_domain_bpb(&tr.model, &cd_val, 2, long_seq);
            let l_all = 0.40 * l_en + 0.35 * l_ja + 0.25 * l_cd;

            println!(
                "  {} | steps={:>4} ({:>5.2} MB, {:>5.1} KB/s) | T={} BPB={:.4} (EN={:.4} JA={:.4} Code={:.4}) | 4xExtrap(T={})={:.4}",
                label, tr.step, bytes_seen as f64 / 1e6, kb_s, seq, bpb_all, bpb_en, bpb_ja, bpb_cd, long_seq, l_all
            );
            let _ = io::stdout().flush();
        }
    }
    println!("==========================================================================================");
}

pub fn run_cli(args: &[String]) {
    let sub = args.first().map(|s| s.as_str()).unwrap_or("verify");
    let rest = if args.len() > 1 { &args[1..] } else { &[] };
    match sub {
        "verify" => run_verify_args(rest),
        "pretrain" => run_pretrain(rest),
        "sft" => run_sft(rest),
        "chat" | "generate" => run_chat_cli(rest),
        "bench-decode" | "bench" => run_bench_decode(rest),
        "shift-bench" | "shift" => run_shift_bench(rest),
        "rc-muon-arena" | "rc-muon" => run_rc_muon_arena(rest),
        "rc-muon-rev9" => run_rc_muon_rev9_arena(rest),
        "rc-muon-rev11" => run_rc_muon_rev11_arena(rest),
        "galois1-arena" | "g1-arena" | "galois1" => run_galois1_arena(rest),
        _ => {
            println!("Usage: galois flagship <verify|pretrain|sft|chat|bench-decode|shift-bench|rc-muon-arena|galois1-arena> [options]");
            println!("   or: galois chat --ckpt <path.galois> [--elastic-cap 256] [--spec-k 4] [--prompt \"...\"]");
        }
    }
}
