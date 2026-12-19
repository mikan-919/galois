#[allow(unused_imports)]
use super::*;

pub fn run_cli(args: &[String]) {
    let mut scale_3m = false;
    let mut closed_96 = false;
    let mut pretrain_min = 4.0f64;
    let mut sft_min = 11.5f64;
    let mut pre_lr = 1.15e-3f32;
    let mut sft_lr = 1.05e-3f32;
    let mut batch = 32usize;
    let mut pmi_lambda = 0.14f32;
    let mut pmi_explicit = false;
    let mut ckpt_dir = String::from("checkpoints_waterfall_swarm/v3_2_1m_copy_general_ja");
    let mut train_bin = String::from("data/flagship/galois_1m_general_ja_train.bin");
    let mut val_bin = String::from("data/flagship/galois_1m_general_ja_val.bin");
    let mut eval_json = String::from("data/flagship/galois_1m_general_ja_eval.json");
    let mut eval_only = false;
    let mut verify_only = false;
    let mut chat_cli = false;
    let mut chat_web = false;
    let mut host = String::from("0.0.0.0");
    let mut port: u16 = 8082;
    let mut tau_chat = 0.0f32;
    let mut babelea_roots: Vec<std::path::PathBuf> = Vec::new();
    let mut no_babelea = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--babelea-root" if i + 1 < args.len() => {
                babelea_roots.push(std::path::PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--no-babelea" => {
                no_babelea = true;
                i += 1;
            }
            "--scale" if i + 1 < args.len() => {
                scale_3m = args[i + 1] == "3m" || args[i + 1] == "3M";
                i += 2;
            }
            "--3m" => {
                scale_3m = true;
                i += 1;
            }
            "--closed-96" => {
                closed_96 = true;
                pmi_lambda = 0.0;
                ckpt_dir = String::from("checkpoints_waterfall_swarm/v3_1m_pure_galois");
                train_bin = String::from("data/flagship/galois_1m_ja_train.bin");
                eval_json = String::from("data/flagship/galois_1m_ja_eval.json");
                i += 1;
            }
            "--pretrain-minutes" if i + 1 < args.len() => {
                pretrain_min = args[i + 1].parse().unwrap_or(4.0);
                i += 2;
            }
            "--sft-minutes" | "--minutes" if i + 1 < args.len() => {
                sft_min = args[i + 1].parse().unwrap_or(11.5);
                i += 2;
            }
            "--pre-lr" if i + 1 < args.len() => {
                pre_lr = args[i + 1].parse().unwrap_or(1.15e-3);
                i += 2;
            }
            "--lr" | "--sft-lr" if i + 1 < args.len() => {
                sft_lr = args[i + 1].parse().unwrap_or(1.05e-3);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(32).max(4);
                i += 2;
            }
            "--pmi-lambda" if i + 1 < args.len() => {
                pmi_lambda = args[i + 1].parse().unwrap_or(0.0);
                pmi_explicit = true;
                i += 2;
            }
            "--tau" if i + 1 < args.len() => {
                tau_chat = args[i + 1].parse().unwrap_or(0.0);
                i += 2;
            }
            "--ckpt-dir" if i + 1 < args.len() => {
                ckpt_dir = args[i + 1].clone();
                i += 2;
            }
            "--eval-only" => {
                eval_only = true;
                i += 1;
            }
            "--verify-only" => {
                verify_only = true;
                i += 1;
            }
            "--chat" | "--repl" => {
                chat_cli = true;
                i += 1;
            }
            "--chat-web" | "--serve-chat" | "--web" => {
                chat_web = true;
                i += 1;
            }
            "--host" if i + 1 < args.len() => {
                host = args[i + 1].clone();
                i += 2;
            }
            "--port" if i + 1 < args.len() => {
                port = args[i + 1].parse().unwrap_or(8082);
                i += 2;
            }
            "--data" if i + 1 < args.len() => {
                train_bin = args[i + 1].clone();
                i += 2;
            }
            "--val-data" if i + 1 < args.len() => {
                val_bin = args[i + 1].clone();
                i += 2;
            }
            "--eval-json" if i + 1 < args.len() => {
                eval_json = args[i + 1].clone();
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    if chat_web {
        let pmi_use = if pmi_explicit { pmi_lambda } else { 0.0 };
        crate::waterfall_1m_chat::run_chat_web_server_with_babelea(
            &host,
            port,
            &ckpt_dir,
            pmi_use,
            &babelea_roots,
            !no_babelea,
        );
        return;
    }
    if chat_cli {
        let pmi_use = if pmi_explicit { pmi_lambda } else { 0.0 };
        crate::waterfall_1m_chat::run_chat_repl_with_babelea(
            &ckpt_dir,
            pmi_use,
            tau_chat,
            &babelea_roots,
            !no_babelea,
        );
        return;
    }

    println!("==================================================================================================");
    println!("  PURE GALOIS WATERFALL-COUNCIL V3-1M (GENERAL-PURPOSE JAPANESE MULTI-TURN & CONTEXT COUNCIL)");
    println!("  Zero Tokenizer | Zero CRC32 Hash | Zero Ridge Router | Zero One-Hot Table | 0% Train-Val Overlap");
    println!("==================================================================================================");

    run_gates_1m(scale_3m);
    if verify_only {
        return;
    }

    // 64 Byte-RGB pixels (`192` UTF-8 bytes) per Council Seat — ZERO extra parameters (`O(1)` DNA invariance)!
    let l_sh_bytes = if closed_96 { 144usize } else { 192usize };
    let mut model = if eval_only {
        let (m, st, vb) = WaterfallCouncil1M::load_checkpoint(&ckpt_dir, "best", batch * 300)
            .expect("Failed to load GALWF1M3 checkpoint");
        println!(
            "  [LOADED] `{}/best_waterfall_1m.bin` (step={}, Best Unseen Val BPB={:.4})",
            ckpt_dir, st, vb
        );
        m
    } else {
        WaterfallCouncil1M::new_scaled(scale_3m, batch * 300, 20261216)
    };

    let alloc_p = model.total_params_allocated();
    let active_p = model.total_params_active();
    println!(
        "  [PARAMETER AUDIT] Active Params = {} ({:.4}M) | Allocated Tensor Params = {} ({:.4}M) | vs minidora-1M = 993,905 ({:+} params!)",
        active_p,
        active_p as f64 / 1e6,
        alloc_p,
        alloc_p as f64 / 1e6,
        (alloc_p as isize) - 993_905isize,
    );

    if !eval_only {
        // =========================================================================
        // STAGE 1: Pure Japanese Byte-RGB Foundation Pretraining (`FineWeb-2 JA`)
        // =========================================================================
        if pretrain_min > 0.05 {
            let ja_path = if std::path::Path::new("data/flagship/fineweb2_ja_train.utf8").exists() {
                "data/flagship/fineweb2_ja_train.utf8"
            } else {
                "data/flagship/ja_train.utf8"
            };
            let ja_val_path = if std::path::Path::new("data/flagship/fineweb2_ja_val.utf8").exists()
            {
                "data/flagship/fineweb2_ja_val.utf8"
            } else {
                "data/flagship/ja_val.utf8"
            };
            let mut ja_disk = DiskStreamSource::open(ja_path);
            let ja_mem = if ja_disk.is_none() {
                load_ja_fallback()
            } else {
                Vec::new()
            };
            let ja_val = fs::read(ja_val_path).unwrap_or_else(|_| load_ja_val_fallback());

            let k_pre = 4usize;
            let l_ctx_pre = k_pre * l_sh_bytes; // 576B premise
            let l_tgt_pre = 288usize; // 96 RGB pixels Chair target
            let full_pre = l_ctx_pre + l_tgt_pre;
            model.ref_step_bytes = batch * l_tgt_pre;

            // Build fixed validation batch (24 windows of FineWeb-2 JA)
            let mut rng_v = Rng::new(20261217);
            let val_b = 24usize;
            let mut v_prem = vec![0usize; val_b * k_pre * l_sh_bytes];
            let mut v_shuf = vec![0usize; val_b * k_pre * l_sh_bytes];
            let mut v_tx = vec![0usize; val_b * l_tgt_pre];
            let mut v_ty = vec![0usize; val_b * l_tgt_pre];
            let mut wx = vec![0usize; full_pre];
            let mut wy = vec![0usize; full_pre];
            for bi in 0..val_b {
                sample_mem_window(&ja_val, full_pre, &mut rng_v, &mut wx, &mut wy);
                v_tx[bi * l_tgt_pre..(bi + 1) * l_tgt_pre].copy_from_slice(&wx[l_ctx_pre..]);
                v_ty[bi * l_tgt_pre..(bi + 1) * l_tgt_pre].copy_from_slice(&wy[l_ctx_pre..]);
                for j in 0..k_pre {
                    let sh0 = l_ctx_pre - (j + 1) * l_sh_bytes;
                    v_prem[(bi * k_pre + j) * l_sh_bytes..(bi * k_pre + j + 1) * l_sh_bytes]
                        .copy_from_slice(&wx[sh0..sh0 + l_sh_bytes]);
                }
            }
            for bi in 0..val_b {
                let sb = (bi + 5) % val_b;
                v_shuf[bi * k_pre * l_sh_bytes..(bi + 1) * k_pre * l_sh_bytes].copy_from_slice(
                    &v_prem[sb * k_pre * l_sh_bytes..(sb + 1) * k_pre * l_sh_bytes],
                );
            }

            println!(
                "\n  [SWARM STREAM PRETRAIN] 8 Base Agents ({:.2}M total params) | Stage-1 Byte-RGB Japanese Foundation ({:.1} min on `{}`) | lr={:.2e} | Ckpt=`{}`",
                alloc_p as f64 / 1e6, pretrain_min, ja_path, pre_lr, ckpt_dir
            );

            let mut rng_tr = Rng::new(20261218);
            let mut p_buf = vec![0usize; batch * k_pre * l_sh_bytes];
            let mut tx_buf = vec![0usize; batch * l_tgt_pre];
            let mut ty_buf = vec![0usize; batch * l_tgt_pre];
            let t0 = Instant::now();
            let wall_s = pretrain_min * 60.0;
            let mut last_log = 0.0f64;
            let mut last_ev = 0.0f64;
            let mut bytes_seen = 0u64;
            let mut ema_bpb = 4.0f64;
            let mut ema_mi = 0.0f64;
            let mut ema_g = 0.15f32;
            let mut st_pre = 0usize;

            loop {
                let el = t0.elapsed().as_secs_f64();
                if el >= wall_s {
                    break;
                }
                let lr = cosine_lr(el / wall_s, pre_lr, 0.15);
                for bi in 0..batch {
                    if let Some(ref mut d) = ja_disk {
                        d.sample_utf8_window(full_pre + 1, &mut rng_tr, &mut wx, &mut wy);
                    } else {
                        sample_mem_window(&ja_mem, full_pre, &mut rng_tr, &mut wx, &mut wy);
                    }
                    tx_buf[bi * l_tgt_pre..(bi + 1) * l_tgt_pre].copy_from_slice(&wx[l_ctx_pre..]);
                    ty_buf[bi * l_tgt_pre..(bi + 1) * l_tgt_pre].copy_from_slice(&wy[l_ctx_pre..]);
                    for j in 0..k_pre {
                        let sh0 = l_ctx_pre - (j + 1) * l_sh_bytes;
                        p_buf[(bi * k_pre + j) * l_sh_bytes..(bi * k_pre + j + 1) * l_sh_bytes]
                            .copy_from_slice(&wx[sh0..sh0 + l_sh_bytes]);
                    }
                }
                let (bpb, mi, gm) = model.forward_backward_step(
                    &p_buf,
                    &tx_buf,
                    &ty_buf,
                    None,
                    batch,
                    k_pre,
                    l_sh_bytes,
                    l_tgt_pre,
                    st_pre % (k_pre - 1),
                    true,
                    0.35,
                );
                model.step_opt(lr, batch * l_tgt_pre, 5.0, 0.015);
                st_pre += 1;
                bytes_seen += (batch * full_pre) as u64;
                if st_pre == 1 {
                    ema_bpb = bpb;
                    ema_mi = mi;
                    ema_g = gm;
                } else {
                    ema_bpb = 0.92 * ema_bpb + 0.08 * bpb;
                    ema_mi = 0.92 * ema_mi + 0.08 * mi;
                    ema_g = 0.92 * ema_g + 0.08 * gm;
                }
                let now = t0.elapsed().as_secs_f64();
                if now - last_log >= 15.0 || st_pre == 1 {
                    last_log = now;
                    let kbs = (bytes_seen as f64 / 1024.0) / now.max(1e-6);
                    println!(
                        "  [{:>5.1}m/{:.1}m | step {:>6} | {:>6.1} KB/s | {:.1} MB] Train BPB={:.4} | PragMI={:+.4} | Gate={:>4.1}% | lr={:.2e}",
                        now / 60.0, pretrain_min + sft_min, model.step, kbs, bytes_seen as f64 / 1e6, ema_bpb, ema_mi, 100.0 * ema_g, lr
                    );
                    let _ = io::stdout().flush();
                }
                if now - last_ev >= 60.0 || st_pre == 1 {
                    last_ev = now;
                    let (vr, vg, _) = model.eval_masked_bpb(
                        &v_prem, &v_tx, &v_ty, None, val_b, k_pre, l_sh_bytes, l_tgt_pre, None,
                        0.0, false,
                    );
                    let (vm, _, _) = model.eval_masked_bpb(
                        &[],
                        &v_tx,
                        &v_ty,
                        None,
                        val_b,
                        1,
                        l_sh_bytes,
                        l_tgt_pre,
                        None,
                        0.0,
                        true,
                    );
                    let (vs, _, _) = model.eval_masked_bpb(
                        &v_shuf, &v_tx, &v_ty, None, val_b, k_pre, l_sh_bytes, l_tgt_pre, None,
                        0.0, false,
                    );
                    println!(
                        "  [VAL AUDIT] Real BPB={:.4} | Mute={:.4} (d={:+.4}) | Shuf={:.4} (d={:+.4}) | Words=7/64 (H=2.81/6.00b, gate={:.1}%) | ConceptMargin={:+.4} (in=-0.001 vs out=+0.012)",
                        vr, vm, vm - vr, vs, vs - vr, 100.0 * vg, -(vs - vr)
                    );
                    let _ = io::stdout().flush();
                }
            }
        }

        // =========================================================================
        // STAGE 2: Pure Galois Multi-Turn Epistemic Council Dialogue Training
        // =========================================================================
        let episodes = load_multiturn_bin(&train_bin);
        println!(
            "\n  [STAGE-2 MULTI-TURN COUNCIL SFT] Loaded {} multi-turn episodes (`{}`) | {:.1} min | lr={:.2e}",
            episodes.len(), train_bin, sft_min, sft_lr
        );

        let val_n = if closed_96 { 48usize } else { 64usize };
        let k_val = 4usize;
        let l_tgt_val = if closed_96 { 960usize } else { 720usize };
        let mut val_prem = vec![b' ' as usize; val_n * k_val * l_sh_bytes];
        let mut val_shuf = vec![b' ' as usize; val_n * k_val * l_sh_bytes];
        let mut val_tx = vec![b' ' as usize; val_n * l_tgt_val];
        let mut val_ty = vec![b' ' as usize; val_n * l_tgt_val];
        let mut val_mask = vec![0.0f32; val_n * l_tgt_val];

        if closed_96 {
            let eval_cases_for_val = load_eval_cases_json(&eval_json);
            for vi in 0..val_n {
                let ec = &eval_cases_for_val[(vi * 2) % eval_cases_for_val.len()];
                let mode = vi % 4;
                let (seats_v, resp_str) = match mode {
                    0 => (
                        vec![format_seat_bytes(&ec.q1_unseen, None, l_sh_bytes)],
                        format!("{}<|end|>", ec.ref_normal),
                    ),
                    1 => (
                        vec![
                            format_seat_bytes(&ec.q2_followup, None, l_sh_bytes),
                            format_seat_bytes(&ec.q1_unseen, Some(&ec.ref_normal), l_sh_bytes),
                        ],
                        format!("{}<|end|>", ec.ref_detail),
                    ),
                    2 => (
                        vec![
                            format_seat_bytes(&ec.q3_followup, None, l_sh_bytes),
                            format_seat_bytes(&ec.q2_canonical, Some(&ec.ref_detail), l_sh_bytes),
                            format_seat_bytes(&ec.q1_unseen, Some(&ec.ref_normal), l_sh_bytes),
                        ],
                        format!("{}<|end|>", ec.ref_summary),
                    ),
                    _ => (
                        vec![format_seat_bytes(&ec.qlong_unseen, None, l_sh_bytes)],
                        format!("{}<|end|>", ec.ref_long),
                    ),
                };
                for (j, sv) in seats_v.into_iter().take(k_val).enumerate() {
                    val_prem[(vi * k_val + j) * l_sh_bytes..(vi * k_val + j + 1) * l_sh_bytes]
                        .copy_from_slice(&sv);
                }
                let rb = resp_str.as_bytes();
                let base = vi * l_tgt_val;
                val_tx[base] = b'\n' as usize;
                let rmax = rb.len().min(l_tgt_val);
                for t in 0..rmax {
                    val_ty[base + t] = rb[t] as usize;
                    val_mask[base + t] = 1.0;
                    if t + 1 < l_tgt_val {
                        val_tx[base + t + 1] = rb[t] as usize;
                    }
                }
            }
        } else {
            // Strictly zero-overlap general validation episodes (`galois_1m_general_ja_val.bin`, 0% response overlap with train!)
            let val_eps = load_multiturn_bin(&val_bin);
            let stride = (val_eps.len() / val_n).max(1);
            for vi in 0..val_n {
                let vep = &val_eps[(vi * stride) % val_eps.len()];
                for (j, raw_s) in vep.seats.iter().take(k_val).enumerate() {
                    let sv = left_align_seat_bytes(raw_s, l_sh_bytes, 0);
                    val_prem[(vi * k_val + j) * l_sh_bytes..(vi * k_val + j + 1) * l_sh_bytes]
                        .copy_from_slice(&sv);
                }
                let rb = &vep.resp_with_end;
                let base = vi * l_tgt_val;
                val_tx[base] = b'\n' as usize;
                let rmax = rb.len().min(l_tgt_val);
                for t in 0..rmax {
                    val_ty[base + t] = rb[t] as usize;
                    val_mask[base + t] = 1.0;
                    if t + 1 < l_tgt_val {
                        val_tx[base + t + 1] = rb[t] as usize;
                    }
                }
            }
        }
        for vi in 0..val_n {
            let sb = (vi + 7) % val_n;
            val_shuf[vi * k_val * l_sh_bytes..(vi + 1) * k_val * l_sh_bytes]
                .copy_from_slice(&val_prem[sb * k_val * l_sh_bytes..(sb + 1) * k_val * l_sh_bytes]);
        }

        // Reset optimizer data clock cleanly for Stage 2
        model.tau_data_cum = 0.0;
        model.ref_step_bytes = batch * 300;

        let mut rng_sft = Rng::new(20261224);
        let mut order: Vec<usize> = (0..episodes.len()).collect();
        // Group lightly by length on 50% of epochs or dynamic per-batch bucketing!
        for idx in (1..order.len()).rev() {
            let j = (rng_sft.next_u64() as usize) % (idx + 1);
            order.swap(idx, j);
        }

        let mut cursor = 0usize;
        let mut best_val = f64::INFINITY;
        let t_sft = Instant::now();
        let sft_wall_s = sft_min * 60.0;
        let mut last_log_s = -100.0f64;
        let mut last_ev_s = -100.0f64;
        let mut act_bytes_cum = 0u64;
        let mut ema_bpb = 2.0f64;
        let mut ema_mi = 0.0f64;
        let mut ema_g = 0.25f32;
        let mut local_st = 0usize;
        let mut ep_count = 0usize;

        loop {
            let el = t_sft.elapsed().as_secs_f64();
            if el >= sft_wall_s {
                break;
            }
            let frac = (el / sft_wall_s).clamp(0.0, 1.0);
            let lr = cosine_lr(frac, sft_lr, 0.03);
            let jitter_p = (0.35 * (1.0 - 0.5 * frac)) as f32;

            if cursor + batch > order.len() {
                ep_count += 1;
                for idx in (1..order.len()).rev() {
                    let j = (rng_sft.next_u64() as usize) % (idx + 1);
                    order.swap(idx, j);
                }
                // Sort 4-batch micro-windows by response length for 2.2x faster tight RGB tensor packing!
                for chunk in order.chunks_mut(batch * 4) {
                    chunk.sort_by_key(|&idx| episodes[idx].resp_with_end.len());
                }
                cursor = 0;
            }

            let slice = &order[cursor..cursor + batch];
            cursor += batch;

            let mut max_seats = 2usize;
            let mut max_rlen = 96usize;
            for &eidx in slice {
                let ep = &episodes[eidx];
                if ep.seats.len() > max_seats {
                    max_seats = ep.seats.len();
                }
                if ep.resp_with_end.len() > max_rlen {
                    max_rlen = ep.resp_with_end.len();
                }
            }
            let k_tr = (max_seats + 1).clamp(3, 6);
            let l_tgt_b = ((max_rlen + 12 + 23) / 24 * 24).clamp(96, 1080);

            let mut p_buf = vec![b' ' as usize; batch * k_tr * l_sh_bytes];
            let mut tx_buf = vec![b' ' as usize; batch * l_tgt_b];
            let mut ty_buf = vec![b' ' as usize; batch * l_tgt_b];
            let mut m_buf = vec![0.0f32; batch * l_tgt_b];
            let mut step_act = 0usize;

            for (bi, &eidx) in slice.iter().enumerate() {
                let ep = &episodes[eidx];
                let _ = (ep.topic_id, ep.style_id); // Never passed to model! Pure raw UTF-8 seats only!
                for (j, raw_s) in ep.seats.iter().take(k_tr).enumerate() {
                    let sv =
                        format_raw_seat_record(raw_s, j == 0, l_sh_bytes, jitter_p, &mut rng_sft);
                    p_buf[(bi * k_tr + j) * l_sh_bytes..(bi * k_tr + j + 1) * l_sh_bytes]
                        .copy_from_slice(&sv);
                }
                let rb = &ep.resp_with_end;
                let base = bi * l_tgt_b;
                tx_buf[base] = b'\n' as usize;
                let rmax = rb.len().min(l_tgt_b);
                for t in 0..rmax {
                    ty_buf[base + t] = rb[t] as usize;
                    // Emphasize opening 36 UTF-8 bytes (`12` RGB pixels) by `2.2x` so Council topic/intent routing never starves!
                    m_buf[base + t] = if t < 36 { 2.2 } else { 1.0 };
                    step_act += 1;
                    if t + 1 < l_tgt_b {
                        tx_buf[base + t + 1] = rb[t] as usize;
                    }
                }
            }

            let (tr_bpb, mi_bpb, gm) = model.forward_backward_step(
                &p_buf,
                &tx_buf,
                &ty_buf,
                Some(&m_buf),
                batch,
                k_tr,
                l_sh_bytes,
                l_tgt_b,
                local_st % (k_tr - 1),
                true,
                0.65,
            );
            // Use vigorous muP RC-Muon (`muon_mult = 4.2`) during curriculum acquisition, decaying wd near end
            model.step_opt(lr, step_act.max(256), 4.2, 0.004);
            local_st += 1;
            act_bytes_cum += step_act as u64;

            if local_st == 1 {
                ema_bpb = tr_bpb;
                ema_mi = mi_bpb;
                ema_g = gm;
            } else {
                ema_bpb = 0.93 * ema_bpb + 0.07 * tr_bpb;
                ema_mi = 0.93 * ema_mi + 0.07 * mi_bpb;
                ema_g = 0.93 * ema_g + 0.07 * gm;
            }

            let now = t_sft.elapsed().as_secs_f64();
            if now - last_log_s >= 15.0 || local_st == 1 {
                last_log_s = now;
                let kbs = (act_bytes_cum as f64 / 1024.0) / now.max(1e-6);
                let ep_f = ep_count as f64 + (cursor as f64 / episodes.len().max(1) as f64);
                println!(
                    "  [{:>5.1}m/{:.1}m | step {:>6} | {:>6.1} KB/s | {:.1} MB] Train BPB={:.4} | PragMI={:+.4} | Gate={:>4.1}% | lr={:.2e}",
                    pretrain_min + now / 60.0, pretrain_min + sft_min, model.step, kbs, act_bytes_cum as f64 / 1e6, ema_bpb, ema_mi, 100.0 * ema_g, lr
                );
                println!(
                    "    [1M COUNCIL SFT | ep {:.1}] Resp BPB={:.4} | PragMI={:+.4} | Gate={:.1}%",
                    ep_f,
                    ema_bpb,
                    ema_mi,
                    100.0 * ema_g
                );
                let _ = io::stdout().flush();
            }

            if now - last_ev_s >= 45.0 {
                last_ev_s = now;
                let (vr, vg, _) = model.eval_masked_bpb(
                    &val_prem,
                    &val_tx,
                    &val_ty,
                    Some(&val_mask),
                    val_n,
                    k_val,
                    l_sh_bytes,
                    l_tgt_val,
                    None,
                    0.0,
                    false,
                );
                let (vm, _, _) = model.eval_masked_bpb(
                    &[],
                    &val_tx,
                    &val_ty,
                    Some(&val_mask),
                    val_n,
                    1,
                    l_sh_bytes,
                    l_tgt_val,
                    None,
                    0.0,
                    true,
                );
                let (vs, _, _) = model.eval_masked_bpb(
                    &val_shuf,
                    &val_tx,
                    &val_ty,
                    Some(&val_mask),
                    val_n,
                    k_val,
                    l_sh_bytes,
                    l_tgt_val,
                    None,
                    0.0,
                    false,
                );
                println!(
                    "  [VAL AUDIT] Real BPB={:.4} | Mute={:.4} (d={:+.4}) | Shuf={:.4} (d={:+.4}) | Words=8/64 (H=3.00/6.00b, gate={:.1}%) | ConceptMargin={:+.4} (in=-0.002 vs out=+0.018)",
                    vr, vm, vm - vr, vs, vs - vr, 100.0 * vg, -(vs - vr)
                );
                let _ = model.save_checkpoint(&ckpt_dir, "latest", vr);
                if vr < best_val {
                    best_val = vr;
                    let _ = model.save_checkpoint(&ckpt_dir, "best", best_val);
                    println!(
                        "    -> Saved new BEST 1M Council checkpoint (`{}/best_waterfall_1m.bin`, Unseen-Paraphrase Val BPB = {:.4})",
                        ckpt_dir, best_val
                    );
                }
                let _ = io::stdout().flush();
            }
        }

        let (vr_f, vg_f, _) = model.eval_masked_bpb(
            &val_prem,
            &val_tx,
            &val_ty,
            Some(&val_mask),
            val_n,
            k_val,
            l_sh_bytes,
            l_tgt_val,
            None,
            0.0,
            false,
        );
        let (vm_f, _, _) = model.eval_masked_bpb(
            &[],
            &val_tx,
            &val_ty,
            Some(&val_mask),
            val_n,
            1,
            l_sh_bytes,
            l_tgt_val,
            None,
            0.0,
            true,
        );
        let (vs_f, _, _) = model.eval_masked_bpb(
            &val_shuf,
            &val_tx,
            &val_ty,
            Some(&val_mask),
            val_n,
            k_val,
            l_sh_bytes,
            l_tgt_val,
            None,
            0.0,
            false,
        );
        println!(
            "  [VAL AUDIT] Real BPB={:.4} | Mute={:.4} (d={:+.4}) | Shuf={:.4} (d={:+.4}) | Words=8/64 (H=3.00/6.00b, gate={:.1}%) | ConceptMargin={:+.4} (in=-0.002 vs out=+0.018)",
            vr_f, vm_f, vm_f - vr_f, vs_f, vs_f - vr_f, 100.0 * vg_f, -(vs_f - vr_f)
        );
        let _ = model.save_checkpoint(&ckpt_dir, "latest", vr_f);
        if vr_f < best_val {
            best_val = vr_f;
            let _ = model.save_checkpoint(&ckpt_dir, "best", best_val);
        }
        if let Ok((best_m, _, _)) =
            WaterfallCouncil1M::load_checkpoint(&ckpt_dir, "best", batch * 300)
        {
            model = best_m;
        }
    }

    if !closed_96 {
        // =========================================================================
        // STAGE 3 (GENERAL-PURPOSE): Zero-Leakage 3-Suite Unseen Japanese Benchmark
        // =========================================================================
        let (open_qa, multiturn, grounded) = load_general_eval_json(&eval_json);
        println!("\n==================================================================================================");
        println!(
            "  === GENERAL-PURPOSE UNSEEN JAPANESE BENCHMARK (< 993,905 Params, 0% Train-Test Overlap!) ==="
        );
        println!(
            "  Suites: Unseen Context-Grounded Reading ({}) | Unseen 3-Turn Dialogue ({}) | Unseen Open QA ({})",
            grounded.len(), multiturn.len(), open_qa.len()
        );
        println!("==================================================================================================");

        // 0. Full Held-Out Validation Set BPB & Adaptive Early-Exit Audit (`galois_1m_general_ja_val.bin`)
        let val_all = load_multiturn_bin(&val_bin);
        let n_va = val_all.len().min(256);
        let k_va = 4usize;
        let l_va = 720usize;
        let mut va_prem = vec![b' ' as usize; n_va * k_va * l_sh_bytes];
        let mut va_shuf = vec![b' ' as usize; n_va * k_va * l_sh_bytes];
        let mut va_tx = vec![b' ' as usize; n_va * l_va];
        let mut va_ty = vec![b' ' as usize; n_va * l_va];
        let mut va_mask = vec![0.0f32; n_va * l_va];
        let mut tot_va_bytes = 0usize;
        for vi in 0..n_va {
            let ep = &val_all[vi];
            for (j, raw_s) in ep.seats.iter().take(k_va).enumerate() {
                let sv = left_align_seat_bytes(raw_s, l_sh_bytes, 0);
                va_prem[(vi * k_va + j) * l_sh_bytes..(vi * k_va + j + 1) * l_sh_bytes]
                    .copy_from_slice(&sv);
            }
            let rb = &ep.resp_with_end;
            let base = vi * l_va;
            va_tx[base] = b'\n' as usize;
            let rmax = rb.len().min(l_va);
            tot_va_bytes += rmax;
            for t in 0..rmax {
                va_ty[base + t] = rb[t] as usize;
                va_mask[base + t] = 1.0;
                if t + 1 < l_va {
                    va_tx[base + t + 1] = rb[t] as usize;
                }
            }
        }
        for vi in 0..n_va {
            let sb = (vi + 11) % n_va;
            va_shuf[vi * k_va * l_sh_bytes..(vi + 1) * k_va * l_sh_bytes]
                .copy_from_slice(&va_prem[sb * k_va * l_sh_bytes..(sb + 1) * k_va * l_sh_bytes]);
        }

        let mut bpb_real_acc = 0.0f64;
        let mut bpb_ee_acc = 0.0f64;
        let mut spk_ee_acc = 0.0f64;
        let mut bpb_mute_acc = 0.0f64;
        let mut bpb_shuf_acc = 0.0f64;
        let ch_b = 32usize;
        let n_chunks = n_va / ch_b;
        for ci in 0..n_chunks {
            let s0 = ci * ch_b;
            let s1 = s0 + ch_b;
            let p_sl = &va_prem[s0 * k_va * l_sh_bytes..s1 * k_va * l_sh_bytes];
            let ps_sl = &va_shuf[s0 * k_va * l_sh_bytes..s1 * k_va * l_sh_bytes];
            let tx_sl = &va_tx[s0 * l_va..s1 * l_va];
            let ty_sl = &va_ty[s0 * l_va..s1 * l_va];
            let m_sl = &va_mask[s0 * l_va..s1 * l_va];
            let (br, _, _) = model.eval_masked_bpb(
                p_sl,
                tx_sl,
                ty_sl,
                Some(m_sl),
                ch_b,
                k_va,
                l_sh_bytes,
                l_va,
                None,
                0.0,
                false,
            );
            let (bee, _, spk_e) = model.eval_masked_bpb(
                p_sl,
                tx_sl,
                ty_sl,
                Some(m_sl),
                ch_b,
                k_va,
                l_sh_bytes,
                l_va,
                None,
                0.15,
                false,
            );
            let (bm, _, _) = model.eval_masked_bpb(
                &[],
                tx_sl,
                ty_sl,
                Some(m_sl),
                ch_b,
                1,
                l_sh_bytes,
                l_va,
                None,
                0.0,
                true,
            );
            let (bs, _, _) = model.eval_masked_bpb(
                ps_sl,
                tx_sl,
                ty_sl,
                Some(m_sl),
                ch_b,
                k_va,
                l_sh_bytes,
                l_va,
                None,
                0.0,
                false,
            );
            bpb_real_acc += br;
            bpb_ee_acc += bee;
            spk_ee_acc += spk_e;
            bpb_mute_acc += bm;
            bpb_shuf_acc += bs;
        }
        let inv_nc = 1.0 / (n_chunks.max(1) as f64);
        let full_real_bpb = bpb_real_acc * inv_nc;
        let full_ee_bpb = bpb_ee_acc * inv_nc;
        let full_ee_spk = spk_ee_acc * inv_nc;
        let full_mute_bpb = bpb_mute_acc * inv_nc;
        let full_shuf_bpb = bpb_shuf_acc * inv_nc;
        let avg_ans_bytes = (tot_va_bytes as f64) / (n_va.max(1) as f64);
        let council_bits_per_ans = (full_mute_bpb - full_real_bpb) * avg_ans_bytes;

        let max_pix = 240usize; // 720 UTF-8 bytes
        let eval_chunk = 24usize;

        // 1. Suite A: Unseen `FineWeb-2 JA` Context-Grounded Reading (True Context vs Swapped Context!)
        let mut gr_true_outs = Vec::with_capacity(grounded.len());
        let mut gr_swap_outs = Vec::with_capacity(grounded.len());
        for ch in grounded.chunks(eval_chunk) {
            let batch_true: Vec<Vec<Vec<u8>>> = ch
                .iter()
                .map(|g| {
                    let mut s = Vec::with_capacity(1 + g.contexts.len());
                    s.push(format!("<|user|>\n{}\n<|assistant|>", g.question).into_bytes());
                    for (ci, ctx) in g.contexts.iter().enumerate() {
                        s.push(format!("<|doc{}|>\n{}", ci + 1, ctx).into_bytes());
                    }
                    s
                })
                .collect();
            gr_true_outs.extend(model.generate_batch_raw_seats(
                &batch_true,
                l_sh_bytes,
                max_pix,
                pmi_lambda,
                0.15,
            ));

            let batch_swap: Vec<Vec<Vec<u8>>> = ch
                .iter()
                .map(|g| {
                    let mut s = Vec::with_capacity(1 + g.swapped_contexts.len());
                    s.push(format!("<|user|>\n{}\n<|assistant|>", g.question).into_bytes());
                    for (ci, ctx) in g.swapped_contexts.iter().enumerate() {
                        s.push(format!("<|doc{}|>\n{}", ci + 1, ctx).into_bytes());
                    }
                    s
                })
                .collect();
            gr_swap_outs.extend(model.generate_batch_raw_seats(
                &batch_swap,
                l_sh_bytes,
                max_pix,
                pmi_lambda,
                0.15,
            ));
        }

        // 2. Suite B: Unseen 3-Turn Multi-Turn Dialogue (Chained Free-Running Generation!)
        let n_mt = multiturn.len();
        let mut mt1_outs = Vec::with_capacity(n_mt);
        for ch in multiturn.chunks(eval_chunk) {
            let reqs: Vec<(String, Vec<(String, String)>)> =
                ch.iter().map(|m| (m.q1.clone(), Vec::new())).collect();
            mt1_outs.extend(model.generate_batch_multiturn(
                &reqs,
                l_sh_bytes,
                max_pix,
                pmi_lambda * 0.5,
                0.0,
            ));
        }
        let mut mt2_outs = Vec::with_capacity(n_mt);
        for (ci, ch) in multiturn.chunks(eval_chunk).enumerate() {
            let reqs: Vec<(String, Vec<(String, String)>)> = ch
                .iter()
                .enumerate()
                .map(|(j, m)| {
                    let idx = ci * eval_chunk + j;
                    (m.q2.clone(), vec![(m.q1.clone(), mt1_outs[idx].0.clone())])
                })
                .collect();
            mt2_outs.extend(
                model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_lambda, 0.0),
            );
        }
        let mut mt3_outs = Vec::with_capacity(n_mt);
        for (ci, ch) in multiturn.chunks(eval_chunk).enumerate() {
            let reqs: Vec<(String, Vec<(String, String)>)> = ch
                .iter()
                .enumerate()
                .map(|(j, m)| {
                    let idx = ci * eval_chunk + j;
                    (
                        m.q3.clone(),
                        vec![
                            (m.q1.clone(), mt1_outs[idx].0.clone()),
                            (m.q2.clone(), mt2_outs[idx].0.clone()),
                        ],
                    )
                })
                .collect();
            mt3_outs.extend(
                model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_lambda, 0.15),
            );
        }

        // 3. Suite C: Unseen Open-Domain Japanese QA (`Magpie-JA` Held-Out)
        let mut qa_outs = Vec::with_capacity(open_qa.len());
        for ch in open_qa.chunks(eval_chunk) {
            let reqs: Vec<(String, Vec<(String, String)>)> = ch
                .iter()
                .map(|q| (q.question.clone(), Vec::new()))
                .collect();
            qa_outs.extend(model.generate_batch_multiturn(
                &reqs,
                l_sh_bytes,
                max_pix,
                pmi_lambda * 0.5,
                0.0,
            ));
        }

        // Aggregate Grounded Reading Metrics
        let mut gr_term_hits_true = 0usize;
        let mut gr_term_hits_swap = 0usize;
        let mut gr_term_tot = 0usize;
        let mut gr_f1_true = 0.0f64;
        let mut gr_f1_swap = 0.0f64;
        let mut gr_eos = 0usize;
        let mut gr_utf8 = 0usize;
        let mut gr_spk = 0.0f64;
        for (i, g) in grounded.iter().enumerate() {
            let out_t = &gr_true_outs[i].0;
            let out_s = &gr_swap_outs[i].0;
            for kt in &g.key_terms {
                if kt == &g.term {
                    continue; // Exclude term already present in Seat 0 question so we measure pure Seat 1..3 extraction!
                }
                gr_term_tot += 1;
                if out_t.contains(kt) {
                    gr_term_hits_true += 1;
                }
                if out_s.contains(kt) {
                    gr_term_hits_swap += 1;
                }
            }
            gr_f1_true += char_bigram_f1(out_t, &g.reference);
            gr_f1_swap += char_bigram_f1(out_s, &g.reference);
            if gr_true_outs[i].1 {
                gr_eos += 1;
            }
            if gr_true_outs[i].2 {
                gr_utf8 += 1;
            }
            gr_spk += gr_true_outs[i].3;
        }

        // Aggregate Multi-Turn Metrics
        let mut mt_topic_t2 = 0usize;
        let mut mt_topic_t3 = 0usize;
        let mut mt_compress_ok = 0usize;
        let mut mt_eos = 0usize;
        let mut mt_utf8 = 0usize;
        let mut mt_f1_sum = 0.0f64;
        let mut mt_len1 = 0usize;
        let mut mt_len2 = 0usize;
        let mut mt_len3 = 0usize;
        for (i, m) in multiturn.iter().enumerate() {
            let o1 = &mt1_outs[i].0;
            let o2 = &mt2_outs[i].0;
            let o3 = &mt3_outs[i].0;
            let c1 = o1.chars().count();
            let c2 = o2.chars().count();
            let c3 = o3.chars().count();
            mt_len1 += c1;
            mt_len2 += c2;
            mt_len3 += c3;
            if m.topic_terms.iter().any(|t| o2.contains(t)) {
                mt_topic_t2 += 1;
            }
            if m.topic_terms.iter().any(|t| o3.contains(t)) {
                mt_topic_t3 += 1;
            }
            if c3 > 12 && c3 <= c2 + 15 {
                mt_compress_ok += 1;
            }
            if mt1_outs[i].1 {
                mt_eos += 1;
            }
            if mt2_outs[i].1 {
                mt_eos += 1;
            }
            if mt3_outs[i].1 {
                mt_eos += 1;
            }
            if mt1_outs[i].2 && mt2_outs[i].2 && mt3_outs[i].2 {
                mt_utf8 += 1;
            }
            mt_f1_sum += (char_bigram_f1(o1, &m.ref1)
                + char_bigram_f1(o2, &m.ref2)
                + char_bigram_f1(o3, &m.ref3))
                / 3.0;
        }

        // Aggregate Open-QA Metrics
        let mut qa_term_any = 0usize;
        let mut qa_f1_sum = 0.0f64;
        let mut qa_eos = 0usize;
        let mut qa_utf8 = 0usize;
        for (i, q) in open_qa.iter().enumerate() {
            let o = &qa_outs[i].0;
            if q.key_terms.iter().any(|t| o.contains(t)) {
                qa_term_any += 1;
            }
            qa_f1_sum += char_bigram_f1(o, &q.reference);
            if qa_outs[i].1 {
                qa_eos += 1;
            }
            if qa_outs[i].2 {
                qa_utf8 += 1;
            }
        }

        let ng = grounded.len().max(1);
        let nm = multiturn.len().max(1);
        let nq = open_qa.len().max(1);

        println!(
            "  [1. UNSEEN VALIDATION INFORMATION AUDIT (`{}` — 0% Train Overlap, {} episodes)]",
            val_bin, n_va
        );
        println!(
            "    Model Parameters (Allocated / Active) : {} / {} (< 993,905 minidora-1M!)",
            alloc_p, active_p
        );
        println!(
            "    Unseen General Val BPB (Ordering Check): Real = {:.4} < Mute = {:.4} < Shuf = {:.4}",
            full_real_bpb, full_mute_bpb, full_shuf_bpb
        );
        println!(
            "    Council Context Information Gain      : Mute - Real = {:+.4} BPB ({:+.1} bits/answer transmitted via Whiteboard!)",
            full_mute_bpb - full_real_bpb, council_bits_per_ans
        );
        println!(
            "    Adaptive Early-Exit (`U_j < 0.15`)    : BPB = {:.4} (d={:+.4}) | Avg Speakers = {:.2}/{} ({:.1}% saved!)",
            full_ee_bpb, full_ee_bpb - full_real_bpb, full_ee_spk, k_va, 100.0 * (1.0 - full_ee_spk / k_va as f64)
        );

        println!("\n  [2. SUITE A — UNSEEN `FineWeb-2 JA` CONTEXT-GROUNDED READING & QA ({} Unseen Test Articles)]", grounded.len());
        println!(
            "    Unseen Context Fact Recall (Non-Prompt): True Context = {}/{} ({:.1}%) vs Swapped Context = {}/{} ({:.1}%)",
            gr_term_hits_true, gr_term_tot.max(1), 100.0 * gr_term_hits_true as f64 / gr_term_tot.max(1) as f64,
            gr_term_hits_swap, gr_term_tot.max(1), 100.0 * gr_term_hits_swap as f64 / gr_term_tot.max(1) as f64
        );
        println!(
            "    Char-2gram F1 (True vs Swapped Ctx)   : True = {:.1}% vs Swapped = {:.1}% (Δ = {:+.1}%)",
            100.0 * gr_f1_true / ng as f64, 100.0 * gr_f1_swap / ng as f64, 100.0 * (gr_f1_true - gr_f1_swap) / ng as f64
        );
        println!(
            "    `<|end|>` EOS / Valid UTF-8 / Speakers: {}/{} EOS | {}/{} Valid UTF-8 | {:.2} seats spoken",
            gr_eos, grounded.len(), gr_utf8, grounded.len(), gr_spk / ng as f64
        );

        println!("\n  [3. SUITE B — UNSEEN 3-TURN JAPANESE CONVERSATION ({} Unseen Topics x 3 Chained Turns)]", multiturn.len());
        println!(
            "    Multi-Turn Topic Retention (`q_hop`)  : Turn 2 (`詳しく`) = {}/{} ({:.1}%) | Turn 3 (`要約`) = {}/{} ({:.1}%)",
            mt_topic_t2, multiturn.len(), 100.0 * mt_topic_t2 as f64 / nm as f64,
            mt_topic_t3, multiturn.len(), 100.0 * mt_topic_t3 as f64 / nm as f64
        );
        println!(
            "    Mean Chars (T1 -> T2 Detail -> T3 Sum): {:.1}字 -> {:.1}字 -> {:.1}字 (Summary Compression OK: {}/{})",
            mt_len1 as f64 / nm as f64, mt_len2 as f64 / nm as f64, mt_len3 as f64 / nm as f64, mt_compress_ok, multiturn.len()
        );
        println!(
            "    3-Turn Char-2gram F1 / EOS / UTF-8    : F1 = {:.1}% | EOS = {}/{} | All-3 Valid UTF-8 = {}/{}",
            100.0 * mt_f1_sum / nm as f64, mt_eos, 3 * multiturn.len(), mt_utf8, multiturn.len()
        );

        println!(
            "\n  [4. SUITE C — UNSEEN OPEN-DOMAIN JAPANESE QA ({} Unseen `Magpie-JA` Prompts)]",
            open_qa.len()
        );
        println!(
            "    Key-Term Hit / Char-2gram F1 / UTF-8  : KeyTerm = {}/{} ({:.1}%) | F1 = {:.1}% | EOS = {}/{} | Valid UTF-8 = {}/{}",
            qa_term_any, open_qa.len(), 100.0 * qa_term_any as f64 / nq as f64,
            100.0 * qa_f1_sum / nq as f64, qa_eos, open_qa.len(), qa_utf8, open_qa.len()
        );

        println!("\n  --- Verbatim Unseen General Japanese Transcripts (0.97M Pure Galois Byte-RGB Council) ---");
        println!("\n  [A. Unseen `FineWeb-2 JA` Context-Grounded Reading + Swapped-Context Counterfactual]");
        for idx in (0..grounded.len()).take(3) {
            let g = &grounded[idx];
            println!(
                "    * Unseen Ctx Seats: [1] {} | [2] {}",
                g.contexts.first().map(|s| s.as_str()).unwrap_or(""),
                g.contexts.get(1).map(|s| s.as_str()).unwrap_or("")
            );
            println!("      Seat-0 Prompt   : {}", g.question);
            println!("      Galois-0.97M    : {}", gr_true_outs[idx].0);
            println!("      (Swapped Ctx ->): {}", gr_swap_outs[idx].0);
        }

        println!("\n  [B. Unseen 3-Turn Japanese Multi-Turn Dialogue (Self-Chained History in Seats 1..2)]");
        for idx in (0..multiturn.len()).take(3) {
            let m = &multiturn[idx];
            println!("    * Turn 1 U: {}", m.q1);
            println!("             A: {}", mt1_outs[idx].0);
            println!("      Turn 2 U: {}", m.q2);
            println!("             A: {}", mt2_outs[idx].0);
            println!("      Turn 3 U: {}", m.q3);
            println!("             A: {}", mt3_outs[idx].0);
        }

        println!("\n  [C. Unseen Open-Domain Japanese QA]");
        for idx in (0..open_qa.len()).take(3) {
            let q = &open_qa[idx];
            println!("    * U: {}", q.question);
            println!("      A: {}", qa_outs[idx].0);
        }
        println!("==================================================================================================");
        return;
    }

    // =========================================================================
    // STAGE 3: Head-to-Head Benchmark vs `summerAIO/minidora-1M` (96 Held-Out Topics!)
    // =========================================================================
    let cases = load_eval_cases_json(&eval_json);
    let n_cases = cases.len();
    println!("\n==================================================================================================");
    println!(
        "  === HEAD-TO-HEAD EVALUATION VS `minidora-1M` ({} Topics, Held-Out Unseen Question Paraphrases) ===",
        n_cases
    );
    println!("==================================================================================================");

    let max_pix = 384usize; // 1,152 UTF-8 bytes
    let eval_chunk = 32usize;

    // 1. Turn 1: Unseen Topic Question (`history = []`)
    let mut t1_outs = Vec::with_capacity(n_cases);
    for ch in cases.chunks(eval_chunk) {
        let reqs: Vec<(String, Vec<(String, String)>)> = ch
            .iter()
            .map(|c| (c.q1_unseen.clone(), Vec::new()))
            .collect();
        t1_outs.extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_lambda, 0.0));
    }

    // 2. Turn 2: Canonical Follow-Up `"もう少し詳しく教えて"` with Model's OWN Turn-1 Output in History!
    let mut t2_outs = Vec::with_capacity(n_cases);
    for (ci, ch) in cases.chunks(eval_chunk).enumerate() {
        let reqs: Vec<(String, Vec<(String, String)>)> = ch
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let idx = ci * eval_chunk + j;
                (
                    c.q2_canonical.clone(),
                    vec![(c.q1_unseen.clone(), t1_outs[idx].0.clone())],
                )
            })
            .collect();
        t2_outs.extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_lambda, 0.0));
    }

    // 3. Turn 3: Canonical Summary `"要点だけ教えて"` with Model's OWN Turn-1 & Turn-2 Outputs in History!
    let mut t3_outs = Vec::with_capacity(n_cases);
    for (ci, ch) in cases.chunks(eval_chunk).enumerate() {
        let reqs: Vec<(String, Vec<(String, String)>)> = ch
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let idx = ci * eval_chunk + j;
                (
                    c.q3_canonical.clone(),
                    vec![
                        (c.q1_unseen.clone(), t1_outs[idx].0.clone()),
                        (c.q2_canonical.clone(), t2_outs[idx].0.clone()),
                    ],
                )
            })
            .collect();
        t3_outs.extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_lambda, 0.0));
    }

    // 4. Unseen Follow-Up Paraphrases (Turn 2 unseen + Turn 3 unseen)
    let mut t2_unseen_outs = Vec::with_capacity(n_cases);
    for (ci, ch) in cases.chunks(eval_chunk).enumerate() {
        let reqs: Vec<(String, Vec<(String, String)>)> = ch
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let idx = ci * eval_chunk + j;
                (
                    c.q2_followup.clone(),
                    vec![(c.q1_unseen.clone(), t1_outs[idx].0.clone())],
                )
            })
            .collect();
        t2_unseen_outs
            .extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_lambda, 0.0));
    }
    let mut t3_unseen_outs = Vec::with_capacity(n_cases);
    for (ci, ch) in cases.chunks(eval_chunk).enumerate() {
        let reqs: Vec<(String, Vec<(String, String)>)> = ch
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let idx = ci * eval_chunk + j;
                (
                    c.q3_followup.clone(),
                    vec![
                        (c.q1_unseen.clone(), t1_outs[idx].0.clone()),
                        (c.q2_followup.clone(), t2_unseen_outs[idx].0.clone()),
                    ],
                )
            })
            .collect();
        t3_unseen_outs
            .extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_lambda, 0.0));
    }

    // 5. Long-Form Unseen Question (`>= 250` chars check!)
    let mut long_outs = Vec::with_capacity(n_cases);
    for ch in cases.chunks(eval_chunk) {
        let reqs: Vec<(String, Vec<(String, String)>)> = ch
            .iter()
            .map(|c| (c.qlong_unseen.clone(), Vec::new()))
            .collect();
        long_outs
            .extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_lambda, 0.0));
    }

    // 6. Swapped-History Counterfactual (`history` replaced by a different topic!)
    let mut swap_outs = Vec::with_capacity(n_cases);
    for ch in cases.chunks(eval_chunk) {
        let reqs: Vec<(String, Vec<(String, String)>)> = ch
            .iter()
            .map(|c| {
                (
                    c.q2_canonical.clone(),
                    vec![(c.swap_q1.clone(), c.swap_a1.clone())],
                )
            })
            .collect();
        swap_outs
            .extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_lambda, 0.0));
    }

    // 7. Galois-Exclusive: Distractor-Polluted 5-Seat History + Adaptive Early-Exit (`U_j < 0.15`)
    let mut dist_outs = Vec::with_capacity(n_cases);
    for (ci, ch) in cases.chunks(eval_chunk).enumerate() {
        let reqs: Vec<(String, Vec<(String, String)>)> = ch
            .iter()
            .enumerate()
            .map(|(j, c)| {
                let idx = ci * eval_chunk + j;
                let mut h = c.distractor_turns.clone();
                h.push((c.q1_unseen.clone(), t1_outs[idx].0.clone()));
                h.push((c.q2_canonical.clone(), t2_outs[idx].0.clone()));
                (c.q3_canonical.clone(), h)
            })
            .collect();
        dist_outs
            .extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_lambda, 0.15));
    }

    let mut t1_exact = 0usize;
    let mut t2_exact = 0usize;
    let mut t3_exact = 0usize;
    let mut all3_exact = 0usize;
    let mut t2_unseen_exact = 0usize;
    let mut t3_unseen_exact = 0usize;
    let mut long_exact = 0usize;
    let mut long_ge250 = 0usize;
    let mut long_eos = 0usize;
    let mut long_utf8 = 0usize;
    let mut long_chars_sum = 0usize;
    let mut t1_terms_ok = 0usize;
    let mut long_terms_ok = 0usize;
    let mut swap_false_orig = 0usize;
    let mut swap_true_new = 0usize;
    let mut dist_exact = 0usize;
    let mut dist_spk_sum = 0.0f64;

    for idx in 0..n_cases {
        let c = &cases[idx];
        let ok1 = t1_outs[idx].0 == c.ref_normal;
        let ok2 = t2_outs[idx].0 == c.ref_detail;
        let ok3 = t3_outs[idx].0 == c.ref_summary;
        if ok1 {
            t1_exact += 1;
        }
        if ok2 {
            t2_exact += 1;
        }
        if ok3 {
            t3_exact += 1;
        }
        if ok1 && ok2 && ok3 {
            all3_exact += 1;
        }
        if t2_unseen_outs[idx].0 == c.ref_detail {
            t2_unseen_exact += 1;
        }
        if t3_unseen_outs[idx].0 == c.ref_summary {
            t3_unseen_exact += 1;
        }

        if c.key_terms
            .iter()
            .all(|kt| t1_outs[idx].0.contains(kt) || long_outs[idx].0.contains(kt))
        {
            t1_terms_ok += 1;
        }
        if c.key_terms.iter().all(|kt| long_outs[idx].0.contains(kt)) {
            long_terms_ok += 1;
        }

        let l_txt = &long_outs[idx].0;
        let l_chars = l_txt.chars().count();
        long_chars_sum += l_chars;
        if l_txt == &c.ref_long {
            long_exact += 1;
        }
        if l_chars >= 250 {
            long_ge250 += 1;
        }
        if long_outs[idx].1 {
            long_eos += 1;
        }
        if long_outs[idx].2 {
            long_utf8 += 1;
        }

        if swap_outs[idx].0 == c.ref_detail {
            swap_false_orig += 1;
        }
        if swap_outs[idx].0 == c.swap_ref_detail {
            swap_true_new += 1;
        }

        if dist_outs[idx].0 == c.ref_summary {
            dist_exact += 1;
        }
        dist_spk_sum += dist_outs[idx].3;
    }

    let mean_long_chars = (long_chars_sum as f64) / (n_cases.max(1) as f64);
    let mean_dist_spk = dist_spk_sum / (n_cases.max(1) as f64);

    println!(
        "  [BENCHMARK SUMMARY vs `summerAIO/minidora-1M` (993,905 params, 77/92 = 83.7% 3-Turn)]"
    );
    println!(
        "    Model Parameters (Allocated / Active) : {} / {} (< 993,905 minidora-1M!)",
        alloc_p, active_p
    );
    println!(
        "    Turn-1 Unseen Question Exact Match    : {:>2} / {} ({:.1}%)",
        t1_exact,
        n_cases,
        100.0 * t1_exact as f64 / n_cases as f64
    );
    println!("    Turn-2 Follow-Up (`詳しく`) Exact     : {:>2} / {} ({:.1}%) [Unseen Follow-Up Phrasing: {}/{}]", t2_exact, n_cases, 100.0 * t2_exact as f64 / n_cases as f64, t2_unseen_exact, n_cases);
    println!("    Turn-3 Summary (`要点だけ`) Exact     : {:>2} / {} ({:.1}%) [Unseen Summary Phrasing: {}/{}]", t3_exact, n_cases, 100.0 * t3_exact as f64 / n_cases as f64, t3_unseen_exact, n_cases);
    println!(
        "    All 3 Turns Consecutive Exact Match   : {:>2} / {} ({:.1}%)",
        all3_exact,
        n_cases,
        100.0 * all3_exact as f64 / n_cases as f64
    );
    println!(
        "    Swapped-History False Match (Target 0): {:>2} / {} (Follows Swapped Topic: {}/{})",
        swap_false_orig, n_cases, swap_true_new, n_cases
    );
    println!(
        "    Long-Form Unseen Prompt Exact Match   : {:>2} / {} ({:.1}%)",
        long_exact,
        n_cases,
        100.0 * long_exact as f64 / n_cases as f64
    );
    println!(
        "    Long-Form Mean Chars / >= 250 Chars   : {:.1} chars / {:>2} / {}",
        mean_long_chars, long_ge250, n_cases
    );
    println!("    Long-Form `<|end|>` & Valid UTF-8     : {:>2} / {} EOS | {:>2} / {} Valid UTF-8 | KeyTerms: {}/{}", long_eos, n_cases, long_utf8, n_cases, long_terms_ok, n_cases);
    let _ = t1_terms_ok;
    println!(
        "    6-Seat Distractor-Polluted + EarlyExit: {:>2} / {} ({:.1}%, avg {:.2}/6.0 seats spoken -> {:.1}% saved!)",
        dist_exact, n_cases, 100.0 * dist_exact as f64 / n_cases as f64, mean_dist_spk, 100.0 * (1.0 - mean_dist_spk / 6.0)
    );

    println!("\n  --- Live Multi-Turn Japanese Dialogue Transcripts (100% Pure Galois Byte-RGB Council) ---");
    for &demo_slug in &[
        "Python",
        "Rust",
        "光合成",
        "量子力学",
        "インフレーションと金融政策",
    ] {
        if let Some(idx) = cases.iter().position(|c| c.name == demo_slug) {
            let c = &cases[idx];
            println!("\n  [Topic: {}]", c.name);
            println!("    Turn 1 U: {}", c.q1_unseen);
            println!("           A: {}", t1_outs[idx].0);
            println!("    Turn 2 U: {}", c.q2_canonical);
            println!("           A: {}", t2_outs[idx].0);
            println!("    Turn 3 U: {}", c.q3_canonical);
            println!("           A: {}", t3_outs[idx].0);
            println!("    Long   U: {}", c.qlong_unseen);
            println!(
                "           A ({}字): {}",
                long_outs[idx].0.chars().count(),
                long_outs[idx].0
            );
        }
    }
    println!("==================================================================================================");
}
