#[allow(unused_imports)]
use super::*;

pub(crate) fn train_and_eval_one_scale(
    spec: WfMesScaleSpec,
    pretrain_min: f64,
    sft_min: f64,
    batch: usize,
    eval_only: bool,
    kb: &LocalWaterfallKb,
) -> ScaleEvalReport {
    backend::set_tf32(true);
    let l_sh_bytes = 192usize;
    let ckpt_dir = format!("checkpoints_waterfall_mes_moe/{}", spec.name);
    let train_bin = "data/flagship/galois_1m_general_ja_train.bin";
    let val_bin = "data/flagship/galois_1m_general_ja_val.bin";
    let eval_json = "data/flagship/galois_1m_general_ja_eval.json";

    let t_total = Instant::now();
    let mut model = if eval_only {
        WaterfallMesMoe::load_checkpoint(&ckpt_dir, "best", batch * 300)
            .expect("Failed to load GALWFMES checkpoint")
            .0
    } else {
        WaterfallMesMoe::new(spec, batch * 288, 20261216)
    };

    let active_p = model.total_params_active();
    let alloc_p = model.total_params_allocated();
    println!("\n==================================================================================================");
    println!(
        "  [WATERFALL × MES-MoE SCALE `{}`] Active = {} params ({:.2} KiB FP32) | d={}, L={}, d_kv={}, d_tpr={}, ffn={}",
        spec.name,
        active_p,
        (active_p * 4) as f64 / 1024.0,
        spec.d_model,
        spec.n_layers,
        spec.d_kv,
        spec.d_tpr,
        spec.ffn_d
    );
    println!("==================================================================================================");
    let _ = io::stdout().flush();

    if !eval_only {
        // Stage 1: FineWeb-2 JA Byte-RGB Foundation
        if pretrain_min > 0.02 {
            let ja_path = if Path::new("data/flagship/fineweb2_ja_train.utf8").exists() {
                "data/flagship/fineweb2_ja_train.utf8"
            } else {
                "data/flagship/ja_train.utf8"
            };
            let mut ja_disk = DiskStreamSource::open(ja_path);
            let ja_mem = if ja_disk.is_none() {
                load_ja_fallback()
            } else {
                Vec::new()
            };
            let _ = load_ja_val_fallback;

            let k_pre = 4usize;
            let l_ctx_pre = k_pre * l_sh_bytes;
            let l_tgt_pre = 288usize;
            let full_pre = l_ctx_pre + l_tgt_pre;
            model.ref_step_bytes = batch * l_tgt_pre;

            let mut rng_tr = Rng::new(20261218);
            let mut wx = vec![0usize; full_pre];
            let mut wy = vec![0usize; full_pre];
            let mut p_buf = vec![0usize; batch * k_pre * l_sh_bytes];
            let mut tx_buf = vec![0usize; batch * l_tgt_pre];
            let mut ty_buf = vec![0usize; batch * l_tgt_pre];

            let t0 = Instant::now();
            let wall_s = pretrain_min * 60.0;
            let mut last_log = -100.0f64;
            let mut ema_bpb = 4.0f64;
            let mut st_pre = 0usize;

            loop {
                let el = t0.elapsed().as_secs_f64();
                if el >= wall_s {
                    break;
                }
                let lr = cosine_lr(el / wall_s, spec.pre_lr, 0.20);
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
                let (bpb, _, _) = model.forward_backward_step(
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
                    true,
                );
                model.step_opt(lr, batch * l_tgt_pre, 4.8, 0.012);
                st_pre += 1;
                ema_bpb = if st_pre == 1 {
                    bpb
                } else {
                    0.92 * ema_bpb + 0.08 * bpb
                };
                let now = t0.elapsed().as_secs_f64();
                if now - last_log >= 20.0 || st_pre == 1 {
                    last_log = now;
                    let g4 = model.mean_expert_gates();
                    println!(
                        "  [{} Stage-1 {:>4.1}m/{:.1}m | step {:>5}] Train BPB={:.4} | MES-MoE=[KV {:.0}/{:.0}% TPR {:.0}/{:.0}%]",
                        spec.name,
                        now / 60.0,
                        pretrain_min,
                        model.step,
                        ema_bpb,
                        100.0 * g4[0],
                        100.0 * g4[1],
                        100.0 * g4[2],
                        100.0 * g4[3]
                    );
                    let _ = io::stdout().flush();
                }
            }
        }

        // Stage 2: Zero-Leakage 62,265-Episode General Japanese Multi-Turn & Grounded SFT
        let episodes = load_multiturn_bin(train_bin);
        let val_eps = load_multiturn_bin(val_bin);
        let val_n = 64usize;
        let k_val = 4usize;
        let l_tgt_val = 720usize;
        let mut val_prem = vec![b' ' as usize; val_n * k_val * l_sh_bytes];
        let mut val_tx = vec![b' ' as usize; val_n * l_tgt_val];
        let mut val_ty = vec![b' ' as usize; val_n * l_tgt_val];
        let mut val_mask = vec![0.0f32; val_n * l_tgt_val];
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

        model.tau_data_cum = 0.0;
        model.ref_step_bytes = batch * 300;

        let mut rng_sft = Rng::new(20261224);
        let mut order: Vec<usize> = (0..episodes.len()).collect();
        for idx in (1..order.len()).rev() {
            let j = (rng_sft.next_u64() as usize) % (idx + 1);
            order.swap(idx, j);
        }
        for chunk in order.chunks_mut(batch * 4) {
            chunk.sort_by_key(|&idx| episodes[idx].resp_with_end.len());
        }

        let mut cursor = 0usize;
        let mut best_val = f64::INFINITY;
        let t_sft = Instant::now();
        let sft_wall_s = sft_min * 60.0;
        let mut last_log_s = -100.0f64;
        let mut last_ev_s = -100.0f64;
        let mut ema_bpb = 2.0f64;
        let mut ema_mi = 0.0f64;
        let mut local_st = 0usize;

        loop {
            let el = t_sft.elapsed().as_secs_f64();
            if el >= sft_wall_s {
                break;
            }
            let frac = (el / sft_wall_s).clamp(0.0, 1.0);
            let lr = cosine_lr(frac, spec.sft_lr, 0.04);
            let jitter_p = (0.35 * (1.0 - 0.5 * frac)) as f32;

            if cursor + batch > order.len() {
                for idx in (1..order.len()).rev() {
                    let j = (rng_sft.next_u64() as usize) % (idx + 1);
                    order.swap(idx, j);
                }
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
                max_seats = max_seats.max(ep.seats.len());
                max_rlen = max_rlen.max(ep.resp_with_end.len());
            }
            let k_tr = (max_seats + 1).clamp(3, 6);
            let l_tgt_b = ((max_rlen + 12 + 23) / 24 * 24).clamp(96, 960);

            let mut p_buf = vec![b' ' as usize; batch * k_tr * l_sh_bytes];
            let mut tx_buf = vec![b' ' as usize; batch * l_tgt_b];
            let mut ty_buf = vec![b' ' as usize; batch * l_tgt_b];
            let mut m_buf = vec![0.0f32; batch * l_tgt_b];
            let mut step_act = 0usize;

            for (bi, &eidx) in slice.iter().enumerate() {
                let ep = &episodes[eidx];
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
                    m_buf[base + t] = if t < 36 { 2.2 } else { 1.0 };
                    step_act += 1;
                    if t + 1 < l_tgt_b {
                        tx_buf[base + t + 1] = rb[t] as usize;
                    }
                }
            }

            let (tr_bpb, mi_bpb, _) = model.forward_backward_step(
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
                true,
            );
            model.step_opt(lr, step_act.max(256), 4.2, 0.004);
            local_st += 1;
            ema_bpb = if local_st == 1 {
                tr_bpb
            } else {
                0.93 * ema_bpb + 0.07 * tr_bpb
            };
            ema_mi = if local_st == 1 {
                mi_bpb
            } else {
                0.93 * ema_mi + 0.07 * mi_bpb
            };

            let now = t_sft.elapsed().as_secs_f64();
            if now - last_log_s >= 20.0 || local_st == 1 {
                last_log_s = now;
                let g4 = model.mean_expert_gates();
                println!(
                    "  [{} Stage-2 {:>4.1}m/{:.1}m | step {:>5}] Resp BPB={:.4} | PragMI={:+.4} | MES-MoE=[KV {:.0}/{:.0}% TPR {:.0}/{:.0}%]",
                    spec.name,
                    now / 60.0,
                    sft_min,
                    model.step,
                    ema_bpb,
                    ema_mi,
                    100.0 * g4[0],
                    100.0 * g4[1],
                    100.0 * g4[2],
                    100.0 * g4[3]
                );
                let _ = io::stdout().flush();
            }
            if now - last_ev_s >= 45.0 {
                last_ev_s = now;
                let (vr, _, _) = model.eval_masked_bpb(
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
                let _ = model.save_checkpoint(&ckpt_dir, "latest", vr);
                if vr < best_val {
                    best_val = vr;
                    let _ = model.save_checkpoint(&ckpt_dir, "best", best_val);
                }
            }
        }

        let (vr_f, _, _) = model.eval_masked_bpb(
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
        let _ = model.save_checkpoint(&ckpt_dir, "latest", vr_f);
        if vr_f < best_val {
            let _ = model.save_checkpoint(&ckpt_dir, "best", vr_f);
        }
        let saved_steps = model.step;
        if let Ok((mut best_m, _, _)) =
            WaterfallMesMoe::load_checkpoint(&ckpt_dir, "best", batch * 300)
        {
            best_m.step = best_m.step.max(saved_steps);
            model = best_m;
        }
    }

    let train_minutes = t_total.elapsed().as_secs_f64() / 60.0;

    // 1. Full 256-Episode Unseen Val BPB Audit
    let val_all = load_multiturn_bin(val_bin);
    let n_va = val_all.len().min(256);
    let k_va = 4usize;
    let l_va = 720usize;
    let mut va_prem = vec![b' ' as usize; n_va * k_va * l_sh_bytes];
    let mut va_shuf = vec![b' ' as usize; n_va * k_va * l_sh_bytes];
    let mut va_tx = vec![b' ' as usize; n_va * l_va];
    let mut va_ty = vec![b' ' as usize; n_va * l_va];
    let mut va_mask = vec![0.0f32; n_va * l_va];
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

    let mut bpb_real = 0.0f64;
    let mut bpb_ee = 0.0f64;
    let mut spk_ee = 0.0f64;
    let mut bpb_mute = 0.0f64;
    let mut bpb_shuf = 0.0f64;
    let ch_b = 32usize;
    let n_chunks = n_va / ch_b;
    for ci in 0..n_chunks {
        let (s0, s1) = (ci * ch_b, (ci + 1) * ch_b);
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
        bpb_real += br / (n_chunks as f64);
        bpb_ee += bee / (n_chunks as f64);
        spk_ee += spk_e / (n_chunks as f64);
        bpb_mute += bm / (n_chunks as f64);
        bpb_shuf += bs / (n_chunks as f64);
    }
    let router_gates = model.mean_expert_gates();

    // 2. 144-Case Unseen 3-Suite Benchmark
    let (open_qa, multiturn, grounded) = load_general_eval_json(eval_json);
    let eval_chunk = 24usize;
    let max_pix = 96usize;
    let pmi_eval = 0.10f32;

    let mut gr_true_outs = Vec::with_capacity(grounded.len());
    let mut gr_swap_outs = Vec::with_capacity(grounded.len());
    for ch in grounded.chunks(eval_chunk) {
        let mut seats_true = Vec::with_capacity(ch.len());
        let mut seats_swap = Vec::with_capacity(ch.len());
        for g in ch {
            let mut st = vec![format!("<|user|>\n{}\n<|assistant|>", g.question).into_bytes()];
            for (ci, ctx) in g.contexts.iter().enumerate() {
                st.push(format!("<|doc{}|>\n{}", ci + 1, ctx).into_bytes());
            }
            seats_true.push(st);
            let mut ss = vec![format!("<|user|>\n{}\n<|assistant|>", g.question).into_bytes()];
            for (ci, ctx) in g.swapped_contexts.iter().enumerate() {
                ss.push(format!("<|doc{}|>\n{}", ci + 1, ctx).into_bytes());
            }
            seats_swap.push(ss);
        }
        gr_true_outs.extend(model.generate_batch_raw_seats(
            &seats_true,
            l_sh_bytes,
            max_pix,
            pmi_eval,
            0.0,
        ));
        gr_swap_outs.extend(model.generate_batch_raw_seats(
            &seats_swap,
            l_sh_bytes,
            max_pix,
            pmi_eval,
            0.0,
        ));
    }

    let mut mt1_outs = Vec::with_capacity(multiturn.len());
    for ch in multiturn.chunks(eval_chunk) {
        let reqs: Vec<(String, Vec<(String, String)>)> =
            ch.iter().map(|m| (m.q1.clone(), Vec::new())).collect();
        mt1_outs.extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, 0.0, 0.0));
    }
    let mut mt2_outs = Vec::with_capacity(multiturn.len());
    for (ci, ch) in multiturn.chunks(eval_chunk).enumerate() {
        let reqs: Vec<(String, Vec<(String, String)>)> = ch
            .iter()
            .enumerate()
            .map(|(j, m)| {
                let idx = ci * eval_chunk + j;
                (m.q2.clone(), vec![(m.q1.clone(), mt1_outs[idx].0.clone())])
            })
            .collect();
        mt2_outs.extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_eval, 0.0));
    }
    let mut mt3_outs = Vec::with_capacity(multiturn.len());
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
        mt3_outs.extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, pmi_eval, 0.15));
    }

    let mut qa_outs = Vec::with_capacity(open_qa.len());
    for ch in open_qa.chunks(eval_chunk) {
        let reqs: Vec<(String, Vec<(String, String)>)> = ch
            .iter()
            .map(|q| (q.question.clone(), Vec::new()))
            .collect();
        qa_outs.extend(model.generate_batch_multiturn(&reqs, l_sh_bytes, max_pix, 0.0, 0.0));
    }

    let (mut gr_hits_t, mut gr_hits_s, mut gr_tot, mut gr_f1) = (0usize, 0usize, 0usize, 0.0f64);
    for (i, g) in grounded.iter().enumerate() {
        for kt in &g.key_terms {
            if kt == &g.term {
                continue;
            }
            gr_tot += 1;
            if gr_true_outs[i].0.contains(kt) {
                gr_hits_t += 1;
            }
            if gr_swap_outs[i].0.contains(kt) {
                gr_hits_s += 1;
            }
        }
        gr_f1 += char_bigram_f1(&gr_true_outs[i].0, &g.reference);
    }

    let (mut mt_t2, mut mt_t3, mut mt_comp) = (0usize, 0usize, 0usize);
    for (i, m) in multiturn.iter().enumerate() {
        let o2 = &mt2_outs[i].0;
        let o3 = &mt3_outs[i].0;
        if m.topic_terms.iter().any(|t| o2.contains(t)) {
            mt_t2 += 1;
        }
        if m.topic_terms.iter().any(|t| o3.contains(t)) {
            mt_t3 += 1;
        }
        if o3.chars().count() < o2.chars().count() && o3.chars().count() >= 10 {
            mt_comp += 1;
        }
    }

    let mut qa_hits = 0usize;
    for (i, q) in open_qa.iter().enumerate() {
        if q.key_terms.iter().any(|t| qa_outs[i].0.contains(t)) {
            qa_hits += 1;
        }
    }

    // 3. Live Conversation Viability Probe (`B=1` Single vs `B=8` Waterfall Swarm)
    let (conv_b1, conv_b8, conv_tot, samples_b1, samples_b8) =
        evaluate_conversation_viability(&model, kb, 0.06);

    let suite_a_copy_pct = 100.0 * (gr_hits_t as f64) / (gr_tot.max(1) as f64);
    let suite_a_swap_pct = 100.0 * (gr_hits_s as f64) / (gr_tot.max(1) as f64);
    let suite_a_f1_pct = 100.0 * gr_f1 / (grounded.len().max(1) as f64);
    let suite_b_t2_pct = 100.0 * (mt_t2 as f64) / (multiturn.len().max(1) as f64);
    let suite_b_t3_pct = 100.0 * (mt_t3 as f64) / (multiturn.len().max(1) as f64);
    let suite_b_compress_pct = 100.0 * (mt_comp as f64) / (multiturn.len().max(1) as f64);
    let suite_c_hit_pct = 100.0 * (qa_hits as f64) / (open_qa.len().max(1) as f64);

    println!(
        "\n  [RESULT `{}` ({} params)] Val BPB: Real={:.4} | EE={:.4} ({:.2}/4 spk) | Shuf={:.4} | Mute={:.4} (dMute={:+.4})",
        spec.name, active_p, bpb_real, bpb_ee, spk_ee, bpb_shuf, bpb_mute, bpb_mute - bpb_real
    );
    println!(
        "    3-Suite Unseen: SuiteA Copy={:.1}% (vs {:.1}% swap, F1={:.1}%) | SuiteB T2={:.1}% T3={:.1}% Comp={:.1}% | SuiteC QA={:.1}%",
        suite_a_copy_pct, suite_a_swap_pct, suite_a_f1_pct, suite_b_t2_pct, suite_b_t3_pct, suite_b_compress_pct, suite_c_hit_pct
    );
    println!(
        "    Conversation Viability: B=1 Single = {}/{} ({:.0}%) | B=8 Swarm = {}/{} ({:.0}%)",
        conv_b1,
        conv_tot,
        100.0 * conv_b1 as f64 / conv_tot as f64,
        conv_b8,
        conv_tot,
        100.0 * conv_b8 as f64 / conv_tot as f64
    );
    for idx in 0..samples_b8.len() {
        let (ref lbl, ref s1, ok1) = samples_b1[idx];
        let (_, ref s8, ok8) = samples_b8[idx];
        println!(
            "      * {:<18} | B=1 [{}] {}\n        {:<18} | B=8 [{}] {}",
            lbl,
            if ok1 { "OK" } else { "NG" },
            s1,
            "",
            if ok8 { "OK" } else { "NG" },
            s8
        );
    }
    let _ = io::stdout().flush();

    ScaleEvalReport {
        scale_name: spec.name.to_string(),
        d_model: spec.d_model,
        n_layers: spec.n_layers,
        active_params: active_p,
        allocated_params: alloc_p,
        steps_trained: model.step,
        train_minutes,
        val_real_bpb: bpb_real,
        val_ee_bpb: bpb_ee,
        val_ee_spk: spk_ee,
        val_shuf_bpb: bpb_shuf,
        val_mute_bpb: bpb_mute,
        router_gates,
        suite_a_copy_pct,
        suite_a_swap_pct,
        suite_a_f1_pct,
        suite_b_t2_pct,
        suite_b_t3_pct,
        suite_b_compress_pct,
        suite_c_hit_pct,
        conv_pass_b1: conv_b1,
        conv_pass_b8: conv_b8,
        conv_total: conv_tot,
        samples_b1,
        samples_b8,
    }
}

pub(crate) fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            ch if (ch as u32) < 0x20 => {}
            ch => out.push(ch),
        }
    }
    out
}

pub(crate) fn save_reports_json(path: &str, reports: &[ScaleEvalReport]) {
    if let Some(parent) = Path::new(path).parent() {
        let _ = fs::create_dir_all(parent);
    }
    let mut j = String::from("{\n  \"architecture\": \"Waterfall-Council x 4-Expert MES-MoE (NoPE MES-KV x2 + Pure DTPR-H x2) + ByteCopySpeller\",\n  \"scales\": [\n");
    for (ri, r) in reports.iter().enumerate() {
        j.push_str("    {\n");
        j.push_str(&format!("      \"scale\": \"{}\",\n", r.scale_name));
        j.push_str(&format!("      \"d_model\": {},\n", r.d_model));
        j.push_str(&format!("      \"n_layers\": {},\n", r.n_layers));
        j.push_str(&format!(
            "      \"active_parameters\": {},\n",
            r.active_params
        ));
        j.push_str(&format!(
            "      \"allocated_parameters\": {},\n",
            r.allocated_params
        ));
        j.push_str(&format!("      \"steps_trained\": {},\n", r.steps_trained));
        j.push_str(&format!(
            "      \"train_minutes\": {:.2},\n",
            r.train_minutes
        ));
        j.push_str(&format!("      \"val_real_bpb\": {:.4},\n", r.val_real_bpb));
        j.push_str(&format!(
            "      \"val_early_exit_bpb\": {:.4},\n",
            r.val_ee_bpb
        ));
        j.push_str(&format!(
            "      \"val_early_exit_speakers\": {:.2},\n",
            r.val_ee_spk
        ));
        j.push_str(&format!("      \"val_shuf_bpb\": {:.4},\n", r.val_shuf_bpb));
        j.push_str(&format!("      \"val_mute_bpb\": {:.4},\n", r.val_mute_bpb));
        j.push_str(&format!(
            "      \"router_gates\": [{:.4}, {:.4}, {:.4}, {:.4}],\n",
            r.router_gates[0], r.router_gates[1], r.router_gates[2], r.router_gates[3]
        ));
        j.push_str(&format!(
            "      \"suite_a_copy_pct\": {:.2},\n",
            r.suite_a_copy_pct
        ));
        j.push_str(&format!(
            "      \"suite_a_swap_pct\": {:.2},\n",
            r.suite_a_swap_pct
        ));
        j.push_str(&format!(
            "      \"suite_a_f1_pct\": {:.2},\n",
            r.suite_a_f1_pct
        ));
        j.push_str(&format!(
            "      \"suite_b_turn2_pct\": {:.2},\n",
            r.suite_b_t2_pct
        ));
        j.push_str(&format!(
            "      \"suite_b_turn3_pct\": {:.2},\n",
            r.suite_b_t3_pct
        ));
        j.push_str(&format!(
            "      \"suite_b_compress_pct\": {:.2},\n",
            r.suite_b_compress_pct
        ));
        j.push_str(&format!(
            "      \"suite_c_qa_hit_pct\": {:.2},\n",
            r.suite_c_hit_pct
        ));
        j.push_str(&format!("      \"conv_viable_b1\": {},\n", r.conv_pass_b1));
        j.push_str(&format!("      \"conv_viable_b8\": {},\n", r.conv_pass_b8));
        j.push_str(&format!("      \"conv_total\": {},\n", r.conv_total));
        j.push_str("      \"samples\": [\n");
        for si in 0..r.samples_b8.len() {
            let (ref lbl, ref s1, ok1) = r.samples_b1[si];
            let (_, ref s8, ok8) = r.samples_b8[si];
            j.push_str(&format!(
                "        {{\"label\": \"{}\", \"b1_ok\": {}, \"b1\": \"{}\", \"b8_ok\": {}, \"b8\": \"{}\"}}{}\n",
                json_escape(lbl),
                ok1,
                json_escape(s1),
                ok8,
                json_escape(s8),
                if si + 1 < r.samples_b8.len() { "," } else { "" }
            ));
        }
        j.push_str("      ]\n");
        j.push_str(if ri + 1 < reports.len() {
            "    },\n"
        } else {
            "    }\n"
        });
    }
    j.push_str("  ]\n}\n");
    let _ = fs::write(path, j);
}

pub fn run_cli(args: &[String]) {
    if args
        .iter()
        .any(|a| a == "--gates" || a == "gates" || a == "verify")
    {
        run_gates_wf_mes();
        return;
    }
    if args.iter().any(|a| a == "--think-01m" || a == "think-01m") {
        run_think_01m_60s_ablation();
        return;
    }

    let mut pretrain_min = 0.8f64;
    let mut sft_min = 2.6f64;
    let mut batch = 24usize;
    let mut eval_only = false;
    let mut sweep = true;
    let mut single_scale: Option<String> = None;
    let mut out_json = String::from("experiments/waterfall_mes_moe_scaling.json");

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--pretrain-min" if i + 1 < args.len() => {
                pretrain_min = args[i + 1].parse().unwrap_or(pretrain_min);
                i += 1;
            }
            "--sft-min" if i + 1 < args.len() => {
                sft_min = args[i + 1].parse().unwrap_or(sft_min);
                i += 1;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(batch);
                i += 1;
            }
            "--scale" if i + 1 < args.len() => {
                single_scale = Some(args[i + 1].clone());
                sweep = false;
                i += 1;
            }
            "--sweep" => {
                sweep = true;
            }
            "--eval-only" => {
                eval_only = true;
            }
            "--out" if i + 1 < args.len() => {
                out_json = args[i + 1].clone();
                i += 1;
            }
            _ => {}
        }
        i += 1;
    }

    let kb = LocalWaterfallKb::load_default();
    let specs: Vec<WfMesScaleSpec> = if sweep {
        SCALING_LADDER.to_vec()
    } else {
        vec![find_scale_spec(single_scale.as_deref().unwrap_or("1m"))]
    };

    let mut reports = Vec::with_capacity(specs.len());
    for sp in specs {
        let rep = train_and_eval_one_scale(sp, pretrain_min, sft_min, batch, eval_only, &kb);
        reports.push(rep);
        // Flush intermediate JSON after EVERY completed scale so partial results are immediately durable!
        save_reports_json(&out_json, &reports);
    }

    println!("\n==========================================================================================================");
    println!("  [WATERFALL × MES-MoE DOWNWARD SCALING SUMMARY]");
    println!("==========================================================================================================");
    println!(
        "  {: <6} | {:>9} | {:>8} | {:>8} | {:>8} | {:>7} | {:>8} | {:>8} | {:>9} | {:>9}",
        "Scale",
        "Params",
        "Real BPB",
        "EE BPB",
        "dMute",
        "Copy%",
        "3TurnT2",
        "OpenQA",
        "Conv B=1",
        "Conv B=8"
    );
    for r in &reports {
        println!(
            "  {: <6} | {:>9} | {:>8.4} | {:>8.4} | {:>+8.4} | {:>6.1}% | {:>7.1}% | {:>7.1}% | {:>4}/{:<4} | {:>4}/{:<4}",
            r.scale_name,
            r.active_params,
            r.val_real_bpb,
            r.val_ee_bpb,
            r.val_mute_bpb - r.val_real_bpb,
            r.suite_a_copy_pct,
            r.suite_b_t2_pct,
            r.suite_c_hit_pct,
            r.conv_pass_b1,
            r.conv_total,
            r.conv_pass_b8,
            r.conv_total
        );
    }
    println!("  Saved full scaling report -> `{}`", out_json);
}
