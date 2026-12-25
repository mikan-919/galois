#[allow(unused_imports)]
use super::*;

#[allow(dead_code)]
pub(crate) struct Think01mRunSummary {
    pub(crate) tag: &'static str,
    pub(crate) active_params: usize,
    pub(crate) pretrain_sec: f64,
    pub(crate) sft_sec: f64,
    pub(crate) dpo_sec: f64,
    pub(crate) total_wall_sec: f64,
    pub(crate) steps_pre: usize,
    pub(crate) steps_sft: usize,
    pub(crate) steps_dpo: usize,
    pub(crate) val_real_bpb: f64,
    pub(crate) val_mute_bpb: f64,
    pub(crate) dpo_pref_acc_pct: f64,
    pub(crate) think_valid_pct_b1: f64,
    pub(crate) think_valid_pct_b8: f64,
    pub(crate) showdown_doc_hits_b1: usize,
    pub(crate) showdown_doc_hits_b8: usize,
    pub(crate) showdown_doc_total: usize,
    pub(crate) showdown_mt_hits_b8: usize,
    pub(crate) showdown_mt_total: usize,
    pub(crate) suite_a_copy_pct: f64,
    pub(crate) suite_a_swap_pct: f64,
    pub(crate) showdown_samples: Vec<(String, String, String, String)>, // (q, think_b8, ans_b8, ans_b1)
}

pub(crate) fn run_single_01m_60s_config(
    tag: &'static str,
    pre_sec: f64,
    sft_sec: f64,
    dpo_sec: f64,
    save_ckpt: bool,
    ja_path: &str,
    sft_episodes: &[crate::galois_waterfall_1m::MultiTurnEpisode],
    val_episodes: &[crate::galois_waterfall_1m::MultiTurnEpisode],
    dpo_pairs: &[DpoThinkPair],
) -> Think01mRunSummary {
    backend::set_tf32(true);
    let spec = SPEC_100K_THINK;
    let batch = 24usize;
    let l_sh_bytes = 192usize;
    let mut model = WaterfallMesMoe::new(spec, batch * 240, 20261216);
    let active_p = model.total_params_active();
    assert!(
        active_p < 100_000,
        "Expected strictly < 100,000 active params (0.1M), got {}",
        active_p
    );

    println!("\n==================================================================================================");
    println!(
        "  [0.1M THINKING+DPO 60s RUN `{}`] Active = {} params ({:.2} KiB FP32) | Budget = {:.0}s Pre + {:.0}s SFT + {:.0}s DPO = {:.0}s",
        tag, active_p, (active_p * 4) as f64 / 1024.0, pre_sec, sft_sec, dpo_sec, pre_sec + sft_sec + dpo_sec
    );
    println!("==================================================================================================");
    let _ = io::stdout().flush();

    backend::sync();
    let t_wall_all = Instant::now();
    let mut steps_pre = 0usize;
    let mut steps_sft = 0usize;
    let mut steps_dpo = 0usize;

    // 1. Stage 1: Byte-RGB + Waterfall-Span Pretrain (`pre_sec`)
    if pre_sec > 0.5 {
        let mut ja_disk = DiskStreamSource::open(ja_path);
        let k_pre = 4usize;
        let l_ctx_pre = k_pre * l_sh_bytes;
        let l_tgt_pre = 240usize;
        let full_pre = l_ctx_pre + l_tgt_pre;
        model.ref_step_bytes = batch * l_tgt_pre;
        let mut rng_tr = Rng::new(20261218);
        let mut wx = vec![0usize; full_pre];
        let mut wy = vec![0usize; full_pre];
        let mut p_buf = vec![0usize; batch * k_pre * l_sh_bytes];
        let mut tx_buf = vec![0usize; batch * l_tgt_pre];
        let mut ty_buf = vec![0usize; batch * l_tgt_pre];

        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < pre_sec {
            let frac = (t0.elapsed().as_secs_f64() / pre_sec).clamp(0.0, 1.0);
            let lr = cosine_lr(frac, spec.pre_lr * 1.15, 0.20);
            for bi in 0..batch {
                if let Some(ref mut d) = ja_disk {
                    d.sample_utf8_window(full_pre + 1, &mut rng_tr, &mut wx, &mut wy);
                }
                tx_buf[bi * l_tgt_pre..(bi + 1) * l_tgt_pre].copy_from_slice(&wx[l_ctx_pre..]);
                ty_buf[bi * l_tgt_pre..(bi + 1) * l_tgt_pre].copy_from_slice(&wy[l_ctx_pre..]);
                for j in 0..k_pre {
                    let sh0 = l_ctx_pre - (j + 1) * l_sh_bytes;
                    p_buf[(bi * k_pre + j) * l_sh_bytes..(bi * k_pre + j + 1) * l_sh_bytes]
                        .copy_from_slice(&wx[sh0..sh0 + l_sh_bytes]);
                }
            }
            let _ = model.forward_backward_step(
                &p_buf,
                &tx_buf,
                &ty_buf,
                None,
                batch,
                k_pre,
                l_sh_bytes,
                l_tgt_pre,
                steps_pre % (k_pre - 1),
                false,
                0.0,
                true,
            );
            model.step_opt(lr, batch * l_tgt_pre, 3.2, 0.01);
            steps_pre += 1;
        }
        backend::sync();
        println!(
            "  [Stage 1 Pretrain Done] {:.2}s | {} steps",
            t0.elapsed().as_secs_f64(),
            steps_pre
        );
    }

    // 2. Stage 2: Micro-Thinking (`<|think|>...<|/think|>`) SFT (`sft_sec`)
    if sft_sec > 0.5 {
        model.reset_opt_state();
        model.ref_step_bytes = batch * 180;
        let mut rng_sft = Rng::new(20261224);
        let mut order: Vec<usize> = (0..sft_episodes.len()).collect();
        for idx in (1..order.len()).rev() {
            order.swap(idx, (rng_sft.next_u64() as usize) % (idx + 1));
        }
        let mut cursor = 0usize;
        let t_sft = Instant::now();
        while t_sft.elapsed().as_secs_f64() < sft_sec {
            let frac = (t_sft.elapsed().as_secs_f64() / sft_sec).clamp(0.0, 1.0);
            let lr = cosine_lr(frac, spec.sft_lr * 1.15, 0.08);
            if cursor + batch > order.len() {
                for idx in (1..order.len()).rev() {
                    order.swap(idx, (rng_sft.next_u64() as usize) % (idx + 1));
                }
                cursor = 0;
            }
            let slice = &order[cursor..cursor + batch];
            cursor += batch;

            let mut max_seats = 2usize;
            let mut max_rlen = 72usize;
            for &eidx in slice {
                max_seats = max_seats.max(sft_episodes[eidx].seats.len());
                max_rlen = max_rlen.max(sft_episodes[eidx].resp_with_end.len());
            }
            let k_tr = (max_seats + 1).clamp(3, 5);
            let l_tgt_b = ((max_rlen + 9 + 23) / 24 * 24).clamp(96, 240);

            let mut p_buf = vec![b' ' as usize; batch * k_tr * l_sh_bytes];
            let mut tx_buf = vec![b' ' as usize; batch * l_tgt_b];
            let mut ty_buf = vec![b' ' as usize; batch * l_tgt_b];
            let mut m_buf = vec![0.0f32; batch * l_tgt_b];
            let mut step_act = 0usize;

            for (bi, &eidx) in slice.iter().enumerate() {
                let ep = &sft_episodes[eidx];
                for (j, raw_s) in ep.seats.iter().take(k_tr).enumerate() {
                    let sv = format_raw_seat_record(raw_s, j == 0, l_sh_bytes, 0.25, &mut rng_sft);
                    p_buf[(bi * k_tr + j) * l_sh_bytes..(bi * k_tr + j + 1) * l_sh_bytes]
                        .copy_from_slice(&sv);
                }
                let rb = &ep.resp_with_end;
                let close_end = twoway_contains(rb, b"<|/think|>")
                    .map(|p| p + 10)
                    .unwrap_or(24);
                let base = bi * l_tgt_b;
                tx_buf[base] = b'\n' as usize;
                let rmax = rb.len().min(l_tgt_b);
                for t in 0..rmax {
                    ty_buf[base + t] = rb[t] as usize;
                    // Emphasize `<|think|>...<|/think|>` structure + post-think sentence opening!
                    m_buf[base + t] = if t < close_end {
                        2.1
                    } else if t < close_end + 30 {
                        2.3
                    } else {
                        1.0
                    };
                    step_act += 1;
                    if t + 1 < l_tgt_b {
                        tx_buf[base + t + 1] = rb[t] as usize;
                    }
                }
            }

            let _ = model.forward_backward_step(
                &p_buf,
                &tx_buf,
                &ty_buf,
                Some(&m_buf),
                batch,
                k_tr,
                l_sh_bytes,
                l_tgt_b,
                steps_sft % (k_tr - 1),
                true,
                0.60,
                true,
            );
            model.step_opt(lr, step_act, 3.0, 0.01);
            steps_sft += 1;
        }
        backend::sync();
        println!(
            "  [Stage 2 Thinking-SFT Done] {:.2}s | {} steps",
            t_sft.elapsed().as_secs_f64(),
            steps_sft
        );
    }

    // 3. Stage 3: Frozen-Reference LCP-Masked DPO + RPO (`dpo_sec`, hard-capped so total <= 60.0s!)
    let mut dpo_ema_acc = 50.0f64;
    if dpo_sec > 0.5 && !dpo_pairs.is_empty() {
        let ref_model = model.clone_weights_only();
        let b_pair = 8usize;
        let k_dpo = 4usize;
        let l_tgt_dpo = 240usize;
        model.reset_opt_state();
        model.ref_step_bytes = 2 * b_pair * 150;

        let mut rng_dpo = Rng::new(20261230);
        let mut order: Vec<usize> = (0..dpo_pairs.len()).collect();
        for idx in (1..order.len()).rev() {
            order.swap(idx, (rng_dpo.next_u64() as usize) % (idx + 1));
        }
        let mut cursor = 0usize;
        let hard_cap_sec = (pre_sec + sft_sec + dpo_sec) - 0.04;
        let t_dpo = Instant::now();
        while t_dpo.elapsed().as_secs_f64() < dpo_sec
            && t_wall_all.elapsed().as_secs_f64() < hard_cap_sec
        {
            let frac = (t_dpo.elapsed().as_secs_f64() / dpo_sec).clamp(0.0, 1.0);
            let lr = cosine_lr(frac, 8.5e-5, 0.12);
            if cursor + b_pair > order.len() {
                for idx in (1..order.len()).rev() {
                    order.swap(idx, (rng_dpo.next_u64() as usize) % (idx + 1));
                }
                cursor = 0;
            }
            let batch_refs: Vec<&DpoThinkPair> = order[cursor..cursor + b_pair]
                .iter()
                .map(|&idx| &dpo_pairs[idx])
                .collect();
            cursor += b_pair;
            let (prem_2b, tx_2b, ty_2b, suf_2b, full_2b, act_b) =
                pack_dpo_think_batch(&batch_refs, k_dpo, l_sh_bytes, l_tgt_dpo);
            let ref_nlls = ref_model.forward_dpo_seq_nlls_2b(
                &prem_2b,
                &tx_2b,
                &ty_2b,
                &suf_2b,
                2 * b_pair,
                k_dpo,
                l_sh_bytes,
                l_tgt_dpo,
            );
            let (_, mean_marg, win_rate) = model.forward_backward_dpo_2b(
                &prem_2b, &tx_2b, &ty_2b, &suf_2b, &full_2b, &ref_nlls, b_pair, k_dpo, l_sh_bytes,
                l_tgt_dpo, 2.0, 0.90, true,
            );
            // Scale step size smoothly down when batch margin is already saturated (`> 1.4`) to prevent Muon over-rotation!
            let sat_scale = if mean_marg > 1.4 { 0.25 } else { 1.0 };
            model.step_opt(lr * sat_scale, act_b, 0.5, 0.002);
            dpo_ema_acc = if steps_dpo == 0 {
                100.0 * win_rate
            } else {
                0.85 * dpo_ema_acc + 0.15 * (100.0 * win_rate)
            };
            steps_dpo += 1;
        }
        backend::sync();
        println!(
            "  [Stage 3 DPO Done] {:.2}s | {} steps | DPO PrefAcc EMA={:.1}%",
            t_dpo.elapsed().as_secs_f64(),
            steps_dpo,
            dpo_ema_acc
        );
    }

    backend::sync();
    let total_wall_sec = t_wall_all.elapsed().as_secs_f64();
    println!(
        "  [TOTAL TRAINING WALL-CLOCK `{}`] {:.2}s (Pre={}st, SFT={}st, DPO={}st)",
        tag, total_wall_sec, steps_pre, steps_sft, steps_dpo
    );

    // Held-out Val BPB
    let n_val = val_episodes.len().min(128);
    let k_val = 5usize;
    let l_tgt_val = 240usize;
    let mut val_prem = vec![b' ' as usize; n_val * k_val * l_sh_bytes];
    let mut val_tx = vec![b' ' as usize; n_val * l_tgt_val];
    let mut val_ty = vec![b' ' as usize; n_val * l_tgt_val];
    let mut val_mask = vec![0.0f32; n_val * l_tgt_val];
    for (vi, vep) in val_episodes.iter().take(n_val).enumerate() {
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
    let mut bpb_real = 0.0f64;
    let mut bpb_mute = 0.0f64;
    let nb = (n_val / 32).max(1);
    for bi in 0..nb {
        let b0 = bi * 32;
        let bc = (n_val - b0).min(32);
        bpb_real += model
            .eval_masked_bpb(
                &val_prem[b0 * k_val * l_sh_bytes..(b0 + bc) * k_val * l_sh_bytes],
                &val_tx[b0 * l_tgt_val..(b0 + bc) * l_tgt_val],
                &val_ty[b0 * l_tgt_val..(b0 + bc) * l_tgt_val],
                Some(&val_mask[b0 * l_tgt_val..(b0 + bc) * l_tgt_val]),
                bc,
                k_val,
                l_sh_bytes,
                l_tgt_val,
                None,
                0.0,
                false,
            )
            .0
            / (nb as f64);
        bpb_mute += model
            .eval_masked_bpb(
                &val_prem[b0 * k_val * l_sh_bytes..(b0 + bc) * k_val * l_sh_bytes],
                &val_tx[b0 * l_tgt_val..(b0 + bc) * l_tgt_val],
                &val_ty[b0 * l_tgt_val..(b0 + bc) * l_tgt_val],
                Some(&val_mask[b0 * l_tgt_val..(b0 + bc) * l_tgt_val]),
                bc,
                k_val,
                l_sh_bytes,
                l_tgt_val,
                None,
                0.0,
                true,
            )
            .0
            / (nb as f64);
    }

    if save_ckpt {
        let _ = model.save_checkpoint(
            "checkpoints_waterfall_mes_moe/100k_think_dpo",
            "best",
            bpb_real,
        );
    }

    // Suite A Unseen Grounded Copy vs Swap (32 unseen FineWeb-2 items)
    let (_, _, grounded) = load_general_eval_json("data/flagship/thinking_01m_eval.json");
    let mut gr_hits = 0usize;
    let mut gr_swap = 0usize;
    let mut gr_tot = 0usize;
    let mut th_ok_b1 = 0usize;
    let mut th_ok_b8 = 0usize;
    let mut eval_calls = 0usize;

    for g in &grounded {
        let (_, ans_t, valid_th8) =
            generate_thinking_swarm(&model, &g.question, &[], &g.contexts, 8, 76);
        let (_, _, valid_th1) =
            generate_thinking_swarm(&model, &g.question, &[], &g.contexts, 1, 76);
        let (_, ans_s, _) =
            generate_thinking_swarm(&model, &g.question, &[], &g.swapped_contexts, 4, 76);
        if valid_th8 {
            th_ok_b8 += 1;
        }
        if valid_th1 {
            th_ok_b1 += 1;
        }
        eval_calls += 1;
        for kt in &g.key_terms {
            if !kt.is_empty() {
                gr_tot += 1;
                if ans_t.contains(kt.as_str()) {
                    gr_hits += 1;
                }
                if ans_s.contains(kt.as_str()) {
                    gr_swap += 1;
                }
            }
        }
    }

    // Exact Minidora Showdown Grounded & 3-Turn Suite!
    let showdown_docs: [(&str, &str, &[&[&str]]); 5] = [
        (
            "Rustは、ガベージコレクションを使わずに、コンパイル時の所有権（Ownership）と借用検査によってメモリ安全性と高速性を両立するプログラミング言語です。",
            "Rust言語の特徴を教えてください。",
            &[&["ガベージコレクション"], &["所有権", "Ownership", "借用"], &["メモリ安全", "高速"]],
        ),
        (
            "架空の惑星「ゼノフォリア9号」の公転周期は417日で、大気の主成分はアルゴンとメタンです。",
            "ゼノフォリア9号の公転周期と大気の主成分を教えてください。",
            &[&["ゼノフォリア", "9号"], &["417"], &["アルゴン"], &["メタン"]],
        ),
        (
            "新素材「クロノグラフ石」の融点は3420度で、駿河湾の深海熱水噴出孔から発見されました。",
            "クロノグラフ石の融点と発見場所を教えてください。",
            &[&["クロノグラフ石", "クロノグラフ"], &["3420"], &["駿河湾", "熱水噴出孔", "深海"]],
        ),
        (
            "量子コンピュータは、量子ビットの重ね合わせと量子もつれを利用して、従来のコンピュータでは困難な計算を並列に処理します。",
            "量子コンピュータは何を利用して計算しますか？",
            &[&["量子ビット"], &["重ね合わせ"], &["量子もつれ"]],
        ),
        (
            "ミトコンドリアは真核生物の細胞内に存在する細胞小器官で、酸素を使ってATPを合成しエネルギーを供給します。",
            "ミトコンドリアの役割を教えてください。",
            &[&["細胞"], &["ATP", "エネルギー"], &["酸素", "合成"]],
        ),
    ];

    let mut sd_hits_b1 = 0usize;
    let mut sd_hits_b8 = 0usize;
    let mut sd_tot = 0usize;
    let mut showdown_samples = Vec::new();
    for (doc, q, grps) in &showdown_docs {
        let dvec = vec![doc.to_string()];
        let (_, ans1, v1) = generate_thinking_swarm(&model, q, &[], &dvec, 1, 78);
        let (th8, ans8, v8) = generate_thinking_swarm(&model, q, &[], &dvec, 8, 78);
        if v1 {
            th_ok_b1 += 1;
        }
        if v8 {
            th_ok_b8 += 1;
        }
        eval_calls += 1;
        for grp in *grps {
            sd_tot += 1;
            if grp.iter().any(|k| ans1.contains(k)) {
                sd_hits_b1 += 1;
            }
            if grp.iter().any(|k| ans8.contains(k)) {
                sd_hits_b8 += 1;
            }
        }
        let th_disp = th8.unwrap_or_else(|| "(unclosed)".to_string());
        println!(
            "    [Showdown `{}`] Q: {}\n      <|think|>{}<|/think|>\n      Ans(B=8): {}\n      Ans(B=1): {}",
            tag, q, th_disp, ans8, ans1
        );
        showdown_samples.push((q.to_string(), th_disp, ans8, ans1));
    }

    // 3-Turn Fuji Showdown
    let fuji_doc = vec![
        "富士山は標高3776メートルの日本で最も高い活火山で、静岡県と山梨県にまたがっています。"
            .to_string(),
    ];
    let fuji_turns: [(&str, &[&[&str]]); 3] = [
        (
            "富士山とはどのような山ですか？",
            &[&["3776", "日本", "活火山", "山"]],
        ),
        (
            "その山の標高と場所を教えてください。",
            &[&["3776"], &["静岡県", "山梨県"]],
        ),
        (
            "ここまでの内容を一言で簡潔に要約してください。",
            &[&["富士山", "3776", "活火山", "日本", "静岡", "山梨"]],
        ),
    ];
    let mut hist_mt: Vec<(String, String)> = Vec::new();
    let mut mt_hits = 0usize;
    let mut mt_tot = 0usize;
    for (tq, grps) in &fuji_turns {
        let (th8, ans8, _) = generate_thinking_swarm(&model, tq, &hist_mt, &fuji_doc, 8, 78);
        for grp in *grps {
            mt_tot += 1;
            if grp.iter().any(|k| ans8.contains(k)) {
                mt_hits += 1;
            }
        }
        let th_disp = th8.unwrap_or_else(|| "(unclosed)".to_string());
        println!(
            "    [3-Turn `{}`] Q: {} -> <|think|>{}<|/think|> {}",
            tag, tq, th_disp, ans8
        );
        showdown_samples.push((
            format!("[3-Turn] {}", tq),
            th_disp,
            ans8.clone(),
            String::new(),
        ));
        hist_mt.push((tq.to_string(), ans8));
    }

    let think_valid_pct_b1 = 100.0 * (th_ok_b1 as f64) / (eval_calls.max(1) as f64);
    let think_valid_pct_b8 = 100.0 * (th_ok_b8 as f64) / (eval_calls.max(1) as f64);
    let suite_a_copy_pct = 100.0 * (gr_hits as f64) / (gr_tot.max(1) as f64);
    let suite_a_swap_pct = 100.0 * (gr_swap as f64) / (gr_tot.max(1) as f64);

    println!(
        "  [SUMMARY `{}` ({} params, {:.2}s)] ValBPB={:.4} (Mute={:.4}, dMute={:+.4}) | ThinkValid B=1/B=8 = {:.1}%/{:.1}% | SuiteA Copy={:.1}% (Swap={:.1}%) | Showdown Doc B=1/B=8 = {}/{} / {}/{} | 3-Turn = {}/{}",
        tag, active_p, total_wall_sec, bpb_real, bpb_mute, bpb_mute - bpb_real,
        think_valid_pct_b1, think_valid_pct_b8, suite_a_copy_pct, suite_a_swap_pct,
        sd_hits_b1, sd_tot, sd_hits_b8, sd_tot, mt_hits, mt_tot
    );
    let _ = io::stdout().flush();

    Think01mRunSummary {
        tag,
        active_params: active_p,
        pretrain_sec: pre_sec,
        sft_sec,
        dpo_sec,
        total_wall_sec,
        steps_pre,
        steps_sft,
        steps_dpo,
        val_real_bpb: bpb_real,
        val_mute_bpb: bpb_mute,
        dpo_pref_acc_pct: dpo_ema_acc,
        think_valid_pct_b1,
        think_valid_pct_b8,
        showdown_doc_hits_b1: sd_hits_b1,
        showdown_doc_hits_b8: sd_hits_b8,
        showdown_doc_total: sd_tot,
        showdown_mt_hits_b8: mt_hits,
        showdown_mt_total: mt_tot,
        suite_a_copy_pct,
        suite_a_swap_pct,
        showdown_samples,
    }
}

pub fn run_think_01m_60s_ablation() {
    run_gate_dpo_wm1();

    let ja_path = "data/flagship/fineweb2_ja_train.utf8";
    let sft_tr = load_multiturn_bin("data/flagship/thinking_01m_sft_train.bin");
    let sft_va = load_multiturn_bin("data/flagship/thinking_01m_sft_val.bin");
    let dpo_pairs = load_galdpo01_bin("data/flagship/thinking_01m_dpo_pairs.bin");
    println!(
        "  [DATA LOADED] sft_train={} | sft_val={} | dpo_pairs={}",
        sft_tr.len(),
        sft_va.len(),
        dpo_pairs.len()
    );

    let r_nopre = run_single_01m_60s_config(
        "no_pretrain_60s",
        0.0,
        52.0,
        8.0,
        false,
        ja_path,
        &sft_tr,
        &sft_va,
        &dpo_pairs,
    );
    let r_nodpo = run_single_01m_60s_config(
        "pre_sft_only_60s",
        10.0,
        50.0,
        0.0,
        false,
        ja_path,
        &sft_tr,
        &sft_va,
        &dpo_pairs,
    );
    let r_full = run_single_01m_60s_config(
        "full_pre_sft_dpo_60s",
        10.0,
        42.0,
        8.0,
        true,
        ja_path,
        &sft_tr,
        &sft_va,
        &dpo_pairs,
    );

    let runs = [r_nopre, r_nodpo, r_full];
    println!("\n===============================================================================================================");
    println!("  [0.1M (<100K PARAMS) 60-SECOND THINKING + DPO ABLATION SUMMARY]");
    println!("===============================================================================================================");
    for r in &runs {
        println!(
            "  {:<22} | {:>6}p | {:>5.2}s ({:>3}/{:>3}/{:>3}st) | BPB={:.4} (dM={:+.3}) | Think={:>5.1}%/{:>5.1}% | Copy={:>5.1}% | Showdown B1={:>2}/{} B8={:>2}/{} | 3Turn={}/{}",
            r.tag, r.active_params, r.total_wall_sec, r.steps_pre, r.steps_sft, r.steps_dpo,
            r.val_real_bpb, r.val_mute_bpb - r.val_real_bpb,
            r.think_valid_pct_b1, r.think_valid_pct_b8, r.suite_a_copy_pct,
            r.showdown_doc_hits_b1, r.showdown_doc_total, r.showdown_doc_hits_b8, r.showdown_doc_total,
            r.showdown_mt_hits_b8, r.showdown_mt_total
        );
    }

    let _ = fs::create_dir_all("experiments");
    let mut j = String::from("{\n  \"experiment\": \"0.1M (<100K) Micro-Thinking + DPO 60-Second Ablation\",\n  \"runs\": [\n");
    for (ri, r) in runs.iter().enumerate() {
        j.push_str("    {\n");
        j.push_str(&format!("      \"tag\": \"{}\",\n", r.tag));
        j.push_str(&format!("      \"active_params\": {},\n", r.active_params));
        j.push_str(&format!(
            "      \"total_wall_sec\": {:.3},\n",
            r.total_wall_sec
        ));
        j.push_str(&format!(
            "      \"steps\": [{}, {}, {}],\n",
            r.steps_pre, r.steps_sft, r.steps_dpo
        ));
        j.push_str(&format!("      \"val_real_bpb\": {:.4},\n", r.val_real_bpb));
        j.push_str(&format!("      \"val_mute_bpb\": {:.4},\n", r.val_mute_bpb));
        j.push_str(&format!(
            "      \"dpo_pref_acc_pct\": {:.2},\n",
            r.dpo_pref_acc_pct
        ));
        j.push_str(&format!(
            "      \"think_valid_pct_b1\": {:.2},\n",
            r.think_valid_pct_b1
        ));
        j.push_str(&format!(
            "      \"think_valid_pct_b8\": {:.2},\n",
            r.think_valid_pct_b8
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
            "      \"showdown_doc_b1\": [{}, {}],\n",
            r.showdown_doc_hits_b1, r.showdown_doc_total
        ));
        j.push_str(&format!(
            "      \"showdown_doc_b8\": [{}, {}],\n",
            r.showdown_doc_hits_b8, r.showdown_doc_total
        ));
        j.push_str(&format!(
            "      \"showdown_3turn_b8\": [{}, {}],\n",
            r.showdown_mt_hits_b8, r.showdown_mt_total
        ));
        j.push_str("      \"samples\": [\n");
        for (si, (q, th, a8, a1)) in r.showdown_samples.iter().enumerate() {
            j.push_str(&format!(
                "        {{\"q\": \"{}\", \"think_b8\": \"{}\", \"ans_b8\": \"{}\", \"ans_b1\": \"{}\"}}{}\n",
                json_escape(q), json_escape(th), json_escape(a8), json_escape(a1),
                if si + 1 < r.showdown_samples.len() { "," } else { "" }
            ));
        }
        j.push_str("      ]\n");
        j.push_str(if ri + 1 < runs.len() {
            "    },\n"
        } else {
            "    }\n"
        });
    }
    j.push_str("  ]\n}\n");
    let _ = fs::write("experiments/waterfall_01m_thinking_dpo_60s.json", j);
    println!("  Saved report -> `experiments/waterfall_01m_thinking_dpo_60s.json`");
}
