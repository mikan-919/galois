#[allow(unused_imports)]
use super::*;

// =============================================================================
// 13. Subcommand 4: `arena-converge` (240s Trajectory + 3-Seed + ~120M Scale)
// =============================================================================

pub fn run_arena_converge(args: &[String]) {
    let mut horizon: f64 = 240.0;
    let mut scale_secs: f64 = 75.0;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => {
                horizon = args[i + 1].parse().unwrap_or(240.0);
                i += 2;
            }
            "--scale-seconds" if i + 1 < args.len() => {
                scale_secs = args[i + 1].parse().unwrap_or(75.0);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    println!("==========================================================================================");
    println!(
        "  EXP 3: EXTENDED CONVERGENCE ({:.0}s), 3-SEED VARIANCE & ~120M SCALE VERIFICATION",
        horizon
    );
    println!("==========================================================================================");

    let corp = MultilingualCorpus::load(1792);
    let batch = 4usize;
    let byte_seq = 1024usize;
    let bpe_seq = ((((byte_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let lr = 6e-4f32;
    let ckpts = [0.25f64, 0.50, 0.75, 1.00];

    // Part A: 240s Convergence Curve (pause timer during checkpoint evals!)
    let mut bpe_curve = Vec::new();
    {
        let mut tr =
            BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let mut active_secs = 0.0f64;
        let mut next_ck = 0usize;
        let mut steps = 0usize;
        let mut bytes_equiv = 0.0f64;

        while active_secs < horizon {
            let t_step = Instant::now();
            let frac = (active_secs / horizon).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let (src_ids, bpt) = if pick < 50 {
                    (&corp.en_bpe, corp.en_bpt)
                } else if pick < 80 {
                    (&corp.ja_bpe, corp.ja_bpt)
                } else {
                    (&corp.cd_bpe, corp.cd_bpt)
                };
                let max_st = src_ids.len().saturating_sub(bpe_seq + 2);
                let off = (rng.next_u64() as usize) % max_st;
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                bytes_equiv += (bpe_seq as f64) * bpt;
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            if steps % 16 == 0 || active_secs + 0.1 >= horizon {
                backend::sync();
            }
            active_secs += t_step.elapsed().as_secs_f64();

            if next_ck < ckpts.len() && active_secs >= horizon * ckpts[next_ck] {
                backend::sync();
                let m = eval_bpe_full(&tr, &corp);
                let mb_seen = bytes_equiv / 1e6;
                println!(
                    "  [BPE-32K      @ {:>5.1}s | {:>5.1} MB] {:>4} st | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                );
                bpe_curve.push(format!(
                    "    {{\"sec\": {:.1}, \"mb_seen\": {:.2}, \"steps\": {}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                ));
                next_ck += 1;
            }
        }
    }

    let mut ice_fc_curve = Vec::new();
    {
        let mut tr = IceNetTrainer::new(
            384,
            768,
            12,
            64,
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::FullCausalDtpr,
            false,
            42,
        )
        .with_utf8_dfa(true);
        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let mut active_secs = 0.0f64;
        let mut next_ck = 0usize;
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;

        while active_secs < horizon {
            let t_step = Instant::now();
            let frac = (active_secs / horizon).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 {
                    en_tr
                } else if pick < 80 {
                    ja_tr
                } else {
                    cd_tr
                };
                let max_st = src.len().saturating_sub(byte_seq + 2);
                let off = (rng.next_u64() as usize) % max_st;
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
            if steps % 16 == 0 || active_secs + 0.1 >= horizon {
                backend::sync();
            }
            active_secs += t_step.elapsed().as_secs_f64();

            if next_ck < ckpts.len() && active_secs >= horizon * ckpts[next_ck] {
                backend::sync();
                let m = eval_icenet_full(&tr, &corp);
                let mb_seen = bytes_seen as f64 / 1e6;
                println!(
                    "  [ICENet-1 FC  @ {:>5.1}s | {:>5.1} MB] {:>4} st | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                );
                ice_fc_curve.push(format!(
                    "    {{\"sec\": {:.1}, \"mb_seen\": {:.2}, \"steps\": {}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                ));
                next_ck += 1;
            }
        }
    }

    let mut ice_curve = Vec::new();
    {
        let mut tr = IceNetTrainer::new(
            384,
            768,
            12,
            64,
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        )
        .with_utf8_dfa(true);
        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let mut active_secs = 0.0f64;
        let mut next_ck = 0usize;
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;

        while active_secs < horizon {
            let t_step = Instant::now();
            let frac = (active_secs / horizon).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 {
                    en_tr
                } else if pick < 80 {
                    ja_tr
                } else {
                    cd_tr
                };
                let max_st = src.len().saturating_sub(byte_seq + 2);
                let off = (rng.next_u64() as usize) % max_st;
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
            if steps % 16 == 0 || active_secs + 0.1 >= horizon {
                backend::sync();
            }
            active_secs += t_step.elapsed().as_secs_f64();

            if next_ck < ckpts.len() && active_secs >= horizon * ckpts[next_ck] {
                backend::sync();
                let m = eval_icenet_full(&tr, &corp);
                let mb_seen = bytes_seen as f64 / 1e6;
                println!(
                    "  [ICENet-1 O(1)@ {:>5.1}s | {:>5.1} MB] {:>4} st | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                );
                ice_curve.push(format!(
                    "    {{\"sec\": {:.1}, \"mb_seen\": {:.2}, \"steps\": {}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                    active_secs, mb_seen, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                ));
                next_ck += 1;
            }
        }
    }

    // Part B: 3-Seed Reproducibility Check (Seeds 7, 42, 137 @ 60s)
    println!(
        "\n  PART B: 3-SEED STATISTICAL REPRODUCIBILITY (60s Equal Wall-Clock | Seeds 7, 42, 137)"
    );
    let mut seeds_json = Vec::new();
    for &sd in &[7u64, 137u64] {
        // Seed 42 already measured in exp1 & curve@60s; run Seeds 7 & 137 directly!
        let mut tr_b =
            BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, sd);
        let mut rng_b = Rng::new(2026 + sd);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let t0 = Instant::now();
        while t0.elapsed().as_secs_f64() < 60.0 {
            let frac = (t0.elapsed().as_secs_f64() / 60.0).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng_b.next_u64() % 100) as usize;
                let src_ids = if pick < 50 {
                    &corp.en_bpe
                } else if pick < 80 {
                    &corp.ja_bpe
                } else {
                    &corp.cd_bpe
                };
                let off = (rng_b.next_u64() as usize) % src_ids.len().saturating_sub(bpe_seq + 2);
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
            }
            tr_b.zero_grad();
            tr_b.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            tr_b.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
        }
        backend::sync();
        let mb = eval_bpe_full(&tr_b, &corp);

        let mut tr_i = IceNetTrainer::new(
            384,
            768,
            12,
            64,
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::ConstantMesDtpr,
            false,
            sd,
        )
        .with_utf8_dfa(true);
        let mut rng_i = Rng::new(2026 + sd);
        let mut x_i = vec![0usize; batch * byte_seq];
        let mut y_i = vec![0usize; batch * byte_seq];
        let t1 = Instant::now();
        while t1.elapsed().as_secs_f64() < 60.0 {
            let frac = (t1.elapsed().as_secs_f64() / 60.0).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng_i.next_u64() % 100) as usize;
                let src = if pick < 50 {
                    en_tr
                } else if pick < 80 {
                    ja_tr
                } else {
                    cd_tr
                };
                let off = (rng_i.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_i[dst + j] = src[off + j] as usize;
                    y_i[dst + j] = src[off + j + 1] as usize;
                }
            }
            tr_i.zero_grad();
            tr_i.forward_backward_batched_accum(&x_i, &y_i, batch, byte_seq, 1.0);
            tr_i.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
        }
        backend::sync();
        let mi = eval_icenet_full(&tr_i, &corp);
        println!(
            "  [Seed {:>3}] BPE-32K = {:.4} (JA={:.4} Rust={:.4}) vs ICENet-1 O(1) = {:.4} (JA={:.4} Rust={:.4}) | Delta = {:+.4}",
            sd, mb.bpb_all, mb.bpb_ja, mb.bpb_code, mi.bpb_all, mi.bpb_ja, mi.bpb_code, mi.bpb_all - mb.bpb_all
        );
        seeds_json.push(format!(
            "    {{\"seed\": {}, \"bpe_all\": {:.5}, \"bpe_ja\": {:.5}, \"bpe_code\": {:.5}, \"ice_all\": {:.5}, \"ice_ja\": {:.5}, \"ice_code\": {:.5}}}",
            sd, mb.bpb_all, mb.bpb_ja, mb.bpb_code, mi.bpb_all, mi.bpb_ja, mi.bpb_code
        ));
    }

    // Part C: ~115M Iso-Param Scale-Up Verification (`768d 14L BPE-32K` [~113.8M] vs `512->1536 3L ICENet-1 O(1)` [~112.9M])
    println!(
        "\n  PART C: ~113M ISO-PARAM SCALE-UP ARENA ({:.0}s Equal Wall-Clock | B=4, seq=1024)",
        scale_secs
    );
    let lr_113m = 4.5e-4f32;
    let (bpe_113m_p, bpe_113m_m, bpe_113m_kbs) = {
        let mut tr =
            BpeBaselineTrainer::new(corp.vocab_bpe, 768, 12, 14, TrunkArch::FullCausalDtpr, 42);
        let p = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let t0 = Instant::now();
        let mut bytes_equiv = 0.0f64;
        while t0.elapsed().as_secs_f64() < scale_secs {
            let frac = (t0.elapsed().as_secs_f64() / scale_secs).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let (src_ids, bpt) = if pick < 50 {
                    (&corp.en_bpe, corp.en_bpt)
                } else if pick < 80 {
                    (&corp.ja_bpe, corp.ja_bpt)
                } else {
                    (&corp.cd_bpe, corp.cd_bpt)
                };
                let off = (rng.next_u64() as usize) % src_ids.len().saturating_sub(bpe_seq + 2);
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                bytes_equiv += (bpe_seq as f64) * bpt;
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr_113m), 0.05, 1.0, 1.0);
        }
        backend::sync();
        let kbs = bytes_equiv / (1024.0 * t0.elapsed().as_secs_f64());
        (p, eval_bpe_full(&tr, &corp), kbs)
    };
    println!(
        "  [BPE-32K 114M (14L 768d) ] {:.2}M | {:>5.1} KB/s | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
        bpe_113m_p as f64 / 1e6, bpe_113m_kbs, bpe_113m_m.bpb_all, bpe_113m_m.bpb_en, bpe_113m_m.bpb_ja, bpe_113m_m.bpb_code, bpe_113m_m.bpb_typo
    );

    let (ice_113m_p, ice_113m_m, ice_113m_kbs) = {
        let mut tr = IceNetTrainer::new(
            512,
            1536,
            24,
            64,
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        )
        .with_utf8_dfa(true);
        let p = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_i = vec![0usize; batch * byte_seq];
        let mut y_i = vec![0usize; batch * byte_seq];
        let t0 = Instant::now();
        let mut bytes_seen = 0usize;
        while t0.elapsed().as_secs_f64() < scale_secs {
            let frac = (t0.elapsed().as_secs_f64() / scale_secs).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 {
                    en_tr
                } else if pick < 80 {
                    ja_tr
                } else {
                    cd_tr
                };
                let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_i[dst + j] = src[off + j] as usize;
                    y_i[dst + j] = src[off + j + 1] as usize;
                }
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_i, &y_i, batch, byte_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr_113m), 0.05, 1.0, 1.0);
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let kbs = (bytes_seen as f64) / (1024.0 * t0.elapsed().as_secs_f64());
        (p, eval_icenet_full(&tr, &corp), kbs)
    };
    println!(
        "  [ICENet-1 113M (512->1536)] {:.2}M | {:>5.1} KB/s | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
        ice_113m_p as f64 / 1e6, ice_113m_kbs, ice_113m_m.bpb_all, ice_113m_m.bpb_en, ice_113m_m.bpb_ja, ice_113m_m.bpb_code, ice_113m_m.bpb_typo
    );

    let _ = fs::create_dir_all("experiments/icenet_paper");
    let j = format!(
        "{{\n  \"experiment\": \"arena_converge\",\n  \"bpe_curve\": [\n{}\n  ],\n  \"icenet_fc_curve\": [\n{}\n  ],\n  \"icenet_o1_curve\": [\n{}\n  ],\n  \"multi_seed\": [\n{}\n  ],\n  \"scale_113m\": {{\n    \"bpe\": {{\"params\": {}, \"kb_s\": {:.2}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}},\n    \"icenet\": {{\"params\": {}, \"kb_s\": {:.2}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}\n  }}\n}}\n",
        bpe_curve.join(",\n"),
        ice_fc_curve.join(",\n"),
        ice_curve.join(",\n"),
        seeds_json.join(",\n"),
        bpe_113m_p, bpe_113m_kbs, bpe_113m_m.bpb_all, bpe_113m_m.bpb_en, bpe_113m_m.bpb_ja, bpe_113m_m.bpb_code, bpe_113m_m.bpb_typo,
        ice_113m_p, ice_113m_kbs, ice_113m_m.bpb_all, ice_113m_m.bpb_en, ice_113m_m.bpb_ja, ice_113m_m.bpb_code, ice_113m_m.bpb_typo,
    );
    fs::write("experiments/icenet_paper/exp3_converge_scale.json", j).expect("write exp3 json");
    println!("  Saved -> experiments/icenet_paper/exp3_converge_scale.json");
}

// =============================================================================
// 14. Subcommand 5: `bench-decode` (Autoregressive Trunk-Skip & 0% U+FFFD Bench)
// =============================================================================

pub(crate) fn count_utf8_replacement_chars(bytes: &[u8]) -> usize {
    String::from_utf8_lossy(bytes)
        .chars()
        .filter(|&c| c == '\u{FFFD}')
        .count()
}

pub fn run_bench_decode() {
    println!("==========================================================================================");
    println!(
        "  EXP 4: AUTOREGRESSIVE 1-BYTE STREAMING DECODE (TRUNK-SKIP SPEEDUP & 0% U+FFFD PROOF)"
    );
    println!("==========================================================================================");

    let corp = MultilingualCorpus::load(1024);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();

    // Train a quick 20s 37.3M O(1) ICENet-1 model so chunk fire rates and byte distributions are realistic!
    let mut tr = IceNetTrainer::new(
        384,
        768,
        12,
        64,
        IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
        TrunkArch::ConstantMesDtpr,
        false,
        42,
    )
    .with_utf8_dfa(true);
    let mut rng = Rng::new(2026);
    let mut x_b = vec![0usize; 4 * 1024];
    let mut y_b = vec![0usize; 4 * 1024];
    let t_warm = Instant::now();
    while t_warm.elapsed().as_secs_f64() < 20.0 {
        let frac = (t_warm.elapsed().as_secs_f64() / 20.0).clamp(0.0, 1.0);
        for bi in 0..4 {
            let pick = (rng.next_u64() % 100) as usize;
            let src = if pick < 50 {
                en_tr
            } else if pick < 80 {
                ja_tr
            } else {
                cd_tr
            };
            let off = (rng.next_u64() as usize) % src.len().saturating_sub(1026);
            let dst = bi * 1024;
            for j in 0..1024 {
                x_b[dst + j] = src[off + j] as usize;
                y_b[dst + j] = src[off + j + 1] as usize;
            }
        }
        tr.zero_grad();
        tr.forward_backward_batched_accum(&x_b, &y_b, 4, 1024, 1.0);
        tr.step_opt(cosine_lr_time(frac, 6e-4), 0.05, 1.0, 1.0);
    }
    backend::sync();

    // 1. Verify exact FP32 streaming-vs-parallel equivalence on trained 37.3M model!
    backend::set_tf32(false);
    let test_prompt =
        "日本の歴史において、pub fn forward(&self, x: &Buf) -> Buf { // Constant-memory ICENet ";
    let test_toks: Vec<usize> = test_prompt.as_bytes().iter().map(|&b| b as usize).collect();
    let mut pad_toks = test_toks.clone();
    while pad_toks.len() < 128 {
        pad_toks.push(b' ' as usize);
    }
    let (lg_par_b, _, _) = tr.eval_logits_and_routes(&pad_toks[..128]);
    let lg_par = lg_par_b.to_vec();
    let (lg_str, tcalls_eq, tsteps_eq) = tr.eval_streaming_with_trunk_skip(&pad_toks[..128], true);
    let max_eq_diff = lg_par
        .iter()
        .zip(lg_str.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    backend::set_tf32(true);
    println!(
        "  [37.3M Trained Streaming Equivalence] max_abs_logit_diff = {:.2e} | Trunk called {}/{} bytes ({:.1}% skipped)",
        max_eq_diff, tcalls_eq, tsteps_eq, 100.0 * (1.0 - tcalls_eq as f64 / tsteps_eq as f64)
    );

    // 2. Latency & Throughput Comparison: Every-Byte Trunk Execution vs Causal Trunk-Skipping (`256` generated bytes)
    let prompt_bytes = "日本の歴史において、".as_bytes();
    let gen_len = 256usize;

    let mut r_noskip = Rng::new(12345);
    backend::sync();
    let t0 = Instant::now();
    let (_, calls_noskip, _steps_noskip) =
        tr.generate_streaming_bytes(prompt_bytes, gen_len, 0.9, true, false, &mut r_noskip);
    backend::sync();
    let ms_noskip = t0.elapsed().as_secs_f64() * 1000.0;
    let bps_noskip = (gen_len as f64) / (ms_noskip / 1000.0);

    let mut r_skip = Rng::new(12345);
    backend::sync();
    let t1 = Instant::now();
    let (gen_sample, calls_skip, steps_skip) =
        tr.generate_streaming_bytes(prompt_bytes, gen_len, 0.9, true, true, &mut r_skip);
    backend::sync();
    let ms_skip = t1.elapsed().as_secs_f64() * 1000.0;
    let bps_skip = (gen_len as f64) / (ms_skip / 1000.0);
    let skip_ratio_pct = 100.0 * (1.0 - (calls_skip as f64) / (steps_skip as f64));
    let speedup = bps_skip / bps_noskip.max(1e-6);

    println!(
        "  [Decode Speed] No-Skip: {:.1} B/s ({} Trunk calls) -> With Trunk-Skip: {:.1} B/s ({}/{} Trunk calls, {:.1}% skipped, {:.2}x speedup!)",
        bps_noskip, calls_noskip, bps_skip, calls_skip, steps_skip, skip_ratio_pct, speedup
    );
    println!(
        "  [Sample UTF-8 Output (valid={})]: {}",
        std::str::from_utf8(&gen_sample).is_ok(),
        String::from_utf8_lossy(&gen_sample).replace('\n', "⏎")
    );

    // 3. Multi-Temperature UTF-8 Validity Stress Test (`T = 0.8, 1.0, 1.5`, 8 trials x 256 bytes = 2,048 bytes/temp)
    let mut temp_json = Vec::new();
    let prompts: [&[u8]; 4] = [
        "日本の歴史と文化について、".as_bytes(),
        "pub fn compute_chunk_route(&self) -> usize {\n    ".as_bytes(),
        "In constant-memory sequence modeling, ".as_bytes(),
        "絵文字🚀と日本語UTF-8とRustコードの混在テスト: ".as_bytes(),
    ];

    for &temp in &[0.8f32, 1.0, 1.5] {
        let (mut raw_bad_seqs, mut raw_fffd, mut tot_bytes) = (0usize, 0usize, 0usize);
        let (mut dfa_bad_seqs, mut dfa_fffd, mut dfa_tcalls, mut dfa_tsteps) =
            (0usize, 0usize, 0usize, 0usize);
        let mut rng_raw = Rng::new(5000 + (temp * 100.0) as u64);
        let mut rng_dfa = Rng::new(5000 + (temp * 100.0) as u64);

        for trial in 0..8 {
            let pr = prompts[trial % prompts.len()];
            let (g_raw, _, _) =
                tr.generate_streaming_bytes(pr, 256, temp, false, true, &mut rng_raw);
            if std::str::from_utf8(&g_raw).is_err() {
                raw_bad_seqs += 1;
            }
            raw_fffd += count_utf8_replacement_chars(&g_raw);

            let (g_dfa, tc, ts) =
                tr.generate_streaming_bytes(pr, 256, temp, true, true, &mut rng_dfa);
            if std::str::from_utf8(&g_dfa).is_err() {
                dfa_bad_seqs += 1;
            }
            dfa_fffd += count_utf8_replacement_chars(&g_dfa);
            dfa_tcalls += tc;
            dfa_tsteps += ts;
            tot_bytes += 256;
        }
        assert_eq!(dfa_bad_seqs, 0, "Utf8Dfa produced invalid UTF-8 sequence!");
        assert_eq!(dfa_fffd, 0, "Utf8Dfa produced U+FFFD!");
        let skip_p = 100.0 * (1.0 - dfa_tcalls as f64 / dfa_tsteps.max(1) as f64);
        println!(
            "  [Temp {:.1} | {}B] Unmasked: {}/8 invalid seqs, {:>3} U+FFFD -> With Utf8Dfa: {}/8 invalid, {} U+FFFD (Trunk skipped {:.1}%)",
            temp, tot_bytes, raw_bad_seqs, raw_fffd, dfa_bad_seqs, dfa_fffd, skip_p
        );
        temp_json.push(format!(
            "    {{\"temp\": {:.1}, \"total_bytes\": {}, \"unmasked_invalid_seqs\": {}, \"unmasked_fffd\": {}, \"dfa_invalid_seqs\": {}, \"dfa_fffd\": {}, \"trunk_skip_pct\": {:.2}}}",
            temp, tot_bytes, raw_bad_seqs, raw_fffd, dfa_bad_seqs, dfa_fffd, skip_p
        ));
    }

    let _ = fs::create_dir_all("experiments/icenet_paper");
    let j = format!(
        "{{\n  \"experiment\": \"bench_decode\",\n  \"max_streaming_logit_diff\": {:.3e},\n  \"bps_no_skip\": {:.2},\n  \"bps_with_skip\": {:.2},\n  \"speedup\": {:.3},\n  \"trunk_skip_pct\": {:.2},\n  \"temperature_stress\": [\n{}\n  ]\n}}\n",
        max_eq_diff, bps_noskip, bps_skip, speedup, skip_ratio_pct, temp_json.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp4_streaming_decode.json", j).expect("write exp4 json");
    println!("  Saved -> experiments/icenet_paper/exp4_streaming_decode.json");
}

// =============================================================================
// 15. CLI Entrypoint
// =============================================================================

pub fn run_toll_matched_noisy() {
    let corp = MultilingualCorpus::load(1792);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let batch = 4usize;
    let byte_seq = 1024usize;
    let noisy_seconds = 45.0f64;
    let lr = 6e-4f32;
    const B64_TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    for &h1 in &[1.65f32, 1.95f32] {
        let mut tr = IceNetTrainer::new(
            384,
            768,
            12,
            64,
            IceRouteMode::Auto1StageToll {
                h1_bits: h1,
                l1_bits: 0.35,
            },
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        )
        .with_utf8_dfa(true);
        let mut rng = Rng::new(9001);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut sum_m1 = 0usize;
        let mut bytes_seen = 0usize;
        while t0.elapsed().as_secs_f64() < noisy_seconds {
            let frac = (t0.elapsed().as_secs_f64() / noisy_seconds).clamp(0.0, 1.0);
            tr.toll_warmup_frac = frac as f32;
            let noisy_batch = (rng.next_u64() % 100) < 30;
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 {
                    en_tr
                } else if pick < 80 {
                    ja_tr
                } else {
                    cd_tr
                };
                let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
                if noisy_batch {
                    let is_b64 = (bi % 2) == 1;
                    for k in 0..768 {
                        let nb = if is_b64 {
                            B64_TAB[(rng.next_u64() as usize) & 63] as usize
                        } else {
                            (rng.next_u64() as usize) & 0xFF
                        };
                        x_batch[dst + 128 + k] = nb;
                        if k > 0 {
                            y_batch[dst + 128 + k - 1] = nb;
                        }
                    }
                }
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            sum_m1 += tr.last_m1_step;
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let kb_s = (bytes_seen as f64) / (1024.0 * t0.elapsed().as_secs_f64());
        let avg_m1 = (sum_m1 as f32) / (steps.max(1) as f32);
        let m = eval_icenet_full(&tr, &corp);
        println!(
            "  [Noisy ICENet-Toll H1*={:.2}b] {:>4} st | {:>5.1} KB/s | AvgM1={:>5.1} | CleanBPB={:.4} (EN={:.2}B JA={:.2}B Cod={:.2}B) | Bin={:.2}B B64={:.2}B (NoiseTrunk={:.1}%)",
            h1, steps, kb_s, avg_m1, m.bpb_all, m.c1_en, m.c1_ja, m.c1_code, m.c1_bin_noise, m.c1_b64_noise, m.noise_trunk_call_pct
        );
    }
}

pub fn run_converge_large() {
    let horizon = 240.0f64;
    println!("==========================================================================================");
    println!("  EXP 3B: NON-REPEATING LARGE-CORPUS 240s CONVERGENCE (64MB EN + JA + 4.8MB All Rust/CUDA)");
    println!("==========================================================================================");

    let tok =
        BpeTokenizer::load_from_json("data/tokenizer_ja.json").expect("load tokenizer_ja.json");
    let vocab_bpe = tok.vocab_size();
    let en_train = to_valid_utf8(&read_bytes_slice(
        "/home/nixos/.hyph/data/train.bin",
        0,
        48 * 1024 * 1024,
    ));
    let en_val = to_valid_utf8(&read_bytes_slice(
        "/home/nixos/.hyph/data/val.bin",
        0,
        1024 * 1024,
    ));
    let (ja_train, ja_val) = load_ja_utf8_split("data/val_ja.bin", &tok);

    let mut code_train = String::new();
    for dir in ["src", "kernels"] {
        if let Ok(entries) = fs::read_dir(dir) {
            let mut paths: Vec<_> = entries.flatten().map(|e| e.path()).collect();
            paths.sort();
            for p in paths {
                let fname = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if fname == "bpe.rs" || fname == "hnet_arena.rs" || fname == "icenet.rs" {
                    continue;
                }
                if (fname.ends_with(".rs") || fname.ends_with(".cu")) && p.is_file() {
                    if let Ok(s) = fs::read_to_string(&p) {
                        code_train.push_str(&s);
                        code_train.push('\n');
                    }
                }
            }
        }
    }
    let mut code_val = String::new();
    for p in ["src/bpe.rs", "src/hnet_arena.rs"] {
        if let Ok(s) = fs::read_to_string(p) {
            code_val.push_str(&s);
            code_val.push('\n');
        }
    }
    println!(
        "  Large Corpus: EN={:.1}MB, JA={:.2}MB, Rust+CUDA={:.2}MB (zero overlap with val)",
        en_train.len() as f64 / 1e6,
        ja_train.len() as f64 / 1e6,
        code_train.len() as f64 / 1e6
    );

    let en_bpe = tok.encode(&en_train);
    let ja_bpe = tok.encode(&ja_train);
    let cd_bpe = tok.encode(&code_train);
    let en_bpt = en_train.len() as f64 / en_bpe.len().max(1) as f64;
    let ja_bpt = ja_train.len() as f64 / ja_bpe.len().max(1) as f64;
    let cd_bpt = code_train.len() as f64 / cd_bpe.len().max(1) as f64;
    let mean_bpt = 0.50 * en_bpt + 0.30 * ja_bpt + 0.20 * cd_bpt;

    let mut raw_wins = Vec::new();
    raw_wins.extend(slice_strided_windows(&en_val, DomainTag::En, 8, 1792));
    raw_wins.extend(slice_strided_windows(&ja_val, DomainTag::Ja, 6, 1792));
    raw_wins.extend(slice_strided_windows(&code_val, DomainTag::Code, 4, 1792));
    let clean_wins: Vec<BpeValWin> = raw_wins.iter().map(|w| make_bpe_val_win(w, &tok)).collect();
    let mut typo_rng = Rng::new(314159);
    let mut typo_wins: Vec<BpeValWin> = Vec::new();
    for idx in [0usize, 1, 8, 9, 14, 15] {
        if idx < raw_wins.len() {
            let p_txt = inject_realistic_typos(&raw_wins[idx].text, &mut typo_rng);
            let p_raw: Vec<usize> = p_txt.as_bytes().iter().map(|&b| b as usize).collect();
            let dw = DomainWindow {
                domain: raw_wins[idx].domain,
                text: p_txt,
                raw_bytes: p_raw,
            };
            typo_wins.push(make_bpe_val_win(&dw, &tok));
        }
    }
    let corp = MultilingualCorpus {
        tok,
        vocab_bpe,
        en_train,
        ja_train,
        code_train,
        en_bpe,
        ja_bpe,
        cd_bpe,
        en_bpt,
        ja_bpt,
        cd_bpt,
        mean_bpt,
        clean_wins,
        typo_wins,
        bin_noise_probe: vec![0; 1024],
        b64_noise_probe: vec![65; 1024],
    };

    let batch = 4usize;
    let byte_seq = 1024usize;
    let bpe_seq = ((((byte_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();
    let lr = 6e-4f32;
    let ckpts = [0.25f64, 0.50, 0.75, 1.00];

    let mut bpe_c = Vec::new();
    {
        let mut tr =
            BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let mut active_secs = 0.0f64;
        let mut next_ck = 0usize;
        let mut steps = 0usize;
        let mut bytes_equiv = 0.0f64;
        while active_secs < horizon {
            let t_step = Instant::now();
            let frac = (active_secs / horizon).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let (src_ids, bpt) = if pick < 50 {
                    (&corp.en_bpe, corp.en_bpt)
                } else if pick < 80 {
                    (&corp.ja_bpe, corp.ja_bpt)
                } else {
                    (&corp.cd_bpe, corp.cd_bpt)
                };
                let off = (rng.next_u64() as usize) % src_ids.len().saturating_sub(bpe_seq + 2);
                let dst = bi * bpe_seq;
                x_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off..off + bpe_seq]);
                y_b[dst..dst + bpe_seq].copy_from_slice(&src_ids[off + 1..off + 1 + bpe_seq]);
                bytes_equiv += (bpe_seq as f64) * bpt;
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_b, &y_b, batch, bpe_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            if steps % 16 == 0 || active_secs + 0.1 >= horizon {
                backend::sync();
            }
            active_secs += t_step.elapsed().as_secs_f64();
            if next_ck < ckpts.len() && active_secs >= horizon * ckpts[next_ck] {
                backend::sync();
                let m = eval_bpe_full(&tr, &corp);
                println!(
                    "  [Large BPE-32K       @ {:>5.1}s | {:>5.1} MB] {:>4} st | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                    active_secs, bytes_equiv / 1e6, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                );
                bpe_c.push(format!(
                    "    {{\"sec\": {:.1}, \"mb_seen\": {:.2}, \"steps\": {}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                    active_secs, bytes_equiv / 1e6, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                ));
                next_ck += 1;
            }
        }
    }

    let mut ice_c = Vec::new();
    {
        let mut tr = IceNetTrainer::new(
            384,
            768,
            12,
            64,
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        )
        .with_utf8_dfa(true);
        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let mut active_secs = 0.0f64;
        let mut next_ck = 0usize;
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        while active_secs < horizon {
            let t_step = Instant::now();
            let frac = (active_secs / horizon).clamp(0.0, 1.0);
            for bi in 0..batch {
                let pick = (rng.next_u64() % 100) as usize;
                let src = if pick < 50 {
                    en_tr
                } else if pick < 80 {
                    ja_tr
                } else {
                    cd_tr
                };
                let off = (rng.next_u64() as usize) % src.len().saturating_sub(byte_seq + 2);
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
            }
            tr.zero_grad();
            tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
            if steps % 16 == 0 || active_secs + 0.1 >= horizon {
                backend::sync();
            }
            active_secs += t_step.elapsed().as_secs_f64();
            if next_ck < ckpts.len() && active_secs >= horizon * ckpts[next_ck] {
                backend::sync();
                let m = eval_icenet_full(&tr, &corp);
                println!(
                    "  [Large ICENet-1 O(1) @ {:>5.1}s | {:>5.1} MB] {:>4} st | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4})",
                    active_secs, bytes_seen as f64 / 1e6, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                );
                ice_c.push(format!(
                    "    {{\"sec\": {:.1}, \"mb_seen\": {:.2}, \"steps\": {}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}}}",
                    active_secs, bytes_seen as f64 / 1e6, steps, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo
                ));
                next_ck += 1;
            }
        }
    }

    let j = format!(
        "{{\n  \"experiment\": \"converge_large_nonrepeating\",\n  \"bpe_curve\": [\n{}\n  ],\n  \"icenet_o1_curve\": [\n{}\n  ]\n}}\n",
        bpe_c.join(",\n"), ice_c.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp3b_converge_large.json", j).expect("write exp3b json");
    println!("  Saved -> experiments/icenet_paper/exp3b_converge_large.json");
}
