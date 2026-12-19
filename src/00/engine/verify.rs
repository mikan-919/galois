#[allow(unused_imports)]
use super::*;

// =============================================================================
// 9. Subcommand 1: `verify` (6-Stage Rigor Gate + 255M & 500M RTX 5060 Ti Fit)
// =============================================================================

pub fn run_verify() {
    run_verify_args(&[]);
}

pub fn run_verify_args(args: &[String]) {
    let skip_scale = args.iter().any(|a| a == "--skip-scale" || a == "--fast");
    println!("==========================================================================================");
    println!("  GALOIS UNIFIED FLAGSHIP (`ICENet v2 x MES-MoE`) — 6-STAGE RIGOR & SCALE FIT GATE");
    println!("==========================================================================================");

    backend::set_tf32(false);

    // 1. Strict Causality Gate (`0.00e0` future perturbation leak)
    {
        let cfg = FlagshipConfig::small_gradcheck();
        let model = FlagshipModel::new(cfg, 123);
        let seq = 96usize;
        let mut x1: Vec<usize> =
            "日本の歴史とRust+CUDA: pub fn step(&mut self) -> f32 { let x = 42; }\n        "
                .as_bytes()
                .iter()
                .cycle()
                .take(seq)
                .map(|&b| b as usize)
                .collect();
        let mut x2 = x1.clone();
        for t in 48..seq {
            x2[t] = (x2[t] + 37) & 0x7F;
        }
        let _ = &mut x1;
        let (lg1_b, _) = model.forward_logits(&x1, 1, seq);
        let (lg2_b, _) = model.forward_logits(&x2, 1, seq);
        let lg1 = lg1_b.to_vec();
        let lg2 = lg2_b.to_vec();
        let max_leak = lg1[..48 * VOCAB_PAD]
            .iter()
            .zip(&lg2[..48 * VOCAB_PAD])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "  [Gate 1 | Strict Causality]         max_future_leak = {:.3e} (PASS == 0.00e0)",
            max_leak
        );
        assert!(max_leak < 1e-6, "Causality leak detected: {:.3e}", max_leak);
    }

    // 2. Central-Difference Analytical Gradcheck across Shell, 4-Slot, SWA, and 4-Expert MesMoe
    {
        let cfg = FlagshipConfig::small_gradcheck();
        let seq = 32usize;
        let toks: Vec<usize> = "Hello 日本語 Rust ICENet MoE!! 123456"
            .as_bytes()
            .iter()
            .take(seq + 1)
            .map(|&b| b as usize)
            .collect();
        let x = &toks[..seq];
        let y = &toks[1..=seq];

        let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 777), false, false);
        tr.zero_grad();
        let _ = tr.forward_backward_accum(x, y, None, 1, seq, 1.0, false);

        let eval_main_ce_f64 = |m: &FlagshipModel| -> f64 {
            let (main_lg, _) = m.forward_logits(x, 1, seq);
            let lg = main_lg.to_vec();
            let mut sum = 0.0f64;
            for t in 0..seq {
                let row = &lg[t * VOCAB_PAD..(t + 1) * VOCAB_PAD];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = mx
                    + row
                        .iter()
                        .map(|&v| ((v as f64) - mx).exp())
                        .sum::<f64>()
                        .ln();
                sum += lse - (row[y[t]] as f64);
            }
            sum / (seq as f64)
        };

        let eps = 5.0e-3f32;
        let checks: [(&str, f32, Box<dyn Fn(&mut FlagshipModel, f32)>); 7] = [
            (
                "out_engram_gate[3]",
                tr.g_out_engram_gate.to_vec()[3],
                Box::new(|m, d| {
                    let mut v = m.out_engram_gate.to_vec();
                    v[3] += d;
                    m.out_engram_gate = Buf::from_slice(&v);
                }),
            ),
            (
                "coarse_scale[5]",
                tr.g_coarse_scale.to_vec()[5],
                Box::new(|m, d| {
                    let mut v = m.coarse_scale.to_vec();
                    v[5] += d;
                    m.coarse_scale = Buf::from_slice(&v);
                }),
            ),
            (
                "w_down_4slot[11]",
                tr.g_w_down.to_vec()[11],
                Box::new(|m, d| {
                    let mut v = m.w_down.to_vec();
                    v[11] += d;
                    m.w_down = Buf::from_slice(&v);
                }),
            ),
            (
                "trunk_swa.ffn_w2[7]",
                tr.g_trunk[0].ffn_w2.to_vec()[7],
                Box::new(|m, d| {
                    let mut v = m.trunk_blocks[0].ffn_w2.to_vec();
                    v[7] += d;
                    m.trunk_blocks[0].ffn_w2 = Buf::from_slice(&v);
                }),
            ),
            (
                "trunk_moe.kv_gloc[1]",
                tr.g_trunk[1].kv_gloc.as_ref().unwrap().to_vec()[1],
                Box::new(|m, d| {
                    let b = m.trunk_blocks[1].kv_gloc.as_mut().unwrap();
                    let mut v = b.to_vec();
                    v[1] += d;
                    *b = Buf::from_slice(&v);
                }),
            ),
            (
                "trunk_moe.tpr_qaks[3]",
                tr.g_trunk[1].tpr_qaks.as_ref().unwrap().to_vec()[3],
                Box::new(|m, d| {
                    let b = m.trunk_blocks[1].tpr_qaks.as_mut().unwrap();
                    let mut v = b.to_vec();
                    v[3] += d;
                    *b = Buf::from_slice(&v);
                }),
            ),
            (
                "trunk_moe.r_wfam[2]",
                tr.g_trunk[1].r_wfam.as_ref().unwrap().to_vec()[2],
                Box::new(|m, d| {
                    let b = m.trunk_blocks[1].r_wfam.as_mut().unwrap();
                    let mut v = b.to_vec();
                    v[2] += d;
                    *b = Buf::from_slice(&v);
                }),
            ),
        ];

        let mut max_err = 0.0f32;
        for (name, ana, mutate) in &checks {
            let mut mp = FlagshipModel::new(cfg.clone(), 777);
            mutate(&mut mp, eps);
            let mut mm = FlagshipModel::new(cfg.clone(), 777);
            mutate(&mut mm, -eps);
            let num = ((eval_main_ce_f64(&mp) - eval_main_ce_f64(&mm)) / (2.0 * eps as f64)) as f32;
            let abs_err = (ana - num).abs();
            let err_norm = abs_err / ana.abs().max(num.abs()).max(1.0);
            max_err = max_err.max(err_norm);
            println!(
                "    FD {:<24} ana={:+.5e} num={:+.5e} err={:.3e}",
                name, ana, num, err_norm
            );
        }
        assert!(
            max_err < 1.0e-3,
            "Gradcheck max_err too large: {:.3e}",
            max_err
        );
        println!("  [Gate 2 | Analytical FD Gradcheck]  max_norm_err    = {:.3e} (PASS < 1.0e-3 across 7 modules)", max_err);
    }

    // 3. Bit-Exact Layer-Wise Trunk Activation Checkpointing Proof (`grad_ckpt=true` == `grad_ckpt=false`)
    {
        let cfg = FlagshipConfig::small_gradcheck();
        let seq = 64usize;
        let x: Vec<usize> = (0..seq).map(|i| b'a' as usize + (i * 7) % 26).collect();
        let y: Vec<usize> = (0..seq).map(|i| b'a' as usize + (i * 7 + 1) % 26).collect();

        let mut tr_full = FlagshipTrainer::new(FlagshipModel::new(cfg.clone(), 909), true, false);
        let mut tr_ckpt = FlagshipTrainer::new(FlagshipModel::new(cfg, 909), true, true);
        tr_full.zero_grad();
        tr_ckpt.zero_grad();
        let l_full = tr_full.forward_backward_accum(&x, &y, None, 1, seq, 1.0, false);
        let l_ckpt = tr_ckpt.forward_backward_accum(&x, &y, None, 1, seq, 1.0, false);

        let mut g1 = Vec::new();
        let mut g2 = Vec::new();
        for tg in &tr_full.g_trunk {
            tg.collect(&mut g1);
        }
        for tg in &tr_ckpt.g_trunk {
            tg.collect(&mut g2);
        }
        let mut max_gdiff = (l_full - l_ckpt).abs();
        for (a, b) in g1.into_iter().zip(g2.into_iter()) {
            let av = a.to_vec();
            let bv = b.to_vec();
            for (&u, &v) in av.iter().zip(bv.iter()) {
                max_gdiff = max_gdiff.max((u - v).abs());
            }
        }
        println!(
            "  [Gate 3 | Activation Checkpointing] max_grad_diff   = {:.3e} (PASS == 0.00e0)",
            max_gdiff
        );
        assert!(
            max_gdiff < 1e-6,
            "Activation checkpointing gradient drift: {:.3e}",
            max_gdiff
        );
    }

    // 4. GALFLAG1 Binary Checkpoint Save/Load Roundtrip (`0.00e0` diff)
    {
        let cfg = FlagshipConfig::small_gradcheck();
        let model = FlagshipModel::new(cfg, 2026);
        let ckpt_path = "/tmp/galois_flagship_verify_test.galois";
        model
            .save_weights(ckpt_path, 1234, 1.789)
            .expect("save GALFLAG1");
        let (reloaded, step_r, bpb_r) =
            FlagshipModel::load_weights(ckpt_path).expect("load GALFLAG1");
        let _ = fs::remove_file(ckpt_path);
        assert_eq!(step_r, 1234);
        assert!((bpb_r - 1.789).abs() < 1e-9);

        let x: Vec<usize> = (0..64).map(|i| 32 + (i * 13) % 90).collect();
        let lg_a = model.forward_logits(&x, 1, 64).0.to_vec();
        let lg_b = reloaded.forward_logits(&x, 1, 64).0.to_vec();
        let diff = lg_a
            .iter()
            .zip(&lg_b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "  [Gate 4 | GALFLAG1 Save/Load]       max_logit_diff  = {:.3e} (PASS == 0.00e0)",
            diff
        );
        assert_eq!(diff, 0.0);
    }

    // 5. True O(1) Incremental `FlagshipStreamState` vs Parallel `forward_logits` (spanning > 64-chunk MES-KV bank commit!)
    {
        let mut cfg = FlagshipConfig::small_gradcheck();
        cfg.use_toll = true;
        cfg.h1_bits = 1.6; // fires ~60+ chunks over 192 bytes so chunk_kv=16 commits 3+ bank blocks!
        let model = FlagshipModel::new(cfg, 4242);
        let sample_str = "Project Galois 統合フラッグシップ検証: pub fn stream_o1(&mut self) -> Vec<f32> { /* 128Kでもメモリ一定 */ } 🚀✨ ";
        let mut toks: Vec<usize> = Vec::new();
        while toks.len() < 192 {
            toks.extend(sample_str.as_bytes().iter().map(|&b| b as usize));
        }
        toks.truncate(192);

        let (lg_par_b, _) = model.forward_logits(&toks, 1, 192);
        let lg_par = lg_par_b.to_vec();

        let mut st = FlagshipStreamState::new(&model);
        let mut max_diff = 0.0f32;
        for (t, &tok) in toks.iter().enumerate() {
            let (lg_step, _) = st.step_byte(&model, tok);
            let ref_slice = &lg_par[t * VOCAB_PAD..(t + 1) * VOCAB_PAD];
            for j in 0..VOCAB_PAD {
                max_diff = max_diff.max((lg_step[j] - ref_slice[j]).abs());
            }
        }
        let skip_pct = 100.0 * (1.0 - (st.trunk_calls as f64) / (st.byte_steps as f64));
        println!(
            "  [Gate 5 | True O(1) Stream vs Par]  max_logit_diff  = {:.3e} | Trunk {}/{} ({:.1}% skipped, PASS)",
            max_diff, st.trunk_calls, st.byte_steps, skip_pct
        );
        assert!(
            max_diff < 2.5e-3,
            "O(1) streaming mismatch vs parallel forward: {:.3e}",
            max_diff
        );

        // 5b. Fast Batched `prefill` + Multi-Byte Speculative Decoding (`spec_k=4`) 100% Byte-for-Byte Identity Proof!
        let mut st_pf = FlagshipStreamState::new(&model);
        let lg_pf = st_pf.prefill(&model, &toks);
        let ref_last = &lg_par[191 * VOCAB_PAD..192 * VOCAB_PAD];
        let pf_diff = lg_pf
            .iter()
            .zip(ref_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            pf_diff < 2.5e-3,
            "Fast prefill mismatch vs parallel forward: {:.3e}",
            pf_diff
        );

        for &test_temp in &[0.0f32, 0.80f32] {
            let mut s1 = FlagshipStreamState::new(&model);
            let lg1 = s1.prefill(&model, &toks[..64]);
            let mut r1 = Rng::new(7777);
            let (out1, _) = s1.generate_speculative(
                &model,
                &lg1,
                96,
                1,
                test_temp,
                0.90,
                1.06,
                false,
                false,
                false,
                &mut r1,
                |_| {},
            );

            let mut s4 = FlagshipStreamState::new(&model);
            let lg4 = s4.prefill(&model, &toks[..64]);
            let mut r4 = Rng::new(7777);
            let (out4, sp_stats) = s4.generate_speculative(
                &model,
                &lg4,
                96,
                4,
                test_temp,
                0.90,
                1.06,
                false,
                false,
                false,
                &mut r4,
                |_| {},
            );
            assert_eq!(
                out1, out4,
                "Speculative K=4 output diverged from K=1 at temp={}!",
                test_temp
            );
            if test_temp == 0.0 {
                println!(
                    "  [Gate 5b| GPU Prefill & Spec K=4]   prefill_diff    = {:.3e} | K=1 == K=4 EXACT ({} B, {} dec batches, PASS)",
                    pf_diff, out4.len(), sp_stats.dec_batches
                );
            }
        }
    }

    // -------------------------------------------------------------------------
    // Asymmetric 2-Stage Multiscale Rigor Gates (Stage-0 Byte -> Stage-1 Mid -> Stage-2 Core MES-MoE)
    // -------------------------------------------------------------------------
    {
        // 2S-Gate 1: Strict Causality across 2-Stage Multiscale hierarchy
        let cfg2 = FlagshipConfig::small_gradcheck_2stage();
        let m2_c = FlagshipModel::new(cfg2.clone(), 321);
        let seq = 96usize;
        let x1: Vec<usize> =
            "2階層マルチスケールGalois検証: pub fn multiscale(&mut self) -> f32 { 3.14159 }\n"
                .as_bytes()
                .iter()
                .cycle()
                .take(seq)
                .map(|&b| b as usize)
                .collect();
        let mut x2 = x1.clone();
        for t in 48..seq {
            x2[t] = (x2[t] + 41) & 0x7F;
        }
        let lg1 = m2_c.forward_logits(&x1, 1, seq).0.to_vec();
        let lg2 = m2_c.forward_logits(&x2, 1, seq).0.to_vec();
        let leak2 = lg1[..48 * VOCAB_PAD]
            .iter()
            .zip(&lg2[..48 * VOCAB_PAD])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "  [2S-Gate 1 | 2-Stage Causality]     max_future_leak = {:.3e} (PASS == 0.00e0)",
            leak2
        );
        assert!(
            leak2 < 1e-6,
            "2-Stage causality leak detected: {:.3e}",
            leak2
        );

        // 2S-Gate 2: Central-Difference Analytical FD Gradcheck across Stage-0, Stage-1 Mid, 4-Slot2, and Stage-2 Core
        let seq_fd = 36usize;
        let toks_fd: Vec<usize> = "Multiscale 日本語 Rust 2-Stage MoE! 123456789"
            .as_bytes()
            .iter()
            .take(seq_fd + 1)
            .map(|&b| b as usize)
            .collect();
        let x_fd = &toks_fd[..seq_fd];
        let y_fd = &toks_fd[1..=seq_fd];

        let mut tr2 = FlagshipTrainer::new(FlagshipModel::new(cfg2.clone(), 888), false, false);
        tr2.zero_grad();
        let _ = tr2.forward_backward_accum(x_fd, y_fd, None, 1, seq_fd, 1.0, false);

        let eval_ce2_f64 = |m: &FlagshipModel| -> f64 {
            let lg = m.forward_logits(x_fd, 1, seq_fd).0.to_vec();
            let mut sum = 0.0f64;
            for t in 0..seq_fd {
                let row = &lg[t * VOCAB_PAD..(t + 1) * VOCAB_PAD];
                let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                let lse = mx
                    + row
                        .iter()
                        .map(|&v| ((v as f64) - mx).exp())
                        .sum::<f64>()
                        .ln();
                sum += lse - (row[y_fd[t]] as f64);
            }
            sum / (seq_fd as f64)
        };

        let eps = 5.0e-3f32;
        let checks2: [(&str, f32, Box<dyn Fn(&mut FlagshipModel, f32)>); 7] = [
            (
                "mid_enc.ffn_w2[5]",
                tr2.g_mid_enc[0].ffn_w2.to_vec()[5],
                Box::new(|m, d| {
                    let mut v = m.mid_enc_blocks[0].ffn_w2.to_vec();
                    v[5] += d;
                    m.mid_enc_blocks[0].ffn_w2 = Buf::from_slice(&v);
                }),
            ),
            (
                "w_up2[9]",
                tr2.g_w_up2.as_ref().unwrap().to_vec()[9],
                Box::new(|m, d| {
                    let b = m.w_up2.as_mut().unwrap();
                    let mut v = b.to_vec();
                    v[9] += d;
                    *b = Buf::from_slice(&v);
                }),
            ),
            (
                "core_moe.kv_gloc[1]",
                tr2.g_trunk[1].kv_gloc.as_ref().unwrap().to_vec()[1],
                Box::new(|m, d| {
                    let b = m.trunk_blocks[1].kv_gloc.as_mut().unwrap();
                    let mut v = b.to_vec();
                    v[1] += d;
                    *b = Buf::from_slice(&v);
                }),
            ),
            (
                "core_moe.tpr_qaks[2]",
                tr2.g_trunk[1].tpr_qaks.as_ref().unwrap().to_vec()[2],
                Box::new(|m, d| {
                    let b = m.trunk_blocks[1].tpr_qaks.as_mut().unwrap();
                    let mut v = b.to_vec();
                    v[2] += d;
                    *b = Buf::from_slice(&v);
                }),
            ),
            (
                "w_down2_4slot[7]",
                tr2.g_w_down2.as_ref().unwrap().to_vec()[7],
                Box::new(|m, d| {
                    let b = m.w_down2.as_mut().unwrap();
                    let mut v = b.to_vec();
                    v[7] += d;
                    *b = Buf::from_slice(&v);
                }),
            ),
            (
                "coarse_scale2[3]",
                tr2.g_coarse_scale2.as_ref().unwrap().to_vec()[3],
                Box::new(|m, d| {
                    let b = m.coarse_scale2.as_mut().unwrap();
                    let mut v = b.to_vec();
                    v[3] += d;
                    *b = Buf::from_slice(&v);
                }),
            ),
            (
                "mid_dec_moe.r_wfam[2]",
                tr2.g_mid_dec[1].r_wfam.as_ref().unwrap().to_vec()[2],
                Box::new(|m, d| {
                    let b = m.mid_dec_blocks[1].r_wfam.as_mut().unwrap();
                    let mut v = b.to_vec();
                    v[2] += d;
                    *b = Buf::from_slice(&v);
                }),
            ),
        ];

        let mut max_err2 = 0.0f32;
        for (name, ana, mutate) in &checks2 {
            let mut mp = FlagshipModel::new(cfg2.clone(), 888);
            mutate(&mut mp, eps);
            let mut mm = FlagshipModel::new(cfg2.clone(), 888);
            mutate(&mut mm, -eps);
            let num = ((eval_ce2_f64(&mp) - eval_ce2_f64(&mm)) / (2.0 * eps as f64)) as f32;
            let abs_err = (ana - num).abs();
            let err_norm = abs_err / ana.abs().max(num.abs()).max(1.0);
            max_err2 = max_err2.max(err_norm);
            println!(
                "    2S-FD {:<21} ana={:+.5e} num={:+.5e} err={:.3e}",
                name, ana, num, err_norm
            );
        }
        assert!(
            max_err2 < 1.0e-3,
            "2-Stage Gradcheck max_err too large: {:.3e}",
            max_err2
        );
        println!("  [2S-Gate 2 | 2-Stage FD Gradcheck]  max_norm_err    = {:.3e} (PASS < 1.0e-3 across 7 multiscale modules)", max_err2);

        // 2S-Gate 3: 2-Stage Checkpointing Exactness (`mid_enc` + `trunk` + `mid_dec`)
        let seq_ck = 64usize;
        let x_ck: Vec<usize> = (0..seq_ck).map(|i| b'a' as usize + (i * 11) % 26).collect();
        let y_ck: Vec<usize> = (0..seq_ck)
            .map(|i| b'a' as usize + (i * 11 + 1) % 26)
            .collect();
        let mut tr2_full = FlagshipTrainer::new(FlagshipModel::new(cfg2.clone(), 919), true, false);
        let mut tr2_ckpt = FlagshipTrainer::new(FlagshipModel::new(cfg2.clone(), 919), true, true);
        tr2_full.zero_grad();
        tr2_ckpt.zero_grad();
        let lf2 = tr2_full.forward_backward_accum(&x_ck, &y_ck, None, 1, seq_ck, 1.0, false);
        let lc2 = tr2_ckpt.forward_backward_accum(&x_ck, &y_ck, None, 1, seq_ck, 1.0, false);
        let mut g_a = Vec::new();
        let mut g_b = Vec::new();
        for mg in &tr2_full.g_mid_enc {
            mg.collect(&mut g_a);
        }
        for tg in &tr2_full.g_trunk {
            tg.collect(&mut g_a);
        }
        for mg in &tr2_full.g_mid_dec {
            mg.collect(&mut g_a);
        }
        for mg in &tr2_ckpt.g_mid_enc {
            mg.collect(&mut g_b);
        }
        for tg in &tr2_ckpt.g_trunk {
            tg.collect(&mut g_b);
        }
        for mg in &tr2_ckpt.g_mid_dec {
            mg.collect(&mut g_b);
        }
        let mut max_gd2 = (lf2 - lc2).abs();
        for (a, b) in g_a.into_iter().zip(g_b.into_iter()) {
            for (&u, &v) in a.to_vec().iter().zip(b.to_vec().iter()) {
                max_gd2 = max_gd2.max((u - v).abs());
            }
        }
        println!(
            "  [2S-Gate 3 | 2-Stage GradCkpt]      max_grad_diff   = {:.3e} (PASS == 0.00e0)",
            max_gd2
        );
        assert!(max_gd2 < 1e-6, "2-Stage grad_ckpt drift: {:.3e}", max_gd2);

        // 2S-Gate 3b: 100% GPU-Resident Router-1/2 + TollMlp Supervision + 3-Phase Tiled Core Equivalence
        // Proves `K=4` tiles x `B_tile=2` (`forward_backward_tiled_core`) == monolithic `B=8` (`forward_backward_accum_cpu_route`)
        let mut cfg2_t = FlagshipConfig::small_gradcheck_2stage();
        cfg2_t.use_toll = true;
        cfg2_t.h1_bits = 1.8;
        cfg2_t.h2_bits = 2.6;
        let k_tiles = 4usize;
        let b_tile = 2usize;
        let b_sup = k_tiles * b_tile;
        let seq_t = 64usize;
        let corp_t = "3-Phase Tiled Stage-0 + High-M Packed Core GPU Router検証: fn core_pack(x: &[f32]) -> f32 🚀\n".as_bytes();
        let mut x_t = Vec::with_capacity(b_sup * seq_t);
        let mut y_t = Vec::with_capacity(b_sup * seq_t);
        for bi in 0..b_sup {
            for t in 0..seq_t {
                x_t.push(corp_t[(bi * 19 + t) % corp_t.len()] as usize);
                y_t.push(corp_t[(bi * 19 + t + 1) % corp_t.len()] as usize);
            }
        }
        let mut tr_ref =
            FlagshipTrainer::new(FlagshipModel::new(cfg2_t.clone(), 929), false, false);
        let mut tr_til = FlagshipTrainer::new(FlagshipModel::new(cfg2_t, 929), false, false);
        tr_ref.zero_grad();
        tr_til.zero_grad();
        let l_ref = tr_ref
            .forward_backward_accum_cpu_route(&x_t, &y_t, None, b_sup, seq_t, 1.0, true, false);
        let l_til = tr_til
            .forward_backward_tiled_core(&x_t, &y_t, k_tiles, b_tile, seq_t, 1.0, true, false);
        tr_til.sync_gpu_routers();

        let mut max_tdiff = (l_ref - l_til).abs();
        let mut g_ref_v: Vec<&Buf> = Vec::new();
        let mut g_til_v: Vec<&Buf> = Vec::new();
        g_ref_v.extend([
            &tr_ref.g_emb,
            &tr_ref.g_w_aux,
            &tr_ref.g_w_route1,
            &tr_ref.g_w_up,
            &tr_ref.g_w_down,
            &tr_ref.g_lm_head,
            tr_ref.g_w_route2.as_ref().unwrap(),
            tr_ref.g_route2_norm.as_ref().unwrap(),
            tr_ref.g_w_up2.as_ref().unwrap(),
            tr_ref.g_w_down2.as_ref().unwrap(),
        ]);
        g_til_v.extend([
            &tr_til.g_emb,
            &tr_til.g_w_aux,
            &tr_til.g_w_route1,
            &tr_til.g_w_up,
            &tr_til.g_w_down,
            &tr_til.g_lm_head,
            tr_til.g_w_route2.as_ref().unwrap(),
            tr_til.g_route2_norm.as_ref().unwrap(),
            tr_til.g_w_up2.as_ref().unwrap(),
            tr_til.g_w_down2.as_ref().unwrap(),
        ]);
        for g in &tr_ref.g_engram_tables {
            g_ref_v.push(g);
        }
        for g in &tr_til.g_engram_tables {
            g_til_v.push(g);
        }
        tr_ref.g_enc.collect(&mut g_ref_v);
        tr_til.g_enc.collect(&mut g_til_v);
        for mg in &tr_ref.g_mid_enc {
            mg.collect(&mut g_ref_v);
        }
        for mg in &tr_til.g_mid_enc {
            mg.collect(&mut g_til_v);
        }
        for tg in &tr_ref.g_trunk {
            tg.collect(&mut g_ref_v);
        }
        for tg in &tr_til.g_trunk {
            tg.collect(&mut g_til_v);
        }
        for mg in &tr_ref.g_mid_dec {
            mg.collect(&mut g_ref_v);
        }
        for mg in &tr_til.g_mid_dec {
            mg.collect(&mut g_til_v);
        }
        for dg in &tr_ref.g_dec {
            dg.collect(&mut g_ref_v);
        }
        for dg in &tr_til.g_dec {
            dg.collect(&mut g_til_v);
        }
        for (a, b) in g_ref_v.into_iter().zip(g_til_v) {
            for (&u, &v) in a.to_vec().iter().zip(b.to_vec().iter()) {
                max_tdiff = max_tdiff.max((u - v).abs());
            }
        }
        let mut max_mdiff = 0.0f32;
        for (&u, &v) in tr_ref
            .model
            .mlp1
            .pack_state()
            .iter()
            .zip(tr_til.model.mlp1.pack_state().iter())
        {
            max_mdiff = max_mdiff.max((u - v).abs());
        }
        for (&u, &v) in tr_ref
            .model
            .mlp2
            .as_ref()
            .unwrap()
            .pack_state()
            .iter()
            .zip(tr_til.model.mlp2.as_ref().unwrap().pack_state().iter())
        {
            max_mdiff = max_mdiff.max((u - v).abs());
        }
        println!(
            "  [2S-Gate 3b| Tiled GPU-Router Core] max_grad_diff   = {:.3e} | mlp_diff = {:.3e} (4x2 == B=8 PASS)",
            max_tdiff, max_mdiff
        );
        assert!(
            max_tdiff < 5e-5,
            "Tiled GPU-Router Core grad drift vs CPU reference: {:.3e}",
            max_tdiff
        );
        assert!(
            max_mdiff < 1e-5,
            "GPU TollMlp Adam update drift vs CPU reference: {:.3e}",
            max_mdiff
        );

        // 2S-Gate 4: GALFLAG1 v2 Save/Load Roundtrip + v1 Backwards-Compat Check
        let m_v2 = FlagshipModel::new(cfg2.clone(), 2027);
        let ck2_path = "/tmp/galois_flagship_v2_verify.galois";
        m_v2.save_weights(ck2_path, 4321, 1.234)
            .expect("save GALFLAG1 v2");
        let (rel_v2, st_v2, bpb_v2) =
            FlagshipModel::load_weights(ck2_path).expect("load GALFLAG1 v2");
        let _ = fs::remove_file(ck2_path);
        assert_eq!(st_v2, 4321);
        assert!((bpb_v2 - 1.234).abs() < 1e-9);
        let lg2_a = m_v2.forward_logits(&x_ck, 1, 64).0.to_vec();
        let lg2_b = rel_v2.forward_logits(&x_ck, 1, 64).0.to_vec();
        let diff_v2 = lg2_a
            .iter()
            .zip(&lg2_b)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert_eq!(diff_v2, 0.0);
        println!(
            "  [2S-Gate 4 | GALFLAG1 v2 Save/Load] max_logit_diff  = {:.3e} (PASS == 0.00e0)",
            diff_v2
        );

        // 2S-Gate 5 & 5b: True O(1) 2-Stage Stream (`step_byte` & `prefill` & `Spec K=4`) vs Parallel `forward_logits`
        let mut cfg2_s = FlagshipConfig::small_gradcheck_2stage();
        cfg2_s.use_toll = true;
        cfg2_s.h1_bits = 1.6;
        cfg2_s.h2_bits = 2.55; // fires ~25+ Stage-2 super-chunks over 192 bytes (> chunk_kv=16 bank commit!)
        let m2_s = FlagshipModel::new(cfg2_s, 5151);
        let sample_str = "Project Galois 2階層非対称マルチスケール検証: Stage0(Byte)->Stage1(Mid)->Stage2(Core MES-MoE) 🚀✨ ";
        let mut toks2: Vec<usize> = Vec::new();
        while toks2.len() < 192 {
            toks2.extend(sample_str.as_bytes().iter().map(|&b| b as usize));
        }
        toks2.truncate(192);

        let (lg2_par_b, _) = m2_s.forward_logits(&toks2, 1, 192);
        let lg2_par = lg2_par_b.to_vec();
        let mut st2 = FlagshipStreamState::new(&m2_s);
        let mut max_diff2 = 0.0f32;
        for (t, &tok) in toks2.iter().enumerate() {
            let (lg_step, _) = st2.step_byte(&m2_s, tok);
            let ref_slice = &lg2_par[t * VOCAB_PAD..(t + 1) * VOCAB_PAD];
            for j in 0..VOCAB_PAD {
                max_diff2 = max_diff2.max((lg_step[j] - ref_slice[j]).abs());
            }
        }
        let s1_skip = 100.0 * (1.0 - (st2.s1_calls as f64) / (st2.byte_steps as f64));
        let s2_skip = 100.0 * (1.0 - (st2.trunk_calls as f64) / (st2.byte_steps as f64));
        println!(
            "  [2S-Gate 5 | 2-Stage O(1) vs Par]   max_logit_diff  = {:.3e} | S1 {}/{} ({:.1}% skip), Core {}/{} ({:.1}% skip, PASS)",
            max_diff2, st2.s1_calls, st2.byte_steps, s1_skip, st2.trunk_calls, st2.byte_steps, s2_skip
        );
        assert!(
            max_diff2 < 2.5e-3,
            "2-Stage O(1) streaming mismatch vs parallel forward: {:.3e}",
            max_diff2
        );

        let mut st2_pf = FlagshipStreamState::new(&m2_s);
        let lg2_pf = st2_pf.prefill(&m2_s, &toks2);
        let ref2_last = &lg2_par[191 * VOCAB_PAD..192 * VOCAB_PAD];
        let pf_diff2 = lg2_pf
            .iter()
            .zip(ref2_last)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            pf_diff2 < 2.5e-3,
            "2-Stage fast prefill mismatch vs parallel forward: {:.3e}",
            pf_diff2
        );

        let mut sp1 = FlagshipStreamState::new(&m2_s);
        let il1 = sp1.prefill(&m2_s, &toks2[..64]);
        let mut rg1 = Rng::new(8888);
        let (o1, _) = sp1.generate_speculative(
            &m2_s,
            &il1,
            96,
            1,
            0.0,
            0.90,
            1.06,
            false,
            false,
            false,
            &mut rg1,
            |_| {},
        );

        let mut sp4 = FlagshipStreamState::new(&m2_s);
        let il4 = sp4.prefill(&m2_s, &toks2[..64]);
        let mut rg4 = Rng::new(8888);
        let (o4, sp2_stats) = sp4.generate_speculative(
            &m2_s,
            &il4,
            96,
            4,
            0.0,
            0.90,
            1.06,
            false,
            false,
            false,
            &mut rg4,
            |_| {},
        );
        assert_eq!(o1, o4, "2-Stage Speculative K=4 diverged from K=1!");
        println!(
            "  [2S-Gate 5b| 2-Stage Prefill & K=4] prefill_diff    = {:.3e} | K=1 == K=4 EXACT ({} B, {} dec batches, PASS)",
            pf_diff2, o4.len(), sp2_stats.dec_batches
        );
    }

    // Print Modal 3.5B Flagship Architectural Spec Summary (zero GPU alloc)
    {
        let cfg35 = FlagshipConfig::from_tier("3.5b");
        let st35_mib = cfg35.constant_state_bytes() as f64 / (1024.0 * 1024.0);
        println!(
            "  [Spec Tier | 3.5B Modal Flagship]   Stage0(d={}, 1+{}L) -> Stage1(d={}, {}+{}L) -> Stage2(d={}, {}L Core MES-MoE) | O(1) State={:.2} MiB",
            cfg35.d_local, cfg35.n_dec, cfg35.d_mid, cfg35.mid_enc_is_moe.len(), cfg35.mid_dec_is_moe.len(),
            cfg35.d_trunk, cfg35.layer_is_moe.len(), st35_mib
        );
    }

    backend::set_tf32(true);
    backend::clear_pool();

    if skip_scale {
        println!("  [Gate 6 | Skipped via --skip-scale while active GPU training holds VRAM]");
        println!("  ALL RIGOR & STREAMING EQUIVALENCE GATES PASSED!");
        return;
    }

    // 6. Live RTX 5060 Ti 16GB Scale-Fit Verification for `255m`, `255m_2s`, `500m`, AND 2-Stage Multiscale `1b`!
    for tier in ["255m", "255m_2s", "500m", "1b"] {
        backend::clear_pool();
        let cfg = FlagshipConfig::from_tier(tier);
        let use_ckpt = true;
        let state_mib = cfg.constant_state_bytes() as f64 / (1024.0 * 1024.0);
        let t0 = Instant::now();
        let mut tr = FlagshipTrainer::new(FlagshipModel::new(cfg, 42), true, use_ckpt);
        let n_params = tr.model.num_params();
        let trunk_pct = 100.0 * (tr.model.trunk_params() as f64) / (n_params as f64);

        let bsz = if tier == "500m" || tier == "1b" {
            4usize
        } else {
            8usize
        };
        let k_tiles = match tier {
            "255m_2s" => 4usize,
            "1b" => 3usize,
            _ => 2usize,
        };
        let seq = 1024usize;
        let tot_b = k_tiles * bsz * seq;
        let x: Vec<usize> = (0..tot_b).map(|i| 32 + (i * 17) % 90).collect();
        let y: Vec<usize> = (0..tot_b).map(|i| 32 + (i * 17 + 1) % 90).collect();

        // Warmup 1 step + timed 2 steps using 3-Phase Tiled Stage-0 + High-M Packed Core!
        tr.zero_grad();
        let _ = tr.forward_backward_tiled_core(&x, &y, k_tiles, bsz, seq, 1.0, true, false);
        let _ = tr.step_opt(3.0e-4, 0.05, 1.0, 1.0);
        backend::sync();

        let ts = Instant::now();
        for _ in 0..2 {
            tr.zero_grad();
            let _ = tr.forward_backward_tiled_core(&x, &y, k_tiles, bsz, seq, 1.0, true, true);
            let _ = tr.step_opt_ex(3.0e-4, 0.05, 1.0, 1.0, false);
        }
        backend::sync();
        let dt_s = ts.elapsed().as_secs_f64() / 2.0;
        let kb_s = (tot_b as f64 / 1024.0) / dt_s;
        let chunk_info = if tr.model.cfg.is_multiscale() {
            format!(
                "c1={:.1}B c2={:.1}B M2={}",
                tr.last_c1_bytes, tr.last_c2_bytes, tr.last_core_tokens
            )
        } else {
            format!("c1={:.1}B M1={}", tr.last_c1_bytes, tr.last_core_tokens)
        };
        println!(
            "  [Gate 6 | {:<7} Tiled-Core Fit] {:>7.2}M (Core {:>4.1}%, {}) | State={:>5.2} MiB | {}x({}x{}) -> {:>5.1} KB/s ({:.2}s/step, {:.1}s)",
            tier.to_uppercase(), n_params as f64 / 1e6, trunk_pct, chunk_info, state_mib, k_tiles, bsz, seq, kb_s, dt_s, t0.elapsed().as_secs_f64()
        );
        drop(tr);
        backend::clear_pool();
    }
    println!("  ALL 1-STAGE & 2-STAGE RIGOR & 1.0B SCALE GATES PASSED!");
}
