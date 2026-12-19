#[allow(unused_imports)]
use super::*;

// =============================================================================
// 10. Subcommand 1: `verify` (Rigor Gate: Causality + FD Grad + UTF8-DFA + Streaming)
// =============================================================================

pub fn run_verify() {
    println!("==========================================================================================");
    println!(
        "  ICENet Rigor Gate: Causality (0.00e0) + FP32 Gradcheck + UTF8-DFA + Streaming Skip"
    );
    println!("==========================================================================================");

    backend::set_tf32(false);
    let l = 192usize;
    let bytes_a: Vec<usize> = (0..=l).map(|i| (i * 53 + 29) % 256).collect();
    let mut bytes_b = bytes_a.clone();
    bytes_b[96] = (bytes_b[96] + 113) % 256;

    for (name, mode, arch, fe, dfa) in [
        (
            "FixedStride(K=4)",
            IceRouteMode::FixedStride { k: 4 },
            TrunkArch::FullCausalDtpr,
            false,
            false,
        ),
        (
            "PI-1Stage(3.2B)",
            IceRouteMode::Pi1Stage { target_b: 3.2 },
            TrunkArch::FullCausalDtpr,
            false,
            false,
        ),
        (
            "Raw-Entropy(BLT 3.2b)",
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::FullCausalDtpr,
            false,
            false,
        ),
        (
            "ICENet-1(O(1) MES+DTPR+FE)",
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::ConstantMesDtpr,
            true,
            true,
        ),
        (
            "ICENet-Toll(O(1) MES+DTPR+FE)",
            IceRouteMode::Auto1StageToll {
                h1_bits: 1.65,
                l1_bits: 0.35,
            },
            TrunkArch::ConstantMesDtpr,
            true,
            true,
        ),
        (
            "ICENet-2(O(1) 2-Stage MES+DTPR)",
            IceRouteMode::Auto2StageIso {
                h1_bits: 3.5,
                h2_bits: 9.5,
            },
            TrunkArch::ConstantMesDtpr,
            true,
            true,
        ),
    ] {
        let tr = IceNetTrainer::new(128, 256, 4, 64, mode, arch, fe, 77).with_utf8_dfa(dfa);
        let (la_buf, _, _) = tr.eval_logits_and_routes(&bytes_a[..l]);
        let (lb_buf, _, _) = tr.eval_logits_and_routes(&bytes_b[..l]);
        let la = la_buf.to_vec();
        let lb = lb_buf.to_vec();
        let max_pre: f32 = la[..96 * 256]
            .iter()
            .zip(lb[..96 * 256].iter())
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        let max_post: f32 = la[96 * 256..97 * 256]
            .iter()
            .zip(lb[96 * 256..97 * 256].iter())
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_pre < 1e-5,
            "{} CAUSALITY LEAK! max_pre={:.3e}",
            name,
            max_pre
        );
        assert!(
            max_post > 1e-4,
            "{} sanity fail: max_post={:.3e}",
            name,
            max_post
        );
        println!(
            "  [Causality PASS] {:<32} max_pre = {:.1e}, max_post = {:.3e}",
            name, max_pre, max_post
        );
    }

    // 2. Exact Streaming Trunk-Skip Equivalence vs Parallel Tensor Forward (`max_diff < 1e-4`)
    let tr_stream = IceNetTrainer::new(
        128,
        256,
        4,
        64,
        IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
        TrunkArch::ConstantMesDtpr,
        true,
        77,
    )
    .with_utf8_dfa(true);
    let (lg_par_buf, _, _) = tr_stream.eval_logits_and_routes(&bytes_a[..l]);
    let lg_par = lg_par_buf.to_vec();
    let (lg_skip, trunk_calls, tot_steps) =
        tr_stream.eval_streaming_with_trunk_skip(&bytes_a[..l], true);
    let max_stream_diff = lg_par
        .iter()
        .zip(lg_skip.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);
    let skip_pct = 100.0 * (1.0 - (trunk_calls as f64) / (tot_steps as f64));
    println!(
        "  [Streaming Trunk-Skip PASS] max_diff = {:.2e} | Trunk called {}/{} steps ({:.1}% skipped!)",
        max_stream_diff, trunk_calls, tot_steps, skip_pct
    );
    assert!(
        max_stream_diff < 1e-4,
        "Streaming Trunk-Skip mismatch: {:.3e}",
        max_stream_diff
    );

    // 3. Zero-Fracture 8-State UTF8-DFA Proof
    let ja_sample = "日本の歴史において、江戸時代は約260年間続いた🚀！pub fn eval(&self) -> f32 { 0.0 } — 完全に文字境界のみで発火することを検証します。";
    let mut ja_bytes: Vec<usize> = ja_sample.as_bytes().iter().map(|&b| b as usize).collect();
    while ja_bytes.len() < 256 {
        ja_bytes.push(b' ' as usize);
    }
    let tr_raw = IceNetTrainer::new(
        128,
        256,
        4,
        64,
        IceRouteMode::Auto1StageIso { h1_bits: 0.5 },
        TrunkArch::ConstantMesDtpr,
        true,
        77,
    )
    .with_utf8_dfa(false);
    let tr_dfa = IceNetTrainer::new(
        128,
        256,
        4,
        64,
        IceRouteMode::Auto1StageIso { h1_bits: 0.5 },
        TrunkArch::ConstantMesDtpr,
        true,
        77,
    )
    .with_utf8_dfa(true);
    let (_, r1_raw, _) = tr_raw.eval_logits_and_routes(&ja_bytes[..256]);
    let (_, r1_dfa, _) = tr_dfa.eval_logits_and_routes(&ja_bytes[..256]);
    let slen = ja_sample.len();
    let (_, frac_raw) = format_2stage_utf8(ja_sample, &r1_raw.fired_mask[..slen], None);
    let (_, frac_dfa) = format_2stage_utf8(ja_sample, &r1_dfa.fired_mask[..slen], None);
    println!(
        "  [UTF8-DFA Proof] Raw-Entropy mid-UTF8 fractures = {} -> With UTF8-DFA fractures = {}",
        frac_raw, frac_dfa
    );
    assert_eq!(frac_dfa, 0, "UTF8-DFA produced mid-UTF8 fractures!");

    // 4. IEEE FP32 Central-Difference Gradcheck on O(1) MES+DTPR + FactorEngram + 2-Stage Bridge
    let mut tr_fd = IceNetTrainer::new(
        128,
        256,
        4,
        64,
        IceRouteMode::Auto2StageIso {
            h1_bits: 4.0,
            h2_bits: 8.0,
        },
        TrunkArch::ConstantMesDtpr,
        true,
        55,
    )
    .with_utf8_dfa(true);
    let x_fd = &bytes_a[..64];
    let y_fd = &bytes_a[1..=64];
    tr_fd.zero_grad();
    let _ = tr_fd.forward_backward_batched_accum(x_fd, y_fd, 1, 64, 1.0);

    // Note: forward_backward_batched_accum includes main CE + AUX_LOSS_WEIGHT * Stage1_aux_CE + AUX_LOSS_WEIGHT * Stage2_aux_CE.
    // Parameters downstream of `s2_norm` (`factor_scale`, `d_dict`, `qaks_w` on L1, `gloc_w` on L2, `coarse_scale2`) only affect main CE!
    let eval_main_ce_f64 = |tr: &IceNetTrainer| -> f64 {
        let (lg_buf, _, _) = tr.eval_logits_and_routes(x_fd);
        let lg = lg_buf.to_vec();
        let mut sum = 0.0f64;
        for t in 0..64 {
            let row = &lg[t * 256..(t + 1) * 256];
            let mx = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
            let lse = mx
                + row
                    .iter()
                    .map(|&v| ((v as f64) - mx).exp())
                    .sum::<f64>()
                    .ln();
            sum += lse - (row[y_fd[t]] as f64);
        }
        sum / 64.0
    };

    let eps = 4e-3f32;
    // Check `factor_scale`, `coarse_scale2`, `L1 qaks_w`, `L2 gloc_w`
    {
        let g_fs = tr_fd.g_factor_scale.to_vec();
        let orig = tr_fd.factor_scale.to_vec();
        for &idx in &[0usize, 13] {
            let mut pp = orig.clone();
            pp[idx] += eps;
            tr_fd.factor_scale = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_fd);
            let mut pm = orig.clone();
            pm[idx] -= eps;
            tr_fd.factor_scale = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_fd);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_fs[idx] - g_fd).abs();
            println!(
                "  [FD FactorEngram scale[{}]] analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}",
                idx, g_fs[idx], g_fd, err
            );
            assert!(err < 1e-3, "FactorEngram grad mismatch: {:.3e}", err);
        }
        tr_fd.factor_scale = Buf::from_slice(&orig);
    }
    {
        let g_cs2 = tr_fd.g_coarse_scale2.to_vec();
        let orig = tr_fd.coarse_scale2.to_vec();
        for &idx in &[0usize, 19] {
            let mut pp = orig.clone();
            pp[idx] += eps;
            tr_fd.coarse_scale2 = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_fd);
            let mut pm = orig.clone();
            pm[idx] -= eps;
            tr_fd.coarse_scale2 = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_fd);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_cs2[idx] - g_fd).abs();
            println!(
                "  [FD Stage2 Bridge[{}]]      analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}",
                idx, g_cs2[idx], g_fd, err
            );
            assert!(
                err < 1e-3,
                "Stage2 coarse_scale2 grad mismatch: {:.3e}",
                err
            );
        }
        tr_fd.coarse_scale2 = Buf::from_slice(&orig);
    }
    {
        let g_qk = tr_fd.g_trunk[1].qaks_w.to_vec();
        let orig = tr_fd.trunk_blocks[1].qaks_w.to_vec();
        for &idx in &[0usize, 37] {
            let mut pp = orig.clone();
            pp[idx] += eps;
            tr_fd.trunk_blocks[1].qaks_w = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_fd);
            let mut pm = orig.clone();
            pm[idx] -= eps;
            tr_fd.trunk_blocks[1].qaks_w = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_fd);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_qk[idx] - g_fd).abs();
            println!(
                "  [FD L1 Dyn-QAKS[{}]]        analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}",
                idx, g_qk[idx], g_fd, err
            );
            assert!(err < 1e-3, "L1 Dyn-QAKS grad mismatch: {:.3e}", err);
        }
        tr_fd.trunk_blocks[1].qaks_w = Buf::from_slice(&orig);
    }
    {
        let g_gl = tr_fd.g_trunk[2].gloc_w.to_vec();
        let orig = tr_fd.trunk_blocks[2].gloc_w.to_vec();
        let eps_mes = 1e-2f32;
        for &idx in &[0usize, 17] {
            let mut pp = orig.clone();
            pp[idx] += eps_mes;
            tr_fd.trunk_blocks[2].gloc_w = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_fd);
            let mut pm = orig.clone();
            pm[idx] -= eps_mes;
            tr_fd.trunk_blocks[2].gloc_w = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_fd);
            let g_fd = ((lp - lm) / (2.0 * eps_mes as f64)) as f32;
            let err = (g_gl[idx] - g_fd).abs();
            println!(
                "  [FD L2 MES-LSE-Gate[{}]]    analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}",
                idx, g_gl[idx], g_fd, err
            );
            assert!(err < 5e-3, "L2 MES-KV LSE gate grad mismatch: {:.3e}", err);
        }
        tr_fd.trunk_blocks[2].gloc_w = Buf::from_slice(&orig);
    }

    // 5. Deep Multi-Layer (n_trunk = 6) Causality + FP32 Central-Difference Gradcheck (1-Stage & 2-Stage)
    {
        let mut tr_d6 = IceNetTrainer::new_with_depth(
            128,
            256,
            6,
            4,
            64,
            IceRouteMode::Auto2StageIso {
                h1_bits: 4.0,
                h2_bits: 8.0,
            },
            TrunkArch::ConstantMesDtpr,
            false,
            99,
        )
        .with_utf8_dfa(true);
        let (la6, _, _) = tr_d6.eval_logits_and_routes(&bytes_a[..l]);
        let (lb6, _, _) = tr_d6.eval_logits_and_routes(&bytes_b[..l]);
        let va6 = la6.to_vec();
        let vb6 = lb6.to_vec();
        let max_pre6 = va6[..96 * 256]
            .iter()
            .zip(&vb6[..96 * 256])
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_pre6 < 1e-5,
            "6L 2-Stage causality leak: {:.3e}",
            max_pre6
        );

        tr_d6.zero_grad();
        let _ = tr_d6.forward_backward_batched_accum(x_fd, y_fd, 1, 64, 1.0);
        let g_l5 = tr_d6.g_trunk[5].v_res_alpha.to_vec();
        let orig_l5 = tr_d6.trunk_blocks[5].v_res_alpha.to_vec();
        for &idx in &[0usize, 11] {
            let mut pp = orig_l5.clone();
            pp[idx] += eps;
            tr_d6.trunk_blocks[5].v_res_alpha = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_d6);
            let mut pm = orig_l5.clone();
            pm[idx] -= eps;
            tr_d6.trunk_blocks[5].v_res_alpha = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_d6);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_l5[idx] - g_fd).abs();
            println!(
                "  [FD 6L-2Stage L5 v_res[{}]] analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}",
                idx, g_l5[idx], g_fd, err
            );
            assert!(err < 1e-3, "6L L5 v_res_alpha grad mismatch: {:.3e}", err);
        }
        tr_d6.trunk_blocks[5].v_res_alpha = Buf::from_slice(&orig_l5);
    }

    // 6. Symmetric Hourglass (`2 Front @ M1 -> 2 Core @ M2 -> 2 Back @ M1`) + 4-Slot Dechunk + 2-Layer Decoder
    {
        let mut tr_hg = IceNetTrainer::new_configured(
            128,
            256,
            6,
            4,
            32,
            4,
            2,
            16384,
            Some((2, 2)),
            IceRouteMode::Auto2StageIso {
                h1_bits: 3.6,
                h2_bits: 7.5,
            },
            TrunkArch::ConstantMesDtpr,
            false,
            123,
        )
        .with_utf8_dfa(true)
        .with_decoupled_aux(true);

        let (la_hg, _, _) = tr_hg.eval_logits_and_routes(&bytes_a[..l]);
        let (lb_hg, _, _) = tr_hg.eval_logits_and_routes(&bytes_b[..l]);
        let va_hg = la_hg.to_vec();
        let vb_hg = lb_hg.to_vec();
        let max_pre_hg = va_hg[..96 * 256]
            .iter()
            .zip(&vb_hg[..96 * 256])
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        println!(
            "  [Causality ICENet-HG 2+2+2 + 4Slot + 2Dec] max_pre = {:.3e}",
            max_pre_hg
        );
        assert!(
            max_pre_hg < 1e-5,
            "ICENet-HG causality leak: {:.3e}",
            max_pre_hg
        );

        // Parallel vs 1-Byte Streaming Trunk-Skip Equivalence
        let sub_s = &bytes_a[..48];
        let (par_lg, _, _) = tr_hg.eval_logits_and_routes(sub_s);
        let par_v = par_lg.to_vec();
        let (str_v, t_calls, _) = tr_hg.eval_streaming_with_trunk_skip(sub_s, true);
        let max_stream_diff = par_v
            .iter()
            .zip(str_v.iter())
            .map(|(a, c)| (a - c).abs())
            .fold(0.0f32, f32::max);
        println!(
            "  [StreamSkip ICENet-HG 4Slot+2Dec]          max_diff = {:.3e} (Trunk calls {}/48)",
            max_stream_diff, t_calls
        );
        assert!(
            max_stream_diff < 5e-5,
            "ICENet-HG streaming equivalence mismatch: {:.3e}",
            max_stream_diff
        );

        // IEEE FP32 Central-Difference Gradcheck on 4-Slot `w_down`, 2nd Decoder Layer, Core `L3` (`M2`), and Back `L5` (`M1`)
        tr_hg.zero_grad();
        let _ = tr_hg.forward_backward_batched_accum(x_fd, y_fd, 1, 64, 1.0);

        // 6a. 4-Slot `w_down` across distinct sub-slots (row 0 = slot 0, row 128 = slot 1, row 256 = slot 2)
        let g_wd = tr_hg.g_w_down.to_vec();
        let orig_wd = tr_hg.w_down.to_vec();
        for &idx in &[5usize, 128 * 256 + 7, 256 * 256 + 11] {
            let mut pp = orig_wd.clone();
            pp[idx] += eps;
            tr_hg.w_down = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_hg);
            let mut pm = orig_wd.clone();
            pm[idx] -= eps;
            tr_hg.w_down = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_hg);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_wd[idx] - g_fd).abs();
            println!(
                "  [FD HG 4Slot w_down[{}]]  analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}",
                idx, g_wd[idx], g_fd, err
            );
            assert!(
                err < 1e-3,
                "HG 4-Slot w_down grad mismatch at {}: {:.3e}",
                idx,
                err
            );
        }
        tr_hg.w_down = Buf::from_slice(&orig_wd);

        // 6b. 2nd Byte Decoder Layer (`extra_dec_blocks[0].engram_gate`)
        let g_ed = tr_hg.g_extra_dec[0].engram_gate.to_vec();
        let orig_ed = tr_hg.extra_dec_blocks[0].engram_gate.to_vec();
        for &idx in &[0usize, 17] {
            let mut pp = orig_ed.clone();
            pp[idx] += eps;
            tr_hg.extra_dec_blocks[0].engram_gate = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_hg);
            let mut pm = orig_ed.clone();
            pm[idx] -= eps;
            tr_hg.extra_dec_blocks[0].engram_gate = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_hg);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_ed[idx] - g_fd).abs();
            println!(
                "  [FD HG Dec2 eg_gate[{}]]     analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}",
                idx, g_ed[idx], g_fd, err
            );
            assert!(
                err < 1e-3,
                "HG extra_dec_blocks[0] grad mismatch: {:.3e}",
                err
            );
        }
        tr_hg.extra_dec_blocks[0].engram_gate = Buf::from_slice(&orig_ed);

        // 6c. Hourglass Core `L3` (`M2`) & Back `L5` (`M1` after unpooling)
        for &layer_i in &[3usize, 5usize] {
            let g_vr = tr_hg.g_trunk[layer_i].v_res_alpha.to_vec();
            let orig_vr = tr_hg.trunk_blocks[layer_i].v_res_alpha.to_vec();
            let mut pp = orig_vr.clone();
            pp[3] += eps;
            tr_hg.trunk_blocks[layer_i].v_res_alpha = Buf::from_slice(&pp);
            let lp = eval_main_ce_f64(&tr_hg);
            let mut pm = orig_vr.clone();
            pm[3] -= eps;
            tr_hg.trunk_blocks[layer_i].v_res_alpha = Buf::from_slice(&pm);
            let lm = eval_main_ce_f64(&tr_hg);
            let g_fd = ((lp - lm) / (2.0 * eps as f64)) as f32;
            let err = (g_vr[3] - g_fd).abs();
            println!(
                "  [FD HG L{} v_res[3]]         analytic={:+.5e}, fd={:+.5e}, abs_err={:.2e}",
                layer_i, g_vr[3], g_fd, err
            );
            assert!(
                err < 1e-3,
                "HG L{} v_res_alpha grad mismatch: {:.3e}",
                layer_i,
                err
            );
            tr_hg.trunk_blocks[layer_i].v_res_alpha = Buf::from_slice(&orig_vr);
        }
    }

    backend::set_tf32(true);
    println!("==========================================================================================");
    println!("  ALL ICENET RIGOR CHECKS PASSED!");
    println!("==========================================================================================");
}

// =============================================================================
// 11. Subcommand 2: `arena-chunking` (Unified Baselines + Noise Immunity Arena)
// =============================================================================

pub fn run_arena_chunking(args: &[String]) {
    let mut seconds: f64 = 60.0;
    let mut noisy_seconds: f64 = 45.0;
    let mut batch: usize = 4;
    let mut byte_seq: usize = 1024;
    let lr: f32 = 6e-4;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--seconds" if i + 1 < args.len() => {
                seconds = args[i + 1].parse().unwrap_or(60.0);
                i += 2;
            }
            "--noisy-seconds" if i + 1 < args.len() => {
                noisy_seconds = args[i + 1].parse().unwrap_or(45.0);
                i += 2;
            }
            "--batch" if i + 1 < args.len() => {
                batch = args[i + 1].parse().unwrap_or(4);
                i += 2;
            }
            "--byte-seq" if i + 1 < args.len() => {
                byte_seq = args[i + 1].parse().unwrap_or(1024);
                i += 2;
            }
            _ => {
                i += 1;
            }
        }
    }

    println!("==========================================================================================");
    println!(
        "  EXP 1: UNIFIED CHUNKING & NOISE IMMUNITY ARENA (~37.3M Iso-Param | {:.0}s Wall-Clock)",
        seconds
    );
    println!(
        "  Backend: {} | B={} byte_seq={}",
        backend::backend_name(),
        batch,
        byte_seq
    );
    println!("==========================================================================================");

    let corp = MultilingualCorpus::load(1792);
    let bpe_seq = ((((byte_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();

    struct Row {
        name: String,
        params: usize,
        steps: usize,
        kb_s: f64,
        state_kb: f64,
        m: FullEvalMetrics,
    }
    let mut rows: Vec<Row> = Vec::new();

    // 1. Static BPE-32K Baseline (512d 8L FC+DTPR = 37.25M)
    {
        let label = "BPE-32K (8L 512d FC+DTPR)";
        let mut tr =
            BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
        let params = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; batch * bpe_seq];
        let mut y_b = vec![0usize; batch * bpe_seq];
        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut bytes_equiv = 0.0f64;
        while t0.elapsed().as_secs_f64() < seconds {
            let frac = (t0.elapsed().as_secs_f64() / seconds).clamp(0.0, 1.0);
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
        }
        backend::sync();
        let kb_s = bytes_equiv / (1024.0 * t0.elapsed().as_secs_f64());
        let m = eval_bpe_full(&tr, &corp);
        let state_kb = tr.active_state_kv_bytes(bpe_seq) as f64 / 1024.0;
        println!(
            "  [{:<28}] {:.2}M | {:>4} st | {:>5.1} KB/s | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | NoiseB/C={:.2}",
            label, params as f64 / 1e6, steps, kb_s, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo, m.c1_b64_noise
        );
        rows.push(Row {
            name: label.into(),
            params,
            steps,
            kb_s,
            state_kb,
            m,
        });
    }

    // 2..7. Byte-Level Chunking Models (~37.3M Iso-Param)
    let configs = [
        (
            "Fixed-K=4 (MegaByte-style)",
            IceRouteMode::FixedStride { k: 4 },
            TrunkArch::FullCausalDtpr,
            false,
            false,
        ),
        (
            "PI-Fixed r=3.2B (H-Net-style)",
            IceRouteMode::Pi1Stage { target_b: 3.2 },
            TrunkArch::FullCausalDtpr,
            false,
            false,
        ),
        (
            "Raw-Entropy H*=3.2b (BLT)",
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::FullCausalDtpr,
            false,
            false,
        ),
        (
            "ICENet-1 (FC+DTPR, Iso+DFA)",
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::FullCausalDtpr,
            false,
            true,
        ),
        (
            "ICENet-1 (O(1) MES+DTPR)",
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::ConstantMesDtpr,
            false,
            true,
        ),
        (
            "ICENet-Toll (O(1) MES+DTPR)",
            IceRouteMode::Auto1StageToll {
                h1_bits: 2.45,
                l1_bits: 0.35,
            },
            TrunkArch::ConstantMesDtpr,
            false,
            true,
        ),
    ];

    for (label, mode, arch, fe, dfa) in configs {
        let mut tr = IceNetTrainer::new(384, 768, 12, 64, mode, arch, fe, 42).with_utf8_dfa(dfa);
        let params = tr.num_params();
        let mut rng = Rng::new(2026);
        let mut x_batch = vec![0usize; batch * byte_seq];
        let mut y_batch = vec![0usize; batch * byte_seq];
        let is_toll = mode.toll1().is_some();

        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        while t0.elapsed().as_secs_f64() < seconds {
            let frac = (t0.elapsed().as_secs_f64() / seconds).clamp(0.0, 1.0);
            tr.toll_warmup_frac = frac as f32;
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
                // For Toll router online MDL gain calibration, expose 8% tiny 128B binary/Base64 spans
                if is_toll && (rng.next_u64() % 100) < 8 {
                    const B64_C: &[u8; 64] =
                        b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
                    let use_b64 = (bi % 2) == 1;
                    let p_off = 128 + ((rng.next_u64() as usize) % (byte_seq - 288));
                    for k in 0..128 {
                        let rb = if use_b64 {
                            B64_C[(rng.next_u64() as usize) & 63] as usize
                        } else {
                            (rng.next_u64() as usize) & 0xFF
                        };
                        x_batch[dst + p_off + k] = rb;
                        if k > 0 {
                            y_batch[dst + p_off + k - 1] = rb;
                        }
                    }
                }
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += batch * byte_seq;
        }
        backend::sync();
        let kb_s = (bytes_seen as f64) / (1024.0 * t0.elapsed().as_secs_f64());
        let m = eval_icenet_full(&tr, &corp);
        let state_kb = tr.active_state_kv_bytes(byte_seq, m.c1_en, m.c2_all) as f64 / 1024.0;
        println!(
            "  [{:<28}] {:.2}M | {:>4} st | {:>5.1} KB/s | All={:.4} (EN={:.4} JA={:.4} Rust={:.4} Typo={:.4}) | UTF8_Frac={} | BinNoise={:.2}B B64={:.2}B",
            label, params as f64 / 1e6, steps, kb_s, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.bpb_typo,
            m.ja_fractures, m.c1_bin_noise, m.c1_b64_noise
        );
        rows.push(Row {
            name: label.into(),
            params,
            steps,
            kb_s,
            state_kb,
            m,
        });
    }

    println!("\n==========================================================================================");
    println!(
        "  PART A: CLEAN MULTILINGUAL + TYPO + NOISE PROBE SUMMARY ({:.0}s Equal Wall-Clock)",
        seconds
    );
    println!(
        "  {:<29} | {:>6} | {:>6} | {:>7} | {:>7} | {:>7} | {:>7} | {:>7} | {:>5} | {:>10}",
        "Model",
        "Params",
        "KB/s",
        "BPB_All",
        "BPB_EN",
        "BPB_JA",
        "BPB_Cod",
        "TypoBPB",
        "Frac",
        "Bin/B64 B"
    );
    for r in &rows {
        println!(
            "  {:<29} | {:>5.2}M | {:>6.1} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>7.4} | {:>5} | {:>4.2}/{:<4.2}",
            r.name, r.params as f64 / 1e6, r.kb_s, r.m.bpb_all, r.m.bpb_en, r.m.bpb_ja, r.m.bpb_code,
            r.m.bpb_typo, r.m.ja_fractures, r.m.c1_bin_noise, r.m.c1_b64_noise
        );
    }

    // PART B: Noisy Real-World Web/Log Stream Stress Test (30% of batches carry 640B high-entropy binary/Base64 dumps)
    println!("\n==========================================================================================");
    println!(
        "  PART B: NOISY STREAM STRESS TEST (30% High-Entropy Batches | {:.0}s Equal Wall-Clock)",
        noisy_seconds
    );
    println!("==========================================================================================");

    struct NoisyRow {
        name: String,
        steps: usize,
        kb_s: f64,
        avg_m1: f32,
        clean_bpb: f64,
        bin_bpc: f32,
        b64_bpc: f32,
        noise_trunk_pct: f32,
    }
    let mut noisy_rows: Vec<NoisyRow> = Vec::new();
    const B64_TAB: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

    for (label, mode, dfa) in [
        (
            "PI-Fixed r=3.2B (H-Net-style)",
            IceRouteMode::Pi1Stage { target_b: 3.2 },
            false,
        ),
        (
            "Raw-Entropy H*=3.2b (BLT)",
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            false,
        ),
        (
            "ICENet-1 (Iso+DFA, No Toll)",
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            true,
        ),
        (
            "ICENet-Toll (O(1) Toll+DFA)",
            IceRouteMode::Auto1StageToll {
                h1_bits: 2.45,
                l1_bits: 0.35,
            },
            true,
        ),
    ] {
        let mut tr = IceNetTrainer::new(
            384,
            768,
            12,
            64,
            mode,
            TrunkArch::ConstantMesDtpr,
            false,
            42,
        )
        .with_utf8_dfa(dfa);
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
                let max_st = src.len().saturating_sub(byte_seq + 2);
                let off = (rng.next_u64() as usize) % max_st;
                let dst = bi * byte_seq;
                for j in 0..byte_seq {
                    x_batch[dst + j] = src[off + j] as usize;
                    y_batch[dst + j] = src[off + j + 1] as usize;
                }
                if noisy_batch {
                    let is_b64 = (bi % 2) == 1;
                    let n_off = 128;
                    let n_len = 768.min(byte_seq - 160);
                    for k in 0..n_len {
                        let nb = if is_b64 {
                            B64_TAB[(rng.next_u64() as usize) & 63] as usize
                        } else {
                            (rng.next_u64() as usize) & 0xFF
                        };
                        x_batch[dst + n_off + k] = nb;
                        if k > 0 {
                            y_batch[dst + n_off + k - 1] = nb;
                        }
                    }
                }
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_batch, &y_batch, batch, byte_seq, 1.0);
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
            "  [Noisy {:<24}] {:>4} st | {:>5.1} KB/s | AvgM1={:>5.1} | CleanBPB={:.4} | Bin={:.2}B B64={:.2}B (NoiseTrunk={:.1}%)",
            label, steps, kb_s, avg_m1, m.bpb_all, m.c1_bin_noise, m.c1_b64_noise, m.noise_trunk_call_pct
        );
        noisy_rows.push(NoisyRow {
            name: label.into(),
            steps,
            kb_s,
            avg_m1,
            clean_bpb: m.bpb_all,
            bin_bpc: m.c1_bin_noise,
            b64_bpc: m.c1_b64_noise,
            noise_trunk_pct: m.noise_trunk_call_pct,
        });
    }

    // Write structured JSON artifact
    let _ = fs::create_dir_all("experiments/icenet_paper");
    let mut j = String::from("{\n  \"experiment\": \"arena_chunking\",\n  \"clean_arena\": [\n");
    for (idx, r) in rows.iter().enumerate() {
        j.push_str(&format!(
            "    {{\"name\": \"{}\", \"params\": {}, \"steps\": {}, \"kb_s\": {:.2}, \"state_kb\": {:.2}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"bpb_typo\": {:.5}, \"delta_typo\": {:.5}, \"c1_en\": {:.3}, \"c1_ja\": {:.3}, \"c1_code\": {:.3}, \"ja_fractures\": {}, \"c1_bin_noise\": {:.3}, \"c1_b64_noise\": {:.3}, \"noise_trunk_call_pct\": {:.2}}}{}\n",
            r.name, r.params, r.steps, r.kb_s, r.state_kb, r.m.bpb_all, r.m.bpb_en, r.m.bpb_ja, r.m.bpb_code,
            r.m.bpb_typo, r.m.delta_typo, r.m.c1_en, r.m.c1_ja, r.m.c1_code, r.m.ja_fractures,
            r.m.c1_bin_noise, r.m.c1_b64_noise, r.m.noise_trunk_call_pct,
            if idx + 1 < rows.len() { "," } else { "" }
        ));
    }
    j.push_str("  ],\n  \"noisy_stream_arena\": [\n");
    for (idx, r) in noisy_rows.iter().enumerate() {
        j.push_str(&format!(
            "    {{\"name\": \"{}\", \"steps\": {}, \"kb_s\": {:.2}, \"avg_m1\": {:.2}, \"clean_bpb\": {:.5}, \"bin_bpc\": {:.3}, \"b64_bpc\": {:.3}, \"noise_trunk_pct\": {:.2}}}{}\n",
            r.name, r.steps, r.kb_s, r.avg_m1, r.clean_bpb, r.bin_bpc, r.b64_bpc, r.noise_trunk_pct,
            if idx + 1 < noisy_rows.len() { "," } else { "" }
        ));
    }
    j.push_str("  ]\n}\n");
    fs::write("experiments/icenet_paper/exp1_chunking_noise.json", j).expect("write exp1 json");
    println!("  Saved -> experiments/icenet_paper/exp1_chunking_noise.json");
}

// =============================================================================
// 12. Subcommand 3: `arena-longctx` (O(1) Memory/Speed Scaling + T=8192 Crossover)
// =============================================================================

pub fn run_arena_longctx(args: &[String]) {
    let mut seconds: f64 = 75.0;
    let mut i = 0;
    while i < args.len() {
        if args[i].as_str() == "--seconds" && i + 1 < args.len() {
            seconds = args[i + 1].parse().unwrap_or(75.0);
            i += 2;
        } else {
            i += 1;
        }
    }

    println!("==========================================================================================");
    println!("  EXP 2: O(1) CONSTANT-MEMORY SCALING (T = 1K..16K) & T=8192 LONG-CONTEXT ARENA");
    println!("==========================================================================================");

    let corp = MultilingualCorpus::load(4096);
    let en_tr = corp.en_train.as_bytes();
    let ja_tr = corp.ja_train.as_bytes();
    let cd_tr = corp.code_train.as_bytes();

    // Part A: Training Step Throughput (UTF8-KB/s) & Runtime State+KV Memory (MiB) across T = 1024..16384 (B=1)
    println!(
        "  PART A: THROUGHPUT (UTF8-KB/s) & RUNTIME STATE+KV MEMORY (MiB) vs SEQUENCE LENGTH (B=1)"
    );
    println!(
        "  {:>6} | {:>18} | {:>18} | {:>18} | {:>18}",
        "Bytes", "BPE-32K (FC)", "ICENet-1 (FC)", "ICENet-1 (O(1))", "ICENet-2 (O(1))"
    );

    let bpe_fc = BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
    let ice1_fc = IceNetTrainer::new(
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
    let ice1_o1 = IceNetTrainer::new(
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
    let ice2_o1 = IceNetTrainer::new(
        384,
        768,
        12,
        64,
        IceRouteMode::Auto2StageIso {
            h1_bits: 3.5,
            h2_bits: 9.5,
        },
        TrunkArch::ConstantMesDtpr,
        false,
        42,
    )
    .with_utf8_dfa(true);

    let mut scale_json = Vec::new();

    for &t_bytes in &[1024usize, 2048, 4096, 8192, 16384] {
        let bpe_t = ((((t_bytes as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(128);
        let x_bpe: Vec<usize> = corp.en_bpe[..bpe_t].to_vec();
        let y_bpe: Vec<usize> = corp.en_bpe[1..=bpe_t].to_vec();
        let x_raw: Vec<usize> = en_tr[..t_bytes].iter().map(|&b| b as usize).collect();
        let y_raw: Vec<usize> = en_tr[1..=t_bytes].iter().map(|&b| b as usize).collect();

        // Benchmark fwd+bwd training step speed (6 timed iters after 2 warmup)
        let bench_bpe = || -> f64 {
            let mut m =
                BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
            for _ in 0..2 {
                m.zero_grad();
                m.forward_backward_batched_accum(&x_bpe, &y_bpe, 1, bpe_t, 1.0);
            }
            backend::sync();
            let t0 = Instant::now();
            let reps = if t_bytes >= 8192 { 5 } else { 8 };
            for _ in 0..reps {
                m.zero_grad();
                m.forward_backward_batched_accum(&x_bpe, &y_bpe, 1, bpe_t, 1.0);
            }
            backend::sync();
            ((t_bytes * reps) as f64) / (1024.0 * t0.elapsed().as_secs_f64())
        };
        let bench_ice = |mode: IceRouteMode, arch: TrunkArch| -> f64 {
            let mut m =
                IceNetTrainer::new(384, 768, 12, 64, mode, arch, false, 42).with_utf8_dfa(true);
            // Set realistic trained chunk fire threshold by scaling w_aux slightly or using natural text
            for _ in 0..2 {
                m.zero_grad();
                m.forward_backward_batched_accum(&x_raw, &y_raw, 1, t_bytes, 1.0);
            }
            backend::sync();
            let t0 = Instant::now();
            let reps = if t_bytes >= 8192 { 5 } else { 8 };
            for _ in 0..reps {
                m.zero_grad();
                m.forward_backward_batched_accum(&x_raw, &y_raw, 1, t_bytes, 1.0);
            }
            backend::sync();
            ((t_bytes * reps) as f64) / (1024.0 * t0.elapsed().as_secs_f64())
        };

        let kbs_bpe = bench_bpe();
        let kbs_i1_fc = bench_ice(
            IceRouteMode::Pi1Stage { target_b: 3.2 },
            TrunkArch::FullCausalDtpr,
        );
        let kbs_i1_o1 = bench_ice(
            IceRouteMode::Pi1Stage { target_b: 3.2 },
            TrunkArch::ConstantMesDtpr,
        );
        // Measure 2-stage O(1) at steady-state ~3.4B -> ~10.2B chunk density:
        // At initialization uniform logits give 8.0 bits/byte; run 25 quick steps on text first so router reaches natural ~3.4->10.2B density!
        let kbs_i2_o1 = {
            let mut m = IceNetTrainer::new(
                384,
                768,
                12,
                64,
                IceRouteMode::Auto2StageIso {
                    h1_bits: 3.5,
                    h2_bits: 9.5,
                },
                TrunkArch::ConstantMesDtpr,
                false,
                42,
            )
            .with_utf8_dfa(true);
            for st in 0..25 {
                let off = (st * 512) % (en_tr.len() - 1026);
                let xw: Vec<usize> = en_tr[off..off + 1024].iter().map(|&b| b as usize).collect();
                let yw: Vec<usize> = en_tr[off + 1..off + 1025]
                    .iter()
                    .map(|&b| b as usize)
                    .collect();
                m.zero_grad();
                m.forward_backward_batched_accum(&xw, &yw, 1, 1024, 1.0);
                m.step_opt(8e-4, 0.05, 1.0, 1.0);
            }
            for _ in 0..2 {
                m.zero_grad();
                m.forward_backward_batched_accum(&x_raw, &y_raw, 1, t_bytes, 1.0);
            }
            backend::sync();
            let t0 = Instant::now();
            let reps = if t_bytes >= 8192 { 5 } else { 8 };
            for _ in 0..reps {
                m.zero_grad();
                m.forward_backward_batched_accum(&x_raw, &y_raw, 1, t_bytes, 1.0);
            }
            backend::sync();
            ((t_bytes * reps) as f64) / (1024.0 * t0.elapsed().as_secs_f64())
        };

        let mb_bpe = bpe_fc.active_state_kv_bytes(bpe_t) as f64 / (1024.0 * 1024.0);
        let mb_i1_fc = ice1_fc.active_state_kv_bytes(t_bytes, 3.2, 3.2) as f64 / (1024.0 * 1024.0);
        let mb_i1_o1 = ice1_o1.active_state_kv_bytes(t_bytes, 3.2, 3.2) as f64 / (1024.0 * 1024.0);
        let mb_i2_o1 = ice2_o1.active_state_kv_bytes(t_bytes, 3.4, 10.2) as f64 / (1024.0 * 1024.0);

        println!(
            "  {:>6} | {:>6.1}KB ({:>5.2}MB) | {:>6.1}KB ({:>5.2}MB) | {:>6.1}KB ({:>5.2}MB) | {:>6.1}KB ({:>5.2}MB)",
            t_bytes, kbs_bpe, mb_bpe, kbs_i1_fc, mb_i1_fc, kbs_i1_o1, mb_i1_o1, kbs_i2_o1, mb_i2_o1
        );
        scale_json.push(format!(
            "    {{\"t_bytes\": {}, \"bpe_fc_kbs\": {:.2}, \"bpe_fc_mb\": {:.3}, \"ice1_fc_kbs\": {:.2}, \"ice1_fc_mb\": {:.3}, \"ice1_o1_kbs\": {:.2}, \"ice1_o1_mb\": {:.3}, \"ice2_o1_kbs\": {:.2}, \"ice2_o1_mb\": {:.3}}}",
            t_bytes, kbs_bpe, mb_bpe, kbs_i1_fc, mb_i1_fc, kbs_i1_o1, mb_i1_o1, kbs_i2_o1, mb_i2_o1
        ));
    }

    // Part B: Long-Context T = 8192 Equal Wall-Clock Training Arena (B = 1, T = 8192 bytes)
    let long_seq = 8192usize;
    let long_bpe_seq =
        ((((long_seq as f64) / corp.mean_bpt).round() as usize + 31) / 64 * 64).max(256);
    println!("\n==========================================================================================");
    println!(
        "  PART B: LONG-CONTEXT T=8192 EQUAL WALL-CLOCK ARENA ({:.0}s/model | B=1, T=8192B)",
        seconds
    );
    println!("==========================================================================================");

    let mut long_json = Vec::new();
    let lr = 6e-4f32;

    // 1. BPE-32K (FC+DTPR) at T=8192B (bpe_seq ~ 3392)
    {
        let label = "BPE-32K (8L FC+DTPR)";
        let mut tr =
            BpeBaselineTrainer::new(corp.vocab_bpe, 512, 8, 8, TrunkArch::FullCausalDtpr, 42);
        let mut rng = Rng::new(2026);
        let mut x_b = vec![0usize; long_bpe_seq];
        let mut y_b = vec![0usize; long_bpe_seq];
        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut bytes_equiv = 0.0f64;
        while t0.elapsed().as_secs_f64() < seconds {
            let frac = (t0.elapsed().as_secs_f64() / seconds).clamp(0.0, 1.0);
            let pick = (rng.next_u64() % 100) as usize;
            let (src_ids, bpt) = if pick < 50 {
                (&corp.en_bpe, corp.en_bpt)
            } else if pick < 80 {
                (&corp.ja_bpe, corp.ja_bpt)
            } else {
                (&corp.cd_bpe, corp.cd_bpt)
            };
            let max_st = src_ids.len().saturating_sub(long_bpe_seq + 2);
            let off = (rng.next_u64() as usize) % max_st;
            x_b.copy_from_slice(&src_ids[off..off + long_bpe_seq]);
            y_b.copy_from_slice(&src_ids[off + 1..off + 1 + long_bpe_seq]);
            bytes_equiv += (long_bpe_seq as f64) * bpt;
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_b, &y_b, 1, long_bpe_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
        }
        backend::sync();
        let kb_s = bytes_equiv / (1024.0 * t0.elapsed().as_secs_f64());
        let m = eval_bpe_full(&tr, &corp);
        let mem_mb = tr.active_state_kv_bytes(long_bpe_seq) as f64 / (1024.0 * 1024.0);
        println!(
            "  [{:<28}] {:>4} st | {:>6.1} KB/s | Mem={:>5.2}MB | All={:.4} (EN={:.4} JA={:.4} Rust={:.4})",
            label, steps, kb_s, mem_mb, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code
        );
        long_json.push(format!(
            "    {{\"name\": \"{}\", \"steps\": {}, \"kb_s\": {:.2}, \"state_mb\": {:.3}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}}}",
            label, steps, kb_s, mem_mb, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code
        ));
    }

    for (label, mode, arch) in [
        (
            "ICENet-1 (FC+DTPR)",
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::FullCausalDtpr,
        ),
        (
            "ICENet-1 (O(1) MES+DTPR)",
            IceRouteMode::Auto1StageIso { h1_bits: 3.2 },
            TrunkArch::ConstantMesDtpr,
        ),
        (
            "ICENet-2 (O(1) MES+DTPR)",
            IceRouteMode::Auto2StageIso {
                h1_bits: 3.5,
                h2_bits: 9.5,
            },
            TrunkArch::ConstantMesDtpr,
        ),
    ] {
        let mut tr =
            IceNetTrainer::new(384, 768, 12, 64, mode, arch, false, 42).with_utf8_dfa(true);
        let mut rng = Rng::new(2026);
        let mut x_raw = vec![0usize; long_seq];
        let mut y_raw = vec![0usize; long_seq];
        let t0 = Instant::now();
        let mut steps = 0usize;
        let mut bytes_seen = 0usize;
        while t0.elapsed().as_secs_f64() < seconds {
            let frac = (t0.elapsed().as_secs_f64() / seconds).clamp(0.0, 1.0);
            let pick = (rng.next_u64() % 100) as usize;
            let src = if pick < 50 {
                en_tr
            } else if pick < 80 {
                ja_tr
            } else {
                cd_tr
            };
            let max_st = src.len().saturating_sub(long_seq + 2);
            let off = (rng.next_u64() as usize) % max_st;
            for j in 0..long_seq {
                x_raw[j] = src[off + j] as usize;
                y_raw[j] = src[off + j + 1] as usize;
            }
            tr.zero_grad();
            let _ = tr.forward_backward_batched_accum(&x_raw, &y_raw, 1, long_seq, 1.0);
            tr.step_opt(cosine_lr_time(frac, lr), 0.05, 1.0, 1.0);
            steps += 1;
            bytes_seen += long_seq;
        }
        backend::sync();
        let kb_s = (bytes_seen as f64) / (1024.0 * t0.elapsed().as_secs_f64());
        let m = eval_icenet_full(&tr, &corp);
        let mem_mb =
            tr.active_state_kv_bytes(long_seq, m.c1_en, m.c2_all) as f64 / (1024.0 * 1024.0);
        println!(
            "  [{:<28}] {:>4} st | {:>6.1} KB/s | Mem={:>5.2}MB | All={:.4} (EN={:.4} JA={:.4} Rust={:.4}) | C1={:.2}B C2={:.2}B",
            label, steps, kb_s, mem_mb, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.c1_en, m.c2_all
        );
        long_json.push(format!(
            "    {{\"name\": \"{}\", \"steps\": {}, \"kb_s\": {:.2}, \"state_mb\": {:.3}, \"bpb_all\": {:.5}, \"bpb_en\": {:.5}, \"bpb_ja\": {:.5}, \"bpb_code\": {:.5}, \"c1_en\": {:.3}, \"c2_all\": {:.3}}}",
            label, steps, kb_s, mem_mb, m.bpb_all, m.bpb_en, m.bpb_ja, m.bpb_code, m.c1_en, m.c2_all
        ));
    }

    let _ = fs::create_dir_all("experiments/icenet_paper");
    let j = format!(
        "{{\n  \"experiment\": \"arena_longctx\",\n  \"scaling_profile\": [\n{}\n  ],\n  \"t8192_arena\": [\n{}\n  ]\n}}\n",
        scale_json.join(",\n"),
        long_json.join(",\n")
    );
    fs::write("experiments/icenet_paper/exp2_longctx_o1.json", j).expect("write exp2 json");
    println!("  Saved -> experiments/icenet_paper/exp2_longctx_o1.json");
}
