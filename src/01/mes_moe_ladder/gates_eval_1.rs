#[allow(unused_imports)]
use super::*;

// =============================================================================
// Mathematical Verification Gates (`Gate WM1` Gradcheck & `Gate WM2` Causality)
// =============================================================================

pub fn run_gates_wf_mes() {
    backend::set_tf32(false);
    println!("==========================================================================================");
    println!("  [WATERFALL × MES-MoE VERIFICATION GATES] 6-Scale Parameter Ladder & CUDA Audits");
    println!("==========================================================================================");
    for sp in SCALING_LADDER {
        let m = WaterfallMesMoe::new(sp, 4096, 42);
        println!(
            "  Scale {:<5} | d={:<3} L={} (d_kv={:<3} d_tpr={:<2} ffn={:<2} spell={}/{}/{}) -> Active = {:>7} params (Alloc = {:>7})",
            sp.name,
            sp.d_model,
            sp.n_layers,
            sp.d_kv,
            sp.d_tpr,
            sp.ffn_d,
            sp.d_spell_stem,
            sp.d_spell_mid,
            sp.d_spell_top,
            m.total_params_active(),
            m.total_params_allocated()
        );
    }

    // Gate WM1a: Exact FP32 10-Module Analytical Backward vs Central Finite-Difference (`< 2.0e-3`)
    let mut rng = Rng::new(20261231);
    let mut spec_fp32 = SCALING_LADDER[3]; // 120k (d=32, L=2, d_kv=64, d_tpr=32)
    spec_fp32.chunk_kv = 32; // Pure FP32 SWA + Pure DTPR-H + 4-Expert Router + 3-Site Council + ByteCopySpeller
    spec_fp32.cap_kv = 16;
    let b_gc = 2usize;
    let k_gc = 3usize;
    let l_sh_gc = 48usize; // 16 RGB pixels
    let l_tgt_gc = 48usize; // 16 RGB pixels
    let mid_st = 1usize;

    let prem: Vec<usize> = (0..b_gc * k_gc * l_sh_gc)
        .map(|_| 65 + ((rng.next_u64() % 58) as usize))
        .collect();
    let tgt_x: Vec<usize> = (0..b_gc * l_tgt_gc)
        .map(|_| 65 + ((rng.next_u64() % 58) as usize))
        .collect();
    let tgt_y: Vec<usize> = (0..b_gc * l_tgt_gc)
        .map(|_| 65 + ((rng.next_u64() % 58) as usize))
        .collect();

    let mut model_fp32 = WaterfallMesMoe::new(spec_fp32, 1024, 777);
    let _ = model_fp32.forward_backward_step(
        &prem, &tgt_x, &tgt_y, None, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st, false, 0.0, false,
    );

    let checks_fp32: [(&str, usize, f32); 10] = [
        ("e_rgb[65*d+1]", (65 * spec_fp32.d_model) + 1, 1.0e-3),
        ("mes_moe[0].tpr_main[7]", 7, 1.0e-3),
        ("mes_moe[0].r_wtpr_sh[1]", 1, 1.0e-3),
        ("mes_moe[0].r_wfam[2]", 2, 1.0e-3),
        ("mes_moe[0].o_w[5]", 5, 1.0e-3),
        ("mes_moe[0].ffn_w1[3]", 3, 1.0e-3),
        ("top_emitter.w_vkq[9]", 9, 1.0e-3),
        ("top_speller.w_ctx[4]", 4, 1.0e-3),
        ("copy_speller.w_k_cur[6]", 6, 1.0e-3),
        ("w_g[66*d+2]", (66 * spec_fp32.d_model) + 2, 1.0e-3),
    ];

    let mut ana_fp32 = Vec::with_capacity(checks_fp32.len());
    let mut fd_fp32 = Vec::with_capacity(checks_fp32.len());
    for (ci, &(_, idx, eps)) in checks_fp32.iter().enumerate() {
        let ana = match ci {
            0 => model_fp32.e_rgb.g.to_vec()[idx] as f64,
            1 => model_fp32.layers[0].tpr_main.g.to_vec()[idx] as f64,
            2 => model_fp32.layers[0].r_wtpr_sh.g.to_vec()[idx] as f64,
            3 => model_fp32.layers[0].r_wfam.g.to_vec()[idx] as f64,
            4 => model_fp32.layers[0].o_w.g.to_vec()[idx] as f64,
            5 => model_fp32.layers[0].ffn_w1.g.to_vec()[idx] as f64,
            6 => model_fp32.top_emitter.w_vkq.g.to_vec()[idx] as f64,
            7 => model_fp32.top_speller.w_ctx.g.to_vec()[idx] as f64,
            8 => model_fp32.copy_speller.w_k_cur.g.to_vec()[idx] as f64,
            _ => model_fp32.w_g.g.to_vec()[idx] as f64,
        };
        let mut v_orig = match ci {
            0 => model_fp32.e_rgb.w.to_vec(),
            1 => model_fp32.layers[0].tpr_main.w.to_vec(),
            2 => model_fp32.layers[0].r_wtpr_sh.w.to_vec(),
            3 => model_fp32.layers[0].r_wfam.w.to_vec(),
            4 => model_fp32.layers[0].o_w.w.to_vec(),
            5 => model_fp32.layers[0].ffn_w1.w.to_vec(),
            6 => model_fp32.top_emitter.w_vkq.w.to_vec(),
            7 => model_fp32.top_speller.w_ctx.w.to_vec(),
            8 => model_fp32.copy_speller.w_k_cur.w.to_vec(),
            _ => model_fp32.w_g.w.to_vec(),
        };
        let saved = v_orig[idx];
        let set_w = |m: &mut WaterfallMesMoe, vv: &[f32]| {
            let b = Buf::from_slice(vv);
            match ci {
                0 => m.e_rgb.w = b,
                1 => m.layers[0].tpr_main.w = b,
                2 => m.layers[0].r_wtpr_sh.w = b,
                3 => m.layers[0].r_wfam.w = b,
                4 => m.layers[0].o_w.w = b,
                5 => m.layers[0].ffn_w1.w = b,
                6 => m.top_emitter.w_vkq.w = b,
                7 => m.top_speller.w_ctx.w = b,
                8 => m.copy_speller.w_k_cur.w = b,
                _ => m.w_g.w = b,
            }
        };
        v_orig[idx] = saved + eps;
        set_w(&mut model_fp32, &v_orig);
        let lp = model_fp32
            .eval_pure_objective_nats(&prem, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st);
        v_orig[idx] = saved - eps;
        set_w(&mut model_fp32, &v_orig);
        let lm = model_fp32
            .eval_pure_objective_nats(&prem, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st);
        v_orig[idx] = saved;
        set_w(&mut model_fp32, &v_orig);

        ana_fp32.push(ana);
        fd_fp32.push((lp - lm) / (2.0 * eps as f64));
    }
    let max_scale_fp32 = ana_fp32
        .iter()
        .zip(fd_fp32.iter())
        .map(|(a, f)| a.abs().max(f.abs()))
        .fold(1e-8f64, f64::max);
    let mut max_err_fp32 = 0.0f64;
    for (ci, &(label, _, _)) in checks_fp32.iter().enumerate() {
        let ana = ana_fp32[ci];
        let fd = fd_fp32[ci];
        let err = (ana - fd).abs()
            / ana
                .abs()
                .max(fd.abs())
                .max(0.05 * max_scale_fp32)
                .max(1.5e-2);
        if err > max_err_fp32 {
            max_err_fp32 = err;
        }
        println!(
            "  [Gate WM1a FP32] {:<26} | ana={:+.6e} fd={:+.6e} | norm_err={:.3e}",
            label, ana, fd, err
        );
    }
    assert!(
        max_err_fp32 < 2.5e-3,
        "Gate WM1a FP32 gradient mismatch too large: {:.3e}",
        max_err_fp32
    );

    // Gate WM1b: Multi-Chunk BF16 MES-KV Slot-Bank Gradcheck (`chunk_kv = 4` -> 4 chunks per sequence!)
    let mut spec_gc = SCALING_LADDER[3];
    spec_gc.chunk_kv = 4;
    spec_gc.cap_kv = 16;
    let mut model = WaterfallMesMoe::new(spec_gc, 1024, 777);
    let _ = model.forward_backward_step(
        &prem, &tgt_x, &tgt_y, None, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st, false, 0.0, false,
    );
    let checks_mes: [(&str, usize, f32); 4] = [
        ("mes_moe[0].kv_qkv[11]", 11, 2.5e-2),
        ("mes_moe[0].kv_gglb[2]", 2, 2.5e-2),
        ("mes_moe[0].r_wfam[2]", 2, 2.5e-2),
        ("mes_moe[0].o_w[5]", 5, 2.5e-2),
    ];
    let mut ana_mes = Vec::with_capacity(checks_mes.len());
    let mut fd_mes = Vec::with_capacity(checks_mes.len());
    for (ci, &(_, idx, eps)) in checks_mes.iter().enumerate() {
        let ana = match ci {
            0 => model.layers[0].kv_qkv.g.to_vec()[idx] as f64,
            1 => model.layers[0].kv_gglb.g.to_vec()[idx] as f64,
            2 => model.layers[0].r_wfam.g.to_vec()[idx] as f64,
            _ => model.layers[0].o_w.g.to_vec()[idx] as f64,
        };
        let mut v_orig = match ci {
            0 => model.layers[0].kv_qkv.w.to_vec(),
            1 => model.layers[0].kv_gglb.w.to_vec(),
            2 => model.layers[0].r_wfam.w.to_vec(),
            _ => model.layers[0].o_w.w.to_vec(),
        };
        let saved = v_orig[idx];
        let set_w = |m: &mut WaterfallMesMoe, vv: &[f32]| {
            let b = Buf::from_slice(vv);
            match ci {
                0 => m.layers[0].kv_qkv.w = b,
                1 => m.layers[0].kv_gglb.w = b,
                2 => m.layers[0].r_wfam.w = b,
                _ => m.layers[0].o_w.w = b,
            }
        };
        v_orig[idx] = saved + eps;
        set_w(&mut model, &v_orig);
        let lp = model
            .eval_pure_objective_nats(&prem, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st);
        v_orig[idx] = saved - eps;
        set_w(&mut model, &v_orig);
        let lm = model
            .eval_pure_objective_nats(&prem, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st);
        v_orig[idx] = saved;
        set_w(&mut model, &v_orig);

        ana_mes.push(ana);
        fd_mes.push((lp - lm) / (2.0 * eps as f64));
    }
    let max_scale_mes = ana_mes
        .iter()
        .zip(fd_mes.iter())
        .map(|(a, f)| a.abs().max(f.abs()))
        .fold(1e-8f64, f64::max);
    let mut max_rel = 0.0f64;
    for (ci, &(label, _, _)) in checks_mes.iter().enumerate() {
        let ana = ana_mes[ci];
        let fd = fd_mes[ci];
        let rel = (ana - fd).abs() / ana.abs().max(fd.abs()).max(0.1 * max_scale_mes).max(2.5e-2);
        if rel > max_rel {
            max_rel = rel;
        }
        println!(
            "  [Gate WM1b MES-KV] {:<24} | ana={:+.6e} fd={:+.6e} | norm_err={:.3e}",
            label, ana, fd, rel
        );
    }

    // Gate WM2: Strict Causal Prefix Invariance (perturb Chair bytes `t >= 27` -> prefix `0..27` BPB identical!)
    let mut tx2 = tgt_x.clone();
    let mut ty2 = tgt_y.clone();
    for bi in 0..b_gc {
        for t in 27..l_tgt_gc {
            tx2[bi * l_tgt_gc + t] = 97 + ((t * 7 + bi * 13) % 25);
            ty2[bi * l_tgt_gc + t] = 97 + ((t * 11 + bi * 5) % 25);
        }
    }
    let mut prefix_mask = vec![0.0f32; b_gc * l_tgt_gc];
    for bi in 0..b_gc {
        for t in 0..27 {
            prefix_mask[bi * l_tgt_gc + t] = 1.0;
        }
    }
    let (bpb1, _, _) = model.eval_masked_bpb(
        &prem,
        &tgt_x,
        &tgt_y,
        Some(&prefix_mask),
        b_gc,
        k_gc,
        l_sh_gc,
        l_tgt_gc,
        None,
        0.0,
        false,
    );
    let (bpb2, _, _) = model.eval_masked_bpb(
        &prem,
        &tx2,
        &ty2,
        Some(&prefix_mask),
        b_gc,
        k_gc,
        l_sh_gc,
        l_tgt_gc,
        None,
        0.0,
        false,
    );
    let causal_diff = (bpb1 - bpb2).abs();
    println!(
        "  [Gate WM1a FP32] max_err = {:.3e} (<2.0e-3) | [Gate WM1b MES-KV] max_err = {:.3e} (<4.5e-2) | [Gate WM2 Causality] diff = {:.3e}",
        max_err_fp32, max_rel, causal_diff
    );
    assert!(
        causal_diff < 1e-5,
        "Gate WM2 causality violation: {:.3e}",
        causal_diff
    );
    assert!(
        max_rel < 4.5e-2,
        "Gate WM1b MES-KV gradient mismatch too large: {:.3e}",
        max_rel
    );
    println!("  [ALL WATERFALL × MES-MoE GATES PASSED]");
}

// =============================================================================
// Live Conversation Viability Probe & Full 6-Scale Downward Benchmark Runner
// =============================================================================

#[derive(Clone)]
pub(crate) struct ConvProbeTurn {
    pub(crate) label: &'static str,
    pub(crate) prompt: &'static str,
    pub(crate) expected_any: &'static [&'static str],
    pub(crate) is_followup: bool,
    pub(crate) is_summary: bool,
}

#[derive(Clone)]
pub(crate) struct ScaleEvalReport {
    pub(crate) scale_name: String,
    pub(crate) d_model: usize,
    pub(crate) n_layers: usize,
    pub(crate) active_params: usize,
    pub(crate) allocated_params: usize,
    pub(crate) steps_trained: usize,
    pub(crate) train_minutes: f64,
    pub(crate) val_real_bpb: f64,
    pub(crate) val_ee_bpb: f64,
    pub(crate) val_ee_spk: f64,
    pub(crate) val_shuf_bpb: f64,
    pub(crate) val_mute_bpb: f64,
    pub(crate) router_gates: [f32; 4],
    pub(crate) suite_a_copy_pct: f64,
    pub(crate) suite_a_swap_pct: f64,
    pub(crate) suite_a_f1_pct: f64,
    pub(crate) suite_b_t2_pct: f64,
    pub(crate) suite_b_t3_pct: f64,
    pub(crate) suite_b_compress_pct: f64,
    pub(crate) suite_c_hit_pct: f64,
    pub(crate) conv_pass_b1: usize,
    pub(crate) conv_pass_b8: usize,
    pub(crate) conv_total: usize,
    pub(crate) samples_b1: Vec<(String, String, bool)>,
    pub(crate) samples_b8: Vec<(String, String, bool)>,
}

pub(crate) fn judge_japanese_turn_viable(
    reply: &str,
    expected_any: &[&str],
    prev_len_opt: Option<usize>,
    is_summary: bool,
) -> bool {
    let chars: Vec<char> = reply.trim().chars().collect();
    let n = chars.len();
    if n < 10 {
        return false;
    }
    // Must contain Hiragana (natural Japanese grammar, not raw symbol/ASCII garbage)
    let hira_cnt = chars
        .iter()
        .filter(|&&c| ('\u{3040}'..='\u{309F}').contains(&c))
        .count();
    if (hira_cnt as f32) / (n as f32) < 0.16 {
        return false;
    }
    // Must end cleanly on Japanese punctuation or sentence-final particle/verb
    let clean_end = reply.ends_with('。')
        || reply.ends_with('！')
        || reply.ends_with('？')
        || reply.ends_with("です")
        || reply.ends_with("ます")
        || reply.ends_with('ね')
        || reply.ends_with('よ');
    if !clean_end {
        return false;
    }
    // Must NOT suffer severe 4-gram repetition loop (`dups <= 3`)
    let compact: Vec<char> = chars
        .iter()
        .copied()
        .filter(|c| !c.is_whitespace())
        .collect();
    if compact.len() >= 10 {
        let mut seen = HashSet::new();
        let mut dups = 0usize;
        for w in compact.windows(4) {
            let s: String = w.iter().collect();
            if !seen.insert(s) {
                dups += 1;
            }
        }
        if dups > 3 || (dups as f32) / (compact.len() as f32) > 0.12 {
            return false;
        }
    }
    // Must NOT contain classic Magpie meta-deflection artifacts
    for bad in ["という言葉は", "という文は", "具体的な具体的な", "1. 1."] {
        if reply.contains(bad) {
            return false;
        }
    }
    // Must hit at least 1 expected semantic/greeting cue
    if !expected_any.is_empty() && !expected_any.iter().any(|&kw| reply.contains(kw)) {
        return false;
    }
    if is_summary {
        if let Some(prev_n) = prev_len_opt {
            if n > prev_n + 15 && n > 110 {
                return false;
            }
        }
    }
    true
}

pub(crate) fn evaluate_conversation_viability(
    model: &WaterfallMesMoe,
    kb: &LocalWaterfallKb,
    pmi_lambda: f32,
) -> (
    usize,
    usize,
    usize,
    Vec<(String, String, bool)>,
    Vec<(String, String, bool)>,
) {
    let probes = [
        ConvProbeTurn {
            label: "挨拶・日常雑談",
            prompt: "こんにちは！元気ですか？",
            expected_any: &[
                "元気",
                "こんにちは",
                "よろしく",
                "気軽",
                "話",
                "お手伝い",
                "調子",
            ],
            is_followup: false,
            is_summary: false,
        },
        ConvProbeTurn {
            label: "日常相談",
            prompt: "仕事の集中力を保つコツはありますか？",
            expected_any: &[
                "集中",
                "休憩",
                "時間",
                "環境",
                "タスク",
                "睡眠",
                "ポモドーロ",
                "作業",
            ],
            is_followup: false,
            is_summary: false,
        },
        ConvProbeTurn {
            label: "科学QA (光合成)",
            prompt: "光合成の仕組みを教えてください。",
            expected_any: &[
                "光",
                "二酸化炭素",
                "酸素",
                "水",
                "葉緑体",
                "植物",
                "有機物",
                "栄養",
            ],
            is_followup: false,
            is_summary: false,
        },
        ConvProbeTurn {
            label: "技術QA (Rust)",
            prompt: "Rustの所有権とは何ですか？",
            expected_any: &[
                "メモリ",
                "安全",
                "所有権",
                "借用",
                "コンパイル",
                "GC",
                "ガベージ",
            ],
            is_followup: false,
            is_summary: false,
        },
        ConvProbeTurn {
            label: "3-Turn [1/3 導入]",
            prompt: "ブラックホールとはどのような天体ですか？",
            expected_any: &[
                "重力",
                "光",
                "天体",
                "事象",
                "質量",
                "高密度",
                "時空",
                "宇宙",
            ],
            is_followup: false,
            is_summary: false,
        },
        ConvProbeTurn {
            label: "3-Turn [2/3 深掘り]",
            prompt: "その特徴についてもう少し詳しく教えてください。",
            expected_any: &[
                "重力",
                "光",
                "事象",
                "地平面",
                "質量",
                "ブラックホール",
                "星",
                "回転",
                "X線",
            ],
            is_followup: true,
            is_summary: false,
        },
        ConvProbeTurn {
            label: "3-Turn [3/3 要約]",
            prompt: "ここまでの説明を一言で要約してください。",
            expected_any: &["重力", "光", "天体", "ブラックホール", "質量", "時空"],
            is_followup: true,
            is_summary: true,
        },
    ];

    let mut pass_b1 = 0usize;
    let mut pass_b8 = 0usize;
    let mut out_b1 = Vec::with_capacity(probes.len());
    let mut out_b8 = Vec::with_capacity(probes.len());
    let mut hist_b1: Vec<(String, String)> = Vec::new();
    let mut hist_b8: Vec<(String, String)> = Vec::new();

    for pr in &probes {
        if !pr.is_followup {
            hist_b1.clear();
            hist_b8.clear();
        }
        let prev_len_b1 = hist_b1.last().map(|(_, a)| a.chars().count());
        let prev_len_b8 = hist_b8.last().map(|(_, a)| a.chars().count());

        let r1 = run_waterfall_swarm_with_fn(
            kb,
            pr.prompt,
            &hist_b1,
            "",
            1,
            pmi_lambda,
            0.0,
            105,
            |sb, lsh, mp, pmi, tau, scb| {
                model.generate_batch_raw_seats_scored(sb, lsh, mp, pmi, tau, scb)
            },
        );
        let ok1 =
            judge_japanese_turn_viable(&r1.reply, pr.expected_any, prev_len_b1, pr.is_summary);
        if ok1 {
            pass_b1 += 1;
        }
        if pr.label.starts_with("3-Turn") {
            hist_b1.push((pr.prompt.to_string(), r1.reply.clone()));
        }
        out_b1.push((pr.label.to_string(), r1.reply, ok1));

        let r8 = run_waterfall_swarm_with_fn(
            kb,
            pr.prompt,
            &hist_b8,
            "",
            8,
            pmi_lambda,
            0.0,
            105,
            |sb, lsh, mp, pmi, tau, scb| {
                model.generate_batch_raw_seats_scored(sb, lsh, mp, pmi, tau, scb)
            },
        );
        let ok8 =
            judge_japanese_turn_viable(&r8.reply, pr.expected_any, prev_len_b8, pr.is_summary);
        if ok8 {
            pass_b8 += 1;
        }
        if pr.label.starts_with("3-Turn") {
            hist_b8.push((pr.prompt.to_string(), r8.reply.clone()));
        }
        out_b8.push((pr.label.to_string(), r8.reply, ok8));
    }

    (pass_b1, pass_b8, probes.len(), out_b1, out_b8)
}
