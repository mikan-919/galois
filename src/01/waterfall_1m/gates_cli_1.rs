#[allow(unused_imports)]
use super::*;

pub fn run_gates_1m(scale_3m: bool) {
    backend::set_tf32(false);
    let mut rng = Rng::new(20261230);
    let b_gc = 2usize;
    let k_gc = 3usize;
    let l_sh_gc = 24usize;
    let l_tgt_gc = 18usize;
    let mid_st = 1usize;

    let prem: Vec<usize> = (0..b_gc * k_gc * l_sh_gc)
        .map(|_| 65 + ((rng.next_u64() % 58) as usize))
        .collect();
    let tgt_x: Vec<usize> = (0..b_gc * l_tgt_gc)
        .map(|_| 65 + ((rng.next_u64() % 58) as usize))
        .collect();
    let mut tgt_y: Vec<usize> = (0..b_gc * l_tgt_gc)
        .map(|_| 65 + ((rng.next_u64() % 58) as usize))
        .collect();
    // Seed exact Premise->Target byte matches across Seat 0 and Seat 1 so `ByteCopySpellerD` gets strong gradients!
    for bi in 0..b_gc {
        for off in 0..6 {
            tgt_y[bi * l_tgt_gc + off] = prem[(bi * k_gc) * l_sh_gc + 3 + off];
            tgt_y[bi * l_tgt_gc + 6 + off] = prem[(bi * k_gc + 1) * l_sh_gc + 3 + off];
        }
    }

    let mut base = WaterfallCouncil1M::new_scaled(scale_3m, b_gc * l_tgt_gc, 991);
    let _ = base.forward_backward_step(
        &prem, &tgt_x, &tgt_y, None, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st, false, 0.55,
    );

    let d = base.d_model;
    let probes: Vec<(&str, usize, usize)> = vec![
        ("e_rgb", 0, 66 * d + 5),
        ("stem_speller.w_qu", 1, 77),
        ("stem_speller.w_ctx", 2, 53),
        ("stem_speller.w_out", 3, 41),
        ("stem_speller.bias5", 4, 4),
        ("mid_emitter.w_vkq", 5, 119),
        ("mid_speller.w_ev", 6, 61),
        ("top_emitter.w_rec", 7, 17),
        ("top_speller.gamma", 8, 13),
        ("layer0.r_gru", 9, 101),
        ("layer1.w_up", 10, 149),
        ("c_r", 11, 66 * d + 5),
        ("w_b", 12, 67 * d + 3),
        ("copy_speller.w_k_cur", 13, 37),
        ("copy_speller.w_k_prev", 14, 29),
        ("copy_speller.w_q", 15, 23),
        ("copy_speller.scale_q_rgb", 16, 7),
        ("copy_speller.w_gate_r", 17, 11),
        ("copy_speller.seat_bias", 18, 1),
    ];

    fn get_buf_mut(m: &mut WaterfallCouncil1M, kind: usize) -> &mut Param1D {
        match kind {
            0 => &mut m.e_rgb,
            4 => &mut m.stem_speller.bias5,
            5 => &mut m.mid_emitter.w_vkq,
            6 => &mut m.mid_speller.w_ev,
            7 => &mut m.top_emitter.w_rec,
            8 => &mut m.top_speller.gamma,
            9 => &mut m.layers[0].r_gru,
            11 => &mut m.c_r,
            16 => &mut m.copy_speller.scale_q_rgb,
            17 => &mut m.copy_speller.w_gate_r,
            18 => &mut m.copy_speller.seat_bias,
            _ => &mut m.w_b,
        }
    }

    let eps = 3e-3f32;
    let mut ana_vec = Vec::with_capacity(probes.len());
    let mut fd_vec = Vec::with_capacity(probes.len());

    for &(_, kind, idx) in &probes {
        let ana_g = match kind {
            1 => base.stem_speller.w_qu.g.to_vec()[idx] as f64,
            2 => base.stem_speller.w_ctx.g.to_vec()[idx] as f64,
            3 => base.stem_speller.w_out.g.to_vec()[idx] as f64,
            10 => base.layers[1].w_up.g.to_vec()[idx] as f64,
            13 => base.copy_speller.w_k_cur.g.to_vec()[idx] as f64,
            14 => base.copy_speller.w_k_prev.g.to_vec()[idx] as f64,
            15 => base.copy_speller.w_q.g.to_vec()[idx] as f64,
            _ => get_buf_mut(&mut base, kind).g.to_vec()[idx] as f64,
        };
        let mut orig_v = match kind {
            1 => base.stem_speller.w_qu.w.to_vec(),
            2 => base.stem_speller.w_ctx.w.to_vec(),
            3 => base.stem_speller.w_out.w.to_vec(),
            10 => base.layers[1].w_up.w.to_vec(),
            13 => base.copy_speller.w_k_cur.w.to_vec(),
            14 => base.copy_speller.w_k_prev.w.to_vec(),
            15 => base.copy_speller.w_q.w.to_vec(),
            _ => get_buf_mut(&mut base, kind).w.to_vec(),
        };
        let saved = orig_v[idx];

        orig_v[idx] = saved + eps;
        match kind {
            1 => base.stem_speller.w_qu.w = Buf::from_slice(&orig_v),
            2 => base.stem_speller.w_ctx.w = Buf::from_slice(&orig_v),
            3 => base.stem_speller.w_out.w = Buf::from_slice(&orig_v),
            10 => base.layers[1].w_up.w = Buf::from_slice(&orig_v),
            13 => base.copy_speller.w_k_cur.w = Buf::from_slice(&orig_v),
            14 => base.copy_speller.w_k_prev.w = Buf::from_slice(&orig_v),
            15 => base.copy_speller.w_q.w = Buf::from_slice(&orig_v),
            _ => get_buf_mut(&mut base, kind).w = Buf::from_slice(&orig_v),
        }
        let lp = base
            .eval_pure_objective_nats(&prem, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st);

        orig_v[idx] = saved - eps;
        match kind {
            1 => base.stem_speller.w_qu.w = Buf::from_slice(&orig_v),
            2 => base.stem_speller.w_ctx.w = Buf::from_slice(&orig_v),
            3 => base.stem_speller.w_out.w = Buf::from_slice(&orig_v),
            10 => base.layers[1].w_up.w = Buf::from_slice(&orig_v),
            13 => base.copy_speller.w_k_cur.w = Buf::from_slice(&orig_v),
            14 => base.copy_speller.w_k_prev.w = Buf::from_slice(&orig_v),
            15 => base.copy_speller.w_q.w = Buf::from_slice(&orig_v),
            _ => get_buf_mut(&mut base, kind).w = Buf::from_slice(&orig_v),
        }
        let lm = base
            .eval_pure_objective_nats(&prem, &tgt_x, &tgt_y, b_gc, k_gc, l_sh_gc, l_tgt_gc, mid_st);

        orig_v[idx] = saved;
        match kind {
            1 => base.stem_speller.w_qu.w = Buf::from_slice(&orig_v),
            2 => base.stem_speller.w_ctx.w = Buf::from_slice(&orig_v),
            3 => base.stem_speller.w_out.w = Buf::from_slice(&orig_v),
            10 => base.layers[1].w_up.w = Buf::from_slice(&orig_v),
            13 => base.copy_speller.w_k_cur.w = Buf::from_slice(&orig_v),
            14 => base.copy_speller.w_k_prev.w = Buf::from_slice(&orig_v),
            15 => base.copy_speller.w_q.w = Buf::from_slice(&orig_v),
            _ => get_buf_mut(&mut base, kind).w = Buf::from_slice(&orig_v),
        }

        ana_vec.push(ana_g);
        fd_vec.push((lp - lm) / (2.0 * (eps as f64)));
    }

    let max_scale = ana_vec
        .iter()
        .zip(fd_vec.iter())
        .map(|(a, f)| a.abs().max(f.abs()))
        .fold(1e-8f64, f64::max);
    let mut max_err = 0.0f64;
    for (i, &(name, _, _)) in probes.iter().enumerate() {
        let err = (ana_vec[i] - fd_vec[i]).abs()
            / ana_vec[i]
                .abs()
                .max(fd_vec[i].abs())
                .max(0.05 * max_scale)
                .max(2e-2);
        if err > max_err {
            max_err = err;
        }
        assert!(
            err < 2.0e-3,
            "Gate W1-1M FD gradcheck failed on {}: ana={:.6e} vs fd={:.6e} (err={:.3e})",
            name,
            ana_vec[i],
            fd_vec[i],
            err
        );
    }
    println!(
        "  [Gate W1-1M PASS | 3-Site Council + ByteCopySpeller + {}D 4x4 Extrap-GRU FD (19 params)] max_norm_err = {:.2e} (< 2.0e-3)",
        d, max_err
    );

    // Gate W2-1M: Strict Anytime Prefix Invariance (`|BPB(K=3) - BPB(stage 2 of K=8)| < 1e-5`)
    let k_big = 8usize;
    let k_sub = 3usize;
    let prem_8: Vec<usize> = (0..b_gc * k_big * l_sh_gc)
        .map(|_| (rng.next_u64() % 256) as usize)
        .collect();
    let mut prem_3 = vec![0usize; b_gc * k_sub * l_sh_gc];
    for bi in 0..b_gc {
        for j in 0..k_sub {
            prem_3[(bi * k_sub + j) * l_sh_gc..(bi * k_sub + j + 1) * l_sh_gc].copy_from_slice(
                &prem_8[(bi * k_big + j) * l_sh_gc..(bi * k_big + j + 1) * l_sh_gc],
            );
        }
    }
    let (bpb_3, _, _) = base.eval_masked_bpb(
        &prem_3,
        &tgt_x,
        &tgt_y,
        None,
        b_gc,
        k_sub,
        l_sh_gc,
        l_tgt_gc,
        Some(k_sub - 1),
        0.0,
        false,
    );
    let (bpb_3_in_8, _, _) = base.eval_masked_bpb(
        &prem_8,
        &tgt_x,
        &tgt_y,
        None,
        b_gc,
        k_big,
        l_sh_gc,
        l_tgt_gc,
        Some(k_sub - 1),
        0.0,
        false,
    );
    let diff_w2 = (bpb_3 - bpb_3_in_8).abs();
    assert!(diff_w2 < 1e-5, "Gate W2-1M failed: diff={:.3e}", diff_w2);
    println!(
        "  [Gate W2-1M PASS | Strict Causal Anytime Prefix Invariance] |BPB(K=3) - BPB(stage 2 of K=8)| = {:.2e} (< 1e-5)",
        diff_w2
    );

    backend::set_tf32(true);
}

/// Minimal JSON parser for `galois_1m_ja_eval.json` (zero external serde dependency needed!).
#[derive(Clone)]
pub(crate) struct EvalCase {
    pub(crate) name: String,
    pub(crate) key_terms: Vec<String>,
    pub(crate) q1_unseen: String,
    pub(crate) q2_followup: String,
    pub(crate) q2_canonical: String,
    pub(crate) q3_followup: String,
    pub(crate) q3_canonical: String,
    pub(crate) qlong_unseen: String,
    pub(crate) ref_normal: String,
    pub(crate) ref_detail: String,
    pub(crate) ref_summary: String,
    pub(crate) ref_long: String,
    pub(crate) swap_q1: String,
    pub(crate) swap_a1: String,
    pub(crate) swap_ref_detail: String,
    pub(crate) distractor_turns: Vec<(String, String)>,
}

pub(crate) fn extract_json_str_after(block: &str, key: &str) -> String {
    let pat = format!("\"{}\":", key);
    let Some(p0) = block.find(&pat) else {
        return String::new();
    };
    let rest = block[p0 + pat.len()..].trim_start();
    if !rest.starts_with('"') {
        return String::new();
    }
    let bytes = rest.as_bytes();
    let mut out = String::new();
    let mut i = 1usize;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            match bytes[i + 1] {
                b'n' => out.push('\n'),
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b't' => out.push('\t'),
                c => out.push(c as char),
            }
            i += 2;
        } else if bytes[i] == b'"' {
            break;
        } else {
            let ch = rest[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    out
}

pub(crate) fn extract_json_str_array_after(block: &str, key: &str) -> Vec<String> {
    let pat = format!("\"{}\":", key);
    let Some(p0) = block.find(&pat) else {
        return Vec::new();
    };
    let rest = block[p0 + pat.len()..].trim_start();
    let Some(open) = rest.find('[') else {
        return Vec::new();
    };
    let Some(close) = rest[open..].find(']') else {
        return Vec::new();
    };
    let inner = &rest[open + 1..open + close];
    let mut res = Vec::new();
    for part in inner.split(',') {
        let t = part.trim().trim_matches('"');
        if !t.is_empty() {
            res.push(t.to_string());
        }
    }
    res
}

pub(crate) fn load_eval_cases_json(path: &str) -> Vec<EvalCase> {
    let txt =
        fs::read_to_string(path).unwrap_or_else(|e| panic!("Failed to read `{}`: {}", path, e));
    let mut cases = Vec::new();
    for chunk in txt.split("\"topic_id\":").skip(1) {
        let mut dists = Vec::new();
        if let Some(dp) = chunk.find("\"distractor_turns\":") {
            let sub = &chunk[dp..];
            let mut cur = 0usize;
            while let Some(b0) = sub[cur..].find("[\n          \"") {
                let s1 = &sub[cur + b0 + 1..];
                if let Some(b1) = s1.find(']') {
                    let pair_str = &s1[..b1];
                    let parts: Vec<String> = pair_str
                        .lines()
                        .map(|l| l.trim().trim_end_matches(',').trim_matches('"').to_string())
                        .filter(|s| !s.is_empty())
                        .collect();
                    if parts.len() >= 2 {
                        dists.push((parts[0].clone(), parts[1].clone()));
                    }
                    cur += b0 + 1 + b1;
                } else {
                    break;
                }
            }
        }
        cases.push(EvalCase {
            name: extract_json_str_after(chunk, "name"),
            key_terms: extract_json_str_array_after(chunk, "key_terms"),
            q1_unseen: extract_json_str_after(chunk, "q1_unseen"),
            q2_followup: extract_json_str_after(chunk, "q2_followup"),
            q2_canonical: extract_json_str_after(chunk, "q2_canonical"),
            q3_followup: extract_json_str_after(chunk, "q3_followup"),
            q3_canonical: extract_json_str_after(chunk, "q3_canonical"),
            qlong_unseen: extract_json_str_after(chunk, "qlong_unseen"),
            ref_normal: extract_json_str_after(chunk, "ref_normal"),
            ref_detail: extract_json_str_after(chunk, "ref_detail"),
            ref_summary: extract_json_str_after(chunk, "ref_summary"),
            ref_long: extract_json_str_after(chunk, "ref_long"),
            swap_q1: extract_json_str_after(chunk, "swap_q1"),
            swap_a1: extract_json_str_after(chunk, "swap_a1"),
            swap_ref_detail: extract_json_str_after(chunk, "swap_ref_detail"),
            distractor_turns: dists,
        });
    }
    cases
}

pub(crate) fn cosine_lr(frac: f64, base_lr: f32, min_ratio: f32) -> f32 {
    if frac < 0.05 {
        base_lr * ((frac / 0.05).max(0.15) as f32)
    } else {
        let t = ((frac - 0.05) / 0.95).clamp(0.0, 1.0);
        let c = 0.5 * (1.0 + (std::f64::consts::PI * t).cos()) as f32;
        base_lr * (min_ratio + (1.0 - min_ratio) * c)
    }
}

#[derive(Clone)]
pub(crate) struct GenOpenQaCase {
    pub(crate) question: String,
    pub(crate) reference: String,
    pub(crate) key_terms: Vec<String>,
}

#[derive(Clone)]
pub(crate) struct GenMultiTurnCase {
    pub(crate) q1: String,
    pub(crate) ref1: String,
    pub(crate) q2: String,
    pub(crate) ref2: String,
    pub(crate) q3: String,
    pub(crate) ref3: String,
    pub(crate) topic_terms: Vec<String>,
}

#[derive(Clone)]
#[allow(dead_code)]
pub(crate) struct GenGroundedCase {
    pub(crate) question: String,
    pub(crate) term: String,
    pub(crate) contexts: Vec<String>,
    pub(crate) reference: String,
    pub(crate) key_terms: Vec<String>,
    pub(crate) swapped_contexts: Vec<String>,
    pub(crate) swapped_key_terms: Vec<String>,
}

pub(crate) fn extract_json_quoted_list_after(block: &str, key: &str) -> Vec<String> {
    let pat = format!("\"{}\":", key);
    let Some(p0) = block.find(&pat) else {
        return Vec::new();
    };
    let rest = block[p0 + pat.len()..].trim_start();
    let Some(open) = rest.find('[') else {
        return Vec::new();
    };
    let bytes = rest.as_bytes();
    let mut i = open + 1;
    let mut res = Vec::new();
    while i < bytes.len() {
        if bytes[i] == b']' {
            break;
        } else if bytes[i] == b'"' {
            let mut s = String::new();
            i += 1;
            while i < bytes.len() {
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    match bytes[i + 1] {
                        b'n' => s.push('\n'),
                        b'"' => s.push('"'),
                        b'\\' => s.push('\\'),
                        b't' => s.push('\t'),
                        c => s.push(c as char),
                    }
                    i += 2;
                } else if bytes[i] == b'"' {
                    i += 1;
                    break;
                } else {
                    let ch = rest[i..].chars().next().unwrap();
                    s.push(ch);
                    i += ch.len_utf8();
                }
            }
            res.push(s);
        } else {
            i += 1;
        }
    }
    res
}

pub(crate) fn load_general_eval_json(
    path: &str,
) -> (
    Vec<GenOpenQaCase>,
    Vec<GenMultiTurnCase>,
    Vec<GenGroundedCase>,
) {
    let txt =
        fs::read_to_string(path).unwrap_or_else(|e| panic!("Failed to read `{}`: {}", path, e));
    let p_mt = txt.find("\"multiturn\":").unwrap_or(txt.len());
    let p_gr = txt.find("\"grounded\":").unwrap_or(txt.len());
    let sec_qa = &txt[..p_mt];
    let sec_mt = &txt[p_mt..p_gr];
    let sec_gr = &txt[p_gr..];

    let mut open_qa = Vec::new();
    for ch in sec_qa.split("\"id\":").skip(1) {
        open_qa.push(GenOpenQaCase {
            question: extract_json_str_after(ch, "question"),
            reference: extract_json_str_after(ch, "reference"),
            key_terms: extract_json_quoted_list_after(ch, "key_terms"),
        });
    }

    let mut multiturn = Vec::new();
    for ch in sec_mt.split("\"id\":").skip(1) {
        multiturn.push(GenMultiTurnCase {
            q1: extract_json_str_after(ch, "q1"),
            ref1: extract_json_str_after(ch, "ref1"),
            q2: extract_json_str_after(ch, "q2"),
            ref2: extract_json_str_after(ch, "ref2"),
            q3: extract_json_str_after(ch, "q3"),
            ref3: extract_json_str_after(ch, "ref3"),
            topic_terms: extract_json_quoted_list_after(ch, "topic_terms"),
        });
    }

    let mut grounded = Vec::new();
    for ch in sec_gr.split("\"id\":").skip(1) {
        grounded.push(GenGroundedCase {
            question: extract_json_str_after(ch, "question"),
            term: extract_json_str_after(ch, "term"),
            contexts: extract_json_quoted_list_after(ch, "contexts"),
            reference: extract_json_str_after(ch, "reference"),
            key_terms: extract_json_quoted_list_after(ch, "key_terms"),
            swapped_contexts: extract_json_quoted_list_after(ch, "swapped_contexts"),
            swapped_key_terms: extract_json_quoted_list_after(ch, "swapped_key_terms"),
        });
    }
    (open_qa, multiturn, grounded)
}

pub(crate) fn char_bigram_f1(hyp: &str, reference: &str) -> f64 {
    let hc: Vec<char> = hyp.chars().filter(|c| !c.is_whitespace()).collect();
    let rc: Vec<char> = reference.chars().filter(|c| !c.is_whitespace()).collect();
    if hc.len() < 2 || rc.len() < 2 {
        return 0.0;
    }
    let mut h_bg: Vec<(char, char)> = hc.windows(2).map(|w| (w[0], w[1])).collect();
    let mut r_bg: Vec<(char, char)> = rc.windows(2).map(|w| (w[0], w[1])).collect();
    h_bg.sort_unstable();
    r_bg.sort_unstable();
    let (mut i, mut j, mut inter) = (0usize, 0usize, 0usize);
    while i < h_bg.len() && j < r_bg.len() {
        if h_bg[i] == r_bg[j] {
            inter += 1;
            i += 1;
            j += 1;
        } else if h_bg[i] < r_bg[j] {
            i += 1;
        } else {
            j += 1;
        }
    }
    (2.0 * inter as f64) / ((h_bg.len() + r_bg.len()) as f64)
}
