#[allow(unused_imports)]
use super::*;

pub struct SwarmTurnResult {
    pub reply: String,
    pub latency_ms: f64,
    pub swarm_clones: usize,
    pub council_k: usize,
    pub doc_seats_count: usize,
    pub history_turns: usize,
    pub avg_speakers: f64,
    pub has_eos: bool,
    pub valid_utf8: bool,
    pub winning_clone: usize,
    pub seat_previews: Vec<String>,
    pub clone_outputs: Vec<(usize, f32, String)>,
}

/// Runs the Exact Training-Time Latent Waterfall across `B = 1..32` Parallel Swarm Clones of the SAME `<1M` model!
/// Each Clone reads a coherent document's contiguous `<|doc1|>..<|doc4|>` Waterfall Seats + Dialogue History
/// while the `B`-Clone Swarm collectively evaluates top retrieved passages, Waterfall query framings, and mod-3
/// Card-Slot shifts in ONE single GPU batch!
#[allow(dead_code, clippy::too_many_arguments)]
pub fn run_waterfall_8x8_swarm(
    model: &WaterfallCouncil1M,
    kb: &LocalWaterfallKb,
    prompt: &str,
    history: &[(String, String)],
    user_doc_text: &str,
    n_clones_req: usize,
    pmi_lambda: f32,
    early_exit_tau: f32,
    max_pixels: usize,
) -> SwarmTurnResult {
    run_waterfall_swarm_with_fn(
        kb,
        prompt,
        history,
        user_doc_text,
        n_clones_req,
        pmi_lambda,
        early_exit_tau,
        max_pixels,
        |sb, lsh, mp, pmi, tau, scb| {
            model.generate_batch_raw_seats_scored(sb, lsh, mp, pmi, tau, scb)
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub fn run_waterfall_swarm_with_fn<F>(
    kb: &LocalWaterfallKb,
    prompt: &str,
    history: &[(String, String)],
    user_doc_text: &str,
    n_clones_req: usize,
    pmi_lambda: f32,
    early_exit_tau: f32,
    max_pixels: usize,
    gen_fn: F,
) -> SwarmTurnResult
where
    F: FnMut(&[Vec<Vec<u8>>], usize, usize, f32, f32, f32) -> Vec<(String, bool, bool, f64, f32)>,
{
    run_waterfall_swarm_core(
        kb,
        prompt,
        history,
        user_doc_text,
        n_clones_req,
        pmi_lambda,
        early_exit_tau,
        max_pixels,
        gen_fn,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn run_waterfall_swarm_core<F>(
    kb: &LocalWaterfallKb,
    prompt: &str,
    history: &[(String, String)],
    user_doc_text: &str,
    n_clones_req: usize,
    pmi_lambda: f32,
    early_exit_tau: f32,
    max_pixels: usize,
    mut gen_fn: F,
) -> SwarmTurnResult
where
    F: FnMut(&[Vec<Vec<u8>>], usize, usize, f32, f32, f32) -> Vec<(String, bool, bool, f64, f32)>,
{
    let t0 = Instant::now();
    let n_clones = n_clones_req.clamp(1, 32);
    let prev_u = history.last().map(|(u, _)| u.as_str());

    // 1. Retrieve top distinct candidate documents (`doc_groups[g]` = contiguous 192B Waterfall Seats of Document `g`)
    let max_kb_docs = (n_clones / 2 + 3).clamp(4, 10);
    let manual_chunks = split_doc_into_seat_chunks(user_doc_text, 5);
    let retrieved = if manual_chunks.is_empty() {
        kb.retrieve(prompt, prev_u, max_kb_docs)
    } else {
        Vec::new()
    };

    let mut doc_groups: Vec<(String, Vec<String>, bool)> = Vec::new();
    let mut seat_previews: Vec<String> = Vec::with_capacity(12);
    seat_previews.push(format!("Seat 0 [質問]: {}", prompt.trim()));

    for (hi, (hu, ha)) in history.iter().rev().take(2).enumerate() {
        seat_previews.push(format!(
            "履歴 Seat {} [Turn -{}]: U: {} / A: {}",
            hi + 1,
            hi + 1,
            truncate_utf8_bytes(hu, 48),
            truncate_utf8_bytes(ha, 72)
        ));
    }

    if !manual_chunks.is_empty() {
        for (mi, mc) in manual_chunks.iter().enumerate() {
            if seat_previews.len() < 12 {
                seat_previews.push(format!("Doc Seat {} [手貼り]: {}", mi + 1, mc));
            }
        }
        doc_groups.push((String::from(prompt.trim()), manual_chunks, false));
    } else {
        let top_is_strong_chat = retrieved
            .first()
            .map(|(sc, e)| e.is_chat && *sc >= 8.0)
            .unwrap_or(false);

        for (ri, (sc, ent)) in retrieved.iter().enumerate() {
            if top_is_strong_chat && ri >= 1 && !ent.is_chat {
                continue;
            }
            if doc_groups.len() >= max_kb_docs {
                break;
            }
            let chunks = split_doc_into_seat_chunks(&ent.answer, 4);
            if !chunks.is_empty() {
                if seat_previews.len() < 12 {
                    seat_previews.push(format!(
                        "Candidate Doc #{} [BM25={:.1}{}]: {}",
                        doc_groups.len() + 1,
                        sc,
                        if ent.is_chat { "・会話" } else { "" },
                        chunks[0]
                    ));
                }
                doc_groups.push((ent.question.clone(), chunks, ent.is_chat));
            }
        }
    }

    let focus = extract_focus_term(prompt, prev_u);
    let grounded_q_exp = if !focus.is_empty() {
        format!("{}について、参考文の内容をもとに説明してください。", focus)
    } else {
        String::from("参考文の内容を簡潔に要約してください。")
    };
    let grounded_q_sum = if is_summary_request(prompt) {
        String::from("参考テキストの核心を一言〜二文で教えてください。")
    } else if !focus.is_empty() {
        format!("{}に関する記述をわかりやすくまとめてください。", focus)
    } else {
        String::from("与えられた文章の要点をわかりやすくまとめて。")
    };
    let grounded_q_feat = if !focus.is_empty() {
        format!(
            "参考テキストによれば、{}にはどのような特徴や内容がありますか？",
            focus
        )
    } else {
        String::from("この文章で説明されているポイントを短く整理してください。")
    };
    let grounded_q_core = String::from("参考テキストの核心を一言〜二文で教えてください。");

    let build_coherent_seats = |s0: &str,
                                grp_idx: usize,
                                include_hist: bool,
                                as_qa_turn: bool,
                                max_chunks_use: usize,
                                pad_mod3: usize|
     -> Vec<Vec<u8>> {
        let mut seats: Vec<Vec<u8>> = Vec::with_capacity(8);
        let pad_str = match pad_mod3 % 3 {
            1 => "   ",
            2 => "      ",
            _ => "",
        };
        seats.push(format!("{}<|user|>\n{}\n<|assistant|>", pad_str, s0).into_bytes());
        if include_hist {
            for (uq, aa) in history.iter().rev().take(3) {
                if seats.len() >= 8 {
                    break;
                }
                let us = truncate_utf8_bytes(uq.trim(), 72);
                seats.push(format!("<|user|>\n{}\n<|assistant|>\n{}", us, aa.trim()).into_bytes());
            }
        }
        if !doc_groups.is_empty() {
            let g = &doc_groups[grp_idx % doc_groups.len()];
            if as_qa_turn {
                let qs = truncate_utf8_bytes(g.0.trim(), 66);
                let full_a = g.1.join("");
                seats.push(format!("<|user|>\n{}\n<|assistant|>\n{}", qs, full_a).into_bytes());
            } else {
                for (di, ch) in g.1.iter().take(max_chunks_use).enumerate() {
                    if seats.len() >= 8 {
                        break;
                    }
                    seats.push(format!("{}<|doc{}|>\n{}", pad_str, di + 1, ch).into_bytes());
                }
            }
        }
        seats
    };

    // Build `B = n_clones` (`1..32`) genuinely distinct parallel Swarm Clones of the EXACT SAME `< 1M` model!
    let mut seat_batches: Vec<Vec<Vec<u8>>> = Vec::with_capacity(n_clones);
    let mut clone_doc_map: Vec<usize> = Vec::with_capacity(n_clones);

    let templates: [(&str, usize, bool, bool, usize, usize); 32] = [
        (&grounded_q_exp, 0, is_followup_prompt(prompt), false, 4, 0),
        (&grounded_q_sum, 0, is_followup_prompt(prompt), false, 4, 0),
        (&grounded_q_feat, 0, false, false, 4, 0),
        (&grounded_q_exp, 1, false, false, 4, 0),
        (&grounded_q_sum, 1, false, false, 4, 0),
        (&grounded_q_sum, 2, false, false, 4, 0),
        (&grounded_q_sum, 3, false, false, 4, 0),
        (prompt.trim(), 0, true, false, 4, 0),
        // Clones 8..15: deeper docs #2..#5, concise 1-chunk focus, Q&A turn format, and mod-3 phase shifts
        (&grounded_q_core, 0, false, false, 2, 0),
        (&grounded_q_exp, 2, false, false, 4, 0),
        (&grounded_q_exp, 3, false, false, 4, 0),
        (&grounded_q_sum, 4, false, false, 4, 0),
        (&grounded_q_exp, 4, false, false, 4, 0),
        (&grounded_q_sum, 5, false, false, 4, 0),
        (prompt.trim(), 0, true, true, 4, 0),
        (&grounded_q_exp, 0, is_followup_prompt(prompt), false, 4, 1),
        // Clones 16..31: docs #5..#9 + mod-3 Card-Slot translation-invariance ensemble (`+3B`, `+6B`)
        (&grounded_q_sum, 0, false, false, 4, 1),
        (&grounded_q_feat, 1, false, false, 4, 0),
        (&grounded_q_feat, 2, false, false, 4, 0),
        (&grounded_q_exp, 5, false, false, 4, 0),
        (&grounded_q_sum, 6, false, false, 4, 0),
        (&grounded_q_exp, 6, false, false, 4, 0),
        (&grounded_q_sum, 7, false, false, 4, 0),
        (&grounded_q_exp, 7, false, false, 4, 0),
        (&grounded_q_core, 1, false, false, 2, 0),
        (&grounded_q_core, 2, false, false, 2, 0),
        (&grounded_q_exp, 0, false, false, 4, 2),
        (&grounded_q_sum, 0, false, false, 4, 2),
        (&grounded_q_sum, 1, false, false, 4, 1),
        (&grounded_q_sum, 8, false, false, 4, 0),
        (&grounded_q_sum, 9, false, false, 4, 0),
        (prompt.trim(), 1, true, false, 4, 0),
    ];

    for &(q_str, g_idx, inc_h, qa_fmt, max_ch, pad_m3) in templates.iter().take(n_clones) {
        seat_batches.push(build_coherent_seats(
            q_str, g_idx, inc_h, qa_fmt, max_ch, pad_m3,
        ));
        clone_doc_map.push(g_idx);
    }

    let council_k = seat_batches
        .iter()
        .map(|s| s.len().clamp(3, 8))
        .max()
        .unwrap_or(4);
    let eff_tau = early_exit_tau;

    // Execute ALL `n_clones` Swarm Clones in ONE GPU batch pass!
    let raw_outs = gen_fn(
        &seat_batches,
        L_SH_BYTES,
        max_pixels,
        pmi_lambda,
        eff_tau,
        1.25,
    );

    // Score each clone against ITS OWN assigned coherent document + prompt + history!
    let mut best_idx = 0usize;
    let mut best_score = f32::NEG_INFINITY;
    let mut best_reply = String::new();
    let mut best_eos = true;
    let mut best_utf8 = true;
    let mut avg_spk_out = 0.0f64;
    let mut clone_outputs: Vec<(usize, f32, String)> = Vec::with_capacity(n_clones);

    for (ci, (raw_txt, has_eos, valid_utf8, avg_spk, mean_lp)) in raw_outs.into_iter().enumerate() {
        let mut ref_c = String::from(prompt);
        if !doc_groups.is_empty() {
            let g = &doc_groups[clone_doc_map[ci] % doc_groups.len()];
            for ch in &g.1 {
                ref_c.push(' ');
                ref_c.push_str(ch);
            }
        }
        for (_, ha) in history.iter().rev().take(2) {
            ref_c.push(' ');
            ref_c.push_str(ha);
        }
        let cleaned = trim_ungrounded_tail_sentences(&raw_txt, &ref_c);
        let mut sc = score_swarm_candidate(&cleaned, has_eos, mean_lp, prompt, &ref_c);
        let grp_rank = if doc_groups.is_empty() {
            0
        } else {
            clone_doc_map[ci] % doc_groups.len()
        };
        sc -= (grp_rank as f32) * 0.28;

        clone_outputs.push((ci, sc, cleaned.clone()));
        if sc > best_score {
            best_score = sc;
            best_idx = ci;
            best_reply = cleaned;
            best_eos = has_eos;
            best_utf8 = valid_utf8;
            avg_spk_out = avg_spk;
        }
    }

    SwarmTurnResult {
        reply: best_reply,
        latency_ms: t0.elapsed().as_secs_f64() * 1000.0,
        swarm_clones: n_clones,
        council_k,
        doc_seats_count: doc_groups.len(),
        history_turns: history.len(),
        avg_speakers: avg_spk_out,
        has_eos: best_eos,
        valid_utf8: best_utf8,
        winning_clone: best_idx,
        seat_previews,
        clone_outputs,
    }
}

pub(crate) enum ChatWaterfallEngine {
    Dense1M(WaterfallCouncil1M),
    MesMoe(crate::waterfall_mes_moe::WaterfallMesMoe),
}

impl ChatWaterfallEngine {
    pub(crate) fn total_params_allocated(&self) -> usize {
        match self {
            Self::Dense1M(m) => m.total_params_allocated(),
            Self::MesMoe(m) => m.total_params_allocated(),
        }
    }

    pub(crate) fn total_params_active(&self) -> usize {
        match self {
            Self::Dense1M(m) => m.total_params_active(),
            Self::MesMoe(m) => m.total_params_active(),
        }
    }

    pub(crate) fn generate_batch_raw_seats_scored(
        &self,
        seat_batches: &[Vec<Vec<u8>>],
        l_sh: usize,
        max_pixels: usize,
        pmi_lambda: f32,
        early_exit_tau: f32,
        stop_check_boost: f32,
    ) -> Vec<(String, bool, bool, f64, f32)> {
        match self {
            Self::Dense1M(m) => m.generate_batch_raw_seats_scored(
                seat_batches,
                l_sh,
                max_pixels,
                pmi_lambda,
                early_exit_tau,
                stop_check_boost,
            ),
            Self::MesMoe(m) => m.generate_batch_raw_seats_scored(
                seat_batches,
                l_sh,
                max_pixels,
                pmi_lambda,
                early_exit_tau,
                stop_check_boost,
            ),
        }
    }
}

pub(crate) fn load_best_or_fallback(ckpt_dir: &str) -> (ChatWaterfallEngine, String, usize, f64) {
    let candidates = [
        ckpt_dir,
        DEFAULT_CKPT_DIR,
        "checkpoints_waterfall_swarm/v3_1m_general_ja",
        "checkpoints_waterfall_mes_moe/1m",
    ];
    for dir in candidates {
        if let Ok((m, st, vb)) = WaterfallCouncil1M::load_checkpoint(dir, "best", 32 * 300) {
            return (ChatWaterfallEngine::Dense1M(m), dir.to_string(), st, vb);
        }
        if let Ok((m, st, vb)) =
            crate::waterfall_mes_moe::WaterfallMesMoe::load_checkpoint(dir, "best", 32 * 300)
        {
            return (ChatWaterfallEngine::MesMoe(m), dir.to_string(), st, vb);
        }
    }
    panic!(
        "Failed to load GALWF1M4 / GALWFMES checkpoint from `{}` or `checkpoints_waterfall_mes_moe/1m`",
        ckpt_dir
    );
}
