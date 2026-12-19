#[allow(unused_imports)]
use super::*;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PairKind {
    OnPolicyMute = 0,
    DistractorHijack = 1,
    HumanOasst = 2,
    AntiLoopEos = 3,
}

impl PairKind {
    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::OnPolicyMute => "OnPol-Mute",
            Self::DistractorHijack => "Dist-Rej",
            Self::HumanOasst => "OASST-Hum",
            Self::AntiLoopEos => "Anti-Loop",
        }
    }
}

#[derive(Clone)]
pub(crate) struct DpoPair {
    pub(crate) prem_shards: Vec<usize>,  // [K * L_sh]
    pub(crate) in_chair_prefix: Vec<u8>, // empty for boundary-aligned mode, or `<|user|>\n...\n<|assistant|>\n`
    pub(crate) chosen: Vec<u8>,
    pub(crate) chosen_has_eos: bool,
    pub(crate) rejected: Vec<u8>,
    pub(crate) rejected_has_eos: bool,
    pub(crate) kind: PairKind,
}

#[derive(Clone)]
pub(crate) struct SftTurn {
    pub(crate) prompt: Vec<u8>,
    pub(crate) response: Vec<u8>,
}

pub(crate) fn load_sft_turns(path: &str) -> Vec<SftTurn> {
    let mut turns = Vec::new();
    if let Ok(raw) = fs::read(path) {
        let mut pos = 0usize;
        while pos + 8 <= raw.len() {
            let plen =
                u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]]) as usize;
            let rlen = u32::from_le_bytes([raw[pos + 4], raw[pos + 5], raw[pos + 6], raw[pos + 7]])
                as usize;
            pos += 8;
            if pos + plen + rlen > raw.len() {
                break;
            }
            if plen > 0 && rlen > 0 {
                turns.push(SftTurn {
                    prompt: raw[pos..pos + plen].to_vec(),
                    response: raw[pos + plen..pos + plen + rlen].to_vec(),
                });
            }
            pos += plen + rlen;
        }
    }
    turns
}

pub(crate) fn format_user_header(prompt: &[u8]) -> Vec<u8> {
    let mut v = Vec::with_capacity(28 + prompt.len());
    v.extend_from_slice(b"<|user|>\n");
    v.extend_from_slice(prompt);
    v.extend_from_slice(b"\n<|assistant|>");
    v
}

/// Minimal RFC-8259 JSON string extractor for `"content": "..."` fields inside `oasst2_{ja,en}.jsonl`.
pub(crate) fn parse_json_escaped_str(s: &[u8], start_quote: usize) -> Option<(String, usize)> {
    if start_quote >= s.len() || s[start_quote] != b'"' {
        return None;
    }
    let mut out = Vec::with_capacity(128);
    let mut i = start_quote + 1;
    while i < s.len() {
        let b = s[i];
        if b == b'"' {
            return String::from_utf8(out).ok().map(|st| (st, i + 1));
        } else if b == b'\\' && i + 1 < s.len() {
            let esc = s[i + 1];
            match esc {
                b'"' | b'\\' | b'/' => {
                    out.push(esc);
                    i += 2;
                }
                b'n' => {
                    out.push(b'\n');
                    i += 2;
                }
                b'r' => {
                    out.push(b'\r');
                    i += 2;
                }
                b't' => {
                    out.push(b'\t');
                    i += 2;
                }
                b'u' if i + 5 < s.len() => {
                    if let Ok(hex) = std::str::from_utf8(&s[i + 2..i + 6]) {
                        if let Ok(cp) = u32::from_str_radix(hex, 16) {
                            if let Some(ch) = char::from_u32(cp) {
                                let mut buf = [0u8; 4];
                                out.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
                            }
                        }
                    }
                    i += 6;
                }
                _ => {
                    out.push(esc);
                    i += 2;
                }
            }
        } else {
            out.push(b);
            i += 1;
        }
    }
    None
}

pub(crate) fn response_quality_score(resp: &str) -> i32 {
    let blen = resp.len();
    if blen < 8 || blen > 600 {
        return -100;
    }
    let mut sc = 50i32;
    if (36..=340).contains(&blen) {
        sc += 25;
    } else if blen < 20 {
        sc -= 30;
    }
    for bad in [
        "As an AI",
        "language model",
        "OpenAI",
        "ChatGPT",
        "翻訳",
        "申し訳ありませんが、私には",
    ] {
        if resp.contains(bad) {
            sc -= 45;
        }
    }
    // Check 8-byte sliding window repetition ratio
    let bytes = resp.as_bytes();
    if bytes.len() >= 32 {
        let mut seen = 0usize;
        for i in (0..bytes.len() - 8).step_by(4) {
            let pat = &bytes[i..i + 8];
            if bytes[i + 8..].windows(8).any(|w| w == pat) {
                seen += 1;
            }
        }
        let tot = (bytes.len() - 8) / 4 + 1;
        if seen * 4 > tot {
            sc -= 40;
        }
    }
    if resp.ends_with('。')
        || resp.ends_with('.')
        || resp.ends_with('!')
        || resp.ends_with('`')
        || resp.ends_with('}')
    {
        sc += 12;
    }
    sc
}

pub(crate) fn mine_oasst2_sibling_pairs(
    paths: &[&str],
    k: usize,
    l_sh: usize,
    max_pairs: usize,
) -> Vec<DpoPair> {
    let mut by_prompt: HashMap<String, Vec<String>> = HashMap::new();
    for &p in paths {
        let Ok(file) = File::open(p) else { continue };
        let reader = BufReader::new(file);
        for line_res in reader.lines().take(120_000) {
            let Ok(line) = line_res else { continue };
            let lb = line.as_bytes();
            let mut pos = 0usize;
            let mut roles_contents: Vec<(String, String)> = Vec::with_capacity(4);
            while pos + 12 < lb.len() && roles_contents.len() < 2 {
                let Some(rk) = line[pos..].find("\"role\"") else {
                    break;
                };
                let r_q0 = pos + rk + 6;
                let Some(rq_rel) = line[r_q0..].find('"') else {
                    break;
                };
                let Some((role, after_r)) = parse_json_escaped_str(lb, r_q0 + rq_rel) else {
                    break;
                };
                let Some(ck) = line[after_r..].find("\"content\"") else {
                    break;
                };
                let c_q0 = after_r + ck + 9;
                let Some(cq_rel) = line[c_q0..].find('"') else {
                    break;
                };
                let Some((content, after_c)) = parse_json_escaped_str(lb, c_q0 + cq_rel) else {
                    break;
                };
                roles_contents.push((role, content));
                pos = after_c;
            }
            if roles_contents.len() >= 2
                && (roles_contents[0].0 == "user" || roles_contents[0].0 == "human")
                && (roles_contents[1].0 == "assistant" || roles_contents[1].0 == "gpt")
            {
                let up = roles_contents[0].1.trim().to_string();
                let ar = roles_contents[1].1.trim().to_string();
                if (8..=380).contains(&up.len()) && (10..=340).contains(&ar.len()) {
                    let entry = by_prompt.entry(up).or_default();
                    if !entry.contains(&ar) && entry.len() < 6 {
                        entry.push(ar);
                    }
                }
            }
        }
    }

    let mut out = Vec::new();
    let mut keys: Vec<String> = by_prompt.keys().cloned().collect();
    keys.sort();
    for up in keys {
        if out.len() >= max_pairs {
            break;
        }
        let cands = &by_prompt[&up];
        if cands.len() < 2 {
            continue;
        }
        let mut scored: Vec<(i32, &String)> = cands
            .iter()
            .map(|r| (response_quality_score(r), r))
            .collect();
        scored.sort_by(|a, b| b.0.cmp(&a.0));
        let (best_sc, best_r) = scored[0];
        let (worst_sc, worst_r) = scored[scored.len() - 1];
        if best_sc >= 60 && best_sc - worst_sc >= 18 {
            let hdr = format_user_header(up.as_bytes());
            let prem = pack_context_into_shards(&hdr, k, l_sh);
            out.push(DpoPair {
                prem_shards: prem,
                in_chair_prefix: Vec::new(),
                chosen: best_r.as_bytes().to_vec(),
                chosen_has_eos: true,
                rejected: worst_r.as_bytes().to_vec(),
                rejected_has_eos: true,
                kind: PairKind::HumanOasst,
            });
        }
    }
    out
}

/// Fast batched GPU rollout on `ref_model` (`mute = true`) generating genuine on-policy ungrounded hallucinations!
pub(crate) fn generate_batched_mute_rollouts(
    ref_model: &WaterfallCouncilV2,
    turns: &[SftTurn],
    n_rollouts: usize,
    gen_len: usize,
    k: usize,
    l_sh: usize,
    orth_logits: Option<(f32, f32)>,
    rng: &mut Rng,
) -> Vec<DpoPair> {
    let chunk_b = 64usize;
    let mut pairs = Vec::with_capacity(n_rollouts);
    let mut done = 0usize;

    while done < n_rollouts {
        let cb = (n_rollouts - done).min(chunk_b);
        let mut batch_turns: Vec<&SftTurn> = Vec::with_capacity(cb);
        for _ in 0..cb {
            let mut pick = &turns[(rng.next_u64() as usize) % turns.len()];
            for _ in 0..4 {
                if pick.response.len() <= 280 {
                    break;
                }
                pick = &turns[(rng.next_u64() as usize) % turns.len()];
            }
            batch_turns.push(pick);
        }

        // Start Chair with `'\n'` and roll out `gen_len` steps in `mute = true` (O(1) pure Chair pass!)
        let mut seqs: Vec<Vec<usize>> = (0..cb).map(|_| vec![b'\n' as usize]).collect();
        let mut finished = vec![false; cb];
        let mut gen_bytes: Vec<Vec<u8>> = (0..cb).map(|_| Vec::with_capacity(gen_len)).collect();

        for step_t in 0..gen_len {
            let cur_len = step_t + 1;
            let mut flat_x = Vec::with_capacity(cb * cur_len);
            for bi in 0..cb {
                flat_x.extend_from_slice(&seqs[bi]);
            }
            let (lg, _) = ref_model.forward_logits_with_u0(
                &[],
                &flat_x,
                cb,
                1,
                l_sh,
                cur_len,
                true,
                orth_logits,
            );
            for bi in 0..cb {
                if finished[bi] {
                    seqs[bi].push(b'\n' as usize);
                    continue;
                }
                let row_off = (bi * cur_len + (cur_len - 1)) * 272;
                let row = &lg[row_off..row_off + 257];
                // Sample with mild temperature T = 0.65 (top-8 candidates) so rollouts reflect natural on-policy errors
                let inv_t = 1.0f32 / 0.65f32;
                let mut top8 = [(0usize, f32::NEG_INFINITY); 8];
                for (vi, &zv) in row.iter().enumerate() {
                    let s = zv * inv_t;
                    if s > top8[7].1 {
                        top8[7] = (vi, s);
                        for k_s in (1..8).rev() {
                            if top8[k_s].1 > top8[k_s - 1].1 {
                                top8.swap(k_s, k_s - 1);
                            } else {
                                break;
                            }
                        }
                    }
                }
                let mx = top8[0].1;
                let mut p_sum = 0.0f32;
                let mut p8 = [0.0f32; 8];
                for idx in 0..8 {
                    p8[idx] = (top8[idx].1 - mx).exp();
                    p_sum += p8[idx];
                }
                let draw = rng.uniform_f32() * p_sum.max(1e-12);
                let mut acc = 0.0f32;
                let mut tok = top8[0].0;
                for idx in 0..8 {
                    acc += p8[idx];
                    if draw <= acc {
                        tok = top8[idx].0;
                        break;
                    }
                }
                if tok == EOS_TOKEN || tok >= 256 {
                    finished[bi] = true;
                    seqs[bi].push(b'\n' as usize);
                } else {
                    gen_bytes[bi].push(tok as u8);
                    seqs[bi].push(tok);
                }
            }
            if finished.iter().all(|&f| f) {
                break;
            }
        }

        for bi in 0..cb {
            let t_ref = batch_turns[bi];
            if gen_bytes[bi].len() >= 12 && gen_bytes[bi] != t_ref.response {
                let hdr = format_user_header(&t_ref.prompt);
                let prem = pack_context_into_shards(&hdr, k, l_sh);
                let chosen_trunc = truncate_utf8_clean(&t_ref.response, 300);
                pairs.push(DpoPair {
                    prem_shards: prem,
                    in_chair_prefix: Vec::new(),
                    chosen: chosen_trunc,
                    chosen_has_eos: true,
                    rejected: gen_bytes[bi].clone(),
                    rejected_has_eos: finished[bi],
                    kind: PairKind::OnPolicyMute,
                });
            }
        }
        done += cb;
    }
    pairs
}

pub(crate) fn truncate_utf8_clean(bytes: &[u8], max_b: usize) -> Vec<u8> {
    if bytes.len() <= max_b {
        return bytes.to_vec();
    }
    let s = String::from_utf8_lossy(bytes);
    let mut end = 0usize;
    for (idx, ch) in s.char_indices() {
        if idx + ch.len_utf8() > max_b {
            break;
        }
        end = idx + ch.len_utf8();
    }
    s.as_bytes()[..end.max(1)].to_vec()
}

pub(crate) fn make_stuttered_or_bleed_negative(resp: &[u8], variant: usize) -> (Vec<u8>, bool) {
    let s = String::from_utf8_lossy(resp);
    let chars: Vec<char> = s.chars().collect();
    if variant % 2 == 0 && chars.len() >= 16 {
        // Phrase repetition loop negative: repeats a middle clause 3 times
        let mid0 = chars.len() / 4;
        let mid1 = (mid0 + (chars.len() / 3).clamp(6, 28)).min(chars.len());
        let mut out = String::with_capacity(resp.len() + 96);
        for &c in &chars[..mid1] {
            out.push(c);
        }
        let clause: String = chars[mid0..mid1].iter().collect();
        out.push_str(&clause);
        out.push_str(&clause);
        (truncate_utf8_clean(out.as_bytes(), 300), false)
    } else {
        // Role-bleed / missing-EOS rambling negative
        let cut = truncate_utf8_clean(resp, 230);
        let mut out = cut;
        out.extend_from_slice(b"\n<|user|>\n");
        (out, false)
    }
}

pub(crate) fn build_dpo_corpus(
    ref_model: &WaterfallCouncilV2,
    turns: &[SftTurn],
    k: usize,
    l_sh: usize,
    orth_logits: Option<(f32, f32)>,
    n_mute_rollouts: usize,
) -> (Vec<DpoPair>, Vec<DpoPair>) {
    let mut rng = Rng::new(20261230);
    let t0 = Instant::now();

    // 1. Real LLM-jp Native Japanese Multi-Candidate Human Preference Pairs (`oasst2-33k-ja` + `oasst1-21k-ja` + `hh-rlhf-12k-ja`)
    let mut oasst_pairs = mine_oasst2_sibling_pairs(
        &[
            "data/flagship/raw/oasst2_ja.jsonl",
            "data/fw_uc_raw/llmjp_oasst1_ja.jsonl",
        ],
        k,
        l_sh,
        6000,
    );
    if let Ok(hh_raw) = fs::read_to_string("data/fw_uc_raw/llmjp_hhrlhf_ja.jsonl") {
        for line in hh_raw.lines() {
            if oasst_pairs.len() >= 10000 {
                break;
            }
            let lb = line.as_bytes();
            let Some(vk) = line.find("\"value\"") else {
                continue;
            };
            let Some(vq) = line[vk + 7..].find('"') else {
                continue;
            };
            let Some((up, _)) = parse_json_escaped_str(lb, vk + 7 + vq) else {
                continue;
            };
            let Some(ck) = line.find("\"chosen\"") else {
                continue;
            };
            let Some(cq) = line[ck + 8..].find('"') else {
                continue;
            };
            let Some((ch_s, _)) = parse_json_escaped_str(lb, ck + 8 + cq) else {
                continue;
            };
            let Some(rk) = line.find("\"rejected\"") else {
                continue;
            };
            let Some(rq) = line[rk + 10..].find('"') else {
                continue;
            };
            let Some((rj_s, _)) = parse_json_escaped_str(lb, rk + 10 + rq) else {
                continue;
            };
            let (up_t, ch_t, rj_t) = (up.trim(), ch_s.trim(), rj_s.trim());
            if (8..=420).contains(&up_t.len())
                && (16..=320).contains(&ch_t.len())
                && (12..=320).contains(&rj_t.len())
                && ch_t != rj_t
            {
                let hdr = format_user_header(up_t.as_bytes());
                oasst_pairs.push(DpoPair {
                    prem_shards: pack_context_into_shards(&hdr, k, l_sh),
                    in_chair_prefix: Vec::new(),
                    chosen: ch_t.as_bytes().to_vec(),
                    chosen_has_eos: true,
                    rejected: rj_t.as_bytes().to_vec(),
                    rejected_has_eos: true,
                    kind: PairKind::HumanOasst,
                });
            }
        }
    }

    // 2. On-Policy Batched Null-Agent (`Mute`) Hallucination Rollouts from `ref_model`
    let mute_pairs = generate_batched_mute_rollouts(
        ref_model,
        turns,
        n_mute_rollouts,
        112,
        k,
        l_sh,
        orth_logits,
        &mut rng,
    );

    // 3. Distractor-Hijacked Council Rejections (True prompt in even seats, Distractor prompt in odd seats!)
    let mut dist_pairs = Vec::with_capacity(4800);
    for _ in 0..6400 {
        if dist_pairs.len() >= 4800 {
            break;
        }
        let ta = &turns[(rng.next_u64() as usize) % turns.len()];
        let tb = &turns[(rng.next_u64() as usize) % turns.len()];
        if ta.prompt == tb.prompt || ta.response.len() > 300 || tb.response.len() > 300 {
            continue;
        }
        let hdr_a = format_user_header(&ta.prompt);
        let hdr_b = format_user_header(&tb.prompt);
        let mut prem_a = pack_context_into_shards(&hdr_a, k, l_sh);
        let prem_b = pack_context_into_shards(&hdr_b, k, l_sh);
        let a_shards = hdr_a.len().div_ceil(l_sh).max(1).min(k - 1);
        // Inject distractor shards into odd Reviewer seats upstream of immediate prompt shards (and seat 1 if k>=4 && a_shards<=1)
        let mut injected = false;
        for j in a_shards..k {
            if (j & 1) == 1 {
                prem_a[j * l_sh..(j + 1) * l_sh].copy_from_slice(&prem_b[0..l_sh]);
                injected = true;
            }
        }
        if !injected && k >= 2 {
            prem_a[(k - 1) * l_sh..k * l_sh].copy_from_slice(&prem_b[0..l_sh]);
        }
        dist_pairs.push(DpoPair {
            prem_shards: prem_a,
            in_chair_prefix: Vec::new(),
            chosen: truncate_utf8_clean(&ta.response, 300),
            chosen_has_eos: true,
            rejected: truncate_utf8_clean(&tb.response, 300),
            rejected_has_eos: true,
            kind: PairKind::DistractorHijack,
        });
    }

    // 4. Anti-Loop & Clean-`<EOS=256>` Structural Pairs (LCP-masked so shared prefix never receives negative gradient!)
    let mut loop_pairs = Vec::with_capacity(4000);
    for idx in 0..5600 {
        if loop_pairs.len() >= 4000 {
            break;
        }
        let ta = &turns[(rng.next_u64() as usize) % turns.len()];
        if ta.response.len() > 260 {
            continue;
        }
        let (rej_b, rej_eos) = make_stuttered_or_bleed_negative(&ta.response, idx);
        let in_chair = (idx % 2 == 1) && (ta.prompt.len() + ta.response.len() + 36 < 330);
        let (prem, pref) = if in_chair {
            let prev = &turns[(rng.next_u64() as usize) % turns.len()];
            let mut pblk = format_user_header(&prev.prompt);
            pblk.push(b'\n');
            pblk.extend_from_slice(&prev.response);
            let mut ic = format_user_header(&ta.prompt);
            ic.push(b'\n');
            (pack_context_into_shards(&pblk, k, l_sh), ic)
        } else {
            let hdr = format_user_header(&ta.prompt);
            (pack_context_into_shards(&hdr, k, l_sh), Vec::new())
        };
        loop_pairs.push(DpoPair {
            prem_shards: prem,
            in_chair_prefix: pref,
            chosen: ta.response.clone(),
            chosen_has_eos: true,
            rejected: rej_b,
            rejected_has_eos: rej_eos,
            kind: PairKind::AntiLoopEos,
        });
    }

    println!(
        "  [DPO PAIR BUILDER ({:.2}s)] Mined {} OASST2-Human + {} OnPolicy-Mute + {} Distractor-Reject + {} AntiLoop-EOS pairs",
        t0.elapsed().as_secs_f64(), oasst_pairs.len(), mute_pairs.len(), dist_pairs.len(), loop_pairs.len()
    );

    // Stratified Held-Out Val (16 per available category -> ~64 val pairs) + Shuffled Balanced Train Pool
    let mut val_pool = Vec::new();
    let mut train_pool = Vec::new();
    for mut bucket in [mute_pairs, dist_pairs, oasst_pairs, loop_pairs] {
        let v_take = (bucket.len() / 10).clamp(8.min(bucket.len()), 20.min(bucket.len()));
        for p in bucket.drain(..v_take) {
            val_pool.push(p);
        }
        train_pool.extend(bucket);
    }

    // Upsample OnPolicy-Mute slightly (2x) in train_pool so on-policy grounding stays at ~35% weight!
    let extra_onpol: Vec<DpoPair> = train_pool
        .iter()
        .filter(|p| p.kind == PairKind::OnPolicyMute)
        .cloned()
        .collect();
    train_pool.extend(extra_onpol);

    // Fisher-Yates shuffle
    for i in (1..train_pool.len()).rev() {
        let j = (rng.next_u64() as usize) % (i + 1);
        train_pool.swap(i, j);
    }
    (train_pool, val_pool)
}
