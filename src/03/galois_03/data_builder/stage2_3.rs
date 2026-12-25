//! Stage-2 (`<|think|>` SFT), Stage-3 (DPO + Verifiable RLVR), and Axis-3 (`ZBT`)
//! Continual Adaptation Dataset Builders for `Galois-03 base-145m`.
//!
//! Replaces `scripts/galois_03/build_s2_s3_zbt.py` (`galois 03 data s2-s3`).

use std::collections::{HashMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::shared::sha256::{norm_hash64, SplitMix64};
use crate::tools::net::{
    download_many, extract_parquet_bool_list, extract_parquet_conv_turns, extract_parquet_str_list,
    fetch_json, for_each_parquet_row, list_parquet_urls, row_i64, row_str, stream_remote_gz_lines,
};
use crate::tools::text::{
    char_prefix, has_repeat_char, has_simplified_zh, normalize_fullwidth_ascii, normalize_newlines,
};

use super::common::{
    generate_antiprior_episode, write_verified_manifest, DecontamGuard, AI_META_BOILERPLATE,
    G03_DATA_ROOT,
};

const SEED: u64 = 20261221;
const CACHE_DIR: &str = "/tmp/g03_shard_cache";

const DANGLING_TURN1_PREFIXES: &[&str] = &[
    "この文章",
    "その文章",
    "次の文章",
    "以下の文章",
    "上記の",
    "下記の",
    "添付の",
    "先ほどの",
    "さっきの",
];

fn norm_text(s: &str) -> String {
    normalize_fullwidth_ascii(&normalize_newlines(s))
}

fn is_clean_dialogue_turn(u: &str, a: &str, is_first_turn: bool, max_bytes: usize) -> bool {
    if u.chars().count() < 4 || a.chars().count() < 12 {
        return false;
    }
    if has_repeat_char(a, 25) || has_simplified_zh(u) || has_simplified_zh(a) {
        return false;
    }
    if AI_META_BOILERPLATE
        .iter()
        .any(|b| u.contains(b) || a.contains(b))
    {
        return false;
    }
    if is_first_turn
        && DANGLING_TURN1_PREFIXES.iter().any(|p| u.starts_with(p))
        && u.chars().count() < 90
        && !u.contains('\n')
    {
        return false;
    }
    let tot_b = u.len() + a.len();
    (24..=max_bytes).contains(&tot_b)
}

fn strip_html_think_tags(s: &str) -> (Option<String>, String) {
    let trimmed = s.trim();
    if let Some(rest) = trimmed.strip_prefix("<think>") {
        if let Some((th, ans)) = rest.split_once("</think>") {
            let th_t = th.trim();
            let ans_t = ans.trim();
            if !ans_t.is_empty() {
                return (Some(th_t.to_string()), ans_t.to_string());
            }
        }
    }
    (None, trimmed.to_string())
}

fn write_jsonl_split(
    records: &[Value],
    train_p: &Path,
    val_p: &Path,
    val_n: usize,
) -> Result<(usize, usize), String> {
    if let Some(p) = train_p.parent() {
        fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
    }
    let split = records.len().min(val_n);
    let val_recs = &records[..split];
    let tr_recs = &records[split..];
    for (path, subset) in [(train_p, tr_recs), (val_p, val_recs)] {
        let tmp = PathBuf::from(format!("{}.tmp.{}", path.display(), std::process::id()));
        {
            let mut w = BufWriter::new(
                File::create(&tmp).map_err(|e| format!("create {}: {}", tmp.display(), e))?,
            );
            for rec in subset {
                serde_json::to_writer(&mut w, rec).map_err(|e| format!("serialize: {}", e))?;
                w.write_all(b"\n")
                    .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
            }
            w.flush()
                .map_err(|e| format!("flush {}: {}", tmp.display(), e))?;
        }
        fs::rename(&tmp, path).map_err(|e| format!("rename {}: {}", path.display(), e))?;
    }
    Ok((tr_recs.len(), val_recs.len()))
}

pub fn build_stage2_3_zbt(guard: &DecontamGuard) -> Result<(), String> {
    let t0 = Instant::now();
    let mut rng = SplitMix64::new(SEED);
    let cache = Path::new(CACHE_DIR);
    fs::create_dir_all(cache).map_err(|e| format!("mkdir {}: {}", CACHE_DIR, e))?;
    println!(
        "[S2/S3/ZBT] Loaded {} decontamination lock hashes",
        guard.hashes.len()
    );

    let magpie_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/llm-jp/magpie-sft-v1.0/parquet/default/train",
    )?;
    let ext_wiki_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/llm-jp/extraction-wiki-ja/parquet/v0.3/train",
    )?;
    let auto_qa_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/cl-nagoya/auto-wiki-qa/parquet/default/train",
    )?;
    let r1_qa_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/hpprc/r1-distill-qwen-pseudo-qa/parquet/default/train",
    )?;
    let openr1_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/open-r1/OpenR1-Math-220k/parquet/default/train",
    )?;
    let smol_meta = fetch_json(
        "https://huggingface.co/api/datasets/HuggingFaceTB/smoltalk2/parquet/Preference",
        4,
    )?;
    let smol_pref_0 = smol_meta
        .get("tulu_3_8b_pref_mix_Qwen3_32B_Qwen3_0.6B_think")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .ok_or_else(|| "missing smoltalk2 preference URL".to_string())?
        .to_string();
    let gsm8k_urls =
        list_parquet_urls("https://huggingface.co/api/datasets/openai/gsm8k/parquet/main/train")?;

    let dl_jobs = vec![
        (magpie_urls[0].clone(), cache.join("magpie_ja_0.parquet")),
        (
            ext_wiki_urls[0].clone(),
            cache.join("extraction_wiki_ja_v03_0.parquet"),
        ),
        (
            auto_qa_urls[0].clone(),
            cache.join("auto_wiki_qa_0.parquet"),
        ),
        (
            auto_qa_urls[1].clone(),
            cache.join("auto_wiki_qa_1.parquet"),
        ),
        (r1_qa_urls[0].clone(), cache.join("r1_pseudo_qa_0.parquet")),
        (r1_qa_urls[1].clone(), cache.join("r1_pseudo_qa_1.parquet")),
        (openr1_urls[0].clone(), cache.join("openr1_math_0.parquet")),
        (openr1_urls[1].clone(), cache.join("openr1_math_1.parquet")),
        (smol_pref_0, cache.join("smoltalk2_qwen3_pref_0.parquet")),
        (gsm8k_urls[0].clone(), cache.join("gsm8k_train_0.parquet")),
    ];
    println!(
        "[S2/S3/ZBT] Ensuring {} post-training Parquet shards (8 workers)...",
        dl_jobs.len()
    );
    download_many(&dl_jobs, 8, 4096)?;

    let mut sft_records: Vec<Value> = Vec::new();
    let mut dpo_records: Vec<Value> = Vec::new();
    let mut rlvr_records: Vec<Value> = Vec::new();
    let mut seen_sft: HashSet<u64> = HashSet::new();
    let mut seen_dpo: HashSet<u64> = HashSet::new();

    let mut add_sft =
        |prompt: &str, response: &str, category: &str, source: &str, max_seq_b: usize| -> bool {
            if guard.is_leaked(prompt) || guard.is_leaked(response) {
                return false;
            }
            let tot = prompt.len() + response.len();
            if tot > max_seq_b || response.len() < 12 {
                return false;
            }
            let key = norm_hash64(&format!("{}\0{}", prompt, response));
            if !seen_sft.insert(key) {
                return false;
            }
            sft_records.push(json!({
                "prompt": prompt,
                "response": response,
                "category": category,
                "source": source,
                "seq_bytes": tot,
            }));
            true
        };

    let mut add_dpo = |prompt: &str,
                       chosen: &str,
                       rejected: &str,
                       category: &str,
                       source: &str,
                       max_seq_b: usize|
     -> bool {
        if chosen == rejected || guard.is_leaked(prompt) || guard.is_leaked(chosen) {
            return false;
        }
        if prompt.len() + chosen.len().max(rejected.len()) > max_seq_b
            || chosen.len() < 12
            || rejected.len() < 8
        {
            return false;
        }
        let key = norm_hash64(&format!("{}\0{}", prompt, char_prefix(chosen, 160)));
        if !seen_dpo.insert(key) {
            return false;
        }
        dpo_records.push(json!({
            "prompt": prompt,
            "chosen": chosen,
            "rejected": rejected,
            "category": category,
            "source": source,
        }));
        true
    };

    // A. Wikipedia Passage Pool
    println!("[S2/S3/ZBT] Indexing Wikipedia passages & grounded QA...");
    let mut passages_by_id: HashMap<i64, (String, String, Vec<(String, String)>)> = HashMap::new();
    for idx_sh in [0usize, 1usize] {
        for_each_parquet_row(
            &cache.join(format!("auto_wiki_qa_{}.parquet", idx_sh)),
            &["passage_id", "title", "query", "answer", "text"],
            |row| {
                let Some(pid) = row_i64(row, "passage_id") else {
                    return true;
                };
                let title = norm_text(row_str(row, "title").unwrap_or(""));
                let text = norm_text(row_str(row, "text").unwrap_or(""));
                let q = norm_text(row_str(row, "query").unwrap_or(""));
                let a = norm_text(row_str(row, "answer").unwrap_or(""));
                if text.chars().count() < 60 || title.is_empty() || q.is_empty() || a.is_empty() {
                    return true;
                }
                let entry = passages_by_id
                    .entry(pid)
                    .or_insert_with(|| (title, text, Vec::new()));
                if entry.2.len() < 5 {
                    entry.2.push((q, a));
                }
                true
            },
        )?;
    }

    let mut r1_rich_by_pid: HashMap<i64, Vec<(String, String)>> = HashMap::new();
    for idx_sh in [0usize, 1usize] {
        for_each_parquet_row(
            &cache.join(format!("r1_pseudo_qa_{}.parquet", idx_sh)),
            &["passage_id", "query", "answer"],
            |row| {
                let Some(pid) = row_i64(row, "passage_id") else {
                    return true;
                };
                if !passages_by_id.contains_key(&pid) {
                    return true;
                }
                let q = norm_text(row_str(row, "query").unwrap_or(""));
                let a = norm_text(row_str(row, "answer").unwrap_or(""));
                let qc = q.chars().count();
                let ac = a.chars().count();
                if (8..=140).contains(&qc) && (40..=750).contains(&ac) && !has_repeat_char(&a, 25) {
                    let lst = r1_rich_by_pid.entry(pid).or_default();
                    if lst.len() < 3 {
                        lst.push((q, a));
                    }
                }
                true
            },
        )?;
    }

    let mut all_pids: Vec<i64> = passages_by_id.keys().copied().collect();
    all_pids.sort_unstable();
    rng.shuffle(&mut all_pids);
    let zv_end = all_pids.len().min(400);
    let zt_end = all_pids.len().min(3200);
    let zbt_val_pids = &all_pids[..zv_end];
    let zbt_train_pids = &all_pids[zv_end..zt_end];
    let posttrain_pids = &all_pids[zt_end..];

    let mut openbook_count = 0usize;
    let mut closed_direct_count = 0usize;
    let mut faith_dpo_count = 0usize;
    for (idx_p, &pid) in posttrain_pids.iter().enumerate() {
        if openbook_count >= 55_000 && closed_direct_count >= 28_000 {
            break;
        }
        let (title, text, short_qas) = &passages_by_id[&pid];
        let rich_qas = r1_rich_by_pid.get(&pid);
        let d1_pid = posttrain_pids[(idx_p + 137) % posttrain_pids.len()];
        let d2_pid = posttrain_pids[(idx_p + 521) % posttrain_pids.len()];
        let (d1_title, d1_text, d1_qas) = &passages_by_id[&d1_pid];
        let (d2_title, d2_text, _) = &passages_by_id[&d2_pid];

        if let Some(rq_list) = rich_qas.filter(|v| !v.is_empty()) {
            let (rq, ra) = &rq_list[0];
            if openbook_count < 55_000 {
                let mut docs = [
                    (title.as_str(), char_prefix(text, 480)),
                    (d1_title.as_str(), char_prefix(d1_text, 420)),
                    (d2_title.as_str(), char_prefix(d2_text, 380)),
                ];
                rng.shuffle(&mut docs);
                let ctx_block = docs
                    .iter()
                    .enumerate()
                    .map(|(i, (ti, txi))| format!("【資料{}：{}】\n{}", i + 1, ti, txi))
                    .collect::<Vec<_>>()
                    .join("\n");
                let prompt = format!(
                    "<|user|>\n以下の参考資料に基づいて質問に答えてください。無関係な資料の情報は混ぜないでください。\n\n{}\n\n質問：{}\n<|assistant|>\n",
                    ctx_block, rq
                );
                let lead_sent = char_prefix(text.split('。').next().unwrap_or(""), 110);
                let think = format!(
                    "<|think|>\n質問の対象は「{}」に関する内容です。提示された3つの資料のうち、「{}」を扱っている記述を確認すると「{}。」とあります。「{}」および「{}」の資料は別トピックのため除外して回答を構成します。\n<|end_think|>\n",
                    title, title, lead_sent, d1_title, d2_title
                );
                let resp = format!("{}{}<|end|>\n", think, ra);
                if add_sft(
                    &prompt,
                    &resp,
                    "openbook_grounded_think_ja",
                    "auto_wiki_qa+r1_pseudo_qa",
                    4096,
                ) {
                    openbook_count += 1;
                }
                if faith_dpo_count < 24_000 && !d1_qas.is_empty() {
                    let wrong_think = format!(
                        "<|think|>\n資料の中から「{}」に関する記述を参照して回答します。\n<|end_think|>\n",
                        d1_title
                    );
                    let wrong_body = format!(
                        "提示された資料によれば、「{}」と同様に {} に関連しており、{}。というのが結論です。<|end|>\n",
                        d1_title,
                        d1_qas[0].1,
                        char_prefix(d1_text.split('。').next().unwrap_or(""), 90)
                    );
                    if add_dpo(
                        &prompt,
                        &resp,
                        &format!("{}{}", wrong_think, wrong_body),
                        "context_faithfulness_ja",
                        "openbook_distractor_contrast",
                        4096,
                    ) {
                        faith_dpo_count += 1;
                    }
                }
            }
            if closed_direct_count < 28_000 {
                if short_qas.len() >= 2 {
                    let (q1, a1) = &short_qas[0];
                    let p_mt = format!(
                        "<|user|>\n{}に関して、{}\n<|assistant|>\nそれは「{}」です。<|end|>\n<|user|>\nなるほど。関連して、{}\n<|assistant|>\n",
                        title, q1, a1, rq
                    );
                    if add_sft(
                        &p_mt,
                        &format!("{}<|end|>\n", ra),
                        "multiturn_knowledge_chat_ja",
                        "wiki_multiturn_ja",
                        4096,
                    ) {
                        closed_direct_count += 1;
                    }
                } else if add_sft(
                    &format!("<|user|>\n{}\n<|assistant|>\n", rq),
                    &format!("{}<|end|>\n", ra),
                    "direct_knowledge_ja",
                    "r1_pseudo_qa_direct",
                    1024,
                ) {
                    closed_direct_count += 1;
                }
            }
        }
    }

    // B. extraction-wiki-ja
    let mut ext_added = 0usize;
    for_each_parquet_row(
        &cache.join("extraction_wiki_ja_v03_0.parquet"),
        &["conversations"],
        |row| {
            if ext_added >= 32_000 {
                return false;
            }
            let conv = extract_parquet_conv_turns(row, "conversations");
            let mut turns = Vec::new();
            let mut i = 0;
            while i + 1 < conv.len() {
                let u = norm_text(&conv[i].1);
                let a = norm_text(&conv[i + 1].1);
                if is_clean_dialogue_turn(&u, &a, i == 0, 3600) {
                    turns.push((u, a));
                }
                i += 2;
            }
            if turns.len() >= 2 {
                let p = format!(
                    "<|user|>\n{}\n<|assistant|>\n{}<|end|>\n<|user|>\n{}\n<|assistant|>\n",
                    turns[0].0, turns[0].1, turns[1].0
                );
                if add_sft(
                    &p,
                    &format!("{}<|end|>\n", turns[1].1),
                    "multiturn_extraction_dialogue_ja",
                    "llm-jp/extraction-wiki-ja",
                    4096,
                ) {
                    ext_added += 1;
                }
            } else if turns.len() == 1
                && add_sft(
                    &format!("<|user|>\n{}\n<|assistant|>\n", turns[0].0),
                    &format!("{}<|end|>\n", turns[0].1),
                    "extraction_ja",
                    "llm-jp/extraction-wiki-ja",
                    4096,
                )
            {
                ext_added += 1;
            }
            true
        },
    )?;

    // C. Magpie + local OASST2/Dolly
    let mut mag_added = 0usize;
    let mut mag_dpo = 0usize;
    for_each_parquet_row(
        &cache.join("magpie_ja_0.parquet"),
        &["conversations"],
        |row| {
            let conv = extract_parquet_conv_turns(row, "conversations");
            let mut turns = Vec::new();
            let mut i = 0;
            while i + 1 < conv.len() {
                let u = norm_text(&conv[i].1);
                let a = norm_text(&conv[i + 1].1);
                if is_clean_dialogue_turn(&u, &a, i == 0, 2200) {
                    turns.push((u, a));
                }
                i += 2;
            }
            if turns.is_empty() {
                return true;
            }
            if turns.len() >= 2 && mag_added < 38_000 {
                let p = format!(
                    "<|user|>\n{}\n<|assistant|>\n{}<|end|>\n<|user|>\n{}\n<|assistant|>\n",
                    turns[0].0, turns[0].1, turns[1].0
                );
                if add_sft(
                    &p,
                    &format!("{}<|end|>\n", turns[1].1),
                    "multiturn_discussion_ja",
                    "llm-jp/magpie-sft-v1.0",
                    4096,
                ) {
                    mag_added += 1;
                }
            }
            if mag_added < 48_000 {
                let p0 = format!("<|user|>\n{}\n<|assistant|>\n", turns[0].0);
                let r0 = format!("{}<|end|>\n", turns[0].1);
                if add_sft(&p0, &r0, "direct_chat_ja", "llm-jp/magpie-sft-v1.0", 1024) {
                    mag_added += 1;
                    let a0 = &turns[0].1;
                    if mag_dpo < 10_000 && a0.chars().count() >= 60 {
                        let n = a0.chars().count();
                        let off = a0
                            .char_indices()
                            .nth(n.saturating_sub(18))
                            .map(|(idx, _)| idx)
                            .unwrap_or(0);
                        let frag = &a0[off..];
                        let corrupted = format!("{}{}{}{}<|end|>\n", a0, frag, frag, frag);
                        if add_dpo(
                            &p0,
                            &r0,
                            &corrupted,
                            "anti_loop_chat_ja",
                            "magpie_anti_repetition",
                            1024,
                        ) {
                            mag_dpo += 1;
                        }
                    }
                }
            }
            true
        },
    )?;

    if Path::new("data/raw_01m/oasst2_ja.jsonl").is_file() {
        if let Ok(f) = File::open("data/raw_01m/oasst2_ja.jsonl") {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if let Ok(obj) = serde_json::from_str::<Value>(line.trim()) {
                    if let Some(conv) = obj.get("conversations").and_then(Value::as_array) {
                        let mut turns = Vec::new();
                        let mut i = 0;
                        while i + 1 < conv.len() {
                            let u = norm_text(
                                conv[i].get("content").and_then(Value::as_str).unwrap_or(""),
                            );
                            let a = norm_text(
                                conv[i + 1]
                                    .get("content")
                                    .and_then(Value::as_str)
                                    .unwrap_or(""),
                            );
                            if is_clean_dialogue_turn(&u, &a, i == 0, 2000) {
                                turns.push((u, a));
                            }
                            i += 2;
                        }
                        if turns.len() >= 2 {
                            let p = format!(
                                "<|user|>\n{}\n<|assistant|>\n{}<|end|>\n<|user|>\n{}\n<|assistant|>\n",
                                turns[0].0, turns[0].1, turns[1].0
                            );
                            add_sft(
                                &p,
                                &format!("{}<|end|>\n", turns[1].1),
                                "oasst2_multiturn_ja",
                                "llm-jp/oasst2-33k-ja",
                                4096,
                            );
                        } else if turns.len() == 1 {
                            add_sft(
                                &format!("<|user|>\n{}\n<|assistant|>\n", turns[0].0),
                                &format!("{}<|end|>\n", turns[0].1),
                                "oasst2_single_ja",
                                "llm-jp/oasst2-33k-ja",
                                1024,
                            );
                        }
                    }
                }
            }
        }
    }

    if Path::new("data/raw_01m/dolly_15k_ja.json").is_file() {
        if let Ok(raw) = fs::read_to_string("data/raw_01m/dolly_15k_ja.json") {
            if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw) {
                for obj in items {
                    let ins =
                        norm_text(obj.get("instruction").and_then(Value::as_str).unwrap_or(""));
                    let inp = norm_text(obj.get("input").and_then(Value::as_str).unwrap_or(""));
                    let out = norm_text(obj.get("output").and_then(Value::as_str).unwrap_or(""));
                    let q = if inp.is_empty() {
                        ins
                    } else {
                        format!("【前提資料】\n{}\n\n【質問】\n{}", inp, ins)
                    };
                    if is_clean_dialogue_turn(&q, &out, true, 3000) {
                        add_sft(
                            &format!("<|user|>\n{}\n<|assistant|>\n", q),
                            &format!("{}<|end|>\n", out),
                            "dolly_grounded_ja",
                            "kunishou/databricks-dolly-15k-ja",
                            4096,
                        );
                    }
                }
            }
        }
    }

    // D. Swallow-Nemotron Ja-202601 (streaming gzip)
    let sn_base = "https://huggingface.co/datasets/tokyotech-llm/Swallow-Nemotron-Post-Training-Dataset-v1/resolve/main";
    let mut sn_rlvr = 0usize;
    for dom in ["math", "stem", "code"] {
        let gz_url = format!(
            "{}/{}/nemotron-post-training-v1-ja-{}-gpt-oss-model-identity-chat-gpt_v202601.jsonl.gz",
            sn_base, dom, dom
        );
        let mut dom_sft = 0usize;
        if let Ok(lines) = stream_remote_gz_lines(&gz_url) {
            for line in lines {
                if dom_sft >= 14_000 {
                    break;
                }
                let Ok(obj) = serde_json::from_str::<Value>(&line) else {
                    continue;
                };
                if !matches!(
                    obj.get("response_language").and_then(Value::as_str),
                    Some("ja" | "UNK")
                ) {
                    continue;
                }
                let Some(conv) = obj.get("conversation").and_then(Value::as_array) else {
                    continue;
                };
                if conv.len() < 2 {
                    continue;
                }
                let u = norm_text(conv[0].get("content").and_then(Value::as_str).unwrap_or(""));
                let a = norm_text(conv[1].get("content").and_then(Value::as_str).unwrap_or(""));
                let rc = norm_text(
                    conv[1]
                        .get("reasoning_content")
                        .or_else(|| conv[1].get("thinking"))
                        .and_then(Value::as_str)
                        .unwrap_or(""),
                );
                if u.is_empty() || a.is_empty() || AI_META_BOILERPLATE.iter().any(|b| a.contains(b))
                {
                    continue;
                }
                if (120..=2048).contains(&rc.len()) {
                    let p = format!("<|user|>\n{}\n<|assistant|>\n", u);
                    let r = format!("<|think|>\n{}\n<|end_think|>\n{}<|end|>\n", rc, a);
                    if add_sft(
                        &p,
                        &r,
                        &format!("swallow_nemotron_think_ja_{}", dom),
                        "tokyotech-llm/Swallow-Nemotron-Post-Training-Dataset-v1",
                        4096,
                    ) {
                        dom_sft += 1;
                        if sn_rlvr < 18_000 {
                            if let Some(meta_s) = obj.get("metadata").and_then(Value::as_str) {
                                if let Ok(mv) = serde_json::from_str::<Value>(meta_s) {
                                    let exp = mv
                                        .get("expected_answer")
                                        .and_then(Value::as_str)
                                        .unwrap_or("")
                                        .trim();
                                    if (1..=64).contains(&exp.chars().count()) {
                                        rlvr_records.push(json!({
                                            "prompt": p,
                                            "response": r,
                                            "ground_truth": exp,
                                            "category": format!("ja_{}_verifiable", dom),
                                            "source": "Swallow-Nemotron-Ja-202601",
                                        }));
                                        sn_rlvr += 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // E. Deterministic Anti-Prior
    for i in 0..18_000 {
        let ep = generate_antiprior_episode(&mut rng, i);
        let chosen = format!(
            "<|think|>\n{}\n<|end_think|>\n{}<|end|>\n",
            ep.think, ep.answer
        );
        let rejected = format!(
            "<|think|>\n一般的なパターンを当てはめて計算します。\n<|end_think|>\n{}<|end|>\n",
            ep.wrong_answer
        );
        add_sft(
            &ep.prompt,
            &chosen,
            ep.kind,
            "deterministic_antiprior_v1",
            4096,
        );
        if i < 12_000 {
            add_dpo(
                &ep.prompt,
                &chosen,
                &rejected,
                ep.kind,
                "deterministic_antiprior_contrast",
                4096,
            );
        }
        if i < 8_000 {
            rlvr_records.push(json!({
                "prompt": ep.prompt,
                "response": chosen,
                "ground_truth": ep.ground_truth,
                "category": ep.kind,
                "source": "deterministic_antiprior_v1",
            }));
        }
    }

    // F. OpenR1-Math, smoltalk2 Qwen3 DPO, GSM8K
    let mut r1_sft = 0usize;
    let mut r1_dpo = 0usize;
    for idx_sh in [0usize, 1usize] {
        for_each_parquet_row(
            &cache.join(format!("openr1_math_{}.parquet", idx_sh)),
            &["problem", "generations", "correctness_math_verify"],
            |row| {
                let prob = norm_text(row_str(row, "problem").unwrap_or(""));
                let gens = extract_parquet_str_list(row, "generations");
                let ver = extract_parquet_bool_list(row, "correctness_math_verify");
                if prob.is_empty() || gens.is_empty() || gens.len() != ver.len() {
                    return true;
                }
                let mut good = Vec::new();
                let mut bad = Vec::new();
                for (g, ok) in gens.iter().zip(ver.iter()) {
                    let (th, ans) = strip_html_think_tags(g);
                    if ans.is_empty() {
                        continue;
                    }
                    let fmt = match &th {
                        Some(t) => format!("<|think|>\n{}\n<|end_think|>\n{}<|end|>\n", t, ans),
                        None => format!("{}<|end|>\n", ans),
                    };
                    if fmt.len() <= 3000 {
                        match ok {
                            Some(true) => good.push((th, fmt)),
                            Some(false) => bad.push(fmt),
                            None => {}
                        }
                    }
                }
                let p = format!("<|user|>\n{}\n<|assistant|>\n", prob);
                if let Some((th0, g0)) = good.first() {
                    if let Some(t) = th0 {
                        if t.len() <= 2048
                            && r1_sft < 10_000
                            && add_sft(
                                &p,
                                g0,
                                "openr1_verified_math_en",
                                "open-r1/OpenR1-Math-220k",
                                4096,
                            )
                        {
                            r1_sft += 1;
                        }
                    }
                    if let Some(b0) = bad.first() {
                        if r1_dpo < 12_000
                            && add_dpo(
                                &p,
                                g0,
                                b0,
                                "openr1_math_verify_dpo",
                                "open-r1/OpenR1-Math-220k",
                                4096,
                            )
                        {
                            r1_dpo += 1;
                        }
                    }
                }
                true
            },
        )?;
    }

    let mut smol_dpo = 0usize;
    for_each_parquet_row(
        &cache.join("smoltalk2_qwen3_pref_0.parquet"),
        &["prompt", "chosen", "rejected"],
        |row| {
            if smol_dpo >= 18_000 {
                return false;
            }
            let pr = norm_text(row_str(row, "prompt").unwrap_or(""));
            let ch = extract_parquet_conv_turns(row, "chosen");
            let rj = extract_parquet_conv_turns(row, "rejected");
            if pr.is_empty() || ch.len() < 2 || rj.len() < 2 {
                return true;
            }
            let (th_c, ans_c) = strip_html_think_tags(&ch.last().unwrap().1);
            let (th_r, ans_r) = strip_html_think_tags(&rj.last().unwrap().1);
            if ans_c.is_empty() || ans_r.is_empty() {
                return true;
            }
            let ch_fmt = match th_c {
                Some(t) => format!("<|think|>\n{}\n<|end_think|>\n{}<|end|>\n", t, ans_c),
                None => format!("{}<|end|>\n", ans_c),
            };
            let rj_fmt = match th_r {
                Some(t) => format!("<|think|>\n{}\n<|end_think|>\n{}<|end|>\n", t, ans_r),
                None => format!("{}<|end|>\n", ans_r),
            };
            if add_dpo(
                &format!("<|user|>\n{}\n<|assistant|>\n", pr),
                &ch_fmt,
                &rj_fmt,
                "qwen3_32b_vs_0p6b_think_dpo",
                "HuggingFaceTB/smoltalk2:tulu_3_8b_pref_mix_Qwen3_32B_Qwen3_0.6B_think",
                4096,
            ) {
                smol_dpo += 1;
            }
            true
        },
    )?;

    for_each_parquet_row(
        &cache.join("gsm8k_train_0.parquet"),
        &["question", "answer"],
        |row| {
            let q = norm_text(row_str(row, "question").unwrap_or(""));
            let a = norm_text(row_str(row, "answer").unwrap_or(""));
            if let Some((steps_part, final_num)) = a.split_once("####") {
                let p = format!("<|user|>\n{}\n<|assistant|>\n", q);
                let r = format!(
                    "<|think|>\n{}\n<|end_think|>\nAnswer: {}<|end|>\n",
                    steps_part.trim(),
                    final_num.trim()
                );
                if add_sft(&p, &r, "gsm8k_low_depth_think", "openai/gsm8k", 1024) {
                    rlvr_records.push(json!({
                        "prompt": p,
                        "response": r,
                        "ground_truth": final_num.trim(),
                        "category": "gsm8k_en",
                        "source": "openai/gsm8k",
                    }));
                }
            }
            true
        },
    )?;

    rng.shuffle(&mut sft_records);
    rng.shuffle(&mut dpo_records);
    rng.shuffle(&mut rlvr_records);

    let root = Path::new(G03_DATA_ROOT);
    let s2_tr = root.join("s2_sft/galois03_s2_chat_think_sft_train.jsonl");
    let s2_va = root.join("s2_sft/galois03_s2_chat_think_sft_val.jsonl");
    let (n_s2_tr, n_s2_va) = write_jsonl_split(&sft_records, &s2_tr, &s2_va, 2000)?;
    let mut m_s2 = Map::new();
    m_s2.insert("train_rows".into(), json!(n_s2_tr));
    m_s2.insert("val_rows".into(), json!(n_s2_va));
    write_verified_manifest(
        &root.join("manifests/galois03_s2_chat_think_sft.manifest.json"),
        "galois03_s2_chat_think_sft",
        "s2_sft",
        "Galois-03 base-145m (Conversational + Open-Book + ARL Variable-Depth <|think|>)",
        4096,
        &s2_tr,
        &s2_va,
        guard,
        m_s2,
    )?;

    let s3_dpo_tr = root.join("s3_dpo_rlvr/galois03_s3_dpo_train.jsonl");
    let s3_dpo_va = root.join("s3_dpo_rlvr/galois03_s3_dpo_val.jsonl");
    let (n_dpo_tr, n_dpo_va) = write_jsonl_split(&dpo_records, &s3_dpo_tr, &s3_dpo_va, 1200)?;
    let mut m_dpo = Map::new();
    m_dpo.insert("train_rows".into(), json!(n_dpo_tr));
    m_dpo.insert("val_rows".into(), json!(n_dpo_va));
    write_verified_manifest(
        &root.join("manifests/galois03_s3_dpo.manifest.json"),
        "galois03_s3_dpo",
        "s3_dpo",
        "Galois-03 base-145m (Context-Faithfulness + Verified Reasoning DPO)",
        4096,
        &s3_dpo_tr,
        &s3_dpo_va,
        guard,
        m_dpo,
    )?;

    let s3_rl_tr = root.join("s3_dpo_rlvr/galois03_s3_rlvr_verifiable_train.jsonl");
    let s3_rl_va = root.join("s3_dpo_rlvr/galois03_s3_rlvr_verifiable_val.jsonl");
    let (n_rl_tr, n_rl_va) = write_jsonl_split(&rlvr_records, &s3_rl_tr, &s3_rl_va, 800)?;
    let mut m_rl = Map::new();
    m_rl.insert("train_rows".into(), json!(n_rl_tr));
    m_rl.insert("val_rows".into(), json!(n_rl_va));
    write_verified_manifest(
        &root.join("manifests/galois03_s3_rlvr.manifest.json"),
        "galois03_s3_rlvr_verifiable",
        "s3_rlvr",
        "Galois-03 base-145m (Exact-Match Verifiable RLVR)",
        4096,
        &s3_rl_tr,
        &s3_rl_va,
        guard,
        m_rl,
    )?;

    let build_zbt = |pids: &[i64], utf8_out: &Path, jsonl_out: &Path| -> Result<usize, String> {
        fs::create_dir_all(utf8_out.parent().unwrap()).map_err(|e| e.to_string())?;
        let tmp_u = PathBuf::from(format!("{}.tmp.{}", utf8_out.display(), std::process::id()));
        let tmp_j = PathBuf::from(format!(
            "{}.tmp.{}",
            jsonl_out.display(),
            std::process::id()
        ));
        let mut written = 0usize;
        {
            let mut wu = BufWriter::new(File::create(&tmp_u).map_err(|e| e.to_string())?);
            let mut wj = BufWriter::new(File::create(&tmp_j).map_err(|e| e.to_string())?);
            for (idx_e, &pid) in pids.iter().enumerate() {
                let (title, text, qas) = &passages_by_id[&pid];
                if guard.is_leaked(text) {
                    continue;
                }
                let noise_pid = pids[(idx_e + 73) % pids.len()];
                let (n_title, n_text, _) = &passages_by_id[&noise_pid];
                let probes: Vec<Value> = qas
                    .iter()
                    .take(3)
                    .map(|(q, a)| json!({"query": q, "answer": a}))
                    .collect();
                let ep_obj = json!({
                    "episode_id": format!("zbt_wiki_{}", pid),
                    "trusted_stream_pi1": format!("【信頼知識：{}】\n{}", title, text),
                    "distractor_stream_pi0": format!("【外部雑音：{}】\n{}", n_title, char_prefix(n_text, 360)),
                    "post_sleep_probes": probes,
                });
                serde_json::to_writer(&mut wj, &ep_obj).map_err(|e| e.to_string())?;
                wj.write_all(b"\n").map_err(|e| e.to_string())?;
                let probe_txt = qas
                    .iter()
                    .take(3)
                    .map(|(q, a)| format!("Q: {}\nA: {}", q, a))
                    .collect::<Vec<_>>()
                    .join("\n");
                write!(
                    wu,
                    "<|zbt_pi1|>\n【{}】\n{}\n<|zbt_pi0|>\n{}\n<|zbt_probe|>\n{}\n\n",
                    title,
                    text,
                    char_prefix(n_text, 300),
                    probe_txt
                )
                .map_err(|e| e.to_string())?;
                written += 1;
            }
            wu.flush().map_err(|e| e.to_string())?;
            wj.flush().map_err(|e| e.to_string())?;
        }
        fs::rename(&tmp_u, utf8_out).map_err(|e| e.to_string())?;
        fs::rename(&tmp_j, jsonl_out).map_err(|e| e.to_string())?;
        Ok(written)
    };

    let zbt_tr_u = root.join("zbt_episodes/galois03_zbt_episodes_train.utf8");
    let zbt_tr_j = root.join("zbt_episodes/galois03_zbt_episodes_train.jsonl");
    let zbt_va_u = root.join("zbt_episodes/galois03_zbt_episodes_val.utf8");
    let zbt_va_j = root.join("zbt_episodes/galois03_zbt_episodes_val.jsonl");
    let n_zbt_tr = build_zbt(zbt_train_pids, &zbt_tr_u, &zbt_tr_j)?;
    let n_zbt_va = build_zbt(zbt_val_pids, &zbt_va_u, &zbt_va_j)?;
    let mut m_zbt = Map::new();
    m_zbt.insert("train_episodes".into(), json!(n_zbt_tr));
    m_zbt.insert("val_episodes".into(), json!(n_zbt_va));
    m_zbt.insert(
        "companion_train_jsonl".into(),
        json!(zbt_tr_j.display().to_string()),
    );
    m_zbt.insert(
        "companion_val_jsonl".into(),
        json!(zbt_va_j.display().to_string()),
    );
    write_verified_manifest(
        &root.join("manifests/galois03_zbt_episodes.manifest.json"),
        "galois03_zbt_episodes",
        "zbt_episodes",
        "Galois-03 Axis-3 ZBT (Zero-Backprop pi_prov in {0, 1} Continual Adaptation)",
        4096,
        &zbt_tr_u,
        &zbt_va_u,
        guard,
        m_zbt,
    )?;

    println!(
        "[S2/S3/ZBT DONE in {:.1}s] SFT={}+{} | DPO={}+{} | RLVR={}+{} | ZBT={}+{}",
        t0.elapsed().as_secs_f64(),
        n_s2_tr,
        n_s2_va,
        n_dpo_tr,
        n_dpo_va,
        n_rl_tr,
        n_rl_va,
        n_zbt_tr,
        n_zbt_va
    );
    Ok(())
}
