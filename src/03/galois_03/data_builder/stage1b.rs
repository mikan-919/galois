#![allow(unused_imports)]
//! Two-Phase Pretraining & Knowledge-Lock Cooldown Corpus Builders for `Galois-03 base-145m`.
//!
//! Replaces `scripts/galois_03/build_s1a_s1b.py` (`galois 03 data s1`).

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::Path;
use std::time::Instant;

use serde_json::{json, Map, Value};

use crate::shared::sha256::{compute_corpus_fingerprint, SplitMix64};
use crate::tools::net::{
    download_many, extract_parquet_conv_turns, field_as_group, field_as_list, for_each_parquet_row,
    for_each_remote_parquet_row, list_parquet_urls, row_f64, row_field, row_i64, row_str,
    stream_remote_lines, url_encode_component,
};
use crate::tools::text::{char_prefix, char_slice, has_repeat_char, StreamingBucketShuffler};

use super::common::{
    clean_ja_engram_prose, generate_antiprior_episode, is_permissive_spdx, write_verified_manifest,
    DecontamGuard, AI_META_BOILERPLATE, G03_DATA_ROOT,
};

pub(super) const SEED: u64 = 20261221;
pub(super) const CACHE_DIR: &str = "/tmp/g03_shard_cache";

pub(super) fn stats_to_json(col: &StreamingBucketShuffler) -> Map<String, Value> {
    let mut domains = Map::new();
    for (k, v) in &col.domain_stats {
        domains.insert(
            k.clone(),
            json!({"train_docs": v.train_docs, "train_bytes": v.train_bytes}),
        );
    }
    let mut sources = Map::new();
    for (k, v) in &col.source_stats {
        sources.insert(k.clone(), json!({"docs": v.docs, "bytes": v.bytes}));
    }
    let mut m = Map::new();
    m.insert("train_docs".into(), json!(col.total_docs));
    m.insert("val_leaks_blocked".into(), json!(col.val_blocked));
    m.insert("duplicates_removed".into(), json!(col.dup_skipped));
    m.insert("domains".into(), Value::Object(domains));
    m.insert("sources".into(), Value::Object(sources));
    m
}

pub fn build_stage1b_cooldown(guard: &DecontamGuard, target_bytes: u64) -> Result<(), String> {
    let t0 = Instant::now();
    let mut rng = SplitMix64::new(SEED ^ 0x01B0);
    println!(
        "\n==================== [Stage 1B Cooldown: Target {:.2} GiB] ====================",
        target_bytes as f64 / 1_073_741_824.0
    );

    let cap_facts = (target_bytes as f64 * 0.35) as u64;
    let cap_wikidata = (target_bytes as f64 * 0.03) as u64;
    let cap_reasoning = (target_bytes as f64 * 0.40) as u64;
    let cap_replay = target_bytes.saturating_sub(cap_facts + cap_reasoning);

    let mut col = StreamingBucketShuffler::new(
        guard.hashes.clone(),
        Path::new("/tmp/g03_s1b_buckets"),
        &["dense_facts_ja", "openbook_and_edits", "high_score_replay"],
        SEED + 11,
        128,
    )
    .map_err(|e| format!("init s1b buckets: {}", e))?;

    let wikt_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/hpprc/jawiki-wiktionary/parquet/2024-04-01/train",
    )?;
    let auto_qa_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/cl-nagoya/auto-wiki-qa/parquet/default/train",
    )?;
    let r1_qa_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/hpprc/r1-distill-qwen-pseudo-qa/parquet/default/train",
    )?;
    let finewiki_ja_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/HuggingFaceFW/finewiki/parquet/ja/train",
    )?;
    let sw_math_qa_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/tokyotech-llm/swallow-math-v2/parquet/swallow-math-v2-qa/train",
    )?;
    let sw_code_s4_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/tokyotech-llm/swallow-code-v2/parquet/stage4-llm-rewrite/train",
    )?;
    let fw2_top_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/ShrimpLM/fineweb-2-edu-japanese-top30m/parquet/default/train",
    )?;
    let cc_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/JetBrains-Research/commit-chronicle/parquet/default/train",
    )?;

    let cache = Path::new(CACHE_DIR);
    let mut jobs = vec![
        (wikt_urls[0].clone(), cache.join("wiktionary_ja_0.parquet")),
        (
            finewiki_ja_urls[0].clone(),
            cache.join("finewiki_ja_0.parquet"),
        ),
        (
            sw_math_qa_urls[0].clone(),
            cache.join("swallow_math_qa_0.parquet"),
        ),
        (
            sw_code_s4_urls[0].clone(),
            cache.join("swallow_code_s4_0.parquet"),
        ),
        (
            sw_code_s4_urls[1].clone(),
            cache.join("swallow_code_s4_1.parquet"),
        ),
        (cc_urls[0].clone(), cache.join("commit_chronicle_0.parquet")),
    ];
    for i in 0..4.min(auto_qa_urls.len()) {
        jobs.push((
            auto_qa_urls[i].clone(),
            cache.join(format!("auto_wiki_qa_{}.parquet", i)),
        ));
    }
    for i in 0..5.min(r1_qa_urls.len()) {
        jobs.push((
            r1_qa_urls[i].clone(),
            cache.join(format!("r1_pseudo_qa_{}.parquet", i)),
        ));
    }
    for i in 0..12.min(fw2_top_urls.len()) {
        jobs.push((
            fw2_top_urls[i].clone(),
            cache.join(format!("fw2_top30m_{:03}.parquet", i)),
        ));
    }
    for lang in ["rust", "c++", "c", "typescript", "go", "cuda", "python"] {
        let enc = url_encode_component(lang);
        jobs.push((
            format!("https://huggingface.co/datasets/bigcode/commitpackft/resolve/main/data/{}/data.jsonl", enc),
            cache.join(format!("commitpack_{}.jsonl", lang.replace('+', "p"))),
        ));
    }
    download_many(&jobs, 8, 4096)?;

    // 1B 1/3: Dense Factual Core
    println!("[1B 1/3] Streaming Dense Factual Core...");
    let mut wd_bytes = 0u64;
    let mut wd_buf = Vec::new();
    for line in stream_remote_lines(
        "https://huggingface.co/datasets/FMA03/jp-wikidata-knowledge-pack/resolve/main/stage2/facts.jsonl",
    )? {
        if wd_bytes >= cap_wikidata {
            break;
        }
        if let Ok(obj) = serde_json::from_str::<Value>(&line) {
            let stmt = obj.get("statement").and_then(Value::as_str).unwrap_or("").trim();
            let hd = obj.get("heading").and_then(Value::as_str).unwrap_or("").trim();
            if stmt.chars().count() >= 10 {
                let item = if !hd.is_empty() && !stmt.contains(hd) {
                    format!("・{}: {}", hd, stmt)
                } else {
                    format!("・{}", stmt)
                };
                wd_buf.push(item);
                if wd_buf.len() >= 18 {
                    let sheet = format!("【構造化事実ノート】\n{}", wd_buf.join("\n"));
                    wd_bytes += col.try_accept(&sheet, "dense_facts_ja", "FMA03/jp-wikidata-knowledge-pack");
                    wd_buf.clear();
                }
            }
        }
    }

    let mut wikt_buf = Vec::new();
    let wikt_cap = (cap_facts as f64 * 0.25) as u64;
    for_each_parquet_row(
        &cache.join("wiktionary_ja_0.parquet"),
        &["title", "text"],
        |row| {
            if col.domain_bytes("dense_facts_ja") >= wikt_cap {
                return false;
            }
            let title = row_str(row, "title").unwrap_or("").trim();
            let txt = row_str(row, "text").unwrap_or("").trim();
            let tc = txt.chars().count();
            if !title.is_empty() && (30..=900).contains(&tc) {
                wikt_buf.push(format!("【語彙：{}】\n{}", title, txt));
                if wikt_buf.len() >= 4 {
                    col.try_accept(
                        &wikt_buf.join("\n\n"),
                        "dense_facts_ja",
                        "hpprc/jawiki-wiktionary",
                    );
                    wikt_buf.clear();
                }
            }
            true
        },
    )?;

    let mut wk_buf: Vec<String> = Vec::new();
    let wk_cap = (cap_facts as f64 * 0.82) as u64;
    for line in stream_remote_lines(
        "https://huggingface.co/datasets/FMA03/jp-wiki-knowledge-pack/resolve/main/stage2/facts.jsonl",
    )? {
        if col.domain_bytes("dense_facts_ja") >= wk_cap {
            break;
        }
        if let Ok(obj) = serde_json::from_str::<Value>(&line) {
            let hd = obj.get("heading").and_then(Value::as_str).unwrap_or("").trim();
            let st = obj.get("statement").and_then(Value::as_str).unwrap_or("").trim();
            let ex = obj.get("explanation").and_then(Value::as_str).unwrap_or("").trim();
            if st.chars().count() >= 18 {
                let item = if !hd.is_empty() {
                    if ex.is_empty() {
                        format!("■ {}\n{}", hd, st)
                    } else {
                        format!("■ {}\n{}\n補足: {}", hd, st, ex)
                    }
                } else {
                    st.to_string()
                };
                wk_buf.push(item);
                let tot_c: usize = wk_buf.iter().map(|s| s.chars().count()).sum();
                if tot_c >= 750 {
                    col.try_accept(&wk_buf.join("\n"), "dense_facts_ja", "FMA03/jp-wiki-knowledge-pack");
                    wk_buf.clear();
                }
            }
        }
    }

    for_each_parquet_row(
        &cache.join("finewiki_ja_0.parquet"),
        &["title", "text"],
        |row| {
            if col.domain_bytes("dense_facts_ja") >= cap_facts {
                return false;
            }
            let title = row_str(row, "title").unwrap_or("").trim();
            let txt = row_str(row, "text").unwrap_or("").trim();
            if !title.is_empty() && txt.chars().count() >= 200 {
                let head = char_prefix(txt, 1100);
                if let Some((lead, _)) = head.rsplit_once('。') {
                    let lead_full = format!("{}。", lead);
                    if lead_full.chars().count() >= 140 {
                        col.try_accept(
                            &format!("# {}\n{}", title, lead_full),
                            "dense_facts_ja",
                            "HuggingFaceFW/finewiki:ja_leads",
                        );
                    }
                }
            }
            true
        },
    )?;
    println!(
        "  [1B facts done] {:.1} MB",
        col.domain_bytes("dense_facts_ja") as f64 / 1e6
    );

    // 1B 2/3: Open-Book Multi-Doc Reasoning, Anti-Prior & Code Edits
    println!("[1B 2/3] Building Open-Book Multi-Doc Reasoning, Anti-Prior & Code Edits...");
    let ap_cap = (cap_reasoning as f64 * 0.16) as u64;
    for i in 0..95_000 {
        if col.domain_bytes("openbook_and_edits") >= ap_cap {
            break;
        }
        let ep = generate_antiprior_episode(&mut rng, 100_000 + i);
        col.try_accept(
            &ep.plain_doc,
            "openbook_and_edits",
            "deterministic_antiprior_cooldown",
        );
    }

    let cp_cap = (cap_reasoning as f64 * 0.36) as u64;
    for lang in ["rust", "c++", "c", "typescript", "go", "cuda", "python"] {
        let p_j = cache.join(format!("commitpack_{}.jsonl", lang.replace('+', "p")));
        if let Ok(f) = File::open(&p_j) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if col.domain_bytes("openbook_and_edits") >= cp_cap {
                    break;
                }
                if let Ok(obj) = serde_json::from_str::<Value>(line.trim()) {
                    if !is_permissive_spdx(obj.get("license").and_then(Value::as_str)) {
                        continue;
                    }
                    let old_c = obj
                        .get("old_contents")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let new_c = obj
                        .get("new_contents")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let subj = obj
                        .get("subject")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let oc = old_c.chars().count();
                    let nc = new_c.chars().count();
                    if (60..=1500).contains(&oc)
                        && (60..=1500).contains(&nc)
                        && old_c != new_c
                        && !subj.is_empty()
                    {
                        let doc = format!(
                            "【コード改稿 ({lang})】変更意図: {subj}\n[改稿前]\n```{lang}\n{old_c}\n```\n[改稿後]\n```{lang}\n{new_c}\n```"
                        );
                        col.try_accept(
                            &doc,
                            "openbook_and_edits",
                            &format!("bigcode/commitpackft:{}", lang),
                        );
                    }
                }
            }
        }
    }

    let sc_cap = (cap_reasoning as f64 * 0.50) as u64;
    for idx_sc in [0usize, 1usize] {
        for_each_parquet_row(
            &cache.join(format!("swallow_code_s4_{}.parquet", idx_sc)),
            &["license_type", "old_text", "improved_text", "text"],
            |row| {
                if col.domain_bytes("openbook_and_edits") >= sc_cap {
                    return false;
                }
                if row_str(row, "license_type") != Some("permissive") {
                    return true;
                }
                let old_t = row_str(row, "old_text").unwrap_or("").trim();
                let new_t = row_str(row, "improved_text")
                    .or_else(|| row_str(row, "text"))
                    .unwrap_or("")
                    .trim();
                let oc = old_t.chars().count();
                let nc = new_t.chars().count();
                if (80..=1600).contains(&oc) && (80..=1800).contains(&nc) && old_t != new_t {
                    let doc = format!(
                        "【コード改善リファクタリング】\n[元の実装]\n```python\n{}\n```\n[改善後]\n```python\n{}\n```",
                        old_t, new_t
                    );
                    col.try_accept(
                        &doc,
                        "openbook_and_edits",
                        "tokyotech-llm/swallow-code-v2:permissive_edit",
                    );
                }
                true
            },
        )?;
    }

    let mut p_map: HashMap<i64, (String, String)> = HashMap::new();
    for i in 0..4 {
        for_each_parquet_row(
            &cache.join(format!("auto_wiki_qa_{}.parquet", i)),
            &["passage_id", "title", "text"],
            |row| {
                if let Some(pid) = row_i64(row, "passage_id") {
                    if !p_map.contains_key(&pid) {
                        let t = row_str(row, "title").unwrap_or("").trim();
                        let tx = row_str(row, "text").unwrap_or("").trim();
                        if !t.is_empty() && tx.chars().count() >= 60 {
                            p_map.insert(pid, (t.to_string(), tx.to_string()));
                        }
                    }
                }
                true
            },
        )?;
    }
    let mut pid_keys: Vec<i64> = p_map.keys().copied().collect();
    pid_keys.sort_unstable();

    if !pid_keys.is_empty() {
        for i in 0..5 {
            if col.domain_bytes("openbook_and_edits") >= cap_reasoning {
                break;
            }
            for_each_parquet_row(
                &cache.join(format!("r1_pseudo_qa_{}.parquet", i)),
                &["passage_id", "query", "answer"],
                |row| {
                    if col.domain_bytes("openbook_and_edits") >= cap_reasoning {
                        return false;
                    }
                    let Some(pid) = row_i64(row, "passage_id") else {
                        return true;
                    };
                    let Some((title, text)) = p_map.get(&pid) else {
                        return true;
                    };
                    let q = row_str(row, "query").unwrap_or("").trim();
                    let a = row_str(row, "answer").unwrap_or("").trim();
                    let qc = q.chars().count();
                    let ac = a.chars().count();
                    if !(10..=160).contains(&qc)
                        || !(50..=1100).contains(&ac)
                        || has_repeat_char(a, 25)
                    {
                        return true;
                    }
                    let n_k = pid_keys.len();
                    let d1_key =
                        pid_keys[((pid.unsigned_abs() as usize).wrapping_mul(131) + 17) % n_k];
                    let d2_key =
                        pid_keys[((pid.unsigned_abs() as usize).wrapping_mul(257) + 43) % n_k];
                    let (d1_t, d1_tx) = &p_map[&d1_key];
                    let (d2_t, d2_tx) = &p_map[&d2_key];
                    let mut docs = [
                        (title.as_str(), char_prefix(text, 540)),
                        (d1_t.as_str(), char_prefix(d1_tx, 420)),
                        (d2_t.as_str(), char_prefix(d2_tx, 380)),
                    ];
                    rng.shuffle(&mut docs);
                    let ctx = docs
                        .iter()
                        .enumerate()
                        .map(|(k, (dt, dtx))| format!("[資料{}: {}]\n{}", k + 1, dt, dtx))
                        .collect::<Vec<_>>()
                        .join("\n");
                    let lead = char_prefix(text.split('。').next().unwrap_or(""), 100);
                    let episode = format!(
                        "<|user|>\n{}\n\n上記の資料群から根拠を特定して答えてください：{}\n<|assistant|>\n\
                         <|think|>\n「{}」に関する質問なので該当資料を確認すると「{}。」と記述されています。別資料（{}・{}）を除外して整理します。\n<|end_think|>\n{}<|end|>",
                        ctx, q, title, lead, d1_t, d2_t, a
                    );
                    col.try_accept(
                        &episode,
                        "openbook_and_edits",
                        "openbook_wiki_distractor_reasoning",
                    );
                    true
                },
            )?;
        }
    }
    println!(
        "  [1B openbook+edits done] {:.1} MB",
        col.domain_bytes("openbook_and_edits") as f64 / 1e6
    );

    // 1B 3/3: High-Score Stable Replay
    println!("[1B 3/3] Adding High-Score Stable Replay...");
    let math_rep_cap = (cap_replay as f64 * 0.25) as u64;
    for_each_parquet_row(&cache.join("swallow_math_qa_0.parquet"), &["text"], |row| {
        if col.domain_bytes("high_score_replay") >= math_rep_cap {
            return false;
        }
        let tx = row_str(row, "text").unwrap_or("").trim();
        let tc = tx.chars().count();
        if (160..=3400).contains(&tc) {
            col.try_accept(
                tx,
                "high_score_replay",
                "tokyotech-llm/swallow-math-v2:qa_replay",
            );
        }
        true
    })?;

    for i in 0..12 {
        if col.domain_bytes("high_score_replay") >= cap_replay {
            break;
        }
        for_each_parquet_row(
            &cache.join(format!("fw2_top30m_{:03}.parquet", i)),
            &["text", "score"],
            |row| {
                if col.domain_bytes("high_score_replay") >= cap_replay {
                    return false;
                }
                if row_f64(row, "score").unwrap_or(0.0) < 3.31 {
                    return true;
                }
                if let Some(cleaned) =
                    clean_ja_engram_prose(row_str(row, "text").unwrap_or(""), 240)
                {
                    col.try_accept(
                        char_prefix(&cleaned, 3800),
                        "high_score_replay",
                        "ShrimpLM/fineweb-2-edu-japanese-top30m:score>=3.31",
                    );
                }
                true
            },
        )?;
    }

    if col.domain_bytes("high_score_replay") < cap_replay {
        for_each_parquet_row(
            &cache.join("finewiki_ja_0.parquet"),
            &["title", "text"],
            |row| {
                if col.domain_bytes("high_score_replay") >= cap_replay {
                    return false;
                }
                let tx = row_str(row, "text").unwrap_or("").trim();
                if tx.chars().count() >= 400 {
                    let title = row_str(row, "title").unwrap_or("");
                    col.try_accept(
                        &format!("# {}\n{}", title, char_prefix(tx, 3600)),
                        "high_score_replay",
                        "HuggingFaceFW/finewiki:ja_replay",
                    );
                }
                true
            },
        )?;
    }

    let out_tr =
        Path::new(G03_DATA_ROOT).join("s1b_cooldown/galois03_s1b_cooldown_3p5g_train.utf8");
    let out_va = Path::new(G03_DATA_ROOT).join("s1b_cooldown/galois03_s1b_cooldown_3p5g_val.utf8");
    fs::create_dir_all(out_tr.parent().unwrap()).map_err(|e| e.to_string())?;
    fs::copy(
        Path::new(G03_DATA_ROOT).join("eval_locks/heldout_hd_mix_val.utf8"),
        &out_va,
    )
    .map_err(|e| format!("copy val lock: {}", e))?;

    let extra = stats_to_json(&col);
    let total_docs = col.total_docs;
    col.finalize_shuffled_utf8(&out_tr, SEED + 101)
        .map_err(|e| format!("finalize s1b: {}", e))?;
    let (tr_bytes, tr_fp) = compute_corpus_fingerprint(&out_tr).map_err(|e| e.to_string())?;

    write_verified_manifest(
        &Path::new(G03_DATA_ROOT).join("manifests/galois03_s1b_cooldown_3p5g.manifest.json"),
        "galois03_s1b_cooldown_3p5g",
        "s1b_cooldown",
        "Galois-03 base-145m WSD Knowledge-Lock & Open-Book Reasoning Cooldown",
        2048,
        &out_tr,
        &out_va,
        guard,
        extra,
    )?;
    println!(
        "[Stage 1B DONE in {:.1}s] {:.3} GiB, docs={}, fp={}",
        t0.elapsed().as_secs_f64(),
        tr_bytes as f64 / 1_073_741_824.0,
        total_docs,
        tr_fp
    );
    Ok(())
}
