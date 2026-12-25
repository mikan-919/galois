//! Decontaminated open-benchmark evaluator & training split builder for ConceptEngram.
//!
//! Replaces `scripts/prepare_engram_benchmarks.py` (`galois data engram-bench`).

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::shared::sha256::{norm_hash64, SplitMix64};

use super::net::{
    download_file, extract_parquet_str_list, fetch_json, field_as_group, for_each_parquet_row,
    row_field, row_i64, row_str,
};
use super::text::{char_prefix, collapse_whitespace, html_unescape};

const SEED: u64 = 20261219;

type McItem = (String, String, Vec<String>, usize);

fn norm_q_hash(s: &str) -> u64 {
    norm_hash64(&s.to_lowercase())
}

fn fetch_cached(cache_dir: &Path, url: &str, key: &str) -> Result<PathBuf, String> {
    download_file(
        url,
        &cache_dir.join(format!("{}.parquet", key)),
        10_000,
        None,
    )
}

fn first_url(meta: &Value, cfg: &str, split: &str) -> Result<String, String> {
    meta.get(cfg)
        .and_then(|c| c.get(split))
        .and_then(Value::as_array)
        .and_then(|a| a.first())
        .and_then(Value::as_str)
        .map(str::to_string)
        .ok_or_else(|| format!("missing parquet URL for {}/{}", cfg, split))
}

fn parse_arc_rows(path: &Path) -> Result<Vec<McItem>, String> {
    let mut out = Vec::new();
    for_each_parquet_row(path, &["question", "choices", "answerKey"], |row| {
        let q = collapse_whitespace(row_str(row, "question").unwrap_or(""));
        let ak = row_str(row, "answerKey").unwrap_or("").trim().to_string();
        if let Some(ch_grp) = row_field(row, "choices").and_then(field_as_group) {
            let texts: Vec<String> = extract_parquet_str_list(ch_grp, "text")
                .into_iter()
                .map(|t| format!(" {}", collapse_whitespace(&t)))
                .collect();
            let labels: Vec<String> = extract_parquet_str_list(ch_grp, "label")
                .into_iter()
                .map(|l| l.trim().to_string())
                .collect();
            if !q.is_empty() && texts.len() >= 3 {
                if let Some(idx) = labels.iter().position(|l| l == &ak) {
                    if texts.iter().all(|t| !t.trim().is_empty()) {
                        let prompt = format!("Question: {}\nAnswer:", q);
                        out.push((q, prompt, texts, idx));
                    }
                }
            }
        }
        true
    })?;
    Ok(out)
}

fn parse_sciq_rows(path: &Path) -> Result<(Vec<McItem>, Vec<(String, String, String)>), String> {
    let mut rng_local = SplitMix64::new(SEED + 7);
    let mut out = Vec::new();
    let mut supports = Vec::new();
    for_each_parquet_row(
        path,
        &[
            "question",
            "correct_answer",
            "distractor1",
            "distractor2",
            "distractor3",
            "support",
        ],
        |row| {
            let q = collapse_whitespace(row_str(row, "question").unwrap_or(""));
            let ans = collapse_whitespace(row_str(row, "correct_answer").unwrap_or(""));
            let d1 = collapse_whitespace(row_str(row, "distractor1").unwrap_or(""));
            let d2 = collapse_whitespace(row_str(row, "distractor2").unwrap_or(""));
            let d3 = collapse_whitespace(row_str(row, "distractor3").unwrap_or(""));
            let sup = collapse_whitespace(row_str(row, "support").unwrap_or(""));
            if !q.is_empty()
                && !ans.is_empty()
                && !d1.is_empty()
                && !d2.is_empty()
                && !d3.is_empty()
            {
                let opts = [
                    format!(" {}", ans),
                    format!(" {}", d1),
                    format!(" {}", d2),
                    format!(" {}", d3),
                ];
                let mut perm = [0usize, 1, 2, 3];
                rng_local.shuffle(&mut perm);
                let shuffled: Vec<String> = perm.iter().map(|&p| opts[p].clone()).collect();
                let label = perm.iter().position(|&p| p == 0).unwrap();
                let prompt = format!("Question: {}\nAnswer:", q);
                out.push((q.clone(), prompt, shuffled, label));
                if sup.chars().count() >= 40 {
                    supports.push((q, ans, sup));
                }
            }
            true
        },
    )?;
    Ok((out, supports))
}

fn parse_jcsqa_rows(path: &Path) -> Result<Vec<McItem>, String> {
    let mut out = Vec::new();
    for_each_parquet_row(
        path,
        &[
            "question", "choice0", "choice1", "choice2", "choice3", "choice4", "label",
        ],
        |row| {
            let q = collapse_whitespace(row_str(row, "question").unwrap_or(""));
            let opts: Vec<String> = ["choice0", "choice1", "choice2", "choice3", "choice4"]
                .iter()
                .map(|c| collapse_whitespace(row_str(row, c).unwrap_or("")))
                .collect();
            let lbl = row_i64(row, "label").unwrap_or(-1);
            if !q.is_empty() && (0..5).contains(&lbl) && opts.iter().all(|o| !o.is_empty()) {
                let prompt = format!("<|user|>\n{}\n<|assistant|>\n", q);
                out.push((q, prompt, opts, lbl as usize));
            }
            true
        },
    )?;
    Ok(out)
}

fn is_bad_wiki_title(t: &str) -> bool {
    if [
        "一覧",
        "曖昧さ回避",
        "Category:",
        "Template:",
        "年代",
        "人物",
    ]
    .iter()
    .any(|p| t.contains(p))
    {
        return true;
    }
    if t.ends_with('駅') || t.ends_with('線') || t.ends_with("学校") {
        return true;
    }
    // Check `\d{4}年`
    let chars: Vec<char> = t.chars().collect();
    for w in chars.windows(5) {
        if w[0].is_ascii_digit()
            && w[1].is_ascii_digit()
            && w[2].is_ascii_digit()
            && w[3].is_ascii_digit()
            && w[4] == '年'
        {
            return true;
        }
    }
    false
}

fn extract_clean_wiki_ja_qa(cache_dir: &Path, max_items: usize) -> Result<Vec<Value>, String> {
    let meta = fetch_json(
        "https://huggingface.co/api/datasets/izumi-lab/wikipedia-ja-20230720/parquet",
        4,
    )?;
    let url0 = first_url(&meta, "default", "train")?;
    let pf_path = fetch_cached(cache_dir, &url0, "wiki_ja_0")?;
    let core_titles: HashSet<&str> = [
        "日本",
        "東京",
        "東京都",
        "富士山",
        "日食",
        "月食",
        "太陽",
        "地球",
        "光合成",
        "京都府",
        "大阪府",
        "北海道",
        "沖縄県",
        "睡眠",
        "読書",
        "プログラミング",
        "国際連合",
        "相対性理論",
        "人工知能",
        "コンピュータ",
        "水",
        "酸素",
        "DNA",
    ]
    .into_iter()
    .collect();

    let mut out = Vec::new();
    let mut priority = Vec::new();
    for_each_parquet_row(&pf_path, &["title", "text"], |row| {
        let t = html_unescape(row_str(row, "title").unwrap_or("").trim());
        let body = html_unescape(row_str(row, "text").unwrap_or("").trim());
        let tn = t.chars().count();
        if !(2..=18).contains(&tn) || is_bad_wiki_title(&t) || body.is_empty() {
            return true;
        }
        let first_para = body.lines().next().unwrap_or("").trim();
        let sents: Vec<String> = first_para
            .split('。')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| format!("{}。", s))
            .collect();
        if sents.is_empty() {
            return true;
        }
        let lead = if sents[0].chars().count() >= 36 || sents.len() == 1 {
            sents[0].clone()
        } else {
            format!("{}{}", sents[0], sents[1])
        };
        let ln = lead.chars().count();
        if !(32..=220).contains(&ln)
            || lead.contains("（）")
            || lead.contains("()")
            || lead.contains("http")
        {
            return true;
        }
        let lead_polite = if let Some(stem) = lead.strip_suffix("である。") {
            format!("{}です。", stem)
        } else if let Some(stem) = lead.strip_suffix("だ。") {
            format!("{}です。", stem)
        } else {
            lead
        };
        let rec = json!({
            "prompt": format!("<|user|>\n{}についてわかりやすく教えてください。\n<|assistant|>\n", t),
            "response": format!("{}<|end|>\n", lead_polite),
        });
        if core_titles.contains(t.as_str()) {
            priority.push(rec);
        } else if out.len() < max_items * 2 {
            out.push(rec);
        }
        !(out.len() >= max_items * 2 && priority.len() >= 10)
    })?;

    let mut rng = SplitMix64::new(SEED + 99);
    rng.shuffle(&mut out);
    let take_extra = max_items.saturating_sub(priority.len());
    let mut merged = priority;
    let prio_n = merged.len();
    merged.extend(out.into_iter().take(take_extra));
    println!(
        "[wiki-ja] Extracted {} encyclopedic lead Q&As (core priority hits={})",
        merged.len(),
        prio_n
    );
    Ok(merged)
}

fn write_jsonl_values(path: &Path, rows: &[Value]) -> Result<(), String> {
    let mut w = BufWriter::new(
        File::create(path).map_err(|e| format!("create {}: {}", path.display(), e))?,
    );
    for r in rows {
        serde_json::to_writer(&mut w, r).map_err(|e| format!("serialize: {}", e))?;
        w.write_all(b"\n")
            .map_err(|e| format!("write {}: {}", path.display(), e))?;
    }
    w.flush()
        .map_err(|e| format!("flush {}: {}", path.display(), e))
}

pub fn run_engram_bench_cli(args: &[String]) -> Result<(), String> {
    let mut out_dir = PathBuf::from("data/engram_bench");
    let mut cache_dir = PathBuf::from("/tmp/galois_engram_cache");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--cache-dir" if i + 1 < args.len() => {
                cache_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }

    let mut rng = SplitMix64::new(SEED);
    fs::create_dir_all(&out_dir).map_err(|e| format!("mkdir {}: {}", out_dir.display(), e))?;

    let arc_meta = fetch_json(
        "https://huggingface.co/api/datasets/allenai/ai2_arc/parquet",
        4,
    )?;
    let csqa_meta = fetch_json(
        "https://huggingface.co/api/datasets/tau/commonsense_qa/parquet",
        4,
    )?;
    let sciq_meta = fetch_json(
        "https://huggingface.co/api/datasets/allenai/sciq/parquet",
        4,
    )?;
    let jcs_meta = fetch_json(
        "https://huggingface.co/api/datasets/sbintuitions/JCommonsenseQA/parquet",
        4,
    )?;

    let arc_e_te = parse_arc_rows(&fetch_cached(
        &cache_dir,
        &first_url(&arc_meta, "ARC-Easy", "test")?,
        "arc_easy_test",
    )?)?;
    let arc_e_tr = parse_arc_rows(&fetch_cached(
        &cache_dir,
        &first_url(&arc_meta, "ARC-Easy", "train")?,
        "arc_easy_train",
    )?)?;
    let arc_c_te = parse_arc_rows(&fetch_cached(
        &cache_dir,
        &first_url(&arc_meta, "ARC-Challenge", "test")?,
        "arc_chal_test",
    )?)?;
    let arc_c_tr = parse_arc_rows(&fetch_cached(
        &cache_dir,
        &first_url(&arc_meta, "ARC-Challenge", "train")?,
        "arc_chal_train",
    )?)?;
    let csqa_va = parse_arc_rows(&fetch_cached(
        &cache_dir,
        &first_url(&csqa_meta, "default", "validation")?,
        "csqa_val",
    )?)?;
    let csqa_tr = parse_arc_rows(&fetch_cached(
        &cache_dir,
        &first_url(&csqa_meta, "default", "train")?,
        "csqa_train",
    )?)?;
    let (sciq_te, _) = parse_sciq_rows(&fetch_cached(
        &cache_dir,
        &first_url(&sciq_meta, "default", "test")?,
        "sciq_test",
    )?)?;
    let (sciq_tr, sciq_sup) = parse_sciq_rows(&fetch_cached(
        &cache_dir,
        &first_url(&sciq_meta, "default", "train")?,
        "sciq_train",
    )?)?;
    let jcs_va = parse_jcsqa_rows(&fetch_cached(
        &cache_dir,
        &first_url(&jcs_meta, "default", "validation")?,
        "jcsqa_val",
    )?)?;
    let jcs_tr = parse_jcsqa_rows(&fetch_cached(
        &cache_dir,
        &first_url(&jcs_meta, "default", "train")?,
        "jcsqa_train",
    )?)?;

    let mut eval_hashes: HashSet<u64> = HashSet::new();
    let eval_sets: [(&str, &[McItem]); 5] = [
        ("eval_arc_easy.jsonl", &arc_e_te[..arc_e_te.len().min(500)]),
        (
            "eval_arc_challenge.jsonl",
            &arc_c_te[..arc_c_te.len().min(500)],
        ),
        (
            "eval_commonsense_qa.jsonl",
            &csqa_va[..csqa_va.len().min(500)],
        ),
        ("eval_sciq.jsonl", &sciq_te[..sciq_te.len().min(500)]),
        (
            "eval_jcommonsense_qa.jsonl",
            &jcs_va[..jcs_va.len().min(500)],
        ),
    ];
    for (fname, items) in eval_sets {
        let mut rows = Vec::with_capacity(items.len());
        for (q_raw, prompt, choices, label) in items {
            eval_hashes.insert(norm_q_hash(q_raw));
            rows.push(json!({"prompt": prompt, "choices": choices, "label": label}));
        }
        let dst = out_dir.join(fname);
        write_jsonl_values(&dst, &rows)?;
        println!(
            "[eval] {}: {} held-out questions",
            dst.display(),
            rows.len()
        );
    }

    let mut mc_train = Vec::new();
    let mut dropped_overlap = 0usize;
    let all_tr_sources: [&[McItem]; 8] = [
        &arc_e_tr, &arc_e_tr, &arc_c_tr, &arc_c_tr, &arc_c_tr, &csqa_tr, &sciq_tr, &jcs_tr,
    ];
    for src in all_tr_sources {
        for (q_raw, prompt, choices, label) in src {
            if eval_hashes.contains(&norm_q_hash(q_raw)) {
                dropped_overlap += 1;
                continue;
            }
            let chosen = &choices[*label];
            let distractors: Vec<&String> = choices
                .iter()
                .enumerate()
                .filter(|(idx, _)| idx != label)
                .map(|(_, c)| c)
                .take(4)
                .collect();
            let max_c_len = choices.iter().map(String::len).max().unwrap_or(0);
            if prompt.len() + max_c_len <= 760 {
                mc_train.push(json!({
                    "prompt": prompt,
                    "chosen": chosen,
                    "distractors": distractors,
                }));
            }
        }
    }
    for (q_raw, ans, sup) in sciq_sup.iter().take(4000) {
        if eval_hashes.contains(&norm_q_hash(q_raw)) {
            continue;
        }
        let p_sup = format!(
            "Fact: {}\nQuestion: {}\nAnswer:",
            char_prefix(sup, 260),
            q_raw
        );
        let c_sup = format!(" {}", ans);
        if p_sup.len() + c_sup.len() <= 760 {
            mc_train.push(json!({"prompt": p_sup, "chosen": c_sup, "distractors": []}));
        }
    }
    rng.shuffle(&mut mc_train);
    let mc_dst = out_dir.join("train_mc_engram.jsonl");
    write_jsonl_values(&mc_dst, &mc_train)?;
    println!(
        "[train-mc] {}: {} records (dropped {} eval overlaps -> 0.00% leak)",
        mc_dst.display(),
        mc_train.len(),
        dropped_overlap
    );

    let mut ja_chat_rows = extract_clean_wiki_ja_qa(&cache_dir, 4500)?;
    for (q_raw, _, choices, label) in &jcs_tr {
        if eval_hashes.contains(&norm_q_hash(q_raw)) {
            continue;
        }
        ja_chat_rows.push(json!({
            "prompt": format!("<|user|>\n{}\n<|assistant|>\n", q_raw),
            "response": format!("{}です。<|end|>\n", choices[*label]),
        }));
    }
    let magpie_path = Path::new("data/flagship/galois02_magpie_clean_sft_train.jsonl");
    if magpie_path.is_file() {
        if let Ok(f) = File::open(magpie_path) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if let Ok(v) = serde_json::from_str::<Value>(line.trim()) {
                    ja_chat_rows.push(v);
                }
            }
        }
    }
    rng.shuffle(&mut ja_chat_rows);
    ja_chat_rows.retain(|r| {
        let pl = r
            .get("prompt")
            .and_then(Value::as_str)
            .map(str::len)
            .unwrap_or(0);
        let rl = r
            .get("response")
            .and_then(Value::as_str)
            .map(str::len)
            .unwrap_or(0);
        pl + rl <= 920
    });
    let ja_dst = out_dir.join("train_ja_chat_engram.jsonl");
    write_jsonl_values(&ja_dst, &ja_chat_rows)?;
    let sz = fs::metadata(&ja_dst).map(|m| m.len()).unwrap_or(0);
    println!(
        "[train-ja] {}: written ({:.2} MB)",
        ja_dst.display(),
        sz as f64 / 1e6
    );
    Ok(())
}
