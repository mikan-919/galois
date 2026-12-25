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

use super::stage1b::{stats_to_json, CACHE_DIR, SEED};

pub fn build_stage1a_pretrain(guard: &DecontamGuard, target_bytes: u64) -> Result<(), String> {
    let t0 = Instant::now();
    println!(
        "\n==================== [Stage 1A Base Pretrain: Target {:.2} GiB] ====================",
        target_bytes as f64 / 1_073_741_824.0
    );

    let cap_encyc_qa = (target_bytes as f64 * 0.35) as u64;
    let cap_math_code = (target_bytes as f64 * 0.35) as u64;
    let cap_clean_web = (target_bytes as f64 * 0.20) as u64;
    let cap_conv_know = target_bytes.saturating_sub(cap_encyc_qa + cap_math_code + cap_clean_web);

    let mut col = StreamingBucketShuffler::new(
        guard.hashes.clone(),
        Path::new("/tmp/g03_s1a_buckets"),
        &[
            "encyclopedia_dict_qa",
            "textbook_math_and_code",
            "clean_ja_web_and_prose",
            "conversational_knowledge",
        ],
        SEED + 303,
        128,
    )
    .map_err(|e| format!("init s1a buckets: {}", e))?;

    let finewiki_ja_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/HuggingFaceFW/finewiki/parquet/ja/train",
    )?;
    let finewiki_en_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/HuggingFaceFW/finewiki/parquet/en/train",
    )?;
    let dolmino_wiki_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/allenai/dolmino-mix-1124/parquet/wiki/train",
    )?;
    let aozora_urls = list_parquet_urls("https://huggingface.co/api/datasets/globis-university/aozorabunko-clean/parquet/default/train")?;
    let sw_math_tb_urls = list_parquet_urls("https://huggingface.co/api/datasets/tokyotech-llm/swallow-math-v2/parquet/swallow-math-v2-textbook/train")?;
    let sw_math_qa_urls = list_parquet_urls("https://huggingface.co/api/datasets/tokyotech-llm/swallow-math-v2/parquet/swallow-math-v2-qa/train")?;
    let finemath_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/HuggingFaceTB/finemath/parquet/finemath-4plus/train",
    )?;
    let sw_code_s4_urls = list_parquet_urls("https://huggingface.co/api/datasets/tokyotech-llm/swallow-code-v2/parquet/stage4-llm-rewrite/train")?;
    let cc_urls = list_parquet_urls("https://huggingface.co/api/datasets/JetBrains-Research/commit-chronicle/parquet/default/train")?;
    let fw2_top_urls = list_parquet_urls("https://huggingface.co/api/datasets/ShrimpLM/fineweb-2-edu-japanese-top30m/parquet/default/train")?;
    let fw2_hqp_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/epfml/FineWeb2-HQ-Plus/parquet/jpn_Jpan/train",
    )?;
    let r1_qa_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/hpprc/r1-distill-qwen-pseudo-qa/parquet/default/train",
    )?;

    let cache = Path::new(CACHE_DIR);
    let mut jobs = Vec::new();
    for (i, u) in finewiki_ja_urls.iter().enumerate() {
        jobs.push((u.clone(), cache.join(format!("finewiki_ja_{}.parquet", i))));
    }
    jobs.push((
        finewiki_en_urls[0].clone(),
        cache.join("finewiki_en_0.parquet"),
    ));
    jobs.push((
        dolmino_wiki_urls[0].clone(),
        cache.join("dolmino_wiki_0.parquet"),
    ));
    for (i, u) in aozora_urls.iter().enumerate() {
        jobs.push((u.clone(), cache.join(format!("aozora_{}.parquet", i))));
    }
    for i in 0..6.min(sw_math_tb_urls.len()) {
        jobs.push((
            sw_math_tb_urls[i].clone(),
            cache.join(format!("swallow_math_tb_{}.parquet", i)),
        ));
    }
    for i in 0..4.min(sw_math_qa_urls.len()) {
        jobs.push((
            sw_math_qa_urls[i].clone(),
            cache.join(format!("swallow_math_qa_{}.parquet", i)),
        ));
    }
    for i in 0..4.min(finemath_urls.len()) {
        jobs.push((
            finemath_urls[i].clone(),
            cache.join(format!("finemath_4p_{}.parquet", i)),
        ));
    }
    for (i, u) in sw_code_s4_urls.iter().enumerate() {
        jobs.push((
            u.clone(),
            cache.join(format!("swallow_code_s4_{}.parquet", i)),
        ));
    }
    for i in 0..4.min(cc_urls.len()) {
        jobs.push((
            cc_urls[i].clone(),
            cache.join(format!("commit_chronicle_{}.parquet", i)),
        ));
    }
    for i in 0..48.min(fw2_top_urls.len()) {
        jobs.push((
            fw2_top_urls[i].clone(),
            cache.join(format!("fw2_top30m_{:03}.parquet", i)),
        ));
    }
    for (i, u) in r1_qa_urls.iter().enumerate() {
        jobs.push((u.clone(), cache.join(format!("r1_pseudo_qa_{}.parquet", i))));
    }
    println!(
        "[1A dl] Fetching {} shards with 8 parallel workers...",
        jobs.len()
    );
    download_many(&jobs, 8, 4096)?;

    // 1A 1/4: Encyclopedia, Dictionary & QA
    println!("[1A 1/4] Ingesting Encyclopedia, Dictionary & Grounded QA (35%)...");
    let wikt_p = cache.join("wiktionary_ja_0.parquet");
    if wikt_p.is_file() {
        for_each_parquet_row(&wikt_p, &["title", "text"], |row| {
            let t = row_str(row, "title").unwrap_or("").trim();
            let tx = row_str(row, "text").unwrap_or("").trim();
            if !t.is_empty() && tx.chars().count() >= 24 {
                col.try_accept(
                    &format!("【語彙】{}\n{}", t, tx),
                    "encyclopedia_dict_qa",
                    "hpprc/jawiki-wiktionary",
                );
            }
            true
        })?;
    }

    let aq_cap = (cap_encyc_qa as f64 * 0.16) as u64;
    for i in 0..4 {
        let p = cache.join(format!("auto_wiki_qa_{}.parquet", i));
        if !p.is_file() || col.domain_bytes("encyclopedia_dict_qa") >= aq_cap {
            break;
        }
        let mut buf_qa = Vec::new();
        for_each_parquet_row(&p, &["title", "query", "answer", "text"], |row| {
            if col.domain_bytes("encyclopedia_dict_qa") >= aq_cap {
                return false;
            }
            let q = row_str(row, "query").unwrap_or("").trim();
            let a = row_str(row, "answer").unwrap_or("").trim();
            let t = row_str(row, "title").unwrap_or("").trim();
            let tx = row_str(row, "text").unwrap_or("").trim();
            if !q.is_empty() && !a.is_empty() && !t.is_empty() {
                if buf_qa.len() % 2 == 0 && tx.chars().count() >= 40 {
                    buf_qa.push(format!("【{}】{}\n問：{}\n答：{}", t, tx, q, a));
                } else {
                    buf_qa.push(format!("問（{}）：{}\n答：{}", t, q, a));
                }
                if buf_qa.len() >= 4 {
                    col.try_accept(
                        &buf_qa.join("\n\n"),
                        "encyclopedia_dict_qa",
                        "cl-nagoya/auto-wiki-qa",
                    );
                    buf_qa.clear();
                }
            }
            true
        })?;
    }

    let en_cap = (cap_encyc_qa as f64 * 0.15) as u64;
    let mut en_b = 0u64;
    for (fname, lbl) in [
        ("dolmino_wiki_0.parquet", "allenai/dolmino-mix-1124:wiki"),
        ("finewiki_en_0.parquet", "HuggingFaceFW/finewiki:en"),
    ] {
        for_each_parquet_row(&cache.join(fname), &["text"], |row| {
            if en_b >= en_cap {
                return false;
            }
            let tx = row_str(row, "text").unwrap_or("").trim();
            if tx.chars().count() >= 240 {
                en_b += col.try_accept(tx, "encyclopedia_dict_qa", lbl);
            }
            true
        })?;
    }

    for i in 0..finewiki_ja_urls.len() {
        if col.domain_bytes("encyclopedia_dict_qa") >= cap_encyc_qa {
            break;
        }
        for_each_parquet_row(
            &cache.join(format!("finewiki_ja_{}.parquet", i)),
            &["title", "text"],
            |row| {
                if col.domain_bytes("encyclopedia_dict_qa") >= cap_encyc_qa {
                    return false;
                }
                let t = row_str(row, "title").unwrap_or("").trim();
                let tx = row_str(row, "text").unwrap_or("").trim();
                if tx.chars().count() >= 140 {
                    let doc = if !t.is_empty() && !tx.starts_with('#') {
                        format!("# {}\n{}", t, tx)
                    } else {
                        tx.to_string()
                    };
                    col.try_accept(&doc, "encyclopedia_dict_qa", "HuggingFaceFW/finewiki:ja");
                }
                true
            },
        )?;
    }

    if col.domain_bytes("encyclopedia_dict_qa") < cap_encyc_qa {
        let mut wk_buf = Vec::new();
        for line in stream_remote_lines(
            "https://huggingface.co/datasets/FMA03/jp-wiki-knowledge-pack/resolve/main/stage2/facts.jsonl",
        )? {
            if col.domain_bytes("encyclopedia_dict_qa") >= cap_encyc_qa {
                break;
            }
            if let Ok(obj) = serde_json::from_str::<Value>(&line) {
                let st = obj.get("statement").and_then(Value::as_str).unwrap_or("").trim();
                let hd = obj.get("heading").and_then(Value::as_str).unwrap_or("").trim();
                if st.chars().count() >= 18 {
                    wk_buf.push(if hd.is_empty() { st.to_string() } else { format!("{}: {}", hd, st) });
                    if wk_buf.len() >= 10 {
                        col.try_accept(&wk_buf.join("\n"), "encyclopedia_dict_qa", "FMA03/jp-wiki-knowledge-pack");
                        wk_buf.clear();
                    }
                }
            }
        }
    }

    // 1A 2/4: Textbook Math & Permissive Code
    println!("[1A 2/4] Ingesting Textbook Math & Permissive Code (35%)...");
    let math_subcap = (cap_math_code as f64 * 0.46) as u64;
    let mtb_cap = (math_subcap as f64 * 0.58) as u64;
    let mqa_cap = (math_subcap as f64 * 0.82) as u64;

    for i in 0..6.min(sw_math_tb_urls.len()) {
        if col.domain_bytes("textbook_math_and_code") >= mtb_cap {
            break;
        }
        for_each_parquet_row(
            &cache.join(format!("swallow_math_tb_{}.parquet", i)),
            &["text"],
            |row| {
                if col.domain_bytes("textbook_math_and_code") >= mtb_cap {
                    return false;
                }
                let tx = row_str(row, "text").unwrap_or("").trim();
                if tx.chars().count() >= 140 {
                    col.try_accept(
                        tx,
                        "textbook_math_and_code",
                        "tokyotech-llm/swallow-math-v2:textbook",
                    );
                }
                true
            },
        )?;
    }
    for i in 0..4.min(sw_math_qa_urls.len()) {
        if col.domain_bytes("textbook_math_and_code") >= mqa_cap {
            break;
        }
        for_each_parquet_row(
            &cache.join(format!("swallow_math_qa_{}.parquet", i)),
            &["text"],
            |row| {
                if col.domain_bytes("textbook_math_and_code") >= mqa_cap {
                    return false;
                }
                let tx = row_str(row, "text").unwrap_or("").trim();
                if tx.chars().count() >= 120 {
                    col.try_accept(
                        tx,
                        "textbook_math_and_code",
                        "tokyotech-llm/swallow-math-v2:qa",
                    );
                }
                true
            },
        )?;
    }
    for i in 0..4.min(finemath_urls.len()) {
        if col.domain_bytes("textbook_math_and_code") >= math_subcap {
            break;
        }
        for_each_parquet_row(
            &cache.join(format!("finemath_4p_{}.parquet", i)),
            &["text"],
            |row| {
                if col.domain_bytes("textbook_math_and_code") >= math_subcap {
                    return false;
                }
                let tx = row_str(row, "text").unwrap_or("").trim();
                if tx.chars().count() >= 160 {
                    col.try_accept(tx, "textbook_math_and_code", "HuggingFaceTB/finemath:4plus");
                }
                true
            },
        )?;
    }

    // Local permissive Rust/CUDA sources
    fn walk_local_code(dir: &Path, col: &mut StreamingBucketShuffler) {
        let Ok(rd) = fs::read_dir(dir) else { return };
        let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            let p = entry.path();
            let name = entry.file_name().to_string_lossy().into_owned();
            if p.is_dir() {
                walk_local_code(&p, col);
            } else if (name.ends_with(".rs") || name.ends_with(".cu") || name.ends_with(".cuh"))
                && !name.contains("test")
                && !name.contains("eval")
            {
                if let Ok(txt) = fs::read_to_string(&p) {
                    let t = txt.trim();
                    if t.chars().count() >= 160 {
                        col.try_accept(
                            &format!("// File: {}\n{}", p.display(), t),
                            "textbook_math_and_code",
                            "local_permissive_rust_cuda",
                        );
                    }
                }
            }
        }
    }
    for root in [
        "src/00",
        "src/01",
        "src/02",
        "kernels/00",
        "kernels/01",
        "kernels/02",
    ] {
        let p = Path::new(root);
        if p.is_dir() {
            walk_local_code(p, &mut col);
        }
    }

    for lang in ["rust", "c++", "c", "typescript", "go", "cuda", "python"] {
        let p_j = cache.join(format!("commitpack_{}.jsonl", lang.replace('+', "p")));
        if let Ok(f) = File::open(&p_j) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if let Ok(obj) = serde_json::from_str::<Value>(line.trim()) {
                    if !is_permissive_spdx(obj.get("license").and_then(Value::as_str)) {
                        continue;
                    }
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
                    let nc = new_c.chars().count();
                    if (100..=8000).contains(&nc) {
                        col.try_accept(
                            &format!("// {} ({})\n{}", lang, subj, new_c),
                            "textbook_math_and_code",
                            &format!("bigcode/commitpackft:{}", lang),
                        );
                    }
                }
            }
        }
    }

    let cc_cap = (cap_math_code as f64 * 0.65) as u64;
    for i in 0..4.min(cc_urls.len()) {
        if col.domain_bytes("textbook_math_and_code") >= cc_cap {
            break;
        }
        for_each_parquet_row(
            &cache.join(format!("commit_chronicle_{}.parquet", i)),
            &["message", "language", "license", "mods"],
            |row| {
                if col.domain_bytes("textbook_math_and_code") >= cc_cap {
                    return false;
                }
                if !is_permissive_spdx(row_str(row, "license")) {
                    return true;
                }
                let lang = row_str(row, "language").unwrap_or("");
                let msg = row_str(row, "message").unwrap_or("").trim();
                let mut diffs = Vec::new();
                if let Some(mods) = row_field(row, "mods").and_then(field_as_list) {
                    for m in mods.iter().take(3) {
                        if let Some(mg) = field_as_group(m) {
                            let df = row_str(mg, "diff").unwrap_or("").trim();
                            let np = row_str(mg, "new_path")
                                .or_else(|| row_str(mg, "old_path"))
                                .unwrap_or("");
                            let dc = df.chars().count();
                            if (40..=3000).contains(&dc) {
                                diffs.push(format!("--- {}\n{}", np, df));
                            }
                        }
                    }
                }
                if !msg.is_empty() && !diffs.is_empty() {
                    col.try_accept(
                        &format!("Commit ({}): {}\n{}", lang, msg, diffs.join("\n")),
                        "textbook_math_and_code",
                        "JetBrains-Research/commit-chronicle",
                    );
                }
                true
            },
        )?;
    }

    for i in 0..sw_code_s4_urls.len() {
        if col.domain_bytes("textbook_math_and_code") >= cap_math_code {
            break;
        }
        for_each_parquet_row(
            &cache.join(format!("swallow_code_s4_{}.parquet", i)),
            &["license_type", "improved_text", "text"],
            |row| {
                if col.domain_bytes("textbook_math_and_code") >= cap_math_code {
                    return false;
                }
                if row_str(row, "license_type") != Some("permissive") {
                    return true;
                }
                let code = row_str(row, "improved_text")
                    .or_else(|| row_str(row, "text"))
                    .unwrap_or("")
                    .trim();
                if code.chars().count() >= 120 {
                    col.try_accept(
                        code,
                        "textbook_math_and_code",
                        "tokyotech-llm/swallow-code-v2:stage4_permissive",
                    );
                }
                true
            },
        )?;
    }

    for s5_shard in 1..=15 {
        if col.domain_bytes("textbook_math_and_code") >= cap_math_code {
            break;
        }
        let u_s5 = format!(
            "https://huggingface.co/datasets/tokyotech-llm/swallow-code-v2/resolve/main/stage5-auto-format/python/medium/train_{:04}.jsonl",
            s5_shard
        );
        if let Ok(lines) = stream_remote_lines(&u_s5) {
            for line in lines {
                if col.domain_bytes("textbook_math_and_code") >= cap_math_code {
                    break;
                }
                if let Ok(obj) = serde_json::from_str::<Value>(&line) {
                    if obj.get("license_type").and_then(Value::as_str) != Some("permissive") {
                        continue;
                    }
                    let code = obj.get("text").and_then(Value::as_str).unwrap_or("").trim();
                    if code.chars().count() >= 120 {
                        col.try_accept(
                            code,
                            "textbook_math_and_code",
                            "tokyotech-llm/swallow-code-v2:stage5_permissive",
                        );
                    }
                }
            }
        }
    }

    // 1A 3/4: Clean JA Web & Modern Aozora
    println!("[1A 3/4] Ingesting Ultra-Clean Japanese Edu/HQ Web & Modern Aozora Prose (20%)...");
    for i in 0..aozora_urls.len() {
        for_each_parquet_row(
            &cache.join(format!("aozora_{}.parquet", i)),
            &["text", "meta"],
            |row| {
                let is_modern = row_field(row, "meta")
                    .and_then(field_as_group)
                    .and_then(|g| row_str(g, "文字遣い種別"))
                    == Some("新字新仮名");
                if !is_modern {
                    return true;
                }
                if let Some(tx) = clean_ja_engram_prose(row_str(row, "text").unwrap_or(""), 200) {
                    let total_c = tx.chars().count();
                    let mut off = 0usize;
                    while off < total_c {
                        let chunk = char_slice(&tx, off, off + 4000).trim();
                        if chunk.chars().count() >= 240 {
                            col.try_accept(
                                chunk,
                                "clean_ja_web_and_prose",
                                "globis-university/aozorabunko-clean:新字新仮名",
                            );
                        }
                        off += 4000;
                    }
                }
                true
            },
        )?;
    }

    let hqp_cap = (cap_clean_web as f64 * 0.35) as u64;
    for (i, u) in fw2_hqp_urls.iter().take(6).enumerate() {
        if col.domain_bytes("clean_ja_web_and_prose") >= hqp_cap {
            break;
        }
        if let Err(e) = for_each_remote_parquet_row(u, &["text"], |row| {
            if col.domain_bytes("clean_ja_web_and_prose") >= hqp_cap {
                return false;
            }
            if let Some(tx) = clean_ja_engram_prose(row_str(row, "text").unwrap_or(""), 200) {
                col.try_accept(
                    &tx,
                    "clean_ja_web_and_prose",
                    "epfml/FineWeb2-HQ-Plus:jpn_Jpan",
                );
            }
            true
        }) {
            eprintln!("  [warn] HQ-Plus shard {} range read skipped: {}", i, e);
        }
    }

    for i in 0..48.min(fw2_top_urls.len()) {
        if col.domain_bytes("clean_ja_web_and_prose") >= cap_clean_web {
            break;
        }
        for_each_parquet_row(
            &cache.join(format!("fw2_top30m_{:03}.parquet", i)),
            &["text", "score"],
            |row| {
                if col.domain_bytes("clean_ja_web_and_prose") >= cap_clean_web {
                    return false;
                }
                if row_f64(row, "score").unwrap_or(0.0) < 3.25 {
                    return true;
                }
                if let Some(tx) = clean_ja_engram_prose(row_str(row, "text").unwrap_or(""), 180) {
                    col.try_accept(
                        &tx,
                        "clean_ja_web_and_prose",
                        "ShrimpLM/fineweb-2-edu-japanese-top30m:score>=3.25",
                    );
                }
                true
            },
        )?;
    }

    // 1A 4/4: Conversational & Explanatory Knowledge
    println!("[1A 4/4] Ingesting Conversational & Explanatory Knowledge (10%)...");
    let ext_p = cache.join("extraction_wiki_ja_v03_0.parquet");
    if ext_p.is_file() {
        for_each_parquet_row(&ext_p, &["conversations"], |row| {
            let conv = extract_parquet_conv_turns(row, "conversations");
            let parts: Vec<String> = conv
                .iter()
                .filter(|(_, c)| !c.is_empty())
                .map(|(r, c)| format!("{}：{}", if r == "user" { "質問" } else { "応答" }, c))
                .collect();
            if parts.len() >= 2 {
                col.try_accept(
                    &parts.join("\n"),
                    "conversational_knowledge",
                    "llm-jp/extraction-wiki-ja:v0.3",
                );
            }
            true
        })?;
    }

    let mag_p = cache.join("magpie_ja_0.parquet");
    if mag_p.is_file() {
        for_each_parquet_row(&mag_p, &["conversations"], |row| {
            let conv = extract_parquet_conv_turns(row, "conversations");
            if conv
                .iter()
                .any(|(_, c)| AI_META_BOILERPLATE.iter().any(|b| c.contains(b)))
            {
                return true;
            }
            let parts: Vec<String> = conv
                .iter()
                .filter(|(_, c)| !c.is_empty())
                .map(|(r, c)| {
                    format!(
                        "{}：{}",
                        if r == "user" {
                            "ユーザー"
                        } else {
                            "アシスタント"
                        },
                        c
                    )
                })
                .collect();
            if parts.len() >= 2 {
                col.try_accept(
                    &parts.join("\n"),
                    "conversational_knowledge",
                    "llm-jp/magpie-sft-v1.0",
                );
            }
            true
        })?;
    }

    for i in 0..r1_qa_urls.len() {
        if col.domain_bytes("conversational_knowledge") >= cap_conv_know {
            break;
        }
        for_each_parquet_row(
            &cache.join(format!("r1_pseudo_qa_{}.parquet", i)),
            &["query", "answer"],
            |row| {
                if col.domain_bytes("conversational_knowledge") >= cap_conv_know {
                    return false;
                }
                let q = row_str(row, "query").unwrap_or("").trim();
                let a = row_str(row, "answer").unwrap_or("").trim();
                if q.chars().count() >= 8 && a.chars().count() >= 48 && !has_repeat_char(a, 25) {
                    col.try_accept(
                        &format!("質問：{}\n解説：{}", q, a),
                        "conversational_knowledge",
                        "hpprc/r1-distill-qwen-pseudo-qa",
                    );
                }
                true
            },
        )?;
    }

    let out_tr = Path::new(G03_DATA_ROOT).join("s1a_pretrain/galois03_s1a_base_16g_train.utf8");
    let out_va = Path::new(G03_DATA_ROOT).join("s1a_pretrain/galois03_s1a_base_16g_val.utf8");
    fs::create_dir_all(out_tr.parent().unwrap()).map_err(|e| e.to_string())?;
    fs::copy(
        Path::new(G03_DATA_ROOT).join("eval_locks/heldout_hd_mix_val.utf8"),
        &out_va,
    )
    .map_err(|e| format!("copy val lock: {}", e))?;

    let extra = stats_to_json(&col);
    let total_docs = col.total_docs;
    col.finalize_shuffled_utf8(&out_tr, SEED + 404)
        .map_err(|e| format!("finalize s1a: {}", e))?;
    let (tr_bytes, tr_fp) = compute_corpus_fingerprint(&out_tr).map_err(|e| e.to_string())?;

    write_verified_manifest(
        &Path::new(G03_DATA_ROOT).join("manifests/galois03_s1a_base_16g.manifest.json"),
        "galois03_s1a_base_16g",
        "s1a_pretrain",
        "Galois-03 base-145m De-Webbed High-Density Pretraining Corpus (1.5x Chinchilla)",
        1024,
        &out_tr,
        &out_va,
        guard,
        extra,
    )?;
    println!(
        "[Stage 1A DONE in {:.1}s] {:.3} GiB, docs={}, fp={}",
        t0.elapsed().as_secs_f64(),
        tr_bytes as f64 / 1_073_741_824.0,
        total_docs,
        tr_fp
    );
    Ok(())
}
