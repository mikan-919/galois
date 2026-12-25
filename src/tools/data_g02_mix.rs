//! Unified Galois-02 Open Pretraining Corpus Builder (`--preset high-density | chinchilla-11g`).
//!
//! Replaces both `scripts/build_high_density_mix.py` and `scripts/build_chinchilla_11g_mix.py`.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::time::{Instant, SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::shared::sha256::{compute_file_sha256_hex, SplitMix64};

use super::net::{
    download_file, download_many, extract_parquet_conv_turns, for_each_parquet_row,
    for_each_remote_parquet_row, list_parquet_urls, row_f64, row_str,
};
use super::text::{
    char_prefix, count_ja_chars, doc_fingerprints, for_each_utf8_doc, has_repeat_char,
    html_unescape, index_utf8_val_hashes, is_clean_ja_prose, normalize_newlines,
    write_verified_utf8, StreamingBucketShuffler,
};

const AI_REFUSAL_PATTERNS: &[&str] = &[
    "AI言語モデルとして",
    "AIアシスタントとして",
    "OpenAI",
    "ChatGPT",
    "申し訳ありませんが、私には",
    "申し訳ございませんが、AI",
    "As an AI language model",
];

fn now_unix() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn format_conversation(turns: &[(String, String)], idx: usize) -> String {
    let mode = idx % 10;
    let mut parts = Vec::with_capacity(turns.len());
    for (q, a) in turns {
        if mode < 4 {
            parts.push(format!("質問: {}\n\n回答:\n{}", q, a));
        } else if mode < 7 {
            parts.push(format!("【問題・質問】\n{}\n\n【解説・回答】\n{}", q, a));
        } else {
            parts.push(format!("<|user|>\n{}\n<|assistant|>\n{}", q, a));
        }
    }
    parts.join("\n\n")
}

fn classify_seed_doc(d: &str) -> &'static str {
    let head = char_prefix(d, 260);
    if head.starts_with("質問:")
        || head.starts_with("【問題・質問】")
        || head.starts_with("<|user|>")
        || head.starts_with("# ")
    {
        return "ja_qa_encyclopedia";
    }
    if count_ja_chars(head) < 6 {
        let h600 = char_prefix(d, 600);
        if [
            "def ",
            "fn ",
            "class ",
            "#include",
            "pub struct",
            "import ",
            "return ",
        ]
        .iter()
        .any(|kw| h600.contains(kw))
        {
            return "code_rewritten_systems";
        }
        return "math_and_textbooks";
    }
    if ["定理", "証明", "方程式", "微分", "積分", "$$", "\\frac"]
        .iter()
        .any(|kw| head.contains(kw))
    {
        return "math_and_textbooks";
    }
    "ja_web_edu"
}

fn build_high_density_mix(
    out_dir: &Path,
    tmp_dir: &Path,
    scale: f64,
    keep_shards: bool,
) -> Result<(), String> {
    const SEED: u64 = 20261219;
    let t_start = Instant::now();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {}", out_dir.display(), e))?;
    fs::create_dir_all(tmp_dir).map_err(|e| format!("mkdir {}: {}", tmp_dir.display(), e))?;

    let cap_ja_web = (824_000_000.0 * scale) as usize;
    let cap_magpie = (150_000_000.0 * scale) as usize;
    let cap_wiki = (132_000_000.0 * scale) as usize;
    let cap_local_qa = (40_000_000.0 * scale) as usize;
    let cap_local_code = (28_000_000.0 * scale) as usize;
    let cap_swallow_code = (234_000_000.0 * scale) as usize;
    let cap_math_tb = (80_000_000.0 * scale) as usize;
    let cap_math_qa = (42_000_000.0 * scale) as usize;
    let cap_cosmo = (39_000_000.0 * scale) as usize;

    let val_targets: [(&str, usize); 4] = [
        ("ja_web_edu", (4_000_000.0 * scale) as usize),
        ("ja_qa_encyclopedia", (1_800_000.0 * scale) as usize),
        ("code_rewritten_systems", (1_300_000.0 * scale) as usize),
        ("math_and_textbooks", (900_000.0 * scale) as usize),
    ];

    let guard_paths = vec![
        out_dir.join("fineweb2_ja_val.utf8"),
        PathBuf::from("/tmp/spin_rope_unified/code_val.utf8"),
    ];
    let val_hashes = index_utf8_val_hashes(&guard_paths);
    let mut seen: HashSet<u64> = val_hashes.clone();
    let mut val_blocked = 0u64;
    let mut dup_skipped = 0u64;
    let mut source_stats: BTreeMap<String, (u64, u64)> = BTreeMap::new();
    println!(
        "[init] Indexed {} validation decontamination hashes",
        val_hashes.len()
    );

    let mut try_accept = |text: &str, source_key: &str| -> Option<String> {
        let t = normalize_newlines(text);
        if t.is_empty() {
            return None;
        }
        let fps = doc_fingerprints(&t);
        if fps.iter().any(|fp| val_hashes.contains(fp)) {
            val_blocked += 1;
            return None;
        }
        if seen.contains(&fps[0]) || seen.contains(&fps[1]) {
            dup_skipped += 1;
            return None;
        }
        seen.insert(fps[0]);
        seen.insert(fps[1]);
        let doc = format!("{}\n\n", t);
        let entry = source_stats.entry(source_key.to_string()).or_default();
        entry.0 += 1;
        entry.1 += doc.len() as u64;
        Some(doc)
    };

    let jobs = vec![
        (
            "https://huggingface.co/api/datasets/llm-jp/magpie-sft-v1.0/parquet/default/train/0.parquet".to_string(),
            tmp_dir.join("magpie_ja_0.parquet"),
        ),
        (
            "https://huggingface.co/api/datasets/tokyotech-llm/swallow-code-v2/parquet/stage4-llm-rewrite/train/0.parquet".to_string(),
            tmp_dir.join("swallow_code_0.parquet"),
        ),
        (
            "https://huggingface.co/api/datasets/tokyotech-llm/swallow-code-v2/parquet/stage4-llm-rewrite/train/1.parquet".to_string(),
            tmp_dir.join("swallow_code_1.parquet"),
        ),
        (
            "https://huggingface.co/api/datasets/tokyotech-llm/swallow-math-v2/parquet/swallow-math-v2-textbook/train/0.parquet".to_string(),
            tmp_dir.join("swallow_math_tb_0.parquet"),
        ),
        (
            "https://huggingface.co/api/datasets/tokyotech-llm/swallow-math-v2/parquet/swallow-math-v2-qa/train/0.parquet".to_string(),
            tmp_dir.join("swallow_math_qa_0.parquet"),
        ),
    ];
    println!(
        "[step 1/5] Downloading {} open Parquet shards in parallel...",
        jobs.len()
    );
    let local_shards = download_many(&jobs, 5, 1_000_000)?;

    let mut buckets: BTreeMap<&'static str, Vec<String>> = BTreeMap::new();
    for dom in [
        "ja_web_edu",
        "ja_qa_encyclopedia",
        "code_rewritten_systems",
        "math_and_textbooks",
    ] {
        buckets.insert(dom, Vec::new());
    }

    // Domain 1: FineWeb-2 JA (local seed or live download from HF)
    let fw2_path = out_dir.join("fineweb2_ja_chinchilla_train.utf8");
    let mut ja_web_b = 0usize;
    if fw2_path.is_file() {
        println!(
            "[step 2/5] Filtering Domain 1 (ja_web_edu) from {}...",
            fw2_path.display()
        );
        let _ = for_each_utf8_doc(&fw2_path, |d| {
            if !is_clean_ja_prose(d) {
                return true;
            }
            if let Some(doc) = try_accept(d, "fineweb2_edu_ja") {
                ja_web_b += doc.len();
                buckets.get_mut("ja_web_edu").unwrap().push(doc);
            }
            ja_web_b < cap_ja_web
        });
    } else {
        println!(
            "[step 2/5] Local {} absent; streaming Domain 1 (ja_web_edu) from HF FineWeb-2 Edu JA...",
            fw2_path.display()
        );
        let fw2_urls = list_parquet_urls(
            "https://huggingface.co/api/datasets/hotchpotch/fineweb-2-edu-japanese/parquet/default/train",
        )?;
        for (idx, u) in fw2_urls.iter().take(6).enumerate() {
            if ja_web_b >= cap_ja_web {
                break;
            }
            let p = download_file(
                u,
                &tmp_dir.join(format!("fw2_ja_{}.parquet", idx)),
                1_000_000,
                None,
            )?;
            for_each_parquet_row(&p, &["text", "score"], |row| {
                let sc = row_f64(row, "score");
                let txt = row_str(row, "text").unwrap_or("").trim();
                if sc.is_some_and(|v| v < 2.0) || !is_clean_ja_prose(txt) {
                    return true;
                }
                if let Some(doc) = try_accept(txt, "fineweb2_edu_ja") {
                    ja_web_b += doc.len();
                    buckets.get_mut("ja_web_edu").unwrap().push(doc);
                }
                ja_web_b < cap_ja_web
            })?;
            if !keep_shards {
                let _ = fs::remove_file(&p);
            }
        }
    }
    println!(
        "  -> ja_web_edu: {} docs ({:.2} MB)",
        buckets["ja_web_edu"].len(),
        ja_web_b as f64 / 1e6
    );

    // Domain 2: Magpie-JA + Local OASST2/Dolly + Wikipedia-JA
    println!("[step 3/5] Building Domain 2 (ja_qa_encyclopedia)...");
    let mut mag_b = 0usize;
    let mut mag_idx = 0usize;
    for_each_parquet_row(&local_shards[0], &["conversations"], |row| {
        let conv = extract_parquet_conv_turns(row, "conversations");
        if conv.len() < 2 {
            return true;
        }
        let mut turns = Vec::new();
        let mut bad = false;
        let mut i = 0;
        while i + 1 < conv.len() {
            let (ref r0, ref q) = conv[i];
            let (ref r1, ref a) = conv[i + 1];
            i += 2;
            if r0 != "user" || r1 != "assistant" || q.chars().count() < 8 || a.chars().count() < 80
            {
                continue;
            }
            if AI_REFUSAL_PATTERNS.iter().any(|p| a.contains(p)) || has_repeat_char(a, 29) {
                bad = true;
                break;
            }
            turns.push((q.clone(), a.clone()));
        }
        if bad || turns.is_empty() {
            return true;
        }
        let txt = format_conversation(&turns, mag_idx);
        mag_idx += 1;
        if let Some(doc) = try_accept(&txt, "llm_jp_magpie_sft_v1") {
            mag_b += doc.len();
            buckets.get_mut("ja_qa_encyclopedia").unwrap().push(doc);
        }
        mag_b < cap_magpie
    })?;

    let mut loc_qa_b = 0usize;
    let oasst_p = Path::new("data/raw_01m/oasst2_ja.jsonl");
    if oasst_p.is_file() {
        if let Ok(f) = File::open(oasst_p) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if loc_qa_b >= (cap_local_qa as f64 * 0.72) as usize {
                    break;
                }
                let Ok(obj) = serde_json::from_str::<Value>(line.trim()) else {
                    continue;
                };
                let Some(conv) = obj.get("conversations").and_then(Value::as_array) else {
                    continue;
                };
                let mut turns = Vec::new();
                let mut i = 0;
                while i + 1 < conv.len() {
                    let q = conv[i]
                        .get("content")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let a = conv[i + 1]
                        .get("content")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    i += 2;
                    if q.chars().count() >= 8
                        && a.chars().count() >= 60
                        && !AI_REFUSAL_PATTERNS.iter().any(|p| a.contains(p))
                    {
                        turns.push((q.to_string(), a.to_string()));
                    }
                }
                if !turns.is_empty() {
                    let txt = format_conversation(&turns, mag_idx);
                    mag_idx += 1;
                    if let Some(doc) = try_accept(&txt, "llm_jp_oasst2_ja") {
                        loc_qa_b += doc.len();
                        buckets.get_mut("ja_qa_encyclopedia").unwrap().push(doc);
                    }
                }
            }
        }
    }
    let dolly_p = Path::new("data/raw_01m/dolly_15k_ja.json");
    if dolly_p.is_file() && loc_qa_b < cap_local_qa {
        if let Ok(raw) = fs::read_to_string(dolly_p) {
            if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw) {
                for obj in items {
                    if loc_qa_b >= cap_local_qa {
                        break;
                    }
                    let ins = obj
                        .get("instruction")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let inp = obj
                        .get("input")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let out = obj
                        .get("output")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let q = if inp.is_empty() {
                        ins.to_string()
                    } else {
                        format!("{}\n\n{}", ins, inp)
                    };
                    if q.chars().count() >= 8 && out.chars().count() >= 60 {
                        let txt = format_conversation(&[(q, out.to_string())], mag_idx);
                        mag_idx += 1;
                        if let Some(doc) = try_accept(&txt, "dolly_15k_ja") {
                            loc_qa_b += doc.len();
                            buckets.get_mut("ja_qa_encyclopedia").unwrap().push(doc);
                        }
                    }
                }
            }
        }
    }

    let mut wiki_b = 0usize;
    let wiki_url =
        "https://huggingface.co/api/datasets/izumi-lab/wikipedia-ja-20230720/parquet/default/train/0.parquet";
    for_each_remote_parquet_row(wiki_url, &["title", "text"], |row| {
        let title = html_unescape(row_str(row, "title").unwrap_or("").trim());
        let body = html_unescape(row_str(row, "text").unwrap_or("").trim());
        if body.chars().count() < 320
            || char_prefix(&body, 140).contains("曖昧さ回避")
            || has_repeat_char(&body, 29)
        {
            return true;
        }
        let doc_txt = if title.is_empty() {
            body
        } else {
            format!("# {}\n\n{}", title, body)
        };
        if let Some(doc) = try_accept(&doc_txt, "wikipedia_ja_20230720") {
            wiki_b += doc.len();
            buckets.get_mut("ja_qa_encyclopedia").unwrap().push(doc);
        }
        wiki_b < cap_wiki
    })?;
    println!(
        "  -> ja_qa_encyclopedia: {} docs (magpie={:.1}MB, wiki={:.1}MB, oasst+dolly={:.1}MB)",
        buckets["ja_qa_encyclopedia"].len(),
        mag_b as f64 / 1e6,
        wiki_b as f64 / 1e6,
        loc_qa_b as f64 / 1e6
    );

    // Domain 3: Local Rust/CUDA + Swallow-Code-v2
    println!("[step 4/5] Building Domain 3 (code_rewritten_systems)...");
    let mut loc_code_b = 0usize;
    let loc_code_p = Path::new("/tmp/spin_rope_unified/code_train.utf8");
    if loc_code_p.is_file() {
        let _ = for_each_utf8_doc(loc_code_p, |d| {
            if d.chars().count() >= 120 {
                if let Some(doc) = try_accept(d, "crates_io_rust_and_cuda") {
                    loc_code_b += doc.len();
                    buckets.get_mut("code_rewritten_systems").unwrap().push(doc);
                }
            }
            loc_code_b < cap_local_code
        });
    }

    let mut scode_b = 0usize;
    let scode_target = cap_swallow_code + cap_local_code.saturating_sub(loc_code_b);
    for shard_idx in [1usize, 2usize] {
        if scode_b >= scode_target {
            break;
        }
        for_each_parquet_row(&local_shards[shard_idx], &["text", "score"], |row| {
            let txt = row_str(row, "text").unwrap_or("").trim();
            let sc = row_f64(row, "score");
            let nc = txt.chars().count();
            if !(140..=52_000).contains(&nc) || sc.is_some_and(|v| v < 2.0) {
                return true;
            }
            if txt.lines().map(|l| l.chars().count()).max().unwrap_or(0) > 1000 {
                return true;
            }
            if let Some(doc) = try_accept(txt, "swallow_code_v2_stage4_rewrite") {
                scode_b += doc.len();
                buckets.get_mut("code_rewritten_systems").unwrap().push(doc);
            }
            scode_b < scode_target
        })?;
    }
    println!(
        "  -> code_rewritten_systems: {} docs (swallow_code_v2={:.1}MB, rust_cuda={:.1}MB)",
        buckets["code_rewritten_systems"].len(),
        scode_b as f64 / 1e6,
        loc_code_b as f64 / 1e6
    );

    // Domain 4: Swallow-Math-v2 (textbook + qa) + Cosmopedia-v2
    println!("[step 5/5] Building Domain 4 (math_and_textbooks)...");
    let mut m_tb_b = 0usize;
    for_each_parquet_row(&local_shards[3], &["text"], |row| {
        let txt = row_str(row, "text").unwrap_or("").trim();
        if txt.chars().count() < 160 || has_repeat_char(txt, 29) {
            return true;
        }
        if let Some(doc) = try_accept(txt, "swallow_math_v2_textbook") {
            m_tb_b += doc.len();
            buckets.get_mut("math_and_textbooks").unwrap().push(doc);
        }
        m_tb_b < cap_math_tb
    })?;

    let mut m_qa_b = 0usize;
    for_each_parquet_row(&local_shards[4], &["text"], |row| {
        let txt = row_str(row, "text").unwrap_or("").trim();
        if txt.chars().count() < 140 || has_repeat_char(txt, 29) {
            return true;
        }
        if let Some(doc) = try_accept(txt, "swallow_math_v2_qa") {
            m_qa_b += doc.len();
            buckets.get_mut("math_and_textbooks").unwrap().push(doc);
        }
        m_qa_b < cap_math_qa
    })?;

    let mut cosmo_b = 0usize;
    let cosmo_url =
        "https://huggingface.co/api/datasets/HuggingFaceTB/smollm-corpus/parquet/cosmopedia-v2/train/0.parquet";
    for_each_remote_parquet_row(cosmo_url, &["text"], |row| {
        let txt = row_str(row, "text").unwrap_or("").trim();
        if txt.chars().count() < 200 || has_repeat_char(txt, 29) {
            return true;
        }
        if let Some(doc) = try_accept(txt, "smollm_cosmopedia_v2") {
            cosmo_b += doc.len();
            buckets.get_mut("math_and_textbooks").unwrap().push(doc);
        }
        cosmo_b < cap_cosmo
    })?;
    println!(
        "  -> math_and_textbooks: {} docs (swallow_tb={:.1}MB, swallow_qa={:.1}MB, cosmopedia={:.1}MB)",
        buckets["math_and_textbooks"].len(),
        m_tb_b as f64 / 1e6,
        m_qa_b as f64 / 1e6,
        cosmo_b as f64 / 1e6
    );

    let mut rng = SplitMix64::new(SEED);
    let mut train_docs = Vec::new();
    let mut val_docs = Vec::new();
    let mut domain_summary = serde_json::Map::new();

    for (dom, v_cap) in val_targets {
        let mut docs = buckets.remove(dom).unwrap_or_default();
        rng.shuffle(&mut docs);
        let (mut v_b, mut t_b, mut v_c, mut t_c) = (0usize, 0usize, 0usize, 0usize);
        for d in docs {
            if v_b < v_cap && d.len() <= 16_384 {
                v_b += d.len();
                v_c += 1;
                val_docs.push(d);
            } else {
                t_b += d.len();
                t_c += 1;
                train_docs.push(d);
            }
        }
        domain_summary.insert(
            dom.to_string(),
            json!({
                "train_docs": t_c,
                "train_bytes": t_b,
                "train_mb": ((t_b as f64 / 1e4).round()) / 100.0,
                "val_docs": v_c,
                "val_bytes": v_b,
            }),
        );
    }
    rng.shuffle(&mut train_docs);
    rng.shuffle(&mut val_docs);

    let train_path = out_dir.join("galois02_high_density_mix_train.utf8");
    let val_path = out_dir.join("galois02_high_density_mix_val.utf8");
    let manifest_path = out_dir.join("galois02_high_density_mix_manifest.json");
    let (train_bytes, train_sha) =
        write_verified_utf8(&train_path, &train_docs).map_err(|e| format!("write train: {}", e))?;
    let (val_bytes, val_sha) =
        write_verified_utf8(&val_path, &val_docs).map_err(|e| format!("write val: {}", e))?;

    for (_, v) in domain_summary.iter_mut() {
        let tb = v["train_bytes"].as_u64().unwrap_or(0) as f64;
        v["train_share_pct"] =
            json!(((10000.0 * tb / (train_bytes.max(1) as f64)).round()) / 100.0);
    }

    let manifest = json!({
        "name": "galois02_high_density_mix",
        "target_engine": "Galois-02 v5 Plan-A 2-Tier (StreamingUtf8Corpus POSIX mmap + 4-round Feistel 1-epoch sampler)",
        "created_at_unix": now_unix(),
        "seed": SEED,
        "train_file": train_path.display().to_string(),
        "train_bytes": train_bytes,
        "train_mb": ((train_bytes as f64 / 1e4).round()) / 100.0,
        "train_mib": ((train_bytes as f64 * 100.0 / 1_048_576.0).round()) / 100.0,
        "train_docs": train_docs.len(),
        "train_sha256": train_sha,
        "val_file": val_path.display().to_string(),
        "val_bytes": val_bytes,
        "val_docs": val_docs.len(),
        "val_sha256": val_sha,
        "decontamination": {
            "indexed_val_hashes": val_hashes.len(),
            "val_leaks_blocked": val_blocked,
            "duplicates_removed": dup_skipped,
        },
        "domains": domain_summary,
    });
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap() + "\n",
    )
    .map_err(|e| format!("write manifest: {}", e))?;

    if !keep_shards {
        for p in &local_shards {
            let _ = fs::remove_file(p);
        }
        let _ = fs::remove_dir(tmp_dir);
    }
    println!(
        "[DONE] Built {} ({:.2} MB, {} docs) & {} ({:.2} MB, {} docs) in {:.1}s",
        train_path.display(),
        train_bytes as f64 / 1e6,
        train_docs.len(),
        val_path.display(),
        val_bytes as f64 / 1e6,
        val_docs.len(),
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}

fn build_chinchilla_11g_mix(
    out_dir: &Path,
    tmp_dir: &Path,
    target_bytes: u64,
) -> Result<(), String> {
    const SEED: u64 = 20261220;
    let t_start = Instant::now();
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {}", out_dir.display(), e))?;
    let _ = fs::remove_dir_all(tmp_dir);
    let shard_dir = tmp_dir.join("shards");
    let bucket_dir = tmp_dir.join("buckets");
    fs::create_dir_all(&shard_dir).map_err(|e| format!("mkdir {}: {}", shard_dir.display(), e))?;

    let val_hd = out_dir.join("galois02_high_density_mix_val.utf8");
    let val_ja = out_dir.join("fineweb2_ja_val.utf8");
    let val_code = PathBuf::from("/tmp/spin_rope_unified/code_val.utf8");
    let val_hashes = index_utf8_val_hashes(&[val_hd.clone(), val_ja.clone(), val_code.clone()]);
    let n_val_hashes = val_hashes.len();
    println!(
        "[init] Indexed {} validation decontamination hashes",
        n_val_hashes
    );

    let domains = [
        "ja_web_edu",
        "ja_qa_encyclopedia",
        "code_rewritten_systems",
        "math_and_textbooks",
    ];
    let mut col = StreamingBucketShuffler::new(val_hashes, &bucket_dir, &domains, SEED, 128)
        .map_err(|e| format!("init buckets: {}", e))?;

    let cap_wiki_qa = (target_bytes as f64 * 0.185) as u64;
    let cap_code = (target_bytes as f64 * 0.170) as u64;
    let cap_math = (target_bytes as f64 * 0.120) as u64;

    // Step 1: Seed from local high-density mix if present
    let existing_mix = out_dir.join("galois02_high_density_mix_train.utf8");
    if existing_mix.is_file() {
        println!(
            "[step 1/6] Seeding already-cleaned docs from {}...",
            existing_mix.display()
        );
        let _ = for_each_utf8_doc(&existing_mix, |d| {
            if d.chars().count() >= 80 {
                let dom = classify_seed_doc(d);
                col.try_accept(d, dom, &format!("seed_hd_mix_{}", dom));
            }
            true
        });
    }

    // Step 2: Wikipedia-JA
    println!(
        "[step 2/6] Expanding ja_qa_encyclopedia -> {:.0} MB from Wikipedia-JA...",
        cap_wiki_qa as f64 / 1e6
    );
    let wiki_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/izumi-lab/wikipedia-ja-20230720/parquet/default/train",
    )?;
    for chunk_start in (0..wiki_urls.len()).step_by(4) {
        if col.domain_bytes("ja_qa_encyclopedia") >= cap_wiki_qa {
            break;
        }
        let end = (chunk_start + 4).min(wiki_urls.len());
        let jobs: Vec<_> = (chunk_start..end)
            .map(|i| {
                (
                    wiki_urls[i].clone(),
                    shard_dir.join(format!("wiki_ja_{}.parquet", i)),
                )
            })
            .collect();
        let paths = download_many(&jobs, 4, 1_000_000)?;
        for p in paths {
            if col.domain_bytes("ja_qa_encyclopedia") < cap_wiki_qa {
                for_each_parquet_row(&p, &["title", "text"], |row| {
                    let title = html_unescape(row_str(row, "title").unwrap_or("").trim());
                    let body = html_unescape(row_str(row, "text").unwrap_or("").trim());
                    if body.chars().count() >= 280
                        && !char_prefix(&body, 140).contains("曖昧さ回避")
                        && !has_repeat_char(&body, 29)
                    {
                        let doc = if title.is_empty() {
                            body
                        } else {
                            format!("# {}\n\n{}", title, body)
                        };
                        col.try_accept(&doc, "ja_qa_encyclopedia", "wikipedia_ja_20230720");
                    }
                    col.domain_bytes("ja_qa_encyclopedia") < cap_wiki_qa
                })?;
            }
            let _ = fs::remove_file(&p);
        }
    }

    // Step 3: Swallow-Code-v2
    println!(
        "[step 3/6] Expanding code_rewritten_systems -> {:.0} MB from Swallow-Code-v2...",
        cap_code as f64 / 1e6
    );
    let scode_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/tokyotech-llm/swallow-code-v2/parquet/stage4-llm-rewrite/train",
    )?;
    for chunk_start in (0..scode_urls.len()).step_by(4) {
        if col.domain_bytes("code_rewritten_systems") >= cap_code {
            break;
        }
        let end = (chunk_start + 4).min(scode_urls.len());
        let jobs: Vec<_> = (chunk_start..end)
            .map(|i| {
                (
                    scode_urls[i].clone(),
                    shard_dir.join(format!("scode_{}.parquet", i)),
                )
            })
            .collect();
        let paths = download_many(&jobs, 4, 1_000_000)?;
        for p in paths {
            if col.domain_bytes("code_rewritten_systems") < cap_code {
                for_each_parquet_row(&p, &["text", "score"], |row| {
                    let txt = row_str(row, "text").unwrap_or("").trim();
                    let sc = row_f64(row, "score");
                    let nc = txt.chars().count();
                    if (140..=56_000).contains(&nc)
                        && !sc.is_some_and(|v| v < 2.0)
                        && txt.lines().map(|l| l.chars().count()).max().unwrap_or(0) <= 1000
                    {
                        col.try_accept(
                            txt,
                            "code_rewritten_systems",
                            "swallow_code_v2_stage4_rewrite",
                        );
                    }
                    col.domain_bytes("code_rewritten_systems") < cap_code
                })?;
            }
            let _ = fs::remove_file(&p);
        }
    }

    // Step 4: Swallow-Math-v2 + Cosmopedia-v2
    println!(
        "[step 4/6] Expanding math_and_textbooks -> {:.0} MB...",
        cap_math as f64 / 1e6
    );
    let mtb_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/tokyotech-llm/swallow-math-v2/parquet/swallow-math-v2-textbook/train",
    )?;
    let mqa_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/tokyotech-llm/swallow-math-v2/parquet/swallow-math-v2-qa/train",
    )?;
    let cap_after_mtb = cap_math
        .saturating_sub(450_000_000)
        .min((cap_math as f64 * 0.62) as u64);
    let cap_after_mqa = cap_math.saturating_sub(220_000_000);

    for (idx, u) in mtb_urls.iter().take(6).enumerate() {
        if col.domain_bytes("math_and_textbooks") >= cap_after_mtb {
            break;
        }
        let p = download_file(
            u,
            &shard_dir.join(format!("smath_tb_{}.parquet", idx)),
            1_000_000,
            None,
        )?;
        for_each_parquet_row(&p, &["text"], |row| {
            let txt = row_str(row, "text").unwrap_or("").trim();
            if txt.chars().count() >= 160 && !has_repeat_char(txt, 29) {
                col.try_accept(txt, "math_and_textbooks", "swallow_math_v2_textbook");
            }
            col.domain_bytes("math_and_textbooks") < cap_after_mtb
        })?;
        let _ = fs::remove_file(&p);
    }
    for (idx, u) in mqa_urls.iter().take(5).enumerate() {
        if col.domain_bytes("math_and_textbooks") >= cap_after_mqa {
            break;
        }
        let p = download_file(
            u,
            &shard_dir.join(format!("smath_qa_{}.parquet", idx)),
            1_000_000,
            None,
        )?;
        for_each_parquet_row(&p, &["text"], |row| {
            let txt = row_str(row, "text").unwrap_or("").trim();
            if txt.chars().count() >= 140 && !has_repeat_char(txt, 29) {
                col.try_accept(txt, "math_and_textbooks", "swallow_math_v2_qa");
            }
            col.domain_bytes("math_and_textbooks") < cap_after_mqa
        })?;
        let _ = fs::remove_file(&p);
    }
    let cosmo_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/HuggingFaceTB/smollm-corpus/parquet/cosmopedia-v2/train",
    )?;
    for idx in [1usize, 2usize] {
        if col.domain_bytes("math_and_textbooks") >= cap_math || idx >= cosmo_urls.len() {
            break;
        }
        for_each_remote_parquet_row(&cosmo_urls[idx], &["text"], |row| {
            let txt = row_str(row, "text").unwrap_or("").trim();
            if txt.chars().count() >= 200 && !has_repeat_char(txt, 29) {
                col.try_accept(txt, "math_and_textbooks", "smollm_cosmopedia_v2");
            }
            col.domain_bytes("math_and_textbooks") < cap_math
        })?;
    }

    // Step 5: FineWeb-2 Edu JA until target_bytes
    println!(
        "[step 5/6] Expanding ja_web_edu until total >= {:.2} GB...",
        target_bytes as f64 / 1e9
    );
    let fw2_urls = list_parquet_urls(
        "https://huggingface.co/api/datasets/hotchpotch/fineweb-2-edu-japanese/parquet/default/train",
    )?;
    for chunk_start in (3..fw2_urls.len()).step_by(4) {
        if col.total_bytes >= target_bytes {
            break;
        }
        let end = (chunk_start + 4).min(fw2_urls.len());
        let jobs: Vec<_> = (chunk_start..end)
            .map(|i| {
                (
                    fw2_urls[i].clone(),
                    shard_dir.join(format!("fw2_edu_ja_{:04}.parquet", i)),
                )
            })
            .collect();
        let paths = download_many(&jobs, 4, 1_000_000)?;
        for p in paths {
            if col.total_bytes < target_bytes {
                for_each_parquet_row(&p, &["text", "score"], |row| {
                    let txt = row_str(row, "text").unwrap_or("").trim();
                    let sc = row_f64(row, "score");
                    if !sc.is_some_and(|v| v < 2.0) && is_clean_ja_prose(txt) {
                        col.try_accept(txt, "ja_web_edu", "fineweb2_edu_ja");
                    }
                    col.total_bytes < target_bytes
                })?;
            }
            let _ = fs::remove_file(&p);
        }
        println!(
            "    [progress] total={:.3} GB ({:.1} MiB, {} docs)",
            col.total_bytes as f64 / 1e9,
            col.total_bytes as f64 / 1_048_576.0,
            col.total_docs
        );
    }

    // Step 6: Shuffle 128 buckets -> verified UTF-8 + manifest
    let train_path = out_dir.join("galois02_chinchilla_11g_train.utf8");
    let val_link = out_dir.join("galois02_chinchilla_11g_val.utf8");
    let manifest_path = out_dir.join("galois02_chinchilla_11g_manifest.json");
    let val_blocked = col.val_blocked;
    let dup_skipped = col.dup_skipped;
    let domain_stats = col.domain_stats.clone();

    println!(
        "[step 6/6] Shuffling 128 on-disk buckets into {}...",
        train_path.display()
    );
    let (written_bytes, written_docs, train_sha) = col
        .finalize_shuffled_utf8(&train_path, SEED ^ 0x5A5A_5A5A)
        .map_err(|e| format!("finalize {}: {}", train_path.display(), e))?;

    if val_hd.is_file() {
        let _ = fs::remove_file(&val_link);
        #[cfg(unix)]
        let _ = std::os::unix::fs::symlink("galois02_high_density_mix_val.utf8", &val_link);
    }
    let (val_bytes, val_sha) = if val_hd.is_file() {
        compute_file_sha256_hex(&val_hd).unwrap_or((0, String::new()))
    } else {
        (0, String::new())
    };

    let mut dom_json = serde_json::Map::new();
    for (dom, st) in domain_stats {
        dom_json.insert(
            dom,
            json!({
                "train_docs": st.train_docs,
                "train_bytes": st.train_bytes,
                "train_mb": ((st.train_bytes as f64 / 1e4).round()) / 100.0,
                "train_mib": ((st.train_bytes as f64 * 100.0 / 1_048_576.0).round()) / 100.0,
                "train_share_pct": ((10000.0 * st.train_bytes as f64 / (written_bytes.max(1) as f64)).round()) / 100.0,
            }),
        );
    }

    let manifest = json!({
        "name": "galois02_chinchilla_11g_mix",
        "created_at_unix": now_unix(),
        "seed": SEED,
        "train_file": train_path.display().to_string(),
        "train_bytes": written_bytes,
        "train_mib": ((written_bytes as f64 * 100.0 / 1_048_576.0).round()) / 100.0,
        "train_gib": ((written_bytes as f64 * 1000.0 / 1_073_741_824.0).round()) / 1000.0,
        "train_docs": written_docs,
        "train_sha256": train_sha,
        "val_file": val_link.display().to_string(),
        "val_bytes": val_bytes,
        "val_sha256": val_sha,
        "closed_llm_synthetic_data_pct": 0.0,
        "decontamination": {
            "indexed_val_hashes": n_val_hashes,
            "val_leaks_blocked": val_blocked,
            "duplicates_removed": dup_skipped,
        },
        "domains": dom_json,
    });
    fs::write(
        &manifest_path,
        serde_json::to_string_pretty(&manifest).unwrap() + "\n",
    )
    .map_err(|e| format!("write manifest: {}", e))?;

    let _ = fs::remove_dir_all(tmp_dir);
    println!(
        "[DONE] Built {}: {:.3} GiB ({} docs, val_blocked={}, dup_skipped={}) in {:.1}s",
        train_path.display(),
        written_bytes as f64 / 1_073_741_824.0,
        written_docs,
        val_blocked,
        dup_skipped,
        t_start.elapsed().as_secs_f64()
    );
    Ok(())
}

pub fn run_g02_mix_cli(args: &[String]) -> Result<(), String> {
    let mut preset = "high-density".to_string();
    let mut out_dir = PathBuf::from("data/flagship");
    let mut tmp_dir: Option<PathBuf> = None;
    let mut scale = 1.0f64;
    let mut target_bytes = 11_880_000_000u64;
    let mut keep_shards = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--preset" if i + 1 < args.len() => {
                preset = args[i + 1].clone();
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--tmp-dir" if i + 1 < args.len() => {
                tmp_dir = Some(PathBuf::from(&args[i + 1]));
                i += 2;
            }
            "--scale" if i + 1 < args.len() => {
                scale = args[i + 1].parse().unwrap_or(1.0);
                i += 2;
            }
            "--target-bytes" if i + 1 < args.len() => {
                target_bytes = args[i + 1].parse().unwrap_or(11_880_000_000);
                i += 2;
            }
            "--keep-shards" => {
                keep_shards = true;
                i += 1;
            }
            _ => i += 1,
        }
    }

    match preset.as_str() {
        "high-density" | "hd" => {
            let td = tmp_dir.unwrap_or_else(|| PathBuf::from("/tmp/g02_high_density_shards"));
            build_high_density_mix(&out_dir, &td, scale, keep_shards)
        }
        "chinchilla-11g" | "11g" => {
            let td = tmp_dir.unwrap_or_else(|| PathBuf::from("/tmp/g02_chinchilla_11g_work"));
            build_chinchilla_11g_mix(&out_dir, &td, target_bytes)
        }
        other => Err(format!(
            "unknown --preset `{}` (expected `high-density` or `chinchilla-11g`)",
            other
        )),
    }
}
