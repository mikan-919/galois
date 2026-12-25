//! Unified Galois-02 Japanese Stage-2 SFT & Stage-3 DPO JSONL builder (`--mode magpie | chat`).
//!
//! Replaces both `scripts/build_g02_magpie_clean.py` and `scripts/build_g02_chat_sft_dpo.py`.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde_json::{json, Value};

use crate::shared::sha256::{norm_hash64, SplitMix64};

use super::net::{download_file, extract_parquet_conv_turns, for_each_parquet_row};
use super::text::{
    char_prefix, collapse_whitespace, count_ja_chars, for_each_utf8_doc, has_repeat_char,
    has_simplified_zh,
};

const SEED: u64 = 20261219;

fn char_suffix(s: &str, max_chars: usize) -> &str {
    let n = s.chars().count();
    if n <= max_chars {
        return s;
    }
    let start_c = n - max_chars;
    let byte_off = s.char_indices().nth(start_c).map(|(i, _)| i).unwrap_or(0);
    &s[byte_off..]
}

fn make_loop_corrupted(a: &str, max_frag_chars: usize) -> String {
    let last_sent = a
        .rsplit(['。', '！', '？', '\n'])
        .find(|s| !s.trim().is_empty())
        .map(str::trim)
        .unwrap_or(a);
    let frag = char_suffix(last_sent, max_frag_chars);
    let chosen = if frag.chars().count() >= 4 {
        frag
    } else {
        char_suffix(a, max_frag_chars.min(10))
    };
    format!("{}{}{}{}", a, chosen, chosen, chosen)
}

fn save_jsonl(path: &Path, rows: &[Value]) -> Result<(), String> {
    if let Some(p) = path.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
    }
    let tmp = PathBuf::from(format!("{}.tmp.{}", path.display(), std::process::id()));
    {
        let mut w = BufWriter::new(
            File::create(&tmp).map_err(|e| format!("create {}: {}", tmp.display(), e))?,
        );
        for row in rows {
            serde_json::to_writer(&mut w, row).map_err(|e| format!("serialize json: {}", e))?;
            w.write_all(b"\n")
                .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
        }
        w.flush()
            .map_err(|e| format!("flush {}: {}", tmp.display(), e))?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {}", path.display(), e))?;
    let sz = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    println!(
        "[ok] {}: {} records ({:.2} MB)",
        path.display(),
        rows.len(),
        sz as f64 / 1e6
    );
    Ok(())
}

// =============================================================================
// Mode 1: Pure Native-Japanese Direct-Answering Magpie SFT & DPO
// =============================================================================

const BAD_Q_PREFIXES: &[&str] = &["その", "この", "あの", "それ", "これ", "あれ", "彼", "彼女"];
const BAD_Q: &[&str] = &[
    "以下の",
    "次の文章",
    "次のテキスト",
    "次のコード",
    "この文章",
    "その文章",
    "このテキスト",
    "このコード",
    "そのコード",
    "この問題",
    "その問題",
    "その文化",
    "このデータ",
    "そのデータ",
    "その作品",
    "この作品",
    "その技術",
    "この技術",
    "上記の",
    "下記の",
    "添付",
    "先ほど",
    "さっき",
    "翻訳",
    "英訳",
    "和訳",
    "英語で",
    "中国語で",
    "韓国語で",
    "フランス語で",
    "スペイン語で",
    "ドイツ語で",
    "日文",
    "英文",
    "というタイトル",
    "という映画",
    "という小説",
    "という曲",
    "ロールプレイ",
    "なりきって",
    "http://",
    "https://",
    "文字以内",
    "文字程度",
    "申し訳",
    "すみません",
    "あなた",
    "貴方",
    "質問があります",
    "相談があります",
    "AI",
    "チャットボット",
];
const BAD_A: &[&str] = &[
    "？",
    "?",
    "申し訳",
    "ご提供",
    "お見せ",
    "共有して",
    "見つけることができません",
    "確認することができません",
    "発表されていません",
    "回答できる日付",
    "リアルタイム",
    "インターネット",
    "AI",
    "人工知能",
    "言語モデル",
    "プログラムとして",
    "機械学習モデルを使用",
    "OpenAI",
    "ChatGPT",
    "ご提示",
    "具体的に質問",
    "詳しく教えて",
    "教えていただければ",
    "お聞かせください",
    "お聞きください",
    "何でもお答え",
    "お手伝いします",
    "表示されていない",
    "公式発表がない限り",
    "公式な統計データを参照",
    "情報サイトや",
    "公式ウェブサイトや",
    "http://",
    "https://",
    "```",
    "翻訳すると",
    "私は",
    "私の",
    "私自身",
    "快餐",
];
const POLITE_ENDINGS: &[&str] = &[
    "です。",
    "ます。",
    "しょう。",
    "せん。",
    "した。",
    "すね。",
    "すよ。",
];
const Q_ENDINGS: &[&str] = &[
    "ですか",
    "ますか",
    "でしょうか",
    "かな",
    "何ですか",
    "誰ですか",
    "どこですか",
    "いつですか",
    "なぜですか",
    "どうすれば",
    "教えてください",
    "説明してください",
    "挙げてください",
    "書いてください",
    "教えてください。",
    "説明してください。",
    "挙げてください。",
    "？",
    "?",
];

fn strip_lead_label(q: &str) -> &str {
    for prefix in ["質問", "問", "Q"] {
        if let Some(rest) = q.strip_prefix(prefix) {
            let trimmed = rest.trim_start();
            if let Some(after) = trimmed
                .strip_prefix('：')
                .or_else(|| trimmed.strip_prefix(':'))
            {
                return after.trim_start();
            }
        }
    }
    q
}

fn is_gold_direct_qa(q: &str, a: &str) -> bool {
    let qn = q.chars().count();
    let an = a.chars().count();
    if !(8..=96).contains(&qn) || !(32..=350).contains(&an) {
        return false;
    }
    if q.chars()
        .next()
        .is_some_and(|c| "0123456789-#*・「『（(".contains(c))
        || BAD_Q_PREFIXES.iter().any(|p| q.starts_with(p))
    {
        return false;
    }
    if has_repeat_char(a, 11) || has_simplified_zh(q) || has_simplified_zh(a) {
        return false;
    }
    if !Q_ENDINGS.iter().any(|e| q.ends_with(e)) {
        return false;
    }
    if BAD_Q.iter().any(|b| q.contains(b)) || BAD_A.iter().any(|b| a.contains(b)) {
        return false;
    }
    if !POLITE_ENDINGS.iter().any(|pe| a.ends_with(pe)) {
        return false;
    }
    if a.contains("（）") || a.contains("()") || a.contains("（ ）") {
        return false;
    }
    let ja_q = count_ja_chars(q) as f64;
    let ja_a = count_ja_chars(a) as f64;
    ja_q >= qn as f64 * 0.52 && ja_a >= an as f64 * 0.62
}

fn extract_topic_keywords(q: &str) -> Vec<String> {
    let mut kws = Vec::new();
    let chars: Vec<char> = q.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let is_kata = |c: char| ('\u{30A1}'..='\u{30FA}').contains(&c) || c == 'ー';
        let is_kanji = |c: char| ('\u{4E00}'..='\u{9FFF}').contains(&c);
        if is_kata(chars[i]) {
            let start = i;
            while i < chars.len() && is_kata(chars[i]) {
                i += 1;
            }
            if (3..=10).contains(&(i - start)) {
                kws.push(chars[start..i].iter().collect());
            }
        } else if is_kanji(chars[i]) {
            let start = i;
            while i < chars.len() && is_kanji(chars[i]) {
                i += 1;
            }
            if (2..=5).contains(&(i - start)) {
                kws.push(chars[start..i].iter().collect());
            }
        } else {
            i += 1;
        }
    }
    kws
}

fn build_magpie_clean(out_dir: &Path) -> Result<(), String> {
    let mut rng = SplitMix64::new(SEED);
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {}", out_dir.display(), e))?;
    let shard = download_file(
        "https://huggingface.co/api/datasets/llm-jp/magpie-sft-v1.0/parquet/default/train/0.parquet",
        Path::new("/tmp/magpie_ja_clean_0.parquet"),
        50_000_000,
        None,
    )?;

    let mut singles: Vec<(String, String, String, String)> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();
    for_each_parquet_row(&shard, &["conversations"], |row| {
        let conv = extract_parquet_conv_turns(row, "conversations");
        if conv.len() < 2 || conv[0].0 != "user" || conv[1].0 != "assistant" {
            return true;
        }
        let q1_raw = collapse_whitespace(&conv[0].1);
        let q1 = strip_lead_label(&q1_raw).to_string();
        let a1 = conv[1].1.trim().to_string();
        if is_gold_direct_qa(&q1, &a1) {
            let key = norm_hash64(&format!("{}\0{}", q1, a1));
            if seen.insert(key) {
                singles.push((
                    format!("<|user|>\n{}\n<|assistant|>\n", q1),
                    format!("{}<|end|>\n", a1),
                    q1,
                    a1,
                ));
            }
        }
        true
    })?;
    println!(
        "[scan] Found {} strictly direct-answering Magpie-JA Q&A pairs",
        singles.len()
    );
    rng.shuffle(&mut singles);

    let val_end = singles.len().min(220);
    let tr_end = singles.len().min(4520);
    let val_s = &singles[..val_end];
    let tr_s = &singles[val_end..tr_end];

    let stop_kw: HashSet<&str> = [
        "について",
        "教えて",
        "方法",
        "意味",
        "違い",
        "理由",
        "特徴",
        "日本",
        "世界",
        "人間",
        "生活",
    ]
    .into_iter()
    .collect();
    let mut by_topic: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    for (_, _, q, a) in tr_s {
        if q.chars().count() <= 72 && a.chars().count() <= 220 {
            let mut uniq = HashSet::new();
            for kw in extract_topic_keywords(q) {
                if !stop_kw.contains(kw.as_str()) && uniq.insert(kw.clone()) {
                    by_topic.entry(kw).or_default().push((q.clone(), a.clone()));
                }
            }
        }
    }

    let mut multis = Vec::new();
    for items in by_topic.values() {
        if (2..=20).contains(&items.len()) {
            let (ref q1, ref a1) = items[0];
            let (ref q2, ref a2) = items[1];
            if q1 != q2 {
                let p2 = format!(
                    "<|user|>\n{}\n<|assistant|>\n{}<|end|>\n<|user|>\n{}\n<|assistant|>\n",
                    q1, a1, q2
                );
                let r2 = format!("{}<|end|>\n", a2);
                if p2.len() + r2.len() <= 940 {
                    multis.push(json!({"prompt": p2, "response": r2}));
                }
            }
        }
        if multis.len() >= 500 {
            break;
        }
    }

    let val_rows: Vec<Value> = val_s
        .iter()
        .map(|(p, r, _, _)| json!({"prompt": p, "response": r}))
        .collect();
    let mut train_rows: Vec<Value> = tr_s
        .iter()
        .map(|(p, r, _, _)| json!({"prompt": p, "response": r}))
        .collect();
    train_rows.extend(multis);
    rng.shuffle(&mut train_rows);

    let mut dpo_all = Vec::new();
    let n_s = tr_s.len();
    if n_s > 1 {
        for idx in 0..n_s.min(2560) {
            let (ref p_i, ref r_i, _, ref a_i) = tr_s[idx];
            let other_idx = (idx + 41 + (idx % 67)) % n_s;
            let (_, ref r_j, ref q_j, ref a_j) = tr_s[other_idx];
            let mode = idx % 10;
            let rej = if mode < 4 {
                format!("{}<|end|>\n", make_loop_corrupted(a_i, 12))
            } else if mode < 8 {
                r_j.clone()
            } else {
                format!(
                    "{}\n<|user|>\n{}\n<|assistant|>\n{}<|end|>\n",
                    a_i,
                    q_j,
                    char_prefix(a_j, 60)
                )
            };
            if rej != *r_i {
                dpo_all.push(json!({"prompt": p_i, "chosen": r_i, "rejected": rej}));
            }
        }
    }
    rng.shuffle(&mut dpo_all);
    let dpo_val_n = dpo_all.len().min(128);

    save_jsonl(
        &out_dir.join("galois02_magpie_clean_sft_train.jsonl"),
        &train_rows,
    )?;
    save_jsonl(
        &out_dir.join("galois02_magpie_clean_sft_val.jsonl"),
        &val_rows,
    )?;
    save_jsonl(
        &out_dir.join("galois02_magpie_clean_dpo_train.jsonl"),
        &dpo_all[dpo_val_n..],
    )?;
    save_jsonl(
        &out_dir.join("galois02_magpie_clean_dpo_val.jsonl"),
        &dpo_all[..dpo_val_n],
    )?;
    Ok(())
}

// =============================================================================
// Mode 2: Local OASST2 + Dolly + HD-Mix Chat SFT & DPO
// =============================================================================

const CHAT_BAD_PATTERNS: &[&str] = &[
    "AI言語モデル",
    "AIアシスタントとして",
    "OpenAI",
    "ChatGPT",
    "Translate",
    "翻訳してください",
    "以下の文章を",
    "次の文章を",
    "ご提供いただいた",
    "申し訳ありませんが、私には",
    "http://",
    "https://",
];

fn is_clean_chat_pair(q: &str, a: &str, max_q_b: usize, max_a_b: usize) -> bool {
    if q.chars().count() < 5 || a.chars().count() < 16 || has_repeat_char(a, 15) {
        return false;
    }
    if CHAT_BAD_PATTERNS
        .iter()
        .any(|bp| q.contains(bp) || a.contains(bp))
    {
        return false;
    }
    if q.len() > max_q_b || a.len() > max_a_b || a.len() < 24 {
        return false;
    }
    count_ja_chars(a) >= (a.chars().count() / 6).max(8)
}

fn build_chat_sft_dpo(out_dir: &Path) -> Result<(), String> {
    let mut rng = SplitMix64::new(SEED);
    fs::create_dir_all(out_dir).map_err(|e| format!("mkdir {}: {}", out_dir.display(), e))?;

    let mut single_turns: Vec<(String, String, String)> = Vec::new();
    let mut multi_turns: Vec<(String, String)> = Vec::new();
    let mut seen: HashSet<u64> = HashSet::new();

    let mut add_single = |q: &str, a: &str| {
        let q = q.trim();
        let a = a.trim();
        if !is_clean_chat_pair(q, a, 280, 520) {
            return;
        }
        let h = norm_hash64(&format!("{}\0{}", q, a));
        if seen.insert(h) {
            single_turns.push((
                format!("<|user|>\n{}\n<|assistant|>\n", q),
                format!("{}<|end|>\n", a),
                q.to_string(),
            ));
        }
    };

    let oasst_p = Path::new("data/raw_01m/oasst2_ja.jsonl");
    if oasst_p.is_file() {
        if let Ok(f) = File::open(oasst_p) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                let Ok(obj) = serde_json::from_str::<Value>(line.trim()) else {
                    continue;
                };
                let Some(conv) = obj.get("conversations").and_then(Value::as_array) else {
                    continue;
                };
                let mut clean_pairs = Vec::new();
                let mut i = 0;
                while i + 1 < conv.len() {
                    let r0 = conv[i]
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let r1 = conv[i + 1]
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_ascii_lowercase();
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
                    if r0 == "user" && r1 == "assistant" {
                        add_single(q, a);
                        if is_clean_chat_pair(q, a, 200, 300) {
                            clean_pairs.push((q.to_string(), a.to_string()));
                        }
                    }
                }
                if clean_pairs.len() >= 2 {
                    let (ref q1, ref a1) = clean_pairs[0];
                    let (ref q2, ref a2) = clean_pairs[1];
                    let p2 = format!(
                        "<|user|>\n{}\n<|assistant|>\n{}<|end|>\n<|user|>\n{}\n<|assistant|>\n",
                        q1, a1, q2
                    );
                    let r2 = format!("{}<|end|>\n", a2);
                    if p2.len() + r2.len() <= 840 {
                        multi_turns.push((p2, r2));
                    }
                }
            }
        }
    }

    let dolly_p = Path::new("data/raw_01m/dolly_15k_ja.json");
    if dolly_p.is_file() {
        if let Ok(raw) = fs::read_to_string(dolly_p) {
            if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw) {
                for obj in items {
                    let cat = obj
                        .get("category")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    let inp = obj
                        .get("input")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let inst = obj
                        .get("instruction")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let out = obj
                        .get("output")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    if !inp.is_empty() && inp.len() > 180 {
                        continue;
                    }
                    let q = if inp.is_empty() {
                        inst.to_string()
                    } else {
                        format!("{}\n{}", inst, inp)
                    };
                    if matches!(
                        cat.as_str(),
                        "open_qa" | "general_qa" | "brainstorming" | "classification" | ""
                    ) || inp.is_empty()
                    {
                        add_single(&q, out);
                    }
                }
            }
        }
    }

    let mix_p = out_dir.join("galois02_high_density_mix_train.utf8");
    if mix_p.is_file() {
        let mut mag_added = 0usize;
        let mut wiki_added = 0usize;
        let mut pending_title: Option<String> = None;
        let _ = for_each_utf8_doc(&mix_p, |b| {
            if let Some(title) = pending_title.take() {
                let lead = b.lines().next().unwrap_or("").trim();
                if (2..=24).contains(&title.chars().count())
                    && char_prefix(lead, 60).contains('（')
                    && lead.contains('。')
                    && !title.chars().any(|c| "0123456789一覧曖昧".contains(c))
                {
                    let summary: String = lead
                        .split('。')
                        .filter(|s| !s.trim().is_empty())
                        .take(2)
                        .map(|s| format!("{}。", s))
                        .collect();
                    let sn = summary.chars().count();
                    if (35..=200).contains(&sn) {
                        let q_tmpl = if wiki_added % 2 == 0 {
                            format!("{}とは何ですか？", title)
                        } else {
                            format!("{}について簡潔に教えてください。", title)
                        };
                        add_single(&q_tmpl, &summary);
                        wiki_added += 1;
                    }
                }
                return mag_added < 3500 || wiki_added < 1500;
            }
            if mag_added < 3500 && b.starts_with("<|user|>\n") {
                if let Some((q_part, a_part)) =
                    b["<|user|>\n".len()..].split_once("\n<|assistant|>\n")
                {
                    add_single(q_part, a_part);
                    mag_added += 1;
                }
            } else if wiki_added < 1500 && b.starts_with("# ") && b.chars().count() <= 64 {
                pending_title = Some(b[2..].trim().to_string());
            }
            mag_added < 3500 || wiki_added < 1500
        });
    }

    rng.shuffle(&mut single_turns);
    rng.shuffle(&mut multi_turns);

    let vs_end = single_turns.len().min(200);
    let vm_end = multi_turns.len().min(56);
    let mut val_records: Vec<Value> = single_turns[..vs_end]
        .iter()
        .map(|(p, r, _)| json!({"prompt": p, "response": r}))
        .collect();
    val_records.extend(
        multi_turns[..vm_end]
            .iter()
            .map(|(p, r)| json!({"prompt": p, "response": r})),
    );

    let ts_end = single_turns.len().min(11_500);
    let tm_end = multi_turns.len().min(2_800);
    let train_singles = &single_turns[vs_end..ts_end];
    let mut train_records: Vec<Value> = train_singles
        .iter()
        .map(|(p, r, _)| json!({"prompt": p, "response": r}))
        .collect();
    train_records.extend(
        multi_turns[vm_end..tm_end]
            .iter()
            .map(|(p, r)| json!({"prompt": p, "response": r})),
    );
    rng.shuffle(&mut train_records);

    let mut dpo_all = Vec::new();
    let n_s = train_singles.len();
    if n_s > 1 {
        for idx in 0..n_s.min(3200) {
            let (ref p_i, ref r_i, _) = train_singles[idx];
            let a_i = r_i.strip_suffix("<|end|>\n").unwrap_or(r_i);
            let other_idx = (idx + 37 + (idx % 53)) % n_s;
            let (_, ref r_j, ref q_j) = train_singles[other_idx];
            let mode = idx % 10;
            let rej = if mode < 4 {
                format!("{}<|end|>\n", make_loop_corrupted(a_i, 14))
            } else if mode < 7 {
                r_j.clone()
            } else {
                format!(
                    "{}\n\n質問: {}\n\n回答:\n{}",
                    a_i,
                    char_prefix(q_j, 48),
                    char_prefix(r_j, 60)
                )
            };
            if rej != *r_i {
                dpo_all.push(json!({"prompt": p_i, "chosen": r_i, "rejected": rej}));
            }
        }
    }
    rng.shuffle(&mut dpo_all);
    let dpo_val_n = dpo_all.len().min(128);

    save_jsonl(
        &out_dir.join("galois02_chat_sft_train.jsonl"),
        &train_records,
    )?;
    save_jsonl(&out_dir.join("galois02_chat_sft_val.jsonl"), &val_records)?;
    save_jsonl(
        &out_dir.join("galois02_chat_dpo_train.jsonl"),
        &dpo_all[dpo_val_n..],
    )?;
    save_jsonl(
        &out_dir.join("galois02_chat_dpo_val.jsonl"),
        &dpo_all[..dpo_val_n],
    )?;
    Ok(())
}

pub fn run_g02_sft_dpo_cli(args: &[String]) -> Result<(), String> {
    let mut mode = "magpie".to_string();
    let mut out_dir = PathBuf::from("data/flagship");
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--mode" if i + 1 < args.len() => {
                mode = args[i + 1].clone();
                i += 2;
            }
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            _ => i += 1,
        }
    }
    match mode.as_str() {
        "magpie" | "magpie-clean" => build_magpie_clean(&out_dir),
        "chat" | "local" => build_chat_sft_dpo(&out_dir),
        other => Err(format!(
            "unknown --mode `{}` (expected `magpie` or `chat`)",
            other
        )),
    }
}
