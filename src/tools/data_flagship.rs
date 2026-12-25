//! Multilingual (EN + JA + Rust/CUDA) Pretraining & Stage-2 Chat SFT corpus builder.
//!
//! Replaces `scripts/prepare_flagship_data.py` (`galois data flagship`).

use std::collections::HashSet;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, BufWriter, Write};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::shared::sha256::SplitMix64;

use super::dedup_code::build_dedup_code_corpus;
use super::net::download_file;
use super::text::char_prefix;

fn is_clean_curated_turn(
    p: &str,
    r: &str,
    max_total_bytes: usize,
    max_prompt_bytes: usize,
) -> bool {
    if p.chars().count() < 6 || r.chars().count() < 16 {
        return false;
    }
    const BAD_MARKERS: &[&str] = &[
        "翻訳",
        "Translate the following",
        "As an AI language model",
        "OpenAI",
        "ChatGPT",
    ];
    if BAD_MARKERS.iter().any(|bm| r.contains(bm)) {
        return false;
    }
    let pb = p.len();
    let rb = r.len();
    pb + rb <= max_total_bytes && pb <= max_prompt_bytes && rb >= 24
}

fn write_sft_bin(path: &Path, pairs: &[(String, String)]) -> Result<(usize, usize), String> {
    let tmp = PathBuf::from(format!("{}.tmp.{}", path.display(), std::process::id()));
    let mut written = 0usize;
    let mut tot_b = 0usize;
    {
        let f = File::create(&tmp).map_err(|e| format!("create {}: {}", tmp.display(), e))?;
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, f);
        for (p, r) in pairs {
            if p.is_empty() || r.is_empty() {
                continue;
            }
            let pb = p.as_bytes();
            let rb = r.as_bytes();
            w.write_all(&(pb.len() as u32).to_le_bytes())
                .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
            w.write_all(&(rb.len() as u32).to_le_bytes())
                .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
            w.write_all(pb)
                .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
            w.write_all(rb)
                .map_err(|e| format!("write {}: {}", tmp.display(), e))?;
            written += 1;
            tot_b += pb.len() + rb.len();
        }
        w.flush()
            .map_err(|e| format!("flush {}: {}", tmp.display(), e))?;
    }
    fs::rename(&tmp, path).map_err(|e| format!("rename {}: {}", path.display(), e))?;
    Ok((written, tot_b))
}

fn val_str<'a>(v: &'a Value, keys: &[&str]) -> &'a str {
    for &k in keys {
        if let Some(s) = v.get(k).and_then(Value::as_str) {
            let t = s.trim();
            if !t.is_empty() {
                return t;
            }
        }
    }
    ""
}

fn extract_oasst_pairs(path: &Path) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let Ok(f) = File::open(path) else {
        return pairs;
    };
    for line in BufReader::new(f).lines().map_while(Result::ok) {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(obj) = serde_json::from_str::<Value>(trimmed) else {
            continue;
        };
        if let Some(conv) = obj
            .get("conversations")
            .or_else(|| obj.get("messages"))
            .and_then(Value::as_array)
        {
            for win in conv.windows(2) {
                let r0 = val_str(&win[0], &["from", "role"]);
                let r1 = val_str(&win[1], &["from", "role"]);
                let t0 = val_str(&win[0], &["value", "content"]);
                let t1 = val_str(&win[1], &["value", "content"]);
                if matches!(r0, "human" | "user" | "prompter")
                    && matches!(r1, "gpt" | "assistant")
                    && !t0.is_empty()
                    && !t1.is_empty()
                {
                    pairs.push((t0.to_string(), t1.to_string()));
                }
            }
        } else if obj.get("instruction").is_some() && obj.get("output").is_some() {
            let ins = val_str(&obj, &["instruction"]);
            let inp = val_str(&obj, &["input"]);
            let out = val_str(&obj, &["output"]);
            let p = if inp.is_empty() {
                ins.to_string()
            } else {
                format!("{}\n{}", ins, inp)
            };
            if !p.is_empty() && !out.is_empty() {
                pairs.push((p, out.to_string()));
            }
        } else if obj.get("prompt").is_some() && obj.get("response").is_some() {
            let p = val_str(&obj, &["prompt"]);
            let r = val_str(&obj, &["response"]);
            if !p.is_empty() && !r.is_empty() {
                pairs.push((p.to_string(), r.to_string()));
            }
        }
    }
    pairs
}

pub fn run_flagship_builder(args: &[String]) -> Result<(), String> {
    let mut out_dir = PathBuf::from("data/flagship");
    let mut curate_only = false;
    let mut full_sft_only = false;
    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "--out-dir" if i + 1 < args.len() => {
                out_dir = PathBuf::from(&args[i + 1]);
                i += 2;
            }
            "--curate-only" => {
                curate_only = true;
                i += 1;
            }
            "--full-sft-only" => {
                full_sft_only = true;
                i += 1;
            }
            _ => i += 1,
        }
    }
    let skip_pretrain = curate_only || full_sft_only;
    let raw_dir = out_dir.join("raw");
    fs::create_dir_all(&raw_dir).map_err(|e| format!("mkdir {}: {}", raw_dir.display(), e))?;
    let mut rng = SplitMix64::new(20261213);

    let sources: &[(&str, &str, Option<u64>)] = &[
        (
            "https://huggingface.co/datasets/kunishou/ApolloCorpus-ja/resolve/main/apollocorpus_ja_20240313.jsonl",
            "apollo_ja.jsonl",
            Some(180 * 1024 * 1024),
        ),
        (
            "https://huggingface.co/datasets/kunishou/cnn-dailymail-27k-ja/resolve/main/cnn_dailymail_27k_ja.json",
            "cnn_ja.json",
            None,
        ),
        (
            "https://huggingface.co/datasets/kunishou/databricks-dolly-15k-ja/resolve/main/databricks-dolly-15k-ja.json",
            "dolly_ja.json",
            None,
        ),
        (
            "https://huggingface.co/datasets/kunishou/amenokaku-code-instruct/resolve/main/amenokaku_code_instruct.json",
            "amenokaku_code_ja.json",
            None,
        ),
        (
            "https://huggingface.co/datasets/llm-jp/oasst2-33k-ja/resolve/main/oasst2-33k-ja.jsonl",
            "oasst2_ja.jsonl",
            None,
        ),
        (
            "https://huggingface.co/datasets/llm-jp/oasst2-33k-en/resolve/main/oasst2-33k-en.jsonl",
            "oasst2_en.jsonl",
            None,
        ),
        (
            "https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k/resolve/main/code_alpaca_20k.json",
            "code_alpaca_20k.json",
            None,
        ),
    ];

    for &(url, fname, cap) in sources {
        let dst = raw_dir.join(fname);
        if let Err(e) = download_file(url, &dst, 4096, cap) {
            eprintln!("  [warn] failed {}: {}", url, e);
        }
    }

    let mut ja_docs: Vec<String> = Vec::new();
    let mut sft_pairs: Vec<(String, String)> = Vec::new();
    let mut curated_ja: Vec<(String, String)> = Vec::new();
    let mut curated_code: Vec<(String, String)> = Vec::new();
    let mut curated_en: Vec<(String, String)> = Vec::new();
    let mut full_ja: Vec<(String, String)> = Vec::new();
    let mut full_code: Vec<(String, String)> = Vec::new();
    let mut full_en: Vec<(String, String)> = Vec::new();

    let apollo_p = raw_dir.join("apollo_ja.jsonl");
    if !curate_only && apollo_p.is_file() {
        if let Ok(f) = File::open(&apollo_p) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                let Ok(o) = serde_json::from_str::<Value>(line.trim()) else {
                    continue;
                };
                let txt = val_str(&o, &["response_ja", "text", "content", "response"]);
                if txt.chars().count() >= 60 && !skip_pretrain {
                    ja_docs.push(txt.to_string());
                }
                let p_ja = val_str(&o, &["prompt_ja"]);
                let r_ja = val_str(&o, &["response_ja"]);
                if !p_ja.is_empty() && !r_ja.is_empty() {
                    sft_pairs.push((p_ja.to_string(), r_ja.to_string()));
                    if is_clean_curated_turn(p_ja, r_ja, 1600, 470) {
                        full_ja.push((p_ja.to_string(), r_ja.to_string()));
                    }
                } else {
                    let p = val_str(&o, &["prompt"]);
                    let r = val_str(&o, &["response"]);
                    if !p.is_empty() && !r.is_empty() {
                        sft_pairs.push((p.to_string(), r.to_string()));
                    }
                }
            }
        }
    }

    let cnn_p = raw_dir.join("cnn_ja.json");
    if !curate_only && cnn_p.is_file() {
        if let Ok(raw) = fs::read_to_string(&cnn_p) {
            if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw) {
                for o in items {
                    let art = val_str(&o, &["input", "article_ja", "article", "text"]);
                    let hl = val_str(&o, &["output", "highlights_ja", "highlights", "summary"]);
                    let ins = {
                        let s = val_str(&o, &["instruction"]);
                        if s.is_empty() {
                            "次の記事を簡潔に要約してください。"
                        } else {
                            s
                        }
                    };
                    let art_c = art.chars().count();
                    if art_c >= 80 && !skip_pretrain {
                        ja_docs.push(art.to_string());
                    }
                    if art_c >= 80 && hl.chars().count() >= 24 && art_c <= 2400 {
                        let pr = format!("{}\n\n{}", ins, art);
                        sft_pairs.push((pr.clone(), hl.to_string()));
                        if is_clean_curated_turn(&pr, hl, 1600, 470) {
                            full_ja.push((pr, hl.to_string()));
                        }
                    }
                }
            }
        }
    }

    let dolly_p = raw_dir.join("dolly_ja.json");
    if dolly_p.is_file() {
        if let Ok(raw) = fs::read_to_string(&dolly_p) {
            if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw) {
                for o in items {
                    let ins = val_str(&o, &["instruction"]);
                    let inp = val_str(&o, &["input", "context"]);
                    let out = val_str(&o, &["output", "response"]);
                    if inp.chars().count() >= 80 && !skip_pretrain {
                        ja_docs.push(inp.to_string());
                    }
                    if !ins.is_empty() && !out.is_empty() {
                        let p = if inp.is_empty() {
                            ins.to_string()
                        } else {
                            format!("{}\n\n{}", ins, inp)
                        };
                        if p.chars().count() <= 2800 && out.chars().count() <= 2800 {
                            sft_pairs.push((p.clone(), out.to_string()));
                            if !skip_pretrain {
                                ja_docs.push(format!("質問: {}\n回答: {}", ins, out));
                            }
                        }
                        if is_clean_curated_turn(&p, out, 920, 420) {
                            curated_ja.push((p.clone(), out.to_string()));
                        }
                        if is_clean_curated_turn(&p, out, 1600, 470) {
                            full_ja.push((p, out.to_string()));
                        }
                    }
                }
            }
        }
    }

    let ameno_p = raw_dir.join("amenokaku_code_ja.json");
    if ameno_p.is_file() {
        if let Ok(raw) = fs::read_to_string(&ameno_p) {
            if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw) {
                for o in items {
                    let ins = val_str(&o, &["instruction", "prompt"]);
                    let inp = val_str(&o, &["input"]);
                    let out = val_str(&o, &["output", "response"]);
                    if !ins.is_empty() && !out.is_empty() {
                        let p = if inp.is_empty() {
                            ins.to_string()
                        } else {
                            format!("{}\n{}", ins, inp)
                        };
                        if p.chars().count() <= 3000 && out.chars().count() <= 3000 {
                            sft_pairs.push((p.clone(), out.to_string()));
                            if !skip_pretrain {
                                ja_docs.push(format!("{}\n{}", p, out));
                            }
                        }
                        if is_clean_curated_turn(&p, out, 920, 420) {
                            curated_code.push((p.clone(), out.to_string()));
                        }
                        if is_clean_curated_turn(&p, out, 1600, 470) {
                            full_code.push((p, out.to_string()));
                        }
                    }
                }
            }
        }
    }

    for (fname, is_ja) in [("oasst2_ja.jsonl", true), ("oasst2_en.jsonl", false)] {
        let op = raw_dir.join(fname);
        let ps = extract_oasst_pairs(&op);
        println!("  extracted {} SFT pairs from {}", ps.len(), op.display());
        for (p, r) in ps {
            if p.chars().count() <= 2800 && r.chars().count() <= 3000 {
                sft_pairs.push((p.clone(), r.clone()));
                if is_ja && !skip_pretrain {
                    ja_docs.push(format!("{}\n{}", p, r));
                }
            }
            if is_clean_curated_turn(&p, &r, 920, 420) {
                if is_ja {
                    curated_ja.push((p.clone(), r.clone()));
                } else {
                    curated_en.push((p.clone(), r.clone()));
                }
            }
            if is_clean_curated_turn(&p, &r, 1600, 470) {
                if is_ja {
                    full_ja.push((p, r));
                } else {
                    full_en.push((p, r));
                }
            }
        }
    }

    let calp_p = raw_dir.join("code_alpaca_20k.json");
    if calp_p.is_file() {
        if let Ok(raw) = fs::read_to_string(&calp_p) {
            if let Ok(Value::Array(items)) = serde_json::from_str::<Value>(&raw) {
                const CODE_KWS: &[&str] = &[
                    "Rust", "fn ", "struct ", "impl ", "CUDA", "C++", "void ", "int ", "def ",
                    "return ",
                ];
                for o in items {
                    let ins = val_str(&o, &["instruction"]);
                    let inp = val_str(&o, &["input"]);
                    let out = val_str(&o, &["output"]);
                    if !ins.is_empty() && !out.is_empty() {
                        let p = if inp.is_empty() {
                            ins.to_string()
                        } else {
                            format!("{}\n{}", ins, inp)
                        };
                        if p.chars().count() <= 2800 && out.chars().count() <= 2800 {
                            sft_pairs.push((p.clone(), out.to_string()));
                        }
                        if is_clean_curated_turn(&p, out, 920, 420)
                            && CODE_KWS.iter().any(|k| p.contains(k) || out.contains(k))
                        {
                            curated_code.push((p.clone(), out.to_string()));
                        }
                        if is_clean_curated_turn(&p, out, 1600, 470) {
                            full_code.push((p, out.to_string()));
                        }
                    }
                }
            }
        }
    }

    if !skip_pretrain {
        rng.shuffle(&mut ja_docs);
        let n_val_ja = (ja_docs.len() / 40).max(1).min(ja_docs.len());
        let ja_val_txt = ja_docs[..n_val_ja].join("\n\n");
        let ja_tr_txt = ja_docs[n_val_ja..].join("\n\n");
        fs::write(out_dir.join("ja_val.utf8"), ja_val_txt.as_bytes())
            .map_err(|e| format!("write ja_val.utf8: {}", e))?;
        fs::write(out_dir.join("ja_train.utf8"), ja_tr_txt.as_bytes())
            .map_err(|e| format!("write ja_train.utf8: {}", e))?;
        println!(
            "  [JA Corpus] train={:.2} MB | val={:.2} MB ({} docs)",
            ja_tr_txt.len() as f64 / 1e6,
            ja_val_txt.len() as f64 / 1e6,
            ja_docs.len()
        );
        build_dedup_code_corpus(&out_dir, None)?;
    }

    let mut identity_pairs: Vec<(String, String)> = Vec::new();
    let custom_id_path = out_dir.join("custom_identity.jsonl");
    if custom_id_path.is_file() {
        if let Ok(f) = File::open(&custom_id_path) {
            for line in BufReader::new(f).lines().map_while(Result::ok) {
                if let Ok(o) = serde_json::from_str::<Value>(line.trim()) {
                    let p = val_str(&o, &["prompt"]);
                    let r = val_str(&o, &["response"]);
                    if !p.is_empty() && !r.is_empty() {
                        identity_pairs.push((p.to_string(), r.to_string()));
                    }
                }
            }
        }
    }

    if !skip_pretrain {
        for _ in 0..25 {
            sft_pairs.extend(identity_pairs.iter().cloned());
        }
        rng.shuffle(&mut sft_pairs);
        let sft_out = out_dir.join("chat_sft_train.bin");
        let (w_full, b_full) = write_sft_bin(&sft_out, &sft_pairs)?;
        println!(
            "  [Chat SFT Raw Binary] {}: {} turns ({:.2} MB)",
            sft_out.display(),
            w_full,
            b_full as f64 / 1e6
        );
    }

    if !curate_only {
        let mut rng_f = SplitMix64::new(20261215);
        rng_f.shuffle(&mut full_ja);
        rng_f.shuffle(&mut full_code);
        rng_f.shuffle(&mut full_en);
        let cap_en = full_en
            .len()
            .min(((full_ja.len() + full_code.len()) / 3).max(12_000));
        let mut seen: HashSet<(String, String)> = HashSet::new();
        let mut dedup_full = Vec::new();
        for (p, r) in full_ja
            .iter()
            .chain(full_code.iter())
            .chain(full_en.iter().take(cap_en))
            .chain(
                identity_pairs
                    .iter()
                    .cycle()
                    .take(identity_pairs.len() * 20),
            )
        {
            let key = (
                char_prefix(p, 160).to_string(),
                char_prefix(r, 160).to_string(),
            );
            if seen.insert(key) {
                dedup_full.push((p.clone(), r.clone()));
            }
        }
        rng_f.shuffle(&mut dedup_full);
        let full_out = out_dir.join("chat_sft_full.bin");
        let (wf, bf) = write_sft_bin(&full_out, &dedup_full)?;
        println!(
            "  [Chat SFT Full Clean Binary] {}: {} turns ({:.2} MB) [JA={}, Code={}, EN={}/{}]",
            full_out.display(),
            wf,
            bf as f64 / 1e6,
            full_ja.len(),
            full_code.len(),
            cap_en,
            full_en.len()
        );
    }

    let mut rng_c = SplitMix64::new(20261214);
    rng_c.shuffle(&mut curated_ja);
    rng_c.shuffle(&mut curated_code);
    rng_c.shuffle(&mut curated_en);
    let sel_ja = &curated_ja[..curated_ja.len().min(6000)];
    let sel_code = &curated_code[..curated_code.len().min(3000)];
    let sel_en = &curated_en[..curated_en.len().min(3000)];
    let mut curated_all: Vec<(String, String)> = Vec::new();
    curated_all.extend_from_slice(sel_ja);
    curated_all.extend_from_slice(sel_code);
    curated_all.extend_from_slice(sel_en);
    for _ in 0..12 {
        curated_all.extend(identity_pairs.iter().cloned());
    }
    rng_c.shuffle(&mut curated_all);
    let cur_out = out_dir.join("chat_sft_curated.bin");
    let (wc, bc) = write_sft_bin(&cur_out, &curated_all)?;
    println!(
        "  [Chat SFT Curated Binary] {}: {} turns ({:.2} MB) [JA={}, Code={}, EN={}, Identity={}]",
        cur_out.display(),
        wc,
        bc as f64 / 1e6,
        sel_ja.len(),
        sel_code.len(),
        sel_en.len(),
        identity_pairs.len() * 12
    );
    Ok(())
}
