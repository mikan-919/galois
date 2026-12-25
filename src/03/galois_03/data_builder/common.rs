//! Shared provenance, decontamination, SparseEngram hygiene, deterministic Anti-Prior reasoning
//! synthesis, and Rust-verified `mw256:` manifest writer for `Galois-03` (`--features tools`).
//!
//! Replaces `scripts/galois_03/common_g03.py`.

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};

use crate::shared::sha256::{compute_corpus_fingerprint, compute_file_sha256_hex, SplitMix64};
use crate::tools::text::{
    char_prefix, count_ja_chars, doc_fingerprints, has_repeat_char, normalize_fullwidth_ascii,
    SPAM_PATTERNS,
};

pub const G03_DATA_ROOT: &str = "data/galois_03";
pub const LOCK_INDEX_PATH: &str = "data/galois_03/eval_locks/LOCK_INDEX.json";

const PERMISSIVE_SPDX: &[&str] = &[
    "mit",
    "mit license",
    "apache-2.0",
    "apache 2.0",
    "apache license 2.0",
    "bsd-2-clause",
    "bsd 2-clause",
    "bsd-3-clause",
    "bsd 3-clause",
    "bsd 3-clause \"new\" or \"revised\" license",
    "isc",
    "isc license",
    "cc0-1.0",
    "unlicense",
    "the unlicense",
    "zlib",
    "0bsd",
    "bsl-1.0",
    "artistic-2.0",
];

const NAV_BOILERPLATE_SUBSTRS: &[&str] = &[
    "この文章は90日以上更新の無いサイトに表示されています",
    "ログイン ログアウト",
    "前のページ 次のページ",
    "トップページ >",
    "ホーム > ",
    "all rights reserved",
    "無断転載を禁じます",
    "無断複写・転載を禁じます",
    "クリックしてリンク先の商品を表示",
    "cookieの設定",
    "プライバシーポリシー 利用規約",
    "サイトマップ お問い合わせ",
];

pub const AI_META_BOILERPLATE: &[&str] = &[
    "AI言語モデル",
    "AIアシスタントとして",
    "人工知能として",
    "OpenAI",
    "ChatGPT",
    "Claude",
    "Gemini",
    "リアルタイムの情報を取得",
    "インターネットにアクセスできない",
];

pub fn is_permissive_spdx(lic: Option<&str>) -> bool {
    let Some(raw) = lic else {
        return false;
    };
    let norm: String = raw
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_ascii_lowercase();
    PERMISSIVE_SPDX.contains(&norm.as_str())
}

pub struct DecontamGuard {
    pub locked_files: Vec<String>,
    pub hashes: HashSet<u64>,
}

impl DecontamGuard {
    pub fn load(lock_index_path: &str) -> Result<Self, String> {
        let p = Path::new(lock_index_path);
        if !p.is_file() {
            return Err(format!(
                "missing {}; run `galois 03 artifacts init` first",
                lock_index_path
            ));
        }
        let raw = fs::read_to_string(p).map_err(|e| format!("read {}: {}", lock_index_path, e))?;
        let idx: Value =
            serde_json::from_str(&raw).map_err(|e| format!("parse {}: {}", lock_index_path, e))?;

        let mut locked_files = Vec::new();
        let mut hashes = HashSet::new();
        if let Some(locks) = idx.get("locks").and_then(Value::as_array) {
            for item in locks {
                let Some(fp) = item.get("file").and_then(Value::as_str) else {
                    continue;
                };
                if fp.starts_with("/tmp/") {
                    return Err(format!("ephemeral lock forbidden: {}", fp));
                }
                if !Path::new(fp).is_file() {
                    return Err(format!("locked eval file missing: {}", fp));
                }
                locked_files.push(fp.to_string());
                let content = fs::read_to_string(fp).unwrap_or_default();
                if fp.ends_with(".jsonl") {
                    for line in content.lines() {
                        if let Ok(obj) = serde_json::from_str::<Value>(line.trim()) {
                            for k in ["question", "prompt", "query", "text", "input"] {
                                if let Some(v) = obj.get(k).and_then(Value::as_str) {
                                    let trimmed = v.trim();
                                    if trimmed.chars().count() >= 20 {
                                        for h in doc_fingerprints(trimmed) {
                                            hashes.insert(h);
                                        }
                                    }
                                }
                            }
                        }
                    }
                } else {
                    for doc in content.split("\n\n") {
                        let d = doc.trim();
                        if d.chars().count() >= 32 {
                            for h in doc_fingerprints(d) {
                                hashes.insert(h);
                            }
                        }
                    }
                }
            }
        }
        Ok(Self {
            locked_files,
            hashes,
        })
    }

    pub fn is_leaked(&self, text: &str) -> bool {
        let fps = doc_fingerprints(text);
        self.hashes.contains(&fps[0])
            || self.hashes.contains(&fps[1])
            || self.hashes.contains(&fps[2])
    }
}

/// Strips web navigation boilerplate that poisons SparseEngram byte n-gram slots.
pub fn clean_ja_engram_prose(raw: &str, min_chars: usize) -> Option<String> {
    if raw.is_empty() || raw.contains('\0') || has_repeat_char(raw, 25) {
        return None;
    }
    let norm_nl = raw.replace("\r\n", "\n").replace('\r', "\n");
    let t = normalize_fullwidth_ascii(norm_nl.trim());
    if t.chars().count() < min_chars {
        return None;
    }
    let low = t.to_lowercase();
    if SPAM_PATTERNS.iter().any(|sp| low.contains(sp)) {
        return None;
    }

    let mut cleaned_lines: Vec<String> = Vec::new();
    let mut prev_ln: Option<String> = None;
    let mut url_lines = 0usize;
    let mut non_empty = 0usize;
    for ln in t.lines() {
        let s = ln.trim();
        if s.is_empty() {
            if cleaned_lines.last().is_some_and(|l| !l.is_empty()) {
                cleaned_lines.push(String::new());
            }
            continue;
        }
        let s_low = s.to_lowercase();
        if NAV_BOILERPLATE_SUBSTRS.iter().any(|nb| s_low.contains(nb)) {
            continue;
        }
        if prev_ln.as_deref() == Some(s) {
            continue;
        }
        prev_ln = Some(s.to_string());
        if s_low.contains("http://") || s_low.contains("https://") {
            url_lines += 1;
        }
        non_empty += 1;
        cleaned_lines.push(s.to_string());
    }

    if non_empty == 0 || (non_empty >= 5 && (url_lines as f64 / non_empty as f64) > 0.30) {
        return None;
    }
    let out = cleaned_lines.join("\n").trim().to_string();
    if out.chars().count() < min_chars {
        return None;
    }
    let head = char_prefix(&out, 600);
    let head_len = head.chars().count();
    if count_ja_chars(head) < (head_len / 9).max(12) {
        return None;
    }
    Some(out)
}

// =============================================================================
// 100% Deterministic Programmatic Anti-Prior Reasoning Synthesis (0% LLM)
// =============================================================================

const SPEC_ENTITIES: &[(&str, &str, &str, &str, &str)] = &[
    (
        "蒼星プロトコル",
        "S0_IDLE",
        "S1_SYNC",
        "S2_LOCK",
        "S3_COMMIT",
    ),
    (
        "琥珀スケジューラ",
        "P0_WAIT",
        "P1_READY",
        "P2_EXEC",
        "P3_DRAIN",
    ),
    (
        "白銀キャッシュ制御",
        "C0_COLD",
        "C1_WARM",
        "C2_PINNED",
        "C3_FLUSH",
    ),
    (
        "翠玉バス調停器",
        "B0_OPEN",
        "B1_CLAIM",
        "B2_BURST",
        "B3_PARK",
    ),
    (
        "黒曜レジスタ機構",
        "R0_INIT",
        "R1_ARMED",
        "R2_ACTIVE",
        "R3_SEAL",
    ),
];

const MODULE_SETS: &[[&str; 4]] = &[
    ["解析器A", "変換器B", "検証器C", "出力器D"],
    ["前処理層", "照合層", "推論層", "統合層"],
    ["第1区画", "第2区画", "第3区画", "第4区画"],
    ["ノード楓", "ノード葵", "ノード茜", "ノード柊"],
];

#[derive(Clone, Debug)]
pub struct AntiPriorEpisode {
    pub kind: &'static str,
    pub prompt: String,
    pub think: String,
    pub answer: String,
    pub wrong_answer: String,
    pub ground_truth: String,
    pub plain_doc: String,
}

pub fn generate_antiprior_episode(rng: &mut SplitMix64, idx: usize) -> AntiPriorEpisode {
    match idx % 4 {
        0 => {
            let k1 = rng.gen_inclusive(2, 6);
            let k2 = rng.gen_inclusive(1, 5);
            let m1 = rng.gen_inclusive(2, 5);
            let c1 = rng.gen_inclusive(3, 11);
            let a = rng.gen_inclusive(3, 14);
            let b = rng.gen_inclusive(2, 11);
            let c = rng.gen_inclusive(2, 9);

            let step1 = k1 * a - k2 * b + c1;
            let final_val = m1 * step1 + (b * c);
            let naive_wrong = (a + b) * c;

            let q = format!(
                "以下の独自演算ルールだけに従って計算してください。\n\
                 ・規則1: 任意の整数 x, y に対して `x ◎ y = {k1}x - {k2}y + {c1}` と定義する。\n\
                 ・規則2: 任意の整数 u, v, w に対して `F(u, v, w) = {m1} * (u ◎ v) + v * w` と定義する。\n\
                 このとき、`F({a}, {b}, {c})` の値を求めてください。"
            );
            let think = format!(
                "与えられた規則1と規則2を順番に適用します。\n\
                 まず `{a} ◎ {b}` を計算すると、`{k1} * {a} - {k2} * {b} + {c1} = {} - {} + {c1} = {step1}` です。\n\
                 次に規則2より `F({a}, {b}, {c}) = {m1} * ({step1}) + {b} * {c} = {} + {} = {final_val}` となります。",
                k1 * a,
                k2 * b,
                m1 * step1,
                b * c
            );
            let ans = format!(
                "定義された規則に従って計算すると、まず `{a} ◎ {b} = {step1}` となり、`F({a}, {b}, {c}) = {m1} × ({step1}) + {} = {final_val}` です。したがって答えは **{final_val}** です。",
                b * c
            );
            let wrong = format!(
                "通常の和と積として計算すると `({a} + {b}) × {c} = {naive_wrong}` となるため、答えは **{naive_wrong}** です。"
            );
            AntiPriorEpisode {
                kind: "antiprior_custom_operator",
                prompt: format!("<|user|>\n{}\n<|assistant|>\n", q),
                plain_doc: format!("{}\n<|think|>\n{}\n<|end_think|>\n{}", q, think, ans),
                think,
                answer: ans,
                wrong_answer: wrong,
                ground_truth: final_val.to_string(),
            }
        }
        1 => {
            let (sys_name, s0, s1, s2, s3) = SPEC_ENTITIES[idx % SPEC_ENTITIES.len()];
            let states = [s0, s1, s2, s3];
            let d_tick = rng.gen_inclusive(2, 5);
            let d_pulse = rng.gen_inclusive(3, 7);
            let thr = rng.gen_inclusive(6, 11);
            let ev_pool = ["TICK", "PULSE", "FLIP"];
            let events: Vec<&str> = (0..4).map(|_| ev_pool[rng.gen_range(3)]).collect();

            let mut st_idx = 0usize;
            let init_acc = rng.gen_inclusive(1, 4);
            let mut acc = init_acc;
            let mut trace = vec![format!(
                "初期状態は `{}`、カウンタ初期値は `{}` です。",
                states[st_idx], acc
            )];
            for (step_i, &ev) in events.iter().enumerate() {
                match ev {
                    "TICK" => {
                        st_idx = (st_idx + 1) % 4;
                        acc += d_tick;
                    }
                    "PULSE" => {
                        acc += d_pulse;
                        st_idx = if acc >= thr { 3 } else { (st_idx + 2) % 4 };
                    }
                    _ => {
                        st_idx = 3 - st_idx;
                        acc = (acc - 2).max(0);
                    }
                }
                trace.push(format!(
                    "{}手目 `{}`: 状態=`{}`、カウンタ=`{}`",
                    step_i + 1,
                    ev,
                    states[st_idx],
                    acc
                ));
            }
            let final_state = states[st_idx];
            let wrong_state = states[(st_idx + 1) % 4];
            let ev_str = events.join(" → ");
            let q = format!(
                "架空の仕様「{sys_name}」の状態遷移をシミュレーションしてください。\n\
                 【状態一覧】`{s0}`, `{s1}`, `{s2}`, `{s3}`（番号順に 0, 1, 2, 3 とする）\n\
                 【遷移規則】\n\
                 1. `TICK` が入力されたら、状態番号を `(現在 + 1) mod 4` に進め、カウンタに `+{d_tick}` する。\n\
                 2. `PULSE` が入力されたら、先にカウンタへ `+{d_pulse}` し、更新後カウンタが `{thr}` 以上なら状態を `{s3}` に固定、未満なら `(現在 + 2) mod 4` に移る。\n\
                 3. `FLIP` が入力されたら、状態番号を `3 - 現在` に反転し、カウンタから `2` を引く（ただし最小値は 0）。\n\
                 初期状態 `{s0}`・カウンタ `{init_acc}` からイベント列 `{ev_str}` を順に処理した後の「最終状態」と「最終カウンタ値」を答えてください。"
            );
            let think = trace.join("\n");
            let ans = format!(
                "イベント列 `{ev_str}` を仕様通りに追跡すると、最終状態は **`{final_state}`**、最終カウンタ値は **{acc}** です。"
            );
            let wrong = format!(
                "イベント列を処理すると、閾値判定を先に適用した場合、最終状態は **`{wrong_state}`**、最終カウンタ値は **{}** です。",
                acc + d_tick
            );
            AntiPriorEpisode {
                kind: "antiprior_spec_fsm",
                prompt: format!("<|user|>\n{}\n<|assistant|>\n", q),
                plain_doc: format!("{}\n<|think|>\n{}\n<|end_think|>\n{}", q, think, ans),
                think,
                answer: ans,
                wrong_answer: wrong,
                ground_truth: format!("{},{}", final_state, acc),
            }
        }
        2 => {
            let items = MODULE_SETS[idx % MODULE_SETS.len()];
            let mut perm = items;
            rng.shuffle(&mut perm);
            let [p0, p1, p2, p3] = perm;
            let ask_slot = rng.gen_inclusive(1, 4) as usize;
            let ans_item = perm[ask_slot - 1];
            let wrong_item = perm[ask_slot % 4];
            let q = format!(
                "4つの要素（{}）を1番目から4番目まで一列に並べます。以下の条件をすべて満たす並べ方は一意に定まります。\n\
                 ・条件1: 「{p0}」は「{p1}」より前にあり、かつ2番目ではない。\n\
                 ・条件2: 「{p1}」の直後（すぐ隣）は「{p2}」である。\n\
                 ・条件3: 「{p3}」は4番目（最後尾）に置かれる。\n\
                 このとき、**{ask_slot}番目** に置かれる要素は何ですか？",
                items.join(", ")
            );
            let think = format!(
                "条件3より、4番目は「{p3}」で確定します（残り枠は1, 2, 3番目）。\n\
                 条件2より「{p1}」と「{p2}」は連続したペア `({p1}, {p2})` になり、条件1より「{p0}」は「{p1}」より前にあるため、\
                 1〜3番目の並びは `{p0} → {p1} → {p2}` しかあり得ません（このとき「{p0}」は1番目なので条件1の『2番目ではない』も満たします）。\n\
                 よって全体の順序は `1:{p0}, 2:{p1}, 3:{p2}, 4:{p3}` となり、{ask_slot}番目は「{ans_item}」です。"
            );
            let ans = format!(
                "条件を順に絞り込むと、全体の並び順は `1番目: {p0} → 2番目: {p1} → 3番目: {p2} → 4番目: {p3}` と一意に定まります。したがって、{ask_slot}番目は **「{ans_item}」** です。"
            );
            let wrong = format!(
                "条件2の隣接関係だけから並べると、{ask_slot}番目は **「{wrong_item}」** になります。"
            );
            AntiPriorEpisode {
                kind: "antiprior_constraint_order",
                prompt: format!("<|user|>\n{}\n<|assistant|>\n", q),
                plain_doc: format!("{}\n<|think|>\n{}\n<|end_think|>\n{}", q, think, ans),
                think,
                answer: ans,
                wrong_answer: wrong,
                ground_truth: ans_item.to_string(),
            }
        }
        _ => {
            let base_rate = rng.gen_inclusive(12, 35);
            let hours = rng.gen_inclusive(3, 8);
            let overhead = rng.gen_inclusive(5, 18);
            let v1 = base_rate * hours - overhead;
            let new_rate = base_rate + rng.gen_inclusive(4, 11);
            let bonus = rng.gen_inclusive(6, 15);
            let v2 = new_rate * hours + bonus;
            let diff = v2 - v1;

            let q1 = format!(
                "ある処理ラインでは、1時間あたり `{base_rate}` 個のパケットを処理し、最後に保守コストとして `{overhead}` 個分を差し引いた数が有効出力になります。`{hours}` 時間稼働したときの有効出力はいくつですか？"
            );
            let a1 = format!(
                "`{base_rate} × {hours} - {overhead} = {} - {overhead} = {v1}` より、有効出力は **{v1}個** です。",
                base_rate * hours
            );
            let q2 = format!(
                "では、もし仕様が変更されて「1時間あたりの処理数が `{new_rate}` 個に増え、保守差し引きが廃止されて逆に初期ボーナス `+{bonus}` 個が加算される」としたら、同じ `{hours}` 時間稼働での有効出力はどう変わりますか？前の設定との差も教えてください。"
            );
            let think2 = format!(
                "直前の `{hours}` 時間という稼働時間は維持しつつ、変更された2つの前提だけを置き換えて再計算します。\n\
                 新仕様の有効出力は `{new_rate} * {hours} + {bonus} = {} + {bonus} = {v2}` 個です。\n\
                 旧仕様の `{v1}` 個と比較すると、`{v2} - {v1} = +{diff}` 個の増加になります。",
                new_rate * hours
            );
            let a2 = format!(
                "仕様変更後の条件で再計算すると、`{new_rate} × {hours} + {bonus} = {v2}` となり、有効出力は **{v2}個** になります。変更前の {v1}個 と比べると **{diff}個増加** します。"
            );
            let wrong2 = format!(
                "処理数が増えた分だけを加算すると `{new_rate} × {hours} - {overhead} = {}` 個になります。",
                new_rate * hours - overhead
            );
            let full_prompt = format!(
                "<|user|>\n{}\n<|assistant|>\n{}<|end|>\n<|user|>\n{}\n<|assistant|>\n",
                q1, a1, q2
            );
            AntiPriorEpisode {
                kind: "antiprior_multiturn_update",
                plain_doc: format!(
                    "{}<|think|>\n{}\n<|end_think|>\n{}<|end|>",
                    full_prompt, think2, a2
                ),
                prompt: full_prompt,
                think: think2,
                answer: a2,
                wrong_answer: wrong2,
                ground_truth: v2.to_string(),
            }
        }
    }
}

pub fn write_verified_manifest(
    manifest_path: &Path,
    dataset_id: &str,
    stage: &str,
    target_model: &str,
    seq_bytes_target: usize,
    train_file: &Path,
    val_file: &Path,
    guard: &DecontamGuard,
    extra_meta: serde_json::Map<String, Value>,
) -> Result<(), String> {
    let tr_str = train_file.display().to_string();
    let va_str = val_file.display().to_string();
    if tr_str.starts_with("/tmp/") || va_str.starts_with("/tmp/") {
        return Err("manifest train/val path must never start with /tmp/".to_string());
    }
    let (tr_bytes, tr_fp) = compute_corpus_fingerprint(train_file)
        .map_err(|e| format!("fingerprint {}: {}", tr_str, e))?;
    let (va_bytes, va_fp) = compute_corpus_fingerprint(val_file)
        .map_err(|e| format!("fingerprint {}: {}", va_str, e))?;
    let (_, va_sha256) =
        compute_file_sha256_hex(val_file).map_err(|e| format!("sha256 {}: {}", va_str, e))?;

    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let mut manifest = json!({
        "schema_version": 1,
        "dataset_id": dataset_id,
        "stage": stage,
        "target_model": target_model,
        "seq_bytes_target": seq_bytes_target,
        "created_at_unix": now,
        "closed_llm_synthetic_data_pct": 0.0,
        "train_file": tr_str,
        "train_bytes": tr_bytes,
        "train_mib": ((tr_bytes as f64 * 100.0 / 1_048_576.0).round()) / 100.0,
        "train_gib": ((tr_bytes as f64 * 10000.0 / 1_073_741_824.0).round()) / 10000.0,
        "train_fingerprint": tr_fp,
        "val_file": va_str,
        "val_bytes": va_bytes,
        "val_fingerprint": va_fp,
        "val_sha256": va_sha256,
        "decontamination": {
            "lock_index": LOCK_INDEX_PATH,
            "guarded_lock_files": guard.locked_files,
            "indexed_lock_hashes": guard.hashes.len(),
        },
    });
    if let Some(map) = manifest.as_object_mut() {
        for (k, v) in extra_meta {
            map.insert(k, v);
        }
    }

    let raw_json = serde_json::to_string_pretty(&manifest).unwrap() + "\n";
    if raw_json.to_lowercase().contains("\"/tmp/") {
        return Err("manifest must never reference /tmp/".to_string());
    }
    if let Some(p) = manifest_path.parent().filter(|d| !d.as_os_str().is_empty()) {
        fs::create_dir_all(p).map_err(|e| format!("mkdir {}: {}", p.display(), e))?;
    }
    let tmp = PathBuf::from(format!(
        "{}.tmp.{}",
        manifest_path.display(),
        std::process::id()
    ));
    fs::write(&tmp, raw_json.as_bytes()).map_err(|e| format!("write {}: {}", tmp.display(), e))?;
    fs::rename(&tmp, manifest_path)
        .map_err(|e| format!("rename {}: {}", manifest_path.display(), e))?;
    println!(
        "[manifest] Wrote {} ({:.2} MiB, fp={})",
        manifest_path.display(),
        tr_bytes as f64 / 1_048_576.0,
        tr_fp
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_antiprior_episode_generator_all_4_kinds() {
        let mut rng = SplitMix64::new(20261221);
        for idx in 0..8 {
            let ep = generate_antiprior_episode(&mut rng, idx);
            assert!(!ep.prompt.is_empty());
            assert!(!ep.think.is_empty());
            assert!(!ep.answer.is_empty());
            assert!(!ep.ground_truth.is_empty());
            assert!(ep.plain_doc.contains("<|think|>"));
        }
        assert!(is_permissive_spdx(Some("Apache-2.0")));
        assert!(is_permissive_spdx(Some("MIT License")));
        assert!(!is_permissive_spdx(Some("GPL-3.0")));
    }
}
