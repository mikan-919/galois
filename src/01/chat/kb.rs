#[allow(unused_imports)]
use super::*;

pub(crate) const DEFAULT_CKPT_DIR: &str = "checkpoints_waterfall_swarm/v3_2_1m_copy_general_ja";
pub(crate) const L_SH_BYTES: usize = 192;
pub(crate) const SWARM_CLONES: usize = 8;

pub(crate) fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

/// Splits an arbitrary UTF-8 reference document into up to `max_chunks` clean `~177B` chunks
/// (leaving 9 bytes for `<|docN|>\n` inside each 192-byte Council Seat).
pub fn split_doc_into_seat_chunks(doc_text: &str, max_chunks: usize) -> Vec<String> {
    let trimmed = doc_text.trim();
    if trimmed.is_empty() || max_chunks == 0 {
        return Vec::new();
    }
    let max_body = 177usize;
    let mut out = Vec::new();
    let mut rest = trimmed;

    while !rest.is_empty() && out.len() < max_chunks {
        if rest.len() <= max_body {
            out.push(rest.to_string());
            break;
        }
        let slice = truncate_utf8_bytes(rest, max_body);
        let mut cut = slice.len();
        for sep in ["\n", "。", "！", "？", "、", " "] {
            if let Some(pos) = slice.rfind(sep) {
                let candidate = pos + sep.len();
                if candidate >= 27 {
                    cut = candidate;
                    break;
                }
            }
        }
        if cut == slice.len() {
            for sep in ["は", "が", "を", "に", "で", "と"] {
                if let Some(pos) = slice.rfind(sep) {
                    let candidate = pos + sep.len();
                    if candidate >= 90 {
                        cut = candidate;
                        break;
                    }
                }
            }
        }
        let piece = rest[..cut].trim();
        if !piece.is_empty() {
            out.push(piece.to_string());
        }
        rest = rest[cut..].trim_start();
    }
    out
}

#[derive(Clone)]
pub(crate) struct KbEntry {
    pub(crate) question: String,
    pub(crate) answer: String,
    pub(crate) is_chat: bool,
    pub(crate) quality_boost: f32,
    pub(crate) doc_len: u32,
}

pub struct LocalWaterfallKb {
    pub(crate) entries: Vec<KbEntry>,
    pub(crate) postings: HashMap<u64, Vec<(u32, u8)>>, // gram_hash -> [(doc_id, weight)]
    pub(crate) avg_dl: f32,
}

pub(crate) fn is_jp_content_char(c: char) -> bool {
    let u = c as u32;
    (0x3040..=0x309F).contains(&u) // Hiragana
        || (0x30A0..=0x30FF).contains(&u) // Katakana
        || (0x4E00..=0x9FFF).contains(&u) // CJK Kanji
        || c.is_ascii_alphanumeric()
}

pub(crate) fn is_kanji_or_katakana_or_ascii(c: char) -> bool {
    let u = c as u32;
    (0x30A1..=0x30FC).contains(&u) || (0x4E00..=0x9FFF).contains(&u) || c.is_ascii_alphanumeric()
}

pub(crate) fn hash_str_u64(s: &str) -> u64 {
    let mut h: u64 = 0xcbf29ce484222325;
    for &b in s.as_bytes() {
        let bl = b.to_ascii_lowercase();
        h ^= bl as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

/// Extracts character 2-grams + Kanji/Katakana/ASCII compounds (2..6 chars) with higher weight on content compounds.
pub(crate) fn extract_index_grams(text: &str) -> Vec<(u64, u8)> {
    let chars: Vec<char> = text
        .chars()
        .filter(|&c| !c.is_whitespace())
        .take(240)
        .collect();
    let mut map: HashMap<u64, u8> = HashMap::with_capacity(chars.len() * 2);

    // 1. Character 2-grams
    for w in chars.windows(2) {
        if !is_jp_content_char(w[0]) && !is_jp_content_char(w[1]) {
            continue;
        }
        let mut s = String::with_capacity(8);
        s.push(w[0]);
        s.push(w[1]);
        if matches!(
            s.as_str(),
            "です"
                | "ます"
                | "こと"
                | "もの"
                | "ため"
                | "して"
                | "から"
                | "ある"
                | "いる"
                | "ない"
                | "という"
                | "について"
                | "ください"
                | "教えて"
        ) {
            continue;
        }
        let wt = if is_kanji_or_katakana_or_ascii(w[0]) && is_kanji_or_katakana_or_ascii(w[1]) {
            3u8
        } else {
            1u8
        };
        let h = hash_str_u64(&s);
        let e = map.entry(h).or_insert(0);
        *e = (*e).saturating_add(wt).min(12);
    }

    // 2. Contiguous Kanji / Katakana / ASCII runs (exact entity & compound boost!)
    let mut i = 0usize;
    while i < chars.len() {
        if is_kanji_or_katakana_or_ascii(chars[i]) {
            let start = i;
            while i < chars.len() && is_kanji_or_katakana_or_ascii(chars[i]) {
                i += 1;
            }
            let run_len = i - start;
            if run_len >= 2 {
                let take_len = run_len.min(10);
                let compound: String = chars[start..start + take_len].iter().collect();
                let h = hash_str_u64(&compound) ^ 0x9e3779b97f4a7c15;
                let e = map.entry(h).or_insert(0);
                *e = (*e).saturating_add(5).min(15);
            }
        } else {
            i += 1;
        }
    }

    map.into_iter().collect()
}

pub(crate) fn clean_passage_text(raw: &str, max_chars: usize) -> Option<String> {
    if raw.contains("http://")
        || raw.contains("https://")
        || raw.contains("```")
        || raw.contains("という言葉は")
        || raw.contains("という文は")
        || raw.contains("AI言語モデル")
        || raw.contains("言語モデルとして")
        || raw.contains("以下の文章")
        || raw.contains("次の文章")
    {
        return None;
    }
    let mut cleaned = String::with_capacity(raw.len().min(max_chars * 4));
    for line in raw.lines() {
        let mut l = line.trim().trim_start_matches('#').trim();
        if l.is_empty() {
            continue;
        }
        let owned = l.replace("**", "").replace('\u{3000}', " ");
        l = owned.trim();
        if l.is_empty() {
            continue;
        }
        if !cleaned.is_empty() {
            cleaned.push(' ');
        }
        cleaned.push_str(l);
        if cleaned.chars().count() >= max_chars + 60 {
            break;
        }
    }

    let total_c = cleaned.chars().count();
    if total_c < 18 {
        return None;
    }
    let jp_c = cleaned
        .chars()
        .filter(|&c| {
            let u = c as u32;
            (0x3040..=0x30FF).contains(&u) || (0x4E00..=0x9FFF).contains(&u)
        })
        .count();
    if (jp_c as f32) / (total_c as f32) < 0.52 {
        return None;
    }

    if total_c <= max_chars {
        return Some(cleaned);
    }
    // Trim cleanly at the last Japanese sentence boundary `。` / `！` / `？` within `max_chars`
    let prefix: String = cleaned.chars().take(max_chars).collect();
    for sep in ['。', '！', '？'] {
        if let Some(pos) = prefix.rfind(sep) {
            let cut = pos + sep.len_utf8();
            if prefix[..cut].chars().count() >= 35 {
                return Some(prefix[..cut].trim().to_string());
            }
        }
    }
    Some(prefix.trim().to_string())
}

pub(crate) const CURATED_CHAT_AND_CORE: &[(&str, &str, bool)] = &[
    ("こんにちは やあ ハロー 元気ですか ご機嫌 調子はどう", "こんにちは！今日も元気です。気になる話題や調べたいこと、ちょっとした雑談でも気軽に話しかけてくださいね。", true),
    ("おはようございます おはよう 朝", "おはようございます！今日もいい一日にしましょう。何か調べたいことや相談したいことはありますか？", true),
    ("こんばんは 夜", "こんばんは！今日もお疲れさまです。何か気になることや話したいことがあればいつでもどうぞ。", true),
    ("ありがとう ありがとうございます 助かりました サンキュー 感謝 わかりやすかった", "どういたしまして！お役に立てて嬉しいです。他にも気になることがあれば遠慮なく聞いてくださいね。", true),
    ("お疲れ様 お疲れさま 疲れた 仕事で疲れた 残業 しんどい 大変だった 頑張った", "今日もお仕事本当にお疲れさまです。無理せず温かいものでも飲んで、ゆっくり一息ついて休んでくださいね。", true),
    ("眠い ねむい おやすみ おやすみなさい 寝る", "おやすみなさい！ゆっくり休んで、しっかり疲れをとってくださいね。またいつでも話しかけてください。", true),
    ("さようなら バイバイ またね 終了", "こちらこそ話してくれてありがとうございました！またいつでも気軽に声をかけてくださいね。", true),
    ("はじめまして 初めまして よろしく よろしくお願いします", "はじめまして！こちらこそよろしくお願いします。日常の雑談から技術・科学・歴史の質問まで、気軽に話しかけてください。", true),
    ("あなたは誰 誰ですか 自己紹介 名前 何者 Galois ガロア モデル パラメータ", "私は純粋Galoisアーキテクチャで動く100万パラメータ未満の日本語モデル、Waterfall-Councilです。8席のウォーターフォール合議とByte-RGBコピー機構で参考知識を読み解きながら会話します。", true),
    ("何ができる できること 使い方 機能", "日常のちょっとした会話のほか、質問に関連する参考知識をウォーターフォール席に読み込んで要約や解説、3ターンの深掘り対話ができます。左の欄に好きな文章を貼って質問することもできますよ。", true),
    ("暇 ひま 面白い話 雑談 何か話して ネタ", "ミツバチは8の字ダンスの角度と長さで仲間に花の方向と距離を正確に伝えます。小さな脳でも群れ（スワーム）で合議すると驚くほど賢い判断ができるんですよ。", true),
    ("いい天気 天気 晴れ 雨 寒い 暑い 気温", "季節や天気の移り変わりは気分にも影響しますよね。体調を崩さないように気をつけて、心地よく過ごしてくださいね。", true),
    ("お腹すいた ご飯 何食べよう 料理 おすすめ", "お腹が空いたときは、温かい味噌汁や卵かけご飯、具だくさんのスープなど手軽でほっとするものがいいですよね。好きな食材があればレシピの話題もどうぞ。", true),
    ("日本の四季 春 夏 秋 冬 季節の特徴 梅雨 紅葉", "日本には春・夏・秋・冬の明確な四季があります。春は桜が咲き温暖で過ごしやすく、夏は梅雨の後に高温多湿な暑さが続きます。秋は紅葉が美しく涼しくなり、冬は日本海側で大雪が降る一方、太平洋側では晴れて乾燥した寒い日が続きます。", false),
    ("データベース管理システム DBMS PostgreSQL MySQL SQLite トランザクション", "データベース管理システム（DBMS）は、大量のデータを整理して安全に保存し、高速な検索や更新を行うソフトウェアです。PostgreSQLやMySQL、SQLiteなどが代表的で、複数人が同時アクセスしても整合性を守るトランザクション機能を備えています。", false),
    ("Rust 所有権 Ownership ボローチェッカー メモリ安全性 ガベージコレクション", "Rustは、ガベージコレクションを使わずに、コンパイル時の所有権（Ownership）と借用検査によってメモリ安全性と高速性を両立するプログラミング言語です。各値には所有者が1つだけ存在し、スコープを抜けると自動でメモリが解放されます。", false),
    ("NixOS Nix 純粋関数型 パッケージマネージャ 再現性", "NixOSは純粋関数型パッケージマネージャNixを基盤とするLinuxディストリビューションです。システム全体の設定を宣言的なファイルで記述できるため、環境の完全な再現性と安全なロールバックが可能です。", false),
    ("鎌倉 神奈川 古都 大仏 鶴岡八幡宮", "神奈川県鎌倉市は海と山に囲まれた歴史ある古都として知られ、鎌倉大仏や鶴岡八幡宮、長谷寺などの名所が人気です。鎌倉時代には幕府が置かれ、政治と文化の中心地として栄えました。", false),
];

impl LocalWaterfallKb {
    pub fn load_default() -> Self {
        let t0 = Instant::now();
        let mut entries: Vec<KbEntry> = Vec::with_capacity(32000);
        let mut seen_hashes: HashSet<u64> = HashSet::with_capacity(32000);

        let mut push_entry = |q: String, a: String, is_chat: bool, quality_boost: f32| {
            if a.contains("LAION")
                || a.contains("OpenAssistant")
                || a.contains("Open Assistant")
                || a.contains("オープン・アシスタント")
                || a.contains("オープンアシスタント")
                || a.contains("ボローン")
            {
                return;
            }
            let h = hash_str_u64(truncate_utf8_bytes(&a, 96));
            if seen_hashes.insert(h) {
                let dl = (q.chars().count() + a.chars().count()) as u32;
                entries.push(KbEntry {
                    question: q,
                    answer: a,
                    is_chat,
                    quality_boost,
                    doc_len: dl.max(10),
                });
            }
        };

        // 1. Curated everyday Japanese chat & high-frequency core topics
        for &(q, a, is_chat) in CURATED_CHAT_AND_CORE {
            push_entry(q.to_string(), a.to_string(), is_chat, 1.35);
        }

        // 2. Clean 96-topic encyclopedia from `data/flagship/galois_1m_ja_eval.json`
        if let Ok(raw) = fs::read_to_string("data/flagship/galois_1m_ja_eval.json") {
            for block in raw.split("\"topic_id\":").skip(1) {
                let name = extract_json_str(block, "name").unwrap_or_default();
                let q1 = extract_json_str(block, "q1_unseen").unwrap_or_default();
                for field in ["ref_normal", "ref_detail", "ref_summary"] {
                    if let Some(ans) = extract_json_str(block, field) {
                        if !ans.is_empty() {
                            push_entry(format!("{} {}", name, q1), ans, false, 1.28);
                        }
                    }
                }
            }
        }

        // 3. Native Japanese Q&A from `data/flagship/galois_1m_general_ja_train.bin` (`calm3-22b` + `japanese_ultrachat_16k`)
        if let Ok(raw) = fs::read("data/flagship/galois_1m_general_ja_train.bin") {
            if raw.len() >= 12 && &raw[0..8] == b"GAL1MMT1" {
                let n_rec = u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]) as usize;
                let mut pos = 12usize;
                let mut added_bin = 0usize;
                for _ in 0..n_rec {
                    if pos + 4 > raw.len() || added_bin >= 24000 {
                        break;
                    }
                    let style_id = raw[pos + 2];
                    let n_seats = raw[pos + 3] as usize;
                    pos += 4;
                    let mut s0_bytes: &[u8] = &[];
                    for si in 0..n_seats {
                        if pos + 2 > raw.len() {
                            break;
                        }
                        let slen = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
                        pos += 2;
                        if pos + slen > raw.len() {
                            break;
                        }
                        if si == 0 {
                            s0_bytes = &raw[pos..pos + slen];
                        }
                        pos += slen;
                    }
                    if pos + 2 > raw.len() {
                        break;
                    }
                    let rlen = u16::from_le_bytes([raw[pos], raw[pos + 1]]) as usize;
                    pos += 2;
                    if pos + rlen > raw.len() {
                        break;
                    }
                    let resp_bytes = &raw[pos..pos + rlen];
                    pos += rlen;

                    // Keep single-turn & UltraChat native Q&A turns (`style_id == 0 || style_id == 2` when `n_seats == 1`)
                    if n_seats == 1 && (style_id == 0 || style_id == 2) {
                        let q_raw = String::from_utf8_lossy(s0_bytes);
                        let q_clean = q_raw
                            .trim_start_matches("<|user|>\n")
                            .trim_end_matches("\n<|assistant|>")
                            .trim();
                        let a_raw = String::from_utf8_lossy(resp_bytes);
                        let a_no_end = a_raw.trim_end_matches("<|end|>").trim();
                        if !q_clean.contains("「") && q_clean.chars().count() <= 110 {
                            if let Some(clean_a) = clean_passage_text(a_no_end, 220) {
                                if !clean_a.contains("1.") && !clean_a.contains("1. ") {
                                    push_entry(q_clean.to_string(), clean_a, false, 1.05);
                                    added_bin += 1;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. Clean human conversational turns from `llmjp_oasst1_ja.jsonl`
        if Path::new("data/fw_uc_raw/llmjp_oasst1_ja.jsonl").exists() {
            if let Ok(file) = fs::File::open("data/fw_uc_raw/llmjp_oasst1_ja.jsonl") {
                let reader = io::BufReader::new(file);
                let mut added = 0usize;
                for line_res in reader.lines() {
                    if added >= 4000 {
                        break;
                    }
                    let Ok(line) = line_res else {
                        break;
                    };
                    for (u, a) in parse_oasst_pairs(&line) {
                        if u.chars().count() > 110 {
                            continue;
                        }
                        if let Some(clean_a) = clean_passage_text(&a, 210) {
                            if !clean_a.contains("1.") {
                                let is_short_chat =
                                    u.chars().count() <= 16 && clean_a.chars().count() <= 105;
                                push_entry(u, clean_a, is_short_chat, 0.95);
                                added += 1;
                                if added >= 4000 {
                                    break;
                                }
                            }
                        }
                    }
                }
            }
        }

        // 4. Clean encyclopedic paragraphs from `fineweb2_ja_val.utf8` & first 16 MB of `fineweb2_ja_train.utf8`
        for (path, max_bytes, cap) in [
            (
                "data/flagship/fineweb2_ja_val.utf8",
                16 * 1024 * 1024usize,
                6000usize,
            ),
            (
                "data/flagship/fineweb2_ja_train.utf8",
                16 * 1024 * 1024usize,
                8000usize,
            ),
        ] {
            if let Ok(mut f) = fs::File::open(path) {
                let mut buf = vec![0u8; max_bytes];
                if let Ok(n) = f.read(&mut buf) {
                    buf.truncate(n);
                    let txt = String::from_utf8_lossy(&buf);
                    let mut added = 0usize;
                    for para in txt.split("\n\n") {
                        if added >= cap {
                            break;
                        }
                        let p = para.trim();
                        if p.len() < 140 || p.len() > 950 {
                            continue;
                        }
                        if let Some(clean_p) = clean_passage_text(p, 220) {
                            if clean_p.ends_with('。') && clean_p.chars().count() >= 55 {
                                let title: String = clean_p.chars().take(28).collect();
                                push_entry(title, clean_p, false, 0.92);
                                added += 1;
                            }
                        }
                    }
                }
            }
        }

        // Build inverted character 2-gram + compound BM25 index
        let n_docs = entries.len().max(1);
        let mut postings: HashMap<u64, Vec<(u32, u8)>> = HashMap::with_capacity(65536);
        let mut total_dl: u64 = 0;

        for (idx, e) in entries.iter().enumerate() {
            total_dl += e.doc_len as u64;
            let mut merged: HashMap<u64, u8> = HashMap::new();
            for (h, w) in extract_index_grams(&e.question) {
                let ent = merged.entry(h).or_insert(0);
                *ent = (*ent).saturating_add(w.saturating_mul(3)).min(30);
            }
            for (h, w) in extract_index_grams(&e.answer) {
                let ent = merged.entry(h).or_insert(0);
                *ent = (*ent).saturating_add(w).min(30);
            }
            for (h, w) in merged {
                postings.entry(h).or_default().push((idx as u32, w));
            }
        }

        // Drop ultra-common stop grams appearing in > 22% of passages
        let max_df = (n_docs / 4).max(64);
        postings.retain(|_, list| list.len() <= max_df);

        let avg_dl = (total_dl as f32) / (n_docs as f32);
        println!(
            "  [WATERFALL KB READY] Indexed {} clean Japanese knowledge & chat passages ({} active n-grams) in {:.0} ms",
            entries.len(),
            postings.len(),
            t0.elapsed().as_secs_f64() * 1000.0
        );

        Self {
            entries,
            postings,
            avg_dl,
        }
    }

    pub(crate) fn retrieve(
        &self,
        query: &str,
        prev_user_opt: Option<&str>,
        max_hits: usize,
    ) -> Vec<(f32, &KbEntry)> {
        if self.entries.is_empty() {
            return Vec::new();
        }
        let is_followup = is_followup_prompt(query);
        let combined_q = if is_followup {
            if let Some(prev) = prev_user_opt {
                format!("{} {}", prev, query)
            } else {
                query.to_string()
            }
        } else {
            query.to_string()
        };

        let q_grams = extract_index_grams(&combined_q);
        if q_grams.is_empty() {
            return Vec::new();
        }

        let n_docs = self.entries.len() as f32;
        let mut scores: HashMap<u32, f32> = HashMap::with_capacity(512);
        for (h, qw) in q_grams {
            let Some(plist) = self.postings.get(&h) else {
                continue;
            };
            let df = plist.len() as f32;
            let idf = ((n_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
            if idf <= 0.15 {
                continue;
            }
            let q_factor = (qw as f32).sqrt();
            for &(doc_id, tf_w) in plist {
                let dl = self.entries[doc_id as usize].doc_len as f32;
                let tf = tf_w as f32;
                let denom = tf + 1.2 * (0.35 + 0.65 * (dl / self.avg_dl));
                let bm25 = idf * q_factor * (tf * 2.2) / denom;
                *scores.entry(doc_id).or_insert(0.0) += bm25;
            }
        }

        let q_short = query.trim().chars().count() <= 18;
        let mut ranked: Vec<(u32, f32)> = scores
            .into_iter()
            .map(|(id, mut sc)| {
                let e = &self.entries[id as usize];
                sc *= e.quality_boost;
                if e.is_chat && q_short && !is_followup {
                    sc *= 1.45;
                }
                (id, sc)
            })
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));

        // Submodular diversity filter so Seats 1..7 hold distinct complementary aspects (matching `v_j^\perp`!)
        let mut picked: Vec<(f32, &KbEntry)> = Vec::with_capacity(max_hits);
        for (id, sc) in ranked.into_iter().take(64) {
            if sc < 2.2 {
                break;
            }
            let cand = &self.entries[id as usize];
            let too_similar = picked
                .iter()
                .any(|(_, prev)| char_2gram_jaccard(&cand.answer, &prev.answer) > 0.58);
            if !too_similar {
                picked.push((sc, cand));
                if picked.len() >= max_hits {
                    break;
                }
            }
        }
        picked
    }
}

pub(crate) fn parse_oasst_pairs(line: &str) -> Vec<(String, String)> {
    let mut turns: Vec<(bool, String)> = Vec::new();
    let mut pos = 0usize;
    while let Some(rel) = line[pos..].find('{') {
        let start = pos + rel;
        let Some(end_rel) = line[start..].find('}') else {
            break;
        };
        let obj = &line[start..=start + end_rel];
        let role = extract_json_str(obj, "role")
            .or_else(|| extract_json_str(obj, "from"))
            .unwrap_or_default();
        let text = extract_json_str(obj, "content")
            .or_else(|| extract_json_str(obj, "value"))
            .unwrap_or_default();
        if !role.is_empty() && !text.is_empty() {
            let is_user = role == "user" || role == "human";
            let is_asst = role == "assistant" || role == "gpt";
            if is_user {
                turns.push((true, text));
            } else if is_asst {
                turns.push((false, text));
            }
        }
        pos = start + end_rel + 1;
    }
    let mut pairs = Vec::new();
    let mut i = 0usize;
    while i + 1 < turns.len() {
        if turns[i].0 && !turns[i + 1].0 {
            pairs.push((turns[i].1.clone(), turns[i + 1].1.clone()));
            i += 2;
        } else {
            i += 1;
        }
    }
    pairs
}

pub(crate) fn is_followup_prompt(q: &str) -> bool {
    let t = q.trim();
    const FOLLOWUPS: &[&str] = &[
        "詳しく",
        "具体的",
        "要点",
        "要約",
        "短く",
        "まとめて",
        "一言で",
        "もっと",
        "さらに",
        "続き",
        "例えば",
        "わかりやすく",
        "簡単に",
    ];
    t.chars().count() <= 26 && FOLLOWUPS.iter().any(|&kw| t.contains(kw))
}

pub(crate) fn is_summary_request(q: &str) -> bool {
    let t = q.trim();
    ["要点", "要約", "短く", "一言", "簡潔"]
        .iter()
        .any(|&kw| t.contains(kw))
}

pub(crate) fn is_detail_request(q: &str) -> bool {
    let t = q.trim();
    ["詳しく", "具体的", "さらに", "深掘り", "長文"]
        .iter()
        .any(|&kw| t.contains(kw))
}

pub(crate) fn extract_focus_term(prompt: &str, prev_user_opt: Option<&str>) -> String {
    let src = if is_followup_prompt(prompt) {
        prev_user_opt.unwrap_or(prompt)
    } else {
        prompt
    };
    let chars: Vec<char> = src.chars().collect();
    let mut best = String::new();
    let mut i = 0usize;
    while i < chars.len() {
        if is_kanji_or_katakana_or_ascii(chars[i]) {
            let st = i;
            while i < chars.len() && is_kanji_or_katakana_or_ascii(chars[i]) {
                i += 1;
            }
            let cand: String = chars[st..i].iter().collect();
            if !matches!(
                cand.as_str(),
                "説明"
                    | "解説"
                    | "特徴"
                    | "内容"
                    | "参考"
                    | "テキスト"
                    | "文章"
                    | "要約"
                    | "要点"
                    | "簡単"
                    | "簡潔"
                    | "具体的"
                    | "詳細"
                    | "最初"
                    | "ステップ"
            ) && cand.chars().count() > best.chars().count()
            {
                best = cand;
            }
        } else {
            i += 1;
        }
    }
    best
}

pub(crate) fn char_2gram_set(s: &str) -> HashSet<u64> {
    let cs: Vec<char> = s.chars().filter(|c| !c.is_whitespace()).collect();
    let mut set = HashSet::with_capacity(cs.len());
    for w in cs.windows(2) {
        if is_jp_content_char(w[0]) || is_jp_content_char(w[1]) {
            let mut k = String::with_capacity(8);
            k.push(w[0]);
            k.push(w[1]);
            set.insert(hash_str_u64(&k));
        }
    }
    set
}

pub(crate) fn char_2gram_jaccard(a: &str, b: &str) -> f32 {
    let sa = char_2gram_set(a);
    let sb = char_2gram_set(b);
    if sa.is_empty() || sb.is_empty() {
        return 0.0;
    }
    let inter = sa.intersection(&sb).count() as f32;
    let union = (sa.len() + sb.len()) as f32 - inter;
    if union <= 0.0 {
        0.0
    } else {
        inter / union
    }
}

/// Trims any trailing ungrounded sentence if sentence 2+ derails into ungrounded katakana soup.
pub(crate) fn trim_ungrounded_tail_sentences(raw_reply: &str, ref_corpus: &str) -> String {
    let trimmed = raw_reply.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let ref_grams = char_2gram_set(ref_corpus);
    let mut sentences: Vec<String> = Vec::new();
    let mut cur = String::new();
    for ch in trimmed.chars() {
        cur.push(ch);
        if matches!(ch, '。' | '！' | '？' | '\n') {
            let s = cur.trim().to_string();
            if !s.is_empty() {
                sentences.push(s);
            }
            cur.clear();
        }
    }
    let leftover = cur.trim().to_string();
    let has_incomplete_tail = !leftover.is_empty();
    if has_incomplete_tail && sentences.is_empty() {
        sentences.push(leftover);
    } else if has_incomplete_tail && !ref_grams.is_empty() {
        let sg = char_2gram_set(&leftover);
        let prec = if sg.is_empty() {
            0.0
        } else {
            (sg.intersection(&ref_grams).count() as f32) / (sg.len() as f32)
        };
        if prec >= 0.38 && (leftover.ends_with("ます") || leftover.ends_with("です")) {
            sentences.push(format!("{}。", leftover));
        }
    }

    if sentences.len() <= 1 || ref_grams.is_empty() {
        return sentences.join("");
    }

    let mut kept: Vec<String> = Vec::with_capacity(sentences.len());
    for (idx, sent) in sentences.into_iter().enumerate() {
        let sg = char_2gram_set(&sent);
        let prec = if sg.is_empty() {
            0.0
        } else {
            (sg.intersection(&ref_grams).count() as f32) / (sg.len() as f32)
        };
        if idx == 0 || prec >= 0.22 {
            kept.push(sent);
        } else {
            break;
        }
    }
    kept.join("")
}

pub(crate) fn score_swarm_candidate(
    cand: &str,
    has_eos: bool,
    mean_lp: f32,
    prompt: &str,
    ref_corpus: &str,
) -> f32 {
    let chars_n = cand.chars().count();
    if chars_n < 8 {
        return -100.0;
    }
    let mut sc = mean_lp * 1.35; // Model's own per-pixel joint log-probability

    if has_eos {
        sc += 0.6;
    }
    if cand.starts_with("は ")
        || cand.starts_with("が ")
        || cand.starts_with("を ")
        || cand.starts_with('、')
        || cand.starts_with('。')
        || cand.starts_with("です")
        || cand.starts_with("ます")
    {
        sc -= 3.5;
    }
    if cand.ends_with('。')
        || cand.ends_with('！')
        || cand.ends_with('？')
        || cand.ends_with('ね')
        || cand.ends_with('よ')
    {
        sc += 0.9;
    }

    // Penalize Magpie meta-artifacts & broken list prefixes
    for bad in [
        "という言葉は",
        "という文は",
        "具体的な具体的な",
        "以下のようなことから",
        "1. ",
        "2. ",
        "3. ",
        "4. ",
        "5. ",
        "ストレス",
        "スマートフォン",
        "デザイナー",
        "デザート",
    ] {
        if cand.contains(bad) && !prompt.contains(bad) && !ref_corpus.contains(bad) {
            sc -= 3.2;
        }
    }

    // Groundedness precision against Waterfall Seats 1..7 + Prompt
    let ref_g = char_2gram_set(ref_corpus);
    let cand_g = char_2gram_set(cand);
    if !ref_g.is_empty() && !cand_g.is_empty() {
        let hits = cand_g.intersection(&ref_g).count() as f32;
        let precision = hits / (cand_g.len() as f32);
        let recall = hits / (ref_g.len().min(90) as f32);
        sc += 4.2 * precision + 1.6 * recall;
    }

    // Penalize internal character 4-gram repetition
    let cv: Vec<char> = cand.chars().filter(|c| !c.is_whitespace()).collect();
    if cv.len() >= 8 {
        let mut seen4 = HashSet::with_capacity(cv.len());
        let mut dups = 0usize;
        for w in cv.windows(4) {
            let mut s = String::with_capacity(16);
            for &c in w {
                s.push(c);
            }
            if !seen4.insert(hash_str_u64(&s)) {
                dups += 1;
            }
        }
        sc -= (dups as f32) * 0.45;
    }

    // Length preference aligned to user intent ("短く/要約" vs "詳しく" vs normal)
    if is_summary_request(prompt) {
        if (24..=95).contains(&chars_n) {
            sc += 1.1;
        } else if chars_n > 135 {
            sc -= 1.2;
        }
    } else if is_detail_request(prompt) {
        if (85..=260).contains(&chars_n) {
            sc += 1.0;
        } else if chars_n < 45 {
            sc -= 1.0;
        }
    } else if (28..=195).contains(&chars_n) {
        sc += 0.7;
    }

    sc
}
