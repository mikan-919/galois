//! Shared corpus cleaning, Japanese prose hygiene, HTML unescaping, deduplication,
//! and 128-bucket on-disk spill shuffling utilities for Rust dataset builders.

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

use crate::shared::sha256::{hex_encode, norm_hash64, Sha256Hasher, SplitMix64};

pub const SPAM_PATTERNS: &[&str] = &[
    "ugg 激安",
    "スーパーコピー",
    "ブランドコピー",
    "コピーブランド",
    "カジノ 入金不要",
    "オンラインカジノ 入金",
    "パチンコ 攻略",
    "バイアグラ 通販",
    "風俗",
    "アダルト動画",
    "無料エロ",
];

pub fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for (i, tok) in s.split_whitespace().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(tok);
    }
    out
}

pub fn normalize_newlines(s: &str) -> String {
    s.replace("\r\n", "\n")
        .replace('\r', "\n")
        .replace('\0', "")
        .trim()
        .to_string()
}

/// Convert fullwidth ASCII alphanumerics (`０-９`, `Ａ-Ｚ`, `ａ-ｚ`) to ASCII.
pub fn normalize_fullwidth_ascii(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        let u = c as u32;
        if (0xFF10..=0xFF19).contains(&u) {
            out.push(char::from_u32(u - 0xFF10 + ('0' as u32)).unwrap_or(c));
        } else if (0xFF21..=0xFF3A).contains(&u) {
            out.push(char::from_u32(u - 0xFF21 + ('A' as u32)).unwrap_or(c));
        } else if (0xFF41..=0xFF5A).contains(&u) {
            out.push(char::from_u32(u - 0xFF41 + ('a' as u32)).unwrap_or(c));
        } else {
            out.push(c);
        }
    }
    out
}

/// Decode common HTML named and numeric (`&#123;`, `&#x1F4A9;`) character references.
pub fn html_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len());
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'&' {
            if let Some(rel_semi) = bytes[i + 1..bytes.len().min(i + 16)]
                .iter()
                .position(|&b| b == b';')
            {
                let entity = &s[i + 1..i + 1 + rel_semi];
                let decoded = match entity {
                    "amp" => Some('&'),
                    "lt" => Some('<'),
                    "gt" => Some('>'),
                    "quot" => Some('"'),
                    "apos" => Some('\''),
                    "nbsp" => Some(' '),
                    _ if entity.starts_with("#x") || entity.starts_with("#X") => {
                        u32::from_str_radix(&entity[2..], 16)
                            .ok()
                            .and_then(char::from_u32)
                    }
                    _ if entity.starts_with('#') => {
                        entity[1..].parse::<u32>().ok().and_then(char::from_u32)
                    }
                    _ => None,
                };
                if let Some(ch) = decoded {
                    out.push(ch);
                    i += rel_semi + 2;
                    continue;
                }
            }
        }
        let ch = s[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

/// Returns true if any single Unicode scalar repeats consecutively `>= min_run` times.
pub fn has_repeat_char(s: &str, min_run: usize) -> bool {
    let mut prev: Option<char> = None;
    let mut run = 0usize;
    for c in s.chars() {
        if prev == Some(c) {
            run += 1;
            if run >= min_run {
                return true;
            }
        } else {
            prev = Some(c);
            run = 1;
        }
    }
    false
}

/// Returns true if `s` contains common simplified-Chinese characters absent from standard Japanese.
pub fn has_simplified_zh(s: &str) -> bool {
    s.chars().any(|c| {
        matches!(
            c,
            '们' | '这'
                | '为'
                | '设'
                | '国'
                | '东'
                | '车'
                | '书'
                | '长'
                | '门'
                | '问'
                | '间'
                | '产'
                | '发'
                | '经'
                | '现'
                | '见'
        )
    })
}

pub fn count_ja_chars(s: &str) -> usize {
    s.chars()
        .filter(|&c| {
            ('\u{3040}'..='\u{30ff}').contains(&c) || ('\u{4e00}'..='\u{9fff}').contains(&c)
        })
        .count()
}

pub fn char_prefix(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

pub fn char_slice(s: &str, start_char: usize, end_char: usize) -> &str {
    let start_b = s
        .char_indices()
        .nth(start_char)
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    let end_b = s
        .char_indices()
        .nth(end_char)
        .map(|(i, _)| i)
        .unwrap_or(s.len());
    if start_b >= end_b {
        ""
    } else {
        &s[start_b..end_b]
    }
}

/// 3-window document fingerprint `(full, head_220c, mid_220c)` for deduplication & decontamination.
pub fn doc_fingerprints(text: &str) -> [u64; 3] {
    let n_chars = text.chars().count();
    let mid = n_chars / 2;
    [
        norm_hash64(text),
        norm_hash64(char_prefix(text, 220)),
        norm_hash64(char_slice(text, mid.saturating_sub(110), mid + 110)),
    ]
}

pub fn is_clean_ja_prose(t: &str) -> bool {
    let n_chars = t.chars().count();
    if n_chars < 120 || t.contains('\0') || has_repeat_char(t, 29) {
        return false;
    }
    let low = t.to_lowercase();
    if SPAM_PATTERNS[..8].iter().any(|sp| low.contains(sp)) {
        return false;
    }
    let mut non_empty = 0usize;
    let mut url_lines = 0usize;
    for ln in t.lines() {
        let s = ln.trim();
        if !s.is_empty() {
            non_empty += 1;
            if s.contains("http://") || s.contains("https://") {
                url_lines += 1;
            }
        }
    }
    if non_empty >= 6 && (url_lines as f64 / non_empty as f64) > 0.35 {
        return false;
    }
    let head = char_prefix(t, 600);
    let head_len = head.chars().count();
    count_ja_chars(head) >= (head_len / 10).max(12)
}

#[derive(Clone, Debug, Default)]
pub struct DomainCounter {
    pub train_docs: u64,
    pub train_bytes: u64,
}

#[derive(Clone, Debug, Default)]
pub struct SourceCounter {
    pub docs: u64,
    pub bytes: u64,
}

/// 128-bucket on-disk spill shuffler with validation decontamination and document deduplication.
pub struct StreamingBucketShuffler {
    pub rng: SplitMix64,
    pub val_hashes: HashSet<u64>,
    pub seen: HashSet<u64>,
    pub val_blocked: u64,
    pub dup_skipped: u64,
    pub total_docs: u64,
    pub total_bytes: u64,
    pub domain_stats: BTreeMap<String, DomainCounter>,
    pub source_stats: BTreeMap<String, SourceCounter>,
    bucket_paths: Vec<PathBuf>,
    bucket_writers: Vec<BufWriter<File>>,
}

impl StreamingBucketShuffler {
    pub fn new(
        val_hashes: HashSet<u64>,
        bucket_dir: &Path,
        domains: &[&str],
        seed: u64,
        num_buckets: usize,
    ) -> io::Result<Self> {
        let _ = fs::remove_dir_all(bucket_dir);
        fs::create_dir_all(bucket_dir)?;
        let nb = num_buckets.max(1);
        let mut bucket_paths = Vec::with_capacity(nb);
        let mut bucket_writers = Vec::with_capacity(nb);
        for i in 0..nb {
            let p = bucket_dir.join(format!("bkt_{:03}.bin", i));
            let f = File::create(&p)?;
            bucket_paths.push(p);
            bucket_writers.push(BufWriter::with_capacity(256 * 1024, f));
        }
        let mut domain_stats = BTreeMap::new();
        for &d in domains {
            domain_stats.insert(d.to_string(), DomainCounter::default());
        }
        let seen = val_hashes.clone();
        Ok(Self {
            rng: SplitMix64::new(seed),
            val_hashes,
            seen,
            val_blocked: 0,
            dup_skipped: 0,
            total_docs: 0,
            total_bytes: 0,
            domain_stats,
            source_stats: BTreeMap::new(),
            bucket_paths,
            bucket_writers,
        })
    }

    pub fn domain_bytes(&self, domain: &str) -> u64 {
        self.domain_stats
            .get(domain)
            .map(|c| c.train_bytes)
            .unwrap_or(0)
    }

    pub fn try_accept(&mut self, text: &str, domain: &str, source_key: &str) -> u64 {
        let t = normalize_newlines(text);
        if t.is_empty() {
            return 0;
        }
        let fps = doc_fingerprints(&t);
        if self.val_hashes.contains(&fps[0])
            || self.val_hashes.contains(&fps[1])
            || self.val_hashes.contains(&fps[2])
        {
            self.val_blocked += 1;
            return 0;
        }
        if self.seen.contains(&fps[0]) || self.seen.contains(&fps[1]) {
            self.dup_skipped += 1;
            return 0;
        }
        self.seen.insert(fps[0]);
        self.seen.insert(fps[1]);

        let nb = (t.len() + 2) as u32;
        let b_idx = self.rng.gen_range(self.bucket_writers.len());
        let w = &mut self.bucket_writers[b_idx];
        if w.write_all(&nb.to_le_bytes()).is_err()
            || w.write_all(t.as_bytes()).is_err()
            || w.write_all(b"\n\n").is_err()
        {
            return 0;
        }

        let nb_u64 = nb as u64;
        self.total_docs += 1;
        self.total_bytes += nb_u64;
        let ds = self.domain_stats.entry(domain.to_string()).or_default();
        ds.train_docs += 1;
        ds.train_bytes += nb_u64;
        let ss = self.source_stats.entry(source_key.to_string()).or_default();
        ss.docs += 1;
        ss.bytes += nb_u64;
        nb_u64
    }

    /// Flush buckets, free dedup sets, shuffle bucket-by-bucket into `out_path`,
    /// verify zero NULs + valid UTF-8, and return `(written_bytes, written_docs, full_sha256_hex)`.
    pub fn finalize_shuffled_utf8(
        mut self,
        out_path: &Path,
        shuffle_seed: u64,
    ) -> io::Result<(u64, u64, String)> {
        for mut w in self.bucket_writers.drain(..) {
            w.flush()?;
        }
        self.seen.clear();
        self.seen.shrink_to_fit();
        self.val_hashes.clear();
        self.val_hashes.shrink_to_fit();

        if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        let tmp = PathBuf::from(format!("{}.tmp.{}", out_path.display(), std::process::id()));
        let mut shuf_rng = SplitMix64::new(shuffle_seed);
        let mut order: Vec<usize> = (0..self.bucket_paths.len()).collect();
        shuf_rng.shuffle(&mut order);

        let mut sha = Sha256Hasher::new();
        let mut written_bytes = 0u64;
        let mut written_docs = 0u64;
        {
            let mut out_f = BufWriter::with_capacity(8 * 1024 * 1024, File::create(&tmp)?);
            for bi in order {
                let bp = &self.bucket_paths[bi];
                let raw = fs::read(bp)?;
                let mut recs: Vec<(usize, usize)> = Vec::new();
                let mut pos = 0usize;
                while pos + 4 <= raw.len() {
                    let rlen =
                        u32::from_le_bytes([raw[pos], raw[pos + 1], raw[pos + 2], raw[pos + 3]])
                            as usize;
                    pos += 4;
                    if pos + rlen > raw.len() {
                        break;
                    }
                    recs.push((pos, pos + rlen));
                    pos += rlen;
                }
                shuf_rng.shuffle(&mut recs);
                for (s, e) in recs {
                    let slice = &raw[s..e];
                    if slice.contains(&0) || std::str::from_utf8(slice).is_err() {
                        return Err(io::Error::new(
                            io::ErrorKind::InvalidData,
                            "non-UTF8 or NUL byte found while finalizing corpus",
                        ));
                    }
                    out_f.write_all(slice)?;
                    sha.update(slice);
                    written_bytes += slice.len() as u64;
                    written_docs += 1;
                }
                let _ = fs::remove_file(bp);
            }
            out_f.flush()?;
        }
        fs::rename(&tmp, out_path)?;
        Ok((written_bytes, written_docs, hex_encode(&sha.finalize())))
    }
}

/// Index validation decontamination hashes from a list of `\n\n`-delimited `.utf8` files.
pub fn index_utf8_val_hashes(paths: &[PathBuf]) -> HashSet<u64> {
    let mut hashes = HashSet::new();
    for vp in paths {
        if let Ok(raw) = fs::read_to_string(vp) {
            for doc in raw.split("\n\n") {
                let d = doc.trim();
                if d.chars().count() >= 40 {
                    for fp in doc_fingerprints(d) {
                        hashes.insert(fp);
                    }
                }
            }
        }
    }
    hashes
}

/// Write UTF-8 chunks atomically, verifying no NUL bytes and returning `(bytes, sha256_hex)`.
pub fn write_verified_utf8(dst: &Path, chunks: &[String]) -> io::Result<(u64, String)> {
    if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let tmp = PathBuf::from(format!("{}.tmp.{}", dst.display(), std::process::id()));
    let mut sha = Sha256Hasher::new();
    let mut total = 0u64;
    {
        let mut w = BufWriter::with_capacity(4 * 1024 * 1024, File::create(&tmp)?);
        for c in chunks {
            let b = c.as_bytes();
            if b.contains(&0) {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "NUL byte detected in UTF-8 corpus",
                ));
            }
            w.write_all(b)?;
            sha.update(b);
            total += b.len() as u64;
        }
        w.flush()?;
    }
    fs::rename(&tmp, dst)?;
    Ok((total, hex_encode(&sha.finalize())))
}

/// Stream `\n\n`-delimited documents from a potentially multi-GiB UTF-8 file without reading it all into RAM.
pub fn for_each_utf8_doc<F>(path: &Path, mut f: F) -> io::Result<()>
where
    F: FnMut(&str) -> bool,
{
    let file = File::open(path)?;
    let mut reader = BufReader::with_capacity(8 * 1024 * 1024, file);
    let mut buf = vec![0u8; 8 * 1024 * 1024];
    let mut carry = String::new();
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            let trimmed = carry.trim();
            if !trimmed.is_empty() {
                let _ = f(trimmed);
            }
            break;
        }
        carry.push_str(&String::from_utf8_lossy(&buf[..n]));
        let mut start = 0usize;
        while let Some(rel) = carry[start..].find("\n\n") {
            let doc = carry[start..start + rel].trim();
            start += rel + 2;
            if !doc.is_empty() && !f(doc) {
                return Ok(());
            }
        }
        if start > 0 {
            carry.drain(..start);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_html_unescape_and_fullwidth() {
        assert_eq!(
            html_unescape("A &amp; B &lt;3&gt; &#65; &#x42;"),
            "A & B <3> A B"
        );
        assert_eq!(normalize_fullwidth_ascii("ＡＢＣ１２３ｘｙｚ"), "ABC123xyz");
        assert!(has_repeat_char("aaaaa", 5));
        assert!(!has_repeat_char("aaaab", 5));
        assert!(has_simplified_zh("他们在这里"));
        assert!(!has_simplified_zh("日本語の自然な文章です。"));
    }

    #[test]
    fn test_streaming_bucket_shuffler_roundtrip() {
        let dir = std::env::temp_dir().join(format!("galois_bkt_test_{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        let bkt_dir = dir.join("buckets");
        let out_p = dir.join("shuffled.utf8");

        let blocked_doc = "Validation blocked document that must not enter train output at all.";
        let mut val_hashes = HashSet::new();
        for fp in doc_fingerprints(blocked_doc) {
            val_hashes.insert(fp);
        }

        let mut shuf =
            StreamingBucketShuffler::new(val_hashes, &bkt_dir, &["dom_a"], 42, 4).unwrap();
        assert_eq!(shuf.try_accept(blocked_doc, "dom_a", "src"), 0);
        assert_eq!(shuf.val_blocked, 1);
        assert!(shuf.try_accept("First clean document.", "dom_a", "src") > 0);
        assert_eq!(shuf.try_accept("First clean document.", "dom_a", "src"), 0);
        assert_eq!(shuf.dup_skipped, 1);
        assert!(shuf.try_accept("Second clean document.", "dom_a", "src") > 0);

        let (bytes, docs, sha) = shuf.finalize_shuffled_utf8(&out_p, 99).unwrap();
        assert_eq!(docs, 2);
        assert_eq!(bytes as usize, fs::read(&out_p).unwrap().len());
        assert_eq!(sha.len(), 64);

        let content = fs::read_to_string(&out_p).unwrap();
        assert!(content.contains("First clean document."));
        assert!(content.contains("Second clean document."));
        assert!(!content.contains("Validation blocked"));

        let _ = fs::remove_dir_all(&dir);
    }
}
