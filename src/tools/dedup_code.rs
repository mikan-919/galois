//! Pure-Rust crate-family-disjoint Rust/CUDA code corpus builder (`0` external crates).
//!
//! Replaces `scripts/build_dedup_code_corpus.py`. Scans `~/.cargo/registry/src`, keeps strictly
//! one latest semver per crate, deduplicates normalized file SHA-256 hashes, splits crate families
//! disjointly (~18% Val / ~82% Train), appends public `kernels/{00,01}/*.{cu,cuh}` to Train only,
//! and audits exact 256-byte window overlap.

use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::shared::sha256::{hash128_bytes, norm_hash64, SplitMix64};

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum VerPart {
    Text(String),
    Num(u64),
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct SemVerKey {
    parts: Vec<VerPart>,
    is_release: u8,
    raw: String,
}

fn parse_ver(vstr: &str) -> SemVerKey {
    let (main, is_release) = match vstr.split_once('-') {
        Some((m, _)) => (m, 0u8),
        None => (vstr, 1u8),
    };
    let parts = main
        .split(['.', '+'])
        .map(|tok| match tok.parse::<u64>() {
            Ok(n) => VerPart::Num(n),
            Err(_) => VerPart::Text(tok.to_string()),
        })
        .collect();
    SemVerKey {
        parts,
        is_release,
        raw: vstr.to_string(),
    }
}

fn split_crate_entry(entry: &str) -> (String, String) {
    // Match `^(.+)-(\d+\..+)$` from the right so hyphenated crate names split cleanly.
    for (idx, _) in entry.rmatch_indices('-') {
        let ver = &entry[idx + 1..];
        let mut chars = ver.chars();
        if chars.next().is_some_and(|c| c.is_ascii_digit()) && ver.contains('.') {
            return (entry[..idx].to_string(), ver.to_string());
        }
    }
    (entry.to_string(), "0.0.0".to_string())
}

fn crate_family_key(cname: &str) -> String {
    let low = cname.to_ascii_lowercase();
    let root = low.split(['-', '_']).next().unwrap_or(&low);
    if root.len() >= 3 {
        root.to_string()
    } else {
        low
    }
}

fn is_clean_source(txt: &str) -> bool {
    let len = txt.len();
    if !(240..=96_000).contains(&len) {
        return false;
    }
    let n_lines = txt.lines().count();
    if n_lines == 0 {
        return false;
    }
    (len as f64 / n_lines as f64) <= 180.0
}

fn walk_files_sorted(root: &Path, cur: &Path, exts: &[&str], out: &mut Vec<PathBuf>) {
    let Ok(rd) = fs::read_dir(cur) else {
        return;
    };
    let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
    entries.sort_by_key(|e| e.file_name());
    for entry in entries {
        let p = entry.path();
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if p.is_dir() {
            if matches!(name_s.as_ref(), "target" | ".git" | "vendor") {
                continue;
            }
            walk_files_sorted(root, &p, exts, out);
        } else if p.is_file() && exts.iter().any(|ext| name_s.ends_with(ext)) {
            out.push(p);
        }
    }
}

pub fn build_dedup_code_corpus(
    out_dir: &Path,
    cargo_src_override: Option<&Path>,
) -> Result<(), String> {
    fs::create_dir_all(out_dir)
        .map_err(|e| format!("failed to create {}: {}", out_dir.display(), e))?;

    let cargo_src = match cargo_src_override {
        Some(p) => p.to_path_buf(),
        None => {
            let home = env::var("HOME").map_err(|_| "HOME not set".to_string())?;
            PathBuf::from(home).join(".cargo/registry/src")
        }
    };

    let mut by_crate: BTreeMap<String, Vec<(SemVerKey, String, PathBuf)>> = BTreeMap::new();
    if cargo_src.is_dir() {
        let mut regs: Vec<_> = fs::read_dir(&cargo_src)
            .map_err(|e| format!("read_dir {}: {}", cargo_src.display(), e))?
            .filter_map(Result::ok)
            .collect();
        regs.sort_by_key(|e| e.file_name());
        for reg in regs {
            let rp = reg.path();
            if !rp.is_dir() {
                continue;
            }
            let Ok(rd) = fs::read_dir(&rp) else {
                continue;
            };
            let mut entries: Vec<_> = rd.filter_map(Result::ok).collect();
            entries.sort_by_key(|e| e.file_name());
            for entry in entries {
                let ep = entry.path();
                if !ep.is_dir() {
                    continue;
                }
                let ename = entry.file_name().to_string_lossy().into_owned();
                let (cname, cver) = split_crate_entry(&ename);
                by_crate
                    .entry(cname)
                    .or_default()
                    .push((parse_ver(&cver), ename, ep));
            }
        }
    }

    let total_dirs: usize = by_crate.values().map(Vec::len).sum();
    let multi_ver = by_crate.values().filter(|v| v.len() > 1).count();

    let mut seen_norm: HashSet<u64> = HashSet::new();
    let mut families: BTreeMap<String, Vec<(String, Vec<String>)>> = BTreeMap::new();

    for (cname, mut vers) in by_crate {
        vers.sort_by(|a, b| a.0.cmp(&b.0));
        let (_, _, chosen_path) = vers.pop().unwrap();
        let mut rs_files = Vec::new();
        walk_files_sorted(&chosen_path, &chosen_path, &[".rs"], &mut rs_files);
        let mut c_files = Vec::new();
        for fp in rs_files {
            let Ok(txt) = fs::read_to_string(&fp) else {
                continue;
            };
            if !is_clean_source(&txt) {
                continue;
            }
            let h = norm_hash64(&txt);
            if seen_norm.insert(h) {
                c_files.push(txt);
            }
        }
        if !c_files.is_empty() {
            let fam = crate_family_key(&cname);
            families.entry(fam).or_default().push((cname, c_files));
        }
    }

    let mut rng = SplitMix64::new(20261216);
    let mut fam_keys: Vec<String> = families.keys().cloned().collect();
    rng.shuffle(&mut fam_keys);

    let n_val_fam = ((fam_keys.len() as f64 * 0.18) as usize)
        .max(90.min(fam_keys.len() / 2))
        .min(fam_keys.len());
    let val_fams: HashSet<String> = fam_keys[..n_val_fam].iter().cloned().collect();
    let train_fams: HashSet<String> = fam_keys[n_val_fam..].iter().cloned().collect();

    const VAL_CRATE_CAP: usize = 48 * 1024;
    const TRAIN_CRATE_CAP: usize = 160 * 1024;

    let mut val_docs: Vec<(String, String)> = Vec::new();
    let mut sorted_val_fams: Vec<_> = val_fams.iter().cloned().collect();
    sorted_val_fams.sort();
    for fam in sorted_val_fams {
        if let Some(crates) = families.get(&fam) {
            for (cname, files) in crates {
                let mut shuf = files.clone();
                rng.shuffle(&mut shuf);
                let mut used_b = 0usize;
                for txt in shuf {
                    let tb = txt.len();
                    if used_b > 0 && used_b + tb > VAL_CRATE_CAP {
                        continue;
                    }
                    val_docs.push((cname.clone(), txt));
                    used_b += tb;
                    if used_b >= VAL_CRATE_CAP {
                        break;
                    }
                }
            }
        }
    }

    let mut train_docs: Vec<(String, String)> = Vec::new();
    let mut sorted_train_fams: Vec<_> = train_fams.iter().cloned().collect();
    sorted_train_fams.sort();
    for fam in sorted_train_fams {
        if let Some(crates) = families.get(&fam) {
            for (cname, files) in crates {
                let mut shuf = files.clone();
                rng.shuffle(&mut shuf);
                let mut used_b = 0usize;
                for txt in shuf {
                    let tb = txt.len();
                    if used_b > 0 && used_b + tb > TRAIN_CRATE_CAP {
                        continue;
                    }
                    train_docs.push((cname.clone(), txt));
                    used_b += tb;
                    if used_b >= TRAIN_CRATE_CAP {
                        break;
                    }
                }
            }
        }
    }

    // Append public Galois CUDA kernels strictly to Train (never Val)
    let mut cu_added = 0usize;
    let mut cu_files = Vec::new();
    for root in ["kernels/00", "kernels/01"] {
        let p = Path::new(root);
        if p.is_dir() {
            walk_files_sorted(p, p, &[".cu", ".cuh"], &mut cu_files);
        }
    }
    for fp in cu_files {
        if let Ok(txt) = fs::read_to_string(&fp) {
            if (240..=96_000).contains(&txt.len()) {
                let h = norm_hash64(&txt);
                if seen_norm.insert(h) {
                    train_docs.push(("galois_cuda_kernels".to_string(), txt));
                    cu_added += 1;
                }
            }
        }
    }

    rng.shuffle(&mut val_docs);
    rng.shuffle(&mut train_docs);

    let mut val_chunks: Vec<String> = Vec::new();
    let mut val_b = 0usize;
    let mut val_crates_final: HashSet<String> = HashSet::new();
    for (cname, txt) in val_docs {
        val_b += txt.len() + 2;
        val_crates_final.insert(cname);
        val_chunks.push(txt);
        if val_b >= 4 * 1024 * 1024 {
            break;
        }
    }

    let mut train_chunks: Vec<String> = Vec::new();
    let mut train_b = 0usize;
    let mut train_crates_final: HashSet<String> = HashSet::new();
    for (cname, txt) in train_docs {
        train_b += txt.len() + 2;
        train_crates_final.insert(cname);
        train_chunks.push(txt);
        if train_b >= 26 * 1024 * 1024 {
            break;
        }
    }

    if !val_crates_final.is_disjoint(&train_crates_final) {
        return Err("crate leak detected between train and val".to_string());
    }
    let val_fams_final: HashSet<String> = val_crates_final
        .iter()
        .map(|c| crate_family_key(c))
        .collect();
    let train_fams_final: HashSet<String> = train_crates_final
        .iter()
        .map(|c| crate_family_key(c))
        .collect();
    if !val_fams_final.is_disjoint(&train_fams_final) {
        return Err("crate-family leak detected between train and val".to_string());
    }

    let val_bytes = val_chunks.join("\n\n").into_bytes();
    let train_bytes = train_chunks.join("\n\n").into_bytes();

    // Audit exact 256-byte window overlap
    let mut train_win: HashSet<u128> = HashSet::new();
    if train_bytes.len() >= 256 {
        let mut off = 0usize;
        while off + 256 <= train_bytes.len() {
            train_win.insert(hash128_bytes(&train_bytes[off..off + 256]));
            off += 128;
        }
    }
    let mut dup_wins = 0usize;
    let mut tot_wins = 0usize;
    if val_bytes.len() >= 256 {
        let mut off = 0usize;
        while off + 256 <= val_bytes.len() {
            tot_wins += 1;
            if train_win.contains(&hash128_bytes(&val_bytes[off..off + 256])) {
                dup_wins += 1;
            }
            off += 128;
        }
    }

    let val_path = out_dir.join("code_val.utf8");
    let tr_path = out_dir.join("code_train.utf8");
    fs::write(&val_path, &val_bytes).map_err(|e| format!("write {}: {}", val_path.display(), e))?;
    fs::write(&tr_path, &train_bytes).map_err(|e| format!("write {}: {}", tr_path.display(), e))?;

    println!("[DEDUP CODE CORPUS READY] out_dir={}", out_dir.display());
    println!(
        "  Cargo registry dirs scanned : {} ({} multi-version crates deduplicated to 1 latest version)",
        total_dirs, multi_ver
    );
    println!(
        "  Distinct crate families     : {} total -> {} train families ({} crates + {} CUDA files) vs {} val families ({} crates)",
        fam_keys.len(),
        train_fams_final.len(),
        train_crates_final.len(),
        cu_added,
        val_fams_final.len(),
        val_crates_final.len()
    );
    println!(
        "  code_train.utf8             : {} B ({:.2} MiB, {} files)",
        train_bytes.len(),
        train_bytes.len() as f64 / (1024.0 * 1024.0),
        train_chunks.len()
    );
    println!(
        "  code_val.utf8               : {} B ({:.2} MiB, {} files)",
        val_bytes.len(),
        val_bytes.len() as f64 / (1024.0 * 1024.0),
        val_chunks.len()
    );
    println!(
        "  Exact 256-B window overlap  : {} / {} ({:.4}%)",
        dup_wins,
        tot_wins,
        100.0 * (dup_wins as f64) / (tot_wins.max(1) as f64)
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_split_crate_entry_and_semver() {
        assert_eq!(
            split_crate_entry("serde_json-1.0.157"),
            ("serde_json".to_string(), "1.0.157".to_string())
        );
        assert_eq!(
            split_crate_entry("zstd-sys-2.2.0+zstd.1.6.0"),
            ("zstd-sys".to_string(), "2.2.0+zstd.1.6.0".to_string())
        );
        assert!(parse_ver("1.2.10") > parse_ver("1.2.2"));
        assert!(parse_ver("1.0.0") > parse_ver("1.0.0-alpha.1"));
        assert_eq!(crate_family_key("tokio-util"), "tokio");
        assert_eq!(crate_family_key("cc"), "cc");
    }
}
