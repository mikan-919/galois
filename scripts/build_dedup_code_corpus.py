#!/usr/bin/env python3
"""
Build strictly deduplicated (1 latest version per crate), crate-family-disjoint
Code train/val corpora (`code_train.utf8` & `code_val.utf8`) with balanced per-crate
caps so evaluation spans >100 independent crates with zero cross-version or
sibling-crate leakage. Updates `/tmp/spin_rope_unified/` (used by Spin-RoPE & RC-Muon Rev 7).
"""
import glob
import hashlib
import os
import random
import re
import sys


def parse_ver(vstr: str):
    main_pre = vstr.split("-", 1)
    parts = []
    for tok in re.split(r"[.+]", main_pre[0]):
        if tok.isdigit():
            parts.append((1, int(tok)))
        else:
            parts.append((0, tok))
    is_release = 1 if len(main_pre) == 1 else 0
    return (parts, is_release, vstr)


def crate_family_key(cname: str) -> str:
    root = re.split(r"[-_]", cname.lower())[0]
    return root if len(root) >= 3 else cname.lower()


def is_clean_source(txt: str) -> bool:
    if not (240 <= len(txt) <= 96_000):
        return False
    # Exclude giant auto-generated numeric/constant tables with low lexical structure
    lines = txt.splitlines()
    if not lines:
        return False
    avg_line = len(txt) / len(lines)
    if avg_line > 180:
        return False
    return True


def main():
    out_dir = sys.argv[1] if len(sys.argv) > 1 else "/tmp/spin_rope_unified"
    os.makedirs(out_dir, exist_ok=True)

    cargo_src = os.path.expanduser("~/.cargo/registry/src")
    by_crate = {}
    for reg in sorted(os.listdir(cargo_src)):
        reg_p = os.path.join(cargo_src, reg)
        if not os.path.isdir(reg_p):
            continue
        for entry in sorted(os.listdir(reg_p)):
            ep = os.path.join(reg_p, entry)
            if not os.path.isdir(ep):
                continue
            m = re.match(r"^(.+)-(\d+\..+)$", entry)
            cname, cver = (m.group(1), m.group(2)) if m else (entry, "0.0.0")
            by_crate.setdefault(cname, []).append((parse_ver(cver), entry, ep))

    total_dirs = sum(len(v) for v in by_crate.values())
    multi_ver = sum(1 for v in by_crate.values() if len(v) > 1)

    # 1. Keep strictly ONE version (latest semver) per crate name, and deduplicate exact normalized file hashes
    seen_norm_sha = set()
    families = {}  # family_key -> list of (cname, chosen_dir, [(rel_path, bytes_utf8)])

    for cname in sorted(by_crate.keys()):
        vers_sorted = sorted(by_crate[cname], key=lambda x: x[0])
        _, chosen_entry, chosen_path = vers_sorted[-1]
        c_files = []
        for root, dirs, files in os.walk(chosen_path):
            dirs.sort()
            # Skip vendored tests/benches fixtures or target dirs
            rel_root = os.path.relpath(root, chosen_path)
            if any(seg in ("target", ".git", "vendor") for seg in rel_root.split(os.sep)):
                continue
            for fn in sorted(files):
                if not fn.endswith(".rs"):
                    continue
                fp = os.path.join(root, fn)
                try:
                    txt = open(fp, "r", encoding="utf-8").read()
                except Exception:
                    continue
                if not is_clean_source(txt):
                    continue
                norm = re.sub(r"\s+", " ", txt).strip().encode("utf-8")
                h = hashlib.sha256(norm).digest()
                if h in seen_norm_sha:
                    continue
                seen_norm_sha.add(h)
                c_files.append((os.path.relpath(fp, chosen_path), txt))
        if c_files:
            fam = crate_family_key(cname)
            families.setdefault(fam, []).append((cname, chosen_entry, c_files))

    # Deterministically shuffle families and assign ~18% of families to Val, ~82% to Train
    rng = random.Random(20261216)
    fam_keys = sorted(families.keys())
    rng.shuffle(fam_keys)

    n_val_fam = max(90, int(len(fam_keys) * 0.18))
    val_fams = set(fam_keys[:n_val_fam])
    train_fams = set(fam_keys[n_val_fam:])
    assert val_fams.isdisjoint(train_fams)

    # Cap bytes per crate so both Train (24-28 MiB) and Val (~4.0 MiB) span hundreds/dozens of distinct crates evenly
    VAL_CRATE_CAP = 48 * 1024       # 48 KiB max per crate in Val -> ~110+ distinct crates in ~4 MiB!
    TRAIN_CRATE_CAP = 160 * 1024    # 160 KiB max per crate in Train -> ~450+ distinct crates in ~26 MiB!

    val_docs = []
    val_crates_used = set()
    for fam in sorted(val_fams):
        for cname, _, c_files in families[fam]:
            files_shuf = list(c_files)
            rng.shuffle(files_shuf)
            used_b = 0
            for _, txt in files_shuf:
                tb = len(txt.encode("utf-8"))
                if used_b > 0 and used_b + tb > VAL_CRATE_CAP:
                    continue
                val_docs.append((cname, txt))
                val_crates_used.add(cname)
                used_b += tb
                if used_b >= VAL_CRATE_CAP:
                    break

    train_docs = []
    train_crates_used = set()
    for fam in sorted(train_fams):
        for cname, _, c_files in families[fam]:
            files_shuf = list(c_files)
            rng.shuffle(files_shuf)
            used_b = 0
            for _, txt in files_shuf:
                tb = len(txt.encode("utf-8"))
                if used_b > 0 and used_b + tb > TRAIN_CRATE_CAP:
                    continue
                train_docs.append((cname, txt))
                train_crates_used.add(cname)
                used_b += tb
                if used_b >= TRAIN_CRATE_CAP:
                    break

    # Add public Galois CUDA kernels (`.cu` / `.cuh` ONLY) strictly to Train (never Val!)
    cu_added = 0
    cu_globs = (
        glob.glob("kernels/*.cu")
        + glob.glob("kernels/*.cuh")
        + glob.glob("kernels/00/**/*.cu", recursive=True)
        + glob.glob("kernels/00/**/*.cuh", recursive=True)
        + glob.glob("kernels/01/**/*.cu", recursive=True)
        + glob.glob("kernels/01/**/*.cuh", recursive=True)
    )
    for fp in sorted(set(cu_globs)):
        try:
            txt = open(fp, "r", encoding="utf-8").read()
            if 240 <= len(txt) <= 96_000:
                norm = re.sub(r"\s+", " ", txt).strip().encode("utf-8")
                h = hashlib.sha256(norm).digest()
                if h not in seen_norm_sha:
                    seen_norm_sha.add(h)
                    train_docs.append(("galois_cuda_kernels", txt))
                    cu_added += 1
        except Exception:
            pass

    rng.shuffle(val_docs)
    rng.shuffle(train_docs)

    # Target ~4.0 MiB Val and ~26.0 MiB Train
    val_chunks = []
    val_b = 0
    val_crates_final = set()
    for cname, txt in val_docs:
        b = txt.encode("utf-8")
        val_chunks.append(b)
        val_crates_final.add(cname)
        val_b += len(b) + 2
        if val_b >= 4 * 1024 * 1024:
            break

    train_chunks = []
    train_b = 0
    train_crates_final = set()
    for cname, txt in train_docs:
        b = txt.encode("utf-8")
        train_chunks.append(b)
        train_crates_final.add(cname)
        train_b += len(b) + 2
        if train_b >= 26 * 1024 * 1024:
            break

    assert val_crates_final.isdisjoint(train_crates_final), "Crate leak detected!"
    val_fams_final = {crate_family_key(c) for c in val_crates_final}
    train_fams_final = {crate_family_key(c) for c in train_crates_final}
    assert val_fams_final.isdisjoint(train_fams_final), "Crate-family leak detected!"

    val_bytes = b"\n\n".join(val_chunks)
    train_bytes = b"\n\n".join(train_chunks)

    # Audit exact 256-byte window overlap between train_bytes and val_bytes
    train_set = set()
    for off in range(0, len(train_bytes) - 256, 128):
        train_set.add(hashlib.blake2b(train_bytes[off:off + 256], digest_size=16).digest())
    dup_wins = 0
    tot_wins = 0
    for off in range(0, len(val_bytes) - 256, 128):
        tot_wins += 1
        if hashlib.blake2b(val_bytes[off:off + 256], digest_size=16).digest() in train_set:
            dup_wins += 1

    val_path = os.path.join(out_dir, "code_val.utf8")
    tr_path = os.path.join(out_dir, "code_train.utf8")
    with open(val_path, "wb") as f:
        f.write(val_bytes)
    with open(tr_path, "wb") as f:
        f.write(train_bytes)

    print(f"[DEDUP CODE CORPUS READY] out_dir={out_dir}")
    print(f"  Cargo registry dirs scanned : {total_dirs} -> {len(by_crate)} unique crates ({multi_ver} multi-version crates deduplicated to 1 latest version)")
    print(f"  Distinct crate families     : {len(fam_keys)} total -> {len(train_fams_final)} train families ({len(train_crates_final)} crates + {cu_added} CUDA files) vs {len(val_fams_final)} val families ({len(val_crates_final)} crates)")
    print(f"  code_train.utf8             : {len(train_bytes):,} B ({len(train_bytes)/(1024*1024):.2f} MiB, {len(train_chunks)} files)")
    print(f"  code_val.utf8               : {len(val_bytes):,} B ({len(val_bytes)/(1024*1024):.2f} MiB, {len(val_chunks)} files)")
    print(f"  Crate/family overlap        : 0 crates, 0 families")
    print(f"  Exact 256-B window overlap  : {dup_wins} / {tot_wins} ({100.0 * dup_wins / max(1, tot_wins):.4f}%)")


if __name__ == "__main__":
    main()
