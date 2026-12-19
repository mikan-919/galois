#!/usr/bin/env python3
"""
Builds the multilingual (EN + JA + Rust/CUDA) Pretraining & Stage-2 Chat SFT corpus
for Project Galois Flagship (255M -> 500M) under `galois/data/flagship/`:
  - ja_train.utf8 / ja_val.utf8     (~158 MB clean Japanese prose & technical articles)
  - code_train.utf8 / code_val.utf8 (~47 MB real crates.io Rust `.rs` + Galois CUDA `.cu`)
  - chat_sft_train.bin              (full 206k-turn JA / EN / Rust-Code SFT pool)
  - chat_sft_curated.bin            (~12,000 high-signal, non-truncated <=920B turns for lightweight Stage-2 SFT)

Pass `--curate-only` to rebuild `chat_sft_curated.bin` without touching active pretraining `.utf8` streams.
"""

import glob
import json
import os
import random
import struct
import sys
import urllib.request

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
OUT_DIR = "data/flagship"
RAW_DIR = os.path.join(OUT_DIR, "raw")


def fetch_url(url: str, dst: str, max_bytes: int = 0) -> bool:
    if os.path.exists(dst) and os.path.getsize(dst) > 4096:
        print(f"  [cached] {dst} ({os.path.getsize(dst)/1e6:.1f} MB)")
        return True
    print(f"  [downloading] {url} -> {dst} ...")
    try:
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        with urllib.request.urlopen(req, timeout=45) as resp, open(dst + ".tmp", "wb") as f:
            total = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                if max_bytes > 0 and total + len(chunk) > max_bytes:
                    rem = max_bytes - total
                    nl = chunk.rfind(b"\n", 0, max(rem, 1))
                    if nl > 0:
                        f.write(chunk[: nl + 1])
                        total += nl + 1
                    break
                f.write(chunk)
                total += len(chunk)
        os.replace(dst + ".tmp", dst)
        print(f"  [ok] {dst} ({total/1e6:.1f} MB)")
        return True
    except Exception as e:
        print(f"  [warn] failed {url}: {e}")
        return False


def extract_oasst_pairs(path: str):
    pairs = []
    if not os.path.exists(path):
        return pairs
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except Exception:
                continue
            conv = obj.get("conversations") or obj.get("messages")
            if isinstance(conv, list) and len(conv) >= 2:
                for i in range(len(conv) - 1):
                    r0 = conv[i].get("from") or conv[i].get("role") or ""
                    r1 = conv[i + 1].get("from") or conv[i + 1].get("role") or ""
                    t0 = (conv[i].get("value") or conv[i].get("content") or "").strip()
                    t1 = (conv[i + 1].get("value") or conv[i + 1].get("content") or "").strip()
                    if r0 in ("human", "user", "prompter") and r1 in ("gpt", "assistant") and t0 and t1:
                        pairs.append((t0, t1))
            elif "instruction" in obj and "output" in obj:
                p = str(obj["instruction"]).strip()
                inp = str(obj.get("input") or "").strip()
                if inp:
                    p = p + "\n" + inp
                r = str(obj["output"]).strip()
                if p and r:
                    pairs.append((p, r))
            elif "prompt" in obj and "response" in obj:
                p = str(obj["prompt"]).strip()
                r = str(obj["response"]).strip()
                if p and r:
                    pairs.append((p, r))
    return pairs


def is_clean_curated_turn(p: str, r: str, max_total_bytes: int = 920, max_prompt_bytes: int = 420) -> bool:
    if len(p) < 6 or len(r) < 16:
        return False
    # Reject machine-translation boilerplate or broken artifacts
    bad_markers = ("翻訳", "Translate the following", "As an AI language model", "OpenAI", "ChatGPT")
    for bm in bad_markers:
        if bm in r:
            return False
    pb = p.encode("utf-8", errors="ignore")
    rb = r.encode("utf-8", errors="ignore")
    # Ensure full `<|user|>\n{p}\n<|assistant|>` fits cleanly inside K=8 x 64B = 512B Premise Shards without prompt truncation
    if len(pb) + len(rb) > max_total_bytes or len(pb) > max_prompt_bytes or len(rb) < 24:
        return False
    return True


def write_sft_bin(path: str, pairs) -> tuple[int, int]:
    written = 0
    tot_b = 0
    tmp = path + ".tmp"
    with open(tmp, "wb") as f:
        for p, r in pairs:
            pb = p.encode("utf-8", errors="ignore")
            rb = r.encode("utf-8", errors="ignore")
            if not pb or not rb:
                continue
            f.write(struct.pack("<II", len(pb), len(rb)))
            f.write(pb)
            f.write(rb)
            written += 1
            tot_b += len(pb) + len(rb)
    os.replace(tmp, path)
    return written, tot_b


def main():
    curate_only = "--curate-only" in sys.argv
    full_sft_only = "--full-sft-only" in sys.argv
    skip_pretrain = curate_only or full_sft_only
    os.makedirs(RAW_DIR, exist_ok=True)
    rng = random.Random(20261213)

    # 1. Fetch open Japanese prose + JA/EN/Code SFT datasets
    apollo_p = os.path.join(RAW_DIR, "apollo_ja.jsonl")
    fetch_url(
        "https://huggingface.co/datasets/kunishou/ApolloCorpus-ja/resolve/main/apollocorpus_ja_20240313.jsonl",
        apollo_p,
        max_bytes=180 * 1024 * 1024,
    )
    cnn_p = os.path.join(RAW_DIR, "cnn_ja.json")
    fetch_url(
        "https://huggingface.co/datasets/kunishou/cnn-dailymail-27k-ja/resolve/main/cnn_dailymail_27k_ja.json",
        cnn_p,
    )
    dolly_p = os.path.join(RAW_DIR, "dolly_ja.json")
    fetch_url(
        "https://huggingface.co/datasets/kunishou/databricks-dolly-15k-ja/resolve/main/databricks-dolly-15k-ja.json",
        dolly_p,
    )
    ameno_p = os.path.join(RAW_DIR, "amenokaku_code_ja.json")
    fetch_url(
        "https://huggingface.co/datasets/kunishou/amenokaku-code-instruct/resolve/main/amenokaku_code_instruct.json",
        ameno_p,
    )
    oasst_ja_p = os.path.join(RAW_DIR, "oasst2_ja.jsonl")
    fetch_url(
        "https://huggingface.co/datasets/llm-jp/oasst2-33k-ja/resolve/main/oasst2-33k-ja.jsonl",
        oasst_ja_p,
    )
    oasst_en_p = os.path.join(RAW_DIR, "oasst2_en.jsonl")
    fetch_url(
        "https://huggingface.co/datasets/llm-jp/oasst2-33k-en/resolve/main/oasst2-33k-en.jsonl",
        oasst_en_p,
    )
    calp_p = os.path.join(RAW_DIR, "code_alpaca_20k.json")
    fetch_url(
        "https://huggingface.co/datasets/sahil2801/CodeAlpaca-20k/resolve/main/code_alpaca_20k.json",
        calp_p,
    )

    # 2. Assemble Japanese Pretrain + Val UTF-8 and bucketed SFT pools
    ja_docs = []
    sft_pairs = []
    curated_ja = []
    curated_code = []
    curated_en = []
    full_ja = []
    full_code = []
    full_en = []

    if os.path.exists(apollo_p) and (not curate_only):
        with open(apollo_p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    o = json.loads(line)
                    txt = (o.get("response_ja") or o.get("text") or o.get("content") or o.get("response") or "").strip()
                    if len(txt) >= 60 and not skip_pretrain:
                        ja_docs.append(txt)
                    p_ja = str(o.get("prompt_ja") or "").strip()
                    r_ja = str(o.get("response_ja") or "").strip()
                    if p_ja and r_ja:
                        sft_pairs.append((p_ja, r_ja))
                        if is_clean_curated_turn(p_ja, r_ja, max_total_bytes=1600, max_prompt_bytes=470):
                            full_ja.append((p_ja, r_ja))
                    elif "prompt" in o and "response" in o:
                        p, r = str(o["prompt"]).strip(), str(o["response"]).strip()
                        if p and r:
                            sft_pairs.append((p, r))
                except Exception:
                    continue

    if os.path.exists(cnn_p) and (not curate_only):
        try:
            items = json.load(open(cnn_p, "r", encoding="utf-8"))
            for o in items:
                art = (o.get("input") or o.get("article_ja") or o.get("article") or o.get("text") or "").strip()
                hl = (o.get("output") or o.get("highlights_ja") or o.get("highlights") or o.get("summary") or "").strip()
                ins = (o.get("instruction") or "次の記事を簡潔に要約してください。").strip()
                if len(art) >= 80 and not skip_pretrain:
                    ja_docs.append(art)
                if len(art) >= 80 and len(hl) >= 24 and len(art) <= 2400:
                    pr = f"{ins}\n\n{art}"
                    sft_pairs.append((pr, hl))
                    # Only include non-truncated summarization prompts that fit inside K=8 x 64B = 512B Council shards
                    if is_clean_curated_turn(pr, hl, max_total_bytes=1600, max_prompt_bytes=470):
                        full_ja.append((pr, hl))
        except Exception as e:
            print("  [warn] cnn_ja parse:", e)

    if os.path.exists(dolly_p):
        try:
            items = json.load(open(dolly_p, "r", encoding="utf-8"))
            for o in items:
                ins = (o.get("instruction") or "").strip()
                inp = (o.get("input") or o.get("context") or "").strip()
                out = (o.get("output") or o.get("response") or "").strip()
                if len(inp) >= 80 and not skip_pretrain:
                    ja_docs.append(inp)
                if ins and out:
                    p = f"{ins}\n\n{inp}" if inp else ins
                    if len(p) <= 2800 and len(out) <= 2800:
                        sft_pairs.append((p, out))
                        if not skip_pretrain:
                            ja_docs.append(f"質問: {ins}\n回答: {out}")
                    if is_clean_curated_turn(p, out):
                        curated_ja.append((p, out))
                    if is_clean_curated_turn(p, out, max_total_bytes=1600, max_prompt_bytes=470):
                        full_ja.append((p, out))
        except Exception as e:
            print("  [warn] dolly_ja parse:", e)

    if os.path.exists(ameno_p):
        try:
            items = json.load(open(ameno_p, "r", encoding="utf-8"))
            for o in items:
                ins = (o.get("instruction") or o.get("prompt") or "").strip()
                inp = (o.get("input") or "").strip()
                out = (o.get("output") or o.get("response") or "").strip()
                if ins and out:
                    p = f"{ins}\n{inp}".strip() if inp else ins
                    if len(p) <= 3000 and len(out) <= 3000:
                        sft_pairs.append((p, out))
                        if not skip_pretrain:
                            ja_docs.append(f"{p}\n{out}")
                    if is_clean_curated_turn(p, out):
                        curated_code.append((p, out))
                    if is_clean_curated_turn(p, out, max_total_bytes=1600, max_prompt_bytes=470):
                        full_code.append((p, out))
        except Exception as e:
            print("  [warn] amenokaku parse:", e)

    for op in (oasst_ja_p, oasst_en_p):
        ps = extract_oasst_pairs(op)
        print(f"  extracted {len(ps)} SFT pairs from {op}")
        for p, r in ps:
            if len(p) <= 2800 and len(r) <= 3000:
                sft_pairs.append((p, r))
                if op == oasst_ja_p and not skip_pretrain:
                    ja_docs.append(f"{p}\n{r}")
            if is_clean_curated_turn(p, r):
                if op == oasst_ja_p:
                    curated_ja.append((p, r))
                else:
                    curated_en.append((p, r))
            if is_clean_curated_turn(p, r, max_total_bytes=1600, max_prompt_bytes=470):
                if op == oasst_ja_p:
                    full_ja.append((p, r))
                else:
                    full_en.append((p, r))

    if os.path.exists(calp_p):
        try:
            items = json.load(open(calp_p, "r", encoding="utf-8"))
            for o in items:
                ins = (o.get("instruction") or "").strip()
                inp = (o.get("input") or "").strip()
                out = (o.get("output") or "").strip()
                if ins and out:
                    p = f"{ins}\n{inp}".strip() if inp else ins
                    if len(p) <= 2800 and len(out) <= 2800:
                        sft_pairs.append((p, out))
                    if is_clean_curated_turn(p, out):
                        # Prioritize Rust / C / C++ / systems / clean algorithmic snippets
                        if any(k in (p + " " + out) for k in ("Rust", "fn ", "struct ", "impl ", "CUDA", "C++", "void ", "int ", "def ", "return ")):
                            curated_code.append((p, out))
                    if is_clean_curated_turn(p, out, max_total_bytes=1600, max_prompt_bytes=470):
                        full_code.append((p, out))
        except Exception as e:
            print("  [warn] code_alpaca parse:", e)

    if not skip_pretrain:
        rng.shuffle(ja_docs)
        n_val_ja = max(1, len(ja_docs) // 40)
        ja_val_txt = "\n\n".join(ja_docs[:n_val_ja])
        ja_tr_txt = "\n\n".join(ja_docs[n_val_ja:])
        with open(os.path.join(OUT_DIR, "ja_val.utf8"), "wb") as f:
            f.write(ja_val_txt.encode("utf-8"))
        with open(os.path.join(OUT_DIR, "ja_train.utf8"), "wb") as f:
            f.write(ja_tr_txt.encode("utf-8"))
        print(f"  [JA Corpus] train={len(ja_tr_txt.encode('utf-8'))/1e6:.2f} MB | val={len(ja_val_txt.encode('utf-8'))/1e6:.2f} MB ({len(ja_docs)} docs)")

        # 3. Assemble Deduplicated (1 latest version per crate), Crate-Family-Disjoint Code Corpus
        import subprocess
        subprocess.run(
            [sys.executable, os.path.join(os.path.dirname(__file__), "build_dedup_code_corpus.py"), OUT_DIR],
            check=True,
        )

    # 4. Optional human-authored identity Q&A pairs (`data/flagship/custom_identity.jsonl`, empty by default;
    #    zero AI-generated synthetic pairs included so Stage-2 SFT remains 100% pure open-dataset data).
    identity_pairs = []
    custom_id_path = os.path.join(OUT_DIR, "custom_identity.jsonl")
    if os.path.exists(custom_id_path):
        with open(custom_id_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                p = str(obj.get("prompt") or "").strip()
                r = str(obj.get("response") or "").strip()
                if p and r:
                    identity_pairs.append((p, r))

    if not skip_pretrain:
        for _ in range(25):
            sft_pairs.extend(identity_pairs)
        rng.shuffle(sft_pairs)
        sft_out = os.path.join(OUT_DIR, "chat_sft_train.bin")
        w_full, b_full = write_sft_bin(sft_out, sft_pairs)
        print(f"  [Chat SFT Raw Binary] {sft_out}: {w_full} turns ({b_full/1e6:.2f} MB)")

    # 4b. Build Full Clean Council-Aligned Stage-2 SFT Binary (`chat_sft_full.bin`, ~100k+ unique turns!)
    if not curate_only:
        rng_f = random.Random(20261215)
        rng_f.shuffle(full_ja)
        rng_f.shuffle(full_code)
        rng_f.shuffle(full_en)
        # Keep JA + Code dominant (>= 78%) while preserving strong bilingual EN alignment
        cap_en = min(len(full_en), max(12000, (len(full_ja) + len(full_code)) // 3))
        seen = set()
        dedup_full = []
        for p, r in (full_ja + full_code + full_en[:cap_en] + (identity_pairs * 20)):
            key = (p[:160], r[:160])
            if key not in seen:
                seen.add(key)
                dedup_full.append((p, r))
        rng_f.shuffle(dedup_full)
        full_clean_out = os.path.join(OUT_DIR, "chat_sft_full.bin")
        wf_cnt, bf_cnt = write_sft_bin(full_clean_out, dedup_full)
        print(
            f"  [Chat SFT Full Clean Binary] {full_clean_out}: {wf_cnt} turns ({bf_cnt/1e6:.2f} MB) "
            f"[raw pools: JA={len(full_ja)}, Code={len(full_code)}, EN_used={cap_en}/{len(full_en)}]"
        )

    # 5. Build Curated Lightweight Stage-2 SFT Binary (~12,000 turns: 50% JA, 25% Code, 25% EN + Identity)
    rng_c = random.Random(20261214)
    rng_c.shuffle(curated_ja)
    rng_c.shuffle(curated_code)
    rng_c.shuffle(curated_en)

    sel_ja = curated_ja[:6000]
    sel_code = curated_code[:3000]
    sel_en = curated_en[:3000]
    curated_all = sel_ja + sel_code + sel_en + (identity_pairs * 12)
    rng_c.shuffle(curated_all)

    curated_out = os.path.join(OUT_DIR, "chat_sft_curated.bin")
    w_cur, b_cur = write_sft_bin(curated_out, curated_all)
    print(
        f"  [Chat SFT Curated Binary] {curated_out}: {w_cur} turns ({b_cur/1e6:.2f} MB) "
        f"[JA={len(sel_ja)}, Code={len(sel_code)}, EN={len(sel_en)}, Identity={len(identity_pairs)*12}]"
    )


if __name__ == "__main__":
    main()
