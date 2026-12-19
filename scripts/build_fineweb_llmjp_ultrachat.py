#!/usr/bin/env python3
"""
Builds the Pure FineWeb + FineWeb-2 + FineWeb-Edu Pretraining Streams and
Pure LLM-jp + UltraChat Stage-2 SFT / Stage-3 DPO Corpora (`data/flagship/`):

Pretraining Streams (zero-copy mmap via `DiskStreamSource`):
  1. `data/flagship/fineweb_train.utf8` + `fineweb_val.utf8`          (`HuggingFaceFW/fineweb` 10BT shard)
  2. `data/flagship/fineweb2_ja_train.utf8` + `fineweb2_ja_val.utf8`  (`HuggingFaceFW/fineweb-2` `jpn_Jpan` train + test)
  3. `data/flagship/fineweb_edu_train.utf8` + `fineweb_edu_val.utf8`  (`HuggingFaceFW/fineweb-edu` 10BT shard)

Stage-2 SFT Corpus (`data/flagship/chat_sft_full.bin` & `chat_sft_curated.bin`):
  Strictly built ONLY from `llm-jp` official SFT datasets + `UltraChat`:
  - `llm-jp/magpie-sft-v1.0`
  - `llm-jp/wizardlm8x22b-logical-math-coding-sft-ja`
  - `llm-jp/oasst2-33k-ja` + `llm-jp/oasst1-21k-ja` + `llm-jp/llm-jp-instructions`
  - `EQUES/japanese_ultrachat_16k`
  - `HuggingFaceH4/ultrachat_200k`
"""

import json
import os
import random
import struct
import pyarrow.parquet as pq

OUT_DIR = "data/flagship"
FW_RAW = "data/fw_uc_raw"
CLEAN_RAW = "data/clean_raw"

BAD_MARKERS = (
    "As an AI language model",
    "I am an AI language model",
    "AI言語モデルとして",
    "言語モデルとして、",
)


def stream_parquet_to_utf8(
    parquet_path: str,
    train_out: str,
    val_out: str | None = None,
    max_train_bytes: int = 4_500_000_000,
    max_val_bytes: int = 12_000_000,
    min_doc_chars: int = 120,
    min_edu_score: float = 0.0,
) -> tuple[int, int, int]:
    pf = pq.ParquetFile(parquet_path)
    cols = ["text"]
    has_score = "score" in pf.schema.names
    if has_score and min_edu_score > 0.0:
        cols.append("score")

    tr_tmp = train_out + ".tmp"
    val_chunks = []
    val_b = 0
    tr_b = 0
    n_docs = 0

    with open(tr_tmp, "wb") as f_tr:
        for batch in pf.iter_batches(batch_size=8192, columns=cols):
            texts = batch["text"].to_pylist()
            scores = batch["score"].to_pylist() if (has_score and min_edu_score > 0.0) else None
            for idx, txt in enumerate(texts):
                if not txt:
                    continue
                if scores is not None and (scores[idx] is None or float(scores[idx]) < min_edu_score):
                    continue
                t = txt.strip()
                if len(t) < min_doc_chars:
                    continue
                n_docs += 1
                b = (t + "\n\n").encode("utf-8", errors="ignore")
                if val_out is not None and (n_docs % 97 == 0) and val_b < max_val_bytes:
                    val_chunks.append(b)
                    val_b += len(b)
                else:
                    f_tr.write(b)
                    tr_b += len(b)
                    if tr_b >= max_train_bytes:
                        break
            if tr_b >= max_train_bytes:
                break

    os.replace(tr_tmp, train_out)
    if val_out is not None:
        v_tmp = val_out + ".tmp"
        with open(v_tmp, "wb") as fv:
            for ch in val_chunks:
                fv.write(ch)
        os.replace(v_tmp, val_out)
    return n_docs, tr_b, val_b


def is_clean_turn(p: str, r: str, max_p_bytes: int = 470, max_r_bytes: int = 1024) -> bool:
    if len(p) < 4 or len(r) < 12:
        return False
    for bm in BAD_MARKERS:
        if bm in r:
            return False
    pb = p.encode("utf-8", errors="ignore")
    rb = r.encode("utf-8", errors="ignore")
    if len(pb) > max_p_bytes or len(rb) < 18 or len(rb) > max_r_bytes:
        return False
    return True


def extract_turns_from_messages(msgs, out_list: list, max_p_bytes: int = 470, max_r_bytes: int = 1024) -> int:
    if not isinstance(msgs, list) or len(msgs) < 2:
        return 0
    added = 0
    norm = []
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role = m.get("role") or m.get("from") or ""
        content = (m.get("content") or m.get("value") or "").strip()
        if not content:
            continue
        if role in ("user", "human", "prompter"):
            norm.append(("user", content))
        elif role in ("assistant", "gpt"):
            norm.append(("assistant", content))

    for i in range(len(norm) - 1):
        if norm[i][0] == "user" and norm[i + 1][0] == "assistant":
            u_cur = norm[i][1]
            a_cur = norm[i + 1][1]
            if i == 0:
                if is_clean_turn(u_cur, a_cur, max_p_bytes, max_r_bytes):
                    out_list.append((u_cur, a_cur))
                    added += 1
            else:
                # Native ChatML multi-turn continuation when 2-turn context fits in K=8 x 64B = 512B Premise Shards!
                if i >= 2 and norm[i - 2][0] == "user" and norm[i - 1][0] == "assistant":
                    multi_p = f"{norm[i - 2][1]}\n<|assistant|>\n{norm[i - 1][1]}\n<|user|>\n{u_cur}"
                    if is_clean_turn(multi_p, a_cur, max_p_bytes, max_r_bytes):
                        out_list.append((multi_p, a_cur))
                        added += 1
                        continue
                if is_clean_turn(u_cur, a_cur, max_p_bytes, max_r_bytes):
                    out_list.append((u_cur, a_cur))
                    added += 1
    return added


def write_sft_bin(path: str, pairs) -> tuple[int, int, int]:
    written = 0
    p_tot = 0
    r_tot = 0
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
            p_tot += len(pb)
            r_tot += len(rb)
    os.replace(tmp, path)
    return written, p_tot, r_tot


def force_symlink(target_basename: str, link_path: str):
    tmp_link = link_path + ".lnk_tmp"
    if os.path.lexists(tmp_link):
        os.remove(tmp_link)
    os.symlink(target_basename, tmp_link)
    os.replace(tmp_link, link_path)


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    rng = random.Random(20261216)

    # -------------------------------------------------------------------------
    # 1. Pretrain Streams: FineWeb + FineWeb-2 (jpn_Jpan) + FineWeb-Edu
    # -------------------------------------------------------------------------
    print("[1/4] Building FineWeb (`HuggingFaceFW/fineweb`) UTF-8 stream...")
    n_fw, b_fw, bv_fw = stream_parquet_to_utf8(
        os.path.join(FW_RAW, "fineweb_0.parquet"),
        os.path.join(OUT_DIR, "fineweb_train.utf8"),
        os.path.join(OUT_DIR, "fineweb_val.utf8"),
        max_train_bytes=3_800_000_000,
        max_val_bytes=12_000_000,
    )
    print(f"  -> FineWeb: docs={n_fw:,} | train={b_fw/1e6:.2f} MB | val={bv_fw/1e6:.2f} MB")

    print("[2/4] Building FineWeb-Edu (`HuggingFaceFW/fineweb-edu`) UTF-8 stream...")
    n_edu, b_edu, bv_edu = stream_parquet_to_utf8(
        os.path.join(FW_RAW, "fineweb_edu_0.parquet"),
        os.path.join(OUT_DIR, "fineweb_edu_train.utf8"),
        os.path.join(OUT_DIR, "fineweb_edu_val.utf8"),
        max_train_bytes=4_000_000_000,
        max_val_bytes=12_000_000,
    )
    print(f"  -> FineWeb-Edu: docs={n_edu:,} | train={b_edu/1e6:.2f} MB | val={bv_edu/1e6:.2f} MB")

    print("[3/4] Building FineWeb-2 Japanese (`HuggingFaceFW/fineweb-2` `jpn_Jpan`) UTF-8 stream...")
    _, bv_fw2_test, _ = stream_parquet_to_utf8(
        os.path.join(FW_RAW, "fw2_ja_test.parquet"),
        os.path.join(OUT_DIR, "fineweb2_ja_val.utf8"),
        val_out=None,
        max_train_bytes=20_000_000,
        min_doc_chars=120,
    )
    n_fw2, b_fw2, _ = stream_parquet_to_utf8(
        os.path.join(FW_RAW, "fineweb2_ja_0.parquet"),
        os.path.join(OUT_DIR, "fineweb2_ja_train.utf8"),
        val_out=None,
        max_train_bytes=5_500_000_000,
        min_doc_chars=120,
    )
    print(f"  -> FineWeb-2 (JA): docs={n_fw2:,} | train={b_fw2/1e6:.2f} MB | val={bv_fw2_test/1e6:.2f} MB")

    # Symlink canonical compatibility names so all tools point exclusively to FineWeb2-JA & FineWeb-Edu
    force_symlink("fineweb2_ja_train.utf8", os.path.join(OUT_DIR, "ja_train.utf8"))
    force_symlink("fineweb2_ja_val.utf8", os.path.join(OUT_DIR, "ja_val.utf8"))
    force_symlink("fineweb_edu_train.utf8", os.path.join(OUT_DIR, "code_train.utf8"))
    force_symlink("fineweb_edu_val.utf8", os.path.join(OUT_DIR, "code_val.utf8"))

    # -------------------------------------------------------------------------
    # 2. Stage-2 SFT Corpus: Strictly `llm-jp` + `UltraChat`!
    # -------------------------------------------------------------------------
    print("[4/4] Building Pure `llm-jp` + `UltraChat` Stage-2 SFT Binary...")
    llmjp_turns = []
    ultrachat_ja_turns = []
    ultrachat_en_turns = []

    # (a) llm-jp/magpie-sft-v1.0
    n_mag = 0
    mag_p = os.path.join(FW_RAW, "llmjp_magpie_sft_ja.jsonl")
    if os.path.exists(mag_p):
        with open(mag_p, "r", encoding="utf-8", errors="ignore") as f:
            for line in f:
                try:
                    o = json.loads(line)
                    n_mag += extract_turns_from_messages(o.get("conversations"), llmjp_turns)
                except Exception:
                    continue

    # (b) llm-jp/wizardlm8x22b-logical-math-coding-sft-ja (2 shards)
    n_wiz = 0
    for wf in ["llmjp_wiz_0.parquet", "llmjp_wiz_1.parquet"]:
        wp = os.path.join(FW_RAW, wf)
        if os.path.exists(wp):
            pf = pq.ParquetFile(wp)
            for batch in pf.iter_batches(batch_size=4096, columns=["messages"]):
                for msgs in batch["messages"].to_pylist():
                    n_wiz += extract_turns_from_messages(msgs, llmjp_turns)

    # (c) llm-jp/oasst2-33k-ja + llm-jp/oasst1-21k-ja + llm-jp/llm-jp-instructions
    n_oasst = 0
    for op in [os.path.join(OUT_DIR, "raw", "oasst2_ja.jsonl"), os.path.join(FW_RAW, "llmjp_oasst1_ja.jsonl")]:
        if os.path.exists(op):
            with open(op, "r", encoding="utf-8", errors="ignore") as f:
                for line in f:
                    try:
                        o = json.loads(line)
                        msgs = o.get("messages") or o.get("conversations")
                        n_oasst += extract_turns_from_messages(msgs, llmjp_turns)
                    except Exception:
                        continue

    n_inst = 0
    inst_p = os.path.join(FW_RAW, "llmjp_inst_train.parquet")
    if os.path.exists(inst_p):
        tbl = pq.read_table(inst_p, columns=["text", "output"])
        for tx, out in zip(tbl["text"].to_pylist(), tbl["output"].to_pylist()):
            p = str(tx or "").strip()
            r = str(out or "").strip()
            if is_clean_turn(p, r):
                llmjp_turns.append((p, r))
                n_inst += 1

    # (d) Japanese UltraChat (`EQUES/japanese_ultrachat_16k`)
    n_uc_ja = 0
    uc_ja_p = os.path.join(FW_RAW, "ultrachat_ja_train.parquet")
    if os.path.exists(uc_ja_p):
        pf = pq.ParquetFile(uc_ja_p)
        for batch in pf.iter_batches(batch_size=4096, columns=["messages"]):
            for msgs in batch["messages"].to_pylist():
                n_uc_ja += extract_turns_from_messages(msgs, ultrachat_ja_turns)

    # (e) HuggingFaceH4/ultrachat_200k (3 train_sft shards)
    n_uc_en = 0
    for uf in ["ultrachat_200k_0.parquet", "ultrachat_200k_1.parquet", "ultrachat_200k_2.parquet"]:
        up = os.path.join(FW_RAW, uf)
        if os.path.exists(up):
            pf = pq.ParquetFile(up)
            for batch in pf.iter_batches(batch_size=4096, columns=["messages"]):
                for msgs in batch["messages"].to_pylist():
                    n_uc_en += extract_turns_from_messages(msgs, ultrachat_en_turns)

    print(
        f"  -> [LLM-jp SFT Extracted] total={len(llmjp_turns):,} "
        f"(magpie={n_mag:,}, wizardlm_math_code_ja={n_wiz:,}, oasst_ja={n_oasst:,}, llmjp_inst={n_inst:,})"
    )
    print(
        f"  -> [UltraChat SFT Extracted] ultrachat_ja={n_uc_ja:,} | ultrachat_200k={n_uc_en:,}"
    )

    rng.shuffle(llmjp_turns)
    rng.shuffle(ultrachat_ja_turns)
    rng.shuffle(ultrachat_en_turns)

    # Balanced high-signal mix: 100% of clean LLM-jp + Japanese UltraChat, plus balanced UltraChat-200k
    cap_uc_en = min(len(ultrachat_en_turns), max(45000, (len(llmjp_turns) + len(ultrachat_ja_turns)) // 2))
    combined = llmjp_turns + ultrachat_ja_turns + ultrachat_en_turns[:cap_uc_en]

    seen = set()
    dedup = []
    for p, r in combined:
        key = (p[:160], r[:160])
        if key not in seen:
            seen.add(key)
            dedup.append((p, r))

    rng.shuffle(dedup)
    full_out = os.path.join(OUT_DIR, "chat_sft_full.bin")
    wn, pb_tot, rb_tot = write_sft_bin(full_out, dedup)
    print(
        f"  -> [DONE] {full_out}: {wn:,} turns | total={(pb_tot+rb_tot)/1e6:.2f} MB "
        f"(prompt={pb_tot/1e6:.2f} MB, response={rb_tot/1e6:.2f} MB) "
        f"[LLM-jp={len(llmjp_turns):,}, UltraChat-JA={len(ultrachat_ja_turns):,}, UltraChat-200k-used={cap_uc_en:,}]"
    )

    cur_out = os.path.join(OUT_DIR, "chat_sft_curated.bin")
    wc, pcb, rcb = write_sft_bin(cur_out, dedup[:24000])
    print(f"  -> [DONE] {cur_out}: {wc:,} turns | total={(pcb+rcb)/1e6:.2f} MB")


if __name__ == "__main__":
    main()
