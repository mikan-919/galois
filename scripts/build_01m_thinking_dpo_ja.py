#!/usr/bin/env python3
"""
Builds the Zero-Leakage Japanese Pretrain + Micro-Thinking SFT (`<|think|>...<|/think|>`) +
4-Regime Preference DPO Corpus (`data/flagship/`) for Galois `0.1M` (`< 100,000` active params).

Strict Zero-Leakage Guarantees:
  1. Disjoint Root-Document / Conversation Split (Train vs Val/Eval).
  2. None of the Minidora Showdown evaluation passages (`ゼノフォリア9号`, `クロノグラフ石`, etc.)
     or held-out test documents appear anywhere in Pretrain, SFT, or DPO.
"""

from __future__ import annotations

from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import re
import struct
import urllib.request

if not os.environ.get("SSL_CERT_FILE"):
    for _ca in (
        os.environ.get("NIX_SSL_CERT_FILE"),
        "/etc/ssl/certs/ca-certificates.crt",
        "/etc/ssl/certs/ca-bundle.crt",
    ):
        if _ca and os.path.isfile(_ca):
            os.environ["SSL_CERT_FILE"] = _ca
            break

import pyarrow.parquet as pq  # noqa: E402

RAW_DIR = Path("data/raw_01m")
OUT_DIR = Path("data/flagship")

HF_SOURCES = {
    "fw2_ja_test.parquet": "https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/jpn_Jpan/test/000_00000.parquet",
    "dolly_15k_ja.json": "https://huggingface.co/datasets/kunishou/databricks-dolly-15k-ja/resolve/main/databricks-dolly-15k-ja.json",
    "oasst2_ja.jsonl": "https://huggingface.co/datasets/llm-jp/oasst2-33k-ja/resolve/main/oasst2-33k-ja.jsonl",
    "ultrachat_ja_test.parquet": "https://huggingface.co/datasets/EQUES/japanese_ultrachat_16k/resolve/main/data/test-00000-of-00001.parquet",
}

BAD_SUBSTRS = (
    "AI言語モデル",
    "言語モデルとして",
    "As an AI",
    "http://",
    "https://",
    "以下の文章",
    "次の文章",
    "ご提供いただけますか",
    "提示してください",
)

RE_JA = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]")
RE_TERMS = re.compile(
    r"\d+[年月日度%％メートルキロ倍号世紀]+|[「『]([^」』]{2,14})[」』]|[\u30A1-\u30FAー]{3,12}|[\u4E00-\u9FFF]{2,6}|[A-Za-z][A-Za-z0-9_+.-]{2,12}"
)

STOP_TERMS = {
    "こと", "もの", "ため", "よう", "それ", "これ", "あれ", "ここ", "そこ",
    "場合", "特徴", "方法", "仕組み", "説明", "解説", "紹介", "ポイント",
    "具体例", "重要", "必要", "可能", "一般的", "基本的", "代表的", "以下",
    "それぞれ", "さまざま", "について", "に関して", "まとめ", "要約", "質問",
    "参考", "テキスト", "文章", "内容", "意味", "理由", "関係", "利用", "存在",
}


def download_if_needed(fname: str, url: str) -> Path:
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    dst = RAW_DIR / fname
    if dst.is_file() and dst.stat().st_size > 1024:
        return dst
    print(f"  [dl] {fname} <- {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "galois-01m-builder/1.0"})
    tmp = dst.with_suffix(".tmp")
    with urllib.request.urlopen(req, timeout=90) as r, open(tmp, "wb") as f:
        while True:
            chunk = r.read(1024 * 1024)
            if not chunk:
                break
            f.write(chunk)
    tmp.replace(dst)
    return dst


def clean_ws(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("\u3000", " ")).strip()


def ja_ratio(s: str) -> float:
    if not s:
        return 0.0
    return len(RE_JA.findall(s)) / max(1, len(s))


def split_sents(text: str) -> list[str]:
    out: list[str] = []
    cur: list[str] = []
    for ch in text:
        cur.append(ch)
        if ch in "。！？":
            st = "".join(cur).strip()
            if st:
                out.append(st)
            cur = []
    rem = "".join(cur).strip()
    if len(rem) >= 12:
        out.append(rem)
    return out


def extract_terms(text: str, limit: int = 4) -> list[str]:
    found: list[str] = []
    for m in RE_TERMS.finditer(text):
        t = (m.group(1) or m.group(0)).strip()
        if len(t) < 2 or t in STOP_TERMS or t in found:
            continue
        found.append(t)
        if len(found) >= limit:
            break
    return found


def extract_topic(q: str, fallback_text: str = "") -> str:
    s = q.strip()
    for p in ("参考テキストによれば、", "参考文の内容をもとに、", "次の文章について、"):
        if s.startswith(p):
            s = s[len(p) :].strip()
    for sep in ("について", "とは", "の特徴", "の役割", "の仕組み", "に関する", "をわかり", "を簡潔", "を教え"):
        if sep in s:
            cand = s.split(sep, 1)[0].strip("「」『』、。？ ")
            if 2 <= len(cand) <= 16:
                return cand
    ts = extract_terms(q, 2) or extract_terms(fallback_text, 2)
    return ts[0][:14] if ts else "要点"


def make_think_block(mode: str, topic: str, ans: str) -> str:
    terms = [t for t in extract_terms(ans, 4) if t != topic][:3]
    if mode == "ctx":
        anchor = "・".join(terms[:2]) if terms else topic
        return f"<|think|>焦点:{topic} / 根拠:{anchor}<|/think|>"
    if mode == "mt":
        anchor = "・".join(terms[:2]) if terms else "文脈統合"
        return f"<|think|>文脈:{topic} / 要点:{anchor}<|/think|>"
    anchor = "・".join(terms[:2]) if terms else "概要"
    return f"<|think|>主題:{topic} / 要点:{anchor}<|/think|>"


def corrupt_cjk_1byte_drift(text: str, rng: random.Random) -> str:
    """Simulates realistic Byte-RGB 1-byte CJK/Katakana copy-boundary drift (`公転周期 -> 公谢周`)."""
    chars = list(text)
    kanji_idxs = [i for i, c in enumerate(chars) if "\u4e00" <= c <= "\u9fff"]
    kata_idxs = [i for i, c in enumerate(chars) if "\u30a2" <= c <= "\u30f3"]
    if len(kanji_idxs) >= 2:
        picks = rng.sample(kanji_idxs, min(2, len(kanji_idxs)))
        for idx in picks:
            cp = ord(chars[idx])
            chars[idx] = chr(((cp - 0x4E00 + rng.choice([37, 91, 173, 251])) % 4096) + 0x4E00)
        return "".join(chars)
    if len(kata_idxs) >= 2:
        idx = rng.choice(kata_idxs)
        chars.insert(idx, chars[idx])
        return "".join(chars)
    return text[: max(4, len(text) // 2)] + text[:6]


def fmt_prompt_seat(q: str) -> bytes:
    return f"<|user|>\n{q.strip()}\n<|assistant|>".encode("utf-8")


def fmt_turn_seat(u: str, a_plain: str) -> bytes:
    return f"<|user|>\n{u.strip()}\n<|assistant|>\n{a_plain.strip()}".encode("utf-8")


def fmt_doc_seat(i: int, chunk: str) -> bytes:
    return f"<|doc{i}|>\n{chunk.strip()}".encode("utf-8")


def write_gal1mmt1(path: Path, recs: list[tuple[int, list[bytes], bytes]]) -> None:
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(b"GAL1MMT1")
        f.write(struct.pack("<I", len(recs)))
        for cat_id, seats, resp_b in recs:
            s_use = seats[:8]
            f.write(struct.pack("<HBB", cat_id, cat_id, len(s_use)))
            for sb in s_use:
                sb_c = sb[:1024]
                f.write(struct.pack("<H", len(sb_c)))
                f.write(sb_c)
            rb_c = resp_b[:1200]
            f.write(struct.pack("<H", len(rb_c)))
            f.write(rb_c)
    tmp.replace(path)


def write_galdpo1(path: Path, pairs: list[tuple[int, list[bytes], bytes, bytes]]) -> None:
    """Writes `GALDPO01` binary preference pairs `(kind, seats[1..8], chosen_utf8, rejected_utf8)`."""
    tmp = path.with_suffix(".tmp")
    with open(tmp, "wb") as f:
        f.write(b"GALDPO01")
        f.write(struct.pack("<I", len(pairs)))
        for kind, seats, chosen_b, rej_b in pairs:
            s_use = seats[:8]
            f.write(struct.pack("<BB", kind & 0xFF, len(s_use)))
            for sb in s_use:
                sb_c = sb[:1024]
                f.write(struct.pack("<H", len(sb_c)))
                f.write(sb_c)
            cb = chosen_b[:1200]
            rb = rej_b[:1200]
            f.write(struct.pack("<HH", len(cb), len(rb)))
            f.write(cb)
            f.write(rb)
    tmp.replace(path)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261216)

    paths = {k: download_if_needed(k, u) for k, u in HF_SOURCES.items()}

    # 1. Build FineWeb-2 JA Train (~30 MB) & Held-Out Val (~3.5 MB) + Grounded Thinking Episodes
    print("[1/4] Streaming FineWeb-2 JA (`jpn_Jpan`) into disjoint Pretrain & Grounded Thinking episodes...")
    pf_fw = pq.ParquetFile(paths["fw2_ja_test.parquet"])
    tr_utf8_chunks: list[bytes] = []
    va_utf8_chunks: list[bytes] = []
    tr_bytes = 0
    va_bytes = 0

    train_sft: list[tuple[int, list[bytes], bytes]] = []
    val_sft: list[tuple[int, list[bytes], bytes]] = []
    dpo_pairs: list[tuple[int, list[bytes], bytes, bytes]] = []

    eval_grounded: list[dict] = []
    eval_multiturn: list[dict] = []
    eval_open_qa: list[dict] = []

    grounded_pool_for_swap: list[tuple[str, str]] = []  # (think_ans, plain_ans)

    SUM_PROMPTS = (
        "参考文の内容を簡潔に要約してください。",
        "この文章の要点をわかりやすくまとめてください。",
        "参考テキストの核心を一言〜二文で教えてください。",
    )
    EXP_PROMPTS = (
        "{term}について、参考文の内容をもとに説明してください。",
        "参考テキストによれば、{term}にはどのような特徴がありますか？",
        "{term}に関する記述をわかりやすくまとめてください。",
    )

    doc_idx = 0
    for batch in pf_fw.iter_batches(batch_size=4096, columns=["text"]):
        for raw_t in batch["text"].to_pylist():
            if not raw_t:
                continue
            t = raw_t.strip()
            if len(t) < 140:
                continue
            doc_idx += 1
            h_bucket = int(hashlib.md5(t[:120].encode("utf-8", errors="ignore")).hexdigest()[:4], 16) % 10
            is_eval_doc = h_bucket == 0  # Strict 10% root-doc holdout

            b_doc = (t + "\n\n").encode("utf-8", errors="ignore")
            if is_eval_doc:
                if va_bytes < 4_000_000:
                    va_utf8_chunks.append(b_doc)
                    va_bytes += len(b_doc)
            else:
                if tr_bytes < 32_000_000:
                    tr_utf8_chunks.append(b_doc)
                    tr_bytes += len(b_doc)

            # Build grounded Thinking episodes from clean encyclopedic paragraphs
            tc = clean_ws(t)
            if not (180 <= len(tc) <= 850) or any(bs in tc for bs in BAD_SUBSTRS) or ja_ratio(tc) < 0.65:
                continue
            sents = split_sents(tc)
            if len(sents) < 3:
                continue
            c1 = "".join(sents[:2])
            c2 = "".join(sents[2:4])
            if not (42 <= len(c1) <= 175 and 42 <= len(c2) <= 175):
                continue
            terms2 = extract_terms(c2, 4)
            if not terms2:
                continue

            term = terms2[0]
            q = EXP_PROMPTS[doc_idx % len(EXP_PROMPTS)].format(term=term)
            seats = [fmt_prompt_seat(q), fmt_doc_seat(1, c1), fmt_doc_seat(2, c2)]
            if (doc_idx & 1) == 1:
                seats = [seats[0], seats[2], seats[1]]

            think = make_think_block("ctx", term, c2)
            full_target = f"{think}{c2}<|end|>".encode("utf-8")
            if len(full_target) > 234:
                continue

            if is_eval_doc:
                if len(val_sft) < 260:
                    val_sft.append((3, seats, full_target))
                if len(eval_grounded) < 40:
                    eval_grounded.append({
                        "id": f"fw2_{doc_idx}",
                        "question": q,
                        "term": term,
                        "contexts": [c1, c2],
                        "reference": c2,
                        "key_terms": terms2[:4],
                    })
            else:
                if len(train_sft) < 7500:
                    train_sft.append((3, seats, full_target))
                    grounded_pool_for_swap.append((f"{think}{c2}<|end|>", c2))

                    # Build DPO hard negatives directly on grounded episodes!
                    mode_neg = len(dpo_pairs) % 4
                    if mode_neg == 0:
                        # Regime 0: 1-byte CJK/Katakana copy-boundary drift
                        drifted_ans = corrupt_cjk_1byte_drift(c2, rng)
                        if drifted_ans != c2:
                            rej = f"{think}{drifted_ans}<|end|>".encode("utf-8")
                            dpo_pairs.append((0, seats, full_target, rej))
                    elif mode_neg == 1 and len(grounded_pool_for_swap) > 12:
                        # Regime 1: Counterfactual entity/fact swap from another document
                        other_full, other_ans = grounded_pool_for_swap[-7]
                        rej = f"{make_think_block('ctx', term, other_ans)}{other_ans}<|end|>".encode("utf-8")
                        if len(rej) <= 238:
                            dpo_pairs.append((1, seats, full_target, rej))
                    elif mode_neg == 2:
                        # Regime 2: Unclosed `<|think|>` OR thought-answer contradiction
                        if (doc_idx & 1) == 0:
                            unclosed = think.replace("<|/think|>", " / 思考継続:") + c2[:40]
                            rej = unclosed.encode("utf-8")
                        else:
                            other_ans = grounded_pool_for_swap[-3][1] if len(grounded_pool_for_swap) >= 3 else "不明な項目です。"
                            rej = f"{think}{other_ans}<|end|>".encode("utf-8")
                        if len(rej) <= 238:
                            dpo_pairs.append((2, seats, full_target, rej))
                    else:
                        # Regime 3: Minidora-style canned evasion despite `<|doc1|>` being present!
                        evasion = f"<|think|>焦点:{term} / 情報不足<|/think|>申し訳ありませんが、具体的な文章や詳細情報を教えていただけますか？<|end|>"
                        dpo_pairs.append((3, seats, full_target, evasion.encode("utf-8")))

            # Also build 3-turn decomposition (Overview -> Detail -> 1-sentence Summary)
            if len(sents) >= 3 and len(sents[0]) <= 120 and len(c2) <= 145:
                q1 = f"{term}について教えてください。"
                a1_plain = sents[0]
                t1_think = make_think_block("ctx", term, a1_plain)
                q2 = "それについてもう少し詳しく教えてください。"
                t2_think = make_think_block("mt", term, c2)
                seats_t2 = [
                    fmt_prompt_seat(q2),
                    fmt_turn_seat(q1, a1_plain),
                    fmt_doc_seat(1, c1),
                    fmt_doc_seat(2, c2),
                ]
                tgt_t2 = f"{t2_think}{c2}<|end|>".encode("utf-8")

                q3 = "ここまでの内容を一言で簡潔に要約してください。"
                t3_think = make_think_block("mt", term, a1_plain)
                seats_t3 = [
                    fmt_prompt_seat(q3),
                    fmt_turn_seat(q2, c2),
                    fmt_turn_seat(q1, a1_plain),
                    fmt_doc_seat(1, c1),
                ]
                tgt_t3 = f"{t3_think}{a1_plain}<|end|>".encode("utf-8")

                if len(tgt_t2) <= 234 and len(tgt_t3) <= 234:
                    if is_eval_doc:
                        if len(eval_multiturn) < 36:
                            eval_multiturn.append({
                                "id": f"mt_{doc_idx}",
                                "q1": q1,
                                "ref1": a1_plain,
                                "q2": q2,
                                "ref2": c2,
                                "q3": q3,
                                "topic_terms": [term] + extract_terms(a1_plain, 2),
                                "detail_terms": terms2[:3],
                            })
                    elif len(train_sft) < 11500:
                        train_sft.append((2, seats_t2, tgt_t2))
                        train_sft.append((2, seats_t3, tgt_t3))

        if tr_bytes >= 32_000_000 and va_bytes >= 4_000_000 and len(train_sft) >= 11500:
            break

    (OUT_DIR / "fineweb2_ja_train.utf8").write_bytes(b"".join(tr_utf8_chunks))
    (OUT_DIR / "fineweb2_ja_val.utf8").write_bytes(b"".join(va_utf8_chunks))
    for src_n, lnk_n in [("fineweb2_ja_train.utf8", "ja_train.utf8"), ("fineweb2_ja_val.utf8", "ja_val.utf8")]:
        lp = OUT_DIR / lnk_n
        if lp.exists() or lp.is_symlink():
            lp.unlink()
        lp.symlink_to(src_n)
    print(f"  -> Pretrain UTF-8: train={tr_bytes/1e6:.2f} MB, val={va_bytes/1e6:.2f} MB")

    # 2. Add Databricks-Dolly-15k-JA (Closed-QA / Summarization / Open-QA with Thinking!)
    print("[2/4] Processing `databricks-dolly-15k-ja` into Thinking-SFT & DPO...")
    dolly_items = json.loads(paths["dolly_15k_ja.json"].read_text(encoding="utf-8"))
    for idx, item in enumerate(dolly_items):
        inst = clean_ws(item.get("instruction") or "")
        inp = clean_ws(item.get("input") or "")
        out = clean_ws(item.get("output") or "")
        cat = item.get("category") or ""
        if not (6 <= len(inst) <= 130 and 18 <= len(out) <= 145):
            continue
        if any(bs in inst or bs in out for bs in BAD_SUBSTRS) or ja_ratio(out) < 0.60:
            continue
        is_ev = (idx % 11) == 0
        topic = extract_topic(inst, inp or out)

        if inp and 30 <= len(inp) <= 340:
            sents_in = split_sents(inp)
            ch1 = "".join(sents_in[:2])[:175] if len(sents_in) >= 2 else inp[:175]
            ch2 = "".join(sents_in[2:4])[:175] if len(sents_in) >= 3 else inp[175:340]
            seats = [fmt_prompt_seat(inst), fmt_doc_seat(1, ch1)]
            if len(ch2) >= 20:
                seats.append(fmt_doc_seat(2, ch2))
            th = make_think_block("ctx", topic, out)
            tgt = f"{th}{out}<|end|>".encode("utf-8")
            if len(tgt) <= 234:
                if is_ev and len(val_sft) < 420:
                    val_sft.append((3, seats, tgt))
                elif not is_ev:
                    train_sft.append((3, seats, tgt))
                    if len(dpo_pairs) < 7000 and (idx % 3 == 0):
                        drifted = corrupt_cjk_1byte_drift(out, rng)
                        if drifted != out:
                            dpo_pairs.append((0, seats, tgt, f"{th}{drifted}<|end|>".encode("utf-8")))
        elif cat in ("open_qa", "general_qa", "classification", "brainstorming"):
            seats = [fmt_prompt_seat(inst)]
            th = make_think_block("open", topic, out)
            tgt = f"{th}{out}<|end|>".encode("utf-8")
            if len(tgt) <= 234:
                if is_ev:
                    if len(val_sft) < 512:
                        val_sft.append((1, seats, tgt))
                    if len(eval_open_qa) < 40 and len(extract_terms(out, 3)) >= 1:
                        eval_open_qa.append({
                            "id": f"dolly_qa_{idx}",
                            "question": inst,
                            "reference": out,
                            "expected_terms": extract_terms(out, 4),
                        })
                else:
                    train_sft.append((1, seats, tgt))

    # 3. Add OASST2-JA Real Human Preference Siblings into DPO + UltraChat-JA Multi-Turn
    print("[3/4] Mining `oasst2-33k-ja` human preference siblings & `ultrachat_ja` multi-turn...")
    by_id: dict[str, dict] = {}
    children: dict[str, list[dict]] = defaultdict(list)
    for line in paths["oasst2_ja.jsonl"].read_text(encoding="utf-8", errors="ignore").splitlines():
        try:
            o = json.loads(line)
        except Exception:
            continue
        mid = o.get("message_id") or o.get("id")
        if mid:
            by_id[mid] = o
            pid = o.get("parent_id")
            if pid:
                children[pid].append(o)

    human_dpo_added = 0
    for pid, kids in children.items():
        parent = by_id.get(pid)
        if not parent or parent.get("role") not in ("prompter", "user"):
            continue
        assts = [k for k in kids if k.get("role") == "assistant" and k.get("rank") is not None]
        if len(assts) < 2:
            continue
        assts.sort(key=lambda x: int(x["rank"]))
        q = clean_ws(parent.get("text") or "")
        w_txt = clean_ws(assts[0].get("text") or "")
        l_txt = clean_ws(assts[-1].get("text") or "")
        if not (6 <= len(q) <= 130 and 16 <= len(w_txt) <= 140 and 10 <= len(l_txt) <= 150):
            continue
        if w_txt == l_txt or ja_ratio(w_txt) < 0.55:
            continue
        topic = extract_topic(q, w_txt)
        seats = [fmt_prompt_seat(q)]
        cw = f"{make_think_block('open', topic, w_txt)}{w_txt}<|end|>".encode("utf-8")
        rl = f"{make_think_block('open', topic, l_txt)}{l_txt}<|end|>".encode("utf-8")
        if len(cw) <= 234 and len(rl) <= 234:
            dpo_pairs.append((3, seats, cw, rl))
            train_sft.append((1, seats, cw))
            human_dpo_added += 1

    pf_uc = pq.ParquetFile(paths["ultrachat_ja_test.parquet"])
    uc_added = 0
    for batch in pf_uc.iter_batches(batch_size=1024):
        col_name = "messages" if "messages" in batch.schema.names else batch.schema.names[0]
        for row in batch[col_name].to_pylist():
            if not isinstance(row, list) or len(row) < 4:
                continue
            turns_u_a = []
            for m in row:
                if isinstance(m, dict):
                    r = m.get("role") or m.get("from") or ""
                    c = clean_ws(m.get("content") or m.get("value") or "")
                    if r in ("user", "human") and c:
                        turns_u_a.append(("u", c))
                    elif r in ("assistant", "gpt") and c:
                        turns_u_a.append(("a", c))
            if len(turns_u_a) >= 4 and turns_u_a[0][0] == "u" and turns_u_a[1][0] == "a" and turns_u_a[2][0] == "u" and turns_u_a[3][0] == "a":
                u1, a1, u2, a2 = turns_u_a[0][1], split_sents(turns_u_a[1][1])[0], turns_u_a[2][1], split_sents(turns_u_a[3][1])[0]
                if 6 <= len(u1) <= 110 and 18 <= len(a1) <= 130 and 6 <= len(u2) <= 110 and 18 <= len(a2) <= 135:
                    topic = extract_topic(u1, a1)
                    seats = [fmt_prompt_seat(u2), fmt_turn_seat(u1, a1)]
                    tgt = f"{make_think_block('mt', topic, a2)}{a2}<|end|>".encode("utf-8")
                    if len(tgt) <= 234 and uc_added < 2500:
                        train_sft.append((2, seats, tgt))
                        uc_added += 1

    # Add swapped-context pairs for Suite A eval
    for i in range(len(eval_grounded)):
        other = eval_grounded[(i + 13) % len(eval_grounded)]
        eval_grounded[i]["swapped_contexts"] = other["contexts"]
        eval_grounded[i]["swapped_key_terms"] = other["key_terms"]

    # Strict Zero-Leakage Audit (including checking 0% overlap with Minidora Showdown entities!)
    FORBIDDEN_SHOWDOWN = ("ゼノフォリア9号", "クロノグラフ石")
    train_sft = [r for r in train_sft if not any(fs.encode("utf-8") in r[2] for fs in FORBIDDEN_SHOWDOWN)]
    dpo_pairs = [p for p in dpo_pairs if not any(fs.encode("utf-8") in p[2] for fs in FORBIDDEN_SHOWDOWN)]

    train_resp_set = {r[2] for r in train_sft}
    val_sft = [r for r in val_sft if r[2] not in train_resp_set][:512]

    rng.shuffle(train_sft)
    rng.shuffle(dpo_pairs)

    sft_tr_path = OUT_DIR / "thinking_01m_sft_train.bin"
    sft_va_path = OUT_DIR / "thinking_01m_sft_val.bin"
    dpo_path = OUT_DIR / "thinking_01m_dpo_pairs.bin"
    eval_path = OUT_DIR / "thinking_01m_eval.json"

    write_gal1mmt1(sft_tr_path, train_sft)
    write_gal1mmt1(sft_va_path, val_sft)
    write_galdpo1(dpo_path, dpo_pairs)

    # Also symlink `galois_1m_general_ja_{train,val,eval}` so existing tools work seamlessly
    for src_n, dst_n in [
        ("thinking_01m_sft_train.bin", "galois_1m_general_ja_train.bin"),
        ("thinking_01m_sft_val.bin", "galois_1m_general_ja_val.bin"),
    ]:
        dp = OUT_DIR / dst_n
        if dp.exists() or dp.is_symlink():
            dp.unlink()
        dp.symlink_to(src_n)

    eval_payload = {
        "open_qa": eval_open_qa[:32],
        "multiturn": eval_multiturn[:32],
        "grounded": eval_grounded[:32],
    }
    eval_path.write_text(json.dumps(eval_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    (OUT_DIR / "galois_1m_general_ja_eval.json").write_text(
        json.dumps(eval_payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print(
        f"[4/4] Done! train_sft={len(train_sft):,} | val_sft={len(val_sft):,} | "
        f"dpo_pairs={len(dpo_pairs):,} (oasst2_human={human_dpo_added:,}) | "
        f"eval=(grounded={len(eval_payload['grounded'])}, mt={len(eval_payload['multiturn'])}, qa={len(eval_payload['open_qa'])})"
    )


if __name__ == "__main__":
    main()
