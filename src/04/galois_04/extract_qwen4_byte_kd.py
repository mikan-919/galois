#!/usr/bin/env python3
"""
Offline Prefix-Trie Byte-Marginalized Soft-Logit Extractor from Qwen4-35B-A3B (.strata via qwenling).

Upgrades (v2):
  1. Strict JIS X 0208 (`euc_jp` Level 1+2 = 6,355 standard Japanese Kanji) CJK filter on BOTH response text
     and every Top-20 Prefix-Trie candidate token (eliminating JIS-Level-3/4 Simplified Chinese leaks like `关系`, `相关`).
  2. English-fragment intrusion & refusal filter (eliminating `アルps`, `arrivals`, `私の知識では...`).
  3. Open-Book Wikipedia-Grounded Context Distillation: feeds verified FineWiki-ja / JP-Wiki lead passages
     to Teacher `Qwen4-35B-A3B` while saving the closed-book Japanese question for Student `Galois-04`,
     eliminating obscure-entity hallucinations and refusals while preserving 100% open-data provenance.
"""

import argparse
import hashlib
import http.client
import json
import math
import os
import random
import re
import struct
import time
from pathlib import Path

SYSTEM_PROMPT = (
    "正確かつ簡潔な日本語（丁寧なです・ます調、2〜4文程度）のみで回答してください。"
    "中国語（簡体字）、不要な英単語の混入、見出し記号（#）、前置きは出力しないでください。"
)

GENERIC_WIKI_SECTIONS = {
    "概要", "経歴", "来歴", "歴史", "背景", "特徴", "脚注", "出典", "参考文献", "関連項目",
    "外部リンク", "登場人物", "キャスト", "スタッフ", "作品", "主な作品", "一覧", "選手時代",
    "人物", "生涯", "沿革", "施設", "交通", "アクセス", "備考", "その他", "評価", "批判",
    "あらすじ", "ストーリー", "音楽", "ディスコグラフィ", "受賞", "記録", "成績", "家族",
    "エピソード", "逸話", "語源", "名称", "定義", "分類", "構造", "性質", "用途", "製法",
    "背景とリリース", "収録曲", "チャート成績", "放送日程", "主題歌", "書誌情報", "指導体制", "活動拠点",
}

HELDOUT_BLACKLIST_SUBSTRS = [
    "日本の首都",
    "光合成",
    "健康的な睡眠",
    "プログラミングをこれから学び",
    "毎日少しずつ続ける",
    "富士山の標高",
    "ニュートンの運動",
    "発酵食品",
    "京都と奈良",
]

ZH_INTRUSION_RE = re.compile(
    r"(很少|没有|因为|所以|如果|但是|虽然|進行了|来源|お提供|不能|不是|应该|或者|而且|お知り)"
)
EN_FRAGMENT_RE = re.compile(
    r"([ぁ-んァ-ヶ一-龠]\s*[a-z]{3,}\s*[ぁ-んァ-ヶ一-龠（]|[ァ-ヶ][a-z]{2,}|[a-z]{3,}[ぁ-んァ-ヶ])"
)
REFUSAL_RE = re.compile(
    r"(私の知識では|存在しないため|明確ではありません|特定できません|わかりかねます|情報を持ち合わせて|確認できません)"
)


def is_valid_jis0208_char(ch: str) -> bool:
    cp = ord(ch)
    if (0x3400 <= cp <= 0x9FFF) or (0xF900 <= cp <= 0xFAFF):
        try:
            ch.encode("euc_jp")
            return True
        except UnicodeEncodeError:
            return False
    return True


def is_pure_japanese_text(s: str) -> bool:
    return all(is_valid_jis0208_char(ch) for ch in s)


def is_spotless_japanese_response(s: str) -> bool:
    st = s.strip()
    if len(st.encode("utf-8")) < 36 or st.startswith("#"):
        return False
    if not st.endswith(("。", "！", "？", "）", "」")):
        return False
    if not is_pure_japanese_text(st):
        return False
    if ZH_INTRUSION_RE.search(st) or EN_FRAGMENT_RE.search(st) or REFUSAL_RE.search(st):
        return False
    return True


def cand_bytes_pass_jp_filter(raw_b: bytes) -> bool:
    if not raw_b:
        return False
    try:
        dec = raw_b.decode("utf-8")
        return is_pure_japanese_text(dec)
    except UnicodeDecodeError:
        return True


def violates_holdout(prompt: str) -> bool:
    return any(sub in prompt for sub in HELDOUT_BLACKLIST_SUBSTRS)


def load_magpie_items(jsonl_path: Path, max_bytes: int = 240) -> list[tuple[str, str | None]]:
    """Returns list of `(student_user_prompt, teacher_grounding_context_or_None)`."""
    out = []
    seen = set()
    if not jsonl_path.exists():
        return out
    with open(jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            p = row.get("prompt", "")
            if p.count("<|user|>") != 1:
                continue
            u = p.replace("<|user|>\n", "").replace("\n<|assistant|>\n", "").strip()
            ub = u.encode("utf-8")
            if len(ub) < 18 or len(ub) > max_bytes:
                continue
            if "```" in u or "http" in u or "<" in u or ">" in u:
                continue
            if violates_holdout(u) or not is_pure_japanese_text(u):
                continue
            h = hashlib.sha1(ub).hexdigest()
            if h not in seen:
                seen.add(h)
                out.append((u, None))
    return out


def load_grounded_wiki_items(utf8_path: Path, want: int = 1200, seed: int = 20261224) -> list[tuple[str, str | None]]:
    """
    Extracts `(closed_book_student_prompt, verified_wikipedia_lead_passage)` pairs from
    decontaminated `galois03_s1b_cooldown_3p5g_train.utf8` for Open-Book -> Closed-Book Context Distillation.
    """
    out = []
    seen_topics = set()
    if not utf8_path.exists():
        return out
    fsize = utf8_path.stat().st_size
    rng = random.Random(seed)
    templates = [
        "「{t}」とは何ですか？簡潔に教えてください。",
        "{t}について分かりやすく説明してください。",
        "{t}の特徴や概要を簡潔に教えてください。",
    ]
    # Match `# Title\nParagraph` or `■ Title\nParagraph`
    pat_entry = re.compile(
        r"(?:^#\s+([^\n#■]{2,16})\n(?:#\s+[^\n]+\n)?([^\n#<]{45,420}))|(?:^■\s+([^\n#■]{2,16})\n([^\n#■<]{45,420}))",
        re.MULTILINE,
    )
    jp_re = re.compile(r"^[\u3040-\u309F\u30A0-\u30FF\u4E00-\u9FFFー・A-Za-z0-9]+$")
    has_kanji_or_kata = re.compile(r"[\u30A0-\u30FF\u4E00-\u9FFF]")

    n_probes = 1200
    with open(utf8_path, "rb") as f:
        for i in range(n_probes):
            if len(out) >= want:
                break
            off = int((i + 0.29) * (fsize - 32768) / n_probes)
            f.seek(max(0, off))
            chunk = f.read(28672).decode("utf-8", errors="ignore")
            for m in pat_entry.finditer(chunk):
                raw_t = m.group(1) or m.group(3)
                raw_ctx = m.group(2) or m.group(4)
                if not raw_t or not raw_ctx:
                    continue
                t = raw_t.strip()
                ctx = raw_ctx.strip()
                if len(t) < 2 or len(t) > 14 or t in GENERIC_WIKI_SECTIONS or t in seen_topics:
                    continue
                if not jp_re.match(t) or not has_kanji_or_kata.search(t) or t.isdigit():
                    continue
                # Ensure lead paragraph actually defines/mentions the topic `t`!
                if t not in ctx or not is_pure_japanese_text(t) or not is_pure_japanese_text(ctx):
                    continue
                tmpl = templates[len(out) % len(templates)]
                q = tmpl.format(t=t)
                if violates_holdout(q) or violates_holdout(ctx):
                    continue
                seen_topics.add(t)
                out.append((q, ctx))
                if len(out) >= want:
                    break
    rng.shuffle(out)
    return out


def marginalize_token_to_bytes(tok_entry: dict) -> tuple[bytes, list[list[tuple[int, float]]], int]:
    cb_list = tok_entry.get("bytes")
    if not cb_list:
        return b"", [], 0
    chosen_b = bytes(cb_list)
    chosen_lp = float(tok_entry.get("logprob", 0.0))

    cand_map: dict[bytes, float] = {chosen_b: chosen_lp}
    cjk_dropped = 0
    for c in tok_entry.get("top_logprobs") or []:
        b_arr = c.get("bytes")
        if not b_arr:
            continue
        rb = bytes(b_arr)
        lp = float(c.get("logprob", -30.0))
        if rb != chosen_b and not cand_bytes_pass_jp_filter(rb):
            cjk_dropped += 1
            continue
        if rb not in cand_map or lp > cand_map[rb]:
            cand_map[rb] = lp

    cands = list(cand_map.items())
    per_byte = []
    for r in range(len(chosen_b)):
        pref = chosen_b[:r]
        matching = [(rb[r], lp) for (rb, lp) in cands if len(rb) > r and rb[:r] == pref]
        mx = max(lp for (_, lp) in matching)
        mass: dict[int, float] = {}
        for nb_id, lp in matching:
            mass[nb_id] = mass.get(nb_id, 0.0) + math.exp(lp - mx)
        z = sum(mass.values())
        items = [(b_id, m / z) for (b_id, m) in mass.items() if (m / z) >= 1e-6]
        items.sort(key=lambda x: x[1], reverse=True)
        items = items[:20]
        ch_byte = chosen_b[r]
        if all(b_id != ch_byte for (b_id, _) in items):
            items.append((ch_byte, 1e-6))
        s = sum(p for (_, p) in items)
        items = [(b_id, p / s) for (b_id, p) in items]
        per_byte.append(items)

    return chosen_b, per_byte, cjk_dropped


def load_spotless_existing_g04kd(path: Path) -> tuple[list[dict], set[str]]:
    if not path.exists():
        return [], set()
    buf = path.read_bytes()
    if len(buf) < 12 or buf[:8] != b"G04KD001":
        return [], set()
    cur = 8
    (n_recs,) = struct.unpack_from("<I", buf, cur)
    cur += 4
    kept = []
    seen_prompts = set()
    for _ in range(n_recs):
        if cur + 8 > len(buf):
            break
        plen, tlen = struct.unpack_from("<II", buf, cur)
        cur += 8
        if cur + tlen > len(buf):
            break
        seq_b = buf[cur : cur + tlen]
        cur += tlen
        rlen = tlen - plen
        dists = []
        ok_bin = True
        for _ in range(rlen):
            if cur + 1 > len(buf):
                ok_bin = False
                break
            nnz = buf[cur]
            cur += 1
            if cur + nnz * 5 > len(buf):
                ok_bin = False
                break
            d = []
            for _ in range(nnz):
                b_id, prob = struct.unpack_from("<Bf", buf, cur)
                cur += 5
                d.append((b_id, prob))
            dists.append(d)
        if not ok_bin:
            break
        try:
            p_str = seq_b[:plen].decode("utf-8")
            r_str = seq_b[plen:].decode("utf-8")
        except UnicodeDecodeError:
            continue
        r_body = r_str[:-7] if r_str.endswith("<|end|>") else r_str
        u_clean = p_str.replace("<|user|>\n", "").replace("\n<|assistant|>\n", "").strip()
        if not is_pure_japanese_text(u_clean) or violates_holdout(u_clean):
            continue
        if not is_spotless_japanese_response(r_body):
            continue
        if u_clean in seen_prompts:
            continue
        seen_prompts.add(u_clean)
        kept.append({"prompt_len": plen, "seq_bytes": seq_b, "byte_dists": dists, "user_prompt": u_clean, "resp_text": r_body})
    return kept, seen_prompts


def write_g04kd_and_jsonl(kd_path: Path, jsonl_path: Path, records: list[dict]) -> None:
    kd_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = kd_path.with_suffix(".g04kd.tmp")
    with open(tmp, "wb") as f:
        f.write(b"G04KD001")
        f.write(struct.pack("<I", len(records)))
        for rec in records:
            seq_b: bytes = rec["seq_bytes"]
            plen: int = rec["prompt_len"]
            dists: list[list[tuple[int, float]]] = rec["byte_dists"]
            assert len(seq_b) - plen == len(dists)
            f.write(struct.pack("<II", plen, len(seq_b)))
            f.write(seq_b)
            for dist in dists:
                f.write(struct.pack("<B", len(dist)))
                for b_id, prob in dist:
                    f.write(struct.pack("<Bf", b_id, float(prob)))
    os.replace(tmp, kd_path)

    tmp_j = jsonl_path.with_suffix(".jsonl.tmp")
    with open(tmp_j, "w", encoding="utf-8") as jf:
        for rec in records:
            plen = rec["prompt_len"]
            seq_b = rec["seq_bytes"]
            jf.write(
                json.dumps(
                    {
                        "prompt": seq_b[:plen].decode("utf-8"),
                        "response": seq_b[plen:].decode("utf-8"),
                        "resp_bytes": len(seq_b) - plen,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    os.replace(tmp_j, jsonl_path)


def query_qwenling(
    conn: http.client.HTTPConnection,
    host: str,
    port: int,
    student_prompt: str,
    grounding_ctx: str | None,
    max_tokens: int,
):
    if grounding_ctx:
        teacher_user = (
            f"参考知識：{grounding_ctx}\n\n"
            f"上記の事実に基づき（「参考知識」という言葉は出さず自然な一般知識の解説として）、次の質問に2〜3文の丁寧な日本語（です・ます調）で簡潔に答えてください。\n"
            f"質問：{student_prompt}"
        )
    else:
        teacher_user = student_prompt

    payload = json.dumps(
        {
            "temperature": 0.0,
            "reasoning_effort": "off",
            "max_tokens": max_tokens,
            "logprobs": True,
            "top_logprobs": 20,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": teacher_user},
            ],
        },
        ensure_ascii=False,
    ).encode("utf-8")
    headers = {"Content-Type": "application/json", "Connection": "keep-alive"}
    for attempt in range(2):
        try:
            conn.request("POST", "/v1/chat/completions", body=payload, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"HTTP {resp.status}: {raw[:200]}")
            return conn, json.loads(raw)
        except Exception:
            try:
                conn.close()
            except Exception:
                pass
            conn = http.client.HTTPConnection(host, port, timeout=90)
            if attempt == 1:
                raise
    raise RuntimeError("unreachable")


def extract_split(
    conn: http.client.HTTPConnection,
    host: str,
    port: int,
    items: list[tuple[str, str | None]],
    target_count: int,
    max_tokens: int,
    split_name: str,
    out_kd_path: Path,
    out_jsonl_path: Path,
) -> tuple[http.client.HTTPConnection, list[dict], dict]:
    records, seen_prompts = load_spotless_existing_g04kd(out_kd_path)
    if len(records) > target_count:
        records = records[:target_count]
    resumed_n = len(records)
    stats = {
        "resumed_spotless": resumed_n,
        "queried": 0,
        "accepted_new": 0,
        "rejected_finish_length": 0,
        "rejected_purity_or_refusal": 0,
        "rejected_byte_mismatch": 0,
        "cjk_candidates_filtered_in_trie": 0,
        "total_resp_bytes": sum(len(r["byte_dists"]) for r in records),
        "total_nnz_entries": sum(sum(len(d) for d in r["byte_dists"]) for r in records),
        "multi_cand_byte_positions": sum(sum(1 for d in r["byte_dists"] if len(d) > 1) for r in records),
    }
    write_g04kd_and_jsonl(out_kd_path, out_jsonl_path, records)
    print(f"  [{split_name}] Resumed {resumed_n}/{target_count} spotless JIS-0208 records", flush=True)
    if len(records) >= target_count:
        return conn, records, stats

    t0 = time.time()
    for u_prompt, g_ctx in items:
        if len(records) >= target_count:
            break
        if u_prompt in seen_prompts:
            continue
        seen_prompts.add(u_prompt)
        stats["queried"] += 1
        conn, data = query_qwenling(conn, host, port, u_prompt, g_ctx, max_tokens)
        choice = data["choices"][0]
        finish = choice.get("finish_reason", "")
        text = (choice.get("message") or {}).get("content") or ""
        lps = ((choice.get("logprobs") or {}).get("content")) or []

        if finish != "stop" or not text.strip():
            stats["rejected_finish_length"] += 1
            continue
        if not is_spotless_japanese_response(text):
            stats["rejected_purity_or_refusal"] += 1
            continue

        recon = bytearray()
        byte_dists: list[list[tuple[int, float]]] = []
        cjk_filt_here = 0
        for tok_e in lps:
            cb, bdists, dropped = marginalize_token_to_bytes(tok_e)
            if not cb:
                continue
            recon.extend(cb)
            byte_dists.extend(bdists)
            cjk_filt_here += dropped

        if bytes(recon) != text.encode("utf-8"):
            stats["rejected_byte_mismatch"] += 1
            continue

        eos_b = b"<|end|>"
        resp_with_eos = bytes(recon) + eos_b
        for eb in eos_b:
            byte_dists.append([(eb, 1.0)])

        prefix_b = f"<|user|>\n{u_prompt}\n<|assistant|>\n".encode("utf-8")
        seq_b = prefix_b + resp_with_eos
        if len(seq_b) > 2048:
            stats["rejected_finish_length"] += 1
            continue

        records.append({"prompt_len": len(prefix_b), "seq_bytes": seq_b, "byte_dists": byte_dists})
        stats["accepted_new"] += 1
        stats["cjk_candidates_filtered_in_trie"] += cjk_filt_here
        stats["total_resp_bytes"] += len(byte_dists)
        for d in byte_dists:
            stats["total_nnz_entries"] += len(d)
            if len(d) > 1:
                stats["multi_cand_byte_positions"] += 1

        if stats["accepted_new"] % 20 == 0 or len(records) == target_count:
            write_g04kd_and_jsonl(out_kd_path, out_jsonl_path, records)
            el = time.time() - t0
            mean_nnz = stats["total_nnz_entries"] / max(1, stats["total_resp_bytes"])
            multi_pct = 100.0 * stats["multi_cand_byte_positions"] / max(1, stats["total_resp_bytes"])
            print(
                f"  [{split_name} {len(records):3d}/{target_count:3d}] +{stats['accepted_new']} in {el:5.1f}s ({el/max(1,stats['accepted_new']):.2f}s/new) "
                f"| queried={stats['queried']} pure_rej={stats['rejected_purity_or_refusal']} len_rej={stats['rejected_finish_length']} "
                f"| cjk_trie_masked={stats['cjk_candidates_filtered_in_trie']} | mean_nnz={mean_nnz:.2f} ({multi_pct:.1f}% multi-branch)",
                flush=True,
            )

    write_g04kd_and_jsonl(out_kd_path, out_jsonl_path, records)
    return conn, records, stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18089)
    ap.add_argument("--train-target", type=int, default=320)
    ap.add_argument("--val-target", type=int, default=48)
    ap.add_argument("--max-tokens", type=int, default=136)
    ap.add_argument("--out-dir", default="data/galois_03/s2_kd")
    args = ap.parse_args()

    rng = random.Random(20261224)
    magpie_tr = load_magpie_items(Path("data/galois_03/s2_sft/galois04_magpie_clean_sft_train.jsonl"))
    magpie_va = load_magpie_items(Path("data/galois_03/s2_sft/galois04_magpie_clean_sft_val.jsonl"))
    wiki_items = load_grounded_wiki_items(
        Path("data/galois_03/s1b_cooldown/galois03_s1b_cooldown_3p5g_train.utf8"),
        want=1200,
    )
    rng.shuffle(magpie_tr)
    rng.shuffle(magpie_va)

    wiki_va = wiki_items[:80]
    wiki_tr = wiki_items[80:]

    train_items = []
    for i in range(max(len(wiki_tr), len(magpie_tr))):
        if i < len(wiki_tr):
            train_items.append(wiki_tr[i])
        if i < len(magpie_tr):
            train_items.append(magpie_tr[i])

    val_items = []
    for i in range(max(len(wiki_va), len(magpie_va))):
        if i < len(wiki_va):
            val_items.append(wiki_va[i])
        if i < len(magpie_va):
            val_items.append(magpie_va[i])

    val_p_set = {u for (u, _) in val_items[: args.val_target * 3]}
    train_items = [(u, c) for (u, c) in train_items if u not in val_p_set]

    print(
        f"[Qwen4-35B-A3B v2 Grounded Byte-Trie KD Extractor] grounded_wiki={len(wiki_items)} magpie_tr={len(magpie_tr)} | train_pool={len(train_items)} val_pool={len(val_items)}",
        flush=True,
    )
    out_dir = Path(args.out_dir)
    conn = http.client.HTTPConnection(args.host, args.port, timeout=90)

    conn, va_recs, va_stats = extract_split(
        conn,
        args.host,
        args.port,
        val_items,
        args.val_target,
        args.max_tokens,
        "VAL",
        out_dir / "galois04_qwen4_35ba3b_kd_val.g04kd",
        out_dir / "galois04_qwen4_35ba3b_kd_val.jsonl",
    )
    conn, tr_recs, tr_stats = extract_split(
        conn,
        args.host,
        args.port,
        train_items,
        args.train_target,
        args.max_tokens,
        "TRAIN",
        out_dir / "galois04_qwen4_35ba3b_kd_train.g04kd",
        out_dir / "galois04_qwen4_35ba3b_kd_train.jsonl",
    )
    try:
        conn.close()
    except Exception:
        pass

    manifest = {
        "created_at_unix": int(time.time()),
        "closed_llm_synthetic_data_pct": 0.0,
        "teacher_model": "Qwen/Qwen4-35B-A3B (Compact .strata + PLE-Q4.gguf + DFly2)",
        "teacher_license": "Apache-2.0",
        "prompt_sources": [
            "llm-jp/magpie-sft-v1.0 (Apache-2.0)",
            "FMA03/jp-wiki-knowledge-pack & HuggingFaceFW/finewiki:ja_leads (Open-Book Grounded Context Distillation)",
        ],
        "method": "Exact Top-20 Prefix-Trie Byte-Marginalized Soft-Target Distribution + JIS X 0208 (euc_jp) & English-Fragment Filter",
        "train_records": len(tr_recs),
        "val_records": len(va_recs),
        "train_stats": tr_stats,
        "val_stats": va_stats,
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as mf:
        json.dump(manifest, mf, ensure_ascii=False, indent=2)
    print(f"[DONE] Saved {len(tr_recs)} train + {len(va_recs)} val spotless Byte-Trie KD records to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
