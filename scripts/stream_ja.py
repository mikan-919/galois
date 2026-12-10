#!/usr/bin/env python3
"""Zero-disk curated Japanese streaming pipeline for galois-rs.

Curated open balanced Japanese mix:
  - 60% hotchpotch/fineweb-2-edu-japanese (educational-filtered Web Japanese)
  - 25% KeisukeMiyamoto/CleanedWiki-jp (config='all', clean Japanese Wikipedia)
  - 15% globis-university/aozorabunko-clean (long-form Japanese literature)

Modes:
  1. Prepare tokenizer (32,768 Byte-Level BPE) + fixed val_ja.bin (~2 MB):
       uv run --with datasets --with tokenizers python scripts/stream_ja.py --prepare
  2. Stream shuffled u16 little-endian tokens to stdout (zero disk cache):
       uv run --with datasets --with tokenizers python scripts/stream_ja.py --stream | ./target/release/galois-rs train --train-stream ...
"""

import argparse
import array
import os
import random
import sys
import time
from pathlib import Path


def make_source_iter(name: str, cfg: str | None, skip_docs: int = 0):
    from datasets import load_dataset

    while True:
        try:
            ds = (
                load_dataset(name, cfg, split="train", streaming=True)
                if cfg
                else load_dataset(name, split="train", streaming=True)
            )
            skipped = 0
            for row in ds:
                txt = row.get("text", "")
                if not txt or len(txt) < 80:
                    continue
                if skipped < skip_docs:
                    skipped += 1
                    continue
                yield txt
            # Loop cleanly if a smaller source (like Aozora) finishes an epoch
            skip_docs = 0
        except Exception as e:
            print(f"[stream_ja] warn: {name} error ({e}), retrying in 3s...", file=sys.stderr, flush=True)
            time.sleep(3)


def mixed_text_stream(seed: int = 42, skip_val_docs: int = 0):
    rng = random.Random(seed)
    iters = [
        make_source_iter("hotchpotch/fineweb-2-edu-japanese", None, skip_docs=skip_val_docs),
        make_source_iter("KeisukeMiyamoto/CleanedWiki-jp", "all", skip_docs=skip_val_docs // 2),
        make_source_iter("globis-university/aozorabunko-clean", None, skip_docs=skip_val_docs // 5),
    ]
    weights = [0.60, 0.25, 0.15]
    while True:
        r = rng.random()
        idx = 0 if r < weights[0] else (1 if r < weights[0] + weights[1] else 2)
        yield next(iters[idx])


def prepare(out_dir: Path, vocab_size: int, val_tokens: int, tok_train_chars: int):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers

    out_dir.mkdir(parents=True, exist_ok=True)
    tok_path = out_dir / "tokenizer_ja.json"
    val_path = out_dir / "val_ja.bin"

    print(f"[prepare] Collecting ~{tok_train_chars/1e6:.1f}M chars from curated 3-way JA mix...", file=sys.stderr, flush=True)
    stream = mixed_text_stream(seed=12345, skip_val_docs=0)
    samples = []
    total_chars = 0
    for txt in stream:
        samples.append(txt)
        total_chars += len(txt)
        if total_chars >= tok_train_chars:
            break

    print(f"[prepare] Collected {len(samples):,} docs ({total_chars:,} chars). Training {vocab_size}-vocab ByteLevel BPE...", file=sys.stderr, flush=True)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=2,
        special_tokens=["<|endoftext|>"],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(samples, trainer=trainer)
    tok.save(str(tok_path))
    eot_id = tok.token_to_id("<|endoftext|>")
    print(f"[prepare] Saved tokenizer -> {tok_path} (vocab={tok.get_vocab_size()}, eot_id={eot_id})", file=sys.stderr, flush=True)

    # Measure Japanese fertility
    test_ja = "人工知能と大規模言語モデルの学習効率を高めるため、非隣接キー・バリュー圧縮アルゴリズムを設計した。"
    enc_ids = tok.encode(test_ja).ids
    print(f"[prepare] Sample JA ({len(test_ja)} chars) -> {len(enc_ids)} tokens ({len(enc_ids)/len(test_ja):.2f} tok/char)", file=sys.stderr, flush=True)

    # Build fixed val_ja.bin from the next docs in the stream
    val_buf = array.array("H")
    while len(val_buf) < val_tokens:
        txt = next(stream)
        ids = tok.encode(txt).ids
        val_buf.extend(ids)
        val_buf.append(eot_id)
    val_buf = val_buf[:val_tokens]
    with open(val_path, "wb") as f:
        val_buf.tofile(f)
    print(f"[prepare] Saved fixed val shard -> {val_path} ({len(val_buf):,} tokens, {val_path.stat().st_size/1e6:.2f} MB)", file=sys.stderr, flush=True)


def run_stream(tok_path: Path, seq_len: int, shuffle_blocks: int, seed: int):
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(tok_path))
    eot_id = tok.token_to_id("<|endoftext|>")
    block_len = seq_len + 1  # galois-rs reads seq_len + 1 per window (x = ..seq_len, y = 1..seq_len+1)
    rng = random.Random(seed)

    # Skip initial docs used for tokenizer + val
    text_it = mixed_text_stream(seed=seed, skip_val_docs=15000)
    tok_queue = array.array("H")
    reservoir: list[bytes] = []
    out = sys.stdout.buffer

    print(f"[stream] Filling shuffle reservoir ({shuffle_blocks} blocks x {block_len} tok)...", file=sys.stderr, flush=True)
    while len(reservoir) < shuffle_blocks:
        txt = next(text_it)
        tok_queue.extend(tok.encode(txt).ids)
        tok_queue.append(eot_id)
        while len(tok_queue) >= block_len and len(reservoir) < shuffle_blocks:
            reservoir.append(tok_queue[:block_len].tobytes())
            del tok_queue[:block_len]

    print(f"[stream] Streaming u16 tokens to stdout (zero disk usage)...", file=sys.stderr, flush=True)
    try:
        while True:
            txt = next(text_it)
            tok_queue.extend(tok.encode(txt).ids)
            tok_queue.append(eot_id)
            while len(tok_queue) >= block_len:
                new_blk = tok_queue[:block_len].tobytes()
                del tok_queue[:block_len]
                idx = rng.randrange(len(reservoir))
                out.write(reservoir[idx])
                reservoir[idx] = new_blk
            out.flush()
    except BrokenPipeError:
        pass


def main():
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--out-dir", type=str, default="data")
    parser.add_argument("--vocab-size", type=int, default=32768)
    parser.add_argument("--val-tokens", type=int, default=1_048_576)
    parser.add_argument("--tok-train-chars", type=int, default=15_000_000)
    parser.add_argument("--seq", type=int, default=2048)
    parser.add_argument("--shuffle-blocks", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    if args.prepare:
        prepare(out_dir, args.vocab_size, args.val_tokens, args.tok_train_chars)
    if args.stream:
        run_stream(out_dir / "tokenizer_ja.json", args.seq, args.shuffle_blocks, args.seed)


if __name__ == "__main__":
    main()
