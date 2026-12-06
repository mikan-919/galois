#!/usr/bin/env python3
"""
Prepare Chinchilla-optimal u16 GPT-2 BPE token shards for galois-rs.

For 122M Galois / Llama++:
  Chinchilla optimal D = 20 * N = 2.44B tokens (~4.88 GB as uint16).

Supports:
  1. FineWeb-Edu sample-10BT streaming (`--source fineweb-edu`, requires `datasets` & `tiktoken`)
  2. Any local text file (`--source /path/to/corpus.txt`, requires `tiktoken`)

Usage:
    # Full Chinchilla 2.44B tokens from FineWeb-Edu:
    python3 scripts/prepare_chinchilla.py --source fineweb-edu --target-tokens 2440000000 --out-dir data

    # Smaller 50M-token quick test shard:
    python3 scripts/prepare_chinchilla.py --source fineweb-edu --target-tokens 50000000 --out-dir data
"""

import argparse
import array
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=str, default="fineweb-edu", help="'fineweb-edu' or path to local .txt")
    parser.add_argument("--target-tokens", type=int, default=2_440_000_000)
    parser.add_argument("--val-tokens", type=int, default=2_000_000)
    parser.add_argument("--out-dir", type=str, default="data")
    args = parser.parse_args()

    import tiktoken

    enc = tiktoken.get_encoding("gpt2")
    eot = enc.eot_token

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    val_path = out_dir / "val.bin"
    train_path = out_dir / "train.bin"

    def text_stream():
        if args.source == "fineweb-edu":
            from datasets import load_dataset

            ds = load_dataset("HuggingFaceFW/fineweb-edu", name="sample-10BT", split="train", streaming=True)
            for row in ds:
                yield row["text"]
        else:
            with open(args.source, "r", encoding="utf-8", errors="ignore") as f:
                while True:
                    chunk = f.read(1_000_000)
                    if not chunk:
                        break
                    yield chunk

    val_written = 0
    train_written = 0
    buf = array.array("H")

    with open(val_path, "wb") as fv, open(train_path, "wb") as ft:
        for text in text_stream():
            ids = enc.encode(text, disallowed_special=())
            ids.append(eot)
            buf.extend(ids)
            if len(buf) >= 1_000_000:
                if val_written < args.val_tokens:
                    take = min(len(buf), args.val_tokens - val_written)
                    buf[:take].tofile(fv)
                    val_written += take
                    del buf[:take]
                if len(buf) > 0 and train_written < args.target_tokens:
                    take = min(len(buf), args.target_tokens - train_written)
                    buf[:take].tofile(ft)
                    train_written += take
                    del buf[:take]
                if train_written % 20_000_000 < 1_000_000:
                    print(f"Progress: train={train_written/1e6:.1f}M / {args.target_tokens/1e6:.1f}M | val={val_written/1e6:.2f}M")
                if train_written >= args.target_tokens and val_written >= args.val_tokens:
                    break
        if len(buf) > 0 and train_written < args.target_tokens:
            take = min(len(buf), args.target_tokens - train_written)
            buf[:take].tofile(ft)
            train_written += take

    print(f"Done! Wrote {train_path} ({train_written:,} tokens) and {val_path} ({val_written:,} tokens).")


if __name__ == "__main__":
    main()
