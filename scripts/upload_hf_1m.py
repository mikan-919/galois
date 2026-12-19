#!/usr/bin/env python3
"""Uploads `dist/hf_galois_1m/` (`983,658` params) to Hugging Face Hub (`mikan-919/galois-1m`).

Zero external Python dependencies required (uses Python 3 stdlib HTTPS + Git-LFS from `upload_hf.py`).
Reads `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` or `~/.cache/huggingface/token`.

Usage:
  /run/current-system/sw/bin/uv run python scripts/upload_hf_1m.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upload_hf import format_bytes, resolve_hf_token, upload_with_stdlib  # noqa: E402

DEFAULT_REPO_ID = "mikan-919/galois-1m"
RELEASE_FILES = [
    "README.md",
    "config.json",
    "configuration_galois_1m.py",
    "modeling_galois_1m.py",
    "inference.py",
    "evaluation_summary.json",
    "model.safetensors",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload Galois-1M release bundle to Hugging Face Hub.")
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument(
        "--dist-dir",
        default=str(Path(__file__).resolve().parent.parent / "dist/hf_galois_1m"),
    )
    ap.add_argument("--private", action="store_true", help="Create repo as private if not yet created.")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--token", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dist_dir = Path(args.dist_dir)
    plan: list[tuple[Path, str]] = []
    total_bytes = 0
    print(f"[galois-1m] Preparing upload plan -> https://huggingface.co/{args.repo_id}")
    for fname in RELEASE_FILES:
        src = dist_dir / fname
        if not src.is_file():
            print(f"[error] Missing required release artifact: {src}", file=sys.stderr)
            return 1
        sz = src.stat().st_size
        total_bytes += sz
        plan.append((src, fname))
        print(f"  [plan] {fname:<28s} ({format_bytes(sz)})")
    print(f"  [total] {len(plan)} files, {format_bytes(total_bytes)}")

    if args.dry_run:
        return 0

    token = resolve_hf_token(args.token)
    if not token:
        print(
            "\n[action-required] Hugging Face Write Token was not found in `HF_TOKEN` or `~/.cache/huggingface/token`.\n"
            "Save your Hugging Face Write Token locally (never paste it in chat!) and re-run:\n"
            "  mkdir -p ~/.cache/huggingface && chmod 700 ~/.cache/huggingface\n"
            "  read -rsp 'HF Write Token: ' T && printf '%s' \"$T\" > ~/.cache/huggingface/token && unset T && chmod 600 ~/.cache/huggingface/token\n"
            "  /run/current-system/sw/bin/uv run python scripts/upload_hf_1m.py",
            file=sys.stderr,
        )
        return 2

    upload_with_stdlib(
        repo_id=args.repo_id,
        files=plan,
        token=token,
        private=args.private,
        revision=args.revision,
        commit_prefix="feat(galois-1m)",
        commit_summary="feat(galois-1m): release Pure Galois Waterfall-Council v3.2-1M (983,658 params)",
    )
    print(f"\n[done] Live Model URL: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
