#!/usr/bin/env python3
"""Uploads `dist/hf_galois_mes_moe/` (6-scale `981K -> 33K` Waterfall × MES-MoE ladder + experiment JSONs)
to Hugging Face Hub (`mikan-919/galois-01`).

Zero external Python dependencies required (uses Python 3 stdlib HTTPS + Git-LFS from `upload_hf.py`).
Reads `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` or `~/.cache/huggingface/token`.

Usage:
  /run/current-system/sw/bin/uv run python scripts/upload_hf_mes_moe.py
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from upload_hf import format_bytes, resolve_hf_token, upload_with_stdlib  # noqa: E402

DEFAULT_REPO_ID = "mikan-919/galois-01"
SCALES = ("1m", "480k", "240k", "120k", "60k", "30k")

ROOT_FILES = [
    "README.md",
    "config.json",
    "configuration_galois_mes_moe.py",
    "modeling_galois_mes_moe.py",
    "inference.py",
    "scaling_summary.json",
    "model.safetensors",
]

SCALE_FILES = [
    "config.json",
    "configuration_galois_mes_moe.py",
    "modeling_galois_mes_moe.py",
    "model.safetensors",
    "best_wf_mes_moe.bin",
]

EXPERIMENT_FILES = [
    "experiments/waterfall_mes_moe_scaling.json",
    "experiments/waterfall_mes_moe_1m_conv.json",
    "experiments/waterfall_mes_moe_60k_conv.json",
]


def main() -> int:
    ap = argparse.ArgumentParser(description="Upload Galois Waterfall × MES-MoE 6-scale bundle to Hugging Face Hub.")
    ap.add_argument("--repo-id", default=DEFAULT_REPO_ID)
    ap.add_argument(
        "--dist-dir",
        default=str(Path(__file__).resolve().parent.parent / "dist/hf_galois_mes_moe"),
    )
    ap.add_argument("--private", action="store_true", help="Create repo as private if not yet created.")
    ap.add_argument("--revision", default="main")
    ap.add_argument("--token", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    dist_dir = Path(args.dist_dir)
    rel_paths: list[str] = list(ROOT_FILES)
    for sc in SCALES:
        for sf in SCALE_FILES:
            rel_paths.append(f"scales/{sc}/{sf}")
    for ef in EXPERIMENT_FILES:
        if (dist_dir / ef).is_file():
            rel_paths.append(ef)

    plan: list[tuple[Path, str]] = []
    total_bytes = 0
    print(f"[galois-01] Preparing 6-scale upload plan -> https://huggingface.co/{args.repo_id}")
    for rel in rel_paths:
        src = dist_dir / rel
        if not src.is_file():
            print(f"[error] Missing required release artifact: {src}", file=sys.stderr)
            return 1
        sz = src.stat().st_size
        total_bytes += sz
        plan.append((src, rel))
        print(f"  [plan] {rel:<46s} ({format_bytes(sz)})")
    print(f"  [total] {len(plan)} files across 6 scales (`1m..30k`), {format_bytes(total_bytes)}")

    if args.dry_run:
        return 0

    token = resolve_hf_token(args.token)
    if not token:
        print(
            "\n[action-required] Hugging Face Write Token was not found in `HF_TOKEN` or `~/.cache/huggingface/token`.\n"
            "Save your Hugging Face Write Token locally (never paste it in chat!) and re-run:\n"
            "  mkdir -p ~/.cache/huggingface && chmod 700 ~/.cache/huggingface\n"
            "  read -rsp 'HF Write Token: ' T && printf '%s' \"$T\" > ~/.cache/huggingface/token && unset T && chmod 600 ~/.cache/huggingface/token\n"
            "  /run/current-system/sw/bin/uv run python scripts/upload_hf_mes_moe.py",
            file=sys.stderr,
        )
        return 2

    upload_with_stdlib(
        repo_id=args.repo_id,
        files=plan,
        token=token,
        private=args.private,
        revision=args.revision,
        commit_prefix="feat(galois-01)",
        commit_summary="feat(galois-01): release 6-scale Waterfall x 4-Expert MES-MoE ladder (981K -> 33K)",
    )
    print(f"\n[done] Live Model URL: https://huggingface.co/{args.repo_id}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
