#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p checkpoints_flagship/255m
BIN="./target/release/flagship_runner"

echo "[$(date -Iseconds)] Starting Galois Unified Flagship 255M (252.73M) Progressive Pipeline..."

# Phase 1: 60-minute Foundation Pretrain (EN 2.15GB + JA 158MB + Rust/CUDA 47MB)
"$BIN" pretrain \
  --tier 255m \
  --minutes 60 \
  --batch 4 \
  --seq 1024 \
  --accum 2 \
  --lr 4.5e-4 \
  --eval-every-s 180 \
  --ckpt-dir checkpoints_flagship/255m

# Phase 2: 15-minute Stage-2 Chat SFT Checkpoint #1 (206k JA/EN/Code turns -> chat.galois ready at ~75m!)
"$BIN" sft \
  --from checkpoints_flagship/255m/best.galois \
  --out checkpoints_flagship/255m/chat.galois \
  --minutes 15 \
  --batch 4 \
  --seq 1024 \
  --accum 2 \
  --lr 1.8e-4

# Phase 3: 120-minute Extended Deep Pretrain Continuation -> Final 25-minute Chat SFT Polish
"$BIN" pretrain \
  --tier 255m \
  --resume checkpoints_flagship/255m/best.galois \
  --minutes 120 \
  --batch 4 \
  --seq 1024 \
  --accum 2 \
  --lr 2.4e-4 \
  --eval-every-s 240 \
  --ckpt-dir checkpoints_flagship/255m

"$BIN" sft \
  --from checkpoints_flagship/255m/best.galois \
  --out checkpoints_flagship/255m/chat.galois \
  --minutes 25 \
  --batch 4 \
  --seq 1024 \
  --accum 2 \
  --lr 1.2e-4

echo "[$(date -Iseconds)] Galois Unified Flagship 255M Full Pipeline Complete!"
