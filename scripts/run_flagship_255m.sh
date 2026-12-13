#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p checkpoints_flagship/255m
BIN="./target/release/flagship_runner"
CKPT_DIR="checkpoints_flagship/255m"
LATEST_CKPT="${CKPT_DIR}/latest.galois"
BEST_CKPT="${CKPT_DIR}/best.galois"
SFT_DATA="${SFT_DATA:-data/flagship/chat_sft_curated.bin}"

if [[ ! -f "$SFT_DATA" ]]; then
  SFT_DATA="data/flagship/chat_sft_train.bin"
fi

# Standard Pretrain-Dominant Budget (~95.5% Stage-1 Pretrain / ~4.5% Lightweight Curated Stage-2 SFT):
#   - Fresh run:  210m continuous Pretrain + 10m curated SFT (220m total)
#   - Resume run: defaults to 192m remaining continuous Pretrain (+ ~18m saved = 210m total) + 10m curated SFT
RESUME_ARGS=()
if [[ -f "$LATEST_CKPT" ]]; then
  PRETRAIN_MINS="${PRETRAIN_MINS:-192}"
  PRETRAIN_LR="${PRETRAIN_LR:-4.0e-4}"
  RESUME_ARGS=(--resume "$LATEST_CKPT")
  echo "[$(date -Iseconds)] Resuming Galois Flagship 255M (252.73M) from ${LATEST_CKPT} (Pretrain=${PRETRAIN_MINS}m @ lr=${PRETRAIN_LR}, SFT=${SFT_MINS:-10}m)..."
else
  PRETRAIN_MINS="${PRETRAIN_MINS:-210}"
  PRETRAIN_LR="${PRETRAIN_LR:-4.5e-4}"
  echo "[$(date -Iseconds)] Starting Galois Flagship 255M (252.73M) Continuous Pipeline (Pretrain=${PRETRAIN_MINS}m @ lr=${PRETRAIN_LR}, SFT=${SFT_MINS:-10}m)..."
fi

SFT_MINS="${SFT_MINS:-10}"
SFT_LR="${SFT_LR:-8.0e-5}"

# Stage 1 (~95.5% compute): Continuous One-Pass Multilingual + Code Pretrain
#   Streams: EN (2.15 GB) + JA (158 MB) + Rust/CUDA (47 MB)
"$BIN" pretrain \
  --tier 255m \
  "${RESUME_ARGS[@]}" \
  --minutes "$PRETRAIN_MINS" \
  --batch 4 \
  --seq 1024 \
  --accum 2 \
  --lr "$PRETRAIN_LR" \
  --eval-every-s 180 \
  --ckpt-dir "$CKPT_DIR"

# Stage 2 (~4.5% compute): Lightweight Curated Chat & Code SFT Alignment (EOS=256, non-truncated turns)
"$BIN" sft \
  --from "$BEST_CKPT" \
  --out "${CKPT_DIR}/chat.galois" \
  --data "$SFT_DATA" \
  --minutes "$SFT_MINS" \
  --batch 4 \
  --seq 1024 \
  --accum 2 \
  --lr "$SFT_LR"

echo "[$(date -Iseconds)] Galois Unified Flagship 255M Pipeline Complete! Ready: ./target/release/galois chat --model ${CKPT_DIR}/chat.galois"
