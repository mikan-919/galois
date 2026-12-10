#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

mkdir -p checkpoints_ja logs_ja
CKPT="checkpoints_ja/kvmerge_unb_05b_ja.ckpt"
CSV="logs_ja/kvmerge_unb_05b_ja.csv"
SEED=$(( $(date +%s) % 1000000 ))

RESUME_ARG=()
if [ -f "$CKPT" ]; then
    echo "[train_ja_05b] Resuming from existing checkpoint: $CKPT (stream seed=$SEED)"
    RESUME_ARG=(--resume "$CKPT")
else
    echo "[train_ja_05b] Starting fresh 0.515B Japanese kvmerge_unb infinite WSD run (stream seed=$SEED)"
fi

echo "[train_ja_05b] Stop anytime with Ctrl+C (atomic save every 30 steps ≈ ~4.5 min, 32,768 tok/step)."

uv run --with datasets --with tokenizers python scripts/stream_ja.py \
    --stream --seq 2048 --shuffle-blocks 256 --seed "$SEED" \
| ./target/release/galois-rs train \
    --arch kvmerge_unb --ffn relu2 \
    --train-stream \
    --vocab 32768 --dim 1280 --heads 20 --layers 24 \
    --seq 2048 --batch 1 --grad-accum 16 --local-blocks --swa-prefix 16 \
    --steps 1000000 --lr 3e-4 --wsd --opt muon \
    --val data/val_ja.bin \
    --log-every 5 --eval-every 50 --save-every 30 \
    --save "$CKPT" --log-csv "$CSV" \
    "${RESUME_ARG[@]}"
