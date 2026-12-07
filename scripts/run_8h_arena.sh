#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="logs_8h"
CKPT_DIR="checkpoints_8h"
mkdir -p "$OUT_DIR" "$CKPT_DIR"

SUMMARY="$OUT_DIR/summary.md"
cat > "$SUMMARY" << 'EOF'
# 8-Hour Arena (4h Llama++ v2 vs 4h GaloisV2, seq=2048, ~100M Iso-Param)

| Model | Params | Steps | Tokens | Peak VRAM (MB) | Avg Speed (tok/s) | Final Val |
|---|---:|---:|---:|---:|---:|---:|
EOF

run_one() {
  local name="$1"
  local arch="$2"
  local ffn_flag="$3"
  local steps="$4"
  local csv="${OUT_DIR}/${name}.csv"
  local log="${OUT_DIR}/${name}.log"
  local ckpt="${CKPT_DIR}/${name}.ckpt"

  rm -f "$csv" "$log"
  echo ">>> [$(date '+%Y-%m-%d %H:%M:%S')] Starting ${name} (4h max, steps=${steps})..."
  # shellcheck disable=SC2086
  ./target/release/galois-rs train \
    --arch "$arch" $ffn_flag --wsd \
    --dim 768 --heads 12 --layers 12 --seq 2048 \
    --batch 4 --grad-accum 4 --steps "$steps" --max-minutes 240 \
    --v-res --opt muon --adaptive-head 8192 --tail-rank 192 \
    --train data/train.bin --val data/val.bin \
    --log-every 50 --eval-every 500 --save-every 1000 \
    --save "$ckpt" --log-csv "$csv" > "$log" 2>&1

  local params vram tok_s final_val final_step tokens
  params=$(grep -oE '[0-9]+\.[0-9]+M params' "$log" | head -n1 | awk '{print $1}')
  vram=$(grep -oE 'peak_vram = [0-9]+' "$log" | tail -n1 | awk '{print $3}')
  tok_s=$(grep 'tok/s' "$log" | tail -n5 | grep -oE '[0-9]+ tok/s' | awk '{sum+=$1; n++} END{if(n>0) printf "%.0f", sum/n; else print "N/A"}')
  final_val=$(grep -E 'val_loss = [0-9]+\.[0-9]+' "$log" | tail -n1 | grep -oE '[0-9]+\.[0-9]+' | head -n1)
  final_step=$(grep -E 'step +[0-9]+/' "$log" | tail -n1 | awk '{print $2}' | cut -d/ -f1)
  tokens=$(( ${final_step:-0} * 32768 ))

  local row="| ${name} | ${params:-N/A} | ${final_step:-N/A} | ${tokens} | ${vram:-N/A} | ${tok_s:-N/A} | ${final_val:-N/A} |"
  echo "$row" >> "$SUMMARY"
  echo ">>> [$(date '+%Y-%m-%d %H:%M:%S')] Finished ${name}: $row"
}

run_one "llama_v2_4h" "llama" "--ffn relu2" 6700
run_one "galois_v2_4h" "galois_v2" "" 6500

echo ""
echo "=== 8-Hour Arena Complete ==="
cat "$SUMMARY"
