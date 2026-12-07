#!/usr/bin/env bash
set -euo pipefail

OUT_DIR="grid_logs/radical_10m"
mkdir -p "$OUT_DIR"

SUMMARY="$OUT_DIR/summary.md"
cat > "$SUMMARY" << 'EOF'
| FFN (WSD) | Params | Peak VRAM (MB) | Speed (tok/s) | Val@100 | Val@200 | Val@300 | Val@400 | Val@500 | Val@600 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
EOF

for ffn in relu2 engram bit2_wide bit2_12d engram_bit2; do
  csv="${OUT_DIR}/dsca_${ffn}_10m.csv"
  log="${OUT_DIR}/dsca_${ffn}_10m.log"
  rm -f "$csv" "$log"
  echo ">>> [$(date +%H:%M:%S)] Starting gated_dsca + ${ffn} --wsd (600 steps = 9.83M tok)..."
  ./target/release/galois-rs train \
    --arch gated_dsca --ffn "$ffn" --wsd \
    --dim 512 --heads 8 --layers 8 --seq 1024 \
    --batch 8 --grad-accum 2 --steps 600 \
    --v-res --opt muon --adaptive-head 8192 --tail-rank 192 \
    --train data/train.bin --val data/val.bin \
    --log-every 25 --eval-every 100 \
    --log-csv "$csv" > "$log" 2>&1

  params=$(grep -oE '[0-9]+\.[0-9]+M params' "$log" | head -n1 | awk '{print $1}')
  vram=$(grep -oE 'peak_vram = [0-9]+' "$log" | tail -n1 | awk '{print $3}')
  tok_s=$(grep 'tok/s' "$log" | tail -n1 | grep -oE '[0-9]+ tok/s' | awk '{print $1}')
  vals=($(grep 'val_loss =' "$log" | grep -oE 'val_loss = [0-9]+\.[0-9]+' | awk '{print $3}'))
  row="| ${ffn} | ${params:-N/A} | ${vram:-N/A} | ${tok_s:-N/A} | ${vals[0]:-N/A} | ${vals[1]:-N/A} | ${vals[2]:-N/A} | ${vals[3]:-N/A} | ${vals[4]:-N/A} | ${vals[5]:-N/A} |"
  echo "$row" >> "$SUMMARY"
  echo ">>> [$(date +%H:%M:%S)] Done: $row"
done

echo ""
echo "=== 5-Way Radical Non-FFN 10M-Token WSD Showdown Complete ==="
cat "$SUMMARY"
