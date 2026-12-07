#!/usr/bin/env bash
set -euo pipefail

STEPS="${1:-100}"
EVAL_EVERY="${2:-50}"
OUT_DIR="grid_logs"
mkdir -p "$OUT_DIR"

SUMMARY="$OUT_DIR/summary.md"
cat > "$SUMMARY" << 'EOF'
| Arch | FFN | Params | Peak VRAM (MB) | Speed (tok/s) | Val@mid | Val@final |
|---|---|---:|---:|---:|---:|---:|
EOF

ARCHS=(llama gated_dsca lifting_dsca)
FFNS=(relu2 shared_moe looped_ffn block_pkm)

for arch in "${ARCHS[@]}"; do
  for ffn in "${FFNS[@]}"; do
    tag="${arch}_${ffn}"
    csv="${OUT_DIR}/${tag}.csv"
    log="${OUT_DIR}/${tag}.log"
    rm -f "$csv" "$log"
    echo ">>> Running ${tag} (steps=${STEPS}) ..."
    ./target/release/galois-rs train \
      --arch "$arch" --ffn "$ffn" \
      --dim 512 --heads 8 --layers 8 --seq 1024 \
      --batch 8 --grad-accum 2 --steps "$STEPS" \
      --v-res --opt muon --adaptive-head 8192 --tail-rank 192 \
      --train data/train.bin --val data/val.bin \
      --log-every 25 --eval-every "$EVAL_EVERY" \
      --log-csv "$csv" | tee "$log"

    params=$(grep -oE '[0-9]+\.[0-9]+M params' "$log" | head -n1 | awk '{print $1}')
    vram=$(grep -oE 'peak_vram = [0-9]+' "$log" | tail -n1 | awk '{print $3}')
    tok_s=$(grep 'tok/s' "$log" | tail -n1 | grep -oE '[0-9]+ tok/s' | awk '{print $1}')
    vals=($(grep 'val_loss =' "$log" | grep -oE 'val_loss = [0-9]+\.[0-9]+' | awk '{print $3}'))
    val_mid="${vals[0]:-N/A}"
    val_fin="${vals[-1]:-N/A}"

    row="| ${arch} | ${ffn} | ${params:-N/A} | ${vram:-N/A} | ${tok_s:-N/A} | ${val_mid} | ${val_fin} |"
    echo "$row" >> "$SUMMARY"
    echo "$row"
  done
done

echo ""
echo "=== 12-Combination FFN-Replacement Grid Summary ==="
cat "$SUMMARY"
