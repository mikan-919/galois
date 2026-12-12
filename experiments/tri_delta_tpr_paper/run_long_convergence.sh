#!/usr/bin/env bash
set -euo pipefail

# Tri-Delta TPR (SWA + DTPR-H) Long-Convergence 3-Scale Suite
# Usage:
#   ./experiments/tri_delta_tpr_paper/run_long_convergence.sh [50m|150m|300m|all]
# Run from the `galois/` directory.

STAGE="${1:-all}"
LOG_DIR="experiments/tri_delta_tpr_paper/logs/long_conv"
BIN="./target/release/galois"
mkdir -p "$LOG_DIR"

if [[ ! -x "$BIN" ]]; then
  echo "[build] Release binary not found, building with CUDA..."
  nix develop -c cargo build --release --features cuda
fi

run_50m() {
  echo "=== [Stage 1/3] 50.6M Long Convergence (600s/model, 5 models, 64x extrap) ==="
  nix develop -c "$BIN" arch-arena scale-300m \
    --dim 512 --heads 8 --layers 16 \
    --seconds 600 --batch 4 --seq-len 512 --lr 6e-4 --seed 42 \
    --curve-every 60 --eval-lens 512,2048,8192,16384,32768 \
    | tee "$LOG_DIR/conv_50m_600s_seed42.log"
}

run_150m() {
  echo "=== [Stage 2/3] 156.2M Long Convergence (900s/model, 5 models, 64x extrap) ==="
  nix develop -c "$BIN" arch-arena scale-300m \
    --dim 768 --heads 12 --layers 22 \
    --seconds 900 --batch 4 --seq-len 512 --lr 6e-4 --seed 42 \
    --curve-every 90 --eval-lens 512,2048,8192,16384,32768 \
    | tee "$LOG_DIR/conv_150m_900s_seed42.log"
}

run_300m() {
  echo "=== [Stage 3/3] 302.8M Long Convergence (1200s/model, 5 models, 64x extrap) ==="
  nix develop -c "$BIN" arch-arena scale-300m \
    --dim 1024 --heads 16 --layers 24 \
    --seconds 1200 --batch 4 --seq-len 512 --lr 6e-4 --seed 42 \
    --curve-every 120 --eval-lens 512,2048,8192,16384,32768 \
    | tee "$LOG_DIR/conv_300m_1200s_seed42.log"
}

case "$STAGE" in
  50m)  run_50m ;;
  150m) run_150m ;;
  300m) run_300m ;;
  all)
    run_50m
    run_150m
    run_300m
    ;;
  *)
    echo "Usage: $0 [50m|150m|300m|all]" >&2
    exit 1
    ;;
esac

echo "=== Long-Convergence Suite ($STAGE) Completed ==="
