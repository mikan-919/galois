# galois-rs — Project Galois (CausalLiftingLM) vs Llama++ in Pure Rust + CUDA

Zero-dependency Rust + custom CUDA C++ **training & inference** engine for
**Project Galois v1.0 (`galois_d3_swa`: `1@SWA(256) + [2@L/2, 2@L/4, 6@L/8] + 1@SWA(256)`)**
and a 12-layer **Llama++ Transformer** baseline.

## Highlights
- **Zero external Rust crates** (`std` only) + `flake.nix` (NixOS/WSL2 ready).
- **Complete Forward + Backward + Cross-Entropy + Fused AdamW CUDA kernels** (`kernels/galois_kernels.cu`):
  - cuBLAS TF32 GEMM (`forward`, `dX`, `dW`)
  - Warp-shuffle `RMSNorm` (fwd/bwd), offset `RoPE` (fwd/bwd), fused `SwiGLU` (fwd/bwd)
  - $O(1)$-SRAM Online-Softmax Causal / Sliding-Window Attention (fwd + LSE + atomic-free 2-pass bwd)
  - Fused Depthwise Causal Conv1d (`k=5`, fwd/bwd) & Fused Lifting Split/Interleave (fwd/bwd)
- **Built-in mathematical verification (`cargo test --release`)**:
  - Finite-difference gradient check across all Galois lifting + SWA + RoPE parameters on odd `L=19`
  - AdamW convergence sanity tests for both `GaloisModel` and `LlamaModel`
  - Lifting invertibility (`~1e-7`), strict causality (`0.0`), and cross-window `Prefill + Decode` equivalence (`0.0`)

## 1. Prepare Chinchilla-Optimal 125M Dataset (2.44B tokens = 4.88 GB `u16`)

For `122M` parameters ($d=768, H=12, L=12$, GPT-2 BPE `vocab=50257`), Chinchilla optimal is $D \approx 20N = \mathbf{2.44\text{B}}$ tokens:

```bash
# Stream 2.44B GPT-2 BPE tokens from FineWeb-Edu into u16 shards (data/train.bin & data/val.bin)
python3 scripts/prepare_chinchilla.py --source fineweb-edu --target-tokens 2440000000 --out-dir data
```

## 2. Train 125M Galois vs Llama++ in Rust + CUDA

```bash
nix develop

# Verify finite-difference gradients, causality, and KV equivalence:
cargo test --release

# Train 122M Project Galois (2.44B tokens = 74,500 steps x 32,768 tok/step):
cargo run --release --features cuda -- train \
  --arch galois --train data/train.bin --val data/val.bin \
  --dim 768 --heads 12 --layers 12 --seq 2048 --grad-accum 16 \
  --steps 74500 --lr 6e-4 --save galois_125m.galois

# Train 122M Llama++ baseline under identical Chinchilla budget:
cargo run --release --features cuda -- train \
  --arch llama --train data/train.bin --val data/val.bin \
  --dim 768 --heads 12 --layers 12 --seq 2048 --grad-accum 16 \
  --steps 74500 --lr 6e-4 --save llama_125m.galois
```

## 3. 1K–16K Long-Context KV-Cache Inference Benchmark

```bash
cargo run --release --features cuda -- --lengths 1024,4096,8192,16384 --decode 64
```
