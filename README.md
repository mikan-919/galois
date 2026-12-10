# galois-rs — MES-KV: Constant-Memory Explicit Softmax KV with Query-Aligned Key-Shift

Zero-dependency Rust + custom CUDA C++ training & inference engine featuring **MES-KV (Memory-Eviction Slot KV)**, **Gated DeltaNet (BF16 Tensor-Core WY)**, **Sliding-Window Attention (SWA)**, and **Full Causal Attention** baselines.

All results below are measured directly on a single **NVIDIA RTX 5060 Ti (16 GB)** using identical seeds and fresh non-repeating data from a 2.15B-byte English corpus (`/home/nixos/.hyph/data/{train,val}.bin`) and synthetic associative recall benchmarks.

---

## Core Idea

1. **Query-Aligned Key-Shift (1-Layer Induction Primitive)**
   $$k^{\text{mes}}_t = \cos\!\left(\tfrac{\pi}{2} s_t\right) k_t + \sin\!\left(\tfrac{\pi}{2} s_t\right) q_{t-1}, \qquad s_t = \sigma(W_s h_t)$$
   Strictly causal ($q_{t-1}$ only) and adds $<0.15\%$ parameters. In a $2\times 4$ factorial confounder check, Key-Shift improves Full Causal LM by `-0.0852` (5M) / `-0.1380` (38M) and lifts MQAR-64 from `5.7%` to `100.0%` — **but gives zero benefit to Gated DeltaNet (`+0.0012` LM, `1.3%` MQAR)**, showing that Key-Shift requires sharp Softmax explicit KV memory.
2. **Fixed-Capacity NoPE Eviction Slot Bank (`bank_cap = 256`)**
   Stores compressed $(K, V)$ slots without RoPE, updated chunk-wise with learned write importance $\beta_t = \sigma(W_\beta h_t)$, cosine similarity threshold $\tau = 0.85$, and utility-based eviction. Yields strictly $O(1)$ recurrent/KV memory (**8.00 MB** per sequence at `d=512, 12L` vs **3,072 MB** for Full Causal at 128K, **-99.7%**) and **100.0% zero-shot length extrapolation** up to `16×` training length (`512 -> 8192`).
3. **Custom `SMEM64` CUDA Kernel (`kernels/galois_kernels.cu`)**
   Caches BF16 bank keys in shared memory (`36.8 KB < 48 KB`) with 8-warp parallel similarity & eviction (`k_mes_update_chunk_smem64`), achieving **3.0×–3.7×** prefill speedup at `head_dim=64` and faster training throughput than Gated DeltaNet (`22,105` vs `20,956 tok/s` at 38M).

---

## Key Results

### 1. Flagship 38M Language Modeling (`d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 1000 steps`)

| Model | Params | tok/s | 1k-Step Val ↓ | vs Full (+KS) | WC@45s ↓ | WC@90s ↓ | KV Mem @128K |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullCausal-38M (no KS) | 37.90M | 32,561 | 1.3571 | +0.1380 | 1.6060 | 1.4261 | 3,072.00 MB |
| **FullCausal-38M (+ KS)** | 37.95M | 32,219 | **1.2191** | — | **1.4208** | **1.2690** | 3,072.00 MB |
| SWA-Only-38M (+ KS) | 38.15M | 32,345 | 1.2884 | +0.0692 | 1.4934 | 1.3506 | 2.00 MB |
| Hybrid-GDN-38M (+ KS) | 38.15M | 20,956 | 1.3842 | +0.1651 | 1.8856 | 1.5885 | 4.25 MB |
| **Hybrid-MES-KV-38M (+KS, $\tau=0.85$)** | 38.10M | **22,105** | **1.2434** | **+0.0243** | **1.5529** | **1.3973** | **8.00 MB (-99.7%)** |

### 2. Key-Shift Confounder Check (`d=256, H=4, 6L, seq=512, W=64, 1500 steps`)

| Architecture | LM Val (no KS) | LM Val (+ KS) | KS Delta | MQAR-64 `@512` (+KS) | MQAR-64 `@4096` (+KS, 8×) |
|---|---:|---:|---:|---:|---:|
| FullCausal | 1.3849 | 1.2998 | -0.0852 | **100.0%** | **1.0%** (collapses) |
| SWA-Only (`W=64`) | 1.3783 | 1.3540 | -0.0243 | — | — |
| Hybrid-GDN (`2+4`) | 1.3872 | 1.3884 | +0.0012 | 1.3% | 1.0% |
| **Hybrid-MES-KV (`2+4`, $\tau=0.85$)** | **1.3767** | **1.2889** | **-0.0878** | **100.0%** | **100.0%** |

### 3. Associative Recall, Capacity Scaling & Systems (`RTX 5060 Ti, B=1`)

- **Zero-Shot Length Extrapolation (`MQAR-32`, train `seq=512` → eval `512..8192`)**: MES-KV achieves **100.0% / 100.0% / 100.0% / 100.0% / 100.0%** across `512 / 1024 / 2048 / 4096 / 8192` (FullCausal: `5.9% → 2.1%`, GDN: `5.2% → 1.0%`).
- **Zero-Shot Capacity Scaling (`MQAR-64` trained with `C=256` → eval `MQAR-128 @ L=1024`)**: **100.0%** at `C=256`, `C=512`, and `C=1024` (learned $\beta$ filters out non-value tokens).
- **Prefill Throughput (`38M, d=512, hd=64, B=1` with `SMEM64`)**: `41.1 ms (24,908 t/s)` at `1K` → `401.6 ms (20,397 t/s)` at `8K` (3.0×–3.7× over the global-memory fallback).

---

## Honest Limitations & Caveats

1. **In-Distribution Gap vs. `FullCausal (+KS)`**: At `38M, seq=1024`, `FullCausal (+KS)` remains `0.0243` lower in validation loss (`1.2191` vs `1.2434`) and `1.45×` faster to train; MES-KV trades this small in-distribution gap for constant `8 MB` KV memory and `16×` zero-shot length extrapolation.
2. **Multi-Overwrite State Tracking (`16 keys × 6 overwrites = 96 writes`)**: Remains low across all 4-layer models (`MES-KV: 9.4% @512 / 14.1% @2048`, `GDN: 6.0%`, `FullCausal: 2.3%`). Cosine slot merging blends old and new values rather than performing exact key-value replacement; aggressive delta-style value scaling (`1 - exp(-4α)`) degraded MQAR-64 and LM.
3. **Scale & Tokenization**: Current experiments evaluate byte-level (`vocab=256`) models up to `38M` parameters. BPE tokenization, `100M+` scaling, and combining MES-KV with channel-compression methods such as MLA remain future work.

---

## Reproduce

```bash
# Build (zero external Rust crate dependencies)
cargo build --release --features cuda

# Stage 1: Real-corpus LM showdown (1A: 5M Medium, 1B: 38M Scaled-Up)
./target/release/galois-rs mes-paper-s1

# Stage 2: MQAR capacity ceiling, Multi-Overwrite, and 16x Zero-Shot Extrapolation
./target/release/galois-rs mes-paper-s2

# Stage 3: 1-component ablation table (LM + MQAR-64 + Multi-Overwrite)
./target/release/galois-rs mes-paper-s3

# Stage 4: Prefill latency (1K..8K) and analytical KV/state memory (1K..128K)
./target/release/galois-rs mes-paper-s4

# Key-Shift 2x4 confounder isolation
./target/release/galois-rs mes-paper-ks

# Flagship 38M showdown (Equal tokens + Wall-Clock @45s / @90s)
./target/release/galois-rs mes-paper-38m
```
