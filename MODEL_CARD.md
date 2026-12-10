---
language:
- en
tags:
- mes-kv
- causal-lm
- constant-memory
- sliding-window-attention
- key-shift
- rust
- cuda
- galois-rs
license:
- mit
- apache-2.0
library_name: galois-rs
---

# Model Card: Hybrid-MES-KV-38M (v28 + Shared Key-Shift + Swizzled SMEM64)

**Hybrid-MES-KV-38M** is a 38.15M-parameter byte-level causal language model built in zero-dependency Rust + custom CUDA (`galois-rs`). It combines local Sliding-Window Attention (SWA) with a fixed-capacity, NoPE **Memory-Eviction Slot KV (MES-KV)** bank and **Shared Query-Aligned Key-Shift**, achieving constant **5.00–8.00 MB** KV/state memory per sequence regardless of context length while staying within **`+0.0040`** of `FullCausal (+KS)` at `seq=1024`, reaching **2.62× faster prefill at 32K** (`4/12` `3:1` hybrid), and retaining **100.0% `16×` zero-shot length extrapolation**.

---

## 1. Model Details

| Attribute | Value |
|---|---|
| **Architecture** | Hybrid SWA + MES-KV v28 (`10/12` prefix-2 or `4/12` `3:1` stride-3 global MES-KV layers) |
| **Parameters** | `38.15M` (`d=512`, `H=8`, `head_dim=64`, `L=12`, ReLU² FFN) |
| **Vocabulary** | Byte-level (`vocab_size = 256`, tokenizer-free) |
| **Local Context** | Sliding-Window Attention (`W = 128`, RoPE `base = 10000`, shared Key-Shift) |
| **Global Memory** | NoPE Eviction Slot Bank (`bank_cap = 256`, $\tau = 0.85$, learned write gate $\beta_t$, Key-Shift) |
| **Training Corpus** | 2.15B-byte English corpus (`train.bin`, `val.bin`) |
| **Training Budget** | `1,000` steps at `seq_len = 1024`, `batch = 4` (`4.10M` fresh non-repeating bytes), cosine LR `2e-3` |
| **Hardware** | Single NVIDIA GeForce RTX 5060 Ti (16 GB) |
| **License** | MIT OR Apache-2.0 |

### Key Mechanism
1. **Query-Aligned Key-Shift (strictly causal)**:
   $$k^{\text{mes}}_t = \cos\!\left(\tfrac{\pi}{2} s_t\right) k_t + \sin\!\left(\tfrac{\pi}{2} s_t\right) q_{t-1}, \qquad s_t = \sigma(W_s h_t)$$
2. **NoPE Chunked Eviction Slot Bank (`bank_cap = 256`)**:
   Chunks attend via BF16 Tensor-Core Softmax strictly to slots written by prior chunks, with learned write importance $\beta_t = \sigma(W_\beta h_t)$, cosine similarity merging ($\tau = 0.85$), and utility-based eviction.

---

## 2. Intended Use & Out-of-Scope Use

- **Intended Use**: Architecture research on $O(1)$-memory Softmax attention, long-context length extrapolation, associative recall, and custom CUDA kernel design (`k_mes_update_chunk_smem64`).
- **Out-of-Scope Use**: Production chat, instruction following, factual QA, or safety-critical deployments. This is a `38M`-parameter byte-level research checkpoint trained for `4.10M` bytes to isolate architectural properties.

---

## 3. Evaluation Results

### 3.1 Real-Corpus Language Modeling (38M, `seq=1024, W=128`)

| Model | Params | Train tok/s | 1k-Step Val ↓ | vs Full (+KS) | WC@45s ↓ | WC@90s ↓ | KV Mem @128K |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullCausal-38M (no KS) | 37.90M | 34,879 | 1.3585 | +0.1433 | 1.5782 | 1.4058 | 3,072.00 MB |
| **FullCausal-38M (+ KS)** | 37.95M | 33,763 | **1.2152** | — | **1.4074** | **1.2575** | 3,072.00 MB |
| SWA-Only-38M (+ KS) | 38.15M | 36,549 | 1.2916 | +0.0764 | 1.4721 | 1.3259 | 2.00 MB |
| Hybrid-GDN-38M (+ KS) | 38.15M | 23,375 | 1.3872 | +0.1721 | 1.8570 | 1.5545 | 4.25 MB |
| **Hybrid-MES-KV-38M (10/12, +KS)** | 38.15M | **27,430** | **1.2192** | **+0.0040** | 1.4634 | 1.3240 | **8.00 MB (-99.7%)** |
| **Hybrid-MES-KV-38M (4/12, 3:1, +KS)** | 38.15M | **31,622** | **1.2231** | **+0.0079** | **1.4150** | **1.2879** | **5.00 MB (-99.8%)** |

### 3.2 Real-Corpus 38M Zero-Shot Extrapolation & Normalized Utility Eviction (`train L=1024, C_train=256`, all +KS)

| Model | `1×` (1024) ↓ | `4×` (4096) ↓ | `8×` (8192) ↓ | `8×` Evict / Drop |
|---|---:|---:|---:|---:|
| FullCausal-38M (+ KS) | 1.2174 | 1.2739 | 1.6521 | — |
| SWA-Only-38M (+ KS) | 1.2912 | 1.3047 | 1.2952 | — |
| **Hybrid-MES-KV (`10/12`, `C=256` → `C=1024`)** | **1.2128** → **1.2126** | **1.2369** → 1.2394 | 1.2566 → **1.2496** | `45.5%/11.1%` → `26.8%/0.0%` |
| **Hybrid-MES-KV (`4/12`, `C=256` → `C=1024`)** | **1.2150** → **1.2142** | **1.2376** → 1.2397 | 1.2591 → **1.2529** | `41.8%/15.0%` → `28.6%/0.0%` |

### 3.3 Associative Recall & Zero-Shot Extrapolation (`d=256, 4L, H=4, W=64`, random `1.56%`)

| Benchmark | FullCausal (+KS) | GDN (+KS) | **MES-KV v28 (+KS)** |
|---|---:|---:|---:|
| **MQAR-64** (`L=512`, in-dist) | **100.0%** | 1.3% | **100.0%** |
| **MQAR-64** (`L=2048`, 4× zero-shot) | 5.7% | 1.6% | **100.0%** |
| **MQAR-64** (`L=4096`, 8× zero-shot) | 1.0% | 1.0% | **100.0%** |
| **MQAR-32** (`L=512 -> 8192`, 16× zero-shot) | 5.9% → 2.1% | 5.2% → 1.0% | **100.0% → 100.0%** |
| **Zero-Shot MQAR-128** (`L=1024`, trained `C=256`) | — | — | **100.0%** (`C=256/512/1024`) |
| **Multi-Overwrite** (`16 keys × 6 writes @512 / @2048`) | 2.3% / 2.6% | 6.0% / 6.2% | 9.4% / 14.1% |

### 3.4 Systems Footprint & Long-Context Crossover (RTX 5060 Ti, `B=1`, Swizzled `SMEM64`)

| Seq Len | FullCausal-38M | Hybrid-GDN (10/12) | Hybrid-MES (10/12) | **Hybrid-MES (4/12, 3:1)** | KV Saving (10L / 4L) |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 9.7 ms | 18.1 ms | 26.7 ms | 16.0 ms (`63.8k t/s`) | -66.7% / -79.2% |
| 4,096 | 36.4 ms | 69.5 ms | 119.7 ms | 66.4 ms (`61.7k t/s`) | -91.7% / -94.8% |
| 8,192 | 133.3 ms | 141.1 ms | 254.1 ms | 143.7 ms (`57.0k t/s`) | -95.8% / -97.4% |
| 16,384 | 431.3 ms | 311.4 ms | 516.3 ms | **289.5 ms (`1.49×` vs Full)** | -97.9% / -98.7% |
| 32,768 | 1,527.1 ms | 569.2 ms | **1,046.1 ms (`1.46×` vs Full)** | **582.2 ms (`2.62×` vs Full)** | -99.0% / -99.3% |
| 131,072 | — | — | **8.00 MB** | **5.00 MB** | **-99.7% / -99.8%** |

---

## 4. Limitations, Risks & Bias

1. **In-Distribution Gap**: At `seq=1024`, `FullCausal-38M (+KS)` remains `0.0040` lower in validation loss (`1.2152` vs `1.2192` for 10/12; `1.2231` for 4/12) and `1.07×` faster per step than `4/12` (`33,763` vs `31,622 tok/s`).
2. **Repeated-Key Overwriting**: Multi-overwrite state tracking (`16 keys × 6 overwrites`) remains low (`9.4%–14.1%`), as cosine slot merging averages rather than cleanly replacing overwritten values.
3. **Capacity Cliff under Saturation**: When distinct active bindings exceed `bank_cap` without $\beta$ filtering (e.g., `MQAR-128` packed into `L=512`), accuracy drops sharply (`4.2%`).
4. **Minimum Global Depth**: Multi-hop associative recall requires `>= 2` global MES-KV layers (`1/4` layer collapses to `1.6%` on MQAR-64; `3/4` layers achieve `96.9%–98.4%`).
5. **Scale & Corpus Bias**: Trained only on byte-level English text up to `38M` parameters; non-English generalization, BPE scaling, and downstream reasoning benchmarks have not been evaluated.

---

## 5. How to Reproduce

```bash
cargo build --release --features cuda

# Flagship 38M Showdown
./target/release/galois-rs mes-paper-38m

# Key-Shift Confounder Check & MQAR Extrapolation
./target/release/galois-rs mes-paper-ks
./target/release/galois-rs mes-paper-s2

# Ablations & Systems Reality Check
./target/release/galois-rs mes-paper-s3
./target/release/galois-rs mes-paper-s4
```
