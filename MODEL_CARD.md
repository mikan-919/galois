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
license: mit
library_name: galois-rs
---

# Model Card: Hybrid-MES-KV-38M (v28 + Key-Shift + SMEM64)

**Hybrid-MES-KV-38M** is a 38.10M-parameter byte-level causal language model built in zero-dependency Rust + custom CUDA (`galois-rs`). It combines local Sliding-Window Attention (SWA) with a fixed-capacity, NoPE **Memory-Eviction Slot KV (MES-KV)** bank and **Query-Aligned Key-Shift**, achieving constant **8.00 MB** KV/state memory per sequence regardless of context length while retaining exact Softmax retrieval and `16×` zero-shot length extrapolation.

---

## 1. Model Details

| Attribute | Value |
|---|---|
| **Architecture** | Hybrid SWA + MES-KV v28 (`2` SWA-only prefix layers + `10` Hybrid SWA+MES-KV layers) |
| **Parameters** | `38.10M` (`d=512`, `H=8`, `head_dim=64`, `L=12`, ReLU² FFN) |
| **Vocabulary** | Byte-level (`vocab_size = 256`, tokenizer-free) |
| **Local Context** | Sliding-Window Attention (`W = 128`, RoPE `base = 10000`) |
| **Global Memory** | NoPE Eviction Slot Bank (`bank_cap = 256`, $\tau = 0.85$, learned write gate $\beta_t$, Key-Shift) |
| **Training Corpus** | 2.15B-byte English corpus (`/home/nixos/.hyph/data/{train,val}.bin`) |
| **Training Budget** | `1,000` steps at `seq_len = 1024`, `batch = 4` (`4.10M` fresh non-repeating bytes), cosine LR `2e-3` |
| **Hardware** | Single NVIDIA GeForce RTX 5060 Ti (16 GB) |
| **License** | MIT |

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
| FullCausal-38M (no KS) | 37.90M | 32,561 | 1.3571 | +0.1380 | 1.6060 | 1.4261 | 3,072.00 MB |
| **FullCausal-38M (+ KS)** | 37.95M | 32,219 | **1.2191** | — | **1.4208** | **1.2690** | 3,072.00 MB |
| SWA-Only-38M (+ KS) | 38.15M | 32,345 | 1.2884 | +0.0692 | 1.4934 | 1.3506 | 2.00 MB |
| Hybrid-GDN-38M (+ KS) | 38.15M | 20,956 | 1.3842 | +0.1651 | 1.8856 | 1.5885 | 4.25 MB |
| **Hybrid-MES-KV-38M (+KS, $\tau=0.85$)** | 38.10M | **22,105** | **1.2434** | **+0.0243** | **1.5529** | **1.3973** | **8.00 MB (-99.7%)** |

### 3.2 Associative Recall & Zero-Shot Extrapolation (`d=256, 4L, H=4, W=64`, random `1.56%`)

| Benchmark | FullCausal (+KS) | GDN (+KS) | **MES-KV v28 (+KS)** |
|---|---:|---:|---:|
| **MQAR-64** (`L=512`, in-dist) | **100.0%** | 1.3% | **100.0%** |
| **MQAR-64** (`L=2048`, 4× zero-shot) | 5.7% | 1.6% | **100.0%** |
| **MQAR-64** (`L=4096`, 8× zero-shot) | 1.0% | 1.0% | **100.0%** |
| **MQAR-32** (`L=512 -> 8192`, 16× zero-shot) | 5.9% → 2.1% | 5.2% → 1.0% | **100.0% → 100.0%** |
| **Zero-Shot MQAR-128** (`L=1024`, trained `C=256`) | — | — | **100.0%** (`C=256/512/1024`) |
| **Multi-Overwrite** (`16 keys × 6 writes @512 / @2048`) | 2.3% / 2.6% | 6.0% / 6.2% | 9.4% / 14.1% |

### 3.3 Systems Footprint (RTX 5060 Ti, `B=1`, `SMEM64` Kernel)

| Seq Len | Prefill Latency | Prefill Throughput | Hybrid-MES-KV Memory | FullCausal Memory | Saving |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 41.1 ms | 24,908 tok/s | 8.00 MB | 24.00 MB | -66.7% |
| 2,048 | 90.5 ms | 22,632 tok/s | 8.00 MB | 96.00 MB (4K) | -91.7% (4K) |
| 4,096 | 193.0 ms | 21,225 tok/s | 8.00 MB | 96.00 MB | -91.7% |
| 8,192 | 401.6 ms | 20,397 tok/s | 8.00 MB | 192.00 MB | -95.8% |
| 131,072 | — | — | **8.00 MB** | **3,072.00 MB** | **-99.7%** |

---

## 4. Limitations, Risks & Bias

1. **In-Distribution Gap**: At `seq=1024`, `FullCausal-38M (+KS)` remains `0.0243` lower in validation loss (`1.2191` vs `1.2434`) and `1.45×` faster per step (`32,219` vs `22,105 tok/s`).
2. **Repeated-Key Overwriting**: Multi-overwrite state tracking (`16 keys × 6 overwrites`) remains low (`9.4%–14.1%`), as cosine slot merging averages rather than cleanly replacing overwritten values.
3. **Capacity Cliff under Saturation**: When distinct active bindings exceed `bank_cap` without $\beta$ filtering (e.g., `MQAR-128` packed into `L=512`), accuracy drops sharply (`4.2%`).
4. **Scale & Corpus Bias**: Trained only on byte-level English text up to `38M` parameters; non-English generalization, BPE scaling, and downstream reasoning benchmarks have not been evaluated.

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
