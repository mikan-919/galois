# Project Galois (`galois-rs`) — Constant-Memory Sequence Architectures in Zero-Crate Rust + Custom CUDA

[![ICENet DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25141388.svg)](https://doi.org/10.5281/zenodo.25141388)
[![MES-MoE DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25129971.svg)](https://doi.org/10.5281/zenodo.25129971)
[![MES-KV DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25060605.svg)](https://doi.org/10.5281/zenodo.25060605)

**Project Galois (`galois-rs`)** is a zero-external-crate Rust + custom CUDA C++ architectural R&D engine for constant-memory ($O(1)$-state) language models, housing modular sequence-modeling submodules and reproducible RTX 5060 Ti benchmarks:

> **Published Preprints:**
> - **ICENet (Dec 2026):** [ICENet: Iso-Information Causal Elastic Networks for Constant-Memory, UTF-8-Exact, and Noise-Immune Byte-Level Language Modeling (PDF)](paper/icenet.pdf) ([LaTeX](paper/icenet.tex) · [Zenodo `10.5281/zenodo.25141388`](https://doi.org/10.5281/zenodo.25141388) · [Experiment Ledger](experiments/icenet_paper/ICENET_PAPER_EXPERIMENTS.md))
> - **MES-MoE (Dec 2026):** [MES-MoE: Orthogonal Division of Labor Between Episodic Slot Banks and Householder Tensor-Product States in Constant-Memory Language Models (PDF)](paper/mes_moe.pdf) ([LaTeX](paper/mes_moe.tex) · [Zenodo `10.5281/zenodo.25129971`](https://doi.org/10.5281/zenodo.25129971) · [Ablation Report](experiments/mes_moe_comparison/ABLATION_DTPR_VS_MESTPR.md))
> - **MES-KV (Dec 2026):** [MES-KV: Constant-Memory Explicit Softmax KV Retrieval via Query-Aligned Key-Shift and Eviction Slot Banks (PDF)](paper/mes_kv.pdf) ([LaTeX](paper/mes_kv.tex) · [Zenodo `10.5281/zenodo.25060605`](https://doi.org/10.5281/zenodo.25060605))
> - **License:** MIT OR Apache-2.0

All results below are measured directly on a single **NVIDIA RTX 5060 Ti (16 GB)** using identical seeds and fresh non-repeating data from a 2.15B-byte English corpus (`--data <path>` / `train.bin`, `val.bin`), a 58.8 MB non-repeating multilingual + Rust/CUDA scaling corpus, and synthetic associative recall / algebraic state-tracking benchmarks.

---

## Submodule III: ICENet (`Utf8Dfa` + MDL `ICENet-Toll` + $O(1)$ Hybrid Trunk + 4-Slot Sub-Chunk Dechunking)

Resolves four structural failure modes of static BPE and dynamic byte-patching models — **mid-codepoint UTF-8 fractures**, the **entropy-routing noise-explosion paradox** (`99.95%` Trunk invocations on incompressible binary/Base64), **$O(M^2)$ Trunk KV growth**, and **cold-router bootstrapping collapse** (`>90%` Trunk parameter share):

- **Architecture (`src/icenet.rs`, `src/bin/icenet_runner.rs`)**: Pairs a parameter-amortized `384d` byte shell (`FactorEngram` + `2× LocalSWA(64)`, shrinking to `7.9%` of params at `260M`) with an exact 8-state RFC-3629 **`Utf8Dfa`**, an **MDL Uniform-Capped Compute-Toll (`ICENet-Toll`, $H_0 = 5.6\text{ bits}$)**, a strictly $O(1)$-memory **`[SWA(256), Dyn-SwiGLU QAKS-R1Only DTPR-H, SWA(128) ∪ NoPE MES-KV(64)]`** Trunk, **Decoupled Router Warmup**, and **4-Slot Sub-Chunk Dechunking (`W_down: d_trk -> 4 × 384d`)** with exact 1-byte Trunk-skipping streaming decode.
- **Headline RTX 5060 Ti Results (`galois icenet verify` / `icenet_runner`)**:
  - **Zero UTF-8 Fractures & `2.06×` Trunk-Skipping Streaming Decode**: Eliminates all mid-UTF-8 cuts (`2,327 -> 0` in training; **`0 / 6,144` `U+FFFD`** across `T ∈ {0.8, 1.0, 1.5}` vs. `2–122` unmasked), matches parallel logits to `2.86e-6` (`2.98e-7` with 4-Slot+2Dec), and skips **`72.2%`** of Trunk calls (`350.2 -> 722.3 B/s`).
  - **MDL Noise Immunity & $O(1)$ Equivalence**: Cuts wasted Trunk calls on binary/Base64 noise from `99.95%` (`Raw-Entropy`) to **`8.58%–12.20%`** (`+16.6%` to `+28.7%` faster on 30%-noisy streams), and matches $O(M^2)$ `FullCausal+DTPR` convergence to **`0.0000 BPB`** at `240s` (`1.7685` vs. `1.7685`, Japanese **`-0.1513 BPB`** vs. `BPE-32K`) in a strictly constant **`1.44 MiB`** state+KV footprint at `37.4M` (**`50.4×` smaller** than `BPE-32K` `72.64 MiB` at `T = 16K`).
  - **3-Point Iso-Parameter Scaling Laws (`37.5M -> 102M -> 260M`, `58.8 MB` Non-Repeating EN + JA + Rust/CUDA Corpus)**:
    - **Unbroken `2.80 MB` Iso-Data Superiority**: **`-0.1334 BPB`** at `37.5M` (`2.0394` vs. `2.1728`), **`-0.1221 BPB`** at `102M` (`102.8M ICENet-1` `1.9681` beats `2.53×` larger `260.3M BPE-32K` `2.0692` by **`-0.1011 BPB`**; `96.8M ICENet-v2 4-Slot` `1.9784` sweeps all 4 domains including Japanese `2.1044 < 2.1162`), and **`-0.0946 BPB`** at `260M` (`261.6M ICENet-4Slot` **`1.9746`** vs. `260.3M BPE-32K` `2.0692`, **`-0.1976 BPB` on Rust+CUDA** `1.5459` vs. `1.7435`, in **`15.1×` smaller** `8K` state+KV `11.28` vs. `170.16 MiB`).
    - **Scale-Adaptive Patch Growth vs. 2-Stage Hourglass**: At `260M`, 1-stage `ICENet-Adapt` (`246.6M`, `H* = 6.1b + 4-Slot`) boosts throughput **`+34.5%`** (`9.7 -> 13.0 KB/s`), narrows the `180s` short-window Wall-Clock gap `>2.3×` (`2.0793` vs. `2.0622`, winning `EN` and `Rust+CUDA` inside `180s`), and outperforms 2-stage Symmetric Hourglass (`M1 -> M2 -> M1`, `13.2 KB/s`) by **`-0.1702 BPB`** (`2.0491` vs. `2.2193`) by avoiding causal macro-boundary lag.

```bash
# Build and run ICENet numerical rigor gate + benchmark suites
nix develop -c cargo build --release --features cuda --bin icenet_runner
nix develop -c ./target/release/icenet_runner verify
```

---

## Submodule II: MES-MoE (`[NoPE MES-KV ×2, Pure DTPR-H ×2]` + Looped `Z`-Core)

Resolves the structural three-way conflict across **1-token atomic episodic recall** (requires neighbor-invariant NoPE keys), **2-token relational induction** (requires Query-Aligned Key Shift, QAKS), and **non-abelian $S_3$ group state tracking** (requires dense $\det = -1$ orthogonal reflections):

- **Orthogonal Division of Labor (`src/mes_moe.rs`, `kernels/deltastream_v11.cu`)**: Pairs two symmetric even/odd head-sharded **NoPE MES-KV** eviction slot banks ($C = 64 \to 256$ zero-shot test-time elastic scaling) with two bank-free **Pure `DTPR-H`** ($16^3$ Householder tensor-product trackers with Role-1-isolated `Dyn-SwiGLU QAKS-R1Only`), governed by a **Key-Query Aligned 4-Expert CUDA Router** with negative-only write shard attenuation and an optional **Tied-Key Shared-Bank Looped `Z`-Core** (`0.10M` params).
- **Headline RTX 5060 Ti Results (`galois mes-moe all`)**:
  - **50.7M `32K` Prefill & $O(1)$ State**: **`83,345 tok/s`** (`393.2 ms`, **`7.64 MB`** state at `128K`) in `5:1` SWA256 hybrid (**`1.92×` faster** than 3D-bank `[MES-KV + MES-TPR]`, **`2.55×` faster** than `DeltaStream v1.1`) and **`27,562 tok/s`** (`6.06 MB`, **`2.48×` faster**) in full 16L MoE.
  - **Equal Wall-Clock LM (`15s`, `6L`, `T=512`) & `64×` Extrapolation**: `SWA256 + [MESKV + PureDTPR-H] (5:1)` overtakes `RoPE + FlashAttention-2` (**`2.1473` vs. `2.1727 BPB`**) while extrapolating `64×` zero-shot to `32K` without degradation (**`2.1998` vs. `4.8811 BPB`**).
  - **Simultaneous Synthetic Mastery**: **`78.32%`** on $S_3$ non-abelian group tracking (`+36.50 pt` over 3D-bank `MES-TPR` MoE), **`99.85% / 95.46%`** on Zoology 2-token MQAR (`KV=16/32`), **`65.62%`** on `4K` Hard-MQAR via zero-retraining KV slot scaling (`C=64 -> 256`), and **`99.71%`** zero-shot `Z=8` cycle pointer chasing (`trained on Z <= 4`).

```bash
# Reproduce MES-MoE verification, MQAR, S_3 + Z-loop, 15s/400-step LM + 64x extrap, and 50M 32K prefill
nix develop -c cargo build --release --features cuda --bin mes_moe_runner
nix develop -c ./target/release/mes_moe_runner all
```

---

## Core Idea

1. **Shared Query-Aligned Key-Shift (1-Layer Induction Primitive)**
   $$k^{\text{mes}}_t = \cos\!\left(\tfrac{\pi}{2} s_t\right) k_t + \sin\!\left(\tfrac{\pi}{2} s_t\right) q_{t-1}, \qquad s_t = \sigma(W_s h_t)$$
   Strictly causal ($q_{t-1}$ only) and shared across both the local SWA and global MES-KV branches (zero extra parameters). In a $2\times 4$ factorial confounder check, Key-Shift improves 6L LM by `-0.0831` (Full Causal) and `-0.0910` (Hybrid-MES-KV), improves 38M Full Causal by `-0.1433`, and lifts MQAR-64 from `3.9%` to `100.0%` — **but gives zero benefit to Gated DeltaNet (`+0.0012` LM, `1.3%` MQAR)**, showing that Key-Shift requires sharp Softmax explicit KV memory.
2. **Fixed-Capacity NoPE Eviction Slot Bank (`bank_cap = 256`)**
   Stores compressed $(K, V)$ slots without RoPE, updated chunk-wise with learned write importance $\beta_t = \sigma(W_\beta h_t)$, cosine similarity threshold $\tau = 0.85$, and utility-based eviction. Yields strictly $O(1)$ recurrent/KV memory (**8.00 MB** at 10/12 layers or **5.00 MB** at 4/12 `3:1` stride vs **3,072 MB** for Full Causal at 128K, **-99.7% / -99.8%**) and **100.0% zero-shot length extrapolation** up to `16×` training length (`512 -> 8192`).
3. **Custom `SMEM64` & Sync-Free Rewind CUDA Kernels (`kernels/galois_kernels.cu`)**
   XOR-swizzled bank-conflict-free unit-normalized BF16x2 SMEM keys (`k_mes_update_chunk_smem64`), 8-warp deferred Value-bank updates, and sync-free slot-partitioned backward rewind (`k_mes_rewind_chunk_bwd_waves64`). Achieves **31,622 tok/s** training at 38M (`4/12`, **93.7%** of FullCausal) and **2.62× faster prefill than FullCausal at 32K** (crossover at `~9K` for `4/12`, `~19–20K` for `10/12`).

---

## Key Results

### 1. Flagship 38M Language Modeling (`d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 1000 steps`)

| Model | Params | tok/s | 1k-Step Val ↓ | vs Full (+KS) | WC@45s ↓ | WC@90s ↓ | KV Mem @128K |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullCausal-38M (no KS) | 37.90M | 34,879 | 1.3585 | +0.1433 | 1.5782 | 1.4058 | 3,072.00 MB |
| **FullCausal-38M (+ KS)** | 37.95M | 33,763 | **1.2152** | — | **1.4074** | **1.2575** | 3,072.00 MB |
| SWA-Only-38M (+ KS) | 38.15M | 36,549 | 1.2916 | +0.0764 | 1.4721 | 1.3259 | 2.00 MB |
| Hybrid-GDN-38M (+ KS) | 38.15M | 23,375 | 1.3872 | +0.1721 | 1.8570 | 1.5545 | 4.25 MB |
| **Hybrid-MES-KV-38M (10/12, +KS)** | 38.15M | **27,430** | **1.2192** | **+0.0040** | 1.4634 | 1.3240 | **8.00 MB (-99.7%)** |
| **Hybrid-MES-KV-38M (4/12, 3:1, +KS)** | 38.15M | **31,622** | **1.2231** | **+0.0079** | **1.4150** | **1.2879** | **5.00 MB (-99.8%)** |

At `seq=1024`, `Hybrid-MES-KV (10/12, +KS)` recovers **94.8%** of the `SWA → FullCausal` gap (`+0.0040` from `FullCausal (+KS)`) and beats `Hybrid-GDN (+KS)` by **`-0.1680`**. At `4/12 (3:1)`, it runs at **93.7%** of `FullCausal (+KS)` training speed while recovering **89.7%** of the gap.

### 2. Real-Corpus 38M Zero-Shot Extrapolation, Normalized Utility Eviction & Test-Time Bank Scaling (`train L=1024, C_train=256`, all +KS)

Normalizing chunk-summed attention utility (`util = 0.92 * util + udelta / chunk_sz`) eliminates bank freezing (`Drop`: `58.9% -> 11.1%` at `8K`), enabling **both `10/12` and `4/12` (3:1) to beat `FullCausal-38M (+KS)` at `1×`, `4×`, and `8×` even at fixed `C=256` (`5.00–8.00 MB`)**. Zero-shot test-time expansion to `C=1024` pushes `8K` down to `1.2496` with `0.0%` drops:

| Model | `1×` (1024) ↓ | `4×` (4096) ↓ | `8×` (8192) ↓ | `8×` Evict | `8×` Drop |
|---|---:|---:|---:|---:|---:|
| FullCausal-38M (+ KS) | 1.2174 | 1.2739 | 1.6521 | — | — |
| SWA-Only-38M (+ KS, `W=128`) | 1.2912 | 1.3047 | 1.2952 | — | — |
| Hybrid-MES-KV (`10/12`, `C=256`, unnorm. util) | 1.2188 | 1.2840 | 1.2786 | 0.4% | 58.9% |
| **Hybrid-MES-KV (`10/12`, `C=256`, norm. util)** | **1.2128** | **1.2369** | 1.2566 | 45.5% | 11.1% |
| &nbsp;&nbsp;↳ zero-shot **`C=1024`** | **1.2126** | 1.2394 | **1.2496** | 26.8% | **0.0%** |
| **Hybrid-MES-KV (`4/12`, 3:1, `C=256`, norm. util)** | **1.2150** | **1.2376** | 1.2591 | 41.8% | 15.0% |
| &nbsp;&nbsp;↳ zero-shot **`C=1024`** | **1.2142** | 1.2397 | **1.2529** | 28.6% | **0.0%** |

- **Inverted Compression Pyramid (`mes-paper-merge`)**: At `C=1024`, shallow MES layers merge heavily (`L02`: `56.5%` at `1×` / `74.2%` at `8×` in `10/12`; `62.6%` / `80.1%` in `4/12`), while deep contextual layers produce more orthogonal keys and demand more slots (`L10–L11`: `39.2–39.8%` / `52.4–53.4%` in `10/12`; `35.8%` / `45.7%` in `4/12`).
- **Eviction vs. Needle Trade-off (`mes-paper-s2 mes-only`)**: Normalized `0.92` decay preserves **100.0% `MQAR-32` 16× extrapolation (`512 -> 8192`)** and **100.0% `MQAR-64 @512` (`94.8% @2048`)**, while reducing `MQAR-64 @4096` to `25.0%` due to decay over 64 chunks against the `0.10` base incoming utility.

### 3. Long-Context Prefill Crossover (`38M, d=512, H=8 [hd=64], 12L, W=128, B=1, RTX 5060 Ti`)

| Seq Len | FullCausal-38M | Hybrid-GDN (10/12) | Hybrid-MES (10/12) | **Hybrid-MES (4/12, 3:1)** | KV Saving (10L / 4L) |
|---:|---:|---:|---:|---:|---:|
| 1,024 | 9.7 ms | 18.1 ms | 26.7 ms | 16.0 ms (`63.8k t/s`) | -66.7% / -79.2% |
| 4,096 | 36.4 ms | 69.5 ms | 119.7 ms | 66.4 ms (`61.7k t/s`) | -91.7% / -94.8% |
| 8,192 | 133.3 ms | 141.1 ms | 254.1 ms | 143.7 ms (`57.0k t/s`) | -95.8% / -97.4% |
| 16,384 | 431.3 ms | 311.4 ms | 516.3 ms | **289.5 ms (`1.49×` vs Full)** | -97.9% / -98.7% |
| 32,768 | 1,527.1 ms | 569.2 ms | **1,046.1 ms (`1.46×` vs Full)** | **582.2 ms (`2.62×` vs Full)** | -99.0% / -99.3% |

### 4. Key-Shift Confounder Check & Architecture Ablations (`d=256, H=4, 6L, seq=512, W=64, 1500 steps`)

| Architecture | LM Val (no KS) | LM Val (+ KS) | KS Delta | MQAR-64 `@512` (+KS) | MQAR-64 `@4096` (+KS, 8×) |
|---|---:|---:|---:|---:|---:|
| FullCausal | 1.3849 | 1.3018 | -0.0831 | **100.0%** | **1.0%** (collapses) |
| SWA-Only (`W=64`) | 1.3783 | 1.3540 | -0.0243 | — | — |
| Hybrid-GDN (`2+4`) | 1.3872 | 1.3884 | +0.0012 | 1.3% | 1.0% |
| **Hybrid-MES-KV (`4/6`, Shared KS)** | **1.3767** | **1.2857** | **-0.0910** | **100.0%** | **100.0%** |
| **Hybrid-MES-KV (`2/6`, 3:1, Shared KS)** | — | **1.2854** | — | — | — |

- **Shared KS + AddGate vs. Variants (6L, all +KS)**: `SharedKS + AddGate` (`1.2857`) outperforms `SharedKS + LSE-Merge` (`1.2870`), `IndepKS + AddGate` (`1.2871`), and `IndepKS + LSE-Merge` (`1.2886`).
- **Zero-Shot Length Extrapolation (`MQAR-32`, train `seq=512` → eval `512..8192`)**: MES-KV achieves **100.0% / 100.0% / 100.0% / 100.0% / 100.0%** across `512 / 1024 / 2048 / 4096 / 8192` (FullCausal: `5.9% → 2.1%`, GDN: `5.2% → 1.0%`). Requires `>= 2` MES-KV layers for multi-hop recall (`3/4` layers: `98.4%/96.9%/97.9%`; `1/4` layer collapses to `1.6%`).
- **Zero-Shot Capacity Scaling (`MQAR-64` trained with `C=256` → eval `MQAR-128 @ L=1024`)**: **100.0%** at `C=256`, `C=512`, and `C=1024`.

---

## Honest Limitations & Caveats

1. **In-Distribution Gap vs. `FullCausal (+KS)`**: At `38M, seq=1024` (4:1 slot compression), `FullCausal (+KS)` retains a small `0.0040` validation edge (`1.2152` vs `1.2192` for 10/12; `1.2231` for 4/12) and `1.07×` faster training vs `4/12`; MES-KV trades this tiny short-context gap for `O(1)` memory (`-99.8%` at 128K), `2.62×` faster 32K prefill, and `16×` zero-shot length extrapolation.
2. **Multi-Overwrite State Tracking (`16 keys × 6 overwrites = 96 writes`)**: Remains low across all 4-layer models (`MES-KV: 9.4% @512 / 14.1% @2048`, `GDN: 6.0%`, `FullCausal: 2.3%`). Cosine slot merging blends old and new values rather than performing exact key-value replacement.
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

# Real-corpus zero-shot length extrapolation + test-time C=256/512/1024 scaling
./target/release/galois-rs mes-paper-extrap 38m

# Layer-wise KV merge / insert / evict / drop compression analysis
./target/release/galois-rs mes-paper-merge 38m
```

### Custom & Large-Scale Benchmarking (`bench`, 38M–3B+)

Use `bench` to benchmark **FullCausal**, **SWA-Only**, and **Hybrid-MES-KV** on any raw little-endian binary token shard (`u8`, `u16`, or `u32`). Built-in presets (`38m`, `114m`, `500m`, `1b`, `3b`) keep `head_dim = 64` so the custom SMEM64 / Flash-style kernels run at full speed; override any architecture or optimizer flag via CLI (`--help` for all options). If `--val` is omitted, the last 5% of `--train` is held out automatically.

```bash
# Show all flags and presets
./target/release/galois-rs bench --help

# 114M byte-level (u8, auto 5% validation split) on a 16 GB GPU
./target/release/galois-rs bench \
  --preset 114m --train /path/to/train.bin --steps 500 --eval-every 250

# 1B BPE (u16, vocab=50257) on an 80 GB GPU
./target/release/galois-rs bench \
  --preset 1b --train /path/to/train.u16 --val /path/to/val.u16 \
  --dtype u16 --vocab 50257 --steps 2000 --eval-every 500

# 3B BPE (u16, vocab=50257) with gradient accumulation and checkpointing on an 80 GB GPU
./target/release/galois-rs bench \
  --preset 3b --train /path/to/train.u16 --val /path/to/val.u16 \
  --dtype u16 --vocab 50257 --seq 4096 --batch 1 --accum 8 --steps 2000 --eval-every 500 \
  --save ./ckpts --save-every 500

# Resume from saved checkpoints to continue training (e.g. step 2000 -> 4000)
./target/release/galois-rs bench \
  --preset 3b --train /path/to/train.u16 --val /path/to/val.u16 \
  --dtype u16 --vocab 50257 --seq 4096 --batch 1 --accum 8 --steps 4000 --eval-every 500 \
  --resume ./ckpts --save ./ckpts --save-every 500
```

> **Note for non-native GPU builds:** `build.rs` compiles with `-arch=native` by default. To target a specific compute capability (e.g., H100 `sm_90` or A100 `sm_80`), pass `CUDA_ARCH=sm_90 cargo build --release --features cuda`.

---

## Related Work Note

Closest to MES-KV is **Key-Value Means (KVM)** ([arXiv:2605.09877](https://arxiv.org/abs/2605.09877)), which also pairs sliding-window attention with cosine-similarity KV slot merging. MES-KV differs via online $\tau$-thresholded merge/insert with utility-based dynamic eviction (no fixed attention sinks), EMA slot updates with exact $O(1)$-state snapshot-rewind backpropagation, zero-parameter Shared Query-Aligned Key-Shift with `3:1` sparse hybridization, and zero-shot test-time `C` scaling from fixed-`C` training.

---

## Citation

```bibtex
@misc{mikan919_2026_icenet,
  author       = {mikan-919},
  title        = {ICENet: Iso-Information Causal Elastic Networks for Constant-Memory, UTF-8-Exact, and Noise-Immune Byte-Level Language Modeling},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25141388},
  url          = {https://doi.org/10.5281/zenodo.25141388}
}

@misc{mikan919_2026_mesmoe,
  author       = {mikan-919},
  title        = {MES-MoE: Orthogonal Division of Labor Between Episodic Slot Banks and Householder Tensor-Product States in Constant-Memory Language Models},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25129971},
  url          = {https://doi.org/10.5281/zenodo.25129971}
}

@misc{mikan919_2026_meskv,
  author       = {mikan-919},
  title        = {MES-KV: Constant-Memory Explicit Softmax KV Retrieval via Query-Aligned Key-Shift and Eviction Slot Banks},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25060605},
  url          = {https://doi.org/10.5281/zenodo.25060605}
}
```
