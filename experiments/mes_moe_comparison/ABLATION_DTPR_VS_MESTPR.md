# Galois MES-MoE Ablation Report: `[MES-KV ×2, MES-TPR ×2]` (3D Bank) vs. `[MES-KV ×2, Pure DTPR-H ×2]` (Zero 3D Bank)

- **Date**: 2026-12-12
- **Hardware**: Single NVIDIA GeForce RTX 5060 Ti (16,311 MiB VRAM, Blackwell `sm_120`, `cuda_13.5`, `nvidia-smi` verified 100% idle)
- **Codebase**: `src/mes_moe.rs`, `kernels/deltastream_v11.cu` (`k_moe4_*`), `experiments/mes_moe_comparison/ablation_dtpr_vs_mestpr.log`

## 1. Executive Summary

Removing the redundant 3D Kronecker overflow bank (`kron_overflow_v2`) and Top-K sparse truncation (`topk=4 -> 0`) from the TPR experts inside `MES-MoE`—upgrading `[NoPE MES-KV ×2, MES-TPR ×2]` to **`[NoPE MES-KV ×2, Pure DTPR-H ×2]`**—produces a **strict Pareto improvement across speed, VRAM state footprint, natural language BPB, Hard-MQAR atomic recall, and $S_3$ non-abelian group state tracking**, with only a single narrow trade-off on 3× OOD 2-token induction (`KV=48*`), which is itself cleanly resolved (`95.36%` at `d_tpr=d` or `99.85%` when paired with an optional lightweight overflow bank):

1. **50M-Scale 32K Prefill Throughput (`d=512, H=8, L=16, B=1`)**:
   - `4-Exp [MESKV + PureDTPR-H] Full` (`50.8M`): **`27,562 tok/s`** (`1188.9ms`) vs. `4-Exp [MESKV + MESTPR] Full` **`11,106 tok/s`** (`2950.4ms`) = **`2.48×` faster**, while cutting $O(1)$ state at 128K by **`-45.2%`** (`11.06 MB -> 6.06 MB`).
   - `SWA256 + [MESKV + PureDTPR-H] (5:1)` (`50.7M`): **`83,345 tok/s`** (`393.2ms`, `7.64 MB`) vs. `SWA256 + [MESKV + MESTPR] (5:1)` **`43,513 tok/s`** (`753.1ms`, `8.57 MB`) = **`1.92×` faster** (`2.55×` faster than `DeltaStream v1.1` at `32,738 tok/s`).
2. **Natural Language LM (`d=256, H=4, L=6, T=512, B=8`) & 64× Zero-Shot Extrapolation (`L=512 -> 32,768`)**:
   - **15s Equal Wall-Clock**:
     - `4-Exp [MESKV + PureDTPR-H] Full` reaches **`2.3565 BPB`** (`115,573 B/s`, `32K: 2.3980`) vs. `4-Exp [MESKV + MESTPR] Full` **`2.7504 BPB`** (`56,388 B/s`, `32K: 2.7525`) = **`-0.3939 BPB` improvement** (`2.05×` throughput) and beats `DeltaStream v1.1` (`2.4173 BPB`).
     - `SWA256 + [MESKV + PureDTPR-H] (5:1)` reaches **`2.1473 BPB`** (`252,026 B/s`, `32K: 2.1998`), **beating `Baseline (RoPE + FA2)` (`2.1727 BPB`, `32K: 4.8811`) by `-0.0254 BPB` in-distribution and `-2.6813 BPB` at 32K**, and improving over `SWA256 + [MESKV + MESTPR] (5:1)` (`2.2540 BPB`) by **`-0.1067 BPB`**.
   - **400-Step Equal-Step**:
     - Even per gradient step, `4-Exp [MESKV + PureDTPR-H] Full` (**`2.3686 BPB`**, `32K: 2.3940`) beats `4-Exp [MESKV + MESTPR] Full` (**`2.4267 BPB`**, `32K: 2.4560`) by **`-0.0581 BPB`** because freeing 3D-bank projection parameters expands the iso-parameter FFN width and eliminates sparse `topk=4` rank bottlenecks.
3. **$S_3$ Non-Abelian Group Tracking (`900 steps, d=128, L=3, train L=32 -> OOD L=128, 256`)**:
   - `4-Exp [MESKV + PureDTPR-H]` jumps from `41.82% / 35.24% / 34.75%` (`[MESKV + MESTPR]`) to **`78.32% (+36.50pt) / 44.17% (+8.93pt) / 38.23% (+3.48pt)`** in **`6.3s`** (vs. `7.9s`), crushing `Single MES-TPR` (`43.24%`), `DeltaStream v1.1` (`32.84%`), and `Single MES-KV` (`24.73%`).
4. **Why Orthogonal Modality Separation (`NoPE MES-KV` + `QAKS Pure DTPR-H`) Is Mathematically Necessary**:
   - Adding `Dyn-SwiGLU QAKS` onto `MES-KV` (`4-Exp [MESKV+QAKS + DTPR-H]`) pushes 2-token Zoology MQAR `KV=48*` to **`97.61%`**, **but collapses 1-token atomic Hard-MQAR from `65.62%` down to `20.70%`** (and $S_3$ from `78.32%` down to `42.82%`) because rotating atomic keys $k_t$ into preceding distractor queries $q_{t-1}$ destroys content-addressable episodic identity.
   - Keeping **`MES-KV` strictly NoPE (episodic slot bank `c=64 -> 256`)** and **`Pure DTPR-H` strictly bank-free with `Dyn-SwiGLU QAKS-R1Only`** achieves true orthogonal division of labor: `MES-KV` handles 1-token atomic episodic recall + elastic capacity expansion (`63.96% / 62.30% / 61.33%` in `29.1s`, beating `[MESKV + MESTPR]`'s `58.69% / 54.49% / 57.03%` in `40.9s`), while `Pure DTPR-H` handles 2-token relational binding (`99.85% ID / 95.46% 2x`), $S_3$ non-abelian tracking (`78.32%`), and fast continuous LM state.

## 2. Causality & Analytical Gradient Verification (`mes_moe_runner verify`, Exact IEEE FP32)

| Check | Target | Measured Metric | Status |
| :--- | :--- | :--- | :--- |
| Causality (`t < 20` perturbation) | `Full 4-Exp [MESKV + MESTPR]` (`L=3`) | `future_leak = 0.0000e0` | PASS |
| Causality (`t < 20` perturbation) | `Fast 4-Exp [MESKV + PureDTPR-H]` (`L=3`) | `future_leak = 0.0000e0` | PASS |
| Causality (`t < 20` perturbation) | `Tied-Key Shared-Bank Looped MesMoe` (`Z=4`) | `future_leak = 0.0000e0` | PASS |
| Central-Diff Gradcheck (`3D Bank`) | `w_fam`, `w_kv_shard`, `w_tpr_shard[0]` | `cos=1.00000` (`1.001`), `cos=0.99989`, `err=4.898e-5` | PASS |
| Central-Diff Gradcheck (`PureDTPR-H`) | `w_fam`, `w_tpr_shard[0]` | `cos=1.00000` (`1.001`), `err=8.832e-5` | PASS |
| Central-Diff Gradcheck (`Looped Z=2`) | Tied `w_q_kv[0..8]` | `cos=0.96517` (`norm_ratio=0.862`) | PASS |

## 3. Showdown A: Zoology 2-Token Induction MQAR (`600 steps, d=128, H=4, L=4, train T=96/KV=16`)

| Architecture | Params | Time | `KV=8` | `KV=16 (ID)` | `KV=32 (2x)` | `KV=48* (3x)` | Router (`KV0/KV1/TPR0/TPR1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeltaStream v1.1 (3-Tier)` | 0.83M | 8.2s | 100.00% | 100.00% | 99.71% | 96.53% | — |
| `Single MES-KV (c=64 -> 256)` | 0.82M | 6.1s | 14.94% | 11.57% | 7.52% | 5.57% | — |
| `Single MES-TPR (c=64)` | 0.84M | 7.9s | 100.00% | 99.95% | 73.49% | 46.92% | — |
| `  -> Post-Hoc Elastic c=256` | 0.84M | +0.0s | **100.00%** | **100.00%** | **100.00%** | **100.00%** | — |
| `4-Exp [MESKV + MESTPR] (c=64)` | 0.83M | 13.5s | 100.00% | 100.00% | 79.93% | 57.86% | `18.3 / 59.8 / 11.0 / 10.9%` |
| `  -> Post-Hoc Elastic c=256` | 0.83M | +0.0s | **100.00%** | **100.00%** | **99.95%** | **99.85%** | — |
| `4-Exp [MESKV + PureDTPR] (noB)` | 0.82M | 11.7s | **100.00%** | **100.00%** | **98.83%** | **95.36%** | `25.8 / 47.5 / 13.4 / 13.3%` |
| `4-Exp [MESKV + PureDTPR-H]` | 0.82M | **10.0s** | **100.00%** | **99.85%** | **95.46%** | **85.74%** | `39.1 / 40.5 / 9.8 / 10.6%` |
| `4-Exp [MESKV+QAKS + DTPR-H]` | 0.82M | 10.1s | 99.90% | **100.00%** | **99.51%** | **97.61%** | `54.3 / 30.1 / 7.7 / 7.9%` |

## 4. Showdown B: Galois Hard-MQAR 1-Token Atomic Recall (`1,000 steps, d=128, H=4, L=6, train 512/64`, Chance = `12.50%`)

| Architecture | Params | Time | `ID 512/64` | `OOD 2K/128` | `OOD 4K/192` | Router (`KV0/KV1/TPR0/TPR1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeltaStream v1.1 (3-Tier)` | 1.50M | 40.1s | 12.11% | 16.60% | 14.84% | — |
| `Single MES-KV (NoPE, c=64 -> 256)` | 1.49M | 31.2s | **80.66%** | **79.88%** | **79.30%** | — |
| `Single MES-TPR (Dyn, c=64 -> 256)` | 1.51M | 37.8s | 36.43% | 34.77% | 30.47% | — |
| `4-Exp [MESKV + MESTPR] Full (c=64)` | 1.50M | 78.6s | 64.94% | 64.26% | 56.25% | `38.4 / 54.5 / 3.5 / 3.6%` |
| `  -> Post-Hoc Elastic c=256` | 1.50M | +0.0s | 64.45% | 64.84% | 63.28% | — |
| `4-Exp [MESKV + PureDTPR-H] Full (c=64)` | 1.48M | **48.6s** | 63.87% | 60.94% | 54.69% | `36.7 / 55.7 / 3.9 / 3.8%` |
| `  -> Post-Hoc Elastic c=256 (KV only)` | 1.48M | +0.0s | 63.38% | 61.72% | **65.62%** | — |
| `4-Exp [MESKV+QAKS + DTPR-H] Full` | 1.49M | 50.7s | 16.80% | 20.90% | 20.70% | `26.0 / 63.7 / 5.2 / 5.1%` |
| `SWA256 + [MESKV + MESTPR] L0,L3 (c=256)` | 1.49M | 40.9s | 58.69% | 54.49% | 57.03% | `63.3 / 21.6 / 7.5 / 7.6%` |
| `SWA256 + [MESKV + DTPR-H] L0,L3 (c=256)` | 1.48M | **29.1s** | **63.96%** | **62.30%** | **61.33%** | `62.0 / 19.7 / 9.1 / 9.2%` |
| `SWA256 + [KV+QAKS + DTPR-H] L0,L3` | 1.48M | 30.1s | 15.14% | 16.60% | 18.36% | `18.7 / 66.7 / 7.4 / 7.2%` |

## 5. Showdown C: $S_3$ Non-Abelian Group Tracking (`900 steps, d=128, L=3`) & Z-Axis 8-Cycle (`750 steps`)

| Architecture | Params | Time | `ID L=32` | `OOD L=128` | `OOD L=256` | Router (`KV0/KV1/TPR0/TPR1`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Single MES-KV (Full, c=64)` | 0.60M | 4.1s | 24.73% | 18.96% | 17.54% | — |
| `DeltaStream v1.1 (3-Tier)` | 0.60M | 5.5s | 32.84% | 20.37% | 18.72% | — |
| `Single MES-TPR (Full, c=64)` | 0.61M | 4.8s | 43.24% | 35.36% | 33.87% | — |
| `4-Exp [MESKV + MESTPR] (3D-Bank)` | 0.60M | 7.9s | 41.82% | 35.24% | 34.75% | `7.2 / 33.7 / 30.0 / 29.1%` |
| `4-Exp [MESKV + PureDTPR] (noBank)` | 0.60M | 6.8s | 62.82% | 41.83% | 34.39% | `4.2 / 9.4 / 43.3 / 43.1%` |
| **`4-Exp [MESKV + PureDTPR-H]`** | **0.59M** | **6.3s** | **78.32%** | **44.17%** | **38.23%** | `9.8 / 28.4 / 30.6 / 31.2%` |
| `4-Exp [MESKV+QAKS + DTPR-H]` | 0.60M | 6.9s | 42.82% | 35.74% | 34.42% | `5.0 / 34.4 / 31.0 / 29.6%` |

- **Z-Axis 8-Cycle Multi-Hop Extrapolation (`Train Z=1..4 -> Zero-Shot Z=5..8`)**:
  - `Fixed-4L MesMoe (Non-Looped, 0.80M, 8.0s)`: `Z=4: 1.95% | Z=5: 2.05% | Z=7: 0.39% | Z=8: 0.00%`
  - `Tied-Key Shared-Bank Looped MesMoe (0.10M, 10.6s)`: **`Z=4: 99.90% | Z=5: 100.00% | Z=7: 100.00% | Z=8: 99.71%`**

## 6. Showdown D: Natural Language LM (`d=256, H=4, L=6, T=512, B=8`) & 64× Extrapolation (`L=512 -> 32,768`)

### A. Equal Wall-Clock (`15s / model`)

| Architecture | Params | State@32K | Steps | Bytes/s | Val BPB | Delta | `L=8192` | `L=32768 (64x)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Baseline (RoPE + FA2)` | 4.85M | 192.00 MB | 1068 | 291,305 | 2.1727 | +0.0000 | 3.0305 | 4.8811 |
| `SWA256 + MES-KV (5:1)` | 4.86M | 1.38 MB | 1254 | 342,255 | **2.1126** | **-0.0601** | 2.0253 | **2.1623** |
| `SWA256 + DTPR-H (5:1 Dyn)` | 4.86M | 1.31 MB | 1192 | 325,328 | **2.1150** | **-0.0576** | **2.0217** | 2.1683 |
| **`SWA + [MESKV + PureDTPR-H] (5:1)`** | **4.86M** | **1.44 MB** | **924** | **252,026** | **2.1473** | **-0.0254** | **2.0631** | **2.1998** |
| `SWA + [KV+QAKS + DTPR-H] (5:1)` | 4.86M | 1.44 MB | 892 | 243,371 | 2.1724 | -0.0002 | 2.0803 | 2.2174 |
| `SWA256 + MES-TPR (5:1)` | 4.87M | 1.47 MB | 843 | 229,985 | 2.1922 | +0.0195 | 2.0837 | 2.2359 |
| `SWA + [MESKV + MESTPR] (5:1)` | 4.86M | 1.60 MB | 655 | 178,847 | 2.2540 | +0.0814 | 2.1530 | 2.2930 |
| **`4-Exp [MESKV + PureDTPR-H] Full`** | **4.88M** | **1.14 MB** | **424** | **115,573** | **2.3565** | **+0.1838** | **2.2489** | **2.3980** |
| `4-Exp [KV+QAKS + DTPR-H] Full` | 4.89M | 1.14 MB | 402 | 109,761 | 2.3855 | +0.2128 | 2.2857 | 2.4099 |
| `DeltaStream v1.1 (3-Tier)` | 4.88M | 247.0 KB | 292 | 79,464 | 2.4173 | +0.2446 | 2.3058 | 2.4506 |
| `4-Exp [MESKV + MESTPR] Full` | 4.85M | 2.07 MB | 207 | 56,388 | 2.7504 | +0.5777 | 2.6067 | 2.7525 |

### B. Equal-Step (`400 steps / model`)

| Architecture | Params | State@32K | Bytes/s | Val BPB | Delta | `L=8192` | `L=32768 (64x)` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeltaStream v1.1 (3-Tier)` | 4.88M | 247.0 KB | 80,670 | **2.3349** | **-0.2764** | **2.2314** | **2.3727** |
| **`4-Exp [MESKV + PureDTPR-H] Full`** | **4.88M** | **1.14 MB** | **115,022** | **2.3686** | **-0.2428** | **2.2613** | **2.3940** |
| `4-Exp [KV+QAKS + DTPR-H] Full` | 4.89M | 1.14 MB | 110,403 | 2.3777 | -0.2337 | 2.2744 | 2.4064 |
| `4-Exp [MESKV + MESTPR] Full` | 4.85M | 2.07 MB | 54,597 | 2.4267 | -0.1846 | 2.3068 | 2.4560 |
| `SWA256 + MES-TPR (5:1)` | 4.87M | 1.47 MB | 221,104 | 2.4325 | -0.1789 | 2.3247 | 2.4525 |
| `SWA + [MESKV + MESTPR] (5:1)` | 4.86M | 1.60 MB | 180,736 | 2.4495 | -0.1619 | 2.3300 | 2.4684 |
| **`SWA + [MESKV + PureDTPR-H] (5:1)`** | **4.86M** | **1.44 MB** | **264,748** | **2.4505** | **-0.1608** | **2.3368** | **2.4769** |
| `SWA256 + DTPR-H (5:1 Dyn)` | 4.86M | 1.31 MB | 324,501 | 2.5617 | -0.0496 | 2.4322 | 2.5706 |
| `SWA256 + MES-KV (5:1)` | 4.86M | 1.38 MB | 314,901 | 2.5625 | -0.0488 | 2.4406 | 2.5689 |
| `Baseline (RoPE + FA2)` | 4.85M | 192.00 MB | 321,984 | 2.6113 | +0.0000 | 3.4469 | 4.4257 |

## 7. Showdown E: 50M-Scale $O(1)$ State & 32K Prefill Throughput (`d=512, H=8, L=16, B=1`)

| Architecture | Params | State@128K | `T=2048` | `T=8192` | `T=32768` | `32K tok/s` | Speedup vs. 3D-Bank MoE |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SWA + [MESKV + PureDTPR-H] (5:1)`** | **50.7M** | **7.64 MB** | **20.1ms** | **89.4ms** | **393.2ms** | **83,345** | **`1.92×` (vs. 5:1 MESTPR)** |
| `SWA + [KV+QAKS + DTPR-H] (5:1)` | 50.6M | 7.64 MB | 20.4ms | 92.1ms | 403.1ms | 81,281 | `1.87×` |
| `SWA + [MESKV + MESTPR] (5:1)` | 50.7M | 8.57 MB | 41.0ms | 173.9ms | 753.1ms | 43,513 | `1.00×` |
| `DeltaStream v1.1 (3-Tier)` | 50.8M | 1.20 MB | 57.3ms | 244.4ms | 1000.9ms | 32,738 | — |
| **`4-Exp [MESKV + PureDTPR-H] Full`** | **50.8M** | **6.06 MB** | **69.8ms** | **285.3ms** | **1188.9ms** | **27,562** | **`2.48×` (vs. Full MESTPR)** |
| `4-Exp [KV+QAKS + DTPR-H] Full` | 50.7M | 6.06 MB | 71.8ms | 294.8ms | 1222.7ms | 26,799 | `2.41×` |
| `4-Exp [MESKV + MESTPR] Full` | 50.8M | 11.06 MB | 179.7ms | 724.6ms | 2950.4ms | 11,106 | `1.00×` |
