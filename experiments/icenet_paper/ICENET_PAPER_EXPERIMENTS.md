# ICENet Standalone Paper: Unified Architecture & Experimental Verification Report

- **Published Preprint**: `paper/icenet.pdf` (`paper/icenet.tex`), Zenodo DOI [`10.5281/zenodo.25141388`](https://doi.org/10.5281/zenodo.25141388)
- **Implementation**: `src/icenet.rs`, `src/bin/icenet_runner.rs`
- **Artifacts**:
  - `experiments/icenet_paper/exp1_chunking_noise.json`
  - `experiments/icenet_paper/exp2_longctx_o1.json`
  - `experiments/icenet_paper/exp3_converge_scale.json`
  - `experiments/icenet_paper/exp4_streaming_decode.json`
  - `experiments/icenet_paper/exp5_scaling_laws.json`
  - `experiments/icenet_paper/exp5b_scaling_fix.json`
  - `experiments/icenet_paper/exp5c_iso260m.json`
  - `experiments/icenet_paper/exp5d_scaling_v2.json`
  - `experiments/icenet_paper/exp5e_scaling_adaptive.json`
  - `experiments/icenet_paper/exp5f_iso260m_matched.json`
- **Hardware**: Single NVIDIA GeForce RTX 5060 Ti (16,311 MiB VRAM, CUDA 13.5, idle `0%` baseline verified via `nvidia-smi`).

---

## 1. Architectural Upgrades Completed for the Standalone ICENet Paper

1. **Strictly $O(1)$ Constant-Memory Byte-to-Document Trunk (`TrunkArch::ConstantMesDtpr = [3, 1, 2]`)**:
   - `L0 (768d)`: `SWA(256)` with 1-step causal Key-Shift + RoPE + HeadGate (`~820B` chunk-level local syntax receptive field).
   - `L1 (768d)`: `Dyn-SwiGLU QAKS-R1Only DTPR-H` (unit-sphere QAKS rotation per Altena 2026, `DOI: 10.5281/zenodo.25110505`; $O(1)$ `16x16` Householder associative state tracking).
   - `L2 (768d)`: `SWA(128)` (RoPE) $\cup$ `NoPE MES-KV(64)` (64-slot eviction episodic KV bank per `MES-KV` `10.5281/zenodo.25060605` & `MES-MoE` `10.5281/zenodo.25129971`, merged in LogSumExp space with `L0` Value-Residual).
   - **Total Runtime State + KV Cache**: **Strictly constant `1.44 MiB`** across all sequence lengths $T \in [1\text{K}, \infty)$ (`50.4x` smaller than `BPE-32K` `72.64 MiB` at `T = 16,384B`), with **`0.0000 BPB` convergence loss** relative to $O(M^2)$ `FullCausal+DTPR` (`1.7685` vs `1.7685` at `240s`).
2. **MDL Uniform-Capped Recoverable-Surprisal Compute-Toll (`ICENet-Toll`)**:
   - Replaces raw $s^{\text{loc}}_{t+1} - s^{\text{fin}}_{t+1}$ (which falsely credited `LocalSWA64` uniform-entropy calibration on out-of-domain binary/Base64 noise) with the **MDL Uniform-Capped Gain** $G_t = \max(-1, \min(s^{\text{loc}}_{t+1}, H_0) - s^{\text{fin}}_{t+1}) + \frac{1}{2}\max(0, \min(s^{\text{loc}}_{t+2}, H_0) - s^{\text{fin}}_{t+2}) - \lambda_1$ ($H_0 = 5.6\text{ bits}$).
   - Cuts wasted `768d` Trunk calls on incompressible binary & Base64 noise from **`99.95%` (`Raw-Entropy / BLT`) down to `8.58%–12.2%` (`-87.8%` to `-91.4%`)**.
3. **Cross-Stage Value-Residual (`v0_s2`) for 2-Stage `ICENet-2` (`Double Elastic-M`)**:
   - Gathers `L0` values from `M1` into `M2` (`v0_s2 = gather_rows(v0, route2.sel_idx)`), narrowing the 2-stage BPB gap from `0.1237` down to `0.0356 BPB` while reaching **`205.0 KB/s` (`+22.2%` faster than `BPE-32K`)** at `T = 8,192`.
4. **Exact 1-Byte Trunk-Skipping Autoregressive Decoder + 8-State RFC-3629 `Utf8Dfa`**:
   - Adapts the 8-state RFC-3629 transition table and sampling logit mask of SummerAIO Research's `PixelOmni` (`https://github.com/Summer110622/PixelOmni`, `pixel_omni/omni.py:_utf8_transitions`) into a dual dynamic-chunk router gate ($\sigma_t = 0$) and fault-recovering (`step_stream`) byte decoder.
   - Skips the `768d` Trunk completely on all non-boundary bytes (`72.2%` skipped) with **`2.86e-6` exact logit equivalence** to parallel forward, yielding a **`2.06x` wall-clock decode speedup** (`350.2 -> 722.3 B/s`) and **`0 / 6,144` (`0.00%`) `U+FFFD` errors** even at `T = 1.5`.

---

## 2. Rigor Gate (`icenet_runner verify`)

- **Causality (`max_pre` future-perturbation leak at $t < 96$)**: `0.0e0` across `PI-1Stage`, `Raw-Entropy`, `ICENet-1 O(1)`, `ICENet-Toll O(1)`, and `ICENet-2 O(1)` (`3.6e-7` on `FixedStride`).
- **IEEE FP32 Central-Difference Gradcheck (`set_tf32(false)`)**:
  - `FactorEngram`: `6.80e-8 .. 2.18e-7`
  - `Stage-2 Bridge (coarse_scale2 + v0_s2)`: `2.44e-7 .. 6.66e-7`
  - `L1 Dyn-SwiGLU QAKS`: `2.08e-7 .. 3.39e-7`
  - `L2 NoPE MES-KV LSE Gate`: `9.85e-8 .. 1.47e-7`
- **UTF-8 Fracture Check**: Raw-Entropy mid-codepoint cuts `94 -> 0` with `Utf8Dfa`.

---

## 3. Experiment 1: Unified Chunking & Noise Immunity Shootout (`~37.4M` Iso-Param)

### Part A: Clean Multilingual (`50% EN + 30% JA + 20% Rust`) + `3.5% Typo` + Noise Probe (`60s` Equal Wall-Clock)

| Model | Params | `KB/s` | State+KV | **BPB All** | BPB EN | BPB JA | BPB Rust | **3.5% Typo** | Mid-UTF8 Cuts | Noise Trunk % |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BPE-32K (8L 512d FC+DTPR)` | 37.59M | 139.0 | 4.39 MiB | 1.8672 | 1.9604 | 1.9737 | 1.5217 | 2.1757 | 0 | 88.4% |
| `Fixed-K=4 (MegaByte-style)` | 37.35M | **158.8** | 1.63 MiB | 1.9133 | 2.0049 | 1.9162 | 1.7258 | 2.2108 | 1,687 | 25.0% |
| `PI-Fixed r=3.2B (H-Net-style)` | 37.35M | 150.7 | 2.07 MiB | 1.8632 | 1.9582 | 1.9172 | 1.5925 | 2.2041 | 1,852 | 96.1% |
| `Raw-Entropy H*=3.2b (BLT-style)` | 37.35M | 128.3 | 2.58 MiB | **1.8000** | 1.9027 | **1.8590** | 1.5060 | 2.1266 | **2,327** | **98.9%** |
| **`ICENet-1 (FC+DTPR, Iso+DFA)`** | 37.35M | 131.3 | 2.59 MiB | **1.8051** | **1.8999** | 1.8703 | 1.5178 | **2.1215** | **0** | 87.9% |
| **`ICENet-1 (O(1) MES+DTPR)`** | 37.37M | 124.2 | **1.44 MiB** | **1.8204** | 1.9217 | 1.8992 | **1.4996** | 2.1492 | **0** | 87.7% |

### Part B: 30%-Noisy Stream Stress Test (`45s` Equal Wall-Clock, 30% Batches with 768B Binary/Base64 Payloads)

| Model (`O(1) MES+DTPR` Trunk) | Steps | `KB/s` | Avg `M1` | Clean Val BPB | Binary `B/chunk` | Base64 `B/chunk` | **Wasted Noise Trunk %** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `PI-Fixed r=3.2B (H-Net-style)` | 1,630 | **144.8** | 320.0 | 2.0441 | 1.24 B | 1.96 B | 65.7% |
| `Raw-Entropy H*=3.2b (BLT-style)` | 1,197 | 106.3 | 698.5 | **1.9515** | 1.00 B | 1.00 B | **99.95%** |
| `ICENet-1 (Iso+DFA, No Toll)` | 1,216 | 108.0 | 675.4 | 1.9658 | 1.29 B | 1.00 B | 88.59% |
| **`ICENet-Toll (MDL H1*=1.65b)`** | **1,396 (`+16.6%`)** | **124.0** | **439.2** | **1.9714** | **11.20 B** | **6.50 B** | **12.20% (`-87.8%`)** |
| **`ICENet-Toll (MDL H1*=2.45b)`** | **1,540 (`+28.7%`)** | **136.9** | **341.2** | 2.0185 | **14.20 B** | **9.88 B** | **8.58% (`-91.4%`)** |

---

## 4. Experiment 2: $O(1)$ Memory & Throughput Scaling (`T = 1K..16K`) + `T = 8,192` Arena

### Part A: Step Throughput (`UTF8-KB/s`) & Runtime State+KV Memory (`MiB`) (`B = 1`)

| Byte Length $T$ | `BPE-32K (FC)` | `ICENet-1 (FC)` | **`ICENet-1 (O(1))`** | **`ICENet-2 (O(1))`** |
| :---: | :---: | :---: | :---: | :---: |
| `1,024` | 108.1 KB/s (4.39 MiB) | 166.8 KB/s (2.00 MiB) | 149.1 KB/s (**1.44 MiB**) | 99.8 KB/s (**1.44 MiB**) |
| `2,048` | 167.1 KB/s (8.77 MiB) | 209.8 KB/s (3.87 MiB) | 185.8 KB/s (**1.44 MiB**) | 156.6 KB/s (**1.44 MiB**) |
| `4,096` | 217.9 KB/s (18.39 MiB) | 266.1 KB/s (7.62 MiB) | 248.6 KB/s (**1.44 MiB**) | 225.0 KB/s (**1.44 MiB**) |
| `8,192` | 224.1 KB/s (35.89 MiB) | 263.4 KB/s (15.12 MiB) | 244.0 KB/s (**1.44 MiB**) | 229.2 KB/s (**1.44 MiB**) |
| `16,384` | 188.1 KB/s (72.64 MiB) | 232.2 KB/s (30.12 MiB) | **232.4 KB/s (1.44 MiB)** | 214.5 KB/s (**1.44 MiB**) |

### Part B: Long-Context `T = 8,192` Equal Wall-Clock Arena (`75s`/model, `B = 1`)

| Model | Steps | `KB/s` | State+KV | **BPB All** | BPB EN | BPB JA | BPB Rust | Granularity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `BPE-32K (8L FC+DTPR)` | 1,582 | 167.7 | 35.89 MiB | 1.7973 | 1.8789 | 2.0066 | **1.3208** | 2.42 B (static) |
| **`ICENet-1 (FC+DTPR)`** | 1,508 | 160.8 | 19.59 MiB | **1.7804** | **1.8444** | **1.9631** | 1.3784 | 2.47 B (auto) |
| **`ICENet-1 (O(1) MES+DTPR)`** | 1,446 | 154.2 | **1.44 MiB (`24.9x`)** | 1.8144 | 1.8828 | 1.9813 | 1.4272 | 2.46 B (auto) |
| **`ICENet-2 (O(1) MES+DTPR)`** | **1,922** | **205.0 (`+22.2%`)** | **1.44 MiB (`24.9x`)** | 1.8500 | 1.9235 | 2.0088 | 1.4648 | `2.60 -> 11.16 B` |

---

## 5. Experiment 3: `240s` Convergence Equivalence, 3-Seed Variance & `~100M` Scale-Up

- **$O(1)$ vs $O(M^2)$ Trunk Convergence (`60s -> 120s -> 180s -> 240s`)**:
  - `ICENet-1 (FC+DTPR)`: `1.9259 -> 1.8229 -> 1.7767 -> 1.7685` (`JA: 1.7579`)
  - **`ICENet-1 (O(1) MES+DTPR)`**: `1.9312 -> 1.8275 -> 1.7760 -> 1.7685` (**`0.0000 BPB` gap at 240s**, **`JA: 1.7452`** vs `BPE-32K` `1.8965` = **`-0.1513 BPB` Japanese win!**)
- **3-Seed Statistical Reproducibility (`Seeds 7, 42, 137`, `60s` Equal Wall-Clock)**:
  - `BPE-32K`: **`1.8601 ± 0.0069 BPB`** (`1.8534`, `1.8672`, `1.8597`)
  - **`ICENet-1 (O(1) MES+DTPR)`**: **`1.8244 ± 0.0057 BPB`** (`1.8309`, `1.8204`, `1.8219`) — **`3 / 3` seeds won (`-0.0357 BPB` mean gain, `>5σ`)**.
- **`~100M` Scale-Up Verification (`75s` Equal Wall-Clock)**:
  - `BPE-32K (14L 768d, 107.50M)`: **`2.0810 BPB`** (`EN 2.2096`, `JA 2.1003`, `Rust 1.7949`, `Typo 2.3905`)
  - **`ICENet-1 O(1) (512->1536 3L, 91.22M, -15.1% params)`**: **`2.0223 BPB` (`-0.0587 BPB` win; `EN 2.1219 [-0.0877]`, `Rust 1.6136 [-0.1813]`, `Typo 2.3273 [-0.0632]`)**.

---

## 6. Experiment 4: 1-Byte Causal Streaming Decode (`exp4_streaming_decode.json`)

- **Parallel-vs-Streaming Exactness (`37.37M` trained `ICENet-1 O(1)`)**: `max_abs_logit_diff = 2.86e-6`.
- **Trunk-Skip Decode Acceleration (`256` generated bytes)**:
  - Every-Byte Trunk Execution: `350.2 B/s` (`255 / 255` Trunk calls)
  - **Causal Trunk-Skipping**: **`722.3 B/s` (`71 / 255` Trunk calls, `72.2%` skipped, `2.06x` wall-clock speedup!)**
- **Multi-Temperature UTF-8 Validity Stress Test (`2,048` generated bytes/temperature)**:
  - `T = 0.8`: Unmasked `2` `U+FFFD` (`2/8` invalid seqs) $\to$ **`Utf8Dfa`: `0` `U+FFFD`** (`70.5%` Trunk skipped)
  - `T = 1.0`: Unmasked `9` `U+FFFD` (`3/8` invalid seqs) $\to$ **`Utf8Dfa`: `0` `U+FFFD`** (`64.2%` Trunk skipped)
  - `T = 1.5`: Unmasked `122` `U+FFFD` (`8/8` invalid seqs) $\to$ **`Utf8Dfa`: `0` `U+FFFD`** (`37.4%` Trunk skipped)

---

## 7. Experiment 5: 3-Point Iso-Parameter Scaling Laws (`37.5M -> 102M -> 260M`, `58.8 MB` Non-Repeating Corpus)

- **Corpus & Design**: Non-repeating `58.8 MB` multilingual + systems code corpus (`50.3 MB` FineWeb-Edu EN + `4.22 MB` Wiki JA + `4.25 MB` full `src/*.rs` + CUDA kernels, zero validation overlap, `BPE-32K mean = 3.09 B/tok`). Fixed `384d` byte shell (`~20.1M` params, shrinking from `53.8%` at `37.4M` to `19.8%` at `102.8M` and `7.9%` at `260.1M`) while scaling only the $O(1)$ `[SWA256, Dyn-QAKS DTPR-H, SWA128+NoPE-MES-KV64]` Trunk (`3L 768d -> 8L 1024d -> 15L 1280d`) against Iso-Parameter `BPE-32K (FullCausal+DTPR)` (`8L 512d -> 13L 768d -> 22L 1024d`).
- **Discovery & Fix — Cold-Router Bootstrapping Collapse at `>90%` Trunk Ratio**:
  - When Trunk reaches `92.1%` of parameters (`260.09M`), clipping the `98K`-parameter `w_aux` head (`0.03` loss weight) by the `240M` Trunk's `global_grad_norm` starves `w_aux` early in training, collapsing chunk length `c1_en` from `2.41B (37.5M) -> 2.30B (102M) -> 1.91B (260M)` (`9.67 KB/s`, `1.782 MB` in `180s`).
  - **Decoupled Router Warmup (`with_decoupled_aux(true)`) + Matched `H* = 4.5 bits` (`ICENet-1-Scale`)**: Applying a scale-invariant unit-clipped optimizer step to `aux_norm` & `w_aux` eliminates router collapse at `260M`, restoring healthy domain-adaptive chunking (`EN = 2.75B`, `JA = 3.69B`, `Code = 3.03B`).

### Part A: Exact `2.80 MB` Iso-Data Scaling Law (`exp5_scaling_laws.json`, `exp5b_scaling_fix.json`, `exp5c_iso260m.json`)

| Scale Tier | Architecture | Params | Trunk % | State+KV @ `T=8K` | **Iso-`2.80 MB` BPB** | $\Delta$ vs `BPE-32K` |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| `~37.5M` | `BPE-32K (8L 512d)` | 37.59M | 55.4% | 35.02 MiB | 2.1728 | baseline |
| `~37.5M` | **`ICENet-1 O(1) (3L 768d, H*=3.2b)`** | 37.37M | 46.2% | **1.44 MiB (`24.3x`)** | **2.0394** | **`-0.1334`** |
| `~37.5M` | **`ICENet-1-Scale O(1) (3L 768d, DecAux+4.5b)`** | 37.37M | 46.2% | **1.44 MiB (`24.3x`)** | **2.0684** | **`-0.1044`** |
| `~102M` | `BPE-32K (13L 768d)` | 100.51M | 75.0% | 75.07 MiB | 2.0902 | baseline |
| `~102M` | **`ICENet-1 O(1) (8L 1024d, H*=3.2b)`** | 102.76M | 80.2% | **5.43 MiB (`13.8x`)** | **1.9681** | **`-0.1221`** *(beats `260M BPE` by `-0.1011`!)* |
| `~102M` | **`ICENet-1-Scale O(1) (8L 1024d, DecAux+4.5b)`** | 102.76M | 80.2% | **5.43 MiB (`13.8x`)** | **1.9904** | **`-0.0998`** |
| `~260M` | `BPE-32K (22L 1024d)` | 260.28M | 87.1% | 170.16 MiB | 2.0692 | baseline |
| `~260M` | **`ICENet-1-Scale O(1) (15L 1280d, DecAux+4.5b)`** | 260.09M | 92.1% | **11.28 MiB (`15.1x`)** | **2.0029** | **`-0.0663`** *(EN `-0.0965`, Rust `-0.1803`, Typo `-0.0757`)* |

### Part B: Short-Window (`T = 1,024`) Equal Wall-Clock Training Trade-Off (`60s / 100s / 180s`)

| Tier (Budget) | Architecture | `KB/s` | MB Seen | **WallClk BPB** | EN | JA | **Rust+CUDA** | Typo | Granularity |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `37.5M (60s)` | `BPE-32K (8L 512d)` | 138.8 | 8.53 | 1.8179 | 1.9473 | 1.9651 | 1.3389 | 2.1340 | `3.09B` |
| `37.5M (60s)` | **`ICENet-1 O(1) (H*=3.2b)`** | 123.1 | 7.57 | **1.7718** | **1.9223** | 1.8968 | **1.2835** | 2.0789 | `2.41B` |
| `37.5M (60s)` | **`ICENet-1-Scale O(1) (4.5b)`** | 130.6 | 8.03 | **1.7810** | 1.9393 | **1.8900** | 1.3009 | **2.0779** | `2.92–4.13B` |
| `37.5M (60s)` | `ICENet-2 O(1) (2-Stage)` | **144.2** | **8.86** | 1.8684 | 2.0041 | 1.9785 | 1.4321 | 2.1677 | `2.49->9.15B` |
| `102M (100s)` | `BPE-32K (13L 768d)` | **46.6** | **4.77** | **1.9222** | 2.0546 | **2.0213** | 1.5091 | **2.2272** | `3.09B` |
| `102M (100s)` | `ICENet-1 O(1) (H*=3.2b)` | 31.4 | 3.22 | 1.9389 | **2.0463** | 2.1034 | 1.4775 | 2.2606 | `2.30B` |
| `102M (100s)` | **`ICENet-1-Scale O(1) (4.5b)`** | 34.7 | 3.56 | 1.9349 | 2.0594 | 2.0859 | **1.4594** | 2.2379 | `2.82–3.81B` |
| `102M (100s)` | `ICENet-2 O(1) (2-Stage)` | 42.5 | 4.35 | 2.0163 | 2.1092 | 2.1844 | 1.5783 | 2.3281 | `2.38->8.33B` |
| `260M (180s)` | `BPE-32K (22L 1024d)` | **15.6** | **2.88** | **2.0622** | 2.1933 | **2.1000** | 1.7435 | **2.3735** | `3.09B` |
| `260M (180s)` | `ICENet-1 O(1) (Naive 3.2b)` | 9.7 | 1.78 | 2.1036 | **2.1578** | 2.3395 | **1.6415** | 2.3925 | `1.91B` |
| `260M (180s)` | `ICENet-1-Scale O(1) (4.5b)` | 11.0 | 2.02 | 2.1185 | 2.1858 | 2.3189 | 1.6834 | 2.4041 | `2.61–3.53B` |
| `260M (180s)` | `ICENet-2 O(1) (2-Stage)` | 14.5 | 2.68 | 2.1949 | 2.2358 | 2.4035 | 1.8003 | 2.4947 | `2.13->7.94B` |

### Part C: 4-Slot Sub-Chunk Dechunking (`w_down4`), Scale-Adaptive Patch Growth (`ICENet-Adapt`), and 1-Stage vs. Symmetric Hourglass Ablation (`exp5d`–`exp5f`)

- **4-Slot Sub-Chunk Dechunking (`w_down: d_trunk -> 4 * 384 = 1536d`)**: Eliminates the `1280d -> 384d` 1-slot dechunking projection bottleneck by emitting 4 dedicated `384d` byte-offset target vectors (`k = 0, 1, 2, >=3`) aligned 1-to-1 with `Utf8Dfa` codepoint boundaries (`0.000e0` causal leak, `2.98e-7` streaming Trunk-skip exactness, `1.54e-7..1.21e-6` FP32 central-difference gradcheck).
  - **At `102M` (`ICENet-v2`, `96.78M` vs `100.51M BPE-32K`)**: Reaches **`1.9784` Iso-`2.80MB` BPB** (`-0.1102` vs `BPE-32K` `2.0886`) and **overtakes `BPE-32K` on Japanese (`JA = 2.1044` vs `2.1162`, `-0.0118 BPB`)**, winning all 4 domains (`EN -0.1375`, `JA -0.0118`, `Rust -0.2037`, `Typo -0.1157`) with `3.73M` fewer parameters.
  - **At `260M` Matched Granularity (`H* = 3.3b + DecAux + 4Slot + 131K Engram`, `261.57M`)**: Drops `260M` Iso-`2.80MB` BPB from `2.0029` down to **`1.9746 BPB` (`-0.0946 BPB` vs `260M BPE-32K` `2.0692`, `+43%` wider lead)**, achieving **`Rust+CUDA = 1.5459` (`-0.1976 BPB` vs BPE `1.7435`)**, **`EN = 2.0699` (`-0.1235 BPB`)**, **`Typo = 2.2854` (`-0.0881 BPB`)**, and improving `JA` by `-0.0373 BPB` (`2.1708 -> 2.1335`).
  - **At `260M` Scale-Adaptive Patch Growth (`ICENet-Adapt`, `14L 1280d = 246.61M [-13.7M vs BPE]`, `H* = 6.1b + 4Slot + 131K`)**: Grows chunks past `BPE-32K` (`EN = 3.38B`, `JA = 4.28B`, `Code = 3.62B`), boosting `260M` training throughput to **`13.0 KB/s` (`+34.5%` over naive `ICENet-1`)** and cutting the `180s` short-window Wall-Clock gap by `>2.3x` (**`2.0793`** vs `260.3M BPE` `2.0622`, while winning `EN` `2.1649` and `Rust+CUDA` `1.6975` inside `180s`).
  - **1-Stage `ICENet-Adapt` vs. 2-Stage Symmetric Hourglass (`ICENet-HG`, `M1 -> M2 -> M1`, `2+11+2`)**: At matched `13.0–13.2 KB/s` `260M` throughput, 1-stage `ICENet-Adapt` (`H* = 6.1b + 4Slot`) outperforms 2-stage `ICENet-HG` (`M2 = 6.74B`) by **`-0.1702 BPB` (`2.0491` vs `2.2193` Iso-`2.80MB`; `2.0793` vs `2.2388` Wall-Clock)** because strict causal Stage-2 broadcast imposes a `~7`-byte macro-boundary lookback delay on the middle `M2` layers.


