# Galois (DTPR-H / MES-KV / MES-TPR) vs. DeltaStream v1.1 (DOI: 10.5281/zenodo.25110505) Full Comparison Report

## 1. Structural, Causality & Analytical Gradient Verification (`galois ds11 verify`)
```
galois devShell ready | rustc: rustc 1.99.1 (58cf8f9c3 2026-10-13) (built from a source tarball) | nvcc: Build cuda_13.5.r13.5/compiler.39125733_0
==========================================================================================================
  DELTASTREAM v1.1 (ZENODO 25110505) STRUCTURAL & MATHEMATICAL VERIFICATION SUITE
==========================================================================================================
  [Causality] DeltaFlow v1.1 (beta<=2a + Conv4 + StateFlow) | future_leak (t < 20) = 0.0000e0
  [Causality] DeltaStream v1.1 3-Tier (DF + SC + M_persist) | future_leak (t < 20) = 0.0000e0
  [Causality] DeltaStream v1.1 Hourglass (S=4, outer=2)    | future_leak (t < 20) = 0.0000e0
  [Causality] DeltaStream v1.1 3-Tier + RTC Single-Commit (Z=3) | future_leak (t < 20) = 0.0000e0
  [Theorem 10 QAKS] J(0deg)=0.7000, J(90deg)=0.3000 -> J(theta*=52.0deg)=0.0758 | Separation Identity Err=2.220e-16
  [E2E RTC Grad]   3-Tier + Dual-Tier RTC Z=2 W_q[0]: analytic=+1.044450e-2, numeric=+1.037121e-2, abs_err=7.329e-5
  [1-Chunk TBPTT]  Halted [2,1] W_v_commit[0] err=8.285e-5 | g_commit bias err=8.449e-6
  => ALL DELTASTREAM v1.1 VERIFICATION CHECKS PASSED.

```

## 2. Associative Recall: Zoology 2-Token MQAR & Galois Hard-MQAR + Post-Hoc Elasticity (`galois ds11 mqar --steps 1000`)
```
galois devShell ready | rustc: rustc 1.99.1 (58cf8f9c3 2026-10-13) (built from a source tarball) | nvcc: Build cuda_13.5.r13.5/compiler.39125733_0
==================================================================================================================
  MQAR PART A: ZOOLOGY 2-TOKEN INDUCTION MQAR & ZERO-SHOT KV SCALING (d=128, H=4, L=4, T=96, KV=16, 600 steps)
  Evaluates zero-shot KV capacity scaling at kv = 8 (T=96), kv = 16 (T=96), kv = 32 (T=160), kv = 48* (T=224, >hd=32)
==================================================================================================================
Architecture                 | Params |   Time |      KV=8 | KV=16(ID) | KV=32(2x) | KV=48*(3x)
--------------------------------------------------------------------------------------------
Baseline (RoPE + FA2)        |  0.82M |   4.2s |    17.09% |    12.74% |     7.76% |     6.05%
DeltaFlow v1.1 (QAKS-83d)    |  0.83M |   8.3s |   100.00% |   100.00% |    99.37% |    95.51%
DeltaStream v1.1 (3-Tier)    |  0.83M |   7.8s |   100.00% |   100.00% |    99.71% |    96.44%
Galois MES-KV (RoPE, c=64)   |  0.82M |   6.2s |    15.23% |    11.04% |     7.37% |     5.18%
  -> Post-Hoc Elastic c=256  |  0.82M |  0.0s  |    15.23% |    11.04% |     7.32% |     5.37%
Galois SWA32+MES-KV (2:2)    |  0.82M |   4.8s |    14.75% |    10.30% |     7.52% |     4.35%
  -> Post-Hoc Elastic c=256  |  0.82M |  0.0s  |    14.75% |    10.30% |     7.52% |     4.35%
Galois MES-TPR (Dyn, c=64)   |  0.84M |   7.7s |   100.00% |   100.00% |    86.04% |    63.28%
  -> Post-Hoc Elastic c=256  |  0.84M |  0.0s  |   100.00% |   100.00% |   100.00% |    99.76%
Galois SWA64+DTPR-H (Dyn)    |  0.82M |   3.9s |    21.39% |    14.55% |     8.50% |     5.86%

==================================================================================================================
  MQAR PART B: GALOIS HARD-MQAR ATOMIC LONG-RANGE RECALL (d=128, H=4, L=6, train L=512 KV=64, 1000 steps)
  Tests Non-Induction atomic KV writes + OOD length/capacity extrapolation (Random = 12.50%)
  Compares fixed N_s=64 slots (DeltaStream M_persist vs MES-KV/MES-TPR c=64) & Zero-Retrain Elastic c=64->256
==================================================================================================================
Architecture                 | Params |   Time |   ID 512/64 |  OOD 2K/128 |  OOD 4K/192
--------------------------------------------------------------------------------------
Baseline (RoPE + FA2)        |  1.48M |  19.4s |      34.57% |      11.52% |      16.41%
DeltaFlow v1.1 (Dyn-SwiGLU)  |  1.50M |  42.7s |      11.33% |      15.23% |      14.45%
DeltaStream v1.1 (3-Tier)    |  1.50M |  40.8s |      12.01% |      15.62% |      15.23%
Galois SWA256+DTPR-H (4:2)   |  1.48M |  18.2s |      13.09% |      16.60% |      15.62%
Galois MES-KV (NoPE, c=64)   |  1.49M |  34.4s |      75.59% |      71.48% |      64.84%
  -> Post-Hoc Elastic c=256  |  1.49M |  0.0s  |      77.44% |      78.91% |      76.56%
Galois SWA256+MES-KV (4:2)   |  1.48M |  24.0s |      15.92% |      13.48% |      16.41%
  -> Post-Hoc Elastic c=256  |  1.48M |  0.0s  |      15.92% |      13.48% |      16.41%
Galois MES-TPR (Dyn, c=64)   |  1.51M |  39.6s |      35.55% |      35.94% |      32.03%
  -> Post-Hoc Elastic c=256  |  1.51M |  0.0s  |      35.45% |      36.72% |      35.55%
  -> Post-Hoc Adaptive O(L)  |  1.51M |  0.0s  |      35.45% |      36.72% |      35.55%

```

## 3. Natural Language LM (Equal Wall-Clock 15s/model) & 64x Extrapolation (`galois ds11 lm --seconds 15`)
```
galois devShell ready | rustc: rustc 1.99.1 (58cf8f9c3 2026-10-13) (built from a source tarball) | nvcc: Build cuda_13.5.r13.5/compiler.39125733_0
==================================================================================================================
  GALOIS vs. DELTASTREAM v1.1 — ISO-PARAM EQUAL WALL-CLOCK LM & EXTRAPOLATION (15s/model, d=256, H=4, L=6, T=512, B=8)
==================================================================================================================
Architecture                 | Params |  State@32K |  Steps |   Bytes/s |  Val BPB |    Delta
----------------------------------------------------------------------------------------------
Baseline (RoPE + FA2)        |  4.85M |  192.00 MB |   1062 |    289774 |   2.1685 |  +0.0000
    [Zero-Shot Extrap] L=512: 2.1944 | L=2048: 2.3415 | L=8192: 2.9734 | L=16384: 3.9263 | L=32768: 4.6002
DeltaFlow v1.1 (1-Tier+SF)   |  4.89M |   219.0 KB |    224 |     61124 |   2.4650 |  +0.2965
    [Zero-Shot Extrap] L=512: 2.4892 | L=2048: 2.5955 | L=8192: 2.3428 | L=16384: 2.4216 | L=32768: 2.4912
DeltaStream v1.1 (3-Tier)    |  4.88M |   247.0 KB |    211 |     57611 |   2.5318 |  +0.3633
    [Zero-Shot Extrap] L=512: 2.5386 | L=2048: 2.6498 | L=8192: 2.4175 | L=16384: 2.4820 | L=32768: 2.5508
DeltaStream v1.1 (3T+RTC Z2) |  4.83M |   343.0 KB |    112 |     30457 |   2.9881 |  +0.8195
    [Zero-Shot Extrap] L=512: 2.9890 | L=2048: 3.0743 | L=8192: 2.8385 | L=16384: 2.9406 | L=32768: 2.9585
Galois MES-KV (Full, c=64)   |  4.87M |   780.0 KB |    769 |    209845 |   2.2219 |  +0.0534
    [Zero-Shot Extrap] L=512: 2.2293 | L=2048: 2.3585 | L=8192: 2.1207 | L=16384: 2.1827 | L=32768: 2.2594
Galois SWA256+MES-KV (5:1)   |  4.86M |    1.38 MB |   1203 |    328421 |   2.1335 |  -0.0350
    [Zero-Shot Extrap] L=512: 2.1573 | L=2048: 2.2823 | L=8192: 2.0436 | L=16384: 2.0934 | L=32768: 2.1882
Galois MES-TPR (Full, c=64)  |  4.93M |    1.31 MB |    271 |     73839 |   2.5258 |  +0.3572
    [Zero-Shot Extrap] L=512: 2.5440 | L=2048: 2.6420 | L=8192: 2.4138 | L=16384: 2.4913 | L=32768: 2.5520
Galois SWA256+MES-TPR (5:1)  |  4.87M |    1.47 MB |    775 |    211458 |   2.2262 |  +0.0576
    [Zero-Shot Extrap] L=512: 2.2339 | L=2048: 2.3521 | L=8192: 2.1289 | L=16384: 2.1858 | L=32768: 2.2750
Galois SWA256+DTPR-H (Stat)  |  4.86M |    1.31 MB |   1211 |    330615 |   2.1195 |  -0.0490
    [Zero-Shot Extrap] L=512: 2.1399 | L=2048: 2.2706 | L=8192: 2.0303 | L=16384: 2.0770 | L=32768: 2.1676
Galois SWA256+DTPR-H (Dyn)   |  4.86M |    1.31 MB |   1216 |    332022 |   2.1030 |  -0.0656
    [Zero-Shot Extrap] L=512: 2.1266 | L=2048: 2.2422 | L=8192: 2.0127 | L=16384: 2.0668 | L=32768: 2.1599

```

## 4. Natural Language LM (Equal-Step / Equal-Tokens 400 steps) & 64x Extrapolation (`galois ds11 lm --steps 400`)
```
galois devShell ready | rustc: rustc 1.99.1 (58cf8f9c3 2026-10-13) (built from a source tarball) | nvcc: Build cuda_13.5.r13.5/compiler.39125733_0
==================================================================================================================
  GALOIS vs. DELTASTREAM v1.1 — ISO-PARAM EQUAL-STEP LM & EXTRAPOLATION (400 steps, d=256, H=4, L=6, T=512, B=8)
==================================================================================================================
Architecture                 | Params |  State@32K |  Steps |   Bytes/s |  Val BPB |    Delta
----------------------------------------------------------------------------------------------
Baseline (RoPE + FA2)        |  4.85M |  192.00 MB |    400 |    330015 |   2.6153 |  +0.0000
    [Zero-Shot Extrap] L=512: 2.6534 | L=2048: 2.8057 | L=8192: 3.4715 | L=32768: 4.4820
DeltaFlow v1.1 (1-Tier+SF)   |  4.89M |   219.0 KB |    400 |     77603 |   2.2974 |  -0.3178
    [Zero-Shot Extrap] L=512: 2.3013 | L=2048: 2.4302 | L=8192: 2.2000 | L=32768: 2.3300
DeltaStream v1.1 (3-Tier)    |  4.88M |   247.0 KB |    400 |     73797 |   2.3282 |  -0.2871
    [Zero-Shot Extrap] L=512: 2.3386 | L=2048: 2.4677 | L=8192: 2.2292 | L=32768: 2.3620
DeltaStream v1.1 (3T+RTC Z2) |  4.83M |   343.0 KB |    400 |     42935 |   2.3463 |  -0.2690
    [Zero-Shot Extrap] L=512: 2.3539 | L=2048: 2.4733 | L=8192: 2.2488 | L=32768: 2.3903
Galois MES-KV (Full, c=64)   |  4.87M |   780.0 KB |    400 |    215808 |   2.4900 |  -0.1253
    [Zero-Shot Extrap] L=512: 2.5413 | L=2048: 2.5924 | L=8192: 2.3649 | L=32768: 2.5031
Galois SWA256+MES-KV (5:1)   |  4.86M |    1.38 MB |    400 |    335610 |   2.6476 |  +0.0323
    [Zero-Shot Extrap] L=512: 2.6591 | L=2048: 2.7333 | L=8192: 2.5045 | L=32768: 2.6460
Galois MES-TPR (Full, c=64)  |  4.93M |    1.31 MB |    400 |     74140 |   2.3819 |  -0.2334
    [Zero-Shot Extrap] L=512: 2.3989 | L=2048: 2.4940 | L=8192: 2.2693 | L=32768: 2.4074
Galois SWA256+MES-TPR (5:1)  |  4.87M |    1.47 MB |    400 |    206364 |   2.5195 |  -0.0957
    [Zero-Shot Extrap] L=512: 2.5342 | L=2048: 2.6352 | L=8192: 2.3893 | L=32768: 2.5244
Galois SWA256+DTPR-H (Stat)  |  4.86M |    1.31 MB |    400 |    242584 |   2.5348 |  -0.0805
    [Zero-Shot Extrap] L=512: 2.5465 | L=2048: 2.6516 | L=8192: 2.4016 | L=32768: 2.5346
Galois SWA256+DTPR-H (Dyn)   |  4.86M |    1.31 MB |    400 |    243306 |   2.5611 |  -0.0542
    [Zero-Shot Extrap] L=512: 2.6283 | L=2048: 2.6619 | L=8192: 2.4323 | L=32768: 2.5705

```

## 5. Z-Axis 8-Cycle Multi-Hop Pointer Chasing & RTC Z*=4 -> Z=1 Memoization (`galois ds11 z-chase --steps 750`)
```
galois devShell ready | rustc: rustc 1.99.1 (58cf8f9c3 2026-10-13) (built from a source tarball) | nvcc: Build cuda_13.5.r13.5/compiler.39125733_0
==================================================================================================================
  Z-AXIS PART A: 8-CYCLE MULTI-HOP POINTER CHASING EXTRAPOLATION (Train Z=1..4 -> Zero-Shot Z=5..8, 750 steps)
  1,024 held-out 8-cycles, 0% identity shortcut on Z=1..7, full-cycle wrap at Z=8 (Chance = 12.50%)
==================================================================================================================
Architecture                       | Params |   Time |  Z=4(ID) | Z=5(OOD) | Z=7(OOD) | Z=8(Wrap)
----------------------------------------------------------------------------------------------
Fixed-4L RoPE + FA2                |  0.53M |   3.2s |   13.96% |   15.72% |   15.82% |    0.00%
Fixed-4L Galois DTPR-H             |  0.53M |   3.2s |    4.00% |    3.81% |    0.00% |    0.00%
DS Z-Core (Untied + Mutable S)     |  0.28M |   8.3s |   17.48% |   15.23% |   13.28% |    0.00%
DS Z-Core (Untied + Immutable S)   |  0.28M |   7.9s |   38.18% |   26.07% |   17.09% |    0.10%
DS Z-Core (Tied W_q + Immutable S) |  0.27M |   8.2s |  100.00% |  100.00% |   99.90% |   99.71%
DS v1.1 Dual-Tier RTC Z-Core       |  0.28M |   8.3s |  100.00% |  100.00% |   99.41% |   83.50%

==================================================================================================================
  Z-AXIS PART B: v1.1 READ-THINK-CONSOLIDATE (RTC) CROSS-CHUNK Z*=4 -> Z=1 MEMOIZATION TEST (750 steps)
  Chunk 0 solves 4-hop chain at Z*=4; Chunk 1 re-queries x_0 with ONLY Z=1 hop (Chance = 12.50%)
==================================================================================================================
Architecture                           | Params |   Chunk 0 (Z*=4) |  Chunk 1 (Z=1 Memo!)
------------------------------------------------------------------------------------------
Dual-Tier Z-Core (No Single-Commit)    |  0.28M |           17.58% |               18.36%
v1.1 RTC Z-Core (+ 3-Signal Commit)    |  0.28M |          100.00% |              100.00%

```

## 6. Non-Abelian S_3 Group State Tracking (`galois ds11 s3 --steps 900`)
```
galois devShell ready | rustc: rustc 1.99.1 (58cf8f9c3 2026-10-13) (built from a source tarball) | nvcc: Build cuda_13.5.r13.5/compiler.39125733_0
==================================================================================================================
  S_3 NON-ABELIAN GROUP STATE TRACKING (900 steps, d=128, L=3, train L=32 -> OOD L=128, 256 | Chance = 16.67%)
==================================================================================================================
Architecture                   | Params |   Time |    ID L=32 |   OOD L=128 |   OOD L=256
----------------------------------------------------------------------------------------
Baseline (RoPE + FA2)          |  0.59M |   3.1s |     27.12% |      19.40% |      17.93%
GDN 1-Tier (No-QAKS, No-SF)    |  0.60M |  13.7s |     44.17% |      35.31% |      30.07%
DeltaFlow v1.1 (QAKS + SF)     |  0.60M |  26.4s |     43.48% |      35.28% |      34.20%
DeltaStream v1.1 (3-Tier+SC)   |  0.60M |  23.2s |     34.45% |      20.98% |      18.49%
Galois DTPR-H (Static QAKS)    |  0.60M |  10.3s |     45.26% |      36.33% |      34.74%
Galois DTPR-H (Dyn-SwiGLU)     |  0.60M |  11.0s |     46.07% |      36.82% |      35.16%

```

## 7. 50M-Scale O(1) State Memory & 32K Prefill Throughput (`galois ds11 profile --dim 512 --heads 8 --layers 16`)
```
galois devShell ready | rustc: rustc 1.99.1 (58cf8f9c3 2026-10-13) (built from a source tarball) | nvcc: Build cuda_13.5.r13.5/compiler.39125733_0
==================================================================================================================
  O(1) STATE FOOTPRINT & NO-GRAD PREFILL THROUGHPUT SCALING (d=512, H=8, L=16, B=1)
==================================================================================================================
Architecture                 | Params |  State@32K | State@128K |     T=512 |    T=2048 |    T=8192 |   T=16384 |   T=32768 |   32K tok/s
-----------------------------------------------------------------------------------------------------------------------------------------
Baseline (RoPE + FA2)        |  50.6M |  1024.0 MB |  4096.0 MB |     3.7ms |    11.9ms |    79.3ms |   234.8ms |   721.9ms |       45391
DeltaFlow v1.1 (1-Tier+SF)   |  50.9M |    1.14 MB |    1.14 MB |    13.6ms |    48.9ms |   209.2ms |   427.4ms |   858.1ms |       38187
DeltaStream v1.1 (3-Tier)    |  50.8M |    1.20 MB |    1.20 MB |    15.3ms |    56.3ms |   242.1ms |   495.0ms |   998.9ms |       32806
DeltaStream v1.1 (HG S=4 3T) |  50.8M |    1.20 MB |    1.20 MB |    10.2ms |    28.2ms |   104.6ms |   240.6ms |   486.6ms |       67341
Galois MES-KV (Full, c=64)   |  50.8M |    4.06 MB |    4.06 MB |    16.4ms |    65.8ms |   284.5ms |   586.4ms |  1181.4ms |       27736
Galois SWA256+MES-KV (5:1)   |  50.6M |    7.26 MB |    7.26 MB |     5.9ms |    19.2ms |    87.9ms |   190.2ms |   387.7ms |       84510
Galois MES-TPR (Full, c=64)  |  51.1M |    7.00 MB |    7.00 MB |    30.3ms |   132.2ms |   551.8ms |  1109.6ms |  2225.3ms |       14725
Galois SWA256+MES-TPR (5:1)  |  50.7M |    7.81 MB |    7.81 MB |    19.0ms |    34.9ms |   139.7ms |   293.3ms |   597.6ms |       54833
Galois SWA256+DTPR-H (5:1)   |  50.7M |    6.88 MB |    6.88 MB |     3.9ms |    12.3ms |    58.3ms |   131.6ms |   267.5ms |      122486

```
