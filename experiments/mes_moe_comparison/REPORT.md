# Galois 4-Expert Heterogeneous Memory MoE (`Router -> [MESKV x2, MESTPR x2]`) + Tied-Key Shared-Bank Looped Benchmark Report

- **Implementation**: `src/mes_moe.rs`, `src/bin/mes_moe_runner.rs`, `kernels/deltastream_v11.cu` (`k_moe4_prep_fwd`, `k_moe4_combine_fwd`, `k_moe4_split_dy`, `k_moe4_router_bwd`), `src/backend/ops_deltastream.rs` (`moe4_*`)
- **CLI Entrypoint**: `galois mes-moe <verify|mqar|s3-z|lm|profile|all>` (or standalone binary `mes_moe_runner`)
- **Hardware**: NVIDIA GeForce RTX 5060 Ti (`cuda_13.5`, 100% idle GPU verified before every run)
- **Baseline Reference**: DeltaStream v1.1 ([Zenodo 25110505](https://zenodo.org/records/25110505), `DOI: 10.5281/zenodo.25110505`)

## 1. Architecture Summary

1. **4-Expert Heterogeneous Stateful Memory MoE (`MesMoeBlock`)**:
   - **Expert 0 & Expert 1 (`MESKV #0`, `MESKV #1`)**: Two symmetric Pure-NoPE exact episodic slot-eviction KV memory banks (`even` vs `odd` heads so each shard owns symmetric zero-decay infinite-horizon + recency-biased heads), executed in a single fused CUDA `mes_kv_fwd` call with zero-retraining Post-Hoc Elastic expansion (`c = 64 -> 256`).
   - **Expert 2 & Expert 3 (`MESTPR #0`, `MESTPR #1`)**: Two `Dyn-SwiGLU QAKS-R1Only` orthogonal Householder tensor-product state trackers (`ReLU^3` 3D-Merge elastic overflow + un-attenuated $\beta \in (0, 1]$ preserving $\det = -1$ group reflections), executed in a single fused CUDA `tri_delta_tpr` + `kron_overflow_v2` call.
   - **Key-Query Aligned CUDA 4-Expert Router (`galois_cuda_moe4_*`)**:
     - Inter-family gate $p_{\text{kv}} = \sigma(h_1 \cdot w_{\text{fam}} + b_{\text{fam}} + b^{\text{bal}}_{\text{fam}})$ with stop-grad `[0.05, 0.95]` starvation guardrail (`lr_mult = 4.0`).
     - Key-Query aligned intra-family shard router (`w_kv_sh`, `w_tpr_sh`, `50/50` stop-grad balance) with **negative-only write shard attenuation** (`-2.0(1 - s_{kw})` / `-2.0 s_{kw}`) so noise tokens are never boosted above `beta_kv_raw`, plus full-rank `[2d -> d]` `o_w` projection under strict iso-parameter FFN sizing (`moe_iso_ffn_d`).
2. **Tied-Key Shared-Bank Looped 4-Expert Core (`LoopedMesMoeCore`)**:
   - Loop 0 snapshots immutable causal BF16 `MESKV #0, #1` slot banks (`mes_kv_fwd_shared`) and `FastWeight/TPR #0, #1` states using Tied `W_q` + `QAKS` 1-token edge alignment.
   - Loops $z = 1 \dots Z$ perform stationary Read-Only 4-Expert Routed queries (`mes_kv_readonly_fwd`) without step embeddings, enabling zero-shot multi-hop extrapolation (`Train Z=1..4 -> Zero-Shot Z=5..8`).

## 2. Verification (`verify.log`, `TF32 = off`)

- `Full 4-Expert MesMoe` strict causality: `future_leak (t < 20) = 0.0000e0`
- `Tied-Key Shared-Bank Looped MesMoe (Z=4)` strict causality: `future_leak (t < 20) = 0.0000e0`
- CUDA Router central-difference gradcheck: `w_fam cos = 1.00000 (norm_ratio = 1.000)`, `w_kv_shard cos = 0.99979 (ratio = 0.981)`, `w_tpr_shard[0] FP32 err = 1.081e-4`
- Looped `Z=2` Tied-Key `w_q_kv[0..8]` gradcheck: `cos = 0.96531 (norm_ratio = 0.861)`

## 3. Associative Recall Showdowns (`mqar.log`)

### A. Zoology 2-Token Induction MQAR (`600 steps, d=128, H=4, L=4, train T=96/KV=16`)

| Architecture | Params | Train Time | KV=8 | KV=16 (ID) | KV=32 (2x) | KV=48* (3x) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeltaStream v1.1 (3-Tier)` | 0.83M | 7.5s | 100.00% | 100.00% | 99.71% | 97.22% |
| `Single MES-KV (c=64 -> 256)` | 0.82M | 6.7s | 15.43% | 11.23% | 7.28% | 5.42% |
| `Single MES-TPR (c=64)` | 0.84M | 7.6s | 100.00% | 100.00% | 75.88% | 49.85% |
| `  -> Post-Hoc Elastic c=256` | 0.84M | +0.0s | **100.00%** | **100.00%** | **99.95%** | **100.00%** |
| **`4-Expert MesMoe (Full, c=64)`** | 0.83M | 13.8s | 100.00% | 100.00% | 75.68% | 48.93% |
| **`  -> Post-Hoc Elastic c=256`** | **0.83M** | **+0.0s** | **100.00%** | **100.00%** | **99.85%** | **99.80%** |

### B. Galois Hard-MQAR 1-Token Atomic Recall (`1,000 steps, d=128, H=4, L=6, train 512/64`, Chance = `12.50%`)

| Architecture | Params | Train Time | ID 512/64 | OOD 2K/128 | OOD 4K/192 | 4-Expert Router `[KV#0, KV#1, TPR#0, TPR#1]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeltaStream v1.1 (3-Tier)` | 1.50M | 40.0s | 11.82% | 15.43% | 16.80% | — |
| `Single MES-TPR (Dyn, c=64 -> 256)` | 1.51M | 39.1s | 34.18% | 35.16% | 29.69% | — |
| `Single MES-KV (NoPE, c=64 -> 256)` | 1.49M | 31.6s | **78.91%** | **83.59%** | **80.47%** | — |
| **`4-Expert MesMoe (Full, c=64)`** | 1.50M | 80.0s | 61.82% | 62.11% | 55.08% | `52.7% / 38.1% / 4.6% / 4.7%` (`90.8% KV`) |
| **`  -> Post-Hoc Elastic c=256`** | **1.50M** | **+0.0s** | **62.70%** | **64.06%** | **64.06%** | `52.7% / 38.1% / 4.6% / 4.7%` |
| **`SWA256 + 4-Exp MesMoe (L0,L3, c=64)`** | 1.49M | 40.6s | 63.87% | 64.65% | 56.25% | `17.8% / 65.4% / 8.6% / 8.2%` (`83.2% KV`) |
| **`  -> Post-Hoc Elastic c=256`** | **1.49M** | **+0.0s** | **63.87%** | **66.60%** | **61.33%** | `17.8% / 65.4% / 8.6% / 8.2%` |

## 4. $S_3$ Non-Abelian Group Tracking & Z-Axis 8-Cycle Looped Extrapolation (`s3_z.log`)

### A. $S_3$ Non-Abelian Group State Tracking (`900 steps, d=128, L=3, train L=32 -> OOD L=128, 256`, Chance = `16.67%`)

| Architecture | Params | Time | ID L=32 | OOD L=128 | OOD L=256 | 4-Expert Router `[KV#0, KV#1, TPR#0, TPR#1]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Single MES-KV (Full, c=64)` | 0.60M | 3.9s | 26.00% | 19.30% | 17.48% | — |
| `DeltaStream v1.1 (3-Tier)` | 0.60M | 5.1s | 29.05% | 19.98% | 18.02% | — |
| `Single MES-TPR (Full, c=64)` | 0.61M | 4.2s | **41.92%** | **35.77%** | 34.16% | — |
| **`4-Expert MesMoe (2xKV+2xTPR)`** | **0.60M** | **8.3s** | 41.31% | 35.41% | **34.77%** | `17.4% / 26.2% / 28.7% / 27.7%` (`56.4% TPR`) |

### B. Z-Axis 8-Cycle Multi-Hop Pointer Chasing (`750 steps, Train Z=1..4 -> Zero-Shot Z=5, 7, 8`)

| Architecture | Params | Time | Z=4 (ID) | Z=5 (OOD) | Z=7 (OOD) | Z=8 (Full-Cycle OOD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Fixed-4L MesMoe (Non-Looped)` | 0.80M | 8.3s | 2.54% | 2.25% | 1.17% | 0.00% |
| **`Tied-Key Shared-Bank Looped MesMoe`** | **0.10M** | **10.3s** | **100.00%** | **99.90%** | **99.80%** | **99.22%** |

## 5. Natural Language LM, 64x Extrapolation (`512 -> 32K`) & 50M 32K Prefill (`lm_wall.log`, `lm_step.log`, `profile_50m.log`)

### A. Equal Wall-Clock (`15s/model, d=256, H=4, L=6, T=512, B=8`)

| Architecture | Params | State@32K | Steps | Bytes/s | Val BPB | L=2048 | L=8192 | L=32768 (64x) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SWA256 + DTPR-H (5:1 Dyn)` | 4.86M | 1.31 MB | 1188 | 324,342 | **2.1066** | 2.2444 | **2.0238** | **2.1572** |
| `SWA256 + MES-KV (5:1)` | 4.86M | 1.38 MB | 1214 | 331,444 | 2.1187 | 2.2807 | 2.0281 | 2.1648 |
| `Baseline (RoPE + FA2)` | 4.85M | 192.00 MB | 1290 | 352,206 | 2.1215 | 2.2955 | 2.8618 | 5.0126 |
| `SWA256 + MES-TPR (5:1)` | 4.87M | 1.47 MB | 820 | 223,851 | 2.1937 | 2.3303 | 2.0952 | 2.2376 |
| **`SWA256 + 4-Exp MesMoe (5:1)`** | **4.86M** | **1.60 MB** | **665** | **181,389** | **2.2609** | **2.3864** | **2.1500** | **2.2936** |
| `DeltaStream v1.1 (3-Tier)` | 4.88M | 247.0 KB | 295 | 80,290 | 2.4126 | 2.5482 | 2.3141 | 2.4521 |
| `4-Expert MesMoe (Full, c=64)` | 4.85M | 2.07 MB | 207 | 56,327 | 2.7546 | 2.8481 | 2.6123 | 2.7649 |

### B. Equal-Step (`400 steps/model, d=256, H=4, L=6, T=512, B=8`)

| Architecture | Params | Bytes/s | Val BPB | Delta vs Base | L=32768 (64x) | 4-Expert Router `[KV#0, KV#1, TPR#0, TPR#1]` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `DeltaStream v1.1 (3-Tier)` | 4.88M | 83,673 | **2.3342** | -0.2780 | **2.3634** | — |
| **`4-Expert MesMoe (Full, c=64)`** | **4.85M** | **56,909** | **2.4372** | **-0.1750** | **2.4595** | `21.2% / 18.9% / 30.2% / 29.7%` |
| `SWA256 + MES-TPR (5:1)` | 4.87M | 229,092 | 2.4392 | -0.1730 | 2.4559 | — |
| **`SWA256 + 4-Exp MesMoe (5:1)`** | **4.86M** | **186,173** | **2.4598** | **-0.1523** | **2.4790** | `1.0% / 1.3% / 48.9% / 48.8%` |
| `SWA256 + DTPR-H (5:1 Dyn)` | 4.86M | 320,251 | 2.5586 | -0.0536 | 2.5691 | — |
| `SWA256 + MES-KV (5:1)` | 4.86M | 350,425 | 2.5618 | -0.0503 | 2.5687 | — |
| `Baseline (RoPE + FA2)` | 4.85M | 357,631 | 2.6122 | +0.0000 | 4.4821 | — |

### C. 50M-Scale $O(1)$ State & 32K Prefill Throughput (`d=512, H=8, L=16, B=1`)

| Architecture | Params | State@128K | T=2048 | T=8192 | T=32768 | 32K tok/s |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`SWA256 + 4-Exp MesMoe (5:1)`** | **50.7M** | **8.57 MB** | **39.5 ms** | **172.4 ms** | **741.2 ms** | **44,210** |
| `DeltaStream v1.1 (3-Tier)` | 50.8M | 1.20 MB | 58.3 ms | 242.5 ms | 988.1 ms | 33,163 |
| `4-Expert MesMoe (Full, c=64)` | 50.8M | 11.06 MB | 177.5 ms | 714.4 ms | 2910.5 ms | 11,258 |
