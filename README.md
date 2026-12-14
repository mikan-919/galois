# Project Galois (`galois-rs`) — Constant-Memory Sequence Architectures in Zero-Crate Rust + Custom CUDA

[![ICENet DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25142663.svg)](https://doi.org/10.5281/zenodo.25142663)
[![MES-MoE DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25129971.svg)](https://doi.org/10.5281/zenodo.25129971)
[![MES-KV DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25060605.svg)](https://doi.org/10.5281/zenodo.25060605)

**Project Galois (`galois-rs`)** is a zero-external-crate Rust + custom CUDA C++ architectural R&D engine for strictly constant-memory ($O(1)$-state) and dynamic-token language models. Built from scratch on `std` + `nvcc` FFI with analytic backward kernels and IEEE FP32/FP64 finite-difference rigor gates, `galois-rs` serves as the unified engine behind five standalone preprints:

| Submodule | Focus & Core Mechanism | Runtime State | Verified Scale | Paper & Artifacts |
| :--- | :--- | :---: | :---: | :--- |
| **[V. Spin-Gauge RoPE & Spin-MES-KV](#submodule-v-spin-gauge-rope--spin-mes-kv-non-abelian-spin4-parallel-transport)** | Proper-Time $\Delta\tau_t$ + $C^\infty$ Scale-Equivariant $\mathrm{Spin}(4) \cong SU(2)_L \times SU(2)_R$ Origin-Gauge Push/Pullback Inside Unmodified FlashAttention | `0 B` extra KV-slot RAM (`8 floats`/fiber stream) | `0.43M–10.82M` ($S_3$, `8×` UTF-8 extrap, `16×` KV, `2×2` RC-Muon) | [PDF](paper/spin_rope.pdf) · [TeX](paper/spin_rope.tex) · `src/spin_rope.rs` · `kernels/spin_rope.cu` |
| **[IV. RC-Muon](#submodule-iv-rc-muon-rate--and-coherence-aware-spectral-orthogonal-optimization)** | Continuous Data-Clock $\Delta\tau_t$ + Frobenius Drift-to-Diffusion SNR $c_{\mathrm{snr}}$ + `NS5`-Centered Alignment Gate (`0 B` extra 2D VRAM) | `0 B` extra 2D tensor VRAM (`2 scalars` in `v_row`) | `10.82M–253.7M` (Packed Dense, Masked SFT/CoT, Sparse MoE, 2-Stage) | [PDF](paper/rc_muon.pdf) · [TeX](paper/rc_muon.tex) · `src/rc_muon_bench.rs` · `kernels/core_ops.cu` |
| **[III. ICENet](#submodule-iii-icenet-tokenizer-free-o1-byte-level-lm)** | Tokenizer-free UTF-8 DFA + MDL `ICENet-Toll` + $O(1)$ `[SWA, QAKS DTPR-H, MES-KV]` Trunk + 4-Slot Dechunking | `1.44–11.28 MiB` (`15.1×–50.4×` < BPE) | `37.5M → 260M` (`58.8 MB` EN/JA/Rust/CUDA) | [PDF](paper/icenet.pdf) · [TeX](paper/icenet.tex) · [Zenodo](https://doi.org/10.5281/zenodo.25142663) · [Ledger](experiments/icenet_paper/ICENET_PAPER_EXPERIMENTS.md) |
| **[II. MES-MoE](#submodule-ii-mes-moe-heterogeneous-kv--householder-tpr-routing)** | 4-Expert CUDA Router over `[NoPE MES-KV ×2, Pure DTPR-H ×2]` + Tied-Key Shared-Bank Looped `Z`-Core | `6.06–7.64 MB` @ `128K` | `50.7M` (`32K` prefill, `64×` extrap, $S_3$, MQAR) | [PDF](paper/mes_moe.pdf) · [TeX](paper/mes_moe.tex) · [Zenodo](https://doi.org/10.5281/zenodo.25129971) · [Ablations](experiments/mes_moe_comparison/ABLATION_DTPR_VS_MESTPR.md) |
| **[I. MES-KV](#submodule-i-mes-kv-explicit-softmax-eviction-slot-banks)** | Shared Query-Aligned Key-Shift + Fixed-Capacity NoPE Eviction Slot Bank + `SMEM64` Rewind Kernels | `5.00–8.00 MB` @ `128K` (`-99.8%`) | `38M` (`16×` MQAR extrap, `32K` prefill, `38M–3B` CLI) | [PDF](paper/mes_kv.pdf) · [TeX](paper/mes_kv.tex) · [Zenodo](https://doi.org/10.5281/zenodo.25060605) |

All empirical benchmarks below are measured on a single **NVIDIA GeForce RTX 5060 Ti (16 GB VRAM, Blackwell `sm_120`, CUDA 13.5)** with `0%` background GPU utilization verified prior to timed runs. Licensed under **MIT OR Apache-2.0**.

---

## Submodule V: Spin-Gauge RoPE & Spin-MES-KV (Non-Abelian $\mathrm{Spin}(4)$ Parallel Transport)

**Spin-Gauge RoPE & Spin-MES-KV** ([`paper/spin_rope.pdf`](paper/spin_rope.pdf), `src/spin_rope.rs`, `src/backend/ops_spin.rs`, `kernels/spin_rope.cu`) demonstrates that per-token FlashAttention separability does **not** require Abelian positional commutativity ($[A_p, A_q] = 0$). Factoring each head dimension into $4\text{D}$ quaternion blocks transported by smooth $C^\infty$ scale-equivariant $\mathrm{Spin}(4) \cong SU(2)_L \times SU(2)_R$ Wilson lines $(U_{L,t}, U_{R,t})$ embeds Standard 2-plane RoPE bit-identically at step `0` (`Gate 1` max diff `< 1e-7`) while unlocking exact path-ordered non-Abelian holonomy $\Gamma_{j\to i} = \prod_{s=j+1}^i \delta q_s$ inside **100% unmodified FlashAttention** via an origin-gauge push $\tilde{Z}_t = U_{L,t} Z_t \overline{U_{R,t}}$ ($Z \in \{Q, K, V\}$) and local-frame pullback $O_i = \overline{U_{L,i}} \tilde{O}_i U_{R,i}$:

- **Strict Iso-Parameter RTX 5060 Ti Benchmarks (`galois spin-rope`)**:
  - **Non-Abelian $S_3$ Group State Tracking (`0.43M` 2L FlashAttention, trained at `T=64`, chance `16.7%`)**: Lifts accuracy from **`16.0%` → `100.0%`** in-distribution, **`15.8%` → `100.0%`** at zero-shot `2×` compositional depth (`T=128`), and **`16.4%` → `79.7%`** under zero-shot `4×` boilerplate dilution (`T=256`).
  - **Raw UTF-8 EN+JA+Code Byte-LM & Zero-Shot `8×` Length Extrapolation (`3.541M`, `T_train=256 → T_eval=2,048`)**: Improves in-domain loss by **`-0.0572 BPB`** (`2.3543` vs. `2.4115`) and eliminates Standard RoPE's `+0.1444 BPB` extrapolation penalty, winning `8×` unseen length by **`-0.2078 BPB`** (**`2.3481` vs. `2.5559`**).
  - **Constant-Memory `16×`-Compressed `Spin-MES-KV` (`T=128 → C=8` slots, `0 B` extra slot RAM)**: Caching origin-gauge $(\tilde{K}_j, \tilde{V}_j)$ directly inside `MES-KV` slots achieves **`100.0%` early-entity retention** alongside **`100.0%` non-Abelian $X \to Y$ vs. $Y \to X$ order recall** (vs. `50.0%` order-blind ceiling on `NoPE MES-KV`).
  - **Super-Additive `2 × 2` Synergy with `RC-Muon` (`10.819M` 6L Dense, `-8.9%` FFN width cut for exact param parity, `3.28 MB` EN+JA+Code, zero LR retuning)**: Reaches **`2.5067 BPB`** vs. `3.0234` (`Std RoPE + NorMuon`) on 4-Tile Packed pretraining (**`-0.5166 BPB`**, **`-0.0360 BPB` super-additive extra synergy** beyond `-0.0834 - 0.3972 = -0.4806`, and `-0.5325 BPB` at `8×` extrap) and **`2.4051` vs. `2.6559` (`-0.2508 BPB`)** on Dynamic Multi-Rate schedules.

```bash
# Run all 5 Spin(4) rigor gates (step-0 RoPE, norm isometry, gauge invariance, holonomy, FP64 gradcheck) + benchmarks
nix develop -c cargo build --release --features cuda --bin galois
nix develop -c ./target/release/galois spin-rope
nix develop -c ./target/release/galois spin-rope --synergy
```

---

## Submodule IV: RC-Muon (Rate- and Coherence-Aware Spectral Orthogonal Optimization)

**RC-Muon** ([`paper/rc_muon.pdf`](paper/rc_muon.pdf), `src/rc_muon_bench.rs`, `src/galois_flagship.rs`, `kernels/core_ops.cu`) resolves the step-index vs. data-time clock mismatch of fixed-step spectral orthogonal optimizers (`Muon` / `NorMuon`, where `NS5` normalizes away batch token volume $\|G_t\|_F$). Storing `[e_t, tau_cum]` in two trailing floats of `NorMuon`'s existing row-RMS buffer (`0 bytes` extra 2D tensor VRAM) and introducing **zero new user-tuned hyperparameters**, `RC-Muon` couples continuous per-matrix data-clock accumulation $\Delta\tau_t$, Jensen-bounded Frobenius drift-to-diffusion SNR $c_{\mathrm{snr}} \in [0, 1]$, an `NS5`-equilibrium-centered cosine alignment gate ($\cos_{\mathrm{eff}} = \cos\theta + 0.05 w_t$), and quasi-ballistic rate scaling ($\Delta\tau_t^{0.74 + 0.16 c_{\mathrm{snr}}}$):

- **Verified Across Four Mainstream & Hierarchical Regimes on RTX 5060 Ti (`0` LR retuning)**:
  1. **Non-H-Net Standard-RoPE 6L Dense (`10.82M`, `3.28 MB` EN+JA+Code)**: Degenerates cleanly to `1.00×` `NorMuon` on static 1-tile batches (`2.1140` vs. `2.1124`), while improving 4-Tile Packed pretraining by **`-0.3972 BPB`** (**`2.6262` vs. `3.0234`**, effective step multiplier `×2.81`) and Dynamic Multi-Rate `[1t, 4t, 2t, 3t]` by **`-0.2100 BPB`** (**`2.4459` vs. `2.6559`**).
  2. **Non-H-Net Prompt-Masked Variable-Length SFT / CoT Post-Training (`10.82M`, `33.5×` active target-token swing `832..27,904 B/step`)**: Reaches **`2.4553 BPB`**, beating `NorMuon` (`2.5398`, **`-0.0845 BPB`**) and heuristic `Token-Sqrt LR` (`2.4963`, **`-0.0410 BPB`** across EN, JA, and Code).
  3. **Non-H-Net DeepSeek-Style Shared + 8-Routed Top-1 Sparse MoE (`11.81M`, domain-burst `[1t, 3t, 2t]`)**: Per-expert independent data clocks (`Shared ×2.35`, `Routed ×0.84–×1.16`) reach **`2.9356 BPB`** vs. `1×LR NorMuon` `3.2299` (**`-0.2943 BPB`**) and prevent global `2×LR` specialist Code forgetting by **`-0.1903 BPB`** (`2.8385` vs. `3.0288`).
  4. **2-Stage Hierarchical Dynamic-Chunking `2stage_tiny` (`66.52M`)**: Improves 1-Tile pretraining by **`-0.0729 BPB`** (`2.2056` vs. `2.2785`), 4-Tile Packed by **`-0.7770 BPB`** (**`2.3657` vs. `3.1427`**, beating `Sqrt-2×LR` `2.6698` by **`-0.3041 BPB`**), and `20s` Equal Wall-Clock Dynamic Core by **`-0.6770 BPB`** (`2.5278` vs. `3.2048`). Powers the `253.72M` asymmetric 2-stage flagship checkpoint to **`Val BPB = 1.1137`**.

```bash
# Reproduce Non-H-Net Dense, Prompt-Masked SFT/CoT, Shared+Routed Sparse MoE, and 2-Stage Multiscale RC-Muon arenas
nix develop -c ./target/release/galois rc-muon-general
nix develop -c ./target/release/galois flagship rc-muon-arena
```

---

## Submodule III: ICENet (Tokenizer-Free $O(1)$ Byte-Level LM)

**ICENet (*Iso-information Causal Elastic Network*)** ([`10.5281/zenodo.25142663`](https://doi.org/10.5281/zenodo.25142663), `src/icenet.rs`, `src/bin/icenet_runner.rs`) resolves four failure modes of static BPE tokenizers and dynamic byte-patching architectures — **mid-codepoint UTF-8 fractures**, the **entropy-routing noise-explosion paradox** (`99.95%` Trunk invocations on incompressible binary/Base64), **$O(M^2)$ Trunk KV growth**, and **cold-router bootstrapping collapse** when scaling the Trunk past `90%` of total parameters:

- **Core Architecture**:
  1. **8-State RFC-3629 `Utf8Dfa` & Iso-Information Causal Routing**: Adapts the 8-state UTF-8 transition table and sampling logit mask of **SummerAIO Research's [`PixelOmni`](https://github.com/Summer110622/PixelOmni)** (`pixel_omni/omni.py:_utf8_transitions`), extending its ground-state invariant ($\sigma_t = 0$) into a fault-recovering dynamic chunk-boundary router gate over causal local byte surprisal $\sum H^{\mathrm{loc}}_t \ge H^*$ from a parameter-amortized `384d` byte shell (`FactorEngram` + `2× LocalSWA(64)`, shrinking to `7.9%` of parameters at `260M`) — eliminating mid-character cuts (`2,327 -> 0`) and masking illegal continuation bytes during generation (`0 / 6,144` `U+FFFD` across `T ∈ {0.8, 1.0, 1.5}`).
  2. **MDL Uniform-Capped Compute-Toll (`ICENet-Toll`, $H_0 = 5.6\text{ bits}$)**: Caps local reference surprisal at an incompressible uniform ceiling so out-of-domain binary/Base64 spans coalesce into `6.5–14.2 B` chunks, eliminating **`87.8%–91.4%`** of wasted Trunk calls (`99.95% -> 8.58%`) and speeding up 30%-noisy training by `+16.6%` to `+28.7%`.
  3. **Strictly $O(1)$ Hybrid Trunk & Decoupled Router Warmup**: Repeats `[SWA(256), Dyn-SwiGLU QAKS-R1Only DTPR-H, SWA(128) ∪ NoPE MES-KV(64)]` triads (`0.0000 BPB` convergence gap vs. $O(M^2)$ `FullCausal+DTPR` at `240s`: `1.7685` vs. `1.7685`, Japanese **`-0.1513 BPB`** vs. `BPE-32K`) in **`1.44 MiB`** constant state+KV at `37.4M` (**`50.4×` smaller** than `BPE-32K` `72.64 MiB` at `16K`), with scale-invariant unit-clipped auxiliary router warmup (`with_decoupled_aux`).
  4. **4-Slot Sub-Chunk Dechunking (`W_down: d_trk -> 4 × 384d`) & `2.06×` Trunk-Skipping Decode**: Projects each Trunk vector to 4 offset-specialized byte slots aligned 1-to-1 with 1–4 byte UTF-8 codepoints (`0` extra per-byte Trunk FLOPs), while skipping **`72.2%`** of Trunk calls during 1-byte streaming generation (`350.2 -> 722.3 B/s`, parallel-vs-streaming logit diff `2.98e-7`).

### 3-Point Iso-Parameter Scaling Laws (`37.5M → 102M → 260M`, `58.8 MB` Non-Repeating EN + JA + Rust/CUDA Corpus)

| Scale Tier | Architecture | Params | State+KV @ `8K` | Iso-`2.80MB` BPB ↓ | $\Delta$ vs. `BPE-32K` & Highlights |
| :---: | :--- | :---: | :---: | :---: | :--- |
| `37.5M` | `BPE-32K (8L 512d FC+DTPR)` | 37.59M | 35.02 MiB | 2.1728 | baseline (`60s` WallClk `1.8179`) |
| `37.5M` | **`ICENet-1 O(1) (3L 768d, H*=3.2b)`** | 37.37M | **1.44 MiB (`24.3×`)** | **2.0394** | **`-0.1334`** (`60s` WallClk **`1.7718`**, wins all domains) |
| `102M` | `BPE-32K (13L 768d FC+DTPR)` | 100.51M | 75.07 MiB | 2.0902 | baseline (`2.0886` in 5D) |
| `102M` | **`ICENet-1 O(1) (8L 1024d, H*=3.2b)`** | 102.76M | **5.43 MiB (`13.8×`)** | **1.9681** | **`-0.1221`** (**beats `2.53×` larger `260M BPE` by `-0.1011`!**) |
| `102M` | **`ICENet-v2 O(1) (8L 1024d, 4Slot+2Dec)`** | **96.78M** | 5.53 MiB (`13.6×`) | **1.9784** | **`-0.1102`** (**sweeps EN, JA [`2.1044 < 2.1162`], Rust & Typo**) |
| `260M` | `BPE-32K (22L 1024d FC+DTPR)` | 260.28M | 170.16 MiB | 2.0692 | baseline (`180s` WallClk `2.0622` @ `15.6 KB/s`) |
| `260M` | **`ICENet-4Slot O(1) (15L 1280d, H*=3.3b)`** | 261.57M | **11.28 MiB (`15.1×`)** | **1.9746** | **`-0.0946`** (**`+43%` over 1-Slot; Rust/CUDA `-0.1976`, EN `-0.1235`**) |
| `260M` | **`ICENet-Adapt O(1) (14L 1280d, H*=6.1b)`** | **246.61M** | **11.24 MiB (`15.1×`)** | 2.0491 | **`+34.5%` speed (`13.0 KB/s`)**, `180s` WallClk **`2.0793`** (`-0.1702` vs. 2-Stage Hourglass) |

```bash
# Build and run ICENet numerical rigor gate (causality, gradcheck, UTF-8 DFA, streaming skip) & scaling suites
nix develop -c cargo build --release --features cuda --bin icenet_runner
nix develop -c ./target/release/icenet_runner verify
```

---

## Submodule II: MES-MoE (Heterogeneous KV + Householder TPR Routing)

**MES-MoE** ([`10.5281/zenodo.25129971`](https://doi.org/10.5281/zenodo.25129971), `src/mes_moe.rs`, `kernels/deltastream_v11.cu`) resolves the three-way representational conflict in homogeneous $O(1)$ memories across **1-token atomic episodic recall** (requires neighbor-invariant NoPE keys), **2-token relational induction** (requires unit-sphere Query-Aligned Key Shift, QAKS, credited to Altena 2026, *DeltaStream v1.1* [`10.5281/zenodo.25110505`](https://doi.org/10.5281/zenodo.25110505)), and **non-abelian $S_3$ group state tracking** (requires dense $\det = -1$ orthogonal Householder reflections):

- **Orthogonal Division of Labor**: Pairs two symmetric head-sharded **NoPE MES-KV** eviction slot banks ($C = 64 \to 256$ zero-shot test-time elastic scaling) with two bank-free **Pure `DTPR-H`** ($16^3$ Householder tensor-product trackers with Role-1-isolated `Dyn-SwiGLU QAKS-R1Only`), governed by a **Key-Query Aligned 4-Expert CUDA Router** with negative-only write shard attenuation and an optional **Tied-Key Shared-Bank Looped `Z`-Core** (`0.10M` params, building on Altena's `FixedPointZCore`).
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

## Submodule I: MES-KV (Explicit Softmax Eviction Slot Banks)

**MES-KV** ([`10.5281/zenodo.25060605`](https://doi.org/10.5281/zenodo.25060605), `src/mes_paper_bench.rs`, `kernels/galois_kernels.cu`) introduces constant-memory explicit Softmax KV retrieval via three primitives:

1. **Shared Query-Aligned Key-Shift (1-Layer Induction Primitive)**
   $$k^{\text{mes}}_t = \cos\!\left(\tfrac{\pi}{2} s_t\right) k_t + \sin\!\left(\tfrac{\pi}{2} s_t\right) q_{t-1}, \qquad s_t = \sigma(W_s h_t)$$
   Strictly causal ($q_{t-1}$ only) and shared across both the local SWA and global MES-KV branches (zero extra parameters). In a $2\times 4$ factorial confounder check, Key-Shift improves 6L LM by `-0.0831` (Full Causal) and `-0.0910` (Hybrid-MES-KV), improves 38M Full Causal by `-0.1433`, and lifts MQAR-64 from `3.9%` to `100.0%` — **but gives zero benefit to Gated DeltaNet (`+0.0012` LM, `1.3%` MQAR)**, showing that Key-Shift requires sharp Softmax explicit KV memory.
2. **Fixed-Capacity NoPE Eviction Slot Bank (`bank_cap = 256`)**
   Stores compressed $(K, V)$ slots without RoPE, updated chunk-wise with learned write importance $\beta_t = \sigma(W_\beta h_t)$, cosine similarity threshold $\tau = 0.85$, and utility-based eviction. Yields strictly $O(1)$ recurrent/KV memory (**8.00 MB** at 10/12 layers or **5.00 MB** at 4/12 `3:1` stride vs. **3,072 MB** for Full Causal at 128K, **-99.7% / -99.8%**) and **100.0% zero-shot length extrapolation** up to `16×` training length (`512 -> 8192`).
3. **Custom `SMEM64` & Sync-Free Rewind CUDA Kernels (`kernels/galois_kernels.cu`)**
   XOR-swizzled bank-conflict-free unit-normalized BF16x2 SMEM keys (`k_mes_update_chunk_smem64`), 8-warp deferred Value-bank updates, and sync-free slot-partitioned backward rewind (`k_mes_rewind_chunk_bwd_waves64`). Achieves **31,622 tok/s** training at 38M (`4/12`, **93.7%** of FullCausal) and **2.62× faster prefill than FullCausal at 32K** (crossover at `~9K` for `4/12`, `~19–20K` for `10/12`).

### 1. Flagship 38M Language Modeling (`d=512, H=8 [hd=64], 12L, seq=1024, W=128, B=4, 1000 steps`)

| Model | Params | tok/s | 1k-Step Val ↓ | vs Full (+KS) | WC@45s ↓ | WC@90s ↓ | KV Mem @128K |
|---|---:|---:|---:|---:|---:|---:|---:|
| FullCausal-38M (no KS) | 37.90M | 34,879 | 1.3585 | +0.1433 | 1.5782 | 1.4058 | 3,072.00 MB |
| **FullCausal-38M (+ KS)** | 37.95M | 33,763 | **1.2152** | — | **1.4074** | **1.2575** | 3,072.00 MB |
| SWA-Only-38M (+ KS) | 38.15M | 36,549 | 1.2916 | +0.0764 | 1.4721 | 1.3259 | 2.00 MB |
| Hybrid-GDN-38M (+ KS) | 38.15M | 23,375 | 1.3872 | +0.1721 | 1.8570 | 1.5545 | 4.25 MB |
| **Hybrid-MES-KV-38M (10/12, +KS)** | 38.15M | **27,430** | **1.2192** | **+0.0040** | 1.4634 | 1.3240 | **8.00 MB (-99.7%)** |
| **Hybrid-MES-KV-38M (4/12, 3:1, +KS)** | 38.15M | **31,622** | **1.2231** | **+0.0079** | **1.4150** | **1.2879** | **5.00 MB (-99.8%)** |

### 2. Real-Corpus 38M Zero-Shot Extrapolation & Test-Time Bank Scaling (`train L=1024, C_train=256`, all +KS)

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

---

## Honest Limitations, Progression & Related Work Notes

1. **Why MES-KV Evolved into MES-MoE, ICENet, RC-Muon, and Spin-MES-KV**:
   - *Algebraic State Overwrites & Evicted-Slot Order Erasure*: Standalone `MES-KV` blends cosine-similar slots via EMA (`9.4%–14.1%` on 6-overwrite state tracking), and stripping RoPE in `NoPE MES-KV` leaves surviving episodic slots `50.0%` order-blind across evicted spans. **MES-MoE** routes atomic episodic keys to `NoPE MES-KV` and state composition to `QAKS DTPR-H` (`78.32%` on $S_3$), while **Spin-Gauge RoPE & Spin-MES-KV** push $(Q, K, V)$ into a global $\mathrm{Spin}(4)$ origin gauge frame so unmodified FlashAttention and `0 B`-overhead `Spin-MES-KV` banks reach **`100.0%` $S_3$ state tracking** and **`100.0%` non-Abelian $X \to Y$ vs. $Y \to X$ order recall** simultaneously.
   - *Variable-Token Step-Rate Drift & Super-Additive Synergy*: Dynamic chunking (`ICENet` / 2-stage H-Net), variable-length packed/SFT batches, and sparse MoE routing induce `4×–50×` swings in active tokens per optimizer step, causing fixed-step `NorMuon` to under-step coherent signal bursts. **RC-Muon** tracks each matrix's continuous data clock and Frobenius SNR in `0 bytes` of extra 2D VRAM (`-0.3972` to `-0.7770 BPB`) and composes **super-additively** with **Spin-Gauge RoPE** (`-0.5166 BPB` combined, `-0.0360 BPB` extra synergy).
   - *Short-Window Wall-Clock Crossover at `260M`*: While **ICENet** wins `2.80 MB` Iso-Data BPB across every scale (`37.5M` `-0.1334`, `102M` `-0.1221`, `260M` `-0.0946` vs. `BPE-32K`) and wins `60s` Equal Wall-Clock at `37.5M`, short-window (`T = 1,024`) `180s` Equal Wall-Clock at `260M` still retains a narrow `+0.0171 BPB` aggregate edge for `BPE-32K` (`2.0622` vs. `246.6M ICENet-Adapt` `2.0793` at `13.0 KB/s`, though `ICENet-Adapt` already leads on English and Rust/CUDA inside `180s`). Multi-GPU scaling beyond `1B` parameters remains future work.
2. **Related Work Attribution**:
   - Closest to **MES-KV** is **Key-Value Means (KVM)** ([arXiv:2605.09877](https://arxiv.org/abs/2605.09877)); MES-KV differs via online $\tau$-thresholded merge/insert with utility-based dynamic eviction, exact snapshot-rewind backpropagation, Shared Query-Aligned Key-Shift, and zero-shot test-time `C` expansion.
   - Unit-sphere L2-renormalized Query-Aligned Key Shift (`QAKS`, Theorem 10) and `FixedPointZCore` iterative consolidation used in **MES-MoE** and **ICENet** build on **Altena (2026), *DeltaStream v1.1*** ([`10.5281/zenodo.25110505`](https://doi.org/10.5281/zenodo.25110505)).
   - The 8-state RFC-3629 UTF-8 transition table (`0`: boundary, `1..3`: remaining continuation bytes, `4..7`: `0xE0`/`0xED`/`0xF0`/`0xF4` guards) and autoregressive byte-logit masking rule used in **ICENet** (`Utf8Dfa`) and `Galois-OmniHNet` are adapted from **SummerAIO Research (`Summer110622`), [*Pixel*](https://github.com/Summer110622/Pixel) and [*PixelOmni*](https://github.com/Summer110622/PixelOmni)** (`pixel_omni/omni.py:_utf8_transitions`, MIT License), extended in ICENet to gate dynamic iso-information / MDL chunk closures ($\sigma_t = 0$), recover on raw non-UTF-8 binary streams, and align 1-to-1 with 4-Slot Sub-Chunk Dechunking.

---

## Unified CLI & Large-Scale Benchmarking (`galois`, 38M–3B+)

```bash
# Build unified engine (zero external Rust crate dependencies; run inside `nix develop -c` on NixOS)
cargo build --release --features cuda

# Run Submodule V (Spin-Gauge RoPE & Spin-MES-KV) and Submodule IV (RC-Muon) suites:
./target/release/galois spin-rope
./target/release/galois spin-rope --synergy
./target/release/galois rc-muon-general
./target/release/galois flagship rc-muon-arena

# Run Submodule III (ICENet), Submodule II (MES-MoE), or Submodule I (MES-KV) suites directly:
./target/release/galois icenet verify
./target/release/galois mes-moe all
./target/release/galois mes-paper-38m
./target/release/galois mes-paper-extrap 38m

# Launch live Galois HTTP inference & telemetry dashboard:
./target/release/galois_serve --port 8080

# Generic large-scale benchmarking (`bench`, presets: 38m, 114m, 500m, 1b, 3b on u8/u16/u32 shards)
./target/release/galois bench --help
./target/release/galois bench --preset 114m --train /path/to/train.bin --steps 500 --eval-every 250
./target/release/galois bench --preset 1b --train /path/to/train.u16 --val /path/to/val.u16 \
  --dtype u16 --vocab 50257 --steps 2000 --eval-every 500
```

> **Note for non-native GPU builds:** `build.rs` compiles with `-arch=native` by default. To target a specific compute capability (e.g., H100 `sm_90` or A100 `sm_80`), pass `CUDA_ARCH=sm_90 cargo build --release --features cuda`.

---

## Citation

```bibtex
@misc{mikan919_2026_spinrope,
  author       = {mikan-919},
  title        = {Spin-Gauge RoPE and Spin-MES-KV: Non-Abelian Spin(4) Fiber-Bundle Parallel Transport Inside Unmodified FlashAttention and Constant-Memory KV Caches},
  year         = {2026},
  howpublished = {Project Galois Technical Report (\texttt{galois-rs})},
  url          = {https://github.com/mikan-919/galois}
}

@misc{mikan919_2026_rcmuon,
  author       = {mikan-919},
  title        = {RC-Muon: Rate- and Coherence-Aware Spectral Orthogonal Optimization for Dynamic-Token Foundation Models},
  year         = {2026},
  howpublished = {Project Galois Technical Report (\texttt{galois-rs})},
  url          = {https://github.com/mikan-919/galois}
}

@misc{mikan919_2026_icenet,
  author       = {mikan-919},
  title        = {ICENet: Iso-Information Causal Elastic Networks for Constant-Memory, UTF-8-Exact, and Noise-Immune Byte-Level Language Modeling},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25142663},
  url          = {https://doi.org/10.5281/zenodo.25142663}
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
