# Project Galois (`galois-rs`) — Constant-Memory Sequence Architectures in Zero-Crate Rust + Custom CUDA

[![MES-KV Retrofit DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25472883.svg)](https://doi.org/10.5281/zenodo.25472883)
[![RC-Muon DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25423793.svg)](https://doi.org/10.5281/zenodo.25423793)
[![ICENet DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25142663.svg)](https://doi.org/10.5281/zenodo.25142663)
[![MES-MoE DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25129971.svg)](https://doi.org/10.5281/zenodo.25129971)
[![MES-KV DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25060605.svg)](https://doi.org/10.5281/zenodo.25060605)

**Project Galois (`galois-rs`)** is a zero-external-crate Rust + custom CUDA C++ architectural R&D engine for strictly constant-memory ($O(1)$-state) and dynamic-token language models. Built from scratch on `std` + `nvcc` FFI with analytic backward kernels and IEEE FP32/FP64 finite-difference rigor gates, `galois-rs` serves as the unified engine behind five standalone preprints and a hybrid-LLM retrofitting technical report:

| Submodule | Focus & Core Mechanism | Runtime State | Verified Scale | Paper & Artifacts |
| :--- | :--- | :---: | :---: | :--- |
| **[Galois-04 Engine (`04/`)](#galois-04-04--galois-03--03a-03-engines)** | 2-Stage `ICENet` (`ICE 1 -> ICE 2`) × `6`-Block 3-Stage Loop Trunk (`GOPA` + `128 KiB/blk` `Whiteboard S` + `1+6 Top-2 MES-MoE` + $\mathrm{null}(P^\top)$ `ZBT` + `ARL R>=2`) × `De-ICE` `T=2` Micro-Refine + `8 B/p` V-Free `RC-Muon` + `Qwen4-35B-A3B` Prefix-Trie Byte-Logit KD | $O(1)$ (`768 KiB` total `Whiteboard S`, `0 B` Global KV) | `207.9M` (`113.5M` active; `4.84 GB` WSD `1.2993 BPB`, SFT `0.9614`, KD+DPO `82.8%–85.2%` PrefAcc) | [HF `galois-04`](https://huggingface.co/mikan-919/galois-04) · `src/04/galois_04/` · `kernels/04/` · `galois 04` |
| **[Galois-03 & 03a (`03/`)](#galois-04-04--galois-03--03a-03-engines)** | 4-Axis Engine (`GOPA Spin(4)` × `Bi-UICE` × `ZBT` × `ARL` + Web Studio) & `Galois-03a` Causal $O(1)$ Japanese IME (`.hcpt` `HCPT03A1` for [`Halfcut`](https://github.com/mikan-919/halfcut)) | $O(1)$ (`Reversible Bank` + `ZBT` nullspace slots) | `8M` IME (`.hcpt`) & 4-Axis Verification Suites | `src/03/` · `kernels/03/` · `galois 03` · `galois 03a` |
| **[Galois-02 Engine (`02/`)](#galois-02-engine-2-tier-bytewing--looped-coarse-moe-wordtrunk--jointsparseengram-34m)** | 2-Tier `ByteWing` (16×16 Nibble-DFA) × Looped `1+14 Top-2` Coarse-MoE `WordTrunk` + `JointSparseEngram-34M` + `[2,3]->3` DynLoop + `RC-Muon` + Web Studio | $O(1)$ (`128`-slot Delayed `U-MES-KV` + 4-Head `MES-MoE`) | `42.2M–262.3M` (`1.66×–2.54×` Chinchilla FLOPs; `621.7 MiB` `base-145m` preview `1.2178 BPB`) | [HF `galois-02`](https://huggingface.co/mikan-919/galois-02) · `src/02/galois_02/` · `kernels/02/galois_02.cu` · `galois 02` |
| **[VI. Disjoint-Partition MES-KV Retrofitting](#submodule-vi-disjoint-partition-mes-kv-retrofitting-lfm3-17b--qwen4-35b-a3b-on-a-single-16-gb-gpu)** | Frozen-Backbone Residual-Global `MES-KV` Swap (`b_ks=-5.5, b_gglb=0` Exact-Identity Init, `< 2304` TC Short-Circuit, FWHT-Exterior Sidecar) | `75.4–90.1 MiB` (`LFM3`) / `180.6–396.6 MiB` (`Qwen4`) | `1.73B` (`LFM3-1.7B`) & `35B-A3B` (`Qwen4`, `1M` ctx, `+9.3%` `DFly2`) | [PDF](paper/mes_retrofit.pdf) · [TeX](paper/mes_retrofit.tex) · [Zenodo](https://doi.org/10.5281/zenodo.25472883) · [HF LFM3](https://huggingface.co/mikan-919/LFM3-1.7B-MES-KV) · [HF Qwen4](https://huggingface.co/mikan-919/Qwen4-35B-A3B-MES-KV) · `src/lfm/` |
| **[V. Spin-VO-RoPE & Spin-MES-KV](#submodule-v-spin-vo-rope--spin-mes-kv-disentangling-qk-vs-vo-non-commutative-so4-rotations)** | Closed-Form RoPE/YaRN on $(Q, K)$ + Warp Kogge-Stone $\mathrm{Spin}(4) \cong SU(2)_L \times SU(2)_R$ on $(V \to O)$ + $+1/H$ `Shared-Frame Spin-VO-MES-KV` | `+1/H` KV-slot overhead (`2 d_h` floats/slot) | `0.436M–10.82M` ($A_5$, $S_5$, `PaTH-1H/2H`, Snapshot B `8×` Byte-LM, `Spin-MES-KV`) | [PDF](paper/spin_rope.pdf) · [TeX](paper/spin_rope.tex) · `src/00/spin_rope/` · `kernels/00/spin_rope.cu` |
| **[IV. RC-Muon](#submodule-iv-rc-muon-submodule-data-clocked-spectral-orthogonal-optimization)** | Submodule Data-Clock $\Delta\tau_{k,t} = M_{k,t}/M_{\mathrm{ref},k}$ ($\beta_{\mathrm{ref}}^{\Delta\tau_{k,t}}$, Telescoping $b_{c,t}$, $\lambda\Delta\tau_{k,t}$ WD, $\sqrt{\Delta\tau_{k,t}}$, `0-FLOP` Freeze) + Stationary 1D Malladi Companion | `+4 B`/matrix (`\tau_{k,t}` in `v_row`), `0` extra tuned HPs | `10.82M–66.52M` (8-Seed Dense, 5/10-Seed SFT, 5-Seed Sparse MoE, 3-Seed `98.30 MB` 2-Stage) | [PDF](paper/rc_muon.pdf) · [TeX](paper/rc_muon.tex) · [Zenodo](https://doi.org/10.5281/zenodo.25423793) · `src/02/rc_muon/` · `kernels/02/rc_muon_fast.cu` |
| **[III. ICENet](#submodule-iii-icenet-tokenizer-free-o1-byte-level-lm)** | Tokenizer-free UTF-8 DFA + MDL `ICENet-Toll` + $O(1)$ `[SWA, QAKS DTPR-H, MES-KV]` Trunk + 4-Slot Dechunking | `1.44–11.28 MiB` (`15.1×–50.4×` < BPE) | `37.5M → 260M` (`58.8 MB` EN/JA/Rust/CUDA) | [PDF](paper/icenet.pdf) · [TeX](paper/icenet.tex) · [Zenodo](https://doi.org/10.5281/zenodo.25142663) · `src/00/icenet/` |
| **[II. MES-MoE](#submodule-ii-mes-moe-heterogeneous-kv--householder-tpr-routing)** | 4-Expert CUDA Router over `[NoPE MES-KV ×2, Pure DTPR-H ×2]` + Tied-Key Shared-Bank Looped `Z`-Core | `6.06–7.64 MB` @ `128K` | `50.7M` (`32K` prefill, `64×` extrap, $S_3$, MQAR) | [PDF](paper/mes_moe.pdf) · [TeX](paper/mes_moe.tex) · [Zenodo](https://doi.org/10.5281/zenodo.25129971) · `src/00/mes_moe/` |
| **[I. MES-KV](#submodule-i-mes-kv-explicit-softmax-eviction-slot-banks)** | Shared Query-Aligned Key-Shift + Fixed-Capacity NoPE Eviction Slot Bank + `SMEM64` Rewind Kernels | `5.00–8.00 MB` @ `128K` (`-99.8%`) | `38M` (`16×` MQAR extrap, `32K` prefill, `38M–3B` CLI) | [PDF](paper/mes_kv.pdf) · [TeX](paper/mes_kv.tex) · [Zenodo](https://doi.org/10.5281/zenodo.25060605) · `src/00/mes_kv/` |

All empirical benchmarks below are measured on a single **NVIDIA GeForce RTX 5060 Ti (16 GB VRAM, Blackwell `sm_120`, CUDA 13.5)** with `0%` background GPU utilization verified prior to timed runs. Licensed under **MIT OR Apache-2.0**.

---

## Galois-04 (`04/`) & Galois-03 / 03a (`03/`) Engines

**Galois-03** (`src/03/`, `kernels/03/`) and **Galois-04** (`src/04/galois_04/`, `kernels/04/`, [`mikan-919/galois-04`](https://huggingface.co/mikan-919/galois-04), `v0.4.0`) advance the tokenizer-free $O(1)$-memory lineage across two promoted generations:

- **Galois-03 & Galois-03a (`03/`)**: Unifies four component axes — `GOPA` (`Spin(4)` predictive rotations), `Bi-UICE` (bidirectional macro-latent revision & elastic UTF-8), `ZBT` ($\mathrm{null}(P^\top)$ zero-backprop plastic memory slots with `0.0%` protected core grammar drift), and `ARL` (write-on-ready adaptive residual looping) — and branches into **`Galois-03a`** (`src/03/galois_03a/`), the $O(1)$-memory causal Japanese Kana-Kanji IME trainer and `HCPT03A1` (`.hcpt`) weight exporter powering [`Halfcut`](https://github.com/mikan-919/halfcut).
- **Galois-04 Frozen Milestone (`04/`, [`mikan-919/galois-04`](https://huggingface.co/mikan-919/galois-04))**:
  1. **2-Stage Hierarchical `ICENet` × `6`-Block 3-Stage Loop Trunk × `De-ICE` (`base-200m`: `207.91M` Unique / `113.54M` Active Params, `0 B` Global KV)**: Compresses raw UTF-8 (`d1 = 192`) into `~4.0 B/word` (`ICE 1`, `d2 = 384`) and `~12.4 B/phrase` (`ICE 2`, `d3 = 1024`), processes phrases across `ARL R = 2..3` (train) / `R = 2..6` (eval, `0.000% R = 1`) over chunked `WY` (`W = 32`) `128 KiB/block` Gated-Delta `Whiteboard S` (`768 KiB` total) + `1 Shared + Top-2/6` Single-Router Cooldown `MES-MoE` + `512`-slot $\mathrm{null}(P^\top)$ `ZBT`, and decodes parallel byte spans via `De-ICE` + L2-resident `T = 2` (`K = 17`) causal Micro-Refine (`960 KiB < 32 MiB` L2, `0.00e0` future leakage verified by `Gate G4-7`).
  2. **Multi-Rate Data-Clock `8 B/param` V-Free `RC-Muon` (No-FP8) & Subword-to-Byte Prefix-Trie KD (`4.84 GB` Pretrain → SFT → Byte-Trie KD → DPO)**: Trained strictly in BF16 Tensor-Core + FP32 Master (`allow_fp8 = false`) on 100% open-licensed corpora (`0.0%` closed-LLM synthetic data) to **`val_bpb = 1.29932`** (`step 73,800` WSD cooldown), **`0.96143` Resp Val BPB** on `llm-jp/magpie-sft-v1.0` (Apache-2.0), **`1.08283` Val BPB / `0.99970` Forward-KL bpb** under Calibrated Dual-Temperature ($\tau = 2.0$) Prefix-Trie Byte-Marginalized KD from `Qwen/Qwen4-35B-A3B` (`distill.rs`), and **`82.8%–85.2%` Val PrefAcc** (`0.85836–0.86614` Chosen BPB) under Step-0-Reference DPO.
  3. **Diagnosed Structural Floor**: Frozen at `v0.4.0` after isolating the `val_bpb ≈ 1.30` floor and 3-byte UTF-8 2nd-Kanji compound slips (`睡眠→睡眼`, `光合成→光合戻`) to the combination of a Phrase-only Trunk (`0 B` global KV) and `De-ICE`'s local `T = 2` byte window across `6`-byte Kanji compounds.

```bash
nix develop -c env GALOIS_SKIP_NEXT=1 cargo build --release --features cuda,tools
nix develop -c ./target/release/galois 04 spec --preset base-200m
nix develop -c ./target/release/galois 04 verify --preset mini
nix develop -c ./target/release/galois 04 chat --preset base-200m --ckpt path/to/best_chat.g04.ckpt --best-of 4
nix develop -c ./target/release/galois export hf-04 --ckpt path/to/best_chat.g04.ckpt --out dist/hf_galois_04
```

---

## Galois-02 Engine: 2-Tier `ByteWing` × Looped Coarse-MoE `WordTrunk` + `JointSparseEngram-34M`

**Galois-02** (`src/02/galois_02/`, `kernels/02/galois_02.cu`, `kernels/02/galois_02/*.cuh`, [`mikan-919/galois-02`](https://huggingface.co/mikan-919/galois-02)) promotes the 2nd-generation tokenizer-free dynamic-token engine into `02/` alongside `RC-Muon`:

- **Architecture (`base-145m` Chinchilla-Breaker: `262.28M` Total Unique / `134.35M` Active Dense + `33.55M` $O(1)$ Sparse / `327.51M` Effective @ `R=3`)**:
  1. **2-Tier Self-Synchronizing Causal Cutter & `ByteWing` (`1.0 B/step` × `~3.6–4.2 B/word`)**: Pairs an 8-state RFC-3629 UTF-8 DFA + rolling FNV-1a word cutter (`0%` phase drift, exact prefill/streaming tree equivalence) with a full-rank `16×16` Nibble-DFA output peeler and delayed (`m' <= M - 2`) `128`-slot `U-MES-KV` copy bridge.
  2. **Looped `WordTrunk` with Aux-Loss-Free `1 Shared + 14 Routed Top-2` Coarse-MoE FFN & Non-Collapsing `[2, 3] -> 3` Dynamic Multi-Loop**: Combines a shared-bank 4-expert `Spin-VO` / `MES-MoE` recurrent memory core with zero-sync static-capacity BF16 Tensor-Core `cublasGemmStridedBatchedEx` Top-2 MoE FFNs (`f = 640`), Sigmoid-affinity load-balancing biases (`0` auxiliary loss), per-expert split `RC-Muon` (`v` stride `sub_rows + 2`), and a strictly `R >= 2` (`0% R=1`) loop curriculum so `R = 3` improves held-out perplexity over `R = 2` (`1.14155 < 1.14260 << 1.29758` at `R=1`).
  3. **`JointSparseEngram-34M` (`+33.55M` $O(1)$ Sparse Parameters, `+1.5%` Active FLOPs)**: Dual-timescale `WordEngram` (`4 × 131,072 × 32`, including particle-skipping `(W-3, W-1)` causal skip-grams) + long-horizon `ByteEngram` (`N = 3, 5, 7, 10`) gated by context-compatibility dot-product Sigmoid projections and updated via zero-scan `O(batch)` deduplicated `SparseAdam` — reaching **`2.54×` FLOPs efficiency** at `mini-8m` and **`1.66×` FLOPs / `1.16×` wall-clock efficiency** at `base-145m` on a single 16 GB RTX 5060 Ti.
  4. **Early-Stopped `base-145m` Milestone Checkpoint ([`mikan-919/galois-02`](https://huggingface.co/mikan-919/galois-02))**: Pretrained exclusively on open-license corpora (`0` proprietary-LLM synthetic tokens) to `79,573` steps (`621.66 MiB` seen, `~5%` of Chinchilla-optimal data budget, reaching `val_bpb = 1.21779` after a `3,000`-step `R=3` WSD cosine decay), followed by open-license `llm-jp/magpie-sft-v1.0` (Apache-2.0) Stage-2 SFT (`val_resp_bpb = 0.96499`) and Stage-3 DPO (`Chosen BPB = 0.83304`). Because pretraining concluded early at `0.62 GiB`, the checkpoint acquires polite Japanese `です・ます` structure and `<|end|>` termination without reliable factual world-knowledge recall, serving as an honest architectural & systems baseline ahead of `Galois-03`.

```bash
# Build unified public `galois` binary (zero `next/` dependency)
nix develop -c env GALOIS_SKIP_NEXT=1 cargo build --release --features cuda
nix develop -c ./target/release/galois 02 verify
nix develop -c ./target/release/galois studio --port 8084
nix develop -c ./target/release/galois 02 chat --ckpt checkpoints_galois_02/base145m_dpo/best_chat.galois02.ckpt --best-of 8
```

---

## Submodule VI: Disjoint-Partition MES-KV Retrofitting (`LFM3-1.7B` & `Qwen4-35B-A3B` on a Single 16 GB GPU)

**Disjoint-Partition MES-KV Retrofitting** ([`10.5281/zenodo.25472883`](https://doi.org/10.5281/zenodo.25472883), [`paper/mes_retrofit.pdf`](paper/mes_retrofit.pdf), [`paper/mes_retrofit.tex`](paper/mes_retrofit.tex), `src/lfm/`, `kernels/02/lfm_kernels.cu`, [`mikan-919/LFM3-1.7B-MES-KV`](https://huggingface.co/mikan-919/LFM3-1.7B-MES-KV), [`mikan-919/Qwen4-35B-A3B-MES-KV`](https://huggingface.co/mikan-919/Qwen4-35B-A3B-MES-KV)) freezes all native $O(1)$ layers (`75%` of hybrid depth), FFN/MoE blocks, and embeddings while distilling only the residual $O(T)$ global Softmax attention layers (`6/24` in `LiquidAI/LFM3-1.7B`; `10/40` `QSA` in `Qwen/Qwen4-35B-A3B`) into constant-memory `MES-KV` modules on a single 16 GB RTX 5060 Ti (`0` proprietary-LLM synthetic tokens):

- **Stage-0 Exact-Identity Initialization & Short-Context Tensor-Core Parity**: Neutralizing internal QAKS offset (`b_ks = -5.5`, `< 0.25°` initial rotation vs. `34.0°` uncompensated) and Union-LSE log-odds bias (`b_gglb = 0.0`) lifts `0`-step output cosine similarity on `LFM3-1.7B` (`blk.10`) from `0.9425` to **`0.9892`** (`NMSE`: `0.1246 -> 0.0250`), while empty-bank short-circuiting (`T < W_loc + L_c`) fused with `attn_prefill_tc` (`qwenling v0.4.0`) eliminates `~1e-3` FP32-vs-BF16 MoE routing bifurcations for **100% bit-exact parity** on short/medium prompts.
- **`LFM3-1.7B-MES-KV` (`1.73B` BF16, Pre-Merged Rank-32 LoRA + `786 KB` Gates `< 0.03%`)**: Caps total 24-layer state at **`75.43 MiB`** (`transformers` `Lfm3ConstCache`) / **`90.13 MiB`** (`galois lfm`, flat **`4,626.6 MiB`** live VRAM across `1K -> 32K`, **`34.11×` smaller** at `256K`), improving held-out `2K / 8K` PPL (`12.5152 -> 12.3291` / `12.3591 -> 12.2375`) and `IFEval` instruction-strict (`67.11% -> 69.74%`, `+2.63 pt`) while preserving `GSM8K` (`57.50%`, `<think>` closure `+5.00 pt`), bilingual `Tool-Calling` (`95.00%`), and `4K` single-passkey recall (`100.0%`, `16× W_loc`).
- **`Qwen4-35B-A3B-MES-KV` (`10.80 MiB` FWHT-Exterior BF16 Sidecar, [`qwenling v0.4.0`](https://github.com/mikan-919/qwenling/releases/tag/v0.4.0))**: Placed outside `.strata` `fwht128` Walsh-Hadamard rotations via 4-stream Hyper-Connection drift-canceling cascade distillation (`1.33 GiB` workspace); serves **`1M`-token** contexts in **`11.85–12.07 GB`** constant VRAM (`-98.1%` to `-99.1%` KV at `1M`), improves `8K / 16K` PPL (`6.3243 -> 6.3149` / `11.2240 -> 11.1566`), achieves `9/9 (100%)` multi-depth Passkey (`2K–8K`) under Time-Invariant Landmark Salience + 12-token burst protection, and accelerates `DFly2` 7-token speculative decoding to **`200.1 tok/s` (`+6.4%`, short)** and **`113.1 tok/s` (`+9.3%` at `12K`, $\tau: 1.670 \to 2.133$)**.
- **`OpenAI MRCR` (`4K–128K`, 2-Needle) Rate-Distortion Audit & Zero-Retraining Elastic Tensor-Core Bank Scaling (`galois v0.2.2` & `qwenling v0.4.1`)**: Stream-ordered `4096`-byte CUDA activation pooling + `cublasGemmStridedBatchedEx` BF16 Tensor-Core bank attention & commit in `kernels/02/lfm_kernels.cu` (`1.53×` faster `64K–128K` NIAH at `M=1024`) and 36-SM `mma.sync` BF16 Tensor-Core prefill attention & tiled dirty-bit commit in `qwenling v0.4.1` (`11.5×–12.1×` faster `32K` prefill, `+0 B` extra scratch VRAM) prove that **test-time slot scaling ($M$) shifts the Shannon rate-distortion frontier continuously with zero retraining**:
  - **`LFM3-1.7B-MES-KV` (`--bank-cap 1024`, `199.26 MiB` fixed state, `5,083 MiB` flat live VRAM — `15.4×` smaller than `256K` Full-KV)**: Lifts 5-depth multi-attribute chat NIAH from `12/30 (40.0%)` at `M=256` to **`30/30 (100.0%)` across `1K..32K`** at `M=512` (`126.51 MiB`) and **`40/40 (100.0%)` across `1K..128K` (`101,709` tokens)** at `M=1024`.
  - **`Qwen4-35B-A3B-MES-KV` (`--mes-cap 8k|16k|32k|48k`, zero retraining of the `10.80 MiB` sidecar)**: Extends `100.0% (3/3)` non-periodic real-corpus Passkey NIAH linearly along $T_{100\%} \approx 2.0 \times M$ up to **`16K` @ `M=8K`** (`9.9s`, `12.42 GB`), **`32K` @ `M=16K`** (`23.0–24.1s` vs. `278.2s` pre-TC, `12.93 GB` — while lifting **`OpenAI MRCR 8k_16k` from `39.17%` to `100.00% (3/3)`**), **`64K` @ `M=32K`** (`57.4–59.2s`, `13.94 GB`), and **`96K (98,304 tok)` @ `M=48K`** (`112.7–115.0s`, `14.96 GB` alloc / `15,727 MiB` live VRAM on a single 16 GB RTX 5060 Ti).

```bash
# Run constant-memory LFM3-1.7B-MES-KV CLI, 5-axis benchmark, and OpenAI-compatible HTTP/SSE server
nix develop -c env GALOIS_SKIP_NEXT=1 cargo build --release --features cuda --bin galois
nix develop -c ./target/release/galois lfm info /path/to/LFM3-1.7B-MES-KV
nix develop -c ./target/release/galois lfm serve /path/to/LFM3-1.7B-MES-KV --addr 127.0.0.1:8080
```

---

## Submodule V: Spin-VO-RoPE & Spin-MES-KV (Disentangling $Q, K$ vs. $V \to O$ Non-Commutative $\mathrm{SO}(4)$ Rotations)

**Spin-VO-RoPE & Spin-MES-KV** ([`paper/spin_rope.pdf`](paper/spin_rope.pdf), [`paper/spin_rope.tex`](paper/spin_rope.tex), `src/00/spin_rope/`, `kernels/00/spin_rope.cu`, `kernels/00/spin_baselines.cu`, `experiments/spin_rope_paper/spin_rope_results.json`) disentangles where non-commutative $\mathrm{Spin}(4) \cong SU(2)_L \times SU(2)_R$ prefix rotations add value around unmodified FlashAttention (`75.5%` of Standard RoPE layer speed at `10.8M` via 32-lane warp Kogge-Stone `__shfl_up_sync` scans) and evicted `MES-KV` slot banks across **19 automated numerical rigor gates**:

- **20-Seed $A_5$ & $S_5$ State Tracking (`0.436M` 2L Iso-Param, `PaTH-1H` & `PaTH-2H` Controls)**:
  - On $\mathsf{NC}^1$-complete $A_5$ (`|A_5|=60`), **Spin-VO-RoPE** (closed-form RoPE on $Q, K$; $\mathrm{Spin}(4)$ on $V \to O$; `10/20` at 1L & 2L) matches dual-scan **Spin-Gauge** (`10/20`, `11/20`; Fisher `p = 1.00`), whereas $(Q, K)$-only **Spin-RoPE** (`0/20`), 1-Householder **PaTH-1H** (`0/20`, $\det \in \{\text{id}, -1\}$), and 2-Householder **PaTH-2H** (`0/20`, median `4.2%`, $\det = +1$ capable; Fisher `p = 4.4e-4` vs. Spin-VO) all fail — proving multi-cycle $A_5$ composition requires $(V \to O)$ vector-stream transport rather than $(Q, K)$ scalar score modulation.
  - On transposition-generated $S_5$ (`|S_5|=120`, $\det = -1$), 2L **PaTH-1H** hits `20/20` (`2×-Deep` median `95.0%`), whereas $\det = +1$ $\mathrm{Spin}(4)$ fits bounded `T=64` non-homomorphically (`91.9%` Gauge vs. `78.1%` Spin-VO) and degrades at `2×-Deep` (`44.9%` vs. `19.6%`).
- **Deduplicated Snapshot-B UTF-8 Byte-LM (`3.5M` & `10.8M`, `N = 5` Paired Seeds `42..46`, Holm-Bonferroni Audited)**:
  - Rebuilt with `galois data dedup-code` (`0` crate/family overlap). Byte-LM is largely negative for non-commutativity: non-rotary **ALiBi** leads `10.8M` across all lengths (`1.9152` @ `256` to `1.8469` @ `2048`), while under `10.8M NorMuon`, 2-run commutative **True TrainFreeze (`k >= 20`)** (`2.3436` unscaled @ `2048`; **`2.1098`** `QK-YaRN`), **Zero-Shot InfFreeze (`k >= 20`)** (`2.1165` `QK-YaRN`), and **Signed-$U(1)$** (`2.1320`) all match or edge 2-run **Spin-VO-RoPE** (`2.3515` unscaled; `2.1408` `+YaRN`, beating `Std RoPE + YaRN` `2.1807` [$p_{\mathrm{H}}=0.024$] and `VO-RoPE + QK-YaRN` `2.2077` [$p_{\mathrm{H}}=0.0040$]).
- **Constant-Memory `+1/H` `Shared-Frame Spin-VO-MES-KV` (`T=128 -> C=7` slots, 9-Variant Control Audit)**:
  - Storing canonical $(K_{\mathrm{sem}}, V_{\mathrm{sem}})$ (`||V|| = 1.000`) plus one head-shared value rotor snapshot $P_m$ (`+1/H` slot overhead) recovers **`100.0%`** Surviving Pair, Evicted 2-Way, and Evicted 6-Way non-commutative operator order via value readout $O_T$, where commutative $\omega = 0$ snapshots remain strictly at chance (`50.0% / 16.7%`).

```bash
# Build public engine (zero `next/` dependency) and run Spin-VO-RoPE gates & reproduction suites
nix develop -c env GALOIS_SKIP_NEXT=1 cargo build --release --features cuda --bin galois
nix develop -c ./target/release/galois spin-rope --rev3 rev11
```

---

## Submodule IV: RC-Muon (Submodule Data-Clocked Spectral Orthogonal Optimization)

**RC-Muon** ([`10.5281/zenodo.25423793`](https://doi.org/10.5281/zenodo.25423793), [`paper/rc_muon.pdf`](paper/rc_muon.pdf), [`paper/rc_muon.tex`](paper/rc_muon.tex), `src/02/rc_muon/`, `kernels/02/rc_muon_fast.cu`, `kernels/00/core/rc_muon_kernels.cuh`) formulates a unified non-stationary extension of SDE square-root and token-half-life scaling rules to hybrid polar/diagonal optimization (`Muon` / `NorMuon`). Anchored deterministically to calibration workload $M_{\mathrm{ref},k}$ (`0` extra tuned hyperparameters, `+4 B`/matrix in `v_row`, bit-identical to `NorMuon` at $\Delta\tau_{k,t} \equiv 1$), **2D polar matrices** advance dynamically along $\Delta\tau_{k,t} = M_{k,t}/M_{\mathrm{ref},k}$ (`0-FLOP` freeze at $M_{k,t} = 0$) with $\beta_{1,t} = \beta_{2,t} = \beta_{\mathrm{ref}}^{\Delta\tau_{k,t}}$, telescoping bias correction $b_{c,t} = 1 - \beta_{\mathrm{ref}}^{\tau_{k,t}}$, per-token weight decay $\lambda\Delta\tau_{k,t}$, and diffusive $\mu_{k,t} = \sqrt{\Delta\tau_{k,t}}$ in a single multi-$\Delta\tau$ batched CUDA launch, while **companion 1D AdamW parameters** apply stationary Malladi scaling at mean load $\kappa_{1\mathrm{D}} = \overline{\Delta\tau}_{1\mathrm{D}}$ (or causal running mean $\tau_{1\mathrm{D},t}/t$):

- **Crate-Family-Disjoint Multi-Seed RTX 5060 Ti Audits (`3–10` Paired Seeds)**:
  1. **Polar First-Moment ($\beta_1$) vs. $\beta_2$-Only Clocking & 8-Seed Unified Dense Multi-Rate (`10.82M`, `[1, 4, 2, 3]t`, $\overline{\Delta\tau} = 2.5$)**: Because `NS5` orthogonalizes $X_t$ before row-RMS $v_i$, $\beta_2$-only clocking yields zero gain whereas $\beta_1$-clocking drives the data-clock effect. Canonical RC-Muon reaches **`2.2641 ± 0.0107`** (online $\tau_t/t$: `2.2664`), beating Static `2.0×` (`2.3056`, $p = 2.5\times 10^{-8}$), 1D+2D dynamic (`2.2887`, $p = 5.8\times 10^{-6}$), and Malladi static mean-$\overline{\Delta\tau}$ (`2.2723`, $\bar{d} = -0.0082$, $p = 0.0012$, `8/8` seeds; widening to **`2.2496` vs. `2.2631`**, $\bar{d} = -0.0135$, $p = 4.6\times 10^{-4}$ at `1×` byte-table LR), while an 8-seed $2\times 3$ $(\beta_{1\mathrm{D}} \times \mathrm{WD}_{1\mathrm{D}})$ factorial proves per-token $\kappa\lambda$ WD is neutral-to-beneficial (`-0.0025 BPB`).
  2. **High-Dynamic-Range Masked Post-Training & Dolly-15k JA SFT (`10.82M`, `> 30×` active-byte swing)**: Beats every static baseline without switching ($\bar{d} = -0.0399$ to $-0.0605$ on 10-seed Suite 2A; $\bar{d} = -0.0603$ to $-0.1223$ BPB on 5-seed Dolly-15k JA SFT, $p \le 5.9\times 10^{-6}$, with **`+0.1500 BPB`** better off-domain retention than token-sum $+\sqrt{\Delta\tau_t}$).
  3. **Skewed Shared + 8-Routed Top-1 Sparse MoE Adaptation (`11.81M`, 5 Paired Seeds)**: Achieves `5/5`-seed 2D adaptation–retention Pareto dominance over static LR grids, Malladi static mean-$\overline{\Delta\tau}$, and Hunyuan static expert-LR scaling.
  4. **2-Stage Dynamic-Chunking Byte-LM (`66.52M` `2stage_tiny`, 5-Seed 4-Tile & 3-Seed `98.30 MB` Long Convergence)**: Full 1D Malladi scaling + 2D dynamic clocking wins 5-seed 4-Tile (`2.2945` vs. `2.3084` LR-only $\sqrt{4}$, $p = 0.0093$, and `2.4106` unscaled; `2.2708` under live chunk clocking), and extending `[1, 6, 1, 4]t` `30×` to **`98.30 MB`** (`4,000` updates, full cosine decay) overtakes Malladi static by `19.66 MB` ($p = 0.0063$, `3/3`) and finishes at **`1.5018 ± 0.0159` vs. `1.5726 ± 0.0248`** ($\bar{d} = -0.0708$ BPB, $p = 0.0053$, `3/3` seeds).

```bash
# Build public Galois engine (zero `next/` dependency) and run Dense, SFT, Sparse MoE & Multiscale suites
nix develop -c env GALOIS_SKIP_NEXT=1 cargo build --release --features cuda
nix develop -c ./target/release/galois rc-muon --help
nix develop -c ./target/release/galois 00 rc-muon-rev11
```

---

## Submodule III: ICENet (Tokenizer-Free $O(1)$ Byte-Level LM)

**ICENet (*Iso-information Causal Elastic Network*)** ([`10.5281/zenodo.25142663`](https://doi.org/10.5281/zenodo.25142663), `src/00/icenet/`) resolves four failure modes of static BPE tokenizers and dynamic byte-patching architectures — **mid-codepoint UTF-8 fractures**, the **entropy-routing noise-explosion paradox** (`99.95%` Trunk invocations on incompressible binary/Base64), **$O(M^2)$ Trunk KV growth**, and **cold-router bootstrapping collapse** when scaling the Trunk past `90%` of total parameters:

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
nix develop -c cargo build --release --features cuda
nix develop -c ./target/release/galois icenet verify
```

---

## Submodule II: MES-MoE (Heterogeneous KV + Householder TPR Routing)

**MES-MoE** ([`10.5281/zenodo.25129971`](https://doi.org/10.5281/zenodo.25129971), `src/00/mes_moe/`, `kernels/00/deltastream_v11.cu`) resolves the three-way representational conflict in homogeneous $O(1)$ memories across **1-token atomic episodic recall** (requires neighbor-invariant NoPE keys), **2-token relational induction** (requires unit-sphere Query-Aligned Key Shift, QAKS, credited to Altena 2026, *DeltaStream v1.1* [`10.5281/zenodo.25110505`](https://doi.org/10.5281/zenodo.25110505)), and **non-abelian $S_3$ group state tracking** (requires dense $\det = -1$ orthogonal Householder reflections):

- **Orthogonal Division of Labor**: Pairs two symmetric head-sharded **NoPE MES-KV** eviction slot banks ($C = 64 \to 256$ zero-shot test-time elastic scaling) with two bank-free **Pure `DTPR-H`** ($16^3$ Householder tensor-product trackers with Role-1-isolated `Dyn-SwiGLU QAKS-R1Only`), governed by a **Key-Query Aligned 4-Expert CUDA Router** with negative-only write shard attenuation and an optional **Tied-Key Shared-Bank Looped `Z`-Core** (`0.10M` params, building on Altena's `FixedPointZCore`).
- **Headline RTX 5060 Ti Results (`galois mes-moe all`)**:
  - **50.7M `32K` Prefill & $O(1)$ State**: **`83,345 tok/s`** (`393.2 ms`, **`7.64 MB`** state at `128K`) in `5:1` SWA256 hybrid (**`1.92×` faster** than 3D-bank `[MES-KV + MES-TPR]`, **`2.55×` faster** than `DeltaStream v1.1`) and **`27,562 tok/s`** (`6.06 MB`, **`2.48×` faster**) in full 16L MoE.
  - **Equal Wall-Clock LM (`15s`, `6L`, `T=512`) & `64×` Extrapolation**: `SWA256 + [MESKV + PureDTPR-H] (5:1)` overtakes `RoPE + FlashAttention-2` (**`2.1473` vs. `2.1727 BPB`**) while extrapolating `64×` zero-shot to `32K` without degradation (**`2.1998` vs. `4.8811 BPB`**).
  - **Simultaneous Synthetic Mastery**: **`78.32%`** on $S_3$ non-abelian group tracking (`+36.50 pt` over 3D-bank `MES-TPR` MoE), **`99.85% / 95.46%`** on Zoology 2-token MQAR (`KV=16/32`), **`65.62%`** on `4K` Hard-MQAR via zero-retraining KV slot scaling (`C=64 -> 256`), and **`99.71%`** zero-shot `Z=8` cycle pointer chasing (`trained on Z <= 4`).

```bash
# Reproduce MES-MoE verification, MQAR, S_3 + Z-loop, 15s/400-step LM + 64x extrap, and 50M 32K prefill
nix develop -c cargo build --release --features cuda
nix develop -c ./target/release/galois mes-moe all
```

---

## Submodule I: MES-KV (Explicit Softmax Eviction Slot Banks)

**MES-KV** ([`10.5281/zenodo.25060605`](https://doi.org/10.5281/zenodo.25060605), `src/00/mes_kv/`, `kernels/00/mes_kv.cu`) introduces constant-memory explicit Softmax KV retrieval via three primitives:

1. **Shared Query-Aligned Key-Shift (`q_{t-1}` QAKS vs. `k_{t-1}` Smearing & `ShortConv4` GDN)**
   $$k^{\text{mes}}_t = \cos\!\left(\tfrac{\pi}{2} s_t\right) k_t + \sin\!\left(\tfrac{\pi}{2} s_t\right) q_{t-1}, \qquad s_t = \sigma(W_s h_t + b_h)$$
   Strictly causal ($q_{t-1}$ only) and shared across both the local SWA and global MES-KV branches. Unlike Olsson-style key smearing ($k_{t-1}$) or KV Shifting Attention ([arXiv:2411.19574](https://arxiv.org/abs/2411.19574))—which initialize in a zero-gradient saddle ($\mathbb{E}[\langle q_T, k_{t-1}\rangle]=0$), yield `-0.0006` on RoPE FullCausal, and collapse on MES-KV MQAR-64/32 (`3.9% / 7.6%`)—mixing $q_{t-1}$ exploits positive-definite query self-similarity ($\langle q_T, q_{t-1}\rangle = d_h > 0$ at step 0) while preserving $Q/K$ subspace orthogonality against false cosine merges, improving 6L LM (`256 KiB` eval) by `-0.0742` (FullCausal) and `-0.0846` (Hybrid-MES-KV) and lifting MES-KV MQAR-64/32 to **`99.0% / 100.0%`**. Conversely, equipping Gated DeltaNet with standard `ShortConv(k=4)+SiLU`, unit-$L_2$ re-normalization, parallel SWA-QAKS, and an LR sweep improves `Pure-GDN` by `-0.7398 nats` and `Hybrid-GDN` to `1.3585`, yet adding Key-Shift onto `GDN+Conv4` **degrades** LM (`+0.1927` pure; `+0.0022` hybrid) while trailing `Hybrid-MES-KV` (`1.2859`) by **`-0.0726 nats`**.
2. **Fixed-Capacity NoPE Eviction Slot Bank (`bank_cap = 256`)**
   Stores compressed $(K, V)$ slots without RoPE, updated chunk-wise with learned write importance $\beta_t = \sigma(W_\beta h_t)$, cosine similarity threshold $\tau = 0.85$, and utility-based eviction. Yields strictly $O(1)$ recurrent/KV memory (**8.00 MB** at 10/12 layers or **5.00 MB** at 4/12 `3:1` stride vs. **3,072 MB** for Full Causal at 128K, **-99.7% / -99.8%**) and **100.0% zero-shot length extrapolation** up to `16×` training length (`512 -> 8192`).
3. **Custom `SMEM64` & Sync-Free Rewind CUDA Kernels (`kernels/00/mes_kv.cu`)**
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

### 4. $3\times 5$ Factorial Confounder Check: $q_{t-1}$ QAKS vs. $k_{t-1}$ Smearing, `ShortConv4` GDN & `NoPE`/`YaRN` (`256 KiB` eval)

| Architecture (`6L` LM / `4L` MQAR) | LM (`no KS`) | LM (`+Smeared k_{t-1}`) | LM (`+QAKS q_{t-1}`) | MQAR-64 `@512` | MQAR-64 `@8K` (`16×`) | MQAR-32 `@8K` (`16×`) |
|---|---:|---:|---:|---:|---:|---:|
| FullCausal-RoPE | 1.3740 | 1.3734 (`-0.0006`) | **1.2998 (`-0.0742`)** | **100.0%** | 2.1% (RoPE OOD) | 0.0% (RoPE OOD) |
| &nbsp;&nbsp;↳ zero-shot **RoPE+YaRN** (`+QAKS`, $O(L)$ KV) | — | — | — | **100.0%** | **100.0%** | **100.0%** |
| FullCausal-**NoPE** (`+QAKS`, $O(L)$ KV) | — | — | — | **100.0%** | **100.0%** | **100.0%** |
| SWA-Only (`W=64`) | 1.3687 | 1.3685 (`-0.0002`) | **1.3489 (`-0.0198`)** | — | — | — |
| Pure-GDN (`no Conv4` / `+Conv4`) | 2.2177 / **1.4779** | 1.5443 (`+0.0664`) | 1.6706 (`+0.1927`) | 99.5% | 95.8% | 4.2% (collapses) |
| Hybrid-GDN (`2+4`, `+Conv4`, best LR) | 1.3768 | — | **1.3585** (`1.3609` +GDN-KS) | 1.3% | 2.1% | 6.2% |
| **Hybrid-MES-KV (`4/6` LM / `3/4` MQAR, $O(1)$ KV)** | 1.3705 | 1.2953 (`3.9%` MQAR64) | **1.2859 (`-0.0846`)** | **99.0%** | 89.6% (**100.0%** @ `C=1024`) | **100.0%** |

---

## Honest Limitations, Progression & Related Work Notes

1. **Why MES-KV Evolved into MES-MoE, ICENet, RC-Muon, and Spin-MES-KV**:
   - *Algebraic State Overwrites & Evicted-Slot Order Erasure*: Standalone `MES-KV` blends cosine-similar slots via EMA (`9.4%–14.1%` on 6-overwrite state tracking), and stripping RoPE in `NoPE MES-KV` leaves surviving episodic slots `50.0%` order-blind across evicted spans. **MES-MoE** routes atomic episodic keys to `NoPE MES-KV` and state composition to `QAKS DTPR-H` (`78.32%` on $S_3$), while **Spin-Gauge RoPE & Spin-MES-KV** push $(Q, K, V)$ into a global $\mathrm{Spin}(4)$ origin gauge frame so unmodified FlashAttention and `0 B`-overhead `Spin-MES-KV` banks reach **`100.0%` $S_3$ state tracking** and **`100.0%` non-Abelian $X \to Y$ vs. $Y \to X$ order recall** simultaneously.
   - *Variable-Token Step-Rate Drift & Super-Additive Synergy*: Dynamic chunking (`ICENet` / 2-stage H-Net), variable-length packed/SFT batches, and sparse MoE routing induce `4×–50×` swings in active tokens per optimizer step, causing fixed-step `NorMuon` to under-step coherent signal bursts. **RC-Muon** tracks each matrix's continuous data clock and Frobenius SNR in `0 bytes` of extra 2D VRAM (`-0.3972` to `-0.7770 BPB`) and composes **super-additively** with **Spin-Gauge RoPE** (`-0.5166 BPB` combined, `-0.0360 BPB` extra synergy).
   - *Short-Window Wall-Clock Crossover at `260M`*: While **ICENet** wins `2.80 MB` Iso-Data BPB across every scale (`37.5M` `-0.1334`, `102M` `-0.1221`, `260M` `-0.0946` vs. `BPE-32K`) and wins `60s` Equal Wall-Clock at `37.5M`, short-window (`T = 1,024`) `180s` Equal Wall-Clock at `260M` still retains a narrow `+0.0171 BPB` aggregate edge for `BPE-32K` (`2.0622` vs. `246.6M ICENet-Adapt` `2.0793` at `13.0 KB/s`, though `ICENet-Adapt` already leads on English and Rust/CUDA inside `180s`). Multi-GPU scaling beyond `1B` parameters remains future work.
2. **Related Work Attribution**:
   - Closest to **MES-KV** is **Key-Value Means (KVM)** ([arXiv:2605.09877](https://arxiv.org/abs/2605.09877)); MES-KV differs via online $\tau$-thresholded merge/insert with utility-based dynamic eviction, exact snapshot-rewind backpropagation, Shared Query-Aligned Key-Shift, and zero-shot test-time `C` expansion.
   - Single-layer induction via adjacent key smearing ($k_{t-1}$) was introduced by **Olsson et al. (2022)** ([arXiv:2209.11895](https://arxiv.org/abs/2209.11895)) and generalized in **KV Shifting Attention** ([arXiv:2411.19574](https://arxiv.org/abs/2411.19574)); unit-sphere L2-renormalized Query-Aligned Key Shift (`QAKS`, mixing $q_{t-1}$) and `FixedPointZCore` iterative consolidation used across **MES-KV**, **MES-MoE**, and **ICENet** build on **Altena (2026), *DeltaStream v1.1*** ([`10.5281/zenodo.25110505`](https://doi.org/10.5281/zenodo.25110505)).
   - The 8-state RFC-3629 UTF-8 transition table (`0`: boundary, `1..3`: remaining continuation bytes, `4..7`: `0xE0`/`0xED`/`0xF0`/`0xF4` guards) and autoregressive byte-logit masking rule used in **ICENet** (`Utf8Dfa`) and `Galois-OmniHNet` are adapted from **SummerAIO Research (`Summer110622`), [*Pixel*](https://github.com/Summer110622/Pixel) and [*PixelOmni*](https://github.com/Summer110622/PixelOmni)** (`pixel_omni/omni.py:_utf8_transitions`, MIT License), extended in ICENet to gate dynamic iso-information / MDL chunk closures ($\sigma_t = 0$), recover on raw non-UTF-8 binary streams, and align 1-to-1 with 4-Slot Sub-Chunk Dechunking.

---

## Unified CLI (`galois`)

```bash
# Build unified engine (zero external Rust crate dependencies; run inside `nix develop -c` on NixOS)
cargo build --release --features cuda
./target/release/galois --help

# Run Submodule VI (LFM3-MES-KV), Submodule V (Spin-VO-RoPE), and Submodule IV (RC-Muon) suites:
./target/release/galois lfm info /path/to/LFM3-1.7B-MES-KV
./target/release/galois spin-rope --rev3 rev11
./target/release/galois rc-muon --help
./target/release/galois 02 verify

# Run Submodule III (ICENet), Submodule II (MES-MoE), or Submodule I (MES-KV) suites directly:
./target/release/galois icenet verify
./target/release/galois mes-moe all
./target/release/galois meskv 38m
./target/release/galois meskv extrap 38m

# Launch live Galois HTTP telemetry dashboard or Galois-02 Web Studio:
./target/release/galois serve --port 8080
./target/release/galois studio --port 8084

# Rust-native data builders, Hugging Face .safetensors export, and Hub upload (no Python required):
./target/release/galois data dedup-code
./target/release/galois export hf-04 --ckpt path/to/best_chat.g04.ckpt
cargo build --release --features cuda,tools
./target/release/galois data g02-mix --preset high-density
./target/release/galois upload --preset galois-04 --dry-run
```

> **Note for non-native GPU builds:** `build.rs` compiles with `-arch=native` by default. To target a specific compute capability (e.g., H100 `sm_90` or A100 `sm_80`), pass `CUDA_ARCH=sm_90 cargo build --release --features cuda`.

---

## Citation

```bibtex
@techreport{mikan919_2026_mesretrofit,
  author      = {mikan-919},
  title       = {Disjoint-Partition MES-KV Retrofitting: Converting Residual Global Attention in Hybrid Language Models to Strictly Constant Memory on a Single 16 GB GPU},
  institution = {Project Galois (galois-rs) and qwenling},
  year        = {2026},
  month       = dec,
  type        = {Technical Report},
  publisher   = {Zenodo},
  doi         = {10.5281/zenodo.25472883},
  url         = {https://doi.org/10.5281/zenodo.25472883}
}

@misc{mikan919_2026_spinrope,
  author       = {mikan-919},
  title        = {Spin-VO-RoPE and Spin-MES-KV: Disentangling Query-Key vs. Value-Output Non-Commutative SO(4) Rotations Around Unmodified Online-Softmax Attention and Evicted KV Banks},
  year         = {2026},
  howpublished = {Project Galois Technical Report (\texttt{galois-rs})},
  url          = {https://github.com/mikan-919/galois}
}

@misc{mikan919_2026_rcmuon,
  author       = {mikan-919},
  title        = {RC-Muon: Submodule Data-Clocked Spectral Orthogonal Optimization for Non-Stationary Dynamic-Token Models},
  year         = {2026},
  publisher    = {Zenodo},
  doi          = {10.5281/zenodo.25423793},
  url          = {https://doi.org/10.5281/zenodo.25423793}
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
