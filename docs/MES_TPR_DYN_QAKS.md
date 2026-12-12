# MES-TPR: LearnTau-10x+Div + Dyn-SwiGLU QAKS-R1Only 技術設計・ベンチマーク総括

**対象リポジトリ**: `galois` (Rust + Custom CUDA C++, Zero External Crates)  
**検証環境**: NixOS + NVIDIA RTX 5060 Ti 16GB (`nvcc 13.5`, `rustc 1.99.1`)  
**関連コミット**: `69aad3c` → `4504cef` → `669ae49` → `550f2b4` → `05eeada` → `760929e` → `d9a4e6c` → `72487ec` → `a75111b`  
**日付**: 2026-12-12

---

## 1. 結論（推奨標準仕様）

**`LearnTau-10x+Div` + Zero-Softmax `ReLU^3` + Causal 3D Kronecker Merge + `Dyn-SwiGLU QAKS-R1Only`**（コミット `72487ec`）が、以下の 3 軸すべてを同時に満たすパレート最適設計として確定した。

1. **短文脈 LM (`T=512`, 400 steps)**: `2.3983 BPB`（BiSparse WY 比 `-0.0403` / No-QAKS 比 `-0.0382`, `53,216 B/s`）
2. **64 倍ゼロショット長さ外挿 (`T=512 → 32K`)**: 破綻ゼロ。512→32K で `-0.0299 BPB` 改善（`2.4580 → 2.4281`）、8K では `2.2683 BPB` で全モデル首位、32K でも BiSparse WY 比 `-0.0356 BPB`・No-QAKS 比 `-0.0396 BPB` を維持
3. **Hard-MQAR 厳密連想検索 (`512/64` 学習 → `512〜8K/256*` OOD)**: `c=256` で **`52.15% / 49.22% / 45.31% / 46.88%`**（No-QAKS 比 `+7.62 / +3.71 / +4.29 / +3.52pt`）、`tau=0` で 8K* **`49.22%`**

---

## 2. アーキテクチャ設計と数式

### 2.1 MES-TPR v2 + LearnTau-10x+Div (`4504cef`, `05eeada`)
- **2 軸スパース 3 次テンソル積状態 (`BiSparse WY k=4`)**: 各ヘッドの 3D テンソル状態 $S \in \mathbb{R}^{16 \times 16 \times 16}$ を 2 つのロールベクトル $r_1, r_2 \in \mathbb{R}^{16}$（各 Top-$k=4$ 活性化）とフィラー $f \in \mathbb{R}^{16}$ の外積で更新。
- **Delta-Residual Surprisal + 弾性 Overflow Bank**: 圧縮状態で予測できなかった残差ノルム（Surprisal）がヘッドごとの学習可能閾値 $\tau_{\text{surp},h} = \text{softplus}(\tilde{\tau}_{\text{surp},h})$ を超えたトークンのみ 3D Overflow Bank へ退避。
- **Zero-Softmax (`ReLU^3`) + 厳密因果 3D Kronecker Merge**: Bank 検索スコアは $\text{ReLU}(q_1^\top r_1 \cdot q_2^\top r_2)^3$。バンク満杯時・類似鍵出現時はヘッドごとの学習可能閾値 $\tau_{\text{merge},h} = \sigma(\tilde{\tau}_{\text{merge},h})$ で 3D Kronecker 合成。
- **10x LR Boost + 分散初期化 (`LearnTau-10x+Div`)**: $\tau_{\text{surp},h} \in [0.25, 0.75]$、$\tau_{\text{merge},h} \in [0.45, 0.90]$ をストライド置換で初期化し LR 10 倍・WD 0 で最適化することで、ヘッドが **Exact-Mem / Aggressive-Compress / Strict-Needle / Balanced** の 4 アーキタイプへ自然分化。
- **推論時 O(1)〜O(L) 弾性ノブ**: 同一チェックポイントのまま `Pure TPR (off)` / `Bounded (c=64)` / `Expanded (c=256)` / `Adaptive (c=0)` / `Full Exact (tau=0)` を再学習なしで切替可能。

### 2.2 Token-Dependent SwiGLU Dynamic QAKS-R1Only (`72487ec`)
DeltaStream v1.1 (Altena, 2026-12-12, DOI: `10.5281/zenodo.25110505`) の Query-Aligned Key-Shift (QAKS) を 3D TPR 構造に合わせて再設計。

- **Role1 のみトークン依存 SwiGLU 動的回転**:
  $$[g_{t,h},\, v_{t,h}] = W_{\text{dyn},h}\, h_{1,t}, \qquad \theta_{t,h} = \frac{\pi}{2}\tanh\!\Big(\text{SiLU}(g_{t,h})\,(1 + v_{t,h})\Big)$$
  $$\tilde{r}_{1,t,h} = \frac{\cos(\theta_{t,h})\, r_{1,t,h} + \sin(\theta_{t,h})\, q_{1,t-1,h}}{\|\cos(\theta_{t,h})\, r_{1,t,h} + \sin(\theta_{t,h})\, q_{1,t-1,h}\|_2}, \qquad \tilde{r}_{1,0,h} = r_{1,0,h}$$
- **Role2 は純粋直交タグのまま保持 (`R1Only`)**:
  $$\tilde{r}_{2,t,h} = r_{2,t,h}$$
- **初期化**: $g$ 列を $0.05\,\sigma_d$、$v$ 列を $0.25\,\sigma_d$ で初期化し、初期状態で $\theta_{t,h} \approx 0^\circ$ かつ $\partial\theta/\partial g \approx \frac{\pi}{4} \approx 0.785$（Sigmoid ゼロ近傍初期化時の飽和 `0.0176` を完全解消、Backward に `atomicAdd` 不要）。

### 2.3 CUDA カーネルと勾配検証
- カーネル実装: `kernels/arch_arena.cu` (`qaks_swiglu_fwd_kernel`, `qaks_swiglu_bwd_kernel`)
- FFI / ラッパー: `src/backend/ffi.rs`, `src/backend/ops_arena.rs`
- 有限差分 gradcheck (`src/backend/arena_tests.rs`):
  - `test_qaks_swiglu_gradcheck`: PASS (`dk=2.174e-3`, `dq=1.425e-3`, `dgv=1.634e-3`)
  - `test_qaks_hybrid_gradcheck`: PASS (`dk=9.580e-4`, `dq=1.827e-3`, `dgv=1.836e-3`, `dbase=1.017e-3`)

---

## 3. ベンチマーク結果一覧

### 3.1 512 Equal-Step LM (`d=256, H=4, L=6, T=512, B=8, 400 steps`, `dqaks-lm`)

| モデル | Params | Bytes/s | Val BPB | vs BiSparse | 学習後角度統計 |
|---|---:|---:|---:|---:|---|
| BiSparse WY (k=4, O1) | 4.85M | 124,715 | 2.4386 | +0.0000 | — |
| No-QAKS ReLU^3 | 4.88M | 54,729 | 2.4365 | -0.0020 | — |
| Static QAKS-Both (16.4d) | 4.88M | 48,765 | **2.3876** | **-0.0509** | `th1=20.7°, th2=19.6°` |
| Dyn-SwiGLU QAKS-Both | 4.98M | 52,889 | 2.4089 | -0.0297 | `\|th1\|=31.0°, \|th2\|=29.4°` |
| **Dyn-SwiGLU QAKS-R1Only** | 4.93M | **53,216** | **2.3983** | **-0.0403** | `\|th1\|=32.7° (p90=87.5°, <2d=9%, >10d=70%)` |

### 3.2 512 → 32K (64x) ゼロショット長さ外挿 LM (`dqaks-lm --eval-lens 512,2048,8192,16384,32768`)

| モデル | Val BPB (T=512) | 512 (1x) | 2K (4x) | 8K (16x) | 16K (32x) | 32K (64x) | 32K vs 512 | 32K vs BiSparse |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| BiSparse WY (k=4, O1) | 2.4422 | 2.4760 | 2.5571 | 2.3149 | 2.3967 | 2.4637 | -0.0123 | +0.0000 |
| No-QAKS ReLU^3 | 2.4332 | 2.4872 | 2.5646 | 2.3245 | 2.4009 | 2.4677 | -0.0195 | +0.0040 |
| Static QAKS-Both (16.4d) | **2.3795** | **2.4118** | **2.5133** | 2.2711 | **2.3396** | **2.4127** | +0.0009 | **-0.0510** |
| Dyn-SwiGLU QAKS-Both | 2.4039 | 2.4604 | 2.5415 | 2.2886 | 2.3604 | 2.4342 | -0.0262 | -0.0295 |
| **Dyn-SwiGLU QAKS-R1Only** | 2.4008 | 2.4580 | 2.5183 | **2.2683** | 2.3582 | **2.4281** | **-0.0299** | **-0.0356** |

### 3.3 Hard-MQAR 厳密検索 (`d=128, H=4, L=6, train L=512, KV=64, Q=32, B=16, 1200 steps`, `dqaks-mqar`)

| モデル | c=256 (512 / 2K / 4K / 8K*) | Full Exact `tau=0` (512 / 8K*) | Pure TPR `off` (512 / 8K*) |
|---|---|---|---|
| No-QAKS ReLU^3 | 44.53% / 45.51% / 41.02% / 43.36% | 44.63% / 45.31% | 38.57% / 30.86% |
| Static QAKS-Both (16.4d) | 37.40% / 36.91% / 36.33% / 38.28% | — | — |
| Dyn-SwiGLU QAKS-Both | 35.45% / 35.35% / 32.42% / 33.59% | — | — |
| **Dyn-SwiGLU QAKS-R1Only** | **52.15% / 49.22% / 45.31% / 46.88%** | **53.12% / 49.22%** | **45.61% / 29.69%** |

### 3.4 Hybrid QAKS-R1Only アブレーション（静的ベース角 $b_h$ + SwiGLU 残差, `a75111b`, `hqaks-lm` / `hqaks-mqar`）

| モデル | LM 512 BPB | LM 32K BPB | Hard-MQAR c=256 (512 / 2K / 4K / 8K*) | Hard-MQAR `<2d` ゼロゲート率 |
|---|---:|---:|---|---:|
| **Dyn-SwiGLU QAKS-R1Only (ベースなし)** | 2.3969 | **2.4223** | **50.00% / 48.63% / 46.88% / 47.27%** | **23%** |
| Hybrid QAKS-R1 (b=0.0d init) | 2.3920 | 2.4298 | 44.73% / 45.90% / 46.48% / 41.41% | 11% (`base=+4.3°`) |
| Hybrid QAKS-R1 (b=16.4d init) | **2.3918** | 2.4270 | 42.48% / 42.97% / 46.09% / 42.19% | 8% (`base=+10.4°`) |

---

## 4. メカニズム的知見

1. **なぜ `R1Only`（片軸分離）が決定打か**: 3D Kronecker アドレス $r_1 \otimes r_2$ の両軸を同時に回転させると、厳密検索用の直交アンカーが失われて Hard-MQAR が崩壊する（`35.45%` / `37.40%`）。Role1 に文脈連動の動的回転を任せ、Role2 を純粋直交タグとして保護することで、LM 連想結合と厳密検索を両立できる。
2. **なぜ静的ベース角なし（ゼロ中心 SwiGLU）が最適か**: `b_h = 0` 固定の SwiGLU は負入力で自然に $\theta \approx 0^\circ$ に閉じるため、Hard-MQAR で約 `23%` の針トークンを無傷で直交保持できる。静的ベース角 $b_h$ を加えるとヘッド全体がドリフトし、針トークンを 0° に戻す相殺コストで 2°未満ゲート率が `8〜11%` へ半減する。
3. **なぜ 64 倍（32K）長さ外挿で破綻しないか**: 回転角 $\theta_{t,h}$ は位置インデックスに依存せず現在のトークン表現 $h_{1,t}$ のみから計算され、回転後の鍵ベクトルも必ず単位超球面（L2 正規化）へ射影されるため、RoPE のような未学習位相への発散が原理的に起きない。

---

## 5. 再現コマンド

```bash
cd galois

# 1. CUDA 有限差分 gradcheck
nix develop -c cargo test --features cuda test_qaks_ -- --test-threads=1 --nocapture

# 2. リリースビルド
nix develop -c cargo build --release --features cuda

# 3. 512 LM + 512〜32K (64x) ゼロショット長さ外挿
nix develop -c ./target/release/galois tpr dqaks-lm --steps 400 --eval-lens 512,2048,8192,16384,32768

# 4. Hard-MQAR (512〜8K* + 推論時弾性スイープ)
nix develop -c ./target/release/galois tpr dqaks-mqar --steps 1200

# 5. Hybrid QAKS-R1Only アブレーション (LM + 32K 外挿 / Hard-MQAR)
nix develop -c ./target/release/galois tpr hqaks-lm --steps 400 --eval-lens 512,2048,8192,16384,32768
nix develop -c ./target/release/galois tpr hqaks-mqar --steps 1200
```
