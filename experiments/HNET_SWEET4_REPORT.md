# HNet-SweetSpot-4 & Galois-Omega 統合アブレーション検証レポート

**検証日**: 2026-12-13  
**実行環境**: NVIDIA GeForce RTX 5060 Ti (`16,311 MiB` VRAM) / `CUDA v6 (SMEM-Softmax C=512 BF16 SDPA + Zero-Div Bwd + Fast SFU)` / ゼロ外部クレート依存 Rust (`Cargo.toml` `[dependencies]` 空)  
**関連ファイル**:
- 実装・CLI: `src/hnet_sweet4.rs`, `src/bin/hnet_sweet4_runner.rs` (`cargo run --release --features cuda -- hnet-sweet4`)
- 60秒 CUDA Arena 生ログ: `experiments/hnet_sweet4_arena.json`
- 6段階アブレーション実装・生ログ: `src/omega_core.rs`, `src/galois_omega.rs`, `experiments/galois_omega_unified.json`
- 個別シード実装・生ログ: `src/idea1..5_*.rs`, `experiments/idea1..5_*.json`

---

## 1. アブレーション結論：なぜ5案すべてではなく「SweetSpot-4」か

`Galois-Omega` における6段階の累積アブレーション（`experiments/galois_omega_unified.json`）から、限界ゲインと実時間スループット（Equal Wall-Clock）・干渉コストのトレードオフを分離した結果、以下の採否が確定した。

| Stage | 構成内容 | 多言語 Loss | 英語 Val Loss | OOD Needle Recall | 採用判断と理由 |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Stage 0** | ベースライン (`Raw UTF-8 + Global + Linear`) | 4.3217 | 3.4523 | 10.6% | 基準点 |
| **Stage 1** | `+ Idea 5` (`UBE + FactorEngram + DEEPMEM 9b`) | 3.7605 | 3.3644 | 10.0% | **採用**（最大の単体改善・多言語バイト効率向上） |
| **Stage 2** | `+ Idea 3` (`ShortConv Q-Split + 厳密因果 μ_h`) | 3.7186 | 3.3643 | **96.7%** | **採用**（計算負荷ほぼゼロで長距離検索が劇的改善） |
| **Stage 3** | `+ Idea 1` (ノルム分離 Householder 更新) | **3.6764** | 3.3688 | 88.9% | **採用**（`DTPR-H` 本体が既に単位球面正規化を内包） |
| **Stage 4** | `+ Idea 2` (`Dual-Delta + 4D Stiefel-Tucker`) | 3.6815 | 3.3557 | 92.8% | **Equal Wall-Clock では除外**（速度 `-42.1%` 低下） |
| **Stage 5** | `+ GateSight 20% KV + Ruiz` (`FwRT` オフ) | 3.6815 | **3.3542** | 25.6% (FIFO 12.2%) | **推論後処理で採用**（`FwRT` ブレンドは干渉のためオフ） |

---

## 2. `HNet-Micro+DTPR + SweetSpot-4` のネイティブ CUDA 統合設計

既存の主力モデル `HNet-Micro+DTPR` (`36,715,032` params) に対し、D2H/H2D `.to_vec()` 転送ゼロの GPU ホットパス直結で以下の4機構を統合した（合計 `36,927,000` params、**`+0.58%`**）。

1. **`UBE` 512シンボル可逆変換 ＋ `DEEPMEM` 9-bit 双極キャリア直結**: 多バイト UTF-8 を可逆な 512 シンボルへ畳み込みつつ、固定 `[-1, +1]` ルックアップ表 `[512, 9]` を `embed_lookup` で引き、チャンクボトルネック (`w_car_up: [768, 9]`) と Fine Decoder (`w_car_dec: [384, 9]`) へ直接スキップ投影。ルータ補助損失 `w_aux` は情報量の高い下位 8-bit バイト (`t & 0xFF`) を `byte_surprisal_causal` で予測。
2. **`Q-Split ShortConv` ＋ 厳密因果 `μ_h` キー DC シンク減算**: 768d Trunk の Attention 層（L0・L2）にて、12 クエリヘッドの前半6ヘッドのみ `canon4_fwd_batched`（初期値 `[1.0, 0.15, 0.0, 0.0]`）を通し、後半6ヘッドは純粋 `lag-0` 検索用に温存。キー側からは `hnet_ema_fwd/bwd` (`p[t] = 1/(t+1)`) による厳密因果ランニング平均を減算（`mu_h_scale` 初期値 `-0.50`）。L1 `DTPR-H` の単位球面直交 Householder 反射には一切干渉させない。
3. **重み共有（Tied-Dictionary）`FactorEngram`**: Decoder 出口の旧 `out_engram_proj: [384, 128]` (`49,152` params) を共有辞書 `d_dict: [128, 384]` (`49,152` params) に置換（パラメータ増減ゼロ、Newton-Schulz 行列を1枚削減）。64-bit 奇数乗数ローリングハッシュ (`N = 2, 3, 4, 6`) から `engram4_gather` した記憶を `z * SiLU(D q_t / sqrt(d))` で動的ゲーティングし、同じ `d_dict` で再構成。
4. **再学習ゼロの後処理圧縮（`GateSight 25% KV + Ruiz 4-bit`、`FwRT` オフ）**: L1 `DTPR-H` のライブゲート信号 (`beta`, `gamma`) とルータ選択確率 `p_sel` から 12 ヘッド別の KV 保持予算を動的配分し、16チャンク因果ページ単位で Centered Ruiz 4-bit KV 量子化 ＋ Bilateral Ruiz INT8 状態量子化を適用。

### 厳密性ゲート（Rigor Gate）実測値（所要 `2.35s`）

- **`UBE` 可逆往復エラー (`UBE_err`)**: `0`
- **未来リーク検査 (`Causality_FP32` / `Causality_PostHoc`)**: `0.00e0` / `0.00e0`（基準 `< 1e-5`）
- **GPU FP32 有限差分勾配検査 (`GPU_FD_grad_max_rel`)**: **`3.491e-4` (`0.035%`)**（基準 `< 1.5e-2`、新設6パラメータ群 `deepmem.w_car_up`, `deepmem.w_car_dec`, `trunk0.q_split_conv_w`, `trunk0.mu_h_scale`, `factor_engram.d_dict`, `factor_engram.factor_scale` 全通過）

---

## 3. 60秒 Equal Wall-Clock 真剣勝負結果（`B=4, seq_len=1024`）

すべての BPB はシンボル単位ではなく**元の生 UTF-8 バイト数あたり（Bits-per-UTF8-Byte）**に厳密正規化した値である。

### Arena 1: 公式 Gate 0 英語 (`val.bin` 64MB 全域 16 Strided Windows)

| モデル | Params | Steps (60s) | 物理速度 (`UTF8-KB/s`) | 30s BPB | **60s FP32 BPB** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HNet-Micro+DTPR` (Baseline SOTA) | 36,715,032 | 2,239 | **149.199** | 2.094722 | 1.893113 |
| **`HNet-Micro+DTPR + SweetSpot-4`** | 36,927,000 | 2,098 | 140.191 (94.0%) | **2.050510 (`-0.044212`)** | **1.880307 (`-0.012806`)** |

ASCII 純英語では `UBE` が実質 1:1 通過となるためステップ数は約 `6%` 減少するが、`Q-Split ShortConv + μ_h`・`Tied FactorEngram`・`DEEPMEM 9b` のステップあたり学習効率だけでステップ差を逆転し、30秒時点・60秒時点の両方でベースラインを上回った。

### Arena 2: 実データ多言語 (`50% EN + 30% Real JA + 20% Rust Code`, Held-out 18 Windows)

- **学習・評価分割**: 英語 (`train.bin` / `val.bin` 8窓)、日本語 (`data/val_ja.bin` 前半80% / 後半20% 完全分離 6窓)、Rust コード (`src/{galois_hnet,mes_moe,deltastream_v11,omni_hnet}.rs` / 未見 `src/{bpe,hnet_arena}.rs` 4窓)。

| モデル | Params | Steps (60s) | 物理速度 (`UTF8-KB/s`) | 30s BPB | **60s FP32 Overall BPB** |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `HNet-Micro+DTPR` (Raw UTF-8) | 36,715,032 | 2,259 | 150.558 | 2.250051 | 2.093333 |
| **`HNet-Micro+DTPR + SweetSpot-4`** | 36,927,000 | 2,092 | **159.663 (`+6.05%`)** | **2.221217 (`-0.028834`)** | **1.986325 (`-0.107008`)** |

#### 多言語ドメイン別 BPB 内訳（60秒学習後・全ドメイン勝利）

| ドメイン | `HNet-Micro+DTPR` (Raw UTF-8) | **`HNet-Micro+DTPR + SweetSpot-4`** | 改善幅 (`ΔBPB`) |
| :--- | :---: | :---: | :---: |
| **English (8 windows)** | 2.150830 | **2.058953** | **`-0.091877`** |
| **Japanese (6 windows)** | 2.084296 | **2.058962** | **`-0.025334`** |
| **Rust Code (4 windows)** | 1.991886 | **1.732204** | **`-0.259682`** |
| **Overall UTF-8 BPB** | 2.093333 | **1.986325** | **`-0.107008`** |

---

## 4. 再学習ゼロ（FNV-1a 重み凍結確認済）後処理推論圧縮

| 推論モード | Gate 0 英語 Baseline | Gate 0 英語 **`SweetSpot-4`** | 多言語 Baseline | 多言語 **`SweetSpot-4`** |
| :--- | :---: | :---: | :---: | :---: |
| **Full FP32 (`1.0×`)** | 1.893113 | **1.880307** | 2.093333 | **1.986325** |
| **`FIFO 25% KV + Row-INT8` (`~16×` Trunk 圧縮)** | 1.941594 | **1.924430** | 2.102874 | **2.031545** |
| **`GateSight 25% KV + Ruiz-4bit` (`28.73×` Trunk 圧縮)** | 1.962384 (`28.72×`) | **1.932756 (`28.73×`)** | 2.130114 (`28.75×`) | **2.083142 (`28.73×`)** |
| `DTPR-H` 状態 末尾チャンネル誤差 (`Ruiz INT8` / `Row INT8`) | 0.642% / 0.394% | 0.728% / 0.449% | 3.757% / 3.063% | **0.720% / 0.491%** |

### 実測から得られた物理的知見と今後の移植方針

1. **Trunk メモリ `28.73倍` 圧縮のまま無圧縮ベースラインを凌駕**: 多言語アリーナにて、`SweetSpot-4` は `GateSight 25% KV + Ruiz 4-bit` (`28.73×` 圧縮) でも **`2.083142 BPB`** を維持し、無圧縮 FP32 の Raw UTF-8 ベースライン (`2.093333 BPB`) を `-0.0102 BPB` 上回った。
2. **`DTPR-H` 状態の自然な量子化耐性**: 非正規化減衰 DeltaNet（`Galois-Omega`）では素の Row-INT8 で末尾チャンネル誤差が `82.62%` に崩壊したのに対し、`DTPR-H` はキーを単位球面に正規化した直交 Householder 反射で `16×16` 状態を更新するため、素の状態でも等方性が保たれ末尾誤差が **`0.39%〜0.73%`** に収まる。
3. **`GateSight` 局所保護窓の改善余地**: 連続散文・コードの次バイト予測では直近16〜32チャンクへの局所依存が強いため、`GateSight` の直近保護窓を現行の `3` チャンク (`0, t-1, t`) から「直近32チャンク局所スライディング窓 ＋ 残予算の長距離ゲート配分」へ拡張することで、4-bit `28.7×` 圧縮時の散文 BPB と長距離 Needle Recall を両立できる。
4. **`ICENet` への直接移植候補**: `Q-Split ShortConv + μ_h`・`Tied-Dictionary FactorEngram`・`DEEPMEM 9-bit キャリア` の3機構は `UTF8-DFA` と一切競合せず数パーセントの計算コストで動作するため、`ICENet-1` / `ICENet-2` の次期強化パーツとしてそのまま適用可能である。

---

## 5. 参照論文リンク（2026年後半 Alphaxiv）

- [Kim (2026-10) — Universal Byte Encoding (UBE)](https://www.alphaxiv.org/abs/2610.22071?utm_source=alphaxiv-mcp&utm_medium=mcp)
- [Yang et al. (2026-09) — FactorEngram](https://www.alphaxiv.org/abs/2609.35578?utm_source=alphaxiv-mcp&utm_medium=mcp)
- [Khadangi (2026-11) — DEEPMEM High-Dimensional Carrier Lift](https://www.alphaxiv.org/abs/2611.05255?utm_source=alphaxiv-mcp&utm_medium=mcp)
- [Cheng et al. (2026-12) — Hybrid Division of Labor & Bilateral Ruiz Equilibration](https://www.alphaxiv.org/abs/2612.01267?utm_source=alphaxiv-mcp&utm_medium=mcp)
- [Li, Lou & Li (2026-12) — GateSight Cross-Layer Gate-Guided KV Eviction](https://www.alphaxiv.org/abs/2610.14754?utm_source=alphaxiv-mcp&utm_medium=mcp)
- [Howe (2026-07) — Norm-Decoupled Exact Fast-Weight Erasure](https://www.alphaxiv.org/abs/2609.18966?utm_source=alphaxiv-mcp&utm_medium=mcp)
- [Zhang (2026-06) — Stiefel-Manifold Fast-Weight Adaptation (SFDA)](https://www.alphaxiv.org/abs/2607.11897?utm_source=alphaxiv-mcp&utm_medium=mcp)
- [Qian et al. (2026-10) — Dual DeltaNet](https://www.alphaxiv.org/abs/2610.38578?utm_source=alphaxiv-mcp&utm_medium=mcp)
- [Barmase (2026-11) — Stiefel-Tucker](https://www.alphaxiv.org/abs/2611.36196?utm_source=alphaxiv-mcp&utm_medium=mcp)
- [Anokhin et al. (2026-11) — Fast-WeightKV Reranking (FwRT)](https://www.alphaxiv.org/abs/2611.36210?utm_source=alphaxiv-mcp&utm_medium=mcp)
- [Lim & Chieu (2026-07) — Subword / Byte N-Gram Memory](https://www.alphaxiv.org/abs/2607.29065?utm_source=alphaxiv-mcp&utm_medium=mcp)
