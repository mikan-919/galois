# Project Galois — 研究・論文ロードマップ (`ROADMAP.md`)

**最終更新**: 2026-12-12  
**目標水準**: トップ会議（NeurIPS / ICLR / ICML）採択クオリティの理論・実験・再現性パッケージ構築  
**関連ドキュメント**: `FINDINGS.md`（全実験結果・設計知見の詳細）

---

## 1. 全体戦略：2本立て論文構成への分離

一連の検証から、**「状態追跡とスケーリングを担うコア再帰構造（Tri-Delta TPR）」**と、**「厳密検索と推論時メモリ弾性を担うオーバーフロー記憶（MES）」**は独立した学術的貢献であり、1本に詰め込むより2本に分離する方が査読上の主張が明快で強い。

| 論文トラック | コア技術 | 主張の核（Core Thesis） | ステータス |
| :--- | :--- | :--- | :--- |
| **Paper #1（主軸）** | **Tri-Delta TPR (`SWA256 + DTPR-H` 5:1)** | 直交回転テンソル積再帰と動的 SwiGLU QAKS により、**純粋 $O(1)$ 状態**で非可換状態追跡（$S_3$）・3スケール優位性・64×外挿・2.56×高速 Prefill を同時達成。 | **Phase 1 完了**（初回5フェーズ全実験済） |
| **Paper #2（発展）** | **Post-Hoc Elastic MES-TPR** | 学習済み DTPR-H バックボーンへ **後付け（Post-Hoc）** で `ReLU^3` + 3D Kronecker Merge + `LearnTau-10x+Div` オーバーフローバンクを接続し、再学習ゼロで推論時 $O(1) \leftrightarrow O(L)$ 弾性制御と Hard-MQAR 突破を実現。 | **プロトタイプ検証済**（後付け実験待ち） |
| **Long-Term（統合）** | **Galois-HNet × DTPR-H × MES** | トークナイザ不要のバイトレベル動的チャンキング（`Galois-HNet`）のトランク層を `DTPR-H` 化し、完全 $O(T)$・トークナイザレス・弾性長文脈基盤モデルへ統合。 | **構想・部品検証済** |

---

## 2. Paper #1（Tri-Delta TPR 単体）詳細ロードマップ

### Phase 0–1：コア検証と5フェーズ実験スイート（完了）
- [x] **Exp 0**: 303M スケール動作確認・VRAM 収容確認（11.8 GB / 16 GB）
- [x] **インフラ整備**: `forward_logits_eval`（`keep_tape: false`）実装による 303M × 32K 評価の OOM 解消
- [x] **Exp 1 & 2**: 3スケール対称比較（50.6M / 156.2M / 302.8M）+ 64× ゼロショット外挿（`L=512..32,768`）
- [x] **Exp 3 & 3b**: 合成状態追跡 4タスク × 3シード（Parity / $S_3$ 2,500 steps / 2D Mutable State / Dyck-4）
- [x] **Exp 4 & 4b**: 50.6M 8モデル構成アブレーション + 4学習率スイープ
- [x] **Exp 5**: 303M No-Grad Prefill レイテンシ・スループット計測（`T=512..32,768`）
- [x] **長時間収束ランナー作成**: `galois/experiments/tri_delta_tpr_paper/run_long_convergence.sh`

### Phase 2：査読耐性の強化（次期最優先）
トップ会議査読で必ず突かれる 4 点（GPU 競合の完全排除・学習収束の深さ・統計的有意性・標準トークナイザ検証）を潰す。

- [ ] **2.1 303M 60s 単一クリーンランの再計測（所要: 約6分）**
  - `exp1_scale300m_60s_64x` で前半のみ起きた GPU 競合を完全に排除し、全5モデルを単一無負荷ランで揃えた完全な表を確定する。
- [ ] **2.2 長時間収束実験の実行（`run_long_convergence.sh`）**
  - **フル版（約3時間55分）**: `50M` 10分/model（約52分）＋ `156M` 15分/model（約1時間18分）＋ `303M` 20分/model（約1時間45分）。
  - **短縮版オプション（約1.5〜2時間）**: まずは `300m` 単体（または 5〜10分/model 調整）で、「303M での `Dyn QAKS` の `Static` 逆転が収束後期でさらに拡大するか」を最優先確認する。
- [ ] **2.3 マルチシード統計検証（所要: 約20〜30分）**
  - 50.6M（および 156.2M）の主要3モデル（`Baseline`, `SWA-Only`, `DTPR-H Static/Dyn`）を 3シード（`42, 43, 44`）で実行し、平均 ± 標準偏差を論文表に追加する。
- [ ] **2.4 標準 BPE コーパス検証 & 下流評価（任意・強力な加点要素）**
  - 現在は UTF-8 バイト列（`train.bin` / `val.bin`）での検証。FineWeb-Edu 等の標準 BPE シャードを準備し、300M クラスでの PPL 比較および標準ゼロショット（LAMBADA / HellaSwag / ARC / RULER）を 1 セット追加できれば、査読の「バイト列専用では？」という懸念を完全に封じられる。

### Phase 3：理論整理・図表生成・論文執筆
- [ ] **3.1 理論セクションの厳密化**
  - Tri-Delta 状態遷移における直交回転（Householder / Givens 型）と $S_3$ 非可換群の表現可能性の証明スケッチ。
  - 対角ゲーティング型線形 RNN（Mamba / GDN / DS-GDN）が固定層数で非可換群を追跡できない理論的限界との対比。
  - `Dyn-SwiGLU QAKS-R1Only` の役割分離（Role1 = 動的回転・文脈結合、Role2 = 直交タグ保持）の幾何学的定式化。
- [ ] **3.2 論文用ベクター図表（PDF / SVG）の自動生成スクリプト化**
  - Figure 1: アーキテクチャ概要図（5:1 `SWA256 + DTPR-H` & `Dyn-SwiGLU QAKS-R1Only`）
  - Figure 2: 3スケールスケーリング則（50M → 156M → 303M の ΔBPB 拡大と Static/Dyn 交差）
  - Figure 3: 64× ゼロショット長さ外挿曲線（`512 → 32K`）＋ 303M Prefill スループット曲線
  - Figure 4: 303M 層別 QAKS 回転角分布（`L2: 40.7° → L20: 19.0°`）と $S_3$ グロッキング学習曲線
- [ ] **3.3 LaTeX 原稿執筆 & 再現性パッケージ整理**
  - NeurIPS / ICLR スタイルでのドラフト作成。
  - すべての実験ログ・JSON・実行コマンドを 1 コマンドで再現できる `reproduce.sh` と README を整備。

---

## 3. Paper #2（後付け Elastic MES-TPR）ロードマップ

Paper #1 のバックボーンが確定し次第、以下の順序で「後付け MES」の実用性と学術価値を実証する。

- [ ] **Phase A：後付け（Post-Hoc）MES アダプテーション検証**
  - 収束済み 50M / 303M `SWA + DTPR-H` チェックポイントを用意。
  - バックボーン重みを凍結（または 0.1× 低 LR）し、MES オーバーフローバンク（`ReLU^3` + 3D Kronecker Merge + `LearnTau-10x+Div`）のみを総学習計算量の 5〜10% で追加学習。
  - **成功基準**: LM Val BPB を悪化させず（±0.005 以内）、Hard-MQAR / NIAH の厳密検索精度を大幅に引き上げること。
- [ ] **Phase B：推論時 $O(1) \leftrightarrow O(L)$ パレートフロンティア計測**
  - 同一チェックポイントで `tau` / `cap` をスイープし、「VRAM・Prefill/Decode レイテンシ」vs「厳密検索精度（NIAH / RULER 32K〜128K）」の連続トレードオフ曲線を取得。
- [ ] **Phase C：ヘッド分化の解釈性分析**
  - `LearnTau-10x+Div` により自然分化する 4 アーキタイプ（Exact-Mem / Aggressive-Compress / Strict-Needle / Balanced）が、実際の自然言語長文（コード・小説・技術文書）でどのトークンをバンクへ退避しているかを可視化。

---

## 4. 長期ビジョン・並行トラック：Galois-HNet-UNet × DTPR-H × Post-Hoc MES

現行 Gate 0 全体 SOTA である **`HNet-UNet (384→768 3L)`（`37.86M | 143.2 KB/s | BPB@60s = 1.7111`）** を起点に、トークナイザレス階層モデルと `DTPR-H` / `MES` を統合する。

- [ ] **4.1 1段 U-Net スイートスポット＆長時間ホライゾン検証**
  - `d_local >= 384` と 256 倍数 `d_trunk` を維持した **`384→1024 2L`（~40.5M）** および **`384→768 4L`（~43.8M）** の 60s Arena 検証。
  - **180s / 600s** 延長で `384→768 3L` が `GaloisHNet-v9 (7L)`・`BPE-SWA+MES-KV` に対するリードを維持できるか確認。
- [ ] **4.2 HNet-UNet × `DTPR-H` / `MES-KV` 統合＆2段 U-Net 長文脈評価**
  - `HNet-UNet` の `d_trunk = 768` トランク層へ `SWA + DTPR-H (Dyn-SwiGLU QAKS-R1Only)` / `MES-KV` を接続し、完全 $O(T)$・トークナイザレス・64× 外挿モデルへ統合。
  - 実装済み 2 段 U-Net（`HNet-UNet2`, `384→512→768`）を **`T = 8,192–32,768`** で再評価し、1 段 U-Net を逆転する系列長クロスオーバーを特定。
- [ ] **4.3 Delta-Rule 上書き型 MES-KV（HOLA / Universal Attention 融合）**
  - `MES-KV` に残差ゲート書き込み（HOLA 型）とキー直交化上書き（Universal Attention 型）を導入し、単純 Eviction から「状態更新可能な疎厳密メモリ」へ進化。
- [ ] **4.4 125M–350M バイトレベル U-Net スケールアップ**
  - 確立法則（`d_local >= 512`, `d_trunk = 1024/1280` [256 倍数], `6L–8L`）に基づき、EN+JA+Code 長時間学習で BPE ベースラインと比較。
- [x] **4.5 `Galois-OmniHNet` マルチモーダル基盤プロトタイプ＆ゼロ依存 CLI 実装（完了 — `src/omni_hnet.rs`）**
  - 8状態 UTF-8 遷移マスク DFA + 独立 EOS（`EOS=256`, `272`-way TC アライメント出力ヘッド）の実装・全 1,112,064 Unicode スカラ検証。
  - テキスト（`LocalBlock + Surprisal-LIF`）と 192B メディアパッチ（画像・映像 $8\times 8\times 3$ RGB、音声 16kHz PCM16 + 二次 Parseval エネルギー経路）を単一 `SWA + DTPR-H (Dyn-SwiGLU QAKS-R1Only)` トランクへインターリーブ注入する `GaloisOmniHNetTrainer` および `galois omni-hnet <verify|pack|train|ask|demo>` を実装。
  - 4モダリティ合成 `Omni2Text` 3シード（`7, 17, 42`）全タスク満点（`64/64`×4, Mixed `256/256`）および OOD 16フレーム映像状態追跡での `DTPR-H` 優位（**`100.00%`** vs `SWA-Only 25.78%`）を実証。
- [ ] **4.6 `Galois-OmniHNet` 実データ・マルチモーダル学習（`HNet-UNet 384→768` スケール + `Post-Hoc MES` 接続）**
  - `GALOMNI1` シャード（`.omni.bin`）を用いて実画像キャプション・音声書き起こし・長尺映像 QA データセットへスケールし、`Post-Hoc MES-TPR` バンク接続による長尺マルチモーダル Needle 検索（フレーム・発話時刻の厳密検索）を検証。

---

## 5. 保存済み実験アーティファクト一覧（`galois/experiments/tri_delta_tpr_paper/`）

| ファイル | 内容 |
| :--- | :--- |
| `SUMMARY.md` | 完了済み実験の簡易インデックス |
| `exp0_scale300m_60s.json` | 303M 初期4モデル非競合検証（`L=512..4,096`） |
| `exp1_scale300m_60s_64x.json` + `logs/exp1_scale300m_60s_64x.log` | 303M 5モデル Equal Wall-Clock + 64× 外挿（`L=512..32,768`） |
| `logs/exp1_scale150m_60s.log` | 156M 5モデル Equal Wall-Clock + 64× 外挿 |
| `logs/exp3_synth_seed{42,43,44}.log` | 4合成タスク × 5モデル × 3シード |
| `logs/exp3b_s3_2500_seed{42,43,44}.log` | $S_3$ 非可換群合成（2,500 steps × 3シード） |
| `logs/exp4_ablation_50m_seed42.log` | 50.6M 8モデル構成アブレーション |
| `exp4b_lr_sweep_50m.json` + `logs/exp4b_lr_sweep_50m_lr*.log` | 50.6M 500-step 4学習率スイープ |
| `exp5_profile_300m.json` + `logs/exp5_profile_300m.log` | 303M No-Grad Prefill レイテンシ・スループット（`512..32K`） |
| `run_long_convergence.sh` | 3スケール長時間収束ランナー（`50m` / `150m` / `300m` / `all`） |
