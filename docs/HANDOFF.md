# Project Galois — 技術仕様・ベンチマーク・実装引き継ぎ書

**Project Galois（ガロア）** は、**厳密因果・完全可逆な Lifting Scheme（リフティング変換）** を用いて系列を無損失に多尺度分解（$L \to L/2 \to L/4 \to L/8 \dots$）し、上位スケールで長距離推論、下位スケールで局所表層保持を担う自己回帰言語モデルアーキテクチャです。

ガロア理論における「体の拡大塔と可逆対称性」になぞらえ、Project Llull・Project Leibniz に続く第 3 の独自系統として設計されました。カスタムカーネル 0 行の純粋 PyTorch 実装でありながら、**生バイト・BPE の両学習および 16K 長文 KV-Cache 推論のすべてで `Llama++` を大幅に上回る結果**を実機 GPU（CUDA / `bf16`）で実証済みです。

---

## 1. 先行研究との差別化（2026年12月時点）

| 先行研究 | 概要 | Project Galois との決定的違い |
| :--- | :--- | :--- |
| [WaveletGPT](https://arxiv.org/html/2409.12924v3) | 中間層埋め込みに因果ウェーブレットの近似係数（低周波）を混ぜる | 高周波・低周波の可逆分解や短縮系列 $L/2^m$ 上での計算・逆リフティング再構成を行わない |
| [NRGPT](https://huggingface.co/bsaha205/NRGPT-H-FF2W-128M-OWT/commit/2ba60c75b713b6b739764229ede1ae54b4069c0a) (ICLR 2025) | Renormalization Group に着想を得た Energy-based 再帰 Attention | 多尺度への系列長圧縮ではなく、単一解像度でのエネルギー最小化反復 |
| [WaveLLM](https://arxiv.org/html/2610.22232v2) (Oct 2026) | JPEG2000 5/3 可逆ウェーブレット領域での画像無損失圧縮 | 画像の空間サブバンド符号化向けであり、自己回帰テキスト LM アーキテクチャではない |
| [Wavelet Policy](https://openaccess.thecvf.com/content/ICCV2025/papers/Huang_Wavelet_Policy_Lifting_Scheme_for_Policy_Learning_in_Long-Horizon_Tasks_ICCV_2025_paper.pdf) (ICCV 2025) | ロボティクス長期制御ポリシーへの Lifting Scheme 導入 | 行動系列の予測ポリシー向けであり、厳密因果な 1 ステップ KV-Cache 自己回帰 LM ではない |
| 階層型 LM (H-Net 等) | 境界予測やプーリングによる圧縮・展開 | 圧縮ボトルネックにより表層（綴り・細部）が劣化しやすく、BPE では標準 Transformer に劣後しやすい |

**Project Galois の新規性**:
1. 任意の非線形ニューラルネット $(P, U)$ による**完全可逆・無損失の Forward / Inverse Lifting** を自己回帰 LM の各階層に組み込み、表層ディテール $d_k$ を一切捨てずに上位層へ意味 $c_k$ を送る。
2. **奇数位置の厳密逆リフティング＋偶数位置の 1 ステップ右シフト注入（$\Delta c_{k-1}$）** により、未来リーク `0.0e+00` の厳密因果律と、並列 Prefill / 逐次 KV-Cache Decode の完全等価性を両立。
3. **入口・出口の Sliding Window Attention（`FlexSWA(256)`）と 3 段 Lifting（`L/8`）の組み合わせ（`galois_d3_swa`）** により、2 倍長文外挿（`1024 → 2048`）を全層で「数学的な完全内挿」へ変換し、外挿で逆に BPB が改善する特性を実現。

---

## 2. 数学的定式化

### 2.1 順・逆リフティング（無損失全単射）

入力系列 $x = (x_0, x_1, \dots, x_{L-1}) \in \mathbb{R}^{L \times D}$ に局所因果畳み込み（$k=5$）を適用したのち、偶数位置 $x_e[k] = x_{2k}$ と奇数位置 $x_o[k] = x_{2k+1}$ のペア（$k = 0, \dots, \lfloor L/2 \rfloor - 1$）に分割します。

**Forward Lifting（順変換）**:
$$d_k = x_{2k+1} - P(x_{2k}), \qquad c_k = x_{2k} + U(d_k)$$

- $d_k \in \mathbb{R}^D$: 高周波ディテール（偶数位置から奇数位置を予測した残差＝表層の細部）
- $c_k \in \mathbb{R}^D$: 低周波コース表現（2 トークン分の意味を 1 本に集約）
- $P, U$: 任意の非線形ネットワーク（本実装では $\text{RMSNorm} \to \text{Linear}(D, D/4) \to \text{SiLU} \to \text{Linear}(D/4, D)$）

**Inverse Lifting（逆変換）**:
$$x_{2k} = c_k - U(d_k), \qquad x_{2k+1} = d_k + P(x_{2k})$$

$P, U$ がいかなる非線形関数であっても、逆変換は数値丸め誤差（FP32 で $\sim 2 \times 10^{-7}$）の範囲で厳密な恒等写像となるため、**圧縮による情報損失が原理的にゼロ**です。

### 2.2 厳密因果律と多段再帰

上位スケール（長さ $\lfloor L/2 \rfloor$）の因果ブロック群（および再帰的な下位ステージ）を通して更新後のコース表現 $h^{\text{coarse}}_k$ を得て、スケーリングされた更新量を定義します：

$$\Delta c_k = s_{\text{coarse}} \odot \left(h^{\text{coarse}}_k - c_k\right), \qquad \hat{c}_k = c_k + \Delta c_k$$

ここで $c_k$ と $d_k$ は時刻 $0 \dots 2k+1$ のみに依存し、上位ブロックも因果マスクを持つため、$\hat{c}_k$ および $\Delta c_k$ の依存範囲は厳密に $0 \dots 2k+1$ です。これを元の長さ $L$ へ戻す際、偶奇で非対称な復元を行います：

- **奇数位置 $2k+1$**（時刻 $0 \dots 2k+1$ まで参照可能）：$\hat{c}_k$ と $d_k$ から厳密な逆リフティングを実行
  $$\hat{x}_{2k}^{\text{tmp}} = \hat{c}_k - U(d_k), \qquad y_{2k+1} = d_k + P(\hat{x}_{2k}^{\text{tmp}}) + b_{\text{odd}}$$
- **偶数位置 $2k$**（時刻 $0 \dots 2k$ までしか参照不可）：1 ステップ右シフトした直前ペアの更新量 $\Delta c_{k-1}$（依存 $0 \dots 2k-1$、$k=0$ は $0$）のみを注入
  $$y_{2k} = x_{2k} + g_{\text{even}} \odot \Delta c_{k-1} + b_{\text{even}}$$

$L$ が奇数の場合、末尾の余剰トークン $x_{L-1}$ は偶数位置（インデックス $2 \lfloor L/2 \rfloor$）として直前ペアの $\Delta c_{\lfloor L/2 \rfloor - 1}$ を受け取ります。

**更新ラグ（Phase Lag）の性質**:
$m$ 段の再帰 Lifting（最上位スケール $L / 2^m$）を積んだ場合、最上位スケールの更新が最新トークンに届くまでの最大遅延は $2^m - 1$ トークンです（$L/2$: 1、$L/4$: 3、$L/8$: 7、$L/16$: 15）。直近の局所整合性は Fine 層（$L$）と $L/2$ 層が担い、上位層が文・段落レベルの長期文脈を担う分業構造となります。

### 2.3 2 倍長文外挿が「完全内挿」になる原理（`galois_d3_swa`）

本命構成 `galois_d3_swa`（12 層相当）の配置は以下の通りです：

$$\text{Entry: } 1 \times \text{SWA}(256) \;\longrightarrow\; [2 \times @L/2,\; 2 \times @L/4,\; 6 \times @L/8] \;\longrightarrow\; \text{Exit: } 1 \times \text{SWA}(256)$$

学習長 $L_{\text{train}} = 1024$ に対し、2 倍の $L_{\text{eval}} = 2048$ を入力したときの各層の実効コンテキスト長を確認すると：
- Entry / Exit（2 層）: $\min(2048, 256) = 256 \le 1024$
- Coarse-1（2 層）: $2048 / 2 = 1024 \le 1024$
- Coarse-2（2 層）: $2048 / 4 = 512 \le 1024$
- Coarse-3（6 層）: $2048 / 8 = 256 \le 1024$

**全 12 層のうち 1 層も学習時の最大相対距離（1024）を超えない**ため、RoPE の外挿劣化が一切発生せず、長い文脈の恩恵だけを純粋に受けて BPB が改善します（実測：`0.7844 → 0.7721`）。

### 2.4 KV-Cache 容量と Decode 平均読み出し帯域

12 層モデル・コンテキスト長 $L = 16{,}384$ における 1 トークンあたりの理論比較：

- **KV キャッシュ総容量**:
  - `Llama++` (12 層フル): $12.0\,L$
  - `galois_d3` (`L/8` フル入口出口): $(2 + 2/2 + 2/4 + 6/8)\,L = 4.25\,L$（**-64.6%**）
  - **`galois_d3_swa`**: $2 \cdot 256 + (2/2 + 2/4 + 6/8)\,L = 512 + 2.25\,L$（16K で **-81.0%**）
- **Decode 1 トークンあたりの平均 KV 読み出し帯域**（上位層は $2^m$ ステップに 1 回しか起動しない）：
  - `Llama++`: $12.0\,L$
  - **`galois_d3_swa`**: $2 \cdot 256 + 2 \cdot \frac{1}{2} \cdot \frac{L}{2} + 2 \cdot \frac{1}{4} \cdot \frac{L}{4} + 6 \cdot \frac{1}{8} \cdot \frac{L}{8} = 512 + 0.71875\,L$（16K で **約 16.0 倍削減**）

### 2.5 拡張：Galois × Leibniz（Gated DeltaNet チャンク並列 WY 表現）

`L/2, L/4`（全層）と `L/8`（交互 3 層）を Gated DeltaNet に置換すると、状態 $S_t \in \mathbb{R}^{d_h \times d_h}$ が $O(1)$ 定数サイズとなり、16K 時の KV + State は **`10.45 MB`（Llama++ 比 `-96.4%`）** まで縮小します。

再帰更新式（行ベクトル $q_t, k_t, v_t \in \mathbb{R}^{1 \times d_h}$, $\alpha_t \in [0.05, 0.999]$, $\beta_t \in (0, 0.95)$）：
$$S_t = \alpha_t S_{t-1} + \beta_t k_t^\top \left(v_t - \alpha_t k_t S_{t-1}\right), \qquad o_t = q_t S_t$$

チャンクサイズ $C=16$ での並列 WY 表現では、厳密下三角行列 $M_{i,j} = \beta_i \exp(g_i - g_j)(k_i k_j^\top)$（$i > j$, $g_i = \sum_{s=0}^i \log \alpha_s$）に対し、cuBLAS TRSM を一切使わず **純 `matmul` 4 回の厳密 Neumann 逆行列** で逆行列を構成できます（$M^{16} = 0$）：
$$T = (I + M)^{-1} = (I - M)(I + M^2)(I + M^4)(I + M^8)$$

---

## 3. 確定ベンチマーク結果まとめ

すべての実験で厳密因果律テスト（`L=65`, Leak `0.0e+00`）および IEEE-FP32 での Prefill+Decode 等価性テスト（`Prefill(275) + Decode(25) == Full(300)`, 誤差 `1.8e-06〜1.8e-05`）を通過しています。

### 3.1 8 層 初期 Wall-Clock 対決（TinyStories, `seq=1024`, 3.0 分/モデル）

| 条件 | モデル | Params | Train KB/s | Peak VRAM | Val@1024 BPB | Val@2048 BPB | Prefill@2048 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 生バイト (eager) | `llama` | 13.67M | 91.6 | 3.64 GB | 1.0948 | 1.1181 | 6.72 ms |
| 生バイト (eager) | **`galois (L/4)`** | 13.98M | **177.9 (1.94x)** | **2.28 GB (-37.4%)** | **0.9666 (-0.1282)** | **0.9901 (-0.1280)** | 20.62 ms |
| BPE (`--compile`) | `llama` | 32.87M | 417.7 | 8.56 GB | 0.7459 | 0.7593 | 7.29 ms |
| BPE (`--compile`) | **`galois (L/4)`** | 33.18M | **467.2 (+11.9%)** | **7.77 GB (-9.2%)** | **0.7280 (-0.0179)** | **0.7345 (-0.0248)** | **5.25 ms (1.39x)** |

### 3.2 12 層 40M アブレーション（BPE, `seq=1024`, 2.0 分/モデル, `FlexSWA=True`, 16K 推論 `Batch=1, Decode=64`）

| モデル | Params | Steps | Train KB/s | VRAM | Val@1024 BPB | Val@2048 BPB | 16K KV+State | 16K Prefill | 16K Decode |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `llama` (12L) | 39.66M | 628 | 329.7 | 9.62 GB | 1.0296 | 1.0354 | 289.12 MB | 163.17 ms | 99.3 tok/s |
| `galois_d2` (`L/4`) | 39.96M | 845 | 444.7 | 8.11 GB | 0.8151 | 0.8206 | 120.48 MB (-58.3%) | 51.67 ms | 160.0 tok/s |
| `galois_d3` (`L/8`) | 40.11M | 838 | 440.1 | 7.97 GB | 0.8004 | 0.8165 | 102.41 MB (-64.6%) | 48.13 ms (3.39x) | **226.3 tok/s (2.28x)** |
| **`galois_d3_swa`** | **40.11M** | **855** | **449.0** | **7.99 GB** | **0.7844** | **0.7721** | **54.97 MB (-81.0%)** | **47.24 ms (3.45x)** | 189.6 tok/s (1.91x) |
| `galois_d4` (`L/16`) | 40.27M | 875 | 459.9 | 7.93 GB | 0.8238 | 0.8205 | 96.39 MB (-66.7%) | 47.16 ms (3.46x) | 203.9 tok/s (2.05x) |
| `galois_leibniz` (eager) | 50.22M | 350 | 184.1 | 8.56 GB | 1.0072 | 1.0197 | **10.45 MB (-96.4%)** | 381.88 ms | 179.2 tok/s (1.80x) |

### 3.3 見切り済みアプローチの記録（重複試行の防止）
- **`CurvedCausalSheaf`（非減衰 `cumsum` ホロノミー平行移動）**: `d_theta` の勾配が `cumsum` を通じて $O(L)$ ステップ分蓄積するため、AdamW 下で数ステップ以内に位相カオスへ崩壊することを確認し見切り済み。

---

## 4. 推奨リポジトリ構成

```text
project-galois/
├── pyproject.toml
├── README.md
├── docs/
│   └── HANDOFF.md              # 本ドキュメント
├── galois/
│   ├── __init__.py
│   ├── config.py               # GaloisConfig
│   ├── cache.py                # StaticKVCache, LiftingStageCache
│   ├── layers.py               # RMSNorm, RoPE, SwiGLU, FlexSWA, LlamaBlock
│   ├── lifting.py              # CausalLiftingStage (Prefill + Step Decode)
│   └── model.py                # GaloisLM (v1.0 本命: galois_d3_swa)
├── benchmarks/
│   ├── train_wallclock.py      # 固定 Wall-Clock 学習・BPB 外挿評価
│   └── infer_long_context.py   # 1K-16K KV-Cache Prefill / Decode ベンチ
└── tests/
    └── test_equivalence.py     # 厳密因果律・可逆性・クロスウィンドウ等価性テスト
```

---

## 5. コア実装コード（`galois/model.py` 完成版）

以下はそのまま単体モジュールとしてインポート可能で、**本命構成 `galois_d3_swa`（任意段数・任意幅へスケール可能）の学習・Prefill・ステップ単位 KV-Cache Decode・厳密検証テスト**をすべて含む完全コードです。

```python
"""
galois/model.py — Project Galois v1.0 Core Architecture
Strictly Causal, Lossless Invertible Multi-Scale Lifting Language Model.
Default configuration: galois_d3_swa (1@FlexSWA(256) + [2@L/2, 2@L/4, 6@L/8] + 1@FlexSWA(256)).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from torch.nn.attention.flex_attention import create_block_mask, flex_attention

    HAS_FLEX_ATTENTION = True
except Exception:
    HAS_FLEX_ATTENTION = False
    create_block_mask = None  # type: ignore[assignment]
    flex_attention = None  # type: ignore[assignment]


# =============================================================================
# Configuration
# =============================================================================


@dataclass
class GaloisConfig:
    vocab_size: int = 50257
    dim: int = 384
    n_heads: int = 6
    # Blocks per coarse scale: [L/2, L/4, L/8] -> default [2, 2, 6] + 2 fine layers = 12 blocks
    coarse_layers: List[int] = field(default_factory=lambda: [2, 2, 6])
    mlp_ratio: float = 2.5
    swa_window: Optional[int] = 256  # None for full attention on entry/exit
    use_flex_swa: bool = True
    max_seq_len: int = 32768
    rope_base: float = 10000.0


# =============================================================================
# KV Caches (Full & Fixed Sliding-Window Ring + Recursive Lifting State)
# =============================================================================


class StaticKVCache:
    def __init__(
        self,
        batch_size: int,
        n_heads: int,
        max_len: int,
        head_dim: int,
        device: torch.device,
        dtype: torch.dtype,
        window_size: Optional[int] = None,
    ):
        self.window_size = window_size
        buf_len = min(max_len, window_size) if window_size is not None else max_len
        self.k = torch.empty((batch_size, n_heads, buf_len, head_dim), device=device, dtype=dtype)
        self.v = torch.empty((batch_size, n_heads, buf_len, head_dim), device=device, dtype=dtype)
        self.buf_len = buf_len
        self.total_pos = 0
        self.valid_len = 0

    def update(self, k_new: torch.Tensor, v_new: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        L = k_new.shape[2]
        if self.window_size is None:
            end = self.total_pos + L
            self.k[:, :, self.total_pos : end, :] = k_new
            self.v[:, :, self.total_pos : end, :] = v_new
            self.total_pos = end
            self.valid_len = end
            return self.k[:, :, :end, :], self.v[:, :, :end, :]

        W = self.buf_len
        if L >= W:
            self.k.copy_(k_new[:, :, -W:, :])
            self.v.copy_(v_new[:, :, -W:, :])
            self.valid_len = W
        elif self.valid_len + L <= W:
            s = self.valid_len
            self.k[:, :, s : s + L, :] = k_new
            self.v[:, :, s : s + L, :] = v_new
            self.valid_len = s + L
        else:
            keep = W - L
            if keep > 0:
                self.k[:, :, :keep, :] = self.k[:, :, self.valid_len - keep : self.valid_len, :].clone()
                self.v[:, :, :keep, :] = self.v[:, :, self.valid_len - keep : self.valid_len, :].clone()
            self.k[:, :, keep:W, :] = k_new
            self.v[:, :, keep:W, :] = v_new
            self.valid_len = W

        self.total_pos += L
        return self.k[:, :, : self.valid_len, :], self.v[:, :, : self.valid_len, :]

    def active_bytes(self) -> int:
        return 2 * self.k.shape[0] * self.k.shape[1] * self.valid_len * self.k.shape[3] * self.k.element_size()


@dataclass
class LiftingStageCache:
    conv_buf: torch.Tensor
    pending_even: torch.Tensor
    last_delta_c: torch.Tensor
    coarse_kv_caches: List[StaticKVCache]
    sub_cache: Optional["LiftingStageCache"] = None
    step: int = 0

    def active_bytes(self) -> int:
        total = (
            self.conv_buf.numel() * self.conv_buf.element_size()
            + self.pending_even.numel() * self.pending_even.element_size()
            + self.last_delta_c.numel() * self.last_delta_c.element_size()
        )
        for kv in self.coarse_kv_caches:
            total += kv.active_bytes()
        if self.sub_cache is not None:
            total += self.sub_cache.active_bytes()
        return total


# =============================================================================
# Core Layers & FlexAttention SWA Helper
# =============================================================================


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * x.pow(2).mean(dim=-1, keepdim=True).add(self.eps).rsqrt() * self.weight


class RotaryEmbedding(nn.Module):
    def __init__(self, head_dim: int, max_seq_len: int = 32768, base: float = 10000.0):
        super().__init__()
        assert head_dim % 2 == 0
        inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        t = torch.arange(max_seq_len, dtype=torch.float32)
        freqs = torch.outer(t, inv_freq)
        self.register_buffer("cos_table", freqs.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_table", freqs.sin()[None, None, :, :], persistent=False)

    def get(self, offset: int, seq_len: int, dtype: torch.dtype) -> Tuple[torch.Tensor, torch.Tensor]:
        return (
            self.cos_table[:, :, offset : offset + seq_len, :].to(dtype),
            self.sin_table[:, :, offset : offset + seq_len, :].to(dtype),
        )


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


class SwiGLU(nn.Module):
    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w12 = nn.Linear(dim, hidden_dim * 2, bias=False)
        self.w3 = nn.Linear(hidden_dim, dim, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a, b = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(a) * b)


_FLEX_MASK_CACHE: Dict[Tuple[int, int, str], object] = {}


def _get_flex_swa_block_mask(seq_len: int, window_size: int, device: torch.device):
    key = (seq_len, window_size, str(device))
    bm = _FLEX_MASK_CACHE.get(key)
    if bm is None:
        def swa_mod(b, h, q_idx, kv_idx):
            return (q_idx >= kv_idx) & ((q_idx - kv_idx) < window_size)

        bm = create_block_mask(swa_mod, B=None, H=None, Q_LEN=seq_len, KV_LEN=seq_len, device=device)
        _FLEX_MASK_CACHE[key] = bm
    return bm


if hasattr(torch, "compiler") and hasattr(torch.compiler, "disable"):
    _get_flex_swa_block_mask = torch.compiler.disable(_get_flex_swa_block_mask)


class CausalSelfAttention(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        max_seq_len: int = 32768,
        rope_base: float = 10000.0,
        window_size: Optional[int] = None,
        use_flex_swa: bool = False,
    ):
        super().__init__()
        assert dim % n_heads == 0
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.window_size = window_size
        self.use_flex_swa = use_flex_swa
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.out_proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)
        self.rope = RotaryEmbedding(self.head_dim, max_seq_len=max_seq_len, base=rope_base)

    def _chunked_swa_prefill(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, W: int) -> torch.Tensor:
        L = q.shape[2]
        if L <= W:
            return F.scaled_dot_product_attention(q, k, v, is_causal=True)
        outs = [F.scaled_dot_product_attention(q[:, :, :W, :], k[:, :, :W, :], v[:, :, :W, :], is_causal=True)]
        for start in range(W, L, W):
            end = min(start + W, L)
            q_c = q[:, :, start:end, :]
            k_start = start - (W - 1)
            k_c, v_c = k[:, :, k_start:end, :], v[:, :, k_start:end, :]
            q_pos = torch.arange(start, end, device=q.device)[:, None]
            k_pos = torch.arange(k_start, end, device=q.device)[None, :]
            diff = q_pos - k_pos
            mask = (diff >= 0) & (diff < W)
            outs.append(F.scaled_dot_product_attention(q_c, k_c, v_c, attn_mask=mask))
        return torch.cat(outs, dim=2)

    def forward(self, x: torch.Tensor, kv_cache: Optional[StaticKVCache] = None) -> torch.Tensor:
        B, L, D = x.shape
        q, k, v = self.qkv(x).chunk(3, dim=-1)
        q = self.q_norm(q.view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        k = self.k_norm(k.view(B, L, self.n_heads, self.head_dim).transpose(1, 2))
        v = v.view(B, L, self.n_heads, self.head_dim).transpose(1, 2)

        offset = kv_cache.total_pos if kv_cache is not None else 0
        cos, sin = self.rope.get(offset, L, x.dtype)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)

        if kv_cache is not None:
            k_all, v_all = kv_cache.update(k, v)
            if L == 1:
                y = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=False)
            elif self.window_size is not None and L > self.window_size:
                y = self._chunked_swa_prefill(q, k, v, self.window_size)
            else:
                y = F.scaled_dot_product_attention(q, k_all, v_all, is_causal=True)
        else:
            if self.window_size is not None and L > self.window_size:
                if self.use_flex_swa and HAS_FLEX_ATTENTION and x.is_cuda and x.dtype == torch.bfloat16:
                    bm = _get_flex_swa_block_mask(L, self.window_size, x.device)
                    y = flex_attention(q, k, v, block_mask=bm)
                else:
                    y = self._chunked_swa_prefill(q, k, v, self.window_size)
            else:
                y = F.scaled_dot_product_attention(q, k, v, is_causal=True)

        return self.out_proj(y.transpose(1, 2).contiguous().view(B, L, D))


class GaloisBlock(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        mlp_ratio: float = 2.5,
        max_seq_len: int = 32768,
        rope_base: float = 10000.0,
        window_size: Optional[int] = None,
        use_flex_swa: bool = False,
    ):
        super().__init__()
        hidden = max(64, int(dim * mlp_ratio) // 64 * 64)
        self.window_size = window_size
        self.norm1 = RMSNorm(dim)
        self.attn = CausalSelfAttention(
            dim, n_heads, max_seq_len=max_seq_len, rope_base=rope_base, window_size=window_size, use_flex_swa=use_flex_swa
        )
        self.norm2 = RMSNorm(dim)
        self.mlp = SwiGLU(dim, hidden)

    def forward(self, x: torch.Tensor, kv_cache: Optional[StaticKVCache] = None) -> torch.Tensor:
        x = x + self.attn(self.norm1(x), kv_cache=kv_cache)
        x = x + self.mlp(self.norm2(x))
        return x


# =============================================================================
# Recursive Strictly-Causal Lossless Lifting Stage
# =============================================================================


class CausalLiftingStage(nn.Module):
    def __init__(
        self,
        dim: int,
        n_heads: int,
        coarse_layers_per_level: List[int],
        mlp_ratio: float = 2.5,
        max_seq_len: int = 32768,
        rope_base: float = 10000.0,
    ):
        super().__init__()
        self.dim = dim
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        bottleneck = max(dim // 4, 64)

        self.predict_net = nn.Sequential(
            RMSNorm(dim), nn.Linear(dim, bottleneck, bias=False), nn.SiLU(), nn.Linear(bottleneck, dim, bias=False)
        )
        self.update_net = nn.Sequential(
            RMSNorm(dim), nn.Linear(dim, bottleneck, bias=False), nn.SiLU(), nn.Linear(bottleneck, dim, bias=False)
        )
        self.local_conv = nn.Conv1d(dim, dim, kernel_size=5, groups=dim, bias=False)
        self.local_scale = nn.Parameter(torch.full((1, 1, dim), 0.1))
        self.even_bias = nn.Parameter(torch.zeros(1, 1, dim))
        self.odd_bias = nn.Parameter(torch.zeros(1, 1, dim))

        coarse_max = max(64, (max_seq_len + 1) // 2 + 8)
        self.coarse_blocks = nn.ModuleList(
            [GaloisBlock(dim, n_heads, mlp_ratio=mlp_ratio, max_seq_len=coarse_max, rope_base=rope_base) for _ in range(coarse_layers_per_level[0])]
        )
        self.sub_stage: Optional[CausalLiftingStage] = (
            CausalLiftingStage(dim, n_heads, coarse_layers_per_level[1:], mlp_ratio=mlp_ratio, max_seq_len=coarse_max, rope_base=rope_base)
            if len(coarse_layers_per_level) > 1
            else None
        )
        self.coarse_scale = nn.Parameter(torch.full((1, 1, dim), 0.25))
        self.even_gate = nn.Parameter(torch.full((1, 1, dim), 0.25))

    def alloc_cache(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype) -> LiftingStageCache:
        coarse_max = (max_len + 1) // 2 + 4
        kv_caches = [StaticKVCache(batch_size, self.n_heads, coarse_max, self.head_dim, device, dtype) for _ in self.coarse_blocks]
        sub_c = self.sub_stage.alloc_cache(batch_size, coarse_max, device, dtype) if self.sub_stage is not None else None
        return LiftingStageCache(
            conv_buf=torch.zeros((batch_size, self.dim, 4), device=device, dtype=dtype),
            pending_even=torch.zeros((batch_size, 1, self.dim), device=device, dtype=dtype),
            last_delta_c=torch.zeros((batch_size, 1, self.dim), device=device, dtype=dtype),
            coarse_kv_caches=kv_caches,
            sub_cache=sub_c,
            step=0,
        )

    def forward_lift(self, x_even: torch.Tensor, x_odd: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        detail = x_odd - self.predict_net(x_even)
        coarse = x_even + self.update_net(detail)
        return coarse, detail

    def inverse_lift(self, coarse: torch.Tensor, detail: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x_even = coarse - self.update_net(detail)
        x_odd = detail + self.predict_net(x_even)
        return x_even, x_odd

    def forward_prefill(self, x: torch.Tensor, cache: Optional[LiftingStageCache] = None) -> torch.Tensor:
        B, L, D = x.shape
        xt = x.transpose(1, 2)
        xt_padded = F.pad(xt, (4, 0))
        if cache is not None:
            cache.conv_buf.copy_(xt_padded[:, :, -4:])
        x = x + self.local_scale * self.local_conv(xt_padded).transpose(1, 2)

        n_pairs = L // 2
        has_tail = (L % 2) == 1
        if n_pairs > 0:
            x_even = x[:, 0 : 2 * n_pairs : 2, :]
            x_odd = x[:, 1 : 2 * n_pairs : 2, :]
            coarse, detail = self.forward_lift(x_even, x_odd)

            h_coarse = coarse
            for i, blk in enumerate(self.coarse_blocks):
                h_coarse = blk(h_coarse, kv_cache=(cache.coarse_kv_caches[i] if cache is not None else None))
            if self.sub_stage is not None:
                h_coarse = self.sub_stage.forward_prefill(h_coarse, cache=(cache.sub_cache if cache is not None else None))

            delta_c = (h_coarse - coarse) * self.coarse_scale
            c_hat = coarse + delta_c
            _, x_odd_out = self.inverse_lift(c_hat, detail)
            x_odd_out = x_odd_out + self.odd_bias

            delta_c_shifted = F.pad(delta_c[:, :-1, :], (0, 0, 1, 0))
            x_even_out = x_even + self.even_gate * delta_c_shifted + self.even_bias
            out_pairs = torch.stack((x_even_out, x_odd_out), dim=2).reshape(B, 2 * n_pairs, D)
            last_dc = delta_c[:, -1:, :]
        else:
            out_pairs = None
            last_dc = torch.zeros((B, 1, D), device=x.device, dtype=x.dtype)

        if cache is not None:
            cache.last_delta_c.copy_(last_dc)
            cache.step = L

        if has_tail:
            x_tail = x[:, -1:, :]
            if cache is not None:
                cache.pending_even.copy_(x_tail)
            y_tail = x_tail + self.even_gate * last_dc + self.even_bias
            return y_tail if out_pairs is None else torch.cat((out_pairs, y_tail), dim=1)
        return out_pairs  # type: ignore[return-value]

    def forward_step(self, x_t: torch.Tensor, cache: LiftingStageCache) -> torch.Tensor:
        xt = x_t.transpose(1, 2)
        win = torch.cat((cache.conv_buf, xt), dim=-1)
        cache.conv_buf.copy_(win[:, :, 1:])
        conv_out = F.conv1d(win, self.local_conv.weight, groups=self.dim).transpose(1, 2)
        x = x_t + self.local_scale * conv_out

        if (cache.step % 2) == 0:
            cache.pending_even.copy_(x)
            y = x + self.even_gate * cache.last_delta_c + self.even_bias
            cache.step += 1
            return y

        coarse, detail = self.forward_lift(cache.pending_even, x)
        h_coarse = coarse
        for i, blk in enumerate(self.coarse_blocks):
            h_coarse = blk(h_coarse, kv_cache=cache.coarse_kv_caches[i])
        if self.sub_stage is not None:
            h_coarse = self.sub_stage.forward_step(h_coarse, cache.sub_cache)  # type: ignore[arg-type]

        delta_c = (h_coarse - coarse) * self.coarse_scale
        cache.last_delta_c.copy_(delta_c)
        _, x_odd_out = self.inverse_lift(coarse + delta_c, detail)
        cache.step += 1
        return x_odd_out + self.odd_bias


# =============================================================================
# GaloisLM (Top-Level Model)
# =============================================================================


class GaloisLM(nn.Module):
    def __init__(self, cfg: GaloisConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.entry_block = GaloisBlock(
            cfg.dim, cfg.n_heads, cfg.mlp_ratio, cfg.max_seq_len, cfg.rope_base, window_size=cfg.swa_window, use_flex_swa=cfg.use_flex_swa
        )
        self.lifting = CausalLiftingStage(cfg.dim, cfg.n_heads, cfg.coarse_layers, cfg.mlp_ratio, cfg.max_seq_len, cfg.rope_base)
        self.exit_block = GaloisBlock(
            cfg.dim, cfg.n_heads, cfg.mlp_ratio, cfg.max_seq_len, cfg.rope_base, window_size=cfg.swa_window, use_flex_swa=cfg.use_flex_swa
        )
        self.norm_f = RMSNorm(cfg.dim)
        self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.tok_emb.weight
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def alloc_cache(self, batch_size: int, max_len: int, device: torch.device, dtype: torch.dtype) -> dict:
        hd = self.cfg.dim // self.cfg.n_heads
        return {
            "entry": StaticKVCache(batch_size, self.cfg.n_heads, max_len, hd, device, dtype, window_size=self.cfg.swa_window),
            "lifting": self.lifting.alloc_cache(batch_size, max_len, device, dtype),
            "exit": StaticKVCache(batch_size, self.cfg.n_heads, max_len, hd, device, dtype, window_size=self.cfg.swa_window),
        }

    def forward(self, input_ids: torch.Tensor, targets: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        x = self.tok_emb(input_ids)
        x = self.entry_block(x)
        x = self.lifting.forward_prefill(x)
        x = self.exit_block(x)
        logits = self.lm_head(self.norm_f(x))
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)) if targets is not None else None
        return logits, loss

    def forward_prefill(self, input_ids: torch.Tensor, cache: dict) -> torch.Tensor:
        x = self.tok_emb(input_ids)
        x = self.entry_block(x, kv_cache=cache["entry"])
        x = self.lifting.forward_prefill(x, cache=cache["lifting"])
        x = self.exit_block(x, kv_cache=cache["exit"])
        return self.lm_head(self.norm_f(x[:, -1:, :]))

    def forward_step(self, token_id: torch.Tensor, cache: dict) -> torch.Tensor:
        x = self.tok_emb(token_id)
        x = self.entry_block(x, kv_cache=cache["entry"])
        x = self.lifting.forward_step(x, cache["lifting"])
        x = self.exit_block(x, kv_cache=cache["exit"])
        return self.lm_head(self.norm_f(x))


# =============================================================================
# Mandatory Verification Suite (Causality, Invertibility, Prefill/Decode Equiv)
# =============================================================================


@torch.no_grad()
def run_verification_suite(model: GaloisLM, device: torch.device) -> Dict[str, float]:
    prev_tf32 = torch.backends.cuda.matmul.allow_tf32
    prev_cudnn = torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    try:
        model.eval()
        # 1. Invertibility
        xe = torch.randn(2, 16, model.cfg.dim, device=device)
        xo = torch.randn(2, 16, model.cfg.dim, device=device)
        c, d = model.lifting.forward_lift(xe, xo)
        xe_r, xo_r = model.lifting.inverse_lift(c, d)
        inv_err = max((xe - xe_r).abs().max().item(), (xo - xo_r).abs().max().item())
        assert inv_err < 1e-5, f"Invertibility failed: {inv_err:.3e}"

        # 2. Strict causality on odd L=65
        x1 = torch.randint(0, model.cfg.vocab_size, (1, 65), device=device)
        x2 = x1.clone()
        x2[:, 32:] = (x2[:, 32:] + 11) % model.cfg.vocab_size
        o1, _ = model(x1)
        o2, _ = model(x2)
        leak = (o1[:, :32, :] - o2[:, :32, :]).abs().max().item()
        assert leak < 1e-5, f"Causality leak: {leak:.3e}"

        # 3. Cross-window Prefill(275) + Decode(25) == Full(300)
        L_total, L_pre = 300, 275
        x = torch.randint(0, model.cfg.vocab_size, (1, L_total), device=device)
        full_logits, _ = model(x)
        cache = model.alloc_cache(1, L_total + 8, device, torch.float32)
        pre_last = model.forward_prefill(x[:, :L_pre], cache)
        eq_err = (pre_last - full_logits[:, L_pre - 1 : L_pre, :]).abs().max().item()
        for t in range(L_pre, L_total):
            st = model.forward_step(x[:, t : t + 1], cache)
            eq_err = max(eq_err, (st - full_logits[:, t : t + 1, :]).abs().max().item())
        assert eq_err < 1e-3, f"Equivalence failed: {eq_err:.3e}"

        return {"inv_err": inv_err, "leak": leak, "eq_err": eq_err}
    finally:
        torch.backends.cuda.matmul.allow_tf32 = prev_tf32
        torch.backends.cudnn.allow_tf32 = prev_cudnn
```

---

## 6. 実装・環境上の重要知見（Gotchas）

1. **FlexAttention + `torch.compile`**: `create_block_mask` は必ず `@torch.compiler.disable` を付けたキャッシュヘルパーに隔離すること。そうしないと Inductor がマスク生成をトレースしてクラッシュまたはグラフブレイクを起こします。また dense な `(L, L)` `attn_mask` を SDPA に渡すと FlashAttention が無効化され VRAM が急増するため禁止です。
2. **TF32 精度と単体テスト**: `torch.set_float32_matmul_precision("high")` 有効時は `L=67` と `L=1` で TF32 丸め経路が変わるため、`run_verification_suite` の実行中のみ `allow_tf32 = False` にして厳密 IEEE-FP32 で検証します。
3. **NixOS on WSL2 での `torch.compile` / ダウンロード**:
   - Triton の `/sbin/ldconfig` 回避: `triton.backends.nvidia.driver.libcuda_dirs = lambda: ["/usr/lib/wsl/lib"]`
   - Inductor 並列スレッド安定化: `torch._inductor.config.compile_threads = 1`
   - Python `urllib` の SSL 証明書エラー対策: `certifi` / `/etc/ssl/certs/ca-certificates.crt` 参照＋ `curl -fsSL` フォールバック。
4. **Galois × Leibniz 拡張時の注意点**:
   - `GatedDeltaNet` の WY 逆行列と状態スキャンは `torch.amp.autocast(enabled=False)` で完全 FP32 保護し、チャンクサイズは `C=16`（`beta ∈ (0, 0.95)`）を維持しないと `bf16` 暗黙キャストで `NaN` になります。
   - MoE は `w1[flat_idx]` のようなトークン単位の重み複製を行うと VRAM が爆発するため、ゼロコピーの Expert グルーピングまたは Project Leibniz 側の Grouped MoE Triton カーネルを使用すること。

---

## 7. 次期ロードマップ

1. **100M〜300M スケールアップ & 大規模コーパス検証**: `galois_d3_swa` をベースに、FineWeb-Edu / TinyStories 全体で 10 分〜数時間の Wall-Clock スケーリング則とテキスト生成品質を検証。
2. **U-Net 型チャネル拡張（`L/16` 突破）**: 上位スケールほどチャネル幅を太くする（例：`L: 384 → L/2: 512 → L/4: 768 → L/8: 1024`）ことで、BPE でも `L/8, L/16` の情報帯域ボトルネックを解消する検証。
3. **Leibniz Triton カーネル移植（Galois × Leibniz 完全体）**: `galois_leibniz` の DeltaNet と MoE を Project Leibniz の Fused `bf16` Triton カーネルへ差し替え、16K KV+State **-96.4%** のまま `galois_d3_swa` を超える学習・Prefill 速度を実現。
4. **推論エンジン `octoling`（Rust + CUDA）対応**: `StaticKVCache` + `LiftingStageCache` の最小ステート構造をそのまま Rust + CUDA 推論エンジンへ移植。
