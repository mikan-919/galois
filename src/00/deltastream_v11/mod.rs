//! DeltaStream v1.1 (Zenodo 25110505) — Full Architecture & Head-to-Head Galois Comparison Suite
//!
//! Reference:
//!   Altena (2026-12-12), "DeltaStream v1.1: A Three-Tier O(1)-State Sequence Architecture
//!   with Read–Think–Consolidate Iterative Depth", DOI: 10.5281/zenodo.25110505.
//!
//! Implemented Mechanisms:
//!   1. Tier 1 — DeltaFlow v1.1 (QAKS-GDN):
//!        Causal ShortConv (k=4) + SiLU, L2-normalized Q/K, QAKS interior-angle key rotation
//!        (~82.5 deg init per Theorem 10, or Dynamic SwiGLU), spectral-stable Gated DeltaNet
//!        with beta_t in (0, 2*alpha_t] (Theorem 1), strictly causal cross-layer StateFlow,
//!        per-head RMSNorm + SiLU Output Gate, and Sandwich RMSNorm.
//!   2. Tier 2 — SynapseCore (1-Step NS Elastic TTT):
//!        Chunkwise (C=16) strictly causal intra-chunk dual readout, Frobenius-normalized
//!        1-step Newton-Schulz NS_1(G_hat) = 1.5*G_hat - 0.5*G_hat*G_hat^T*G_hat (Theorem 3),
//!        and learnable Elastic Anchor W_0.
//!   3. Tier 3 — M_persist (Zero-Spill Competitive Persistent Slots):
//!        Zero-decay N_s=64 slots with chunk-level residual Top-K_w (K_w=4) extraction,
//!        occupancy-balanced competitive Top-1 STE hard writes, and O(1)-per-event
//!        reverse-time Undo-Log CUDA backward (0 B local-memory spill verified via ptxas -v).
//!   4. Y-Axis — DeltaStream-Hourglass (S=4, outer=2):
//!        Strictly causal block-4 pooling and shifted causal upsampling (Theorem 5, 0.00e0 leak).
//!   5. Z-Axis — Read–Think–Consolidate (RTC):
//!        Dual-tier immutable (S_coarse, M_persist) stationary Tied-Key W_q iterative readout
//!        with per-tier RMSNorm & scalar gates (g_S, g_M), DeltaLossController marginal-loss
//!        halting predictor, and chunk-boundary 3-signal confidence-gated Single-Commit
//!        consolidation (b_0 = -3.0, stop_grad diagnostics, 1-chunk TBPTT, Theorems 6–9).

#[allow(unused_imports)]
pub(super) use std::fs;
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::arch_arena::{
    gen_hard_mqar_batch, gen_s3_batch, iso_ffn_d, ArenaLM, LayerKind,
};
#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf, DeltaFlowV11Out, MPersistTape, DS11_SLOTS};
#[allow(unused_imports)]
pub(super) use crate::data::TokenShard;
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

mod ds_block_1;
#[allow(unused_imports)]
pub use ds_block_1::*;
mod ds_block_2;
#[allow(unused_imports)]
pub(crate) use ds_block_2::*;
mod rtc_core_1;
#[allow(unused_imports)]
pub use rtc_core_1::*;
mod rtc_core_2;
#[allow(unused_imports)]
pub(crate) use rtc_core_2::*;
mod model;
#[allow(unused_imports)]
pub use model::*;
mod verify_lm;
#[allow(unused_imports)]
pub use verify_lm::*;
mod arenas_cli_1;
#[allow(unused_imports)]
pub use arenas_cli_1::*;
mod arenas_cli_2;
#[allow(unused_imports)]
pub use arenas_cli_2::*;
