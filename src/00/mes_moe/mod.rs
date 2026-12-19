//! Heterogeneous Stateful Memory MoE (`Router -> [MESKV #0, MESKV #1, MESTPR #0, MESTPR #1]`)
//! + Tied-Key Shared-Bank Looped Iterative Reasoning (`galois mes-moe` / `mes_moe_runner`).
//!
//! Architecture:
//!   1. **4-Expert Head-Sharded Batched Memory MoE (`MesMoeBlock`)**:
//!      - Expert 0 & Expert 1: Two independent sharded `NoPE MES-KV (+ Dyn-SwiGLU QAKS)` slot banks
//!        (`d_kv = d/2`, `d_ke = d/4` per expert), executed in a single fused CUDA `mes_kv_fwd` call
//!        (zero gather/scatter, preserving `chunk=64` SMEM64 `use_flash64` fast path at `hd=64` and
//!        supporting zero-retraining Post-Hoc Elastic capacity expansion `c=64 -> 256`).
//!      - Expert 2 & Expert 3: Two independent sharded `MES-TPR` (`Dyn-SwiGLU QAKS-R1Only` + `ReLU^3`
//!        3D-Merge Elastic Overflow + `LearnTau-10x+Div`) orthogonal state trackers (`d_tpr = d/2`,
//!        `d_te = d/4` per expert), executed in a single fused CUDA `tri_delta_tpr` + `kron_overflow_v2` call.
//!      - **Key-Query Aligned 4-Expert Router + Aux-Loss-Free Bias Balancing**:
//!        - Inter-family gate `p_kv = sigmoid(h1 · w_fam + b_fam + b_fam_bal)` routes between `[MESKV]` and `[MESTPR]`.
//!        - Intra-family shard router `w_kv_sh` scores QAKS-aligned write key `uk_w` at write time and query `uq_r`
//!          at read time (`w_tpr_sh` scores `r1_eff` at write time and `q1` at read time), guaranteeing that
//!          writes and future queries for the same key land on the exact same expert shard (`#0` vs `#1`)!
//!        - Stop-grad running balance biases (`b_fam_bal`, `b_kv_bal`, `b_tpr_bal`) prevent modality/shard collapse
//!          without polluting task gradients.
//!   2. **Tied-Key Shared-Bank Looped Memory MoE (`LoopedMesMoeCore`)**:
//!      - Loop 0 builds immutable causal per-chunk BF16 `MES-KV #0, #1` bank snapshots (`mes_kv_fwd_shared`)
//!        and immutable `FastWeight/TPR #0, #1` states using Tied `W_q`.
//!      - Loops `z = 1..Z` perform stationary Tied-Key Read-Only 4-Expert Routed queries (`mes_kv_readonly_fwd`),
//!        enabling zero-shot multi-hop depth extrapolation (`Train Z=1..4 -> Zero-Shot Z=5..8`) without DeltaStream's slow trunk.

#[allow(unused_imports)]
pub(super) use std::cell::Cell;
#[allow(unused_imports)]
pub(super) use std::fs;
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::arch_arena::{
    gen_hard_mqar_batch, gen_s3_batch, iso_ffn_d, ArenaLM, LayerKind,
};
#[allow(unused_imports)]
pub(super) use crate::backend::{
    self, Buf, DeltaFlowV11Out, KronBankV2Tape, MesKvSharedTape, MesKvTape,
};
#[allow(unused_imports)]
pub(super) use crate::data::TokenShard;
#[allow(unused_imports)]
pub(super) use crate::deltastream_v11::{
    make_deltaflow_schedule, make_ds11_3tier_schedule, DeltaStreamV11Model, RtcConfig,
};
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

mod block;
#[allow(unused_imports)]
pub use block::*;
mod looped_core;
#[allow(unused_imports)]
pub use looped_core::*;
mod lm;
#[allow(unused_imports)]
pub use lm::*;
mod verify_showdowns_1;
#[allow(unused_imports)]
pub use verify_showdowns_1::*;
mod verify_showdowns_2;
#[allow(unused_imports)]
pub use verify_showdowns_2::*;
