//! MES-KV Publication Readiness Benchmark Suite (Stages 1 - 4)
//!
//! Stage 1 (`mes-paper-s1`): Apples-to-Apples LM Showdown on 2.15B-byte English Corpus
//!   - 1A: Medium (d=256, H=4 [hd=64], 6L, seq=512, W=64) — Pure vs Hybrid:
//!         FullCausal vs SWA-Only vs Pure-GDN vs SWA+GDN vs SWA+MES-KV vs Hybrid-GDN vs Hybrid-MES-KV
//!   - 1B: Scaled-Up (d=512, H=8 [hd=64], 12L, ~38M params, seq=1024, W=128) —
//!         FullCausal vs SWA-Only vs Hybrid-GDN vs Hybrid-MES-KV (equal tokens + equal wall-clock)
//!
//! Stage 2 (`mes-paper-s2`): Memory Capacity Ceiling & Long-Context Extrapolation
//!   - 2A: MQAR Capacity Sweep (N_kv in {16, 32, 64, 128} bindings strictly outside SWA=64)
//!   - 2B: Multi-Overwrite State Tracking (16 keys, 6 overwrites/key strictly outside SWA=64)
//!   - 2C: Zero-Shot Length Extrapolation (train seq=512 -> eval seq=512, 1024, 2048, 4096, 8192)
//!
//! Stage 3 (`mes-paper-s3`): v28 Minimal Core & 1-Component Ablation Table
//!   - Full v28 vs -KeyShift vs -LearnedBeta vs bank_cap={64,128} vs tau={0.50,0.85,0.99}
//!   - Evaluated on BOTH 2.15B English LM AND MQAR-64 + Multi-Overwrite State-Tracking
//!
//! Stage 4 (`mes-paper-s4`): Systems Reality Check on RTX 5060 Ti (d=512, H=8, 12L)
//!   - Measured GPU Prefill throughput & latency across L = 1K, 2K, 4K, 8K, 16K
//!   - Exact analytical KV/State Memory MB per sequence across L = 1K..128K

#[allow(unused_imports)]
pub(super) use std::io::{self, IsTerminal, Write};
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend;
#[allow(unused_imports)]
pub(super) use crate::data::TokenShard;
#[allow(unused_imports)]
pub(super) use crate::ffn_grid::{AttnKind, FfnGridTrainer, FfnKind, MesLayerStat, PosMode};
#[allow(unused_imports)]
pub(super) use crate::model::{ModelConfig, Rng};

mod stages_1_to_4;
#[allow(unused_imports)]
pub use stages_1_to_4::*;
mod confounders_38m;
#[allow(unused_imports)]
pub use confounders_38m::*;
mod extrap_plans;
#[allow(unused_imports)]
pub use extrap_plans::*;
mod rev2_suite;
#[allow(unused_imports)]
pub use rev2_suite::*;
