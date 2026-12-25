//! General Foundation-Model Benchmarks, Full Baseline LR Sweeps, Factorized Ablations,
//! Constant-Slimming Audit, and Multi-Seed Rigor Suite for RC-Muon:
//!   - Suite 1: Non-H-Net 6L Standard-RoPE Dense Transformer (10.82M)
//!              Regimes: Fixed 1-Tile, 4-Tile Packed, Dynamic Multi-Rate [1t, 4t, 2t, 3t]
//!   - Suite 2: Non-H-Net Converged-Base Prompt-Masked Variable-Length SFT / CoT (33.5x M_act swing)
//!   - Suite 3: Non-H-Net DeepSeek-Style Shared + 8-Routed Top-1 Sparse MoE (Batched multi_dtau CUDA kernel)
//!
//! Run:
//!   ./target/release/galois rc-muon-general [--sweep-dense | --sweep-sft | --sweep-moe | --multiseed | --all-audit]

#[allow(unused_imports)]
pub(super) use std::fs::File;
#[allow(unused_imports)]
pub(super) use std::io::{self, Read, Write};
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf};
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

mod fast_ops;
#[allow(unused_imports)]
pub(crate) use fast_ops::*;
mod dense_model;
#[allow(unused_imports)]
pub(crate) use dense_model::*;
mod sparse_moe;
#[allow(unused_imports)]
pub(crate) use sparse_moe::*;
mod sweeps_ucurve;
#[allow(unused_imports)]
pub(crate) use sweeps_ucurve::*;
mod rev3_rev4_audits;
#[allow(unused_imports)]
pub(crate) use rev3_rev4_audits::*;
mod rev5_audit;
#[allow(unused_imports)]
pub(crate) use rev5_audit::*;
mod rev6_audit;
#[allow(unused_imports)]
pub(crate) use rev6_audit::*;
mod rev7_sft_audit;
#[allow(unused_imports)]
pub(crate) use rev7_sft_audit::*;
mod rev8_cli;
#[allow(unused_imports)]
pub use rev8_cli::*;
mod rev9_cli;
#[allow(unused_imports)]
pub use rev9_cli::*;
mod rev10_cli;
#[allow(unused_imports)]
pub use rev10_cli::*;
mod rev11_cli;
#[allow(unused_imports)]
pub use rev11_cli::*;
mod rev12_cli;
#[allow(unused_imports)]
pub use rev12_cli::*;
