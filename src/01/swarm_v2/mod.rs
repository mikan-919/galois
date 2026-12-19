//! Waterfall-Council Swarm v2.0 (`galois waterfall-swarm`):
//! Epistemic 2-Level Sequential Waterfall Council with Frozen 8-Card Shard Briefings,
//! 64D On-Chip Warp-SRAM Whiteboard `(mu, q, U)`, Zero-Anchored Bilinear SwiGLU Spelling Readout,
//! and Detached-Chair Co-op `PragMI` Hinge (`2.99M` Shared `O(1)` Parameters).
//!
//! Solves both architectural bottlenecks of v1 simultaneously:
//!   1. **Zero Target Leakage & Zero Premise Washout (`O(K * 64B + 1 * 256B)` = 3.0x Faster)**:
//!      Premise Readers `j = 0 .. K-1` read ONLY their `64B` historical shards (NEVER seeing Target bytes,
//!      making Target-prefix shortcut cheating mathematically impossible!) and distill `P = 8` multi-layer
//!      `64D` Evidence Cards `(V_{j,p}, K_{j,p}, Qhop_{j,p}, Gate_{j,p})` (`1` card every `8` bytes, preserving
//!      exact boundary state `s = 63` on Shard `j = 0` plus prefix-invariant bounded recency coordinates).
//!   2. **2-Level On-Chip SRAM Sequential Waterfall Council (Mid-Trunk Layer 2 + Top Executive Layer 4)**:
//!      A single `O(1)` Chair Decoder runs over the `256B` Target, convening a sequential `j = 0 -> 1 -> ... -> K-1`
//!      council on a `64D` 3-Column SRAM Whiteboard `(mu, q, U)` at Mid-Trunk (feeding retrieved Premise entities
//!      directly into Layers 3-4 recurrent GRU states!) and at Top-Executive (with Bilinear SwiGLU Spelling
//!      `SiLU(W_ctx x_chair + b_ctx) * (W_ev mu_j)` to spell multi-byte UTF-8 & Rust identifiers byte-by-byte).
//!   3. **Strict Anytime Prefix Causality (`Gate W2 < 1e-5`) + Per-Byte Adaptive Early-Exit + Co-op `PragMI` Hinge**.

#[allow(unused_imports)]
pub(super) use std::fs::File;
#[allow(unused_imports)]
pub(super) use std::io::{self, Read, Write};
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf, ExtrapGruScanTape};
#[allow(unused_imports)]
pub(super) use crate::galois_00::{
    load_code_corpus, load_ja_fallback, load_ja_val_fallback, sample_mem_window, DiskStreamSource,
    VOCAB_PAD,
};
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

mod chamber;
#[allow(unused_imports)]
pub(crate) use chamber::*;
mod council_model_1;
#[allow(unused_imports)]
pub use council_model_1::*;
mod council_model_2;
#[allow(unused_imports)]
pub(crate) use council_model_2::*;
mod council_model_3;
#[allow(unused_imports)]
pub(crate) use council_model_3::*;
mod gates_cli;
#[allow(unused_imports)]
pub use gates_cli::*;
