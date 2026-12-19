//! Waterfall-Council Swarm v3.0 (`galois waterfall-swarm --v3-rgb` / `galois waterfall-swarm-v3`):
//!   1. **Byte-RGB 3-Byte Tuple Compression + `0x20` Mod-3 Phase-Lock + Nonlinear Intra-Step Autoregressive Sub-Head**:
//!      Compresses raw UTF-8 byte streams `3x` (`64B` Premise Shard -> `22` RGB pixels with left `0x20` phase-lock so
//!      pixel `21` lands right on boundary byte `63`; `256B` Chair -> `86` RGB pixels), cutting sequential GRU and
//!      Waterfall Council steps by `~3.0x` while preserving **exact byte-level chain-rule factorization** via
//!      `h_r -> h_g(h_r, r) -> h_b(h_g, g)` multiplicative-additive conditioning (`Gate W3-v3 < 1e-6` zero byte leak!).
//!   2. **Submodular Diversity Orthogonal Whiteboard (`v_j^\perp` + Redundancy Gate Penalty)**:
//!      Subtracts positive parallel overlap against already-written whiteboard directions (`c_mu = (1 - beta) + beta * p_+`)
//!      and penalizes duplicate-card gate firing (`-1.5 * beta * p_+`), packing orthogonal multi-hop facts without washing
//!      out earlier speakers while conserving remaining uncertainty budget `U_j` (`3.10M` Shared `O(1)` Parameters).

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

mod rgb_chamber;
#[allow(unused_imports)]
pub use rgb_chamber::*;
mod council_model_1;
#[allow(unused_imports)]
pub use council_model_1::*;
mod council_model_2;
#[allow(unused_imports)]
pub(crate) use council_model_2::*;
mod gates_cli;
#[allow(unused_imports)]
pub use gates_cli::*;
