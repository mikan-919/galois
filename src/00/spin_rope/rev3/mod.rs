//! Round-2 Peer-Review Verification & Warp-Scan Suite (`galois spin-rope --rev3 [all|gates|a5|lm|meskv|synergy]`)
//!
//! Covers all empirical controls & optimizations requested in Round-2 peer review:
//!   - Gates 7a-7d: Warp-parallel Kogge-Stone forward & origin-frame additive backward scan equivalence
//!     vs. 1-step streaming & FP64 central finite differences across modes 1 (Coupled QKVO),
//!     2 (Proper-Time VO-RoPE), and 3 (Spin-VO-RoPE: Fixed RoPE QK + Coupled Spin(4) VO).
//!   - Suite R3-1: A_5 (|A_5|=60, NC^1-complete) & S_5 V/O attribution (VO-RoPE/RoVE Fixed,
//!     Proper-Time VO-RoPE omega=0, Spin-VO-RoPE, Spin-Gauge Coupled) across 1L and 2L (3 seeds).
//!   - Suite R3-2: 3.54M UTF-8 Byte-LM (3 seeds) V/O attribution + Warp-Scan throughput +
//!     Equal Wall-Clock Time Arena (giving Standard RoPE & VO-RoPE full extra steps in identical seconds).
//!   - Suite R3-3: Spin-MES-KV 7-variant control table adding `3b. Shared-Frame + Proper-Time U(1) (omega=0)`
//!     and `4a'. 0B Origin-Value Merge`, contrasting Surviving-Slot Pair Order vs. Evicted-Operator Holonomy
//!     and cross-frame value-norm attenuation (`||V_EMA||_2 < 1.0`).
//!   - Suite R3-4: 10.82M 3-seed Coupled + Spectral-W_omega audit (1-Tile 800-step & Dynamic Multi-Rate 2x2)
//!     resolving the Rev-2 AdamW-W_omega / Decoupled 8x@2048 discrepancy.

#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf};
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

#[allow(unused_imports)]
pub(super) use super::rev2;
#[allow(unused_imports)]
pub(super) use super::rev2::{eval_rev2_bpb, mean_std, FinitePermGroup, Rev2Mode, Rev2Model};
#[allow(unused_imports)]
pub(super) use super::{cosine_sim, load_slice, max_abs_diff, sample_utf8_batch};

mod r3_vo_attribution;
#[allow(unused_imports)]
pub use r3_vo_attribution::*;
mod r3_r4_meskv_vorope;
#[allow(unused_imports)]
pub use r3_r4_meskv_vorope::*;
mod r5_voyarn_fisher;
#[allow(unused_imports)]
pub use r5_voyarn_fisher::*;
mod r5_isotime_tables;
#[allow(unused_imports)]
pub use r5_isotime_tables::*;
mod r6_s5_bossink_latency;
#[allow(unused_imports)]
pub use r6_s5_bossink_latency::*;
mod r6_bytelm_spectrum;
#[allow(unused_imports)]
pub use r6_bytelm_spectrum::*;
mod r7_r8_audits;
#[allow(unused_imports)]
pub use r7_r8_audits::*;
mod r9_r10_cli;
#[allow(unused_imports)]
pub use r9_r10_cli::*;
mod r11_audit;
#[allow(unused_imports)]
pub use r11_audit::*;
