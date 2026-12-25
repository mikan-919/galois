//! Peer-Review Revision Verification Suite (`galois spin-rope --rev2 [all|groups|lm|meskv|synergy]`)
//!
//! Covers all 6 peer-review verification points:
//!   1. Non-solvable A_5 (|A_5|=60, NC^1-complete) & S_5 (|S_5|=120, det=-1) + S_3 learning curves + PaTH Attention.
//!   2. Multi-seed longer-horizon UTF-8 Byte-LM (EN+JA+Code) vs YaRN, ALiBi, NoPE, Proper-Time U(1) (omega=0),
//!      Spin-NoPE, Spin-RoPE (QK), Spin-Gauge (Decoupled & Coupled Delta-tau->0), plus tok/s throughput.
//!   3. Spin-MES-KV honest storage & cosine-merge audit: 0-Byte pure origin-gauge (\tilde{K} merge & \tilde{V}
//!      cross-frame interference) vs Shared-Frame Snapshot U_m (+2 d_h / H floats), full numerical table.
//!   4. Multi-seed 10.82M 2x2 RC-Muon synergy, 1-Tile 1200-step convergence, spectral W_omega, and ||W_omega||_F trajectory.

#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf, PathAttnTape, SpinRopeTape};
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

#[allow(unused_imports)]
pub(super) use super::{clone_buf, cosine_sim, load_slice, max_abs_diff, sample_utf8_batch, Param};

mod conn_layer;
#[allow(unused_imports)]
pub use conn_layer::*;
mod model_diagnostics;
#[allow(unused_imports)]
pub use model_diagnostics::*;
mod model;
#[allow(unused_imports)]
pub use model::*;
mod gates_groups;
#[allow(unused_imports)]
pub use gates_groups::*;
mod lm_meskv_synergy;
#[allow(unused_imports)]
pub use lm_meskv_synergy::*;
