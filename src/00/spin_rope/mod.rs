//! Spin-Gauge RoPE: Spin(4) = SU(2)_L x SU(2)_R Non-Abelian Fiber-Bundle Parallel Transport
//! + Proper-Time Metric Rotary Position Embedding & Gauge-Separated Spin-MES-KV Verification.
//!
//! Run:
//!   cargo run --release --features cuda -- spin-rope [--seconds 15]

#[allow(unused_imports)]
pub(super) use std::fs::File;
#[allow(unused_imports)]
pub(super) use std::io::Read;
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf, SpinRopeTape};
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

pub mod ops_baselines;
pub mod rev2;
pub mod rev3;

mod transformer_1;
#[allow(unused_imports)]
pub use transformer_1::*;
mod transformer_2;
#[allow(unused_imports)]
pub(crate) use transformer_2::*;
mod gates;
#[allow(unused_imports)]
pub(crate) use gates::*;
mod arenas_cli;
#[allow(unused_imports)]
pub use arenas_cli::*;
