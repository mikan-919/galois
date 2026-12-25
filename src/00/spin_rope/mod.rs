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

pub use crate::backend::ops_spin_baselines as ops_baselines;
pub mod rev2;
pub mod rev3;

mod spin_layer;
#[allow(unused_imports)]
pub use spin_layer::*;
mod spin_transformer;
#[allow(unused_imports)]
pub(crate) use spin_transformer::*;
mod gates;
#[allow(unused_imports)]
pub(crate) use gates::*;
mod arenas_cli;
#[allow(unused_imports)]
pub use arenas_cli::*;
