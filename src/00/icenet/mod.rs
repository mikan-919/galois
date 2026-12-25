//! ICENet: Iso-information Causal Elastic Network
//! Unified Constant-Memory Architecture & Publication Benchmark Suite (`galois icenet`):
//!
//!   - Subcommands:
//!     1. `verify`         : Strict Causality (`0.00e0`), IEEE FP32 Central-Difference Gradcheck,
//!                           8-State `Utf8Dfa` Zero-Fracture Proof, & 1-Byte Trunk-Skipping Streaming Equivalence.
//!     2. `arena-chunking` : Unified ~37.3M Iso-Param Shootout (`BPE-32K` vs `Fixed-K=4 [MegaByte]`
//!                           vs `PI-Fixed [H-Net]` vs `Raw-Entropy [BLT]` vs `ICENet-1` vs `ICENet-Toll`)
//!                           across Clean Multilingual (`EN + JA + Rust`), `3.5% Typo`, `Mid-UTF8 Fractures`,
//!                           Incompressible Noise Probe, and Noise-Contaminated Training Stream.
//!     3. `arena-longctx`  : Constant-Memory `O(1)` Trunk (`SWA128 + NoPE MES-KV(64) + Dyn-QAKS DTPR-H`)
//!                           Memory & Throughput Scaling (`T = 1K -> 16K`) + `T = 8192` `ICENet-2` Crossover Arena.
//!     4. `arena-converge` : Extended Multi-Checkpoint Convergence (`30s..240s` + Equal-Bytes),
//!                           3-Seed Variance, and `~120M` Iso-Param Scale-Up Verification.
//!     5. `bench-decode`   : Autoregressive 1-Byte Streaming Decode (`~70%` Trunk-Skip Speedup
//!                           + `0%` `U+FFFD` Guaranteed Valid UTF-8 under `T = 0.8, 1.0, 1.5`).

#[allow(unused_imports)]
pub(super) use std::fs::{self, File};
#[allow(unused_imports)]
pub(super) use std::io::{Read, Seek, SeekFrom};
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf, MesKvTape};
#[allow(unused_imports)]
pub(super) use crate::bpe::BpeTokenizer;
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

mod utf8_local;
#[allow(unused_imports)]
pub use utf8_local::*;
mod trunk;
#[allow(unused_imports)]
pub use trunk::*;
mod trainer_core;
#[allow(unused_imports)]
pub use trainer_core::*;
mod trainer_routing;
#[allow(unused_imports)]
pub(crate) use trainer_routing::*;
mod trainer_bwd;
#[allow(unused_imports)]
pub(crate) use trainer_bwd::*;
mod trainer_optim_stream;
#[allow(unused_imports)]
pub(crate) use trainer_optim_stream::*;
mod bpe_corpus;
#[allow(unused_imports)]
pub(crate) use bpe_corpus::*;
mod arenas_chunk_longctx;
#[allow(unused_imports)]
pub use arenas_chunk_longctx::*;
mod arenas_converge_decode;
#[allow(unused_imports)]
pub use arenas_converge_decode::*;
mod scaling_cli;
#[allow(unused_imports)]
pub use scaling_cli::*;
