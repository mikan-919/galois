//! Pure Galois `Waterfall-Council v3-1M` (`973,903` Shared `O(1)` Parameters < `993,905` of `summerAIO/minidora-1M`):
//!   - 100% Pure Galois Neural Architecture (ZERO CRC32 hashes, ZERO external WordNet/GeoNames dictionaries,
//!     ZERO closed-form Ridge routers, ZERO `one_hot(argmax)` canned-answer lookup tables, ZERO hand-coded turn-decay rules):
//!       1. Byte-RGB 3-Byte Tuple Encoder (`0x20` Mod-3 Phase-Lock) + Multiplicative-Additive `r -> g(r) -> b(r,g)` Sub-Head
//!       2. 32-Warp-Lane `4x4` Orthogonal Block-Recurrent `Extrap-GRU` (`D = 128`, `D_FFN = 160`, `4` Layers)
//!       3. 3-Site Persistent Submodular Orthogonal Waterfall Council (`Stem L0` + `Mid L2` + `Top L4`) with
//!          `q_hop` Multi-Turn Query Hopping (`q_next = (1 - eta)q + eta q_hop`), `v_j^\perp` Diversity Projection,
//!          Uncertainty Budget `U_0 -> U_j` Adaptive Early-Exit, and Continuous Sinusoidal Pixel Clock (`0` extra params)
//!       4. Paper IV `RC-Muon` with muP Rectangular Spectral Scaling + 10% CFG Unconditional `Mute (wb = 0)` Calibration

#[allow(unused_imports)]
pub(super) use std::fs::{self, File};
#[allow(unused_imports)]
pub(super) use std::io::{self, Read, Write};
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf, ExtrapGruScanTape};
#[allow(unused_imports)]
pub(super) use crate::galois_00::{
    load_ja_fallback, load_ja_val_fallback, sample_mem_window, DiskStreamSource, VOCAB_PAD,
};
#[allow(unused_imports)]
pub(super) use crate::galois_waterfall_swarm_v3::{pack_premise_rgb_f32, pack_target_rgb_f32};
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

mod gru_layer;
#[allow(unused_imports)]
pub use gru_layer::*;
mod council_model_1;
#[allow(unused_imports)]
pub use council_model_1::*;
mod council_model_2;
#[allow(unused_imports)]
pub(crate) use council_model_2::*;
mod council_model_3;
#[allow(unused_imports)]
pub use council_model_3::*;
mod gates_cli_1;
#[allow(unused_imports)]
pub use gates_cli_1::*;
mod gates_cli_2;
#[allow(unused_imports)]
pub use gates_cli_2::*;
