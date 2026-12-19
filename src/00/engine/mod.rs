//! Galois Unified Flagship (`ICENet v2 × MES-MoE` — `galois flagship` & `galois chat`)
//!
//! Unifies Project Galois's three published architectural pillars into a single,
//! checkpoint-persistent, conversational $O(1)$-memory foundation model scalable
//! from `255M` (`d_trk = 1024`) to `500M` (`d_trk = 1536`) on a single 16 GB GPU:
//!
//! 1. **Tokenizer-Free Byte Outer Shell (`ICENet v2`, DOI: `10.5281/zenodo.25142663`)**:
//!    - 8-State RFC-3629 `Utf8Dfa` (`0..=255` UTF-8 bytes + `256 = EOS_TOKEN`, `272`-way
//!      Tensor-Core aligned output head) enforcing codepoint-aligned chunk boundaries
//!      ($\sigma_t = 0$, zero mid-character fractures) and `0% U+FFFD` generation.
//!    - Credits SummerAIO Research (`Summer110622/Pixel` & `PixelOmni`, MIT License) for
//!      the 8-state UTF-8 transition table & logit masking design, extended here with
//!      `EOS = 256` codepoint-boundary gating and MDL dynamic chunking.
//!    - MDL Uniform-Capped `ICENet-Toll` ($H_0 = 5.6\text{ bits}$) + Decoupled Router Aux
//!      Optimizer + `4-Slot Sub-Chunk Dechunking` (`w_down: d_trk -> 4 * 384`) + `1 Enc + 2 Dec`
//!      `LocalBlock`s (`Canon-4 + LocalSWA64 + Key-Shift + 4-Head Byte Engram`).
//! 2. **Heterogeneous $O(1)$ Memory Trunk (`MES-MoE` + `MES-KV`, DOIs: `10.5281/zenodo.25129971`,
//!    `10.5281/zenodo.25060605`)**:
//!    - Hybrid `SWA(256)` local chunk-syntax layers interleaved with Bank-Free 4-Expert
//!      `MesMoe` blocks (`Router -> [Pure-NoPE MES-KV #0, #1, Bank-Free QAKS DTPR-H #0, #1]`).
//!    - Credits Altena (2026, *DeltaStream v1.1*, DOI: `10.5281/zenodo.25110505`) for
//!      unit-sphere `QAKS` (applied strictly to Role-1 in `DTPR-H`).
//!    - Batched `NorMuon` orthogonalized momentum on 2D projection matrices + Bit-Exact
//!      Layer-wise Trunk Activation Checkpointing (`grad_ckpt`), fitting both `255M` and
//!      `500M` full training comfortably inside 16 GB VRAM.
//! 3. **Self-Describing `.galois` Checkpoints & True $O(1)$ Incremental Streaming (`galois chat`)**:
//!    - Atomic `GALFLAG1` binary weights format (zero optimizer VRAM on inference load).
//!    - `FlagshipStreamState`: strictly $O(1)$-memory, $O(1)$-compute-per-byte incremental
//!      state machine with ~72-78% Trunk-skipping and zero-retraining post-hoc elastic
//!      `MES-KV` slot capacity expansion (`cap_kv = 64 -> 256+`).

#![allow(dead_code)]

#[allow(unused_imports)]
pub(super) use std::cell::Cell;
#[allow(unused_imports)]
pub(super) use std::fs::{self, File, OpenOptions};
#[allow(unused_imports)]
pub(super) use std::io::{self, BufRead, BufReader, BufWriter, Read, Write};
#[allow(unused_imports)]
pub(super) use std::path::Path;
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf, MesKvTape, SpinRopeTape};
#[allow(unused_imports)]
pub(super) use crate::bpe::BpeTokenizer;
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

mod utf8_config;
#[allow(unused_imports)]
pub use utf8_config::*;
mod local_wing;
#[allow(unused_imports)]
pub use local_wing::*;
mod trunk_block_1;
#[allow(unused_imports)]
pub use trunk_block_1::*;
mod trunk_block_2;
#[allow(unused_imports)]
pub(crate) use trunk_block_2::*;
mod model_1;
#[allow(unused_imports)]
pub use model_1::*;
mod model_2;
#[allow(unused_imports)]
pub(crate) use model_2::*;
mod trainer_1;
#[allow(unused_imports)]
pub use trainer_1::*;
mod trainer_2;
#[allow(unused_imports)]
pub(crate) use trainer_2::*;
mod trainer_3;
#[allow(unused_imports)]
pub(crate) use trainer_3::*;
mod trainer_4;
#[allow(unused_imports)]
pub(crate) use trainer_4::*;
mod stream_state_1;
#[allow(unused_imports)]
pub use stream_state_1::*;
mod stream_state_2;
#[allow(unused_imports)]
pub(crate) use stream_state_2::*;
mod stream_state_3;
#[allow(unused_imports)]
pub use stream_state_3::*;
mod verify;
#[allow(unused_imports)]
pub use verify::*;
mod pretrain_sft;
#[allow(unused_imports)]
pub use pretrain_sft::*;
mod chat_bench;
#[allow(unused_imports)]
pub use chat_bench::*;
mod arenas_cli_1;
#[allow(unused_imports)]
pub use arenas_cli_1::*;
mod arenas_cli_2;
#[allow(unused_imports)]
pub use arenas_cli_2::*;
mod arenas_rev9;
#[allow(unused_imports)]
pub use arenas_rev9::*;
mod arenas_rev11;
#[allow(unused_imports)]
pub use arenas_rev11::*;

pub type Galois00Config = FlagshipConfig;
pub type Galois00Model = FlagshipModel;
pub type Galois00Trainer = FlagshipTrainer;
pub type Galois00StreamState = FlagshipStreamState;
