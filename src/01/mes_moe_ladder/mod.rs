//! `Waterfall-Council × 4-Expert MES-MoE` Downward Scaling & Conversation Viability Benchmark
//! (`galois waterfall-mes-moe --gates` / `galois waterfall-mes-moe --sweep`).
//!
//! Integrates Galois's 4-Expert Heterogeneous Stateful Memory MoE (`Router -> [NoPE MES-KV x2, Pure DTPR-H x2]`)
//! directly into the 100% Pure Galois `Byte-RGB` + 3-Site Orthogonal `Waterfall-Council` + `ByteCopySpeller`
//! architecture, sweeping model parameters downward across 6 geometric tiers (`979K -> 485K -> 230K -> 130K -> 65K -> 33K`)
//! to measure the exact parameter phase transition where single-agent (`B=1`) and Swarm (`B=8`) Japanese conversation holds!

#[allow(unused_imports)]
pub(super) use std::cell::Cell;
#[allow(unused_imports)]
pub(super) use std::collections::HashSet;
#[allow(unused_imports)]
pub(super) use std::fs::{self, File};
#[allow(unused_imports)]
pub(super) use std::io::{self, Read, Write};
#[allow(unused_imports)]
pub(super) use std::path::Path;
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf, MesKvTape};
#[allow(unused_imports)]
pub(super) use crate::galois_00::{
    load_ja_fallback, load_ja_val_fallback, sample_mem_window, DiskStreamSource, VOCAB_PAD,
};
#[allow(unused_imports)]
pub(super) use crate::galois_waterfall_1m::{
    build_recency_feats_dev, build_sinusoidal_pixel_pos_dev, char_bigram_f1, cosine_lr,
    format_raw_seat_record, left_align_seat_bytes, load_general_eval_json, load_multiturn_bin,
    normal_vec, twoway_contains, utf8_next_state, ByteCopySpellerD, CardEmitterD, CouncilSpellerD,
    Param1D, Param2D, COPY_AUX_LAMBDA, D_BOARD, D_COPY, END_MARKER, N_CARDS,
};
#[allow(unused_imports)]
pub(super) use crate::galois_waterfall_swarm_v3::{pack_premise_rgb_f32, pack_target_rgb_f32};
#[allow(unused_imports)]
pub(super) use crate::model::Rng;
#[allow(unused_imports)]
pub(super) use crate::waterfall_1m_chat::{run_waterfall_swarm_with_fn, LocalWaterfallKb};

mod scale_layer_fwd;
#[allow(unused_imports)]
pub use scale_layer_fwd::*;
mod scale_layer_bwd;
#[allow(unused_imports)]
pub(crate) use scale_layer_bwd::*;
mod model_core;
#[allow(unused_imports)]
pub use model_core::*;
mod model_eval;
#[allow(unused_imports)]
pub(crate) use model_eval::*;
mod model_train;
#[allow(unused_imports)]
pub use model_train::*;
mod model_optim_ckpt;
#[allow(unused_imports)]
pub(crate) use model_optim_ckpt::*;
mod model_generate;
#[allow(unused_imports)]
pub(crate) use model_generate::*;
mod gates_viability;
#[allow(unused_imports)]
pub use gates_viability::*;
mod scale_sweep_cli;
#[allow(unused_imports)]
pub use scale_sweep_cli::*;
mod dpo_think_core;
#[allow(unused_imports)]
pub(crate) use dpo_think_core::*;
mod think_ablation;
#[allow(unused_imports)]
pub use think_ablation::*;
