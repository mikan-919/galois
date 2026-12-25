//! `Galois-03` Unified Dual-Mode Word-Rate (`~4.18 B/word`) Trunk (`src/03/galois_03/trunk/`).
//!
//! Synchronized with `Bi-UICE Turbo v0.4` & `Galois-02 v5` BF16-Turbo:
//!   1. **Mode A (`Causal Stream + GOPA + ZBT`)**:
//!      - Word fibers `e_w = sphere2(W_word_in w_left) in (S^3_2)^B` (`||e_{w,b}||_2 = 2`, `||e_w||_2 = sqrt(d_3)`).
//!      - Strict causal 1-word shift (`z_prev[0] = z_bos_sph`, `z_prev[w] = e[w-1]`) -> `Prelude` ->
//!        `R`-loop Shared-Bank 4-Expert `LoopedCore` (`forward_step_owned` + lower-bounded convex sigmoid
//!        loop gate) -> `Coda` -> `h_norm`.
//!      - `ZBT` Clock-1 latent plastic adapter `h_eff = zbt.apply_latent_delta(h_norm)`.
//!      - `GOPA` `K_hyp = 4` `Spin(4)` `GaugeOperatorHead`: predicts next-word hypotheses `\hat{e}_w^{(k)}`
//!        from `(z_prev[w], h_eff[w])` (`0.000000` future leak: `e_true[w]` is strictly the loss target,
//!        never fed into `z_pred[w]` mode selection!) + GPU Straight-Through 1-Hot Mode Commitment
//!        (`turbo_mode_one_hot_gpu` on prior `pi_prior`).
//!   2. **Mode B (`Semi-Causal O(1) Past Bank x Bi-UICE Turbo v0.4 Word-Block Revision`)**:
//!      - Zero-Sync GPU packing/unpacking (`tile_mu_canvas_gpu`, `turbo_fourier_td_gpu`, `slerp2_{fwd,bwd}`),
//!        Spin-Shortcut 2-half-step `= 1`-full-step geodesic self-distillation (`L_shortcut`),
//!        Prefix+Suffix boundary-conditioned `P2` corruption, and `sm_120` BF16 Tensor-Core fused
//!        projections & `ffn_relu2_{fwd,bwd}_bf16` across Prelude / Core / Coda (**100% weight-shared!**).
//!   3. **Mode C (`Reversible Shared-Bank Speculative Orbit Planning`)**:
//!      - Zero-copy `ReversibleSharedBank` snapshot + `H_plan`-word latent `Spin(4)` rollout +
//!        `< 20 us` IEEE-754 bit-exact (`0x00000000` XOR) Undo Rewind.

mod arl_bwd_loops;
mod arl_bwd_router;
mod arl_forward;
mod biblock_bwd;
mod biblock_fwd;
pub mod canvas;
mod compaction_bwd;
mod compaction_fwd;
mod gopa_readout;
mod revbank_orbit;
pub mod types;

use crate::backend::{self, Buf};
use crate::model::Rng;
use crate::v02::galois_02::blocks::{
    clone_buf, shift_right_per_seq, shift_right_per_seq_bwd, unpad_ragged_sequences, SpinSwaBlock,
    SpinSwaTape,
};
use crate::v02::galois_02::cutter::TreeBatch;
use crate::v02::galois_02::ffi::{self as g02_ffi, G02RawDev, TreeBatchDev};
use crate::v02::galois_02::spec::{G02Param, Galois02Spec, MAX_B_PER_WORD, MAX_LOOPS};
use crate::v02::galois_02::tier3_trunk::{LoopedCoreBlock, TrunkTelemetry};
use crate::v03::arl::ffi as arl_ffi;
use crate::v03::bi_uice::bi_sweep::{BiWarpSweepLayer, BiWarpSweepTape};
use crate::v03::bi_uice::block_sdpa::{
    backward_block_bi_spin_sdpa, forward_block_bi_spin_sdpa, BlockBiSpinSdpaTape,
};
use crate::v03::bi_uice::ffi::{self as bi_ffi, BiRawDev};
use crate::v03::bi_uice::mask_sched::{CorruptionPattern, MaskAnchorParams, BI_MAX_W_BLK};
use crate::v03::bi_uice::turbo::{SpinTimeStepConditioner, SpinTimeStepTape};
use crate::v03::galois_03::zbt_cms::Galois03ZbtContinuum;
use crate::v03::gopa::ffi as gopa_ffi;
use crate::v03::gopa::operator_head::{
    host_mode_probs, GaugeOperatorHead, ModeSelectTape, OperatorStepTape,
};
use crate::v03::gopa::rewind_plan::{OrbitPlanConfig, OrbitPlanDecision, ReversibleSharedBank};

pub use crate::v03::arl::trunk::{
    ArlExecPolicy, ArlLoopTapes, ArlTelemetry, BridgeStepTape, CompactCoreStepTape,
    DualLoopStepTape, SingleLoopStepTape,
};
pub use canvas::{
    max_word_len_g03, pad_ragged_words_g03, sample_word_geodesic_corruption,
    select_mode_st1hot_gpu_fwd, StHardModeTape, WordBlockLayout, WordGeodesicCorruption,
};
pub use types::{
    BiCoreLayerTape, BiOuterLayerTape, CausalGopaForwardOut, G03CoreStepCkpt, Galois03ArlLoopTape,
    Galois03BiSweepTape, Galois03CausalTape, Galois03GopaReadoutTape, Galois03WordTrunk,
};
