//! Complete Batched Training Engine for Llama++ and Project Galois (v1 / v2 / v3 / v4).
//! Supports 2-Pass Staggered Outer-Loop BPTT, Dual-Scale Coarse FFN Recycling, Multi-Token Prediction (MTP),
//! Headwise Gated Attention, Same-Scale Value Residual, and Global Grad-Norm Clipping.

#[allow(unused_imports)]
pub(super) use crate::backend::{self, Buf};
#[allow(unused_imports)]
pub(super) use crate::model::{
    CausalLiftingStage, GaloisModel, LiftingMLP, LlamaModel, TransformerBlock,
};

mod block_grad;
#[allow(unused_imports)]
pub use block_grad::*;
mod lifting_grad;
#[allow(unused_imports)]
pub use lifting_grad::*;
mod trainers;
#[allow(unused_imports)]
pub use trainers::*;
