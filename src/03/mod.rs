//! Galois-03 Public Modules (`03/`):
//!   - `galois_03` : Unified 4-Axis Engine (`2-Tier Plan-A` x `GOPA` x `Bi-UICE Turbo` x `ZBT` x `ARL` + Web Studio)
//!   - `galois_03a`: Causal O(1)-Memory Japanese IME Trainer & `.hcpt` Exporter
//!   - `gopa`      : Axis 1 — Geometric Orthogonal Predictive Architecture (`Spin(4)`)
//!   - `bi_uice`   : Axis 2 — Bidirectional Macro-Latent Block Revision & Elastic UTF-8
//!   - `zbt`       : Axis 3 — Zero-Backprop Titans & 3-Clock Nullspace-NS5 Continuum Plasticity
//!   - `arl`       : Axis 4 — Adaptive Reasoning Loop (Write-on-Ready Dual-State `z/y`)

pub mod arl;
pub mod bi_uice;
pub mod galois_03;
pub mod galois_03a;
pub mod gopa;
pub mod zbt;

pub(crate) use crate::v02::galois_02;
