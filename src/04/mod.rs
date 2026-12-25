//! Galois-04 Frozen Generation Modules (`04/`):
//!   - `galois_04`: 2-Stage Hierarchical ICENet (`ICE 1 -> ICE 2`)
//!                  x Recurrent 3-Stage Loop Trunk (`[GOPA + O(1) Gated-Delta S] -> [Single-Router MES-MoE] -> [ZBT + ARL]`)
//!                  x `De-ICE` Vector-Split Pyramid + L2-Resident `T = 2` Micro-Refine,
//!                  plus Stage-2 Response-Masked SFT, Prefix-Trie Byte-Logit KD (`distill`), and Stage-3 Step-0-Ref DPO.
//!
//! Status: Promoted from `src/next/galois_04/` and FROZEN (`2026-12-24`).

pub mod galois_04;
