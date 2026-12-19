//! Stage-3 Epistemic Multi-Shard Direct Preference Optimization (`galois waterfall-dpo` / `galois wf-dpo`):
//!   Aligns `Waterfall-Council Swarm` (`3.00M` shared `O(1)` params) from Stage-2 SFT (`v2_sft/best`) using
//!   Conservative Length-Normalized DPO + RPO Fluency Anchor (`Gate DPO-1 < 1.5e-3` analytical FD verified) across
//!   4 Swarm-Specific Preference Regimes:
//!     1. **On-Policy Null-Agent (`Mute`) Hallucination Rejection**: Batched GPU rollouts `y_l ~ pi_ref(. | Mute)`
//!        penalize fluent ungrounded guesses that ignore the 8-Card Epistemic Council!
//!     2. **Distractor-Hijacked Council Rejection**: Odd Reviewer seats hold distractor turn `x_B`; policy prefers
//!        true answer `y_A` over distractor answer `y_B`!
//!     3. **Real Multi-Candidate Human Preference Siblings**: Mined directly from `oasst2_ja.jsonl` & `oasst2_en.jsonl`.
//!     4. **Anti-Repetition & Clean-`<EOS=256>` Termination**: Eliminates phrase loops and `<|user|>` role bleed.

#[allow(unused_imports)]
pub(super) use std::collections::HashMap;
#[allow(unused_imports)]
pub(super) use std::fs::{self, File};
#[allow(unused_imports)]
pub(super) use std::io::{self, BufRead, BufReader, Read, Write};
#[allow(unused_imports)]
pub(super) use std::path::Path;
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[allow(unused_imports)]
pub(super) use crate::backend;
#[allow(unused_imports)]
pub(super) use crate::galois_00::EOS_TOKEN;
#[allow(unused_imports)]
pub(super) use crate::galois_waterfall_sft::{generate_swarm_chat_reply, pack_context_into_shards};
#[allow(unused_imports)]
pub(super) use crate::galois_waterfall_swarm_v2::{run_dpo_fd_gradcheck, WaterfallCouncilV2};
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

mod dataset;
#[allow(unused_imports)]
pub(crate) use dataset::*;
mod trainer_cli;
#[allow(unused_imports)]
pub use trainer_cli::*;
