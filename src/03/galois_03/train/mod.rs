//! `Galois-03` Chinchilla Streaming WSD Dual-Mode Training Engine & Studio GPU Worker (`src/03/galois_03/train/`).
//!
//! Combines:
//!   - Zero-copy POSIX `MmapBytes` + O(1) 4-round Feistel 1-epoch block sampler (`StreamingUtf8Corpus`),
//!   - Non-collapsing `R = 2 -> R = 3` (`0% R = 1`) progressive loop curriculum + WSD schedule + 1-Click WSD Decay Fork,
//!   - Live switchable Dual-Mode Training (`joint`: `Causal+GOPA` + `Bi-UICE Turbo v0.4`, `causal`, or `biblock`),
//!   - Process-decoupled `Pause & Save` (`latest.g03.ckpt` with full `(w, m, v)` + cursor + WSD state, freeing 100% GPU VRAM).

pub mod cli_args;
pub mod eval_telemetry;
pub mod schedule;
pub mod step_exec;

pub use cli_args::{parse_g03_train_args, G03WsdTrainConfig};
pub use schedule::{g03_progressive_loops_at_step, resolve_safe_micro_batch_size};
pub use step_exec::run_g03_wsd_training;
