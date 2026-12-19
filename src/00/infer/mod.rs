//! Ultra-fast zero-optimizer CUDA inference engine for Galois `16L SWA + 8L kvmerge_unb + relu2`.
//!
//! Key optimizations:
//! - Zero-dependency pure-Rust BPE tokenizer (`--tokenizer`, `--prompt`, `--chat`).
//! - Streaming `.ckpt` loader that seeks past all AdamW/Muon optimizer states (0 optimizer VRAM).
//! - Full-step **CUDA Graph** capture & replay for M=1 decode (~228 kernels in 1 driver call).
//! - **Batched Prefill** (`forward_prefill`) with tiled weight-reuse GEMM (4x fewer VRAM weight reads).
//! - **W4A16** (INT4 group-64), **W8A16** (INT8 per-row) hardware `__dp4a` GEMV/GEMM, and **BF16**.
//! - **Compressed KV Cache**: 24L BF16 SWA ring buffer (30 MiB fixed) + BF16-only `kvmerge_unb`
//!   centroids (eliminating FP32 sum duplicates, -60% bank VRAM).

#![allow(dead_code)]

#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub(super) use std::fs::File;
#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub(super) use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub(super) use std::time::Instant;

#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub(super) use crate::bpe::{BpeTokenizer, StreamUtf8Decoder};
#[cfg(feature = "cuda")]
#[allow(unused_imports)]
pub(super) use crate::model::Rng;

mod quant_ffi;
#[allow(unused_imports)]
pub use quant_ffi::*;
mod kv_engine;
#[allow(unused_imports)]
pub use kv_engine::*;
mod cli;
#[allow(unused_imports)]
pub use cli::*;

#[cfg(test)]
mod unit_tests;
