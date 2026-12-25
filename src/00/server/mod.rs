//! Zero-dependency real-time Flagship training dashboard HTTP server (pure Rust `std::net::TcpListener`).
//! Serves interactive learning curves (`checkpoints_flagship/*/pretrain_log.jsonl` + legacy `.csv`),
//! fine-grained 15s live step curves & generated samples (`/tmp/galois_*.log`), live scrolling console logs,
//! RTX GPU telemetry (`nvidia-smi`), and 1-click standalone HTML snapshot export.
//!
//! Usage:
//!   galois serve [--port 8080] [--host 127.0.0.1] [--ckpt-root checkpoints_flagship] [--log /tmp/galois_255m_2s.log]

#[allow(unused_imports)]
pub(super) use std::fs;
#[allow(unused_imports)]
pub(super) use std::io::{Read, Write};
#[allow(unused_imports)]
pub(super) use std::net::{TcpListener, TcpStream};
#[allow(unused_imports)]
pub(super) use std::path::{Path, PathBuf};
#[allow(unused_imports)]
pub(super) use std::process::Command;
#[allow(unused_imports)]
pub(super) use std::sync::{Arc, Mutex};
#[allow(unused_imports)]
pub(super) use std::thread;
#[allow(unused_imports)]
pub(super) use std::time::{Duration, Instant, SystemTime};

mod telemetry_parser;
#[allow(unused_imports)]
pub(crate) use telemetry_parser::*;
mod client_handler;
#[allow(unused_imports)]
pub(crate) use client_handler::*;
mod http_api;
#[allow(unused_imports)]
pub use http_api::*;
