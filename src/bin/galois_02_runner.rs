//! Standalone runner for Galois-02 (`src/02/galois_02`):
//! 2-Tier ByteWing x Looped 1+14 Top-2 Coarse-MoE WordTrunk + JointSparseEngram-34M + Web Studio GUI.

#![allow(unused)]

#[path = "../00/backend/mod.rs"]
mod backend;
#[path = "../00/cache.rs"]
mod cache;
#[path = "../02/galois_02/mod.rs"]
mod galois_02;
#[path = "../00/model.rs"]
mod model;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    galois_02::run_cli(&args);
}
