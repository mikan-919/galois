#![allow(unused)]
#[path = "../backend/mod.rs"]
mod backend;
#[path = "../bpe.rs"]
mod bpe;
#[path = "../cache.rs"]
mod cache;
#[path = "../model.rs"]
mod model;
#[path = "../galois_flagship.rs"]
mod galois_flagship;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    galois_flagship::run_cli(&args);
}
