#![allow(unused)]
#[path = "../00/backend/mod.rs"]
mod backend;
#[path = "../00/bpe.rs"]
mod bpe;
#[path = "../00/cache.rs"]
mod cache;
#[path = "../00/icenet/mod.rs"]
mod icenet;
#[path = "../00/model.rs"]
mod model;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    icenet::run_cli(&args);
}
