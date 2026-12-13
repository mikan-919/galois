#![allow(unused)]
#[path = "../backend/mod.rs"]
mod backend;
#[path = "../bpe.rs"]
mod bpe;
#[path = "../cache.rs"]
mod cache;
#[path = "../model.rs"]
mod model;
#[path = "../icenet.rs"]
mod icenet;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    icenet::run_cli(&args);
}
