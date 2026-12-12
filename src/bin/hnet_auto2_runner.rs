#![allow(unused)]
#[path = "../backend/mod.rs"]
mod backend;
#[path = "../bpe.rs"]
mod bpe;
#[path = "../cache.rs"]
mod cache;
#[path = "../model.rs"]
mod model;
#[path = "../hnet_auto2.rs"]
mod hnet_auto2;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    hnet_auto2::run_cli(&args);
}
