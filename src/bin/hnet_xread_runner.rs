#![allow(unused)]
#[path = "../backend/mod.rs"]
mod backend;
#[path = "../bpe.rs"]
mod bpe;
#[path = "../cache.rs"]
mod cache;
#[path = "../model.rs"]
mod model;
#[path = "../hnet_xread.rs"]
mod hnet_xread;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    hnet_xread::run_cli(&args);
}
