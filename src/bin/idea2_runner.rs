#![allow(unused)]
#[path = "../backend/mod.rs"]
mod backend;
#[path = "../cache.rs"]
mod cache;
#[path = "../data.rs"]
mod data;
#[path = "../model.rs"]
mod model;
#[path = "../idea2_stiefel_tucker.rs"]
mod idea2_stiefel_tucker;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    idea2_stiefel_tucker::run_cli(&args);
}
