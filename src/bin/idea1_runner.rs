#![allow(unused)]
#[path = "../backend/mod.rs"]
mod backend;
#[path = "../cache.rs"]
mod cache;
#[path = "../data.rs"]
mod data;
#[path = "../model.rs"]
mod model;
#[path = "../idea1_parasitic_tpr.rs"]
mod idea1_parasitic_tpr;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    idea1_parasitic_tpr::run_cli(&args);
}
