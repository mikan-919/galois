#![allow(unused)]
#[path = "../backend/mod.rs"]
mod backend;
#[path = "../cache.rs"]
mod cache;
#[path = "../data.rs"]
mod data;
#[path = "../model.rs"]
mod model;
#[path = "../idea5_hnet_ube_factor.rs"]
mod idea5_hnet_ube_factor;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    idea5_hnet_ube_factor::run_cli(&args);
}
