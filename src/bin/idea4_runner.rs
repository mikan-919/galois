#![allow(unused)]
#[path = "../backend/mod.rs"]
mod backend;
#[path = "../cache.rs"]
mod cache;
#[path = "../data.rs"]
mod data;
#[path = "../model.rs"]
mod model;
#[path = "../idea4_gatesight_mes.rs"]
mod idea4_gatesight_mes;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    idea4_gatesight_mes::run_cli(&args);
}
