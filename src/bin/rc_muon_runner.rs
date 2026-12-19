#![allow(unused)]
#[path = "../00/backend/mod.rs"]
mod backend;
#[path = "../00/cache.rs"]
mod cache;
#[path = "../00/model.rs"]
mod model;
#[path = "../02/rc_muon/mod.rs"]
mod rc_muon;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    rc_muon::run_cli(&args);
}
