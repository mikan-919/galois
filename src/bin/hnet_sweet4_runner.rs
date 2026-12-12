#![allow(unused)]
#[path = "../backend/mod.rs"]
mod backend;
#[path = "../bpe.rs"]
mod bpe;
#[path = "../cache.rs"]
mod cache;
#[path = "../data.rs"]
mod data;
#[path = "../model.rs"]
mod model;
#[path = "../idea2_stiefel_tucker.rs"]
mod idea2_stiefel_tucker;
#[path = "../idea3_hybrid_labor.rs"]
mod idea3_hybrid_labor;
#[path = "../idea4_gatesight_mes.rs"]
mod idea4_gatesight_mes;
#[path = "../idea5_hnet_ube_factor.rs"]
mod idea5_hnet_ube_factor;
#[path = "../hnet_sweet4.rs"]
mod hnet_sweet4;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    hnet_sweet4::run_cli(&args);
}
