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
#[path = "../idea2_stiefel_tucker.rs"]
mod idea2_stiefel_tucker;
#[path = "../idea3_hybrid_labor.rs"]
mod idea3_hybrid_labor;
#[path = "../idea4_gatesight_mes.rs"]
mod idea4_gatesight_mes;
#[path = "../idea5_hnet_ube_factor.rs"]
mod idea5_hnet_ube_factor;
#[path = "../omega_core.rs"]
mod omega_core;
#[path = "../galois_omega.rs"]
mod galois_omega;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    galois_omega::run_cli(&args);
}
