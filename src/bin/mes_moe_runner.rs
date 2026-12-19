#![allow(unused)]
#[path = "../00/arch_arena.rs"]
mod arch_arena;
#[path = "../00/backend/mod.rs"]
mod backend;
#[path = "../00/cache.rs"]
mod cache;
#[path = "../00/data.rs"]
mod data;
#[path = "../00/deltastream_v11/mod.rs"]
mod deltastream_v11;
#[path = "../00/mes_moe/mod.rs"]
mod mes_moe;
#[path = "../00/model.rs"]
mod model;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    mes_moe::run_cli(&args);
}
