#![allow(unused)]
#[path = "../arch_arena.rs"]
mod arch_arena;
#[path = "../backend/mod.rs"]
mod backend;
#[path = "../cache.rs"]
mod cache;
#[path = "../data.rs"]
mod data;
#[path = "../deltastream_v11.rs"]
mod deltastream_v11;
#[path = "../mes_moe.rs"]
mod mes_moe;
#[path = "../model.rs"]
mod model;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    mes_moe::run_cli(&args);
}
