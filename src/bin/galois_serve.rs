#[path = "../00/server/mod.rs"]
mod server;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    server::run_serve_cli(&args);
}
