//! Unified `galois` CLI entrypoint dispatching to all generations (`00`..`04`, `lfm`, and local `next`).

#[cfg(galois_has_next)]
use galois::next;
use galois::{lfm, tools, v00, v01, v02, v03, v04};

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 {
        match args[1].as_str() {
            "help" | "--help" | "-h" => {
                v00::legacy_cli::print_galois_help();
                return;
            }
            "data" => {
                tools::run_data_cli(&args[2..]);
                return;
            }
            "export" => {
                tools::run_export_cli(&args[2..]);
                return;
            }
            "upload" => {
                tools::run_upload_cli(&args[2..]);
                return;
            }
            // Galois-00 Engine & Papers I–III
            "00" | "galois-00" | "flagship" | "ice-moe" => {
                v00::engine::run_cli(&args[2..]);
                return;
            }
            "chat" => {
                v00::engine::run_chat_cli(&args[2..]);
                return;
            }
            "galois1" | "g1" => {
                v00::engine::run_galois1_arena(&args[2..]);
                return;
            }
            "icenet" | "ice-net" => {
                v00::icenet::run_cli(&args[2..]);
                return;
            }
            "mes-moe" | "mesmoe" => {
                v00::mes_moe::run_cli(&args[2..]);
                return;
            }
            "ds11" | "deltastream" | "deltastream-v11" => {
                v00::deltastream_v11::run_ds11_cli(&args[2..]);
                return;
            }
            "train" => {
                v00::legacy_cli::run_train_cli(&args[2..]);
                return;
            }
            "serve" => {
                v00::server::run_serve_cli(&args[2..]);
                return;
            }
            "generate" => {
                v00::legacy_cli::run_generate_cli(&args[2..]);
                return;
            }
            "infer" => {
                v00::infer::run_infer_cli(&args[2..]);
                return;
            }
            "meskv" => {
                v00::legacy_cli::run_meskv_cli(&args[2..]);
                return;
            }
            "spin-rope" | "spinrope" => {
                v00::spin_rope::run_cli(&args[2..]);
                return;
            }
            // Galois-01 Waterfall Swarm & MES-MoE Ladder
            "01" | "galois-01" | "waterfall-mes-moe" | "wf-mes-moe" => {
                v01::mes_moe_ladder::run_cli(&args[2..]);
                return;
            }
            "waterfall-1m" | "wf-1m" => {
                v01::waterfall_1m::run_cli(&args[2..]);
                return;
            }
            "waterfall-swarm" | "wf-swarm" | "waterfall" => {
                if args[2..].iter().any(|a| a == "--v3-rgb" || a == "--v3") {
                    v01::swarm_v3::run_cli(&args[2..]);
                } else {
                    v01::swarm_v2::run_cli(&args[2..]);
                }
                return;
            }
            "waterfall-swarm-v2" | "wf-swarm-v2" => {
                v01::swarm_v2::run_cli(&args[2..]);
                return;
            }
            "waterfall-swarm-v3" | "wf-swarm-v3" | "wf-v3" => {
                v01::swarm_v3::run_cli(&args[2..]);
                return;
            }
            "waterfall-sft" | "wf-sft" => {
                v01::sft::run_cli(&args[2..]);
                return;
            }
            "waterfall-dpo" | "wf-dpo" => {
                v01::dpo::run_cli(&args[2..]);
                return;
            }
            // Galois-02 Public Engine (`02/`), RC-Muon (Paper IV) & Constant-Memory LFM3 (`galois lfm`)
            "02" | "galois-02" | "g02" | "studio" => {
                if args[1].as_str() == "studio" {
                    let mut fwd = Vec::with_capacity(args.len() - 1);
                    fwd.push("studio".to_string());
                    fwd.extend_from_slice(&args[2..]);
                    v02::galois_02::run_cli(&fwd);
                } else {
                    v02::galois_02::run_cli(&args[2..]);
                }
                return;
            }
            "rc-muon-general" | "rc-general" | "rc-muon" => {
                v02::rc_muon::run_cli(&args[2..]);
                return;
            }
            "lfm" | "lfm3" => {
                lfm::run_cli(&args[2..]);
                return;
            }
            // Galois-03 Public 4-Axis Engine (`03/`), Galois-03a IME & Component Axes
            "03" | "galois-03" | "g03" => {
                v03::galois_03::run_cli(&args[2..]);
                return;
            }
            "03a" | "galois-03a" | "g03a" => {
                v03::galois_03a::run_cli(&args[2..]);
                return;
            }
            "arl" => {
                v03::arl::run_cli(&args[2..]);
                return;
            }
            "gopa" => {
                v03::gopa::run_cli(&args[2..]);
                return;
            }
            "bi_uice" | "bi-uice" | "biuice" => {
                v03::bi_uice::run_cli(&args[2..]);
                return;
            }
            "zbt" | "zero-bp-titans" => {
                #[cfg(galois_has_next)]
                if matches!(
                    args.get(2).map(|s| s.as_str()),
                    Some("arena" | "--arena" | "showdown")
                ) && (args[2..].iter().any(|a| a == "--100m")
                    || args[2..].windows(2).any(|w| {
                        w[0] == "--scale" && matches!(w[1].as_str(), "100m" | "zbt-100m" | "stage1")
                    }))
                {
                    next::zbt_100m::run_cli(&args[2..]);
                    return;
                }
                v03::zbt::run_cli(&args[2..]);
                return;
            }
            // Galois-04 Frozen Generation (`04/`)
            "04" | "galois-04" | "g04" => {
                v04::galois_04::run_cli(&args[2..]);
                return;
            }
            // Local-Only `next/` R&D Systems & Unsubmitted Suites
            #[cfg(galois_has_next)]
            "05" | "galois-05" | "g05" => {
                next::galois_05::run_cli(&args[2..]);
                return;
            }
            #[cfg(galois_has_next)]
            "04a" | "galois-04a" | "g04a" => {
                next::galois_04a::run_cli(&args[2..]);
                return;
            }
            #[cfg(galois_has_next)]
            "mes-retrofit" | "retrofit" => {
                next::mes_retrofit::run_cli(&args[2..]);
                return;
            }
            #[cfg(galois_has_next)]
            "iso-cfl" | "iso-ttt" | "zero-opt" => {
                next::iso_cfl::run_cli(&args[2..]);
                return;
            }
            #[cfg(galois_has_next)]
            "hourglass" | "hg" => {
                if args[2..]
                    .iter()
                    .any(|a| a == "--zero-opt" || a == "--cfl-arena" || a == "--iso-cfl")
                {
                    next::iso_cfl::run_cli(&args[2..]);
                } else {
                    next::hourglass::run_cli(&args[2..]);
                }
                return;
            }
            _ => {}
        }
    }
    v00::legacy_cli::run_default_lifting_bench(&args);
}
