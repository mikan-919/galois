//! Project Galois — Generation-Structured R&D Engine (`00`, `01`, `02`, `next`).
//!   - `00/`  : Galois-00 Unified Engine (ICENet v2 x MES-MoE) & Papers I–III, V
//!   - `01/`  : Galois-01 Waterfall Council Swarm & 4-Expert MES-MoE Ladder
//!   - `02/`  : Galois-02 Public Modules (`RC-Muon` Paper IV Multi-Seed Suite & Fast Kernels)
//!   - `next/`: Local-only R&D (`Galois-02` Trunk, `Galois-03`, Zero-Opt Iso-Delta-CFL, Hourglass, Babelea)

#[cfg(galois_has_next)]
pub mod next;
#[path = "00/mod.rs"]
pub mod v00;
#[path = "01/mod.rs"]
pub mod v01;
#[path = "02/mod.rs"]
pub mod v02;
pub mod lfm;

pub mod backend {
    pub use crate::v00::backend::*;
    pub use crate::v00::spin_rope::ops_baselines::*;
    pub use crate::v01::ops::*;
}

#[cfg(galois_has_next)]
pub use next::{
    babelea, bi_uice, galois_02, galois_03, gopa, hourglass as hourglass_2stage, iso_cfl, zbt,
};
pub use v00::{
    arch_arena, bpe, cache, checkpoint, data, deltastream_v11, engine as galois_00, ffn_grid,
    icenet, infer, mes_kv as mes_paper_bench, mes_moe, model, server, spin_rope, train,
};
pub use v01::{
    chat as waterfall_1m_chat, dpo as galois_waterfall_dpo, mes_moe_ladder as waterfall_mes_moe,
    sft as galois_waterfall_sft, swarm_v2 as galois_waterfall_swarm_v2,
    swarm_v3 as galois_waterfall_swarm_v3, waterfall_1m as galois_waterfall_1m,
};
pub use v02::rc_muon as rc_muon_bench;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() > 1 {
        match args[1].as_str() {
            "help" | "--help" | "-h" => {
                v00::legacy_cli::print_galois_help();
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
            // Galois-02 Public Modules: RC-Muon (Paper IV) & Constant-Memory LFM3 (`galois lfm`)
            "rc-muon-general" | "rc-general" | "rc-muon" => {
                v02::rc_muon::run_cli(&args[2..]);
                return;
            }
            "lfm" | "lfm3" => {
                lfm::run_cli(&args[2..]);
                return;
            }
            // Local-Only `next/` R&D Systems & Unsubmitted Suites
            #[cfg(galois_has_next)]
            "02" | "galois-02" | "g02" | "studio" => {
                if args[1].as_str() == "studio" {
                    let mut fwd = Vec::with_capacity(args.len() - 1);
                    fwd.push("studio".to_string());
                    fwd.extend_from_slice(&args[2..]);
                    next::galois_02::run_cli(&fwd);
                } else {
                    next::galois_02::run_cli(&args[2..]);
                }
                return;
            }
            #[cfg(galois_has_next)]
            "03" | "galois-03" | "g03" => {
                next::galois_03::run_cli(&args[2..]);
                return;
            }
            #[cfg(galois_has_next)]
            "gopa" => {
                next::gopa::run_cli(&args[2..]);
                return;
            }
            #[cfg(galois_has_next)]
            "bi_uice" | "bi-uice" | "biuice" => {
                next::bi_uice::run_cli(&args[2..]);
                return;
            }
            #[cfg(galois_has_next)]
            "zbt" | "zero-bp-titans" => {
                next::zbt::run_cli(&args[2..]);
                return;
            }
            #[cfg(galois_has_next)]
            "iso-cfl" | "iso-ttt" | "zero-opt" => {
                next::iso_cfl::run_cli(&args[2..]);
                return;
            }
            #[cfg(galois_has_next)]
            "hourglass" | "hg" => {
                next::hourglass::run_cli(&args[2..]);
                return;
            }
            #[cfg(galois_has_next)]
            "babelea" => {
                next::babelea::run_cli(&args[2..]);
                return;
            }
            _ => {}
        }
    }
    v00::legacy_cli::run_default_lifting_bench(&args);
}
