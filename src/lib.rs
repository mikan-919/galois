//! Project Galois — Generation-Structured R&D Engine (`backend`, `shared`, `tools`, `00`..`04`, `lfm`, `next`).
//!   - `backend/`: Shared CUDA/CPU tensor primitives (`Buf`, `Rng`, MES-KV, Spin-RoPE, Waterfall ops)
//!   - `shared/` : Zero-dependency utilities (SHA-256, JSON, UTF-8 DFA, Studio IPC/HTTP, GPU queries)
//!   - `tools/`  : Dataset builders, `.safetensors` exporters, and Hugging Face Hub uploaders
//!   - `00/`     : Galois-00 Unified Engine (ICENet v2 x MES-MoE) & Papers I–III, V
//!   - `01/`     : Galois-01 Waterfall Council Swarm & 4-Expert MES-MoE Ladder
//!   - `02/`     : Galois-02 Engine (`ByteWing x Looped Coarse-MoE WordTrunk + JointSparseEngram`) & `RC-Muon` (Paper IV)
//!   - `03/`     : Galois-03 4-Axis Engine (`GOPA` x `Bi-UICE` x `ZBT` x `ARL` + Studio) & `Galois-03a` (IME & `.hcpt`)
//!   - `04/`     : Galois-04 Frozen Engine (`2-Stage ICENet` x `3-Stage Loop Trunk` x `De-ICE` + SFT / Byte-Trie KD / DPO)
//!   - `lfm/`    : Constant-Memory LFM3-MES-KV Inference & OpenAI-Compatible API Server
//!   - `next/`   : Local-only unpublished R&D (`Galois-05`, `Galois-04a`, `MES-Retrofit`, `Iso-Delta-CFL`, `Hourglass`, `ZBT-100M`)

pub mod backend;
pub mod lfm;
#[cfg(galois_has_next)]
pub mod next;
pub mod shared;
pub mod tools;
#[path = "00/mod.rs"]
pub mod v00;
#[path = "01/mod.rs"]
pub mod v01;
#[path = "02/mod.rs"]
pub mod v02;
#[path = "03/mod.rs"]
pub mod v03;
#[path = "04/mod.rs"]
pub mod v04;

#[cfg(galois_has_next)]
pub use next::{galois_04a, hourglass as hourglass_2stage, iso_cfl, mes_retrofit, zbt_100m};
pub use v00::{
    arch_arena, bpe, cache, checkpoint, data, deltastream_v11, engine as galois_00, ffn_grid,
    icenet, infer, mes_kv as mes_paper_bench, mes_moe, model, server, spin_rope, train,
};
pub use v01::{
    chat as waterfall_1m_chat, dpo as galois_waterfall_dpo, mes_moe_ladder as waterfall_mes_moe,
    sft as galois_waterfall_sft, swarm_v2 as galois_waterfall_swarm_v2,
    swarm_v3 as galois_waterfall_swarm_v3, waterfall_1m as galois_waterfall_1m,
};
pub use v02::{galois_02, rc_muon as rc_muon_bench};
pub use v03::{arl, bi_uice, galois_03, galois_03a, gopa, zbt};
pub use v04::galois_04;
