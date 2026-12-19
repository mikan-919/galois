//! Zero-Retraining `B = 8 x K = 8` Pure Galois Waterfall Swarm Chat Engine
//! (`--chat` CLI REPL & `--chat-web --port 8082` Browser Studio)
//! using the existing `989,802`-param (`983,658` active < `993,905`) `Waterfall-Council v3.2-1M + ByteCopySpeller` checkpoint!
//!
//! Architecture at Chat Time (100% Identical Computation Graph to Training Waterfall):
//!   - Local Japanese Knowledge & Everyday Conversation Bank (`LocalWaterfallKb`, pure Rust BM25 over char 2-grams & compounds)
//!     automatically populates `Waterfall Seats 1..7` (`j = 1 -> 2 -> ... -> 7` in relevance/recency order) in ~2 ms.
//!   - `B = 8` Parallel Clones of the EXACT SAME `< 1M` model run simultaneously in ONE GPU batch (`n_prem = 64` seats),
//!     sweeping the 3-Site Orthogonal Waterfall (`Stem L0 / Mid L2 / Top L4`, `v_j^\perp` + `q_hop` + `U_j`) + `ByteCopySpellerD`,
//!     and self-rerank by neural log-likelihood + seat-groundedness + clean Japanese grammar.

#[allow(unused_imports)]
pub(super) use std::collections::{HashMap, HashSet};
#[allow(unused_imports)]
pub(super) use std::fs;
#[allow(unused_imports)]
pub(super) use std::io::{self, BufRead, Read, Write};
#[allow(unused_imports)]
pub(super) use std::net::{TcpListener, TcpStream};
#[allow(unused_imports)]
pub(super) use std::path::{Path, PathBuf};
#[allow(unused_imports)]
pub(super) use std::time::{Duration, Instant};

#[cfg(galois_has_next)]
#[allow(unused_imports)]
pub(super) use crate::babelea::epistemic::{default_stats_path_for_cache, SidecarStatsStore};
#[cfg(galois_has_next)]
#[allow(unused_imports)]
pub(super) use crate::babelea::mmap_index::{
    default_cache_path_for_roots, default_max_span_bytes, MappedSpanIndex,
};
#[cfg(galois_has_next)]
#[allow(unused_imports)]
pub(super) use crate::babelea::session_mmu::{MmuConfig, MmuTurnOutput, SessionMmu};
#[cfg(galois_has_next)]
#[allow(unused_imports)]
pub(super) use crate::babelea::span_extract::EpistemicTier;
#[cfg(galois_has_next)]
#[allow(unused_imports)]
pub(super) use crate::babelea::verify::verify_response_claims;

#[cfg(not(galois_has_next))]
#[allow(dead_code)]
mod babelea_fallback {
    use std::path::{Path, PathBuf};

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum EpistemicTier {
        Verified,
        Trap,
    }

    #[derive(Clone, Default)]
    pub struct SidecarStatsStore;

    impl SidecarStatsStore {
        pub fn load_or_default(_p: &Path) -> Self {
            Self
        }
        pub fn save_atomic(&self, _p: &Path) -> std::io::Result<()> {
            Ok(())
        }
    }

    pub fn default_stats_path_for_cache(p: &Path) -> PathBuf {
        p.with_extension("stats.json")
    }

    pub fn default_cache_path_for_roots(_roots: &[PathBuf]) -> PathBuf {
        PathBuf::from("/tmp/galois_wf_babelea_disabled.gidx")
    }

    pub fn default_max_span_bytes() -> usize {
        1600
    }

    #[derive(Default)]
    pub struct SyncStatsStub {
        pub files_total: usize,
        pub spans_total: usize,
        pub elapsed_us: u128,
    }

    pub struct SpanHitStub {
        pub tier: EpistemicTier,
        pub header: String,
    }

    pub struct MappedSpanIndex;

    impl MappedSpanIndex {
        pub fn open_or_sync(
            _roots: &[PathBuf],
            _cache: &Path,
            _max_span: usize,
        ) -> std::io::Result<(Self, SyncStatsStub)> {
            Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                "Babelea next/ module not present",
            ))
        }
        pub fn span_hit_by_id(
            &self,
            _sid: u32,
            _score: f32,
            _res: bool,
            _rank: usize,
        ) -> Option<SpanHitStub> {
            None
        }
        pub fn pread_span_text(&self, _hit: &SpanHitStub) -> std::io::Result<String> {
            Ok(String::new())
        }
    }

    #[derive(Clone, Default)]
    pub struct MmuConfig {
        pub budget_tokens: usize,
        pub min_top_score: f32,
    }

    #[derive(Default)]
    pub struct SearchStatsStub {
        pub elapsed_us: u128,
    }

    #[derive(Default)]
    pub struct MmuTurnOutput {
        pub passthrough: bool,
        pub total_tokens: usize,
        pub resident_tokens: usize,
        pub fleeting_tokens: usize,
        pub prefix_reused: bool,
        pub shared_prefix_bytes: usize,
        pub trap_guards_injected: usize,
        pub search_stats: SearchStatsStub,
        pub selected_span_ids: Vec<u32>,
        pub selected_headers: Vec<String>,
        pub extracted_state_keys: Vec<String>,
        pub paged_spans: Vec<(String, String, bool)>,
        pub resident_prefix_text: String,
        pub fleeting_tail_text: String,
    }

    #[derive(Default)]
    pub struct SessionMmu {
        pub turn_index: u32,
    }

    impl SessionMmu {
        pub fn new() -> Self {
            Self::default()
        }
        pub fn execute_turn(
            &mut self,
            _idx: &MappedSpanIndex,
            _q: &str,
            _st: &[String],
            _pins: &[String],
            _cfg: &MmuConfig,
        ) -> MmuTurnOutput {
            MmuTurnOutput {
                passthrough: true,
                ..Default::default()
            }
        }
        pub fn execute_turn_with_stats(
            &mut self,
            idx: &MappedSpanIndex,
            q: &str,
            st: &[String],
            pins: &[String],
            cfg: &MmuConfig,
            _stats: Option<&mut SidecarStatsStore>,
        ) -> MmuTurnOutput {
            self.execute_turn(idx, q, st, pins, cfg)
        }
        pub fn record_turn_outcome(
            &mut self,
            _stats: &mut SidecarStatsStore,
            _reply: &str,
            _verified: Option<bool>,
        ) -> usize {
            0
        }
    }

    pub struct VerifyReportStub {
        pub passed: bool,
        pub elapsed_us: u128,
        pub repaired_response: String,
        pub violations: Vec<String>,
    }

    pub fn verify_response_claims(
        reply: &str,
        _ev: &[(EpistemicTier, String, String)],
    ) -> VerifyReportStub {
        VerifyReportStub {
            passed: true,
            elapsed_us: 0,
            repaired_response: reply.to_string(),
            violations: Vec::new(),
        }
    }
}

#[cfg(not(galois_has_next))]
#[allow(unused_imports)]
pub(super) use babelea_fallback::*;

#[allow(unused_imports)]
pub(super) use crate::galois_waterfall_1m::WaterfallCouncil1M;

mod kb;
#[allow(unused_imports)]
pub use kb::*;
mod swarm_runtime;
#[allow(unused_imports)]
pub use swarm_runtime::*;
mod repl_web_1;
#[allow(unused_imports)]
pub use repl_web_1::*;
mod repl_web_2;
#[allow(unused_imports)]
pub(crate) use repl_web_2::*;

#[cfg(all(test, galois_has_next))]
mod unit_tests;
