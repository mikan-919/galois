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

#[allow(unused_imports)]
pub(super) use crate::galois_waterfall_1m::WaterfallCouncil1M;

mod kb;
#[allow(unused_imports)]
pub use kb::*;
mod swarm_runtime;
#[allow(unused_imports)]
pub use swarm_runtime::*;
mod repl_web_server;
#[allow(unused_imports)]
pub use repl_web_server::*;
mod web_ui_html;
#[allow(unused_imports)]
pub(crate) use web_ui_html::*;
