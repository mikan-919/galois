mod buf;
#[cfg(feature = "cuda")]
pub(crate) mod ffi;
mod ops_arena;
mod ops_core;
mod ops_deltastream;
mod ops_experimental;
mod ops_galois_00_stream;
mod ops_galois_00_train;
mod ops_gdn;
mod ops_lifting_optim;
mod ops_mes;
mod ops_spin;
pub mod ops_spin_baselines;
pub mod ops_waterfall_primitives;
pub mod ops_waterfall_swarm;
mod rng;

#[cfg(test)]
pub fn cuda_test_lock() -> std::sync::MutexGuard<'static, ()> {
    static LOCK: std::sync::OnceLock<std::sync::Mutex<()>> = std::sync::OnceLock::new();
    LOCK.get_or_init(|| std::sync::Mutex::new(()))
        .lock()
        .unwrap_or_else(|e| e.into_inner())
}

#[cfg(test)]
mod arena_tests;
#[cfg(test)]
mod mes_kv_tests;

pub use buf::*;
pub use ops_arena::*;
pub use ops_core::*;
pub use ops_deltastream::*;
pub use ops_experimental::*;
pub use ops_galois_00_stream::*;
pub use ops_galois_00_train::*;
pub use ops_gdn::*;
pub use ops_lifting_optim::*;
pub use ops_mes::*;
pub use ops_spin::*;
pub use ops_spin_baselines::*;
pub use ops_waterfall_primitives::*;
pub use ops_waterfall_swarm::*;
pub use rng::*;
