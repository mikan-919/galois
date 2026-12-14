//! Tensor compute backend (pure-Rust CPU reference & custom CUDA C++ FFI dispatch).

#[cfg(feature = "cuda")]
mod ffi;

mod buf;
mod ops_arena;
mod ops_core;
mod ops_deltastream;
mod ops_experimental;
mod ops_flagship;
mod ops_gdn;
mod ops_gga;
mod ops_mes;
mod ops_spin;

#[cfg(all(test, feature = "cuda"))]
mod arena_tests;
#[cfg(all(test, feature = "cuda"))]
mod gga_tests;
#[cfg(all(test, feature = "cuda"))]
mod mes_kv_tests;

pub use buf::*;
pub use ops_arena::*;
pub use ops_core::*;
pub use ops_deltastream::*;
pub use ops_experimental::*;
pub use ops_flagship::*;
pub use ops_gdn::*;
pub use ops_gga::*;
pub use ops_mes::*;
pub use ops_spin::*;
