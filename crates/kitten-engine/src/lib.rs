#![cfg_attr(target_feature = "atomics", feature(stdarch_wasm_atomic_wait))]
// Index loops are the clearer form for the tile kernels; F4 mirrors the SIMD intrinsics' names.
#![allow(clippy::needless_range_loop, clippy::should_implement_trait)]

pub mod model;
pub mod ops;
pub mod par;
pub mod simd;
pub mod weights;

pub use model::{Model, Output, Rng};
pub use weights::Weights;
#[cfg(target_arch = "wasm32")]
pub mod wasm;
