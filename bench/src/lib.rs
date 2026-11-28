//! Benchmarking and comparison utilities for fionna-rust.
//!
//! Provides speed benchmarks against the Rust PHY pipeline and correctness
//! verification against known-good reference implementations.

pub mod benchmarks;
pub mod verification;
pub mod gpu_bench;

pub use benchmarks::*;
pub use verification::*;
