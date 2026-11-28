//! fionna-signal: Signal processing primitives for 5G PHY.
//!
//! Provides FFT/IFFT, window functions, pulse-shaping filters,
//! and upsampling/downsampling.

pub mod utils;
pub mod window;
pub mod filter;
pub mod upsampling;
pub mod downsampling;
pub mod simd;

pub use utils::{convolve, fft, ifft, empirical_psd, empirical_aclr};
pub use window::{Window, HannWindow, HammingWindow, CustomWindow, BlackmanWindow};
pub use filter::{Filter, FilterWindow, RaisedCosineFilter, RootRaisedCosineFilter, CustomFilter, SincFilter};
pub use upsampling::Upsampling;
pub use downsampling::Downsampling;
