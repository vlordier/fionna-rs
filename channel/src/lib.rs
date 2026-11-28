//! Fionna channel module — 5G PHY channel models.
//!
//! - **AWGN** — Additive White Gaussian Noise
//! - **Flat Fading** — Frequency-flat Rayleigh fading
//! - **Rayleigh Block Fading** — Block-fading with constant gain per block
//! - **Time Channel** — Time-varying channel with random delays
//! - **OFDM Channel** — Per-subcarrier channel response
//! - **3GPP TR 38.901** — TDL and CDL tapped delay line / cluster delay line models

pub mod simd;

use fionna_core::Complex;
use ndarray::Array;

/// 2-D array alias: `[rows, cols]` matrix of complex values.
pub type ComplexMatrix = Array<Complex, ndarray::Ix2>;

/// 3-D array alias: `[batch, rows, cols]` tensor of complex values.
pub type ComplexTensor3 = Array<Complex, ndarray::Ix3>;

/// 4-D array alias: `[batch, dim0, dim1, dim2]` tensor of complex values.
pub type ComplexTensor4 = Array<Complex, ndarray::Ix4>;

pub mod awgn;
pub mod flat_fading_channel;
pub mod rayleigh_block_fading;
pub mod ofdm_channel;
pub mod time_channel;
pub mod tr38901;
pub mod utils;

pub use awgn::AWGN;
pub use flat_fading_channel::{
    ApplyFlatFadingChannel, FlatFadingChannel, GenerateFlatFadingChannel,
};
pub use rayleigh_block_fading::RayleighBlockFading;
pub use ofdm_channel::OFDMChannel;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_type_aliases() {
        let m = ComplexMatrix::zeros((3, 4));
        assert_eq!(m.shape(), &[3, 4]);

        let t3 = ComplexTensor3::zeros((2, 3, 4));
        assert_eq!(t3.shape(), &[2, 3, 4]);

        let t4 = ComplexTensor4::zeros((1, 2, 3, 4));
        assert_eq!(t4.shape(), &[1, 2, 3, 4]);
    }
}
