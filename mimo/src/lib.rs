//! Fionna MIMO module — multi-antenna processing for 5G PHY.
//!
//! Implements MIMO signal processing using nalgebra (with BLAS backend for
//! accelerated matrix multiply, Cholesky, LU, SVD, and solve operations).

pub mod utils;
pub mod equalization;
pub mod blas_simd;
pub mod detection;
pub mod precoding;
pub mod stream_management;

pub use stream_management::StreamManagement;
pub use equalization::{lmmse_equalizer, zf_equalizer, mf_equalizer, lmmse_matrix};
pub use detection::{EPDetector, KBestDetector, LinearDetector, MaximumLikelihoodDetector, MMSEPICDetector};
pub use precoding::{rzf_precoding_matrix, cbf_precoding_matrix, rzf_precoder, grid_of_beams_dft_ula, normalize_precoding_power};

#[cfg(test)]
mod tests {
    use super::*;
    use num_complex::Complex64;
    use nalgebra::DMatrix as MatrixC;

    #[test]
    fn test_lmmse_matrix_dimensions() {
        let h = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0),
            Complex64::new(0.5, 0.0), Complex64::new(1.0, 0.0),
        ]);
        let w = lmmse_matrix(&h, None, 0.1);
        assert_eq!(w.nrows(), h.ncols());
        assert_eq!(w.ncols(), h.nrows());
    }

    #[test]
    fn test_zf_identity_channel() {
        let h = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0),
        ]);
        // Sionna semantics (S = I): G = (H^H H + I)^{-1} H^H = 0.5 * I for H = I
        let w = lmmse_matrix(&h, None, 0.1);
        let diag_sum: f64 = (0..w.ncols()).map(|i| w[(i, i)].norm()).sum();
        assert!((diag_sum - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_rzf_precoding_dimensions() {
        let h = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0),
            Complex64::new(0.3, 0.0), Complex64::new(1.0, 0.0),
        ]);
        let g = rzf_precoding_matrix(&h, 0.1);
        assert_eq!(g.nrows(), h.ncols());
        assert_eq!(g.ncols(), h.nrows());
    }

    #[test]
    fn test_complex2real_roundtrip() {
        use crate::utils::{complex2real_vector, real2complex_vector};
        let z = ndarray::Array1::from_vec(vec![Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)]);
        let zr = complex2real_vector(&z);
        let zc = real2complex_vector(&zr);
        for i in 0..z.len() {
            assert!((z[i].re - zc[i].re).abs() < 1e-10);
            assert!((z[i].im - zc[i].im).abs() < 1e-10);
        }
    }

    #[test]
    fn test_cbf_precoding_dimensions() {
        let h = MatrixC::from_vec(2, 3, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0), Complex64::new(0.3, 0.0),
            Complex64::new(0.2, 0.0), Complex64::new(1.0, 0.0), Complex64::new(0.4, 0.0),
        ]);
        let g = cbf_precoding_matrix(&h);
        assert_eq!(g.nrows(), h.ncols());
        assert_eq!(g.ncols(), h.nrows());
    }
}
