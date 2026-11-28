//! MIMO transmit precoding using nalgebra.
//!
//! Implements Regularized Zero-Forcing, Conjugate Beamforming,
//! Grid of Beams, and power normalization.

use nalgebra::DMatrix;
use num_complex::Complex64;

type MatrixC = DMatrix<Complex64>;

/// Compute the Regularized Zero-Forcing (RZF) precoding matrix G.
///
/// G = H^H (H H^H + α I)^{-1}
pub fn rzf_precoding_matrix(channel: &MatrixC, regularization: f64) -> MatrixC {
    let m = channel.nrows();
    let k = channel.ncols();

    let mut a = channel * channel.adjoint();
    for i in 0..m {
        a[(i, i)] += Complex64::new(regularization, 0.0);
    }

    let chol = a.cholesky().unwrap();
    let x = chol.solve(channel);
    let mut precoder = x.adjoint();

    for j in 0..precoder.ncols() {
        let mut norm_sq = 0.0_f64;
        for i in 0..precoder.nrows() {
            norm_sq += precoder[(i, j)].norm_sqr();
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            for i in 0..precoder.nrows() {
                precoder[(i, j)] /= Complex64::new(norm, 0.0);
            }
        }
    }

    precoder
}

/// Compute the Conjugate Beamforming (CBF) precoding matrix G.
pub fn cbf_precoding_matrix(channel: &MatrixC) -> MatrixC {
    let m = channel.nrows();
    let k = channel.ncols();

    let mut precoder = channel.adjoint();
    let n_cols = precoder.ncols();

    for j in 0..n_cols {
        let mut norm_sq = 0.0_f64;
        for i in 0..precoder.nrows() {
            norm_sq += precoder[(i, j)].norm_sqr();
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            for i in 0..precoder.nrows() {
                precoder[(i, j)] /= Complex64::new(norm, 0.0);
            }
        }
    }

    precoder
}

/// RZF precoder: apply precoding to symbol vector.
pub fn rzf_precoder(
    symbols: &MatrixC,
    channel: &MatrixC,
    regularization: f64,
) -> (MatrixC, MatrixC) {
    let g = rzf_precoding_matrix(channel, regularization);
    let x_precoded = &g * symbols;
    (x_precoded, g)
}

/// Compute the DFT Grid of Beams (GoB) codebook for a Uniform Linear Array.
pub fn grid_of_beams_dft_ula(num_antennas: usize, num_beams: usize, spacing: f32) -> MatrixC {
    let n = num_antennas;
    let total_beams = n * num_beams;
    let mut gob = MatrixC::zeros(n, total_beams);

    let scale = (n as f64 * spacing as f64).sqrt();
    let two_pi = 2.0 * std::f64::consts::PI;

    for m in 0..n {
        for k in 0..total_beams {
            let phase = -two_pi * m as f64 * k as f64 / (total_beams as f64 * spacing as f64);
            gob[(m, k)] = Complex64::new(phase.cos(), phase.sin()) / scale;
        }
    }

    gob
}

/// Normalize precoding power per row.
pub fn normalize_precoding_power(precoder: &MatrixC, target_power: f64) -> MatrixC {
    let mut result = precoder.clone();
    let n = precoder.nrows();
    let power_scale = target_power.sqrt();

    for i in 0..n {
        let mut norm_sq = 0.0_f64;
        for j in 0..precoder.ncols() {
            norm_sq += precoder[(i, j)].norm_sqr();
        }
        let norm = norm_sq.sqrt();
        if norm > 1e-12 {
            for j in 0..precoder.ncols() {
                result[(i, j)] = precoder[(i, j)] / Complex64::new(norm, 0.0) * Complex64::new(power_scale, 0.0);
            }
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rzf_precoding_dimensions() {
        let h = MatrixC::from_vec(3, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0),
            Complex64::new(0.3, 0.0), Complex64::new(1.0, 0.0),
            Complex64::new(0.2, 0.0), Complex64::new(0.4, 0.0),
        ]);
        let g = rzf_precoding_matrix(&h, 0.1);
        assert_eq!(g.nrows(), h.ncols());
        assert_eq!(g.ncols(), h.nrows());
    }

    #[test]
    fn test_rzf_column_normalization() {
        let h = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0),
            Complex64::new(0.3, 0.0), Complex64::new(1.0, 0.0),
        ]);
        let g = rzf_precoding_matrix(&h, 0.1);
        for j in 0..g.ncols() {
            let mut norm_sq = 0.0_f64;
            for i in 0..g.nrows() {
                norm_sq += g[(i, j)].norm_sqr();
            }
            assert!((norm_sq - 1.0).abs() < 1e-6);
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

    #[test]
    fn test_cbf_column_normalization() {
        let h = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0),
            Complex64::new(0.3, 0.0), Complex64::new(1.0, 0.0),
        ]);
        let g = cbf_precoding_matrix(&h);
        for j in 0..g.ncols() {
            let mut norm_sq = 0.0_f64;
            for i in 0..g.nrows() {
                norm_sq += g[(i, j)].norm_sqr();
            }
            assert!((norm_sq - 1.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_rzf_precoder() {
        let h = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0),
            Complex64::new(0.3, 0.0), Complex64::new(1.0, 0.0),
        ]);
        let x = MatrixC::from_vec(2, 1, vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0)]);
        let (x_precoded, g) = rzf_precoder(&x, &h, 0.1);
        assert_eq!(x_precoded.nrows(), h.nrows());
        assert_eq!(x_precoded.ncols(), 1);
        assert_eq!(g.nrows(), h.ncols());
        assert_eq!(g.ncols(), h.nrows());
    }

    #[test]
    fn test_grid_of_beams_dft_ula() {
        let gob = grid_of_beams_dft_ula(8, 2, 0.5);
        assert_eq!(gob.nrows(), 8);
        assert_eq!(gob.ncols(), 16);
    }

    #[test]
    fn test_normalize_precoding_power() {
        let precoder = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 1.0), Complex64::new(2.0, 0.0),
            Complex64::new(0.0, 1.0), Complex64::new(1.0, 0.0),
        ]);
        let normalized = normalize_precoding_power(&precoder, 1.0);
        let mut row_power = 0.0_f64;
        for j in 0..normalized.ncols() {
            row_power += normalized[(0, j)].norm_sqr();
        }
        assert!((row_power - 1.0).abs() < 1e-6);
    }
}
