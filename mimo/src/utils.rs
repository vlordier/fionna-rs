//! MIMO utility functions using nalgebra for matrix operations.
//!
//! Provides complex-to-real conversions, covariance transformations,
//! channel whitening, and LLR computation utilities.

use nalgebra::DMatrix;
use num_complex::Complex64;
use ndarray::Array1;

type MatrixC = DMatrix<Complex64>;
type MatrixR = DMatrix<f64>;

/// Convert complex vector to real-valued [Re(z), Im(z)] expansion.
pub fn complex2real_vector(z: &Array1<Complex64>) -> Array1<f64> {
    let len = z.len();
    let mut result = Array1::<f64>::zeros(len * 2);
    for i in 0..len {
        result[i] = z[i].re;
        result[len + i] = z[i].im;
    }
    result
}

/// Convert real-valued [Re, Im] back to complex vector.
pub fn real2complex_vector(x: &Array1<f64>) -> Array1<Complex64> {
    let half = x.len() / 2;
    let mut result = Array1::<Complex64>::zeros(half);
    for i in 0..half {
        result[i] = Complex64::new(x[i], x[half + i]);
    }
    result
}

/// Convert complex matrix to real-valued 2M×2K block representation.
///
/// For Z = X + jY, returns [[X, -Y], [Y, X]].
pub fn complex2real_matrix(z: &MatrixC) -> MatrixR {
    let m = z.nrows();
    let k = z.ncols();
    let mut r = MatrixR::zeros(2 * m, 2 * k);

    for i in 0..m {
        for j in 0..k {
            r[(i, j)] = z[(i, j)].re;
            r[(i, k + j)] = -z[(i, j)].im;
            r[(m + i, j)] = z[(i, j)].im;
            r[(m + i, k + j)] = z[(i, j)].re;
        }
    }

    r
}

/// Convert real-valued 2M×2K matrix back to complex M×K matrix.
///
/// For [[X, -Y], [Y, X]], returns X + jY.
pub fn real2complex_matrix(x: &MatrixR) -> MatrixC {
    let m = x.nrows() / 2;
    let k = x.ncols() / 2;
    let mut c = MatrixC::zeros(m, k);

    for i in 0..m {
        for j in 0..k {
            c[(i, j)] = Complex64::new(x[(i, j)], x[(m + i, j)]);
        }
    }

    c
}

/// Convert complex covariance matrix to real-valued equivalent.
///
/// For proper complex random variable, the real covariance is:
/// [[Re(R)/2, -Im(R)/2], [Im(R)/2, Re(R)/2]]
pub fn complex2real_covariance(r: &MatrixC) -> MatrixR {
    let m = r.nrows();
    let mut q = MatrixR::zeros(2 * m, 2 * m);

    for i in 0..m {
        for j in 0..m {
            q[(i, j)] = r[(i, j)].re / 2.0;
            q[(i, m + j)] = -r[(i, j)].im / 2.0;
            q[(m + i, j)] = r[(i, j)].im / 2.0;
            q[(m + i, m + j)] = r[(i, j)].re / 2.0;
        }
    }

    q
}

/// Convert real-valued covariance matrix back to complex form.
pub fn real2complex_covariance(q: &MatrixR) -> MatrixC {
    let m = q.nrows() / 2;
    let mut r = MatrixC::zeros(m, m);

    for i in 0..m {
        for j in 0..m {
            r[(i, j)] = Complex64::new(
                q[(i, j)] + q[(m + i, m + j)],
                q[(m + i, j)] - q[(i, m + j)],
            );
        }
    }

    r
}

/// Convert complex MIMO channel to real-valued equivalent.
pub fn complex2real_channel(
    y: &MatrixC,
    h: &MatrixC,
    s: &MatrixC,
) -> (MatrixC, MatrixC, MatrixC) {
    let yr = real2complex_matrix(&complex2real_matrix(y));
    let hr = real2complex_matrix(&complex2real_matrix(h));
    let sr = real2complex_matrix(&complex2real_covariance(s));
    (yr, hr, sr)
}

/// Convert real-valued MIMO channel back to complex form.
pub fn real2complex_channel(
    yr: &MatrixC,
    hr: &MatrixC,
    sr: &MatrixC,
) -> (MatrixC, MatrixC, MatrixC) {
    let yc = real2complex_matrix(&complex2real_matrix(yr));
    let hc = real2complex_matrix(&complex2real_matrix(hr));
    let sc = real2complex_matrix(&complex2real_covariance(sr));
    (yc, hc, sc)
}

/// Whiten channel by multiplying y and H from the left by S^(-1/2).
pub fn whiten_channel(
    y: &MatrixC,
    h: &MatrixC,
    noise_cov: &MatrixC,
) -> (MatrixC, MatrixC) {
    let m = noise_cov.nrows();
    let chol = noise_cov.clone().cholesky().unwrap();
    let l_inv = chol.inverse();
    let yw = &l_inv * y;
    let hw = &l_inv * h;
    (yw, hw)
}

/// List-based LLR computation from equalized symbols.
pub struct List2LLR {
    pub num_symbols: usize,
}

impl List2LLR {
    /// Compute LLRs from symbol candidates.
    pub fn compute_llr(
        &self,
        symbols: &MatrixC,
        received: &MatrixC,
        channel: &MatrixC,
        noise_var: f64,
    ) -> DMatrix<f64> {
        let num_streams = symbols.ncols();
        let num_bits = (0..).take_while(|&b| 1 << b < self.num_symbols).count();
        let mut llr = DMatrix::zeros(num_streams, num_bits);

        for k in 0..num_streams {
            for b in 0..num_bits {
                let mut sum_0 = 0.0_f64;
                let mut sum_1 = 0.0_f64;

                for p in 0..self.num_symbols {
                    let sym = self.constellation_point(p);
                    let bit = self.bit_at_position(p, b);

                    let residual = &channel.column(k) * sym - &received.column(0);
                    let dist = (&residual.transpose() * &residual)[(0, 0)];

                    let prob = (-dist / (2.0 * noise_var)).exp();

                    if bit == 0 {
                        sum_0 += prob.re;
                    } else {
                        sum_1 += prob.re;
                    }
                }

                let llr_val = if sum_0 > 0.0 && sum_1 > 0.0 {
                    (sum_1 / sum_0).ln()
                } else if sum_1 > 0.0 {
                    10.0
                } else {
                    -10.0
                };

                llr[(k, b)] = llr_val;
            }
        }

        llr
    }

    fn constellation_point(&self, index: usize) -> Complex64 {
        match self.num_symbols {
            4 => {
                let points: [Complex64; 4] = [
                    Complex64::new(1.0, 1.0),
                    Complex64::new(1.0, -1.0),
                    Complex64::new(-1.0, 1.0),
                    Complex64::new(-1.0, -1.0),
                ];
                points[index]
            }
            16 => {
                let levels: [f64; 4] = [-3.0, -1.0, 1.0, 3.0];
                let i_q = index / 4;
                let i_i = index % 4;
                Complex64::new(levels[i_q], levels[i_i])
            }
            _ => Complex64::new(1.0, 0.0),
        }
    }

    fn bit_at_position(&self, point: usize, bit_pos: usize) -> usize {
        match self.num_symbols {
            4 => {
                let gray = point ^ (point >> 1);
                (gray >> bit_pos) & 1
            }
            16 => {
                let gray = point ^ (point >> 1);
                (gray >> bit_pos) & 1
            }
            _ => 0,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_complex2real_vector_roundtrip() {
        let z = Array1::<Complex64>::from_vec(vec![
            Complex64::new(1.0, 2.0),
            Complex64::new(3.0, 4.0),
        ]);
        let zr = complex2real_vector(&z);
        let zc = real2complex_vector(&zr);
        assert!((z[0].re - zc[0].re).abs() < 1e-10);
        assert!((z[0].im - zc[0].im).abs() < 1e-10);
        assert!((z[1].re - zc[1].re).abs() < 1e-10);
        assert!((z[1].im - zc[1].im).abs() < 1e-10);
    }

    #[test]
    fn test_complex2real_matrix_roundtrip() {
        let z = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0),
            Complex64::new(5.0, 6.0), Complex64::new(7.0, 8.0),
        ]);
        let zr = complex2real_matrix(&z);
        let zc = real2complex_matrix(&zr);
        for i in 0..z.nrows() {
            for j in 0..z.ncols() {
                assert!((z[(i, j)].re - zc[(i, j)].re).abs() < 1e-10);
                assert!((z[(i, j)].im - zc[(i, j)].im).abs() < 1e-10);
            }
        }
    }

    #[test]
    fn test_complex2real_covariance_roundtrip() {
        // Create a Hermitian covariance matrix
        let r = MatrixC::from_vec(2, 2, vec![
            Complex64::new(2.0, 0.0), Complex64::new(1.0, 0.5),
            Complex64::new(1.0, -0.5), Complex64::new(3.0, 0.0),
        ]);
        let q = complex2real_covariance(&r);
        let r2 = real2complex_covariance(&q);
        for i in 0..r.nrows() {
            for j in 0..r.ncols() {
                let diff_re = (r[(i, j)].re - r2[(i, j)].re).abs();
                let diff_im = (r[(i, j)].im - r2[(i, j)].im).abs();
                assert!(diff_re < 1e-10, "re mismatch at ({},{}): {} vs {}", i, j, r[(i, j)].re, r2[(i, j)].re);
                assert!(diff_im < 1e-10, "im mismatch at ({},{}): {} vs {}", i, j, r[(i, j)].im, r2[(i, j)].im);
            }
        }
    }

    #[test]
    fn test_whiten_channel_identity_noise() {
        let y = MatrixC::from_vec(2, 1, vec![Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)]);
        let h = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0),
            Complex64::new(0.5, 0.0), Complex64::new(1.0, 0.0),
        ]);
        let s = MatrixC::identity(2, 2);
        let (yw, hw) = whiten_channel(&y, &h, &s);
        assert!((yw[(0, 0)].re - 1.0).abs() < 1e-10);
        assert!((yw[(1, 0)].re - 2.0).abs() < 1e-10);
    }

    #[test]
    fn test_list2llr_dimensions() {
        let list2llr = List2LLR { num_symbols: 4 };
        let symbols = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 1.0), Complex64::new(-1.0, -1.0),
            Complex64::new(1.0, -1.0), Complex64::new(-1.0, 1.0),
        ]);
        let received = MatrixC::from_vec(2, 1, vec![Complex64::new(1.0, 0.0), Complex64::new(0.0, 1.0)]);
        let channel = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0),
            Complex64::new(0.5, 0.0), Complex64::new(1.0, 0.0),
        ]);
        let llr = list2llr.compute_llr(&symbols, &received, &channel, 0.1);
        assert_eq!(llr.ncols(), 2);
        assert_eq!(llr.nrows(), 2);
    }
}
