//! BLAS-accelerated MIMO matrix operations using ndarray.
//!
//! Provides high-performance matrix multiply, Hermitian product, and
//! matrix-vector multiply via BLAS GEMM/GEMV through ndarray's BLAS
//! backend (Accelerate on macOS, OpenBLAS on Linux).

use ndarray::prelude::*;
use ndarray::linalg::general_mat_vec_mul;
use num_complex::Complex64;

/// Build H^H (conjugate-transpose) from H.
fn conj_transpose(channel: &Array2<Complex64>) -> Array2<Complex64> {
    let (m, k) = (channel.nrows(), channel.ncols());
    let mut out = Array2::<Complex64>::zeros((k, m));
    for i in 0..k {
        for j in 0..m {
            out[(i, j)] = channel[(j, i)].conj();
        }
    }
    out
}

/// Compute H^H * H via ndarray BLAS dot product.
pub fn matmul_hh(channel: &Array2<Complex64>) -> Array2<Complex64> {
    let h_h = conj_transpose(channel);
    h_h.dot(channel)
}

/// Compute H * H^H via ndarray BLAS dot product.
pub fn matmul_hh_adj(channel: &Array2<Complex64>) -> Array2<Complex64> {
    let h_h = conj_transpose(channel);
    channel.dot(&h_h)
}

/// Compute H * v via BLAS GEMV.
/// Uses ndarray's general_mat_vec_mul which calls BLAS gemv internally.
pub fn matvec_mul(channel: &Array2<Complex64>, vec: &Array1<Complex64>) -> Array1<Complex64> {
    let m = channel.nrows();
    let mut out = Array1::from_elem(m, Complex64::ZERO);
    general_mat_vec_mul(Complex64::ONE, channel, vec, Complex64::ZERO, &mut out);
    out
}

/// Add sigma^2 * I to matrix in-place.
pub fn diag_add_sigma2(matrix: &mut Array2<Complex64>, sigma2: f64) {
    let dim = matrix.nrows().min(matrix.ncols());
    for i in 0..dim {
        unsafe {
            let elem = matrix.uget_mut((i, i));
            elem.re += sigma2;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::arr2;
    use rand::Rng;
    use rand_distr::{Distribution, Normal};

    fn ref_matmul_hh(channel: &Array2<Complex64>) -> Array2<Complex64> {
        let (m, k) = (channel.nrows(), channel.ncols());
        let mut out = Array2::zeros((k, k));
        for i in 0..k {
            for j in 0..k {
                let mut sum = Complex64::ZERO;
                for r in 0..m {
                    sum += channel[(r, i)].conj() * channel[(r, j)];
                }
                out[(i, j)] = sum;
            }
        }
        out
    }

    fn ref_matmul_hh_adj(channel: &Array2<Complex64>) -> Array2<Complex64> {
        let (m, k) = (channel.nrows(), channel.ncols());
        let mut out = Array2::zeros((m, m));
        for i in 0..m {
            for j in 0..m {
                let mut sum = Complex64::ZERO;
                for c in 0..k {
                    sum += channel[(i, c)] * channel[(j, c)].conj();
                }
                out[(i, j)] = sum;
            }
        }
        out
    }

    fn ref_matvec_mul(channel: &Array2<Complex64>, vec: &Array1<Complex64>) -> Array1<Complex64> {
        let m = channel.nrows();
        let mut out = Array1::zeros(m);
        for i in 0..m {
            let mut sum = Complex64::ZERO;
            for j in 0..vec.len() {
                sum += channel[(i, j)] * vec[j];
            }
            out[i] = sum;
        }
        out
    }

    const TOL: f64 = 1e-8;

    fn max_abs_diff(a: &Array2<Complex64>, b: &Array2<Complex64>) -> f64 {
        assert_eq!(a.shape(), b.shape());
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).norm()).fold(0.0f64, f64::max)
    }

    fn max_abs_diff_vec(a: &Array1<Complex64>, b: &Array1<Complex64>) -> f64 {
        assert_eq!(a.shape(), b.shape());
        a.iter().zip(b.iter()).map(|(x, y)| (x - y).norm()).fold(0.0f64, f64::max)
    }

    fn rand_complex(m: usize, n: usize) -> Array2<Complex64> {
        let mut rng = rand::thread_rng();
        let normal = Normal::new(0.0, 1.0).unwrap();
        let vals: Vec<Complex64> = (0..(m * n) as u64)
            .map(|_| Complex64::new(
                normal.sample(&mut rng),
                normal.sample(&mut rng),
            ))
            .collect();
        Array2::from_shape_vec((m, n), vals).expect("valid shape")
    }

    #[test]
    fn matmul_hh_square() {
        let h = rand_complex(4, 4);
        assert!(max_abs_diff(&matmul_hh(&h), &ref_matmul_hh(&h)) < TOL);
    }

    #[test]
    fn matmul_hh_tall() {
        let h = rand_complex(8, 4);
        assert!(max_abs_diff(&matmul_hh(&h), &ref_matmul_hh(&h)) < TOL);
    }

    #[test]
    fn matmul_hh_wide() {
        let h = rand_complex(4, 8);
        assert!(max_abs_diff(&matmul_hh(&h), &ref_matmul_hh(&h)) < TOL);
    }

    #[test]
    fn matmul_hh_1x1() {
        let h = arr2(&[[Complex64::new(3.0, 4.0)]]);
        assert!(max_abs_diff(&matmul_hh(&h), &arr2(&[[Complex64::new(25.0, 0.0)]])) < TOL);
    }

    #[test]
    fn matmul_hh_odd() {
        let h = rand_complex(5, 7);
        assert!(max_abs_diff(&matmul_hh(&h), &ref_matmul_hh(&h)) < TOL);
    }

    #[test]
    fn matmul_hh_adj_square() {
        let h = rand_complex(4, 4);
        assert!(max_abs_diff(&matmul_hh_adj(&h), &ref_matmul_hh_adj(&h)) < TOL);
    }

    #[test]
    fn matmul_hh_adj_tall() {
        let h = rand_complex(8, 4);
        assert!(max_abs_diff(&matmul_hh_adj(&h), &ref_matmul_hh_adj(&h)) < TOL);
    }

    #[test]
    fn matmul_hh_adj_wide() {
        let h = rand_complex(4, 8);
        assert!(max_abs_diff(&matmul_hh_adj(&h), &ref_matmul_hh_adj(&h)) < TOL);
    }

    #[test]
    fn matmul_hh_adj_1x1() {
        let h = arr2(&[[Complex64::new(3.0, 4.0)]]);
        assert!(max_abs_diff(&matmul_hh_adj(&h), &arr2(&[[Complex64::new(25.0, 0.0)]])) < TOL);
    }

    #[test]
    fn matmul_hh_adj_odd() {
        let h = rand_complex(5, 7);
        assert!(max_abs_diff(&matmul_hh_adj(&h), &ref_matmul_hh_adj(&h)) < TOL);
    }

    #[test]
    fn matvec_mul_basic() {
        // h = [[1, 2], [0, 1]], v = [3, 4]
        // h*v = [1*3+2*4, 0*3+1*4] = [11, 4]
        let h = arr2(&[[Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0)],
                       [Complex64::new(0.0, 1.0), Complex64::new(0.0, 2.0)]]);
        let v = Array1::from_vec(vec![Complex64::new(3.0, 0.0), Complex64::new(4.0, 0.0)]);
        let ours = matvec_mul(&h, &v);
        let expected = Array1::from_vec(vec![Complex64::new(11.0, 0.0), Complex64::new(4.0, 0.0)]);
        let ref_ = ref_matvec_mul(&h, &v);
        // Debug: print actual result
        eprintln!("matvec basic: ours={:?}, ref={:?}, expected={:?}", ours, ref_, expected);
        assert!(max_abs_diff_vec(&ours, &ref_) < TOL, "matvec basic: ours={:?}, ref={:?}", ours, ref_);
    }

    #[test]
    fn matvec_mul_random_tall() {
        let h = rand_complex(8, 4);
        let mut rng = rand::thread_rng();
        let normal = Normal::new(0.0, 1.0).unwrap();
        let v = Array1::from_iter((0..4).map(|_| Complex64::new(
            normal.sample(&mut rng), normal.sample(&mut rng))));
        assert!(max_abs_diff_vec(&matvec_mul(&h, &v), &ref_matvec_mul(&h, &v)) < TOL);
    }

    #[test]
    fn matvec_mul_random_wide() {
        let h = rand_complex(4, 8);
        let mut rng = rand::thread_rng();
        let normal = Normal::new(0.0, 1.0).unwrap();
        let v = Array1::from_iter((0..8).map(|_| Complex64::new(
            normal.sample(&mut rng), normal.sample(&mut rng))));
        assert!(max_abs_diff_vec(&matvec_mul(&h, &v), &ref_matvec_mul(&h, &v)) < TOL);
    }

    #[test]
    fn diag_add_sigma2_basic() {
        let mut m = arr2(&[[Complex64::new(1.0, 2.0), Complex64::new(3.0, 4.0)],
                           [Complex64::new(5.0, 6.0), Complex64::new(7.0, 8.0)]]);
        diag_add_sigma2(&mut m, 0.5);
        assert!((m[(0, 0)].re - 1.5).abs() < TOL);
        assert!((m[(0, 0)].im - 2.0).abs() < TOL);
        assert!((m[(1, 1)].re - 7.5).abs() < TOL);
        assert!((m[(0, 1)].re - 3.0).abs() < TOL);
    }

    #[test]
    fn diag_add_sigma2_rect() {
        let mut m = Array2::zeros((5, 3));
        diag_add_sigma2(&mut m, 2.0);
        for i in 0..3 { assert!((m[(i, i)].re - 2.0).abs() < TOL); }
        for i in 3..5 { assert_eq!(m[(i, 0)].re, 0.0); }
    }

    #[test]
    fn matmul_hh_hermitian() {
        let h = rand_complex(5, 3);
        let result = matmul_hh(&h);
        let conj_t = result.t().map(|c| c.conj());
        assert!(max_abs_diff(&result, &conj_t) < TOL);
    }

    #[test]
    fn matmul_hh_adj_hermitian() {
        let h = rand_complex(5, 3);
        let result = matmul_hh_adj(&h);
        let conj_t = result.t().map(|c| c.conj());
        assert!(max_abs_diff(&result, &conj_t) < TOL);
    }

    #[test]
    fn associativity_hh_matvec() {
        let h = rand_complex(6, 4);
        let mut rng = rand::thread_rng();
        let normal = Normal::new(0.0, 1.0).unwrap();
        let v = Array1::from_iter((0..4).map(|_| Complex64::new(
            normal.sample(&mut rng), normal.sample(&mut rng))));
        let hv = matvec_mul(&h, &v);
        let h_h = conj_transpose(&h);
        let left = matvec_mul(&h_h, &hv);
        let hh = matmul_hh(&h);
        let right = matvec_mul(&hh, &v);
        assert!(max_abs_diff_vec(&left, &right) < TOL);
    }
}
