//! Small complex matrix helpers (row-major, Vec-backed) for the OFDM crate.
//!
//! Sizes here are small (per-symbol MIMO matrices), so straightforward
//! O(n^3) implementations are fine and keep the crate dependency-free.

use fionna_core::Complex;

pub type Matrix = Vec<Vec<Complex>>;

pub fn mat_zeros(rows: usize, cols: usize) -> Matrix {
    vec![vec![Complex::new(0.0, 0.0); cols]; rows]
}

pub fn mat_identity(n: usize) -> Matrix {
    let mut m = mat_zeros(n, n);
    for i in 0..n {
        m[i][i] = Complex::new(1.0, 0.0);
    }
    m
}

pub fn mat_mat_mul(a: &Matrix, b: &Matrix) -> Matrix {
    let rows = a.len();
    let cols = b[0].len();
    let inner = a[0].len();
    let mut out = mat_zeros(rows, cols);
    for i in 0..rows {
        for k in 0..inner {
            let a_ik = a[i][k];
            if a_ik.is_finite() && (a_ik.abs2() > 0.0) {
                for j in 0..cols {
                    out[i][j] = out[i][j] + a_ik * b[k][j];
                }
            }
        }
    }
    out
}

pub fn mat_adjoint(a: &Matrix) -> Matrix {
    let rows = a.len();
    let cols = a[0].len();
    let mut out = mat_zeros(cols, rows);
    for i in 0..rows {
        for j in 0..cols {
            out[j][i] = a[i][j].conj();
        }
    }
    out
}

pub fn mat_matvec(a: &Matrix, x: &[Complex]) -> Vec<Complex> {
    let mut out = vec![Complex::new(0.0, 0.0); a.len()];
    for i in 0..a.len() {
        let mut sum = Complex::new(0.0, 0.0);
        for j in 0..a[i].len() {
            sum = sum + a[i][j] * x[j];
        }
        out[i] = sum;
    }
    out
}

pub fn mat_vec_mat(x: &[Complex], m: &Matrix) -> Vec<Complex> {
    let cols = m[0].len();
    let mut out = vec![Complex::new(0.0, 0.0); cols];
    for j in 0..cols {
        let mut sum = Complex::new(0.0, 0.0);
        for i in 0..x.len() {
            sum = sum + x[i].conj() * m[i][j];
        }
        out[j] = sum;
    }
    out
}

/// Add alpha * identity to a matrix in place.
pub fn add_alpha_identity(m: &mut Matrix, alpha: f32) {
    let n = m.len();
    for i in 0..n {
        m[i][i] = Complex::new(m[i][i].re + alpha, m[i][i].im);
    }
}

/// Invert a square complex matrix via Gauss-Jordan elimination with partial
/// pivoting. Returns `None` if the matrix is (numerically) singular.
pub fn mat_inverse(a: &Matrix) -> Option<Matrix> {
    let n = a.len();
    assert!(n > 0);
    let mut aug: Vec<Vec<Complex>> = a.iter().map(|r| r.clone()).collect();
    let mut inv = mat_identity(n);

    for col in 0..n {
        // Partial pivot
        let mut pivot_row = col;
        let mut pivot_mag = aug[col][col].abs2();
        for row in col + 1..n {
            let mag = aug[row][col].abs2();
            if mag > pivot_mag {
                pivot_mag = mag;
                pivot_row = row;
            }
        }
        if pivot_mag < 1e-12 {
            return None;
        }
        if pivot_row != col {
            aug.swap(pivot_row, col);
            inv.swap(pivot_row, col);
        }

        // Normalize pivot row
        let d = aug[col][col];
        for j in 0..n {
            aug[col][j] = aug[col][j] / d;
        }
        for j in 0..n {
            inv[col][j] = inv[col][j] / d;
        }

        // Eliminate other rows
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row][col];
            if factor.abs2() < 1e-18 {
                continue;
            }
            for j in 0..n {
                aug[row][j] = aug[row][j] - factor * aug[col][j];
            }
            for j in 0..n {
                inv[row][j] = inv[row][j] - factor * inv[col][j];
            }
        }
    }

    Some(inv)
}

/// Solve A x = b for x (complex). Returns `None` if A is singular.
pub fn mat_solve(a: &Matrix, b: &[Complex]) -> Option<Vec<Complex>> {
    let n = a.len();
    let mut aug: Vec<Vec<Complex>> = Vec::with_capacity(n);
    for i in 0..n {
        let mut row = a[i].clone();
        row.push(b[i]);
        aug.push(row);
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut pivot_mag = aug[col][col].abs2();
        for row in col + 1..n {
            let mag = aug[row][col].abs2();
            if mag > pivot_mag {
                pivot_mag = mag;
                pivot_row = row;
            }
        }
        if pivot_mag < 1e-12 {
            return None;
        }
        if pivot_row != col {
            aug.swap(pivot_row, col);
        }
        let d = aug[col][col];
        for j in col..=n {
            aug[col][j] = aug[col][j] / d;
        }
        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[row][col];
            if factor.abs2() < 1e-18 {
                continue;
            }
            for j in col..=n {
                aug[row][j] = aug[row][j] - factor * aug[col][j];
            }
        }
    }

    let mut x = vec![Complex::new(0.0, 0.0); n];
    for i in 0..n {
        x[i] = aug[i][n];
    }
    Some(x)
}
