//! MIMO channel equalization using nalgebra.
//!
//! Implements Linear MMSE, Zero-Forcing, and Matched Filter equalizers.

use nalgebra::DMatrix;
use num_complex::Complex64;

type MatrixC = DMatrix<Complex64>;

/// Compute the LMMSE equalization matrix G (Sionna-compatible).
///
/// With `signal_power = None`, uses the numerically stable form for
/// unit noise covariance: `G = (H^H H + I)^{-1} H^H`.
/// With `signal_power = Some(p)`, uses `G = H^H (H H^H + (σ²/p) I)^{-1}`
/// where `σ²` is the noise power.
pub fn lmmse_matrix(
    channel: &MatrixC,
    signal_power: Option<f64>,
    noise_power: f64,
) -> MatrixC {
    let k = channel.ncols();

    match signal_power {
        None => {
            // Stable form for S = I_K: G = (H^H H + I)^{-1} H^H
            let h_h_h = channel.adjoint() * channel;
            let mut h_h_h_reg = h_h_h.clone();
            for i in 0..k {
                h_h_h_reg[(i, i)] += Complex64::new(1.0, 0.0);
            }
            let chol = h_h_h_reg.cholesky().unwrap();
            chol.inverse() * channel.adjoint()
        }
        Some(p) => {
            let m = channel.nrows();
            let scale = noise_power / p;
            let mut hhs = channel * channel.adjoint();
            for i in 0..m {
                hhs[(i, i)] += Complex64::new(scale, 0.0);
            }
            let chol = hhs.cholesky().unwrap();
            let x = chol.solve(channel);
            x.adjoint()
        }
    }
}

/// Linear MMSE equalizer.
///
/// Matches Sionna's non-whitened `lmmse_equalizer(y, h, s)`:
///
/// ```text
/// x_hat = diag(G H)^{-1} @ G @ y
/// no_eff = mean((1/diag(G H) - 1).real)
/// ```
pub fn lmmse_equalizer(
    received: &MatrixC,
    channel: &MatrixC,
    signal_power: Option<f64>,
    noise_power: f64,
) -> (MatrixC, f64) {
    let g = lmmse_matrix(channel, signal_power, noise_power);
    let gh = &g * channel;

    let k = channel.ncols();
    let mut x_hat = g * received;
    let mut no_eff = 0.0_f64;
    let mut count = 0usize;
    for i in 0..k {
        let d = gh[(i, i)];
        if d.norm() > 1e-12 {
            for j in 0..x_hat.ncols() {
                x_hat[(i, j)] /= d;
            }
            no_eff += (1.0 / d.re - 1.0).max(0.0);
            count += 1;
        }
    }
    if count > 0 {
        no_eff /= count as f64;
    }

    (x_hat, no_eff)
}

/// Zero-Forcing equalizer.
pub fn zf_equalizer(
    received: &MatrixC,
    channel: &MatrixC,
) -> (MatrixC, f64) {
    let m = channel.nrows();
    let k = channel.ncols();

    let h_h_h = channel.adjoint() * channel;
    let chol = h_h_h.cholesky().unwrap();
    let g = chol.inverse() * channel.adjoint();

    let x_hat = &g * received;

    let g_gh = &g * g.adjoint();
    let mut total = 0.0_f64;
    for i in 0..k.min(m) {
        total += g_gh[(i, i)].re;
    }
    let eff_noise = total / k as f64;

    (x_hat, eff_noise)
}

/// Matched Filter equalizer.
pub fn mf_equalizer(
    received: &MatrixC,
    channel: &MatrixC,
) -> (MatrixC, f64) {
    let m = channel.nrows();
    let k = channel.ncols();

    let h_h_h = channel.adjoint() * channel;

    let mut diag_inv = MatrixC::zeros(k, k);
    for i in 0..k {
        let d = h_h_h[(i, i)];
        if d.norm() > 1e-15 {
            diag_inv[(i, i)] = Complex64::new(1.0 / d.re.abs(), 0.0);
        }
    }

    let g = &diag_inv * channel.adjoint();
    let x_hat = &g * received;

    let gh = &g * channel;
    let i_minus_gh = MatrixC::identity(k, k) - &gh;
    let gsg = &g * g.adjoint();

    let mut no_eff = 0.0_f64;
    for i in 0..k.min(m) {
        no_eff += i_minus_gh[(i, i)].norm_sqr() + gsg[(i, i)].re;
    }
    no_eff /= k as f64;

    (x_hat, no_eff)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lmmse_output_dimensions() {
        let h = MatrixC::from_vec(3, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.5),
            Complex64::new(0.5, 0.0), Complex64::new(1.0, 0.0),
            Complex64::new(0.3, 0.3), Complex64::new(0.7, 0.1),
        ]);
        let received = MatrixC::from_vec(3, 1, vec![
            Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0),
        ]);
        let (x_hat, noise) = lmmse_equalizer(&received, &h, None, 0.1);
        assert_eq!(x_hat.nrows(), 2);
        assert_eq!(x_hat.ncols(), 1);
        assert!(noise >= 0.0);
    }

    #[test]
    fn test_zf_removes_channel_effect_on_identity() {
        let h = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0), Complex64::new(1.0, 0.0),
        ]);
        let received = MatrixC::from_vec(2, 1, vec![
            Complex64::new(1.0, 0.5), Complex64::new(2.0, 0.3),
        ]);
        let (x_hat, _) = zf_equalizer(&received, &h);
        assert!((x_hat[(0, 0)].re - 1.0).abs() < 1e-6);
        assert!((x_hat[(1, 0)].re - 2.0).abs() < 1e-6);
    }

    #[test]
    fn test_zf_output_dimensions() {
        let h = MatrixC::from_vec(2, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.3, 0.0),
            Complex64::new(0.3, 0.0), Complex64::new(1.0, 0.0),
        ]);
        let received = MatrixC::from_vec(2, 1, vec![
            Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0),
        ]);
        let (x_hat, noise) = zf_equalizer(&received, &h);
        assert_eq!(x_hat.nrows(), 2);
        assert_eq!(x_hat.ncols(), 1);
        assert!(noise >= 0.0);
    }

    #[test]
    fn test_mf_output_dimensions() {
        let h = MatrixC::from_vec(3, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0),
            Complex64::new(0.5, 0.0), Complex64::new(1.0, 0.0),
            Complex64::new(0.3, 0.0), Complex64::new(0.7, 0.0),
        ]);
        let received = MatrixC::from_vec(3, 1, vec![
            Complex64::new(1.0, 0.0), Complex64::new(2.0, 0.0), Complex64::new(3.0, 0.0),
        ]);
        let (x_hat, noise) = mf_equalizer(&received, &h);
        assert_eq!(x_hat.nrows(), 2);
        assert_eq!(x_hat.ncols(), 1);
        assert!(noise >= 0.0);
    }

    #[test]
    fn test_lmmse_diagonal_channel() {
        let h = MatrixC::from_vec(2, 2, vec![
            Complex64::new(2.0, 0.0), Complex64::new(0.0, 0.0),
            Complex64::new(0.0, 0.0), Complex64::new(3.0, 0.0),
        ]);
        let received = MatrixC::from_vec(2, 1, vec![
            Complex64::new(2.0, 0.0), Complex64::new(6.0, 0.0),
        ]);
        let (x_hat, _) = lmmse_equalizer(&received, &h, Some(1.0), 0.01);
        assert!((x_hat[(0, 0)].re - 1.0).abs() < 0.1);
        assert!((x_hat[(1, 0)].re - 2.0).abs() < 0.1);
    }

    #[test]
    fn test_lmmse_matrix_dimensions() {
        let h = MatrixC::from_vec(3, 2, vec![
            Complex64::new(1.0, 0.0), Complex64::new(0.5, 0.0),
            Complex64::new(0.5, 0.0), Complex64::new(1.0, 0.0),
            Complex64::new(0.3, 0.0), Complex64::new(0.7, 0.0),
        ]);
        let w = lmmse_matrix(&h, Some(1.0), 0.1);
        assert_eq!(w.nrows(), h.ncols());
        assert_eq!(w.ncols(), h.nrows());
    }
}
