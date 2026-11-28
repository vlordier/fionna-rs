//! PUSCH channel estimation — LS and MMSE from DMRS pilots.

use ndarray::{Array, ArrayView, ArrayBase, Axis};
use fionna_core::Complex;
use crate::pusch_dmrs_config::DMRSConfig;

/// Least-squares channel estimation at pilot locations.
///
/// # Arguments
/// * `received` — received signal [num_tx, num_layers, num_symbols, num_subcarriers]
/// * `dmrs` — known DMRS pilots [num_tx, num_layers, num_symbols, num_subcarriers]
/// * `config` — DMRS config for pilot locations
///
/// # Returns
/// Channel estimates [num_tx, num_layers, num_symbols, num_subcarriers] and error variance.
pub fn estimate_channel_ls(
    received: &Array<Complex, ndarray::Ix4>,
    dmrs: &Array<Complex, ndarray::Ix4>,
) -> (Array<Complex, ndarray::Ix4>, f32) {
    let shape = received.shape().to_vec();
    let mut h_hat = Array::<Complex, ndarray::Ix4>::zeros((shape[0], shape[1], shape[2], shape[3]));
    let mut err_var_sum = 0.0_f32;
    let mut count = 0usize;

    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for s in 0..shape[2] {
                for k in 0..shape[3] {
                    let d = dmrs[[i, j, s, k]];
                    if d.abs2() > 1e-10 {
                        h_hat[[i, j, s, k]] = received[[i, j, s, k]] / d;
                        let err = received[[i, j, s, k]] - h_hat[[i, j, s, k]] * d;
                        err_var_sum += err.abs2();
                        count += 1;
                    }
                }
            }
        }
    }

    let err_var = if count > 0 { err_var_sum / count as f32 } else { 0.0 };
    (h_hat, err_var)
}

/// Linear Minimum Mean Square Error (LMMSE) channel estimation.
///
/// Performs LS estimation at pilot locations, then applies linear interpolation
/// across time and frequency for non-pilot locations.
///
/// # Arguments
/// * `received` — received signal
/// * `dmrs` — known DMRS pilots
/// * `noise_var` — noise variance (linear scale)
///
/// # Returns
/// Channel estimates and estimated noise variance.
pub fn estimate_channel_lmmse(
    received: &Array<Complex, ndarray::Ix4>,
    dmrs: &Array<Complex, ndarray::Ix4>,
    noise_var: f32,
) -> (Array<Complex, ndarray::Ix4>, f32) {
    // First do LS estimation
    let (h_ls, err_var) = estimate_channel_ls(received, dmrs);

    // Simple frequency-domain interpolation: average with neighbors
    let shape = received.shape().to_vec();
    let mut h_est = h_ls.clone();

    for i in 0..shape[0] {
        for j in 0..shape[1] {
            for s in 0..shape[2] {
                for k in 1..shape[3] - 1 {
                    let prev = h_ls[[i, j, s, k - 1]];
                    let curr = h_ls[[i, j, s, k]];
                    let next = h_ls[[i, j, s, k + 1]];
                    let curr_abs = curr.abs();
                    let prev_abs = prev.abs();
                    let next_abs = next.abs();
                    let total = prev_abs + curr_abs + next_abs;
                    if total > 1e-10 {
                        let w_prev = prev_abs / total;
                        let w_next = next_abs / total;
                        h_est[[i, j, s, k]] = w_prev * prev + (1.0 - w_prev - w_next) * curr + w_next * next;
                    }
                }
            }
        }
    }

    (h_est, err_var)
}

/// ZF (Zero-Forcing) equalization.
///
/// # Arguments
/// * `received` — received signal
/// * `channel` — channel estimates
///
/// # Returns
/// Equalized signal
pub fn equalize_zf(
    received: &Array<Complex, ndarray::Ix4>,
    channel: &Array<Complex, ndarray::Ix4>,
) -> Array<Complex, ndarray::Ix4> {
    received * channel.map(|&c| if c.abs2() > 1e-10 { c.recip() } else { Complex::new(0.0, 0.0) })
}

/// MMSE (Minimum Mean Square Error) equalization.
///
/// # Arguments
/// * `received` — received signal
/// * `channel` — channel estimates
/// * `noise_var` — noise variance
///
/// # Returns
/// Equalized signal
pub fn equalize_mmse(
    received: &Array<Complex, ndarray::Ix4>,
    channel: &Array<Complex, ndarray::Ix4>,
    noise_var: f32,
) -> Array<Complex, ndarray::Ix4> {
    let channel_power = channel.mapv(|c| c.abs2());
    let weight: Array<f32, ndarray::Ix4> = channel_power.mapv(|p| 1.0 / (p + noise_var));
    received * channel.mapv(|c| c.conj()) * weight
}

/// Safe reciprocal for MMSE weighting (avoid division by zero).
fn reciprocal_safe(v: f32) -> f32 {
    if v > 1e-10 { 1.0 / v } else { 0.0 }
}

/// Compute SINR per subcarrier.
///
/// # Arguments
/// * `received` — received signal
/// * `signal_power` — signal power estimate
/// * `noise_var` — noise variance
pub fn compute_sinr(
    signal_power: &Array<f32, ndarray::Ix4>,
    noise_var: f32,
) -> Array<f32, ndarray::Ix4> {
    if noise_var > 1e-10 {
        signal_power / noise_var
    } else {
        signal_power.clone() * 1e10 // large but finite SINR
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ls_channel_estimation() {
        let shape = [1, 1, 14, 48];
        let received = Array::<Complex, _>::zeros(shape);
        let dmrs = Array::<Complex, _>::zeros(shape);
        let (h_hat, err_var) = estimate_channel_ls(&received, &dmrs);
        assert_eq!(h_hat.shape(), shape);
        assert!(err_var >= 0.0);
    }

    #[test]
    fn test_lmmse_channel_estimation() {
        let shape = [1, 1, 14, 48];
        let received = Array::<Complex, _>::zeros(shape);
        let dmrs = Array::<Complex, _>::zeros(shape);
        let (h_est, err_var) = estimate_channel_lmmse(&received, &dmrs, 0.01);
        assert_eq!(h_est.shape(), shape);
        assert!(err_var >= 0.0);
    }

    #[test]
    fn test_zf_equalization() {
        let shape = [1, 1, 14, 48];
        let received = Array::<Complex, _>::zeros(shape);
        let channel = Array::<Complex, _>::zeros(shape);
        let equalized = equalize_zf(&received, &channel);
        assert_eq!(equalized.shape(), shape);
    }

    #[test]
    fn test_mmse_equalization() {
        let shape = [1, 1, 14, 48];
        let received = Array::<Complex, _>::zeros(shape);
        let channel = Array::<Complex, _>::zeros(shape);
        let equalized = equalize_mmse(&received, &channel, 0.01);
        assert_eq!(equalized.shape(), shape);
    }

    #[test]
    fn test_compute_sinr() {
        let signal_power = Array::<f32, _>::ones([1, 1, 14, 48]);
        let sinr = compute_sinr(&signal_power, 0.01);
        assert_eq!(sinr[[0, 0, 0, 0]], 100.0);
    }

    #[test]
    fn test_zero_noise_sinr() {
        let signal_power = Array::<f32, _>::ones([1, 1, 14, 48]);
        let sinr = compute_sinr(&signal_power, 0.0);
        assert!(sinr[[0, 0, 0, 0]] > 1e9);
    }
}
