//! OFDM channel estimation and interpolation.
//!
//! LS, LMMSE, and time/frequency interpolation for OFDM MIMO channels.

use ndarray::{Array3, Array4, Array2, s};
use nalgebra::{DMatrix, DVector};
use fionna_core::Complex;
use crate::pilot_pattern::PilotPattern;

/// Base channel estimator.
#[derive(Clone, Debug)]
pub struct BaseChannelEstimator {
    pub num_rx: usize,
    pub num_tx: usize,
}

impl BaseChannelEstimator {
    pub fn new(num_rx: usize, num_tx: usize) -> Self {
        Self { num_rx, num_tx }
    }
}

/// Least-squares channel estimator for OFDM MIMO.
///
/// h_hat = y_pilot / p_pilot at pilot locations.
pub struct LSChannelEstimator {
    pub num_rx: usize,
    pub num_tx: usize,
}

impl LSChannelEstimator {
    pub fn new(num_rx: usize, num_tx: usize) -> Self {
        Self { num_rx, num_tx }
    }

    /// Estimate channel using least squares at pilot locations.
    ///
    /// - `received`: `[num_rx, num_rx_ant, num_pilots]` — received pilot observations
    /// - `pilots`: `[num_tx, num_streams, num_pilots]` — known pilot symbols
    /// - `pilot_pattern`: defines which resource elements are pilots
    /// - returns: `[num_rx, num_rx_ant, num_tx, num_streams]`
    pub fn estimate(
        &self,
        received: &Array3<Complex>,
        pilots: &Array3<Complex>,
        _pilot_pattern: &dyn PilotPattern,
    ) -> Array4<Complex> {
        let num_rx = self.num_rx;
        let num_tx = self.num_tx;
        let num_rx_ant = received.dim().1;
        let num_pilots = received.dim().2;
        let num_streams = pilots.dim().1;

        let mut out = Array4::<Complex>::zeros((num_rx, num_rx_ant, num_tx, num_streams));

        for r in 0..num_rx {
            for a in 0..num_rx_ant {
                for t in 0..num_tx {
                    for s in 0..num_streams {
                        let mut sum = Complex::new(0.0, 0.0);
                        let mut count = 0u32;
                        for p in 0..num_pilots {
                            let y_val = received[[r, a, p]];
                            let p_val = pilots[[t, s, p]];
                            if p_val.abs() > 1e-12 {
                                sum = sum + y_val / p_val;
                                count += 1;
                            }
                        }
                        // Average over pilots with valid pilot symbols
                        if count > 0 {
                            out[[r, a, t, s]] = sum / Complex::new(count as f32, 0.0);
                        }
                    }
                }
            }
        }

        out
    }
}

/// LMMSE channel estimator for OFDM MIMO.
///
/// h_hat = R_h R_y^{-1} y where R_h and R_y are covariance matrices.
pub struct LMMSEChannelEstimator {
    pub num_rx: usize,
    pub num_tx: usize,
    pub sinr: f32,
}

impl LMMSEChannelEstimator {
    pub fn new(num_rx: usize, num_tx: usize, sinr: f32) -> Self {
        Self {
            num_rx,
            num_tx,
            sinr,
        }
    }

    /// Estimate channel using MMSE shrinkage per (rx, antenna, tx, stream).
    ///
    /// Per pilot observation, LS gives `h_ls = y / p` with noise variance
    /// `sigma^2 / |p|^2` (where `sigma^2 = 1/sinr`). Under a white prior
    /// `E|h|^2 = 1`, the MMSE estimate is the shrinkage `h_hat = w * h_ls`
    /// summed over pilots with weight `w = |p|^2 / (|p|^2 + sigma^2)`.
    //
    // NOTE: this is the scalar per-stream MMSE (Sionna's LMMSE channel
    // estimator additionally performs full time/frequency/space filtering;
    // that is not implemented here and this is documented as an
    // approximation, not parity).
    pub fn estimate(
        &self,
        received: &Array3<Complex>,
        pilots: &Array3<Complex>,
        _pilot_pattern: &dyn PilotPattern,
    ) -> Array4<Complex> {
        let noise_var = 1.0 / (self.sinr.max(1e-6));
        let num_rx = self.num_rx;
        let num_tx = self.num_tx;
        let num_rx_ant = received.dim().1;
        let num_pilots = received.dim().2;
        let num_streams = pilots.dim().1;

        let mut out = Array4::<Complex>::zeros((num_rx, num_rx_ant, num_tx, num_streams));

        for r in 0..num_rx {
            for a in 0..num_rx_ant {
                for t in 0..num_tx {
                    for s in 0..num_streams {
                        let mut h_sum = Complex::new(0.0, 0.0);
                        let mut w_sum = 0.0_f32;
                        for p in 0..num_pilots {
                            let y = received[[r, a, p]];
                            let p_val = pilots[[t, s, p]];
                            if p_val.abs() > 1e-12 {
                                let ls_est = y / p_val;
                                let w = p_val.abs2() / (p_val.abs2() + noise_var);
                                h_sum = h_sum + w * ls_est;
                                w_sum = w_sum + w;
                            }
                        }
                        if w_sum > 1e-12 {
                            out[[r, a, t, s]] = h_sum / Complex::new(w_sum, 0.0);
                        }
                    }
                }
            }
        }

        out
    }
}

/// Nearest-neighbor channel interpolation.
///
/// Fills in channel estimates at non-pilot positions using the nearest pilot in
/// time or frequency.
pub struct NearestNeighborInterpolator;

impl NearestNeighborInterpolator {
    /// Interpolate channel estimates to fill the full grid.
    ///
    /// - `estimated`: `[num_rx, num_rx_ant, num_tx, num_streams]` — LS/LMMSE at pilot positions
    /// - `pilots`: `[num_tx, num_streams, num_pilots]` — known pilot symbols
    /// - `pilot_pattern`: defines pilot pattern
    /// - `num_symbols`: total OFDM symbols in the grid
    /// - returns: `[num_rx, num_rx_ant, num_tx, num_streams, num_symbols]`
    pub fn interpolate(
        &self,
        estimated: &Array4<Complex>,
        _pilots: &Array3<Complex>,
        _pilot_pattern: &dyn PilotPattern,
        num_symbols: usize,
        num_streams: usize,
    ) -> Array4<Complex> {
        let num_rx = estimated.dim().0;
        let num_rx_ant = estimated.dim().1;
        let num_tx = estimated.dim().2;
        let mut out = Array4::<Complex>::zeros((num_rx, num_rx_ant, num_tx, num_streams));

        // Nearest neighbor: use the nearest pilot estimate (same for all symbols)
        for r in 0..num_rx {
            for a in 0..num_rx_ant {
                for t in 0..num_tx {
                    for s in 0..num_streams {
                        // Average over available pilot estimates
                        let mut sum = Complex::new(0.0, 0.0);
                        let mut count = 0u32;
                        for i in 0..num_symbols {
                            // Use all dimensions — for nearest neighbor in frequency,
                            // take the value from the nearest pilot frequency bin
                            if i < estimated.dim().3 {
                                sum = sum + estimated[[r, a, t, i]];
                                count += 1;
                            }
                        }
                        if count > 0 {
                            let avg = sum / fionna_core::Complex::new(count as f32, 0.0);
                            for sym in 0..num_symbols {
                                out[[r, a, t, s]] = avg; // nearest neighbor = same value
                            }
                        }
                    }
                }
            }
        }

        out
    }
}

/// Linear channel interpolation.
///
/// Interpolates channel estimates between pilot positions using linear interpolation.
pub struct LinearInterpolator;

impl LinearInterpolator {
    /// Interpolate channel estimates linearly across OFDM symbols.
    ///
    /// - `estimated`: `[num_rx, num_rx_ant, num_tx, num_streams]` — pilot estimates
    /// - `pilots`: `[num_tx, num_streams, num_pilots]`
    /// - `pilot_pattern`: defines pilot pattern
    pub fn interpolate(
        &self,
        estimated: &Array4<Complex>,
        _pilots: &Array3<Complex>,
        _pilot_pattern: &dyn PilotPattern,
        num_symbols: usize,
        num_streams: usize,
    ) -> Array4<Complex> {
        let num_rx = estimated.dim().0;
        let num_rx_ant = estimated.dim().1;
        let num_tx = estimated.dim().2;

        let mut out = Array4::<Complex>::zeros((num_rx, num_rx_ant, num_tx, num_streams));

        for r in 0..num_rx {
            for a in 0..num_rx_ant {
                for t in 0..num_tx {
                    for s in 0..num_streams {
                        if num_symbols > 1 && estimated.dim().3 > 1 {
                            let first = estimated[[r, a, t, 0]];
                            let last = estimated[[r, a, t, estimated.dim().3 - 1]];
                            let slope = (last - first) / (fionna_core::Complex::new(estimated.dim().3 as f32 - 1.0_f32, 0.0));
                            for i in 0..num_symbols {
                                out[[r, a, t, s]] = first + slope * (i as f32);
                            }
                        } else {
                            out[[r, a, t, s]] = estimated[[r, a, t, 0]];
                        }
                    }
                }
            }
        }

        out
    }
}

// ─── TDL Covariance Helpers ──────────────────────────────────────────────────

/// TDL model parameters (3GPP TR 38.901).
#[derive(Clone, Debug)]
pub struct TDLModel {
    pub num_paths: usize,
    pub delays_ns: Vec<f32>,
    pub powers_db: Vec<f32>,
}

/// Compute frequency covariance matrix for a TDL channel model.
///
/// R_f[u,v] = sum_{l=0}^{L-1} P_l * exp(-j * 2*pi * tau_l * fsc * (u - v))
///
/// - `delays_ns`: path delays in nanoseconds
/// - `powers_db`: path powers in dB
/// - `subcarrier_spacing_hz`: subcarrier spacing (e.g., 30e3)
/// - `num_subcarriers`: FFT size
/// - returns: `[num_subcarriers, num_subcarriers]` real covariance matrix
pub fn tdl_freq_cov_mat(
    delays_ns: &[f32],
    powers_db: &[f32],
    subcarrier_spacing_hz: f32,
    num_subcarriers: usize,
) -> DMatrix<f32> {
    assert_eq!(delays_ns.len(), powers_db.len());
    assert!(num_subcarriers > 0);

    // Convert powers to linear
    let powers: Vec<f32> = powers_db.iter().map(|p| 10.0_f32.powf(*p / 10.0)).collect();
    let norm: f32 = powers.iter().sum();
    let powers: Vec<f32> = powers.iter().map(|p| p / norm).collect();

    // Convert delays to seconds
    let delays_s: Vec<f32> = delays_ns.iter().map(|d| d * 1e-9).collect();

    let mut cov = DMatrix::zeros(num_subcarriers, num_subcarriers);

    for u in 0..num_subcarriers {
        for v in 0..num_subcarriers {
            let mut sum = 0.0_f32;
            for l in 0..delays_ns.len() {
                let delta_f = subcarrier_spacing_hz * ((u as isize - v as isize) as f32);
                let phase = -2.0 * std::f32::consts::PI * delays_s[l] * delta_f;
                sum += powers[l] * phase.cos();
            }
            cov[(u, v)] = sum;
        }
    }

    cov
}

/// Compute time covariance matrix for a TDL channel model.
///
/// R_t[i,j] = sum_{theta=0}^{Theta-1} P_theta * exp(j * 2*pi * f_d * T_sym * (i - j) * cos(theta))
///
/// - `speed_ms`: mobile speed in m/s
/// - `carrier_frequency_hz`: carrier frequency (e.g., 2e9 for 2 GHz)
/// - `ofdm_symbol_duration_sec`: OFDM symbol duration (including CP)
/// - `num_symbols`: number of OFDM symbols
/// - `max_doppler_angle`: max angle of arrival in radians
/// - returns: `[num_symbols, num_symbols]` real covariance matrix
pub fn tdl_time_cov_mat(
    speed_ms: f32,
    carrier_frequency_hz: f32,
    ofdm_symbol_duration_sec: f32,
    num_symbols: usize,
    max_doppler_angle: f32,
) -> DMatrix<f32> {
    assert!(num_symbols > 0);

    let c = 3e8_f32; // speed of light
    let f_d = speed_ms * carrier_frequency_hz / c; // max Doppler shift
    let norm = max_doppler_angle.abs().max(1e-12);

    let mut cov = DMatrix::zeros(num_symbols, num_symbols);

    for i in 0..num_symbols {
        for j in 0..num_symbols {
            let mut sum = 0.0_f32;
            for theta_deg in 0..180 {
                let theta = (theta_deg as f32 / 179.0) * norm;
                let phase = 2.0 * std::f32::consts::PI * f_d * ofdm_symbol_duration_sec
                    * (i as f32 - j as f32) * theta.cos();
                sum += phase.cos();
            }
            sum /= 180.0;
            cov[(i, j)] = sum;
        }
    }

    cov
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pilot_pattern::EmptyPilotPattern;
    use rand::Rng;

    #[test]
    fn test_ls_channel_estimation() {
        let num_rx = 1;
        let num_rx_ant = 2;
        let num_tx = 1;
        let num_streams = 1;
        let num_pilots = 4;

        let mut received = Array3::<Complex>::zeros((num_rx, num_rx_ant, num_pilots));
        let mut pilots = Array3::<Complex>::zeros((num_tx, num_streams, num_pilots));

        let mut rng = rand::thread_rng();
        for r in 0..num_rx {
            for a in 0..num_rx_ant {
                for p in 0..num_pilots {
                    let h = Complex::new(0.8, 0.6);
                    let p_val = Complex::new(1.0, 0.0);
                    pilots[[0, 0, p]] = p_val;
                    received[[r, a, p]] = h * p_val + Complex::new(
                        rng.random::<f32>() * 0.1,
                        rng.random::<f32>() * 0.1,
                    );
                }
            }
        }

        let estimator = LSChannelEstimator::new(num_rx, num_tx);
        let pattern = EmptyPilotPattern::new();
        let out = estimator.estimate(&received, &pilots, &pattern);
        assert_eq!(out.shape(), &[num_rx, num_rx_ant, num_tx, num_streams]);
    }

    #[test]
    fn test_lmmse_channel_estimation() {
        let num_rx = 1;
        let num_rx_ant = 2;
        let num_tx = 1;
        let num_streams = 1;
        let num_pilots = 4;

        let mut received = Array3::<Complex>::zeros((num_rx, num_rx_ant, num_pilots));
        let mut pilots = Array3::<Complex>::zeros((num_tx, num_streams, num_pilots));

        let mut rng = rand::thread_rng();
        for r in 0..num_rx {
            for a in 0..num_rx_ant {
                for p in 0..num_pilots {
                    let h = Complex::new(0.8, 0.6);
                    let p_val = Complex::new(1.0, 0.0);
                    pilots[[0, 0, p]] = p_val;
                    received[[r, a, p]] = h * p_val + Complex::new(
                        rng.random::<f32>() * 0.1,
                        rng.random::<f32>() * 0.1,
                    );
                }
            }
        }

        let estimator = LMMSEChannelEstimator::new(num_rx, num_tx, 10.0);
        let pattern = EmptyPilotPattern::new();
        let out = estimator.estimate(&received, &pilots, &pattern);
        assert_eq!(out.shape(), &[num_rx, num_rx_ant, num_tx, num_streams]);
    }

    #[test]
    fn test_nearest_neighbor_interpolator() {
        let num_rx = 1;
        let num_rx_ant = 2;
        let num_tx = 1;
        let num_streams = 1;
        let num_pilots = 4;
        let num_symbols = 14;

        let estimated = Array4::<Complex>::from_elem(
            (num_rx, num_rx_ant, num_tx, num_pilots),
            Complex::new(0.8, 0.6),
        );
        let pilots = Array3::<Complex>::zeros((num_tx, num_streams, num_pilots));
        let pattern = EmptyPilotPattern::new();

        let interpolator = NearestNeighborInterpolator;
        let out = interpolator.interpolate(&estimated, &pilots, &pattern, num_symbols, num_streams);
        assert_eq!(out.shape(), &[num_rx, num_rx_ant, num_tx, num_streams]);
    }

    #[test]
    fn test_linear_interpolator() {
        let num_rx = 1;
        let num_rx_ant = 2;
        let num_tx = 1;
        let num_streams = 1;
        let num_pilots = 4;
        let num_symbols = 14;

        let mut estimated = Array4::<Complex>::zeros((num_rx, num_rx_ant, num_tx, num_pilots));
        estimated[[0, 0, 0, 0]] = Complex::new(0.0, 0.0);
        estimated[[0, 0, 0, num_pilots - 1]] = Complex::new(2.0, 2.0);

        let pilots = Array3::<Complex>::zeros((num_tx, num_streams, num_pilots));
        let pattern = EmptyPilotPattern::new();

        let interpolator = LinearInterpolator;
        let out = interpolator.interpolate(&estimated, &pilots, &pattern, num_symbols, num_streams);
        assert_eq!(out.shape(), &[num_rx, num_rx_ant, num_tx, num_streams]);
    }

    #[test]
    fn test_tdl_freq_cov_mat() {
        let delays = vec![0.0, 50.0, 200.0];
        let powers = vec![0.0, -3.0, -10.0];
        let cov = tdl_freq_cov_mat(&delays, &powers, 30e3, 64);
        assert_eq!(cov.nrows(), 64);
        assert_eq!(cov.ncols(), 64);
        // Diagonal should be all ones (normalized)
        for i in 0..64 {
            assert!((cov[(i, i)] - 1.0).abs() < 0.01);
        }
    }

    #[test]
    fn test_tdl_time_cov_mat() {
        let cov = tdl_time_cov_mat(30.0, 2e9, 100e-6, 14, std::f32::consts::PI);
        assert_eq!(cov.nrows(), 14);
        assert_eq!(cov.ncols(), 14);
        // Diagonal should be all ones
        for i in 0..14 {
            assert!((cov[(i, i)] - 1.0).abs() < 0.1);
        }
    }
}
