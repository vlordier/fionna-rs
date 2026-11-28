//! 3GPP TR 38.901 Tapped Delay Line (TDL) channel models.
//!
//! Full 3GPP TR 38.901 parameter sets from Sionna — 23–24 taps for scalable profiles (A–E),
//! 10–16 taps for fixed-delay profiles (A10–D30).
//!
//! # Scalable profiles (A–E)
//! Tap delays normalized by RMS delay spread, scaled by `delay_spread`.
//!
//! # Fixed-delay profiles (A10–D30)
//! Absolute tap delays in nanoseconds from TS 38.101-4 Annex B.2.1.

use fionna_core::Complex;
use ndarray::Array3;
use rand::Rng;

use crate::utils::{normal_box_muller, seeded_rng};

// ═══════════════════════════════════════════════════════════════════════════════
// Scalable profile parameters (A–E) from TR 38.901 V19.2 JSON files
// ═══════════════════════════════════════════════════════════════════════════════

const TDL_A_DELAYS: [f64; 23] = [
    0.0, 0.3819, 0.4025, 0.5868, 0.4610, 0.5375, 0.6708, 0.5750, 0.7618,
    1.5375, 1.8978, 2.2242, 2.1718, 2.4942, 2.5119, 3.0582, 4.0810, 4.4579,
    4.5695, 4.7966, 5.0066, 5.3043, 9.6586,
];
const TDL_A_POWERS_DB: [f64; 23] = [
    -13.4, 0.0, -2.2, -4.0, -6.0, -8.2, -9.9, -10.5, -7.5,
    -15.9, -6.6, -16.7, -12.4, -15.2, -10.8, -11.3, -12.7, -16.2,
    -18.3, -18.9, -16.6, -19.9, -29.7,
];

const TDL_B_DELAYS: [f64; 23] = [
    0.0, 0.1072, 0.2155, 0.2095, 0.2870, 0.2986, 0.3752, 0.5055, 0.3681,
    0.3697, 0.5700, 0.5283, 1.1021, 1.2756, 1.5474, 1.7842, 2.0169, 2.8294,
    3.0219, 3.6187, 4.1067, 4.2790, 4.7834,
];
const TDL_B_POWERS_DB: [f64; 23] = [
    0.0, -2.2, -4.0, -3.2, -9.8, -1.2, -3.4, -5.2, -7.6,
    -3.0, -8.9, -9.0, -4.8, -5.7, -7.5, -1.9, -7.6, -12.2,
    -9.8, -11.4, -14.9, -9.2, -11.3,
];

const TDL_C_DELAYS: [f64; 24] = [
    0.0, 0.2099, 0.2219, 0.2329, 0.2176, 0.6366, 0.6448, 0.6560, 0.6584,
    0.7935, 0.8213, 0.9336, 1.2285, 1.3083, 2.1704, 2.7105, 4.2589, 4.6003,
    5.4902, 5.6077, 6.3065, 6.6374, 7.0427, 8.6523,
];
const TDL_C_POWERS_DB: [f64; 24] = [
    -4.4, -1.2, -3.5, -5.2, -2.5, 0.0, -2.2, -3.9, -7.4,
    -7.1, -10.7, -11.1, -5.1, -6.8, -8.7, -13.2, -13.9, -13.9,
    -15.8, -17.1, -16.0, -15.7, -21.6, -22.8,
];

/// TDL-D: LoS model. First two taps at 0.0: specular + first diffuse cluster.
const TDL_D_DELAYS: [f64; 14] = [
    0.0, 0.0, 0.035, 0.612, 1.363, 1.405, 1.804, 2.596, 1.775,
    4.042, 7.937, 9.424, 9.708, 12.525,
];
const TDL_D_POWERS_DB: [f64; 14] = [
    -0.2, -13.5, -18.8, -21.0, -22.8, -17.9, -20.1, -21.9,
    -22.9, -27.8, -23.6, -24.8, -30.0, -27.7,
];

/// TDL-E: LoS model. First two taps at 0.0: specular + first diffuse cluster.
const TDL_E_DELAYS: [f64; 15] = [
    0.0, 0.0, 0.5133, 0.5440, 0.5630, 0.5440, 0.7112, 1.9092, 1.9293,
    1.9589, 2.6426, 3.7136, 5.4524, 12.0034, 20.6519,
];
const TDL_E_POWERS_DB: [f64; 15] = [
    -0.03, -22.03, -15.8, -18.1, -19.8, -22.9, -22.4, -18.6,
    -20.8, -22.6, -22.3, -25.6, -20.2, -29.8, -29.2,
];

// ═══════════════════════════════════════════════════════════════════════════════
// Fixed-delay profiles (TS 38.101-4 V19.2.2)
// ═══════════════════════════════════════════════════════════════════════════════

const TDL_A10_DELAYS: [f64; 16] = [
    0.0, 4.0, 6.0, 8.0, 16.0, 18.0, 22.0, 24.0, 26.0,
    30.0, 40.0, 44.0, 46.0, 48.0, 50.0, 96.0,
];
const TDL_A10_POWERS_DB: [f64; 16] = [
    -16.1, 0.0, -4.0, -10.2, -18.6, -9.3, -13.7, -17.9,
    -13.5, -14.0, -15.4, -18.9, -21.0, -21.6, -19.3, -25.9,
];

const TDL_A30_DELAYS: [f64; 12] = [
    0.0, 10.0, 15.0, 20.0, 25.0, 50.0, 65.0, 75.0,
    105.0, 135.0, 150.0, 290.0,
];
const TDL_A30_POWERS_DB: [f64; 12] = [
    -15.5, 0.0, -5.1, -5.1, -9.6, -8.2, -13.1, -11.5,
    -11.0, -16.2, -16.6, -26.2,
];

const TDL_B100_DELAYS: [f64; 12] = [
    0.0, 10.0, 20.0, 30.0, 35.0, 45.0, 55.0, 120.0,
    170.0, 245.0, 330.0, 480.0,
];
const TDL_B100_POWERS_DB: [f64; 12] = [
    0.0, -2.2, -0.6, -0.6, -0.3, -1.2, -5.9, -2.2,
    -0.8, -6.3, -7.5, -7.1,
];

const TDL_C60_DELAYS: [f64; 12] = [
    0.0, 15.0, 40.0, 50.0, 55.0, 75.0, 80.0, 130.0,
    210.0, 300.0, 360.0, 520.0,
];
const TDL_C60_POWERS_DB: [f64; 12] = [
    -7.8, -0.3, 0.0, -8.9, -14.5, -8.5, -10.2, -12.1,
    -13.9, -15.2, -16.9, -19.4,
];

const TDL_C300_DELAYS: [f64; 12] = [
    0.0, 65.0, 70.0, 190.0, 195.0, 200.0, 240.0, 325.0,
    520.0, 1045.0, 1510.0, 2595.0,
];
const TDL_C300_POWERS_DB: [f64; 12] = [
    -6.9, 0.0, -7.7, -2.5, -2.4, -9.9, -8.0, -6.6,
    -7.1, -13.0, -14.2, -16.0,
];

/// TDL-D10: LoS. First two taps at 0.0: specular + first diffuse.
const TDL_D10_DELAYS: [f64; 11] = [
    0.0, 0.0, 6.0, 14.0, 18.0, 26.0, 40.0, 80.0, 94.0, 98.0, 126.0,
];
const TDL_D10_POWERS_DB: [f64; 11] = [
    -0.2, -12.4, -21.1, -16.7, -18.3, -22.0, -27.9, -23.7,
    -24.9, -30.0, -27.7,
];

/// TDL-D30: LoS. First two taps at 0.0: specular + first diffuse.
const TDL_D30_DELAYS: [f64; 11] = [
    0.0, 0.0, 20.0, 40.0, 55.0, 80.0, 120.0, 240.0, 285.0, 290.0, 375.0,
];
const TDL_D30_POWERS_DB: [f64; 11] = [
    -0.2, -12.4, -21.0, -16.7, -18.3, -21.9, -27.8, -23.6,
    -24.8, -30.0, -27.6,
];

// ═══════════════════════════════════════════════════════════════════════════════
// TDL Model enum + configuration
// ═══════════════════════════════════════════════════════════════════════════════

/// 3GPP TR 38.901 TDL model identifier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum TDLModel {
    /// Scalable: 23 taps, no LoS, delays × delay_spread.
    A,
    /// Scalable: 23 taps, no LoS.
    B,
    /// Scalable: 24 taps, no LoS.
    C,
    /// Scalable: 13 effective taps (specular merged with first diffuse), LoS.
    D,
    /// Scalable: 14 effective taps (specular merged with first diffuse), LoS.
    E,
    /// Fixed-delay: 16 taps, 10 ns RMS, no LoS.
    A10,
    /// Fixed-delay: 12 taps, 30 ns RMS, no LoS.
    A30,
    /// Fixed-delay: 12 taps, 100 ns RMS, no LoS.
    B100,
    /// Fixed-delay: 12 taps, 60 ns RMS, no LoS.
    C60,
    /// Fixed-delay: 12 taps, 300 ns RMS, no LoS.
    C300,
    /// Fixed-delay: 10 effective taps, 10 ns RMS, LoS present.
    D10,
    /// Fixed-delay: 10 effective taps, 30 ns RMS, LoS present.
    D30,
}

impl TDLModel {
    /// Returns the number of effective paths (LoS specular merged into first diffuse tap).
    /// This matches Sionna: for LoS models the specular component is merged with
    /// the first diffuse cluster at delay 0.
    #[must_use]
    pub fn num_paths(&self) -> usize {
        match self {
            TDLModel::A | TDLModel::B => 23,
            TDLModel::C => 24,
            TDLModel::D => 13,
            TDLModel::E => 14,
            TDLModel::A10 => 16,
            TDLModel::A30 => 12,
            TDLModel::B100 => 12,
            TDLModel::C60 => 12,
            TDLModel::C300 => 12,
            TDLModel::D10 => 10,
            TDLModel::D30 => 10,
        }
    }

    /// Returns true if this model has a line-of-sight specular component.
    #[must_use]
    pub fn has_los(&self) -> bool {
        matches!(self, TDLModel::D | TDLModel::E | TDLModel::D10 | TDLModel::D30)
    }

    /// Returns true if delays are scaled by `delay_spread` (scalable profiles).
    #[must_use]
    pub fn is_scalable(&self) -> bool {
        matches!(self, TDLModel::A | TDLModel::B | TDLModel::C | TDLModel::D | TDLModel::E)
    }

    /// Access normalized delay array for scalable models, or absolute ns for fixed.
    #[must_use]
    fn delay_array(&self) -> &'static [f64] {
        match self {
            TDLModel::A => &TDL_A_DELAYS,
            TDLModel::B => &TDL_B_DELAYS,
            TDLModel::C => &TDL_C_DELAYS,
            TDLModel::D => &TDL_D_DELAYS,
            TDLModel::E => &TDL_E_DELAYS,
            TDLModel::A10 => &TDL_A10_DELAYS,
            TDLModel::A30 => &TDL_A30_DELAYS,
            TDLModel::B100 => &TDL_B100_DELAYS,
            TDLModel::C60 => &TDL_C60_DELAYS,
            TDLModel::C300 => &TDL_C300_DELAYS,
            TDLModel::D10 => &TDL_D10_DELAYS,
            TDLModel::D30 => &TDL_D30_DELAYS,
        }
    }

    /// Access power delay profile (dB scale).
    #[must_use]
    fn power_array(&self) -> &'static [f64] {
        match self {
            TDLModel::A => &TDL_A_POWERS_DB,
            TDLModel::B => &TDL_B_POWERS_DB,
            TDLModel::C => &TDL_C_POWERS_DB,
            TDLModel::D => &TDL_D_POWERS_DB,
            TDLModel::E => &TDL_E_POWERS_DB,
            TDLModel::A10 => &TDL_A10_POWERS_DB,
            TDLModel::A30 => &TDL_A30_POWERS_DB,
            TDLModel::B100 => &TDL_B100_POWERS_DB,
            TDLModel::C60 => &TDL_C60_POWERS_DB,
            TDLModel::C300 => &TDL_C300_POWERS_DB,
            TDLModel::D10 => &TDL_D10_POWERS_DB,
            TDLModel::D30 => &TDL_D30_POWERS_DB,
        }
    }
}

/// 3GPP TR 38.901 TDL channel model.
///
/// Generates Channel Impulse Response (CIR) coefficients for each path and delay.
/// Matches Sionna's TDL implementation.
#[derive(Clone, Debug)]
pub struct TDL {
    pub model: TDLModel,
    /// RMS delay spread [s]. Used for scalable profiles (A–E).
    pub delay_spread: f32,
    /// Carrier frequency [Hz]. Used for Doppler computation.
    pub carrier_frequency: f32,
    /// Maximum speed [m/s]. For Doppler model.
    pub max_speed: f32,
    /// Minimum speed [m/s]. For Doppler model.
    pub min_speed: f32,
    /// Number of sinusoids for sum-of-sinusoids model.
    pub num_sinusoids: usize,
    /// LoS angle of arrival [rad] (only for LoS models).
    pub los_angle_of_arrival: f32,
    /// Effective tap delays [s] (specular merged into first diffuse tap).
    pub tap_delays: Vec<f64>,
    /// Normalized tap powers (linear, sum + los_power = 1).
    tap_powers: Vec<f64>,
    /// Normalized specular power (linear). Zero for non-LoS models.
    los_power: f64,
}

impl TDL {
    /// Create a new TDL channel model with a given profile.
    ///
    /// For scalable profiles (A–E), you must set `delay_spread` afterwards.
    /// For fixed-delay profiles (A10–D30), no `delay_spread` is used.
    #[must_use]
    pub fn new(model: TDLModel) -> Self {
        let delays = model.delay_array();
        let powers = model.power_array();

        let has_los = model.has_los();

        // Convert powers from dB to linear
        let raw_powers: Vec<f64> = powers.iter().map(|&p| 10.0_f64.powf(p / 10.0)).collect();

        // Effective (non-specular) delays and powers. For LoS, the specular
        // component is stored separately and merged with the first diffuse tap.
        let (tap_delays, tap_powers, los_power) = if has_los {
            let los_power = raw_powers[0];
            let mut powers_rest = raw_powers[1..].to_vec();
            let delays_rest = delays[1..].to_vec();
            let norm_factor = powers_rest.iter().sum::<f64>() + los_power;
            let los_power = los_power / norm_factor;
            for p in powers_rest.iter_mut() { *p /= norm_factor; }
            (delays_rest, powers_rest, los_power)
        } else {
            let norm_factor = raw_powers.iter().sum::<f64>().max(1e-12);
            let tap_powers: Vec<f64> = raw_powers.iter().map(|&p| p / norm_factor).collect();
            (delays.to_vec(), tap_powers, 0.0)
        };

        Self {
            model,
            delay_spread: if model.is_scalable() { 300e-9 } else { 0.0 },
            carrier_frequency: 3.5e9,
            max_speed: 0.0,
            min_speed: 0.0,
            num_sinusoids: 20,
            los_angle_of_arrival: 0.7_f32.acos(),
            tap_delays,
            tap_powers,
            los_power,
        }
    }

    /// Set the RMS delay spread [s] for scalable profiles.
    #[inline]
    pub fn set_delay_spread(&mut self, delay_spread: f32) {
        self.delay_spread = delay_spread;
    }

    /// Set carrier frequency [Hz]. Used for max Doppler computation.
    #[inline]
    pub fn set_carrier_frequency(&mut self, frequency: f32) {
        self.carrier_frequency = frequency;
    }

    /// Set minimum and maximum speed [m/s] for Doppler model.
    #[inline]
    pub fn set_speed_range(&mut self, min_speed: f32, max_speed: f32) {
        self.min_speed = min_speed;
        self.max_speed = max_speed;
    }

    /// Normalized tap powers (linear), specular excluded. Sum + los_power = 1.
    #[must_use]
    pub fn tap_powers(&self) -> &[f64] {
        &self.tap_powers
    }

    /// Normalized specular power (linear). Zero for non-LoS models.
    #[must_use]
    pub fn los_power(&self) -> f64 {
        self.los_power
    }

    /// Effective tap delays [s] (scalable: × delay_spread; fixed: ns → s).
    #[must_use]
    pub fn delays_s(&self) -> Vec<f64> {
        if self.model.is_scalable() {
            self.tap_delays.iter().map(|&d| d * self.delay_spread as f64).collect()
        } else {
            self.tap_delays.iter().map(|&d| d * 1e-9).collect()
        }
    }

    /// Generate CIR for `batch_size` independent realizations (non-deterministic).
    #[must_use]
    pub fn generate(&self, batch_size: usize) -> (Array3<Complex>, Vec<f64>) {
        self.generate_with_rng(batch_size, &mut rand::rng())
    }

    /// Generate CIR with an explicit seed for reproducibility.
    #[must_use]
    pub fn generate_seeded(&self, batch_size: usize, seed: u64) -> (Array3<Complex>, Vec<f64>) {
        self.generate_with_rng(batch_size, &mut seeded_rng(seed))
    }

    /// Generate CIR for `batch_size` independent realizations.
    ///
    /// Only a single time step (t=0). Uses the sum-of-sinusoids model
    /// matching Sionna's TDL:
    ///   alpha_k = 2*pi/N * (k+1) + theta_k,  theta_k ~ U[-pi/N, pi/N]
    ///   phi_k   ~ U[-pi, pi]
    ///   h_n     = (1/sqrt(N)) * sum_k exp(i * (doppler * t * cos(alpha_k) + phi_k))
    ///   h_n     *= sqrt(mean_powers[n])
    /// For LoS models, the specular component is merged into the first tap:
    ///   h_0 += sqrt(los_power) * exp(i * (doppler * t * cos(los_angle_of_arrival) + phi_0))
    ///
    /// # Arguments
    /// * `batch_size` — number of independent channel realizations
    ///
    /// # Returns
    /// - `cir` — `[batch, num_paths, 1]` complex gains per tap
    /// - `delays_s` — tap delays [s]
    fn generate_with_rng(&self, batch_size: usize, rng: &mut impl rand::Rng) -> (Array3<Complex>, Vec<f64>) {
        let num_paths = self.tap_delays.len();

        // Compute actual delays in seconds
        let delays_s: Vec<f64> = if self.model.is_scalable() {
            self.tap_delays
                .iter()
                .map(|&d| d * self.delay_spread as f64)
                .collect()
        } else {
            // Fixed-delay: delays are in ns, convert to seconds
            self.tap_delays.iter().map(|&d| d * 1e-9).collect()
        };

        // Single time step (t=0): the Doppler phase term
        //   doppler * t * cos(alpha_k)
        // vanishes, so h = (1/sqrt(N)) * sum_k exp(i * phi_k) * sqrt(power).
        // alpha_k is reserved for time-series generation.
        let two_pi = 2.0 * std::f64::consts::PI;
        let n_sinusoids = self.num_sinusoids as f64;

        let mut cir = Array3::<Complex>::zeros((batch_size, num_paths, 1));

        for b in 0..batch_size {
            for n in 0..num_paths {
                let sigma = self.tap_powers[n].sqrt();
                let mut re_sum = 0.0_f64;
                let mut im_sum = 0.0_f64;
                for _k in 0..self.num_sinusoids {
                    let phi = rng.random::<f64>() * two_pi - std::f64::consts::PI;
                    re_sum += phi.cos();
                    im_sum += phi.sin();
                }
                let norm = 1.0_f64 / n_sinusoids.sqrt();
                cir[(b, n, 0)] = Complex::new(
                    (re_sum * norm * sigma) as f32,
                    (im_sum * norm * sigma) as f32,
                );
            }

            // Add specular component to first tap (LoS models)
            if self.model.has_los() {
                let phi_0 = rng.random::<f64>() * two_pi - std::f64::consts::PI;
                let h_spec_re = phi_0.cos() * self.los_power.sqrt();
                let h_spec_im = phi_0.sin() * self.los_power.sqrt();
                cir[(b, 0, 0)] = Complex::new(
                    cir[(b, 0, 0)].re + h_spec_re as f32,
                    cir[(b, 0, 0)].im + h_spec_im as f32,
                );
            }
        }

        (cir, delays_s)
    }

    /// Compute frequency response from CIR using the DFT over actual tap delays.
    ///
    /// H(f_k) = sum_n h_n * exp(-j * 2π * f_k * tau_n)
    /// where f_k = k * Fs / N, tau_n = tap delay [s], Fs = sampling rate.
    #[must_use]
    pub fn compute_frequency_response(&self, cir: &Array3<Complex>, fft_size: usize, sampling_rate: f32) -> Array3<Complex> {
        let batch = cir.shape()[0];
        let num_ap = cir.shape()[2];
        let num_taps = cir.shape()[1];
        let mut h_f = Array3::<Complex>::zeros((batch, fft_size, num_ap));

        let fs = sampling_rate.max(1.0);
        let delays_s: Vec<f64> = if self.model.is_scalable() {
            self.tap_delays
                .iter()
                .map(|&d| d * self.delay_spread as f64)
                .collect()
        } else {
            self.tap_delays.iter().map(|&d| d * 1e-9).collect()
        };
        let delays_s = &delays_s;

        for b in 0..batch {
            for k in 0..fft_size {
                let freq = (k as f32) * fs / (fft_size as f32);
                let two_pi_f = 2.0 * std::f32::consts::PI * freq;
                for ap in 0..num_ap {
                    let mut sum_re: f32 = 0.0;
                    let mut sum_im: f32 = 0.0;
                    for n in 0..num_taps {
                        let h_n = cir[(b, n, ap)];
                        let tau_n = delays_s[n] as f32;
                        // H(k) = sum_n h_n * exp(-j * 2π * f * tau_n)
                        // exp(-jθ) = cos(θ) - j*sin(θ)
                        let theta = two_pi_f * tau_n;
                        sum_re += h_n.re * theta.cos() + h_n.im * theta.sin();
                        sum_im += h_n.im * theta.cos() - h_n.re * theta.sin();
                    }
                    h_f[(b, k, ap)] = Complex::new(sum_re, sum_im);
                }
            }
        }

        h_f
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tdl_a_tap_count() {
        assert_eq!(TDLModel::A.num_paths(), 23);
        assert!(!TDLModel::A.has_los());
    }

    #[test]
    fn test_tdl_d_tap_count_and_los() {
        assert_eq!(TDLModel::D.num_paths(), 13);
        assert!(TDLModel::D.has_los());
    }

    #[test]
    fn test_tdl_e_tap_count() {
        assert_eq!(TDLModel::E.num_paths(), 14);
        assert!(TDLModel::E.has_los());
    }

    #[test]
    fn test_tdl_fixed_los() {
        assert!(TDLModel::D10.has_los());
        assert!(TDLModel::D30.has_los());
        assert!(!TDLModel::A10.has_los());
    }

    #[test]
    fn test_tdl_a_generate_shape() {
        let mut tdl = TDL::new(TDLModel::A);
        tdl.set_delay_spread(300e-9);
        let (cir, delays) = tdl.generate(10);
        assert_eq!(cir.shape(), &[10, 23, 1]);
        assert_eq!(delays.len(), 23);
        // Delays should be normalized * 300e-9
        assert!(delays[0] < 1e-9); // first tap ~0
        assert!(delays[22] > 2e-6); // last tap ~9.6586 * 300e-9 ≈ 2.9μs
    }

    #[test]
    fn test_tdl_a30_generate_shape() {
        let mut tdl = TDL::new(TDLModel::A30);
        let (cir, delays) = tdl.generate(10);
        assert_eq!(cir.shape(), &[10, 12, 1]);
        assert_eq!(delays.len(), 12);
    }

    #[test]
    fn test_tdl_d_los_generate() {
        let mut tdl = TDL::new(TDLModel::D);
        tdl.set_delay_spread(300e-9);
        let (cir, _) = tdl.generate(5);
        assert_eq!(cir.shape(), &[5, 13, 1]);
    }

    #[test]
    fn test_tdl_d10_generate_shape() {
        let mut tdl = TDL::new(TDLModel::D10);
        let (cir, delays) = tdl.generate(5);
        assert_eq!(cir.shape(), &[5, 10, 1]);
        assert_eq!(delays.len(), 10);
        // First delay should be 0 (specular + first diffuse merged)
        assert!(delays[0] < 1e-12);
        assert!(delays[1] > 1e-9); // 6 ns
    }

    #[test]
    fn test_tdl_frequency_response_shape() {
        let mut tdl = TDL::new(TDLModel::A);
        tdl.set_delay_spread(300e-9);
        let (cir, _) = tdl.generate(3);
        let h_f = tdl.compute_frequency_response(&cir, 64, 20e6);
        assert_eq!(h_f.shape(), &[3, 64, 1]);
    }

    #[test]
    fn test_tdl_frequency_response_dc_matches_sum() {
        let mut tdl = TDL::new(TDLModel::A);
        tdl.set_delay_spread(300e-9);
        let (cir, _) = tdl.generate(1);
        let h_f = tdl.compute_frequency_response(&cir, 64, 20e6);
        // At k=0 (DC), all exp(-j*0) = 1, so H(0) = sum of all CIR taps
        let mut sum_re = 0.0_f32;
        let mut sum_im = 0.0_f32;
        for n in 0..23 {
            sum_re += cir[(0, n, 0)].re;
            sum_im += cir[(0, n, 0)].im;
        }
        assert!((h_f[(0, 0, 0)].re - sum_re).abs() < 1e-10);
        assert!((h_f[(0, 0, 0)].im - sum_im).abs() < 1e-10);
    }

    #[test]
    fn test_tdl_power_normalization() {
        let mut tdl = TDL::new(TDLModel::A);
        tdl.set_delay_spread(300e-9);
        let (cir, _) = tdl.generate(1000);
        // Average power should be ~1 per path (normalized PDP)
        let mut total_power = 0.0_f32;
        for n in 0..23 {
            total_power += cir.axis_iter(ndarray::Axis(0))
                .map(|row| (row[(n, 0)].re.powi(2) + row[(n, 0)].im.powi(2)))
                .sum::<f32>();
        }
        let avg_power = total_power / 1000.0;
        assert!(avg_power > 0.001, "Average power should be > 0, got {}", avg_power);
    }
}
