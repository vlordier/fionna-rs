//! 3GPP TR 38.901 Cluster Delay Line (CDL) channel models.
//!
//! Parameter tables are taken directly from the TR 38.901 V19.2 parameter
//! files (`models/v19_2/CDL-{A,B,C,D,E}.json`), matching Sionna's
//! `sionna.phy.channel.tr38901.CDL`. The CIR generation itself is a
//! sum-of-sinusoids approximation (like `TDL::generate_with_rng`), not Sionna's
//! per-ray antenna-pattern model — verify CIR statistically, not bit-exactly.

use fionna_core::Complex;
use ndarray::Array3;
use rand::Rng;

use crate::utils::seeded_rng;

// ═══════════════════════════════════════════════════════════════════════════════
// Parameter tables (TR 38.901 V19.2, CDL-{A,B,C,D,E}.json)
// ═══════════════════════════════════════════════════════════════════════════════

/// CDL-A: no LoS. 23 clusters.
const CDL_A_DELAYS: [f64; 23] = [
    0.0, 0.3819, 0.4025, 0.5868, 0.4610, 0.5375, 0.6708, 0.5750, 0.7618,
    1.5375, 1.8978, 2.2242, 2.1718, 2.4942, 2.5119, 3.0582, 4.0810, 4.4579,
    4.5695, 4.7966, 5.0066, 5.3043, 9.6586,
];
const CDL_A_POWERS_DB: [f64; 23] = [
    -13.4, 0.0, -2.2, -4.0, -6.0, -8.2, -9.9, -10.5, -7.5,
    -15.9, -6.6, -16.7, -12.4, -15.2, -10.8, -11.3, -12.7, -16.2,
    -18.3, -18.9, -16.6, -19.9, -29.7,
];

/// CDL-B: no LoS. 23 clusters.
const CDL_B_DELAYS: [f64; 23] = [
    0.0, 0.1072, 0.2155, 0.2095, 0.2870, 0.2986, 0.3752, 0.5055, 0.3681,
    0.3697, 0.5700, 0.5283, 1.1021, 1.2756, 1.5474, 1.7842, 2.0169, 2.8294,
    3.0219, 3.6187, 4.1067, 4.2790, 4.7834,
];
const CDL_B_POWERS_DB: [f64; 23] = [
    0.0, -2.2, -4.0, -3.2, -9.8, -1.2, -3.4, -5.2, -7.6,
    -3.0, -8.9, -9.0, -4.8, -5.7, -7.5, -1.9, -7.6, -12.2,
    -9.8, -11.4, -14.9, -9.2, -11.3,
];

/// CDL-C: no LoS. 24 clusters.
const CDL_C_DELAYS: [f64; 24] = [
    0.0, 0.2099, 0.2219, 0.2329, 0.2176, 0.6366, 0.6448, 0.6560, 0.6584,
    0.7935, 0.8213, 0.9336, 1.2285, 1.3083, 2.1704, 2.7105, 4.2589, 4.6003,
    5.4902, 5.6077, 6.3065, 6.6374, 7.0427, 8.6523,
];
const CDL_C_POWERS_DB: [f64; 24] = [
    -4.4, -1.2, -3.5, -5.2, -2.5, 0.0, -2.2, -3.9, -7.4,
    -7.1, -10.7, -11.1, -5.1, -6.8, -8.7, -13.2, -13.9, -13.9,
    -15.8, -17.1, -16.0, -15.7, -21.6, -22.8,
];

/// CDL-D: LoS. First two taps at 0.0: specular + first diffuse cluster.
const CDL_D_DELAYS: [f64; 14] = [
    0.0, 0.0, 0.035, 0.612, 1.363, 1.405, 1.804, 2.596, 1.775,
    4.042, 7.937, 9.424, 9.708, 12.525,
];
const CDL_D_POWERS_DB: [f64; 14] = [
    -0.2, -13.5, -18.8, -21.0, -22.8, -17.9, -20.1, -21.9,
    -22.9, -27.8, -23.6, -24.8, -30.0, -27.7,
];

/// CDL-E: LoS. First two taps at 0.0: specular + first diffuse cluster.
const CDL_E_DELAYS: [f64; 15] = [
    0.0, 0.0, 0.5133, 0.5440, 0.5630, 0.5440, 0.7112, 1.9092, 1.9293,
    1.9589, 2.6426, 3.7136, 5.4524, 12.0034, 20.6419,
];
const CDL_E_POWERS_DB: [f64; 15] = [
    -0.03, -22.03, -15.8, -18.1, -19.8, -22.9, -22.4, -18.6,
    -20.8, -22.6, -22.3, -25.6, -20.2, -29.8, -29.2,
];

/// 3GPP TR 38.901 CDL model identifier.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum CDLModel {
    A, B, C, D, E,
}

impl CDLModel {
    /// Raw (normalized) tap delays, including the specular component for LoS models.
    #[inline]
    #[must_use]
    pub fn raw_delays(&self) -> &'static [f64] {
        match self {
            CDLModel::A => &CDL_A_DELAYS,
            CDLModel::B => &CDL_B_DELAYS,
            CDLModel::C => &CDL_C_DELAYS,
            CDLModel::D => &CDL_D_DELAYS,
            CDLModel::E => &CDL_E_DELAYS,
        }
    }

    /// Raw power delay profile (dB), including the specular component for LoS models.
    #[inline]
    #[must_use]
    pub fn raw_powers_db(&self) -> &'static [f64] {
        match self {
            CDLModel::A => &CDL_A_POWERS_DB,
            CDLModel::B => &CDL_B_POWERS_DB,
            CDLModel::C => &CDL_C_POWERS_DB,
            CDLModel::D => &CDL_D_POWERS_DB,
            CDLModel::E => &CDL_E_POWERS_DB,
        }
    }

    /// Returns the number of effective paths (specular excluded for LoS models).
    /// Matches Sionna's `num_clusters` after the LoS component is stripped.
    #[inline]
    #[must_use]
    pub fn num_clusters(&self) -> usize {
        match self {
            CDLModel::A | CDLModel::B => 23,
            CDLModel::C => 24,
            CDLModel::D => 13,
            CDLModel::E => 14,
        }
    }

    #[inline]
    #[must_use]
    pub fn max_tap(&self) -> usize {
        self.num_clusters() - 1
    }

    /// Raw taps (normalized delays, dB powers) — for parameter verification.
    #[must_use]
    pub fn taps(&self) -> (&'static [f64], &'static [f64]) {
        (self.raw_delays(), self.raw_powers_db())
    }

    /// Cluster angle spreads in degrees: [cASD, cASA, cZSD, cZSA].
    #[must_use]
    pub fn angle_spread(&self) -> [f64; 4] {
        match self {
            CDLModel::A => [5.0, 11.0, 3.0, 3.0],
            CDLModel::B => [10.0, 22.0, 3.0, 7.0],
            CDLModel::C => [2.0, 15.0, 3.0, 7.0],
            CDLModel::D => [5.0, 8.0, 3.0, 3.0],
            CDLModel::E => [5.0, 11.0, 3.0, 7.0],
        }
    }

    /// Excess delay spread (XPR) in dB.
    #[must_use]
    pub fn xpr_db(&self) -> f64 {
        match self {
            CDLModel::A => 10.0,
            CDLModel::B => 8.0,
            CDLModel::C => 7.0,
            CDLModel::D => 11.0,
            CDLModel::E => 8.0,
        }
    }

    /// Returns true if this model has a line-of-sight specular component.
    #[inline]
    #[must_use]
    pub fn has_los(&self) -> bool {
        matches!(self, CDLModel::D | CDLModel::E)
    }
}

/// 3GPP TR 38.901 CDL channel model.
#[derive(Clone, Debug)]
pub struct CDL {
    pub model: CDLModel,
    /// RMS delay spread [s].
    pub delay_spread: f32,
    /// Carrier frequency [Hz].
    pub carrier_frequency: f32,
    /// LoS angle of arrival [rad] (only for LoS models).
    pub los_angle_of_arrival: f32,
    /// Effective tap delays [s] — non-specular cluster delays.
    tap_delays: Vec<f64>,
    /// Normalized tap powers (linear, sum + los_power = 1).
    tap_powers: Vec<f64>,
    /// Normalized specular power (linear). Zero for non-LoS models.
    los_power: f64,
    /// Number of sinusoids for sum-of-sinusoids CIR generation.
    pub num_sinusoids: usize,
}

impl CDL {
    #[inline]
    #[must_use]
    pub fn new(model: CDLModel) -> Self {
        let raw_delays = model.raw_delays();
        let raw_powers_db = model.raw_powers_db();
        let raw_powers: Vec<f64> = raw_powers_db.iter().map(|&p| 10.0_f64.powf(p / 10.0)).collect();

        let (tap_delays, tap_powers, los_power) = if model.has_los() {
            let los_power_raw = raw_powers[0];
            let mut powers_rest = raw_powers[1..].to_vec();
            let delays_rest = raw_delays[1..].to_vec();
            // Sionna: NLoS powers normalized by sum(rest) alone; the specular
            // is stored separately as a K-factor (los_power = k/(1+k)).
            let norm_factor = powers_rest.iter().sum::<f64>().max(1e-12);
            for p in powers_rest.iter_mut() {
                *p /= norm_factor;
            }
            let los_power = los_power_raw / (norm_factor + los_power_raw);
            (delays_rest, powers_rest, los_power)
        } else {
            let norm_factor = raw_powers.iter().sum::<f64>().max(1e-12);
            let tap_powers: Vec<f64> = raw_powers.iter().map(|&p| p / norm_factor).collect();
            (raw_delays.to_vec(), tap_powers, 0.0)
        };

        Self {
            model,
            delay_spread: 300e-9,
            carrier_frequency: 3.5e9,
            los_angle_of_arrival: 0.7_f32.acos(),
            tap_delays,
            tap_powers,
            los_power,
            num_sinusoids: 20,
        }
    }

    #[inline]
    #[must_use]
    pub fn num_clusters(&self) -> usize {
        self.tap_delays.len()
    }

    #[inline]
    #[must_use]
    pub fn max_tap(&self) -> usize {
        self.tap_delays.len() - 1
    }

    /// Effective (non-specular) tap delays, normalized (× delay_spread if scalable).
    #[must_use]
    pub fn tap_delays(&self) -> &[f64] {
        &self.tap_delays
    }

    /// Normalized tap powers (linear), specular excluded.
    #[must_use]
    pub fn tap_powers(&self) -> &[f64] {
        &self.tap_powers
    }

    /// Normalized specular power (linear). Zero for non-LoS models.
    #[must_use]
    pub fn los_power(&self) -> f64 {
        self.los_power
    }

    /// Set the RMS delay spread [s].
    #[inline]
    pub fn set_delay_spread(&mut self, delay_spread: f32) {
        self.delay_spread = delay_spread;
    }

    /// Set carrier frequency [Hz].
    #[inline]
    pub fn set_carrier_frequency(&mut self, frequency: f32) {
        self.carrier_frequency = frequency;
    }

    /// Effective tap delays [s].
    #[must_use]
    pub fn delays_s(&self) -> Vec<f64> {
        self.tap_delays.iter().map(|&d| d * self.delay_spread as f64).collect()
    }

    /// Generate CIR for `batch_size` independent realizations.
    ///
    /// Sum-of-sinusoids approximation:
    ///   prob_k = 2*pi*(k+1)/N,  phi_k ~ U[-pi, pi]
    ///   h_n    = (1/sqrt(N)) * sum_k exp(i * phi_k) * sqrt(mean_power[n])
    /// For LoS models, the specular component is merged into the first tap:
    ///   h_0 += sqrt(los_power) * exp(i * phi_0)
    ///
    /// # Returns
    /// - `cir` — `[batch, num_clusters, 1]` complex gains per cluster
    /// - `tap_delays_s` — tap delays [s]
    #[must_use]
    pub fn generate(&self, batch_size: usize) -> (Array3<Complex>, Vec<f64>) {
        self.generate_with_rng(batch_size, &mut rand::rng())
    }

    /// Generate realizations with an explicit seed for reproducibility.
    #[must_use]
    pub fn generate_seeded(&self, batch_size: usize, seed: u64) -> (Array3<Complex>, Vec<f64>) {
        self.generate_with_rng(batch_size, &mut seeded_rng(seed))
    }

    fn generate_with_rng(&self, batch_size: usize, rng: &mut impl rand::Rng) -> (Array3<Complex>, Vec<f64>) {
        // Sionna sorts paths by delay in the CIR output (argsort(delays_nlos));
        // the stored tap order follows the raw TR 38.901 JSON.
        let mut order: Vec<usize> = (0..self.tap_delays.len()).collect();
        order.sort_by(|&a, &b| self.tap_delays[a].partial_cmp(&self.tap_delays[b]).unwrap_or(std::cmp::Ordering::Equal));
        let delays_s: Vec<f64> = order.iter().map(|&i| self.tap_delays[i] * self.delay_spread as f64).collect();
        let powers_sorted: Vec<f64> = order.iter().map(|&i| self.tap_powers[i]).collect();
        let num_clusters = order.len();
        let two_pi = 2.0 * std::f64::consts::PI;
        let n_sinusoids = self.num_sinusoids as f64;

        let mut cir = Array3::<Complex>::zeros((batch_size, num_clusters, 1));

        for b in 0..batch_size {
            // Sionna scales NLoS by sqrt(1/(k+1)) relative to the specular.
            let nlos_scale = if self.model.has_los() {
                (1.0 - self.los_power).max(0.0).sqrt()
            } else {
                1.0
            };
            for n in 0..num_clusters {
                let sigma = (powers_sorted[n] * nlos_scale.powi(2)).sqrt();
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

            if self.model.has_los() {
                let phi_0 = rng.random::<f64>() * two_pi - std::f64::consts::PI;
                cir[(b, 0, 0)] = Complex::new(
                    cir[(b, 0, 0)].re + (phi_0.cos() * self.los_power.sqrt()) as f32,
                    cir[(b, 0, 0)].im + (phi_0.sin() * self.los_power.sqrt()) as f32,
                );
            }
        }

        (cir, delays_s)
    }

    /// Compute frequency response from CIR via DFT (unnormalized).
    #[must_use]
    pub fn compute_frequency_response(&self, cir: &Array3<Complex>, fft_size: usize) -> Array3<Complex> {
        let batch = cir.shape()[0];
        let num_ap = cir.shape()[2];
        let mut h_f = Array3::<Complex>::zeros((batch, fft_size, num_ap));

        for b in 0..batch {
            for k in 0..fft_size {
                let omega = 2.0 * std::f32::consts::PI * (k as f32) / (fft_size as f32);
                for ap in 0..num_ap {
                    let mut sum_re: f32 = 0.0;
                    let mut sum_im: f32 = 0.0;
                    for n in 0..self.max_tap() {
                        let h_n = cir[(b, n, ap)];
                        sum_re += h_n.re * omega.cos() + h_n.im * omega.sin();
                        sum_im += h_n.im * omega.cos() - h_n.re * omega.sin();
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
    fn test_cdl_model_counts() {
        assert_eq!(CDLModel::A.num_clusters(), 23);
        assert_eq!(CDLModel::C.num_clusters(), 24);
        assert_eq!(CDLModel::D.num_clusters(), 13);
        assert_eq!(CDLModel::E.num_clusters(), 14);
    }

    #[test]
    fn test_cdl_generate_shape() {
        let cdl = CDL::new(CDLModel::A);
        let (cir, _) = cdl.generate(10);
        assert_eq!(cir.shape(), &[10, 23, 1]);
    }

    #[test]
    fn test_cdl_frequency_response_shape() {
        let cdl = CDL::new(CDLModel::A);
        let (cir, _) = cdl.generate(5);
        let h_f = cdl.compute_frequency_response(&cir, 64);
        assert_eq!(h_f.shape(), &[5, 64, 1]);
    }

    #[test]
    fn test_cdl_angle_spread() {
        assert_eq!(CDLModel::A.angle_spread(), [5.0, 11.0, 3.0, 3.0]);
        assert_eq!(CDLModel::D.angle_spread(), [5.0, 8.0, 3.0, 3.0]);
    }

    #[test]
    fn test_cdl_xpr() {
        assert!((CDLModel::A.xpr_db() - 10.0).abs() < 1e-10);
        assert!((CDLModel::D.xpr_db() - 11.0).abs() < 1e-10);
    }

    #[test]
    fn test_cdl_powers_normalized() {
        for model in [CDLModel::A, CDLModel::B, CDLModel::C, CDLModel::D, CDLModel::E] {
            let cdl = CDL::new(model);
            let los = cdl.los_power();
            let nlos_scale = if cdl.model.has_los() { (1.0 - los).max(0.0) } else { 1.0 };
            let sum: f64 = cdl.tap_powers().iter().sum::<f64>() * nlos_scale + los;
            assert!((sum - 1.0).abs() < 1e-9, "model {model:?}: total power {sum}");
        }
    }
}
