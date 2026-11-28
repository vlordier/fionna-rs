//! Rayleigh block fading channel model.

use fionna_core::Complex;
use ndarray::Array4;
use rand::distr::Uniform;
use rand::distr::Distribution;

use crate::utils::{complex_normal_sample, seeded_rng};

/// Rayleigh block fading channel model.
#[derive(Clone, Debug)]
pub struct RayleighBlockFading {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_lags: usize,
}

impl RayleighBlockFading {
    #[inline]
    #[must_use]
    pub fn new(num_rx: usize, num_tx: usize, num_lags: usize) -> Self {
        Self {
            num_rx,
            num_tx,
            num_lags,
        }
    }

    /// Generate CIR for `batch_size` independent realizations.
    ///
    /// # Returns
    /// - `cir` — `[batch_size, num_lags, num_rx, num_tx]`
    /// - `delay_samples` — Per-path delay estimates in samples.
    #[must_use]
    pub fn generate(
        &self,
        batch_size: usize,
        _doppler_spread: f32,
        _symbol_duration: f32,
    ) -> (Array4<Complex>, Vec<f32>) {
        self.generate_with_rng(batch_size, _doppler_spread, _symbol_duration, &mut rand::rng())
    }

    /// Generate realizations with an explicit seed for reproducibility.
    #[must_use]
    pub fn generate_seeded(
        &self,
        batch_size: usize,
        _doppler_spread: f32,
        _symbol_duration: f32,
        seed: u64,
    ) -> (Array4<Complex>, Vec<f32>) {
        self.generate_with_rng(batch_size, _doppler_spread, _symbol_duration, &mut seeded_rng(seed))
    }

    fn generate_with_rng(
        &self,
        batch_size: usize,
        _doppler_spread: f32,
        _symbol_duration: f32,
        rng: &mut impl rand::Rng,
    ) -> (Array4<Complex>, Vec<f32>) {
        // Sionna RayleighBlockFading: single path at zero delay, coefficients
        // identical over the whole block (block fading). h shape:
        // [batch, num_rx, 1, num_tx] (num_lags dimension kept for API compat;
        // always 1).
        let _ = self.num_lags;
        let mut cir =
            Array4::<Complex>::zeros((batch_size, 1, self.num_rx, self.num_tx));

        for b in 0..batch_size {
            for r in 0..self.num_rx {
                for t in 0..self.num_tx {
                    cir[(b, 0, r, t)] = complex_normal_sample(&mut *rng);
                }
            }
        }

        let delays: Vec<f32> = vec![0.0; self.num_rx * self.num_tx];
        (cir, delays)
    }

    /// Generate a single CIR realization.
    #[must_use]
    pub fn generate_one(&self, doppler_spread: f32, symbol_duration: f32) -> (Array4<Complex>, Vec<f32>) {
        self.generate(1, doppler_spread, symbol_duration)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rayleigh_block_fading_shape() {
        let ch = RayleighBlockFading::new(2, 2, 8);
        let (cir, delays) = ch.generate(10, 0.01, 1e-6);
        assert_eq!(cir.shape(), &[10, 1, 2, 2]);
        assert_eq!(delays.len(), 4);
    }

    #[test]
    fn test_rayleigh_block_fading_power() {
        let ch = RayleighBlockFading::new(2, 2, 4);
        let (cir, _) = ch.generate(5000, 0.0, 0.0);

        let mut total_power = 0.0_f64;
        let count = cir.len();
        for c in cir.iter() {
            total_power += (c.re * c.re + c.im * c.im) as f64;
        }
        total_power /= count as f64;
        assert!((total_power - 1.0).abs() < 0.1, "Mean power {:.4} != 1.0", total_power);
    }

    #[test]
    fn test_rayleigh_block_fading_zero_mean() {
        let ch = RayleighBlockFading::new(2, 2, 4);
        let (cir, _) = ch.generate(2000, 0.0, 0.0);

        let n = cir.len() as f64;
        let mut mean_re = 0.0_f64;
        let mut mean_im = 0.0_f64;
        for c in cir.iter() {
            mean_re += c.re as f64;
            mean_im += c.im as f64;
        }
        mean_re /= n;
        mean_im /= n;

        assert!(mean_re.abs() < 0.02, "Mean re {:.6} != 0", mean_re);
        assert!(mean_im.abs() < 0.02, "Mean im {:.6} != 0", mean_im);
    }

    #[test]
    fn test_rayleigh_block_fading_delay_range() {
        let ch = RayleighBlockFading::new(1, 1, 10);
        let (_, delays) = ch.generate(100, 0.01, 1e-6);
        for &d in &delays {
            assert!(d >= 0.0, "Delay {} < 0", d);
            assert!(d < 10.0, "Delay {} >= num_lags", d);
        }
    }

    #[test]
    fn test_rayleigh_block_fading_batch_independence() {
        let ch = RayleighBlockFading::new(1, 1, 2);
        let (cir, _) = ch.generate(100, 0.0, 0.0);

        let mut identical = 0usize;
        for b in 1..100 {
            if cir[(b, 0, 0, 0)] == cir[(b - 1, 0, 0, 0)] {
                identical += 1;
            }
        }
        assert!(identical < 5, "Too many identical batches: {}", identical);
    }
}
