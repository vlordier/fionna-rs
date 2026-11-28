//! Additive White Gaussian Noise (AWGN) channel model.

use fionna_core::Complex;
use ndarray::Array2;

use crate::utils::seeded_rng;

/// Generate N(0, sigma) using Box-Muller.
#[inline]
#[must_use]
fn normal_sample<R: rand::Rng + ?Sized>(rng: &mut R, sigma: f32) -> f32 {
    let u1 = rng.random::<f32>().max(1e-10);
    let u2 = rng.random::<f32>();
    ((-2.0_f32 * u1.ln()).sqrt()) * (2.0 * std::f32::consts::PI * u2).cos() * sigma
}

/// Stateless AWGN channel.
#[derive(Clone, Copy, Debug, Default)]
pub struct AWGN;

impl AWGN {
    /// Add complex AWGN to the signal.
    ///
    /// Per-component variance = noise_power / 2. Total CN power = noise_power.
    #[must_use]
    pub fn add_noise(&self, signal: &Array2<Complex>, noise_power: f32) -> Array2<Complex> {
        self.add_noise_with_rng(signal, noise_power, &mut rand::rng())
    }

    /// Add complex AWGN, using an explicit seed for reproducibility.
    #[must_use]
    pub fn add_noise_seeded(&self, signal: &Array2<Complex>, noise_power: f32, seed: u64) -> Array2<Complex> {
        self.add_noise_with_rng(signal, noise_power, &mut seeded_rng(seed))
    }

    fn add_noise_with_rng(&self, signal: &Array2<Complex>, noise_power: f32, rng: &mut impl rand::Rng) -> Array2<Complex> {
        let mut result = signal.to_owned();
        let sigma = (noise_power * 0.5_f32).sqrt();

        for elem in result.iter_mut() {
            elem.re += normal_sample(&mut *rng, sigma);
            elem.im += normal_sample(&mut *rng, sigma);
        }

        result
    }

    /// Add per-sample complex AWGN.
    ///
    /// # Panics
    /// Panics if `noise_powers.len() != signal.len()`.
    #[must_use]
    pub fn add_noise_per_sample(
        &self,
        signal: &Array2<Complex>,
        noise_powers: &[f32],
    ) -> Array2<Complex> {
        assert_eq!(noise_powers.len(), signal.len(), "length mismatch");

        self.add_noise_per_sample_with_rng(signal, noise_powers, &mut rand::rng())
    }

    /// Add per-sample complex AWGN, using an explicit seed for reproducibility.
    #[must_use]
    pub fn add_noise_per_sample_seeded(
        &self,
        signal: &Array2<Complex>,
        noise_powers: &[f32],
        seed: u64,
    ) -> Array2<Complex> {
        self.add_noise_per_sample_with_rng(signal, noise_powers, &mut seeded_rng(seed))
    }

    fn add_noise_per_sample_with_rng(
        &self,
        signal: &Array2<Complex>,
        noise_powers: &[f32],
        rng: &mut impl rand::Rng,
    ) -> Array2<Complex> {
        let mut result = signal.to_owned();

        for (elem, &np) in result.iter_mut().zip(noise_powers.iter()) {
            if np > 0.0 {
                let sigma = (np * 0.5_f32).sqrt();
                elem.re += normal_sample(&mut *rng, sigma);
                elem.im += normal_sample(&mut *rng, sigma);
            }
        }

        result
    }
}

/// Generate CN(0, 1) complex Gaussian array (power=1 per sample).
#[must_use]
pub fn complex_normal(shape: &[usize]) -> Array2<Complex> {
    let rows = shape[0];
    let cols = shape[1];
    let mut rng = rand::rng();
    let sigma = (1.0_f32 * 0.5_f32).sqrt(); // sqrt(0.5) for CN(0,1)
    let mut result = Array2::<Complex>::zeros((rows, cols));

    for elem in result.iter_mut() {
        elem.re = normal_sample(&mut rng, sigma);
        elem.im = normal_sample(&mut rng, sigma);
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_awgn_zero_noise_preserves_signal() {
        let signal = Array2::from_shape_vec(
            (4, 4),
            (0..16).map(|i| Complex::new(i as f32, i as f32 * 0.5)).collect::<Vec<_>>(),
        )
        .unwrap();
        let ch = AWGN;
        let result = ch.add_noise(&signal, 0.0);

        for (a, b) in result.iter().zip(signal.iter()) {
            assert!((a.re - b.re).abs() < 1e-10, "re mismatch");
            assert!((a.im - b.im).abs() < 1e-10, "im mismatch");
        }
    }

    #[test]
    fn test_awgn_noise_statistics() {
        let signal = Array2::<Complex>::zeros((2000, 10));
        let ch = AWGN;
        let noise_power = 1.0_f32;
        let result = ch.add_noise(&signal, noise_power);

        let mut mean_re = 0.0_f64;
        let mut mean_im = 0.0_f64;
        let mut var_re = 0.0_f64;
        let mut var_im = 0.0_f64;
        let n = result.len() as f64;

        for c in result.iter() {
            mean_re += c.re as f64;
            mean_im += c.im as f64;
        }
        mean_re /= n;
        mean_im /= n;

        for c in result.iter() {
            let dr = c.re as f64 - mean_re;
            let di = c.im as f64 - mean_im;
            var_re += dr * dr;
            var_im += di * di;
        }
        var_re /= n;
        var_im /= n;

        assert!(mean_re.abs() < 0.08, "Mean real {:.4} != 0", mean_re);
        assert!(mean_im.abs() < 0.08, "Mean imag {:.4} != 0", mean_im);
        assert!(
            (var_re - 0.5).abs() < 0.1,
            "Var real {:.4} != 0.5",
            var_re
        );
        assert!(
            (var_im - 0.5).abs() < 0.1,
            "Var imag {:.4} != 0.5",
            var_im
        );
    }

    #[test]
    fn test_awgn_per_sample() {
        let signal = Array2::<Complex>::zeros((4, 4));
        let ch = AWGN;
        let noise_powers = vec![1.0f32; 16];
        let result = ch.add_noise_per_sample(&signal, &noise_powers);
        assert_eq!(result.shape(), &[4, 4]);
    }

    #[test]
    fn test_complex_normal_shape() {
        let c = complex_normal(&[10, 20]);
        assert_eq!(c.shape(), &[10, 20]);
    }

    #[test]
    fn test_complex_normal_power() {
        let c = complex_normal(&[5000, 10]);
        let mut total_power = 0.0_f64;
        for elem in c.iter() {
            total_power += (elem.re * elem.re + elem.im * elem.im) as f64;
        }
        total_power /= c.len() as f64;
        assert!(
            (total_power - 1.0).abs() < 0.1,
            "Mean power {:.4} != 1.0",
            total_power
        );
    }

    #[test]
    fn test_awgn_preserves_shape() {
        let signal = Array2::from_elem((5, 7), Complex::new(1.0, 2.0));
        let ch = AWGN;
        let result = ch.add_noise(&signal, 0.5);
        assert_eq!(result.shape(), &[5, 7]);
    }
}
