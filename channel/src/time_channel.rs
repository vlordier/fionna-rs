//! Time-varying discrete channel model (sinc-filtered), matching Sionna's
//! `TimeChannel` semantics: a CIR of complex gains with path delays converted
//! to discrete complex-baseband channel taps via sinc pulse shaping, with
//! optional normalization over the block.

use fionna_core::Complex;
use ndarray::{Array2, Array4};
use rand::distr::{Distribution, Uniform};

use crate::utils::{complex_normal_sample, seeded_rng};

/// Time-varying discrete channel model.
#[derive(Clone, Debug)]
pub struct TimeChannel {
    pub num_rx: usize,
    pub num_tx: usize,
    pub l_min: i32,
    pub l_max: i32,
    pub bandwidth: f32,
}

impl TimeChannel {
    #[inline]
    #[must_use]
    pub fn new(num_rx: usize, num_tx: usize, l_min: i32, l_max: i32, bandwidth: f32) -> Self {
        Self { num_rx, num_tx, l_min, l_max, bandwidth }
    }

    #[inline]
    #[must_use]
    pub fn num_lags(&self) -> usize {
        (self.l_max - self.l_min + 1) as usize
    }

    /// Generate a single-path CIR with per-antenna-pair gains and delays.
    ///
    /// # Returns
    /// - `cir` — `[batch_size, 1, num_rx, num_tx]`
    /// - `delays` — per-(batch, rx, tx) path delays in samples, length
    ///   `batch_size * num_rx * num_tx`
    #[must_use]
    pub fn generate_cir(&self, batch_size: usize, _doppler_spread: f32) -> (Array4<Complex>, Vec<f32>) {
        self.generate_cir_with_rng(batch_size, _doppler_spread, &mut rand::rng())
    }

    #[must_use]
    pub fn generate_cir_seeded(&self, batch_size: usize, _doppler_spread: f32, seed: u64) -> (Array4<Complex>, Vec<f32>) {
        self.generate_cir_with_rng(batch_size, _doppler_spread, &mut seeded_rng(seed))
    }

    fn generate_cir_with_rng(&self, batch_size: usize, _doppler_spread: f32, rng: &mut impl rand::Rng) -> (Array4<Complex>, Vec<f32>) {
        let mut cir = Array4::<Complex>::zeros((batch_size, 1, self.num_rx, self.num_tx));
        let mut delays = Vec::with_capacity(batch_size * self.num_rx * self.num_tx);
        let delay_dist = Uniform::new(self.l_min as f32, self.l_max as f32).unwrap();

        for b in 0..batch_size {
            for rx in 0..self.num_rx {
                for tx in 0..self.num_tx {
                    cir[(b, 0, rx, tx)] = complex_normal_sample(&mut *rng);
                    delays.push(delay_dist.sample(rng));
                }
            }
        }

        (cir, delays)
    }

    /// Convert CIR (a, tau) to discrete-time channel taps via sinc pulse
    /// shaping, matching Sionna's `cir_to_time_channel`.
    ///
    /// # Returns
    /// - `h_t` — `[batch, num_rx, num_tx, l_tot]` taps for lags l_min..=l_max
    #[must_use]
    pub fn cir_to_time_channel(&self, cir: &Array4<Complex>, delays_samples: &[f32], normalize: bool) -> Array4<Complex> {
        let batch = cir.shape()[0];
        let l_min = self.l_min as i64;
        let l_max = self.l_max as i64;
        let l_tot = (l_max - l_min + 1) as usize;
        let bandwidth = self.bandwidth;

        let mut h_t = Array4::<Complex>::zeros((batch, self.num_rx, self.num_tx, l_tot));

        for b in 0..batch {
            for rx in 0..self.num_rx {
                for tx in 0..self.num_tx {
                    // Delays are in sample units; sinc argument uses lags in samples.
                    let tau = delays_samples[b * self.num_rx * self.num_tx + rx * self.num_tx + tx];
                    let a = cir[(b, 0, rx, tx)];
                    for l in 0..l_tot {
                        let lag = (l_min + l as i64) as f32;
                        let x = lag - tau; // sinc(l - tau * W); tau already in samples
                        let sinc = if x.abs() < 1e-12 { 1.0 } else { (std::f32::consts::PI * x).sin() / (std::f32::consts::PI * x) };
                        h_t[(b, rx, tx, l)] = a * sinc;
                    }
                }
            }
        }

        if normalize {
            // Per batch example: energy per block normalized to one, averaged
            // over rx/tx antennas.
            for b in 0..batch {
                let mut energy = 0.0_f64;
                let mut count = 0usize;
                for rx in 0..self.num_rx {
                    for tx in 0..self.num_tx {
                        for l in 0..l_tot {
                            let h = h_t[(b, rx, tx, l)];
                            energy += (h.re * h.re + h.im * h.im) as f64;
                        }
                        count += 1;
                    }
                }
                if count > 0 && energy > 0.0 {
                    let c = (energy / count as f64).sqrt() as f32;
                    for rx in 0..self.num_rx {
                        for tx in 0..self.num_tx {
                            for l in 0..l_tot {
                                h_t[(b, rx, tx, l)] = h_t[(b, rx, tx, l)] / Complex::new(c, 0.0);
                            }
                        }
                    }
                }
            }
        }

        let _ = bandwidth;
        h_t
    }

    /// Apply the discrete time channel to a signal by Toeplitz filtering.
    ///
    /// # Returns
    /// Convolved output `[batch, num_samples + l_tot - 1]`.
    /// Mirrors Sionna's `ApplyTimeChannel`: `y[n] = sum_l x[n - l] * h[l]`
    /// with `x` treated as zero-padded beyond the input.
    #[must_use]
    pub fn apply_cir(&self, signal: &Array2<Complex>, cir: &Array4<Complex>, delays_samples: &[f32]) -> Array2<Complex> {
        let batch = cir.shape()[0];
        let num_samples = signal.ncols();
        let l_tot = self.num_lags();
        let output_len = num_samples + l_tot - 1;
        let h_t = self.cir_to_time_channel(cir, delays_samples, false);

        let mut output = Array2::<Complex>::zeros((batch, output_len));

        for b in 0..batch {
            for n in 0..output_len {
                let mut acc = Complex::new(0.0, 0.0);
                for l in 0..l_tot {
                    if n < l { continue; }
                    let src = n - l;
                    if src >= num_samples { continue; }
                    let mut h_sum = Complex::new(0.0, 0.0);
                    for rx in 0..self.num_rx {
                        for tx in 0..self.num_tx {
                            h_sum = h_sum + h_t[(b, rx, tx, l)];
                        }
                    }
                    acc = acc + h_sum * signal[(b, src)];
                }
                output[(b, n)] = acc;
            }
        }

        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_time_channel_cir_shape() {
        let ch = TimeChannel::new(2, 2, -5, 5, 20e6);
        let (cir, delays) = ch.generate_cir(10, 0.01);
        assert_eq!(cir.shape(), &[10, 1, 2, 2]);
        assert_eq!(delays.len(), 10 * 2 * 2);
    }

    #[test]
    fn test_time_channel_cir_power() {
        let ch = TimeChannel::new(2, 2, -2, 2, 10e6);
        let (cir, _) = ch.generate_cir(5000, 0.0);

        let mut total_power = 0.0_f64;
        let count = 5000 * 2 * 2;
        for c in cir.iter() {
            total_power += (c.re * c.re + c.im * c.im) as f64;
        }
        total_power /= count as f64;
        assert!((total_power - 1.0).abs() < 0.1, "Mean power {:.4} != 1.0", total_power);
    }

    #[test]
    fn test_time_channel_apply_cir_shape() {
        let ch = TimeChannel::new(2, 1, -2, 2, 10e6);
        let signal = Array2::<Complex>::zeros((5, 100));
        let (cir, delays) = ch.generate_cir(5, 0.0);
        let output = ch.apply_cir(&signal, &cir, &delays);
        let l_tot = ch.num_lags();
        assert_eq!(output.shape(), &[5, 100 + l_tot - 1]);
    }

    #[test]
    fn test_time_channel_delay_range() {
        let ch = TimeChannel::new(1, 1, -3, 3, 10e6);
        let (_, delays) = ch.generate_cir(100, 0.01);
        for &d in &delays {
            assert!(d >= -3.0, "Delay {} < l_min", d);
            assert!(d <= 3.0, "Delay {} > l_max", d);
        }
    }

    #[test]
    fn test_time_channel_cir_to_time_channel_shape() {
        let ch = TimeChannel::new(2, 2, -2, 2, 10e6);
        let (cir, delays) = ch.generate_cir(4, 0.0);
        let h_t = ch.cir_to_time_channel(&cir, &delays, false);
        assert_eq!(h_t.shape(), &[4, 2, 2, ch.num_lags()]);
    }
}
