//! OFDM channel model.

use fionna_core::Complex;
use ndarray::Array3;

use crate::utils::{complex_normal_sample, normal_box_muller, seeded_rng};

/// OFDM channel model.
#[derive(Clone, Debug)]
pub struct OFDMChannel {
    pub channel_model: String,
    pub num_rx: usize,
    pub num_tx: usize,
    pub fft_size: usize,
    pub num_symbols: usize,
}

impl OFDMChannel {
    #[inline]
    #[must_use]
    pub fn new(
        channel_model: &str,
        num_rx: usize,
        num_tx: usize,
        fft_size: usize,
        num_symbols: usize,
    ) -> Self {
        Self {
            channel_model: channel_model.to_string(),
            num_rx,
            num_tx,
            fft_size,
            num_symbols,
        }
    }

    /// Generate per-subcarrier channel response.
    #[must_use]
    pub fn generate_channel_response(&self, batch_size: usize) -> Array3<Complex> {
        self.generate_channel_response_with_rng(batch_size, &mut rand::rng())
    }

    /// Generate per-subcarrier channel response with an explicit seed.
    #[must_use]
    pub fn generate_channel_response_seeded(&self, batch_size: usize, seed: u64) -> Array3<Complex> {
        self.generate_channel_response_with_rng(batch_size, &mut seeded_rng(seed))
    }

    fn generate_channel_response_with_rng(&self, batch_size: usize, rng: &mut impl rand::Rng) -> Array3<Complex> {
        let num_subcarriers = self.fft_size;
        let num_tx = self.num_tx;
        let mut h = Array3::<Complex>::zeros((batch_size, num_subcarriers, num_tx));

        for b in 0..batch_size {
            for s in 0..num_subcarriers {
                for t in 0..num_tx {
                    h[(b, s, t)] = complex_normal_sample(&mut *rng);
                }
            }
        }

        h
    }

    /// Apply per-subcarrier channel response to received OFDM signal.
    #[must_use]
    pub fn apply_channel(
        &self,
        received_signal: &Array3<Complex>,
        channel: &Array3<Complex>,
        noise_power: f32,
    ) -> Array3<Complex> {
        self.apply_channel_with_rng(received_signal, channel, noise_power, &mut rand::rng())
    }

    /// Apply with a deterministic RNG for reproducible noise.
    #[must_use]
    pub fn apply_channel_seeded(
        &self,
        received_signal: &Array3<Complex>,
        channel: &Array3<Complex>,
        noise_power: f32,
        seed: u64,
    ) -> Array3<Complex> {
        self.apply_channel_with_rng(received_signal, channel, noise_power, &mut seeded_rng(seed))
    }

    fn apply_channel_with_rng(
        &self,
        received_signal: &Array3<Complex>,
        channel: &Array3<Complex>,
        noise_power: f32,
        rng: &mut impl rand::Rng,
    ) -> Array3<Complex> {
        let batch = received_signal.shape()[0];
        let num_subcarriers = self.fft_size;
        let num_rx = self.num_rx;

        let mut output = Array3::<Complex>::zeros((batch, num_subcarriers, num_rx));

        for b in 0..batch {
            for s in 0..num_subcarriers {
                for r in 0..num_rx {
                    let mut val_re: f32 = 0.0;
                    let mut val_im: f32 = 0.0;
                    for t in 0..num_rx {
                        let h_val = channel[(b, s, 0)];
                        let rx_val = received_signal[(b, s, t % num_rx)];
                        val_re += h_val.re * rx_val.re - h_val.im * rx_val.im;
                        val_im += h_val.re * rx_val.im + h_val.im * rx_val.re;
                    }
                    output[(b, s, r)] = Complex::new(val_re, val_im);
                }
            }
        }

        if noise_power > 0.0 {
            let sigma = (noise_power * 0.5_f32).sqrt();
            for elem in output.iter_mut() {
                elem.re += normal_box_muller(&mut *rng) * sigma;
                elem.im += normal_box_muller(&mut *rng) * sigma;
            }
        }

        output
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ofdm_channel_response_shape() {
        let ch = OFDMChannel::new("flat_fading", 2, 1, 64, 10);
        let h = ch.generate_channel_response(5);
        assert_eq!(h.shape(), &[5, 64, 1]);
    }

    #[test]
    fn test_ofdm_per_subcarrier_response() {
        let ch = OFDMChannel::new("frequency_selective", 2, 2, 128, 1);
        let h = ch.generate_channel_response(3);
        let mut unique = 0;
        for s in 0..127 {
            if h[(0, s, 0)] != h[(0, s + 1, 0)] {
                unique += 1;
            }
        }
        assert!(unique > 100, "Only {} unique subcarriers", unique);
    }

    #[test]
    fn test_ofdm_channel_apply_shape() {
        let ch = OFDMChannel::new("flat_fading", 4, 1, 64, 5);
        let signal = Array3::<Complex>::zeros((5, 64, 4));
        let channel = ch.generate_channel_response(5);
        let output = ch.apply_channel(&signal, &channel, 0.0);
        assert_eq!(output.shape(), &[5, 64, 4]);
    }

    #[test]
    fn test_ofdm_channel_apply_with_noise() {
        let ch = OFDMChannel::new("awgn", 2, 1, 32, 1);
        let signal = Array3::from_shape_vec((1, 32, 2), vec![Complex::new(1.0, 0.0); 64]).unwrap();
        let channel = ch.generate_channel_response(1);
        let output = ch.apply_channel(&signal, &channel, 0.1);
        assert_eq!(output.shape(), &[1, 32, 2]);

        for s in 0..32 {
            let diff_re = (output[(0, s, 0)].re - channel[(0, s, 0)].re).abs();
            let diff_im = (output[(0, s, 0)].im - channel[(0, s, 0)].im).abs();
            assert!(diff_re > 0.0 || diff_im > 0.0, "No noise at subcarrier {}", s);
        }
    }

    #[test]
    fn test_ofdm_channel_zero_noise_apply() {
        let ch = OFDMChannel::new("flat_fading", 2, 1, 16, 1);
        let signal = Array3::from_shape_vec((1, 16, 2), vec![Complex::new(1.0, 0.0); 32]).unwrap();
        let channel = ch.generate_channel_response(1);
        let output = ch.apply_channel(&signal, &channel, 0.0);
        assert_eq!(output.shape(), &[1, 16, 2]);
    }
}
