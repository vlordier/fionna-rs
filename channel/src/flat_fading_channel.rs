//! Flat-fading channel model.

use fionna_core::Complex;
use ndarray::{Array2, Array3};

use crate::utils::{complex_normal_sample, seeded_rng};

/// Spatial correlation matrix (Rx antenna covariance).
#[derive(Clone, Debug)]
pub struct SpatialCorrelationMatrix {
    pub matrix: Array2<f32>,
}

/// Generate random flat-fading channel realizations.
#[derive(Clone, Debug)]
pub struct GenerateFlatFadingChannel {
    pub num_tx: usize,
    pub num_rx: usize,
    pub spatial_corr: Option<SpatialCorrelationMatrix>,
}

impl GenerateFlatFadingChannel {
    #[inline]
    #[must_use]
    pub fn new(num_tx: usize, num_rx: usize) -> Self {
        Self {
            num_tx,
            num_rx,
            spatial_corr: None,
        }
    }

    /// Generate `batch_size` random flat-fading channel matrices.
    ///
    /// # Returns
    /// Channel tensors of shape `[batch_size, num_rx, num_tx]`.
    #[must_use]
    pub fn generate(&self, batch_size: usize) -> Array3<Complex> {
        self.generate_with_rng(batch_size, &mut rand::rng())
    }

    /// Generate realizations with an explicit seed for reproducibility.
    #[must_use]
    pub fn generate_seeded(&self, batch_size: usize, seed: u64) -> Array3<Complex> {
        self.generate_with_rng(batch_size, &mut seeded_rng(seed))
    }

    fn generate_with_rng(&self, batch_size: usize, rng: &mut impl rand::Rng) -> Array3<Complex> {
        let mut h = Array3::<Complex>::zeros((batch_size, self.num_rx, self.num_tx));

        for b in 0..batch_size {
            for r in 0..self.num_rx {
                for t in 0..self.num_tx {
                    h[(b, r, t)] = complex_normal_sample(&mut *rng);
                }
            }
        }

        if let Some(ref sc) = self.spatial_corr {
            apply_spatial_correlation(&mut h, &sc.matrix);
        }

        h
    }
}

/// Apply a given channel matrix to a signal and add AWGN.
#[derive(Clone, Debug)]
pub struct ApplyFlatFadingChannel {
    pub num_tx: usize,
    pub num_rx: usize,
}

impl ApplyFlatFadingChannel {
    #[inline]
    #[must_use]
    pub fn new(num_tx: usize, num_rx: usize) -> Self {
        Self { num_tx, num_rx }
    }

    /// Apply the channel and add AWGN.
    ///
    /// Computes `y[b, rx] = sum_tx h[b, rx, tx] * x[b, tx]` per batch element.
    /// `signal` must be `[batch_size, num_tx]`.
    #[must_use]
    pub fn apply(
        &self,
        signal: &Array2<Complex>,
        channel: &Array3<Complex>,
        noise_power: f32,
    ) -> Array2<Complex> {
        let batch_size = channel.shape()[0];
        assert_eq!(signal.shape(), &[batch_size, self.num_tx]);

        let mut received = Array2::<Complex>::zeros((batch_size, self.num_rx));

        for b in 0..batch_size {
            for r in 0..self.num_rx {
                let mut val_re: f32 = 0.0;
                let mut val_im: f32 = 0.0;
                for t in 0..self.num_tx {
                    let h_r_t = channel[(b, r, t)];
                    let x_t = signal[(b, t)];
                    val_re += h_r_t.re * x_t.re - h_r_t.im * x_t.im;
                    val_im += h_r_t.re * x_t.im + h_r_t.im * x_t.re;
                }
                received[(b, r)] = Complex::new(val_re, val_im);
            }
        }

        if noise_power > 0.0 {
            received = crate::awgn::AWGN.add_noise(&received, noise_power);
        }

        received
    }
}

/// Combined flat-fading channel: generates random channel and applies it.
#[derive(Clone, Debug)]
pub struct FlatFadingChannel {
    pub num_tx: usize,
    pub num_rx: usize,
}

impl FlatFadingChannel {
    #[inline]
    #[must_use]
    pub fn new(num_tx: usize, num_rx: usize) -> Self {
        Self { num_tx, num_rx }
    }

    /// Generate a random channel and apply it to the signal.
    ///
    /// `signal` must be `[1, num_tx]` (one batch element).
    ///
    /// # Returns
    /// `(channel, received_signal)` with shapes `[1, num_rx, num_tx]` and `[1, num_rx]`.
    #[must_use]
    pub fn operator(
        &self,
        signal: &Array2<Complex>,
        noise_power: f32,
    ) -> (Array3<Complex>, Array2<Complex>) {
        let gen = GenerateFlatFadingChannel::new(self.num_tx, self.num_rx);
        let channel = gen.generate(1);

        let app = ApplyFlatFadingChannel::new(self.num_tx, self.num_rx);
        let received = app.apply(signal, &channel, noise_power);

        (channel, received)
    }
}

fn cholesky_decompose(matrix: &Array2<f32>) -> Option<Array2<f32>> {
    let n = matrix.ncols();
    if n != matrix.nrows() {
        return None;
    }
    let mut l = Array2::<f32>::zeros((n, n));
    for i in 0..n {
        for j in 0..=i {
            let mut sum: f32 = if j == i { 0.0 } else { l[(i, j)] * l[(i, j)] };
            if j < i {
                for k in 0..j {
                    sum += l[(i, k)] * l[(j, k)];
                }
            }
            let val = matrix[(i, j)] - sum;
            if val <= 0.0 && i == j {
                return None; // Not positive semi-definite, return identity
            }
            l[(i, j)] = val.sqrt();
        }
    }
    Some(l)
}

fn apply_spatial_correlation(h: &mut Array3<Complex>, corr: &Array2<f32>) {
    let num_rx = corr.nrows();
    if num_rx == 0 {
        return;
    }
    // Cholesky: H_corr = L @ H_iid where L L^T = corr
    let Some(l) = cholesky_decompose(corr) else {
        return; // Degenerate correlation, skip
    };
    let num_tx = h.shape()[2];
    let batch_size = h.shape()[0];
    let mut tmp = Array3::<Complex>::zeros((batch_size, num_rx, num_tx));
    for b in 0..batch_size {
        for r in 0..num_rx {
            for t in 0..num_tx {
                let mut re: f32 = 0.0;
                let mut im: f32 = 0.0;
                for j in 0..num_rx {
                    let lj = l[(r, j)];
                    if lj == 0.0 {
                        continue;
                    }
                    let h_jt = h[(b, j, t)];
                    re += lj * h_jt.re;
                    im += lj * h_jt.im;
                }
                tmp[(b, r, t)] = Complex::new(re, im);
            }
        }
    }
    *h = tmp;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generate_flat_fading_shape() {
        let gen = GenerateFlatFadingChannel::new(4, 2);
        let h = gen.generate(10);
        assert_eq!(h.shape(), &[10, 2, 4]);
    }

    #[test]
    fn test_generate_flat_fading_power() {
        let gen = GenerateFlatFadingChannel::new(2, 2);
        let h = gen.generate(5000);

        let mut total_power = 0.0_f64;
        for elem in h.iter() {
            total_power += (elem.re * elem.re + elem.im * elem.im) as f64;
        }
        total_power /= h.len() as f64;
        assert!((total_power - 1.0).abs() < 0.1, "Mean power {:.4} != 1.0", total_power);
    }

    #[test]
    fn test_generate_flat_fading_zero_mean() {
        let gen = GenerateFlatFadingChannel::new(2, 2);
        let h = gen.generate(1000);

        let n = h.len() as f64;
        let mut mean_re = 0.0_f64;
        let mut mean_im = 0.0_f64;
        for c in h.iter() {
            mean_re += c.re as f64;
            mean_im += c.im as f64;
        }
        mean_re /= n;
        mean_im /= n;

        assert!(mean_re.abs() < 0.05, "Mean re {:.6} != 0", mean_re);
        assert!(mean_im.abs() < 0.05, "Mean im {:.6} != 0", mean_im);
    }

    #[test]
    fn test_apply_flat_fading_identity_noise() {
        let gen = GenerateFlatFadingChannel::new(2, 3);
        let h = gen.generate(5);

        let app = ApplyFlatFadingChannel::new(2, 3);
        let signal = Array2::from_shape_vec(
            (5, 2),
            vec![Complex::new(1.0, 0.0); 5]
                .into_iter()
                .zip(vec![Complex::new(0.0, 1.0); 5].into_iter())
                .flat_map(|(a, b)| [a, b])
                .collect(),
        )
        .unwrap();

        let received = app.apply(&signal, &h, 0.0);
        assert_eq!(received.shape(), &[5, 3]);

        for r in 0..3 {
            let h00 = h[(0, r, 0)];
            let h01 = h[(0, r, 1)];
            let expected_re = h00.re * 1.0 - h00.im * 0.0 + h01.re * 0.0 - h01.im * 1.0;
            let expected_im = h00.re * 0.0 + h00.im * 1.0 + h01.re * 1.0 + h01.im * 0.0;
            assert!(
                (received[(0, r)].re - expected_re).abs() < 1e-10,
                "Expected re {:.4}, got {:.4}",
                expected_re,
                received[(0, r)].re
            );
            assert!(
                (received[(0, r)].im - expected_im).abs() < 1e-10,
                "Expected im {:.4}, got {:.4}",
                expected_im,
                received[(0, r)].im
            );
        }
    }

    #[test]
    fn test_flat_fading_channel_operator() {
        let ch = FlatFadingChannel::new(2, 3);
        let signal = Array2::from_shape_vec(
            (1, 2),
            vec![Complex::new(1.0, 0.0), Complex::new(0.0, 1.0)],
        )
        .unwrap();

        let (channel, received) = ch.operator(&signal, 0.0);
        assert_eq!(channel.shape(), &[1, 3, 2]);
        assert_eq!(received.shape(), &[1, 3]);
    }

    #[test]
    fn test_flat_fading_channel_with_noise() {
        let ch = FlatFadingChannel::new(4, 2);
        let signal = Array2::<Complex>::zeros((1, 4));
        let (h, y) = ch.operator(&signal, 0.01);
        assert_eq!(h.shape(), &[1, 2, 4]);
        assert_eq!(y.shape(), &[1, 2]);
    }
}
