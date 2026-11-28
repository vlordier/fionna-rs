//! OFDM transmit precoding.
//!
//! RZF precoding, effective channel computation, and codebook beamforming.
//!
//! Sionna-faithful: G = V D where V = H^H (H H^H + alpha * I)^{-1} and
//! D = diag(||v_k||_2^{-1}) so each stream has unit-norm precoding.

use ndarray::Array3;
use fionna_core::Complex;
use crate::matrix_utils::{
    mat_zeros, mat_adjoint, mat_mat_mul, mat_inverse, mat_matvec,
};

/// Build (re,im) Vec<Complex> matrix from channel array slice for symbol s.
fn channel_matrix(channel: &Array3<Complex>, s: usize) -> Vec<Vec<Complex>> {
    let num_rx = channel.dim().0;
    let num_tx = channel.dim().1;
    let mut m = mat_zeros(num_rx, num_tx);
    for a in 0..num_rx {
        for t in 0..num_tx {
            m[a][t] = channel[[a, t, s]];
        }
    }
    m
}

fn col_norm(vec: &Vec<Complex>) -> f32 {
    vec.iter().map(|c| c.re * c.re + c.im * c.im).sum::<f32>().sqrt()
}

/// Regularized zero-forcing precoder.
pub struct RZFPrecoder {
    pub num_rx: usize,
    pub num_tx: usize,
}

impl RZFPrecoder {
    pub fn new(num_rx: usize, num_tx: usize) -> Self {
        Self { num_rx, num_tx }
    }

    /// Compute RZF precoding matrix.
    ///
    /// - `channel`: `[num_rx_ant, num_tx_ant, num_data_symbols]`
    /// - `alpha`: regularization parameter
    /// - returns: `[num_tx_ant, num_tx, num_data_symbols]`
    pub fn precode(&self, channel: &Array3<Complex>, alpha: f32) -> Array3<Complex> {
        let num_rx_ant = channel.dim().0;
        let num_tx_ant = channel.dim().1;
        let num_data = channel.dim().2;

        let mut out = Array3::<Complex>::zeros((num_tx_ant, self.num_tx, num_data));

        for s in 0..num_data {
            let h = channel_matrix(channel, s);
            let h_h = mat_adjoint(&h);
            let h_h_h = mat_mat_mul(&h, &h_h); // (num_rx_ant x num_rx_ant)
            let mut reg = h_h_h.clone();
            let n = reg.len();
            for i in 0..n {
                reg[i][i] = reg[i][i] + Complex::new(alpha, 0.0);
            }
            let Some(inv) = mat_inverse(&reg) else { continue };
            let v = mat_mat_mul(&h_h, &inv); // (num_tx_ant x num_rx_ant)(num_rx_ant x num_rx_ant)
            // Sionna: G = V D where D = diag(||v_k||^{-1}), V is (M x K) with K = num_streams.
            // Here K = min(num_rx_ant, num_tx) is the number of streams.
            let streams = self.num_tx.min(num_rx_ant);
            for k in 0..streams {
                // column k of V (num_tx_ant x 1)
                let col: Vec<Complex> = (0..num_tx_ant).map(|t| v[t][k]).collect();
                let norm = col_norm(&col);
                if norm < 1e-12 { continue; }
                let d = 1.0 / norm;
                for (t, c) in col.iter().enumerate() {
                    out[[t, k, s]] = Complex::new(c.re * d, c.im * d);
                }
            }
        }

        out
    }
}

/// Computes effective channel after precoding: h_eff = H * G
pub struct PrecodedChannel {
    pub num_rx: usize,
    pub num_tx: usize,
}

impl PrecodedChannel {
    pub fn new(num_rx: usize, num_tx: usize) -> Self {
        Self { num_rx, num_tx }
    }

    pub fn compute(&self, channel: &Array3<Complex>, precoder: &Array3<Complex>) -> Array3<Complex> {
        let num_rx_ant = channel.dim().0;
        let num_tx_ant = channel.dim().1;
        let num_data = channel.dim().2;
        let num_streams = precoder.dim().1;

        let mut out = Array3::<Complex>::zeros((num_rx_ant, num_streams, num_data));

        for s in 0..num_data {
            let h = channel_matrix(channel, s); // (num_rx_ant x num_tx_ant)
            for k in 0..num_streams {
                for a in 0..num_rx_ant {
                    let mut sum = Complex::new(0.0, 0.0);
                    for t in 0..num_tx_ant {
                        // h_eff[a,k] = sum_t H[a,t] * G[t,k]
                        let g = precoder[[t, k, s]];
                        let h_at = h[a][t];
                        sum = sum + Complex::new(
                            h_at.re * g.re - h_at.im * g.im,
                            h_at.re * g.im + h_at.im * g.re,
                        );
                    }
                    out[[a, k, s]] = sum;
                }
            }
        }

        out
    }
}

/// Codebook-based beamforming precoded channel.
pub struct CBFPrecodedChannel {
    pub num_rx: usize,
    pub num_tx: usize,
}

impl CBFPrecodedChannel {
    pub fn new(num_rx: usize, num_tx: usize) -> Self {
        Self { num_rx, num_tx }
    }

    /// Compute effective channel after codebook beamforming (identical to precoded channel math).
    pub fn compute(&self, channel: &Array3<Complex>, precoder: &Array3<Complex>) -> Array3<Complex> {
        let pc = PrecodedChannel::new(self.num_rx, self.num_tx);
        pc.compute(channel, precoder)
    }
}

#[cfg(test)]
mod tests {
    use rand::Rng;
    use super::*;

    #[test]
    fn test_rzf_precoder_unit_norm_columns() {
        let num_rx_ant = 3;
        let num_tx_ant = 2;
        let streams = 2;
        let num_data = 1;

        let channel = Array3::from_shape_vec(
            (num_rx_ant, num_tx_ant, num_data),
            (0..num_rx_ant * num_tx_ant * num_data)
                .map(|_| Complex::new(rand::random::<f32>() * 0.5 + 0.2, rand::random::<f32>() * 0.5))
                .collect(),
        )
        .unwrap();

        let precoder = RZFPrecoder::new(streams, num_tx_ant);
        let out = precoder.precode(&channel, 0.1);
        assert_eq!(out.shape(), &[num_tx_ant, streams, num_data]);
        // Unit-norm columns
        for k in 0..streams {
            let mut norm = 0.0f32;
            for t in 0..num_tx_ant {
                let c = out[[t, k, 0]];
                norm += c.re * c.re + c.im * c.im;
            }
            assert!((norm.sqrt() - 1.0).abs() < 1e-2, "column {} norm {}", k, norm.sqrt());
        }
    }

    #[test]
    fn test_precoded_channel() {
        let num_rx_ant = 2;
        let num_tx_ant = 2;
        let num_data = 4;

        let channel = Array3::<Complex>::from_shape_vec(
            (num_rx_ant, num_tx_ant, num_data),
            vec![Complex::new(0.7, 0.1); num_rx_ant * num_tx_ant * num_data],
        )
        .unwrap();

        let precoder = Array3::<Complex>::from_shape_vec(
            (num_tx_ant, 1, num_data),
            vec![Complex::new(0.7, 0.0); num_tx_ant * num_data],
        )
        .unwrap();

        let pc = PrecodedChannel::new(1, 1);
        let out = pc.compute(&channel, &precoder);
        assert_eq!(out.shape(), &[num_rx_ant, 1, num_data]);
        // Check: h_eff[a,0,s] = sum_t H[a,t] * 0.7 = 2 * 0.7 * 0.7 = 0.98
        for a in 0..num_rx_ant {
            for s in 0..num_data {
                let expected = Complex::new(0.98, 0.14);
                assert!((out[[a, 0, s]].re - expected.re).abs() < 1e-4);
                assert!((out[[a, 0, s]].im - expected.im).abs() < 1e-4);
            }
        }
    }
}
