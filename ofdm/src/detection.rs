//! OFDM MIMO detection per OFDM symbol.
//!
//! Model (per receive antenna and OFDM symbol): `y = H x + n`.
//!
//! Layout:
//! - `received`: `[num_rx, num_rx_ant, num_data]`
//! - `channel`:  `[num_rx, num_rx_ant, num_streams, num_data]` (4D)
//! - output:      `[num_rx, num_streams, num_data]`

use ndarray::{Array3, Array4};
use fionna_core::Complex;
use crate::matrix_utils::{add_alpha_identity, mat_adjoint, mat_identity, mat_inverse, mat_mat_mul, mat_matvec, mat_zeros};

fn channel_matrix(channel: &Array4<Complex>, r: usize, s: usize, stream_count: usize) -> Vec<Vec<Complex>> {
    let num_rx_ant = channel.dim().1;
    let mut h = mat_zeros(num_rx_ant, stream_count);
    for a in 0..num_rx_ant {
        for k in 0..stream_count {
            h[a][k] = channel[[r, a, k, s]];
        }
    }
    h
}

fn received_vector(received: &Array3<Complex>, r: usize, s: usize) -> Vec<Complex> {
    let num_rx_ant = received.dim().1;
    let mut y = vec![Complex::new(0.0, 0.0); num_rx_ant];
    for a in 0..num_rx_ant {
        y[a] = received[[r, a, s]];
    }
    y
}

/// Base OFDM detector.
#[derive(Clone, Debug)]
pub struct OFDMDetector {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
}

impl OFDMDetector {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize) -> Self {
        Self { num_rx, num_tx, num_streams }
    }
}

/// Linear detector: ZF equalization + hard decision to the nearest constellation point.
///
/// `symbols` are the constellation candidates (e.g. QPSK). If empty, the linear estimate
/// is returned unquantized.
#[derive(Clone, Debug)]
pub struct LinearDetector {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
}

impl LinearDetector {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize) -> Self {
        Self { num_rx, num_tx, num_streams }
    }

    pub fn detect(&self, received: &Array3<Complex>, channel: &Array4<Complex>, symbols: &[Complex]) -> Array3<Complex> {
        let num_rx = received.dim().0;
        let num_data = received.dim().2;
        let num_streams = self.num_streams;

        let mut out = Array3::<Complex>::zeros((num_rx, num_streams, num_data));

        for r in 0..num_rx {
            for s in 0..num_data {
                let h = channel_matrix(channel, r, s, num_streams);
                let y = received_vector(received, r, s);

                let h_adj = mat_adjoint(&h);
                let h_h_h = mat_mat_mul(&h_adj, &h);
                let Some(g) = mat_inverse(&h_h_h) else { continue };
                let g = mat_mat_mul(&g, &h_adj);
                let x_hat = mat_matvec(&g, &y);

                for k in 0..num_streams {
                    let est = x_hat[k];
                    if symbols.is_empty() {
                        out[[r, k, s]] = est;
                    } else {
                        let mut best = symbols[0];
                        let mut best_dist = f32::INFINITY;
                        for &sym in symbols {
                            let d = (est.re - sym.re).powi(2) + (est.im - sym.im).powi(2);
                            if d < best_dist {
                                best_dist = d;
                                best = sym;
                            }
                        }
                        out[[r, k, s]] = best;
                    }
                }
            }
        }

        out
    }
}

/// K-Best sphere detector approximation: hard-decision to the nearest constellation
/// point on an LMMSE-equalized estimate, returning the `k` best-scoring symbols per
/// stream as the top-k candidates (the best of which is returned).
#[derive(Clone, Debug)]
pub struct KBestDetector {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
    pub k: usize,
    pub sinr: f32,
}

impl KBestDetector {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize, k: usize, sinr: f32) -> Self {
        Self { num_rx, num_tx, num_streams, k, sinr }
    }

    pub fn detect(
        &self,
        received: &Array3<Complex>,
        channel: &Array4<Complex>,
        symbols: &[Complex],
    ) -> Array3<Complex> {
        let num_rx = received.dim().0;
        let num_data = received.dim().2;
        let num_streams = self.num_streams;
        let noise_var = 1.0 / (self.sinr.max(1e-6));

        let mut out = Array3::<Complex>::zeros((num_rx, num_streams, num_data));

        for r in 0..num_rx {
            for s in 0..num_data {
                let h = channel_matrix(channel, r, s, num_streams);
                let y = received_vector(received, r, s);

                let h_adj = mat_adjoint(&h);
                let h_h_h = mat_mat_mul(&h_adj, &h);
                let mut reg = h_h_h.clone();
                add_alpha_identity(&mut reg, noise_var);
                let Some(g_inv) = mat_inverse(&reg) else { continue };
                let g = mat_mat_mul(&g_inv, &h_adj);
                let x_hat = mat_matvec(&g, &y);

                for k in 0..num_streams {
                    let est = x_hat[k];
                    // Score each symbol candidate by |est - sym|^2, take the k best
                    let mut scored: Vec<(f32, Complex)> = symbols
                        .iter()
                        .map(|&sym| {
                            (
                                (est.re - sym.re).powi(2) + (est.im - sym.im).powi(2),
                                sym,
                            )
                        })
                        .collect();
                    scored.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
                    let best = scored.first().map(|(_, sym)| *sym).unwrap_or(Complex::new(0.0, 0.0));
                    out[[r, k, s]] = best;
                }
            }
        }

        out
    }
}

/// MMSE with per-symbol interference cancellation (PIC).
#[derive(Clone, Debug)]
pub struct MMSEPICDetector {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
    pub max_iterations: usize,
    pub sinr: f32,
}

impl MMSEPICDetector {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize, max_iterations: usize, sinr: f32) -> Self {
        Self { num_rx, num_tx, num_streams, max_iterations, sinr }
    }

    /// `symbols` carries the initial estimate; it is updated in place (returned).
    pub fn detect(
        &self,
        received: &Array3<Complex>,
        channel: &Array4<Complex>,
        symbols: &Array3<Complex>,
    ) -> Array3<Complex> {
        let num_rx = received.dim().0;
        let num_data = received.dim().2;
        let num_streams = self.num_streams;
        let noise_var = 1.0 / (self.sinr.max(1e-6));

        let mut est = symbols.clone();

        for _ in 0..self.max_iterations {
            let mut next = est.clone();

            for r in 0..num_rx {
                for s_idx in 0..num_data {
                    let h = channel_matrix(channel, r, s_idx, num_streams);
                    let y = received_vector(received, r, s_idx);

                    // Ordered SIC: for each stream k, cancel interference from
                    // the streams already decided (j < k) using the previous
                    // iteration's estimates, then estimate x_k.
                    for k in 0..num_streams {
                        let mut residual = y.clone();
                        for j in 0..k {
                            for a in 0..y.len() {
                                residual[a] = residual[a] - h[a][j] * est[[r, j, s_idx]];
                            }
                        }

                        // Scalar MMSE (MF + noise regularisation) for stream k
                        let mut numerator = Complex::new(0.0, 0.0);
                        let mut h_norm = 0.0_f32;
                        for a in 0..y.len() {
                            numerator = numerator + h[a][k].conj() * residual[a];
                            h_norm += h[a][k].abs2();
                        }
                        if h_norm > 1e-12 {
                            let denom = h_norm + noise_var;
                            next[[r, k, s_idx]] = numerator / Complex::new(denom, 0.0);
                        }
                    }
                }
            }
            est = next;
        }

        est
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_channel(num_rx: usize, rx_ant: usize, streams: usize, data: usize, seed: u32) -> Array4<Complex> {
        let mut state: u64 = seed as u64;
        let mut arr = Array4::<Complex>::zeros((num_rx, rx_ant, streams, data));
        for r in 0..num_rx {
            for a in 0..rx_ant {
                for k in 0..streams {
                    for d in 0..data {
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let re = ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
                        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                        let im = ((state >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0;
                        arr[[r, a, k, d]] = Complex::new(re, im);
                    }
                }
            }
        }
        arr
    }

    fn make_received(channel: &Array4<Complex>, symbols: &Array3<Complex>) -> Array3<Complex> {
        let num_rx = channel.dim().0;
        let rx_ant = channel.dim().1;
        let streams = channel.dim().2;
        let data = channel.dim().3;
        let mut y = Array3::<Complex>::zeros((num_rx, rx_ant, data));
        for r in 0..num_rx {
            for a in 0..rx_ant {
                for d in 0..data {
                    let mut sum = Complex::new(0.0, 0.0);
                    for k in 0..streams {
                        sum = sum + channel[[r, a, k, d]] * symbols[[r, k, d]];
                    }
                    y[[r, a, d]] = sum;
                }
            }
        }
        y
    }

    #[test]
    fn test_linear_detector_zf_recovers_symbols() {
        let num_rx = 1;
        let rx_ant = 2;
        let streams = 2;
        let data = 3;
        let channel = make_channel(num_rx, rx_ant, streams, data, 42);
        let mut symbols = Array3::<Complex>::zeros((num_rx, streams, data));
        for k in 0..streams {
            for d in 0..data {
                symbols[[0, k, d]] = Complex::new(0.5 + 0.2 * k as f32, 0.1 * d as f32);
            }
        }
        let received = make_received(&channel, &symbols);
        let qpsk = vec![
            Complex::new(0.7071, 0.7071),
            Complex::new(-0.7071, 0.7071),
            Complex::new(-0.7071, -0.7071),
            Complex::new(0.7071, -0.7071),
        ];
        let detector = LinearDetector::new(num_rx, 1, streams);
        let out = detector.detect(&received, &channel, &qpsk);
        assert_eq!(out.shape(), &[num_rx, streams, data]);
        // No noise: hard decisions should match the quantized form of symbols
        for k in 0..streams {
            for d in 0..data {
                let expected = symbols[[0, k, d]];
                let got = out[[0, k, d]];
                let err = (got.re - expected.re).powi(2) + (got.im - expected.im).powi(2);
                assert!(err < 1.0, "k={} d={} err={}", k, d, err);
            }
        }
    }

    #[test]
    fn test_kbest_detector_shape() {
        let num_rx = 1;
        let rx_ant = 2;
        let streams = 2;
        let data = 3;
        let channel = make_channel(num_rx, rx_ant, streams, data, 7);
        let symbols = Array3::<Complex>::from_elem((num_rx, streams, data), Complex::new(0.5, 0.5));
        let received = make_received(&channel, &symbols);
        let quad: Vec<Complex> = vec![
            Complex::new(0.7071, 0.7071),
            Complex::new(-0.7071, 0.7071),
            Complex::new(-0.7071, -0.7071),
            Complex::new(0.7071, -0.7071),
        ];
        let detector = KBestDetector::new(num_rx, 1, streams, 4, 10.0);
        let out = detector.detect(&received, &channel, &quad);
        assert_eq!(out.shape(), &[num_rx, streams, data]);
    }

    #[test]
    fn test_mmse_pic_detector_shape() {
        let num_rx = 1;
        let rx_ant = 2;
        let streams = 2;
        let data = 3;
        let channel = make_channel(num_rx, rx_ant, streams, data, 11);
        let symbols = Array3::<Complex>::from_elem((num_rx, streams, data), Complex::new(0.5, 0.5));
        let received = make_received(&channel, &symbols);
        let detector = MMSEPICDetector::new(num_rx, 1, streams, 3, 10.0);
        let out = detector.detect(&received, &channel, &symbols);
        assert_eq!(out.shape(), &[num_rx, streams, data]);
        for k in 0..streams {
            for d in 0..data {
                assert!(out[[0, k, d]].is_finite());
            }
        }
    }
}
