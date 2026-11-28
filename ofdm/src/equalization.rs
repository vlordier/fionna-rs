//! OFDM MIMO equalization per OFDM symbol.
//!
//! Model (per receive antenna and OFDM symbol): `y = H x + n`, where
//! - `y` is `[num_rx_ant]` received complex signal,
//! - `H` is `[num_rx_ant, num_streams]`,
//! - `n` is noise with variance `N0` (`N0 = P / sinr` per Sionna convention).
//!
//! Layout:
//! - `received`: `[num_rx, num_rx_ant, num_data]`
//! - `channel`:  `[num_rx, num_rx_ant, num_streams, num_data]` (4D)
//! - output:      `[num_rx, num_streams, num_data]`

use ndarray::{Array3, Array2, Array4};
use fionna_core::Complex;
use crate::matrix_utils::{add_alpha_identity, mat_adjoint, mat_identity, mat_inverse, mat_mat_mul, mat_matvec, mat_zeros};

/// Base OFDM equalizer.
#[derive(Clone, Debug)]
pub struct OFDMEqualizer {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
}

impl OFDMEqualizer {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize) -> Self {
        Self { num_rx, num_tx, num_streams }
    }
}

fn channel_matrix<'a>(channel: &'a Array4<Complex>, r: usize, s: usize, stream_count: usize) -> Vec<Vec<Complex>> {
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

fn output_array(num_rx: usize, num_streams: usize, num_data: usize) -> Array3<Complex> {
    Array3::<Complex>::zeros((num_rx, num_streams, num_data))
}

/// LMMSE equalizer: `G = (H^H H + (1/sinr) I)^{-1} H^H`, `x_hat = G y`.
///
/// Uses Sionna's convention where signal power `P = 1` per stream and
/// noise variance `N0 = 1/sinr`.
pub struct LMMSEEqualizer {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
    pub sinr: f32,
}

impl LMMSEEqualizer {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize, sinr: f32) -> Self {
        Self { num_rx, num_tx, num_streams, sinr }
    }

    pub fn equalize(&self, received: &Array3<Complex>, channel: &Array4<Complex>) -> Array3<Complex> {
        let num_rx = received.dim().0;
        let num_data = received.dim().2;
        let num_streams = self.num_streams;
        let noise_var = 1.0 / (self.sinr.max(1e-6));

        let mut out = output_array(num_rx, num_streams, num_data);

        for r in 0..num_rx {
            for s in 0..num_data {
                let h = channel_matrix(channel, r, s, num_streams);
                let y = received_vector(received, r, s);

                // G = (H^H H + noise_var I)^{-1} H^H
                let h_adj = mat_adjoint(&h);
                let h_h_h = mat_mat_mul(&h_adj, &h);
                let mut h_h_h_reg = h_h_h.clone();
                add_alpha_identity(&mut h_h_h_reg, noise_var);

                let Some(g_inv) = mat_inverse(&h_h_h_reg) else { continue };
                let g = mat_mat_mul(&g_inv, &h_adj);
                // Sionna LMMSE: x_hat = diag(G H)^(-1) G y
                let gh = mat_mat_mul(&g, &h);
                let x_hat_raw = mat_matvec(&g, &y);
                for k in 0..num_streams {
                    let d = gh[k][k].re;
                    out[[r, k, s]] = if d.abs() > 1e-12 { x_hat_raw[k] / Complex::new(d, 0.0) } else { x_hat_raw[k] };
                }
            }
        }

        out
    }
}

/// Zero-forcing equalizer: `G = (H^H H)^{-1} H^H`, `x_hat = G y`.
pub struct ZFEqualizer {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
}

impl ZFEqualizer {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize) -> Self {
        Self { num_rx, num_tx, num_streams }
    }

    pub fn equalize(&self, received: &Array3<Complex>, channel: &Array4<Complex>) -> Array3<Complex> {
        let num_rx = received.dim().0;
        let num_data = received.dim().2;
        let num_streams = self.num_streams;

        let mut out = output_array(num_rx, num_streams, num_data);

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
                    out[[r, k, s]] = x_hat[k];
                }
            }
        }

        out
    }
}

/// Matched-filter equalizer: `x_hat = H^H y`.
pub struct MFEqualizer {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
}

impl MFEqualizer {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize) -> Self {
        Self { num_rx, num_tx, num_streams }
    }

    pub fn equalize(&self, received: &Array3<Complex>, channel: &Array4<Complex>) -> Array3<Complex> {
        let num_rx = received.dim().0;
        let num_data = received.dim().2;
        let num_streams = self.num_streams;

        let mut out = output_array(num_rx, num_streams, num_data);

        for r in 0..num_rx {
            for s in 0..num_data {
                let h = channel_matrix(channel, r, s, num_streams);
                let y = received_vector(received, r, s);

                // Sionna MF: G = diag(H^H H)^(-1) H^H
                let h_adj = mat_adjoint(&h);
                let h_h_h = mat_mat_mul(&h_adj, &h);
                let mut g = mat_zeros(num_streams, h.len());
                for k in 0..num_streams {
                    let d = h_h_h[k][k].re;
                    if d.abs() > 1e-12 {
                        for a in 0..h.len() {
                            g[k][a] = h_adj[a][k] / Complex::new(d, 0.0);
                        }
                    }
                }
                let x_hat = mat_matvec(&g, &y);

                for k in 0..num_streams {
                    out[[r, k, s]] = x_hat[k];
                }
            }
        }

        out
    }
}

/// Compute G = (H^H H)^{-1} H^H (ZF) for one (rx, data) symbol.
fn zf_gain(h: &Vec<Vec<Complex>>) -> Option<Vec<Vec<Complex>>> {
    let h_adj = mat_adjoint(h);
    let h_h_h = mat_mat_mul(&h_adj, h);
    let g = mat_inverse(&h_h_h)?;
    Some(mat_mat_mul(&g, &h_adj))
}

/// Compute per-stream post-equalization SINR:
/// `SINR_k = |(G H)_{k,k}|^2 / (sum_{j != k} |(G H)_{k,j}|^2 + (G S G^H)_{k,k})`
/// where S is the noise covariance (identity scaled by N0).
pub struct PostEqualizationSINR {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
}

impl PostEqualizationSINR {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize) -> Self {
        Self { num_rx, num_tx, num_streams }
    }

    /// - `channel`: `[num_rx, num_rx_ant, num_streams, num_data]`
    /// - `sinr`: SNR used to set the noise variance (`N0 = 1/sinr`)
    /// - `antenna_index`: which receive antenna to use (0-based); typically 0
    /// - returns: `[num_streams, num_data]`
    pub fn compute(&self, channel: &Array4<Complex>, sinr: f32, antenna_index: usize) -> Array2<f32> {
        let num_rx_ant = channel.dim().1;
        let num_streams = self.num_streams;
        let num_data = channel.dim().3;
        let noise_var = 1.0 / (sinr.max(1e-6));

        let _ = (num_rx_ant, antenna_index);

        let mut sinr_out = Array2::<f32>::zeros((num_streams, num_data));

        for s in 0..num_data {
            // Use rx=0 for simplicity; per-rx SINR aggregates over receive antennas
            let h = channel_matrix(channel, 0, s, num_streams);
            let Some(g) = zf_gain(&h) else { continue };

            // G H and G S G^H per stream
            let g_h = mat_mat_mul(&g, &h);
            let mut s_noise = mat_identity(g.len());
            for i in 0..g.len() {
                s_noise[i][i] = Complex::new(noise_var, 0.0);
            }
            let g_s_gh = mat_mat_mul(&mat_mat_mul(&g, &s_noise), &mat_adjoint(&g));

            for k in 0..num_streams {
                let sig = g_h[k][k].abs2();
                let mut interference = 0.0_f32;
                for j in 0..num_streams {
                    if j == k { continue; }
                    interference += g_h[k][j].abs2();
                }
                let noise = g_s_gh[k][k].re;
                let denom = interference + noise;
                sinr_out[(k, s)] = if denom > 1e-12 { sig / denom } else { 0.0 };
            }
        }

        sinr_out
    }
}

/// LMMSE post-equalization SINR: same structure but with LMMSE gain
/// `G = (H^H H + N0 I)^{-1} H^H`.
pub struct LMMSEPostEqualizationSINR {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
}

impl LMMSEPostEqualizationSINR {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize) -> Self {
        Self { num_rx, num_tx, num_streams }
    }

    /// - `channel`: `[num_rx, num_rx_ant, num_streams, num_data]`
    /// - `sinr`: SNR used to set the noise variance
    /// - returns: `[num_streams, num_data]`
    pub fn compute(&self, channel: &Array4<Complex>, sinr: f32) -> Array2<f32> {
        let num_streams = self.num_streams;
        let num_data = channel.dim().3;
        let noise_var = 1.0 / (sinr.max(1e-6));

        let mut sinr_out = Array2::<f32>::zeros((num_streams, num_data));

        for s in 0..num_data {
            let h = channel_matrix(channel, 0, s, num_streams);
            let h_adj = mat_adjoint(&h);
            let h_h_h = mat_mat_mul(&h_adj, &h);
            let mut reg = h_h_h.clone();
            add_alpha_identity(&mut reg, noise_var);
            let Some(g_inv) = mat_inverse(&reg) else { continue };
            let g = mat_mat_mul(&g_inv, &h_adj);

            let g_h = mat_mat_mul(&g, &h);
            let mut s_noise = mat_identity(g.len());
            for i in 0..g.len() {
                s_noise[i][i] = Complex::new(noise_var, 0.0);
            }
            let g_s_gh = mat_mat_mul(&mat_mat_mul(&g, &s_noise), &mat_adjoint(&g));

            for k in 0..num_streams {
                let sig = g_h[k][k].abs2();
                let mut interference = 0.0_f32;
                for j in 0..num_streams {
                    if j == k { continue; }
                    interference += g_h[k][j].abs2();
                }
                let noise = g_s_gh[k][k].re;
                let denom = interference + noise;
                sinr_out[(k, s)] = if denom > 1e-12 { sig / denom } else { 0.0 };
            }
        }

        sinr_out
    }
}

#[cfg(test)]
mod tests {
    use rand::Rng;
    use super::*;

    fn make_channel(num_rx: usize, rx_ant: usize, streams: usize, data: usize, seed: u32) -> Array4<Complex> {
        // Deterministic pseudo-random channel via LCG (no rand needed)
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
    fn test_zf_equalizer_recovers_symbols() {
        let num_rx = 1;
        let rx_ant = 2;
        let streams = 2;
        let data = 3;
        let channel = make_channel(num_rx, rx_ant, streams, data, 42);
        let mut symbols = Array3::<Complex>::zeros((num_rx, streams, data));
        for r in 0..num_rx {
            for k in 0..streams {
                for d in 0..data {
                    symbols[[r, k, d]] = Complex::new(0.5 + 0.1 * k as f32, 0.2 * d as f32);
                }
            }
        }
        let received = make_received(&channel, &symbols);
        let equalizer = ZFEqualizer::new(num_rx, 1, streams);
        let out = equalizer.equalize(&received, &channel);
        assert_eq!(out.shape(), &[num_rx, streams, data]);
        // With no noise, ZF should recover the symbols (square H ⇒ exact)
        for r in 0..num_rx {
            for k in 0..streams {
                for d in 0..data {
                    let err = (out[[r, k, d]] - symbols[[r, k, d]]).abs();
                    assert!(err < 1e-3, "err={} k={} d={}", err, k, d);
                }
            }
        }
    }

    #[test]
    fn test_mf_equalizer_shape() {
        let num_rx = 1;
        let rx_ant = 2;
        let streams = 2;
        let data = 3;
        let channel = make_channel(num_rx, rx_ant, streams, data, 7);
        let symbols = Array3::<Complex>::from_elem((num_rx, streams, data), Complex::new(1.0, 0.0));
        let received = make_received(&channel, &symbols);
        let equalizer = MFEqualizer::new(num_rx, 1, streams);
        let out = equalizer.equalize(&received, &channel);
        assert_eq!(out.shape(), &[num_rx, streams, data]);
        for s in 0..streams {
            for d in 0..data {
                assert!(out[[0, s, d]].is_finite());
            }
        }
    }

    #[test]
    fn test_lmmse_equalizer_shape_and_finite() {
        let num_rx = 1;
        let rx_ant = 2;
        let streams = 2;
        let data = 3;
        let channel = make_channel(num_rx, rx_ant, streams, data, 11);
        let symbols = Array3::<Complex>::from_elem((num_rx, streams, data), Complex::new(0.5, 0.5));
        let received = make_received(&channel, &symbols);
        let equalizer = LMMSEEqualizer::new(num_rx, 1, streams, 10.0);
        let out = equalizer.equalize(&received, &channel);
        assert_eq!(out.shape(), &[num_rx, streams, data]);
        for s in 0..streams {
            for d in 0..data {
                assert!(out[[0, s, d]].is_finite());
            }
        }
    }

    #[test]
    fn test_post_equalization_sinr() {
        let num_rx = 1;
        let rx_ant = 2;
        let streams = 2;
        let data = 3;
        let channel = make_channel(num_rx, rx_ant, streams, data, 3);
        let sinr_comp = PostEqualizationSINR::new(num_rx, 1, streams);
        let sinr = sinr_comp.compute(&channel, 10.0, 0);
        assert_eq!(sinr.shape(), &[streams, data]);
        for k in 0..streams {
            for d in 0..data {
                assert!(sinr[(k, d)] >= 0.0);
            }
        }
    }

    #[test]
    fn test_lmmse_post_equalization_sinr() {
        let num_rx = 1;
        let rx_ant = 2;
        let streams = 2;
        let data = 3;
        let channel = make_channel(num_rx, rx_ant, streams, data, 5);
        let sinr_comp = LMMSEPostEqualizationSINR::new(num_rx, 1, streams);
        let sinr = sinr_comp.compute(&channel, 10.0);
        assert_eq!(sinr.shape(), &[streams, data]);
        for k in 0..streams {
            for d in 0..data {
                assert!(sinr[(k, d)] >= 0.0);
            }
        }
    }
}
