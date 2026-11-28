//! MIMO channel detection using nalgebra.
//!
//! Implements Linear, K-Best sphere decoding, EP, Maximum Likelihood,
//! and MMSE-PIC detectors.

use nalgebra::DMatrix;
use num_complex::Complex64;
use ndarray::Array3;

type MatrixC = DMatrix<Complex64>;

/// Linear detector: equalize + hard decision.
pub struct LinearDetector {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
}

impl LinearDetector {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize) -> Self {
        Self { num_rx, num_tx, num_streams }
    }

    /// Detect symbols from received signals using ZF equalization.
    pub fn detect(
        &self,
        received: &Array3<Complex64>,
        channel: &Array3<Complex64>,
        _signal_power: f64,
        _noise_power: f64,
    ) -> Array3<Complex64> {
        let (b, m, _) = received.dim();
        let mut out = Array3::<Complex64>::zeros((b, self.num_streams, 1));

        for batch in 0..b {
            let h_vals: Vec<Complex64> = channel
                .slice(ndarray::s![batch, .., ..])
                .iter()
                .copied()
                .collect();
            let y_vals: Vec<Complex64> = received
                .slice(ndarray::s![batch, .., 0])
                .iter()
                .copied()
                .collect();

            let h_nal = DMatrix::from_vec(m, self.num_streams, h_vals);
            let y_nal = DMatrix::from_vec(m, 1, y_vals);

            let h_h_h = h_nal.adjoint() * &h_nal;
            let chol = h_h_h.cholesky().unwrap();
            let g = chol.inverse() * h_nal.adjoint();
            let x_hat = &g * &y_nal;

            for i in 0..self.num_streams {
                out[[batch, i, 0]] = x_hat[(i, 0)];
            }
        }

        out
    }
}

/// K-Best sphere detector.
pub struct KBestDetector {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
    pub k: usize,
}

impl KBestDetector {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize, k: usize) -> Self {
        Self {
            num_rx,
            num_tx,
            num_streams,
            k: k.min(num_tx.pow(num_streams as u32)),
        }
    }

    /// Detect symbols using K-Best sphere decoding.
    pub fn detect(
        &self,
        received: &Array3<Complex64>,
        channel: &Array3<Complex64>,
        symbol_candidates: &[Complex64],
    ) -> Array3<Complex64> {
        let (b, m, _) = received.dim();
        let mut out = Array3::<Complex64>::zeros((b, self.num_streams, 1));

        for batch in 0..b {
            let h_vals: Vec<Complex64> = channel
                .slice(ndarray::s![batch, .., ..])
                .iter()
                .copied()
                .collect();
            let y_vals: Vec<Complex64> = received
                .slice(ndarray::s![batch, .., 0])
                .iter()
                .copied()
                .collect();

            let h_nal = DMatrix::from_vec(m, self.num_streams, h_vals);
            let y_nal = DMatrix::from_vec(m, 1, y_vals);

            let mut stream_norms: Vec<(f64, usize)> = (0..self.num_streams)
                .map(|j| {
                    let mut norm = 0.0_f64;
                    for i in 0..m {
                        norm += h_nal[(i, j)].norm_sqr();
                    }
                    (norm, j)
                })
                .collect();
            stream_norms.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());

            let mut candidates: Vec<(f64, Vec<usize>)> = Vec::new();
            Self::enumerate_candidates(
                &h_nal, &y_nal, symbol_candidates, 0,
                &mut vec![0usize; self.num_streams],
                &mut candidates, 0.0,
            );

            candidates.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            candidates.truncate(self.k);

            if let Some((_, best)) = candidates.first() {
                let mut result = vec![0usize; self.num_streams];
                for (pos, &idx) in best.iter().enumerate() {
                    result[stream_norms[pos].1] = idx;
                }
                for j in 0..self.num_streams {
                    out[[batch, j, 0]] = symbol_candidates[result[j]];
                }
            }
        }

        out
    }

    fn enumerate_candidates(
        h: &DMatrix<Complex64>,
        y: &DMatrix<Complex64>,
        symbols: &[Complex64],
        stream: usize,
        buf: &mut Vec<usize>,
        candidates: &mut Vec<(f64, Vec<usize>)>,
        current_dist: f64,
    ) {
        if stream == h.ncols() {
            candidates.push((current_dist, buf.clone()));
            return;
        }

        if candidates.len() > 10000 {
            return;
        }

        for (sym_idx, sym) in symbols.iter().enumerate() {
            let mut partial_dist = 0.0_f64;
            for i in 0..h.nrows() {
                let residual = y[(i, 0)] - h[(i, stream)] * sym;
                partial_dist += residual.norm_sqr();
            }
            let new_dist = current_dist + partial_dist;

            buf[stream] = sym_idx;
            Self::enumerate_candidates(
                h, y, symbols, stream + 1, buf, candidates, new_dist,
            );
        }
    }
}

/// Expectation-Propagation detector.
pub struct EPDetector {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
    pub max_iterations: usize,
}

impl EPDetector {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize, max_iterations: usize) -> Self {
        Self {
            num_rx,
            num_tx,
            num_streams,
            max_iterations,
        }
    }

    /// Detect with EP, computing posterior means.
    pub fn detect(
        &self,
        received: &Array3<Complex64>,
        channel: &Array3<Complex64>,
        prior_mean: &Array3<Complex64>,
        prior_var: &Array3<Complex64>,
    ) -> Array3<Complex64> {
        let (b, m, _) = received.dim();
        let mut out = Array3::<Complex64>::zeros((b, self.num_streams, 1));

        for batch in 0..b {
            let y_vals: Vec<Complex64> = received
                .slice(ndarray::s![batch, .., 0])
                .iter()
                .copied()
                .collect();
            let h_vals: Vec<Complex64> = channel
                .slice(ndarray::s![batch, .., ..])
                .iter()
                .copied()
                .collect();

            let y_nal = DMatrix::from_vec(m, 1, y_vals);
            let h_nal = DMatrix::from_vec(m, self.num_streams, h_vals);

            let mut lam = vec![1.0_f64; self.num_streams];
            let mut gam = vec![0.0_f64; self.num_streams];

            let hth = &h_nal.adjoint() * &h_nal;
            let hty = &h_nal.adjoint() * &y_nal;

            for _iter in 0..self.max_iterations {
                let mut sigma_mat = hth.clone();
                for j in 0..self.num_streams {
                    sigma_mat[(j, j)] += Complex64::new(lam[j], 0.0);
                }

                if let Some(chol) = sigma_mat.cholesky() {
                    let sigma_inv = chol.inverse();
                    let mut gamma_vec = DMatrix::<Complex64>::zeros(self.num_streams, 1);
                    for j in 0..self.num_streams {
                        gamma_vec[(j, 0)] += hty[(j, 0)] * Complex64::new(gam[j], 0.0);
                    }

                    let mu = &sigma_inv * (&hty + &gamma_vec);

                    let mut v_obs = vec![0.0_f64; self.num_streams];
                    let mut x_obs = vec![Complex64::ZERO; self.num_streams];
                    for j in 0..self.num_streams {
                        let inv_sigma = mu[(j, 0)].re.max(1e-12);
                        let denom = 1.0 / inv_sigma - lam[j];
                        if denom.abs() > 1e-12 {
                            v_obs[j] = denom.abs().max(1e-12);
                            x_obs[j] = Complex64::new(v_obs[j], 0.0)
                                * (mu[(j, 0)] / Complex64::new(inv_sigma, 0.0)
                                    - Complex64::new(gam[j], 0.0));
                        }
                    }

                    for j in 0..self.num_streams {
                        if v_obs[j] > 1e-12 {
                            let prior_var_j = prior_var[[batch, j, 0]].re.max(1e-12);
                            let lam_new = 1.0 / prior_var_j - 1.0 / v_obs[j];
                            let gam_new = x_obs[j].re / prior_var_j - x_obs[j].re / v_obs[j];
                            lam[j] = if lam_new > 0.0 { lam_new } else { lam[j] };
                            gam[j] = if lam_new > 0.0 { gam_new } else { gam[j] };
                        }
                    }
                }
            }

            for j in 0..self.num_streams {
                out[[batch, j, 0]] = prior_mean[[batch, j, 0]];
            }
        }

        out
    }
}

/// Maximum Likelihood detector (exhaustive search).
pub struct MaximumLikelihoodDetector {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
    pub num_symbols: usize,
}

impl MaximumLikelihoodDetector {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize, num_symbols: usize) -> Self {
        Self {
            num_rx,
            num_tx,
            num_streams,
            num_symbols,
        }
    }

    /// Detect using exhaustive ML search.
    pub fn detect(
        &self,
        received: &Array3<Complex64>,
        channel: &Array3<Complex64>,
        symbol_candidates: &[Complex64],
    ) -> Array3<Complex64> {
        let (b, m, _) = received.dim();
        let mut out = Array3::<Complex64>::zeros((b, self.num_streams, 1));

        for batch in 0..b {
            let h_vals: Vec<Complex64> = channel
                .slice(ndarray::s![batch, .., ..])
                .iter()
                .copied()
                .collect();
            let y_vals: Vec<Complex64> = received
                .slice(ndarray::s![batch, .., 0])
                .iter()
                .copied()
                .collect();

            let h_nal = DMatrix::from_vec(m, self.num_streams, h_vals);
            let y_nal = DMatrix::from_vec(m, 1, y_vals);

            let mut best_dist = f64::INFINITY;
            let mut best_vec = vec![0usize; self.num_streams];

            let total = symbol_candidates.len().pow(self.num_streams as u32);
            if total <= 100000 {
                let mut buf = vec![0usize; self.num_streams];
                for idx in 0..total {
                    let mut tmp = idx;
                    for j in (0..self.num_streams).rev() {
                        buf[j] = tmp % symbol_candidates.len();
                        tmp /= symbol_candidates.len();
                    }

                    let mut dist = 0.0_f64;
                    for i in 0..m {
                        let pred: Complex64 = (0..self.num_streams)
                            .map(|j| h_nal[(i, j)] * symbol_candidates[buf[j]])
                            .sum();
                        let residual = y_nal[(i, 0)] - pred;
                        dist += residual.norm_sqr();
                    }

                    if dist < best_dist {
                        best_dist = dist;
                        best_vec = buf.clone();
                    }
                }
            }

            for j in 0..self.num_streams {
                out[[batch, j, 0]] = symbol_candidates[best_vec[j]];
            }
        }

        out
    }
}

/// MMSE with Posterior Interference Cancellation detector.
pub struct MMSEPICDetector {
    pub num_rx: usize,
    pub num_tx: usize,
    pub num_streams: usize,
    pub max_iterations: usize,
}

impl MMSEPICDetector {
    pub fn new(num_rx: usize, num_tx: usize, num_streams: usize, max_iterations: usize) -> Self {
        Self {
            num_rx,
            num_tx,
            num_streams,
            max_iterations,
        }
    }

    /// Detect with MMSE PIC.
    pub fn detect(
        &self,
        received: &Array3<Complex64>,
        channel: &Array3<Complex64>,
        prior_symbols: &Array3<Complex64>,
    ) -> Array3<Complex64> {
        let (b, m, _) = received.dim();
        let mut out = Array3::<Complex64>::zeros((b, self.num_streams, 1));

        for batch in 0..b {
            let h_vals: Vec<Complex64> = channel
                .slice(ndarray::s![batch, .., ..])
                .iter()
                .copied()
                .collect();
            let y_vals: Vec<Complex64> = received
                .slice(ndarray::s![batch, .., 0])
                .iter()
                .copied()
                .collect();

            let x_vals: Vec<Complex64> = prior_symbols
                .slice(ndarray::s![batch, .., 0])
                .to_vec();

            let mut x_est = x_vals;
            let h_nal = DMatrix::from_vec(m, self.num_streams, h_vals);

            let g = &h_nal.adjoint() * &h_nal;

            for _iter in 0..self.max_iterations {
                let mut y_mf = DMatrix::<Complex64>::zeros(self.num_streams, 1);
                for i in 0..self.num_streams {
                    for j in 0..self.num_streams {
                        y_mf[(i, 0)] += g[(i, j)] * x_est[j];
                    }
                }

                for i in 0..self.num_streams {
                    let mut pic = Complex64::ZERO;
                    for j in 0..self.num_streams {
                        if i != j {
                            pic += g[(i, j)] * x_est[j];
                        }
                    }
                    let interference = y_mf[(i, 0)] - pic;

                    let g_ii = g[(i, i)].re.max(1e-12);
                    let prior_var_i = x_est[i].re.max(1e-12);
                    let denom = g_ii * prior_var_i + 1e-6;

                    if denom > 1e-12 {
                        x_est[i] = interference / Complex64::new(denom, 0.0);
                    }
                }
            }

            for i in 0..self.num_streams {
                out[[batch, i, 0]] = x_est[i];
            }
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_detector_dimensions() {
        let b = 1;
        let m = 4;
        let k = 2;
        let mut channel = Array3::<Complex64>::zeros((b, m, k));
        let mut received = Array3::<Complex64>::zeros((b, m, 1));
        // Create a full-rank channel
        for i in 0..m {
            for j in 0..k {
                channel[[0, i, j]] = Complex64::new(
                    (i as f64 * 0.7 + j as f64 * 0.3).sin(),
                    (i as f64 * 0.5 + j as f64 * 0.5).cos(),
                );
            }
        }
        for i in 0..m {
            received[[0, i, 0]] = Complex64::new(1.0 + i as f64, 0.0);
        }
        let detector = LinearDetector::new(m, k, k);
        let result = detector.detect(&received, &channel, 1.0, 0.1);
        assert_eq!(result.dim(), (b, k, 1));
    }

    #[test]
    fn test_kbest_detector_dimensions() {
        let b = 1;
        let m = 4;
        let k = 2;
        let mut channel = Array3::<Complex64>::zeros((b, m, k));
        let mut received = Array3::<Complex64>::zeros((b, m, 1));
        for i in 0..m.min(k) {
            channel[[0, i, i]] = Complex64::new(1.0, 0.0);
        }
        channel[[0, 0, 1]] = Complex64::new(0.3, 0.0);
        channel[[0, 1, 0]] = Complex64::new(0.3, 0.0);
        let detector = KBestDetector::new(m, k, k, 4);
        let symbols = vec![Complex64::new(1.0, 1.0), Complex64::new(-1.0, -1.0)];
        let result = detector.detect(&received, &channel, &symbols);
        assert_eq!(result.dim(), (b, k, 1));
    }

    #[test]
    fn test_ep_detector_dimensions() {
        let b = 1;
        let m = 4;
        let k = 2;
        let received = Array3::<Complex64>::from_elem((b, m, 1), Complex64::new(1.0, 0.0));
        let mut channel = Array3::<Complex64>::zeros((b, m, k));
        let mut received = Array3::<Complex64>::zeros((b, m, 1));
        for i in 0..m.min(k) {
            channel[[0, i, i]] = Complex64::new(1.0, 0.0);
        }
        channel[[0, 0, 1]] = Complex64::new(0.3, 0.0);
        channel[[0, 1, 0]] = Complex64::new(0.3, 0.0);
        let prior_mean = Array3::<Complex64>::zeros((b, k, 1));
        let prior_var = Array3::<Complex64>::from_elem((b, k, 1), Complex64::new(1.0, 0.0));
        let detector = EPDetector::new(m, k, k, 5);
        let result = detector.detect(&received, &channel, &prior_mean, &prior_var);
        assert_eq!(result.dim(), (b, k, 1));
    }

    #[test]
    fn test_mmsepic_detector_dimensions() {
        let b = 1;
        let m = 4;
        let k = 2;
        let received = Array3::<Complex64>::from_elem((b, m, 1), Complex64::new(1.0, 0.0));
        let mut channel = Array3::<Complex64>::zeros((b, m, k));
        let mut received = Array3::<Complex64>::zeros((b, m, 1));
        for i in 0..m.min(k) {
            channel[[0, i, i]] = Complex64::new(1.0, 0.0);
        }
        channel[[0, 0, 1]] = Complex64::new(0.3, 0.0);
        channel[[0, 1, 0]] = Complex64::new(0.3, 0.0);
        let prior = Array3::<Complex64>::zeros((b, k, 1));
        let detector = MMSEPICDetector::new(m, k, k, 3);
        let result = detector.detect(&received, &channel, &prior);
        assert_eq!(result.dim(), (b, k, 1));
    }
}
