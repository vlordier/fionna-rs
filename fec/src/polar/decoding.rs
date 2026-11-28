//! Polar code decoding: SC, SCL, and BP.

/// Polar successive cancellation decoder.
pub struct PolarSCDecoder {
    pub frozen_indices: Vec<usize>,
    pub n: usize,
}

impl PolarSCDecoder {
    pub fn new(frozen_indices: Vec<usize>, n: usize) -> Self {
        Self { frozen_indices, n }
    }

    pub fn decode(&self, received_llrs: &[f32]) -> Vec<u8> {
        assert_eq!(received_llrs.len(), self.n);
        let mut decoded = vec![0u8; self.n];
        let info_positions: Vec<usize> = (0..self.n)
            .filter(|&i| !self.frozen_indices.contains(&i))
            .collect();

        self.sc_decode(received_llrs, 0, self.n, &mut decoded, &info_positions);

        info_positions.iter().map(|&i| decoded[i]).collect()
    }

    fn sc_decode(
        &self,
        llrs: &[f32],
        start: usize,
        length: usize,
        decoded: &mut [u8],
        _info_positions: &[usize],
    ) {
        if length == 1 {
            // Enforce frozen bits to 0
            if self.frozen_indices.contains(&start) {
                decoded[start] = 0u8;
            } else {
                decoded[start] = if llrs[start] >= 0.0 { 0u8 } else { 1u8 };
            }
            return;
        }

        let half = length / 2;

        // Left half
        self.sc_decode(llrs, start, half, decoded, _info_positions);

        // Compute right half LLRs
        let mut right_llrs = vec![0.0f32; half];
        for i in 0..half {
            let l = llrs[start + i];
            let r = llrs[start + half + i];
            let left_bit = decoded[start + i];
            right_llrs[i] = if left_bit == 0 {
                llr_combine(l, r)
            } else {
                -llr_combine(l, r)
            };
        }

        // Right half
        self.sc_decode(&right_llrs, start, half, decoded, _info_positions);
    }
}

fn llr_combine(llr1: f32, llr2: f32) -> f32 {
    2.0 * (llr1 / 2.0).tanh() * (llr2 / 2.0).tanh().atanh()
}

/// Polar SCL decoder.
pub struct PolarSCLDecoder {
    pub frozen_indices: Vec<usize>,
    pub n: usize,
    pub list_size: usize,
}

impl PolarSCLDecoder {
    pub fn new(frozen_indices: Vec<usize>, n: usize, list_size: usize) -> Self {
        Self { frozen_indices, n, list_size }
    }

    pub fn decode(&self, received_llrs: &[f32]) -> Vec<u8> {
        assert_eq!(received_llrs.len(), self.n);
        let info_positions: Vec<usize> = (0..self.n)
            .filter(|&i| !self.frozen_indices.contains(&i))
            .collect();

        let mut paths = vec![Path::new(self.n)];
        paths[0].metric = 0.0;

        let mut pos = 0;
        for i in 0..self.n {
            if self.frozen_indices.contains(&i) {
                for path in &mut paths {
                    path.decoded[i] = 0u8;
                    path.metric += (-received_llrs[i]).abs();
                }
            } else {
                let new_paths = self.sc_step(&paths, received_llrs, i);
                paths = self.prune_paths(new_paths, self.list_size);
                pos += 1;
            }
        }

        let best = paths[0].decoded.clone();
        info_positions.iter().map(|&i| best[i]).collect()
    }

    fn sc_step(&self, paths: &[Path], llrs: &[f32], bit_pos: usize) -> Vec<Path> {
        let mut new_paths = Vec::new();
        for path in paths {
            for bit_val in [0u8, 1] {
                let mut new_path = path.clone();
                new_path.decoded[bit_pos] = bit_val;
                let llr = llrs[bit_pos];
                let metric = if bit_val == 0 { (-llr).abs() } else { llr.abs() };
                new_path.metric += metric;
                new_paths.push(new_path);
            }
        }
        new_paths
    }

    fn prune_paths(&self, mut paths: Vec<Path>, max_paths: usize) -> Vec<Path> {
        paths.sort_by(|a, b| a.metric.partial_cmp(&b.metric).unwrap_or(std::cmp::Ordering::Equal));
        paths.truncate(max_paths);
        paths
    }
}

#[derive(Clone, Debug)]
struct Path {
    decoded: Vec<u8>,
    metric: f32,
}

impl Path {
    fn new(n: usize) -> Self {
        Self { decoded: vec![0u8; n], metric: 0.0 }
    }
}

/// Polar BP decoder.
pub struct PolarBPDecoder {
    pub parity_check_matrix: Vec<Vec<usize>>,
    pub max_iterations: usize,
}

impl PolarBPDecoder {
    pub fn new(parity_check_matrix: Vec<Vec<usize>>, max_iterations: usize) -> Self {
        Self { parity_check_matrix, max_iterations }
    }

    pub fn decode(&self, received_llrs: &[f32]) -> Vec<u8> {
        let n = received_llrs.len();
        let num_checks = self.parity_check_matrix.len();
        let mut c2v = vec![vec![0.0f32; n]; num_checks];
        let mut v2c = vec![vec![0.0f32; num_checks]; n];

        for vi in 0..n {
            let cols: Vec<usize> = self.parity_check_matrix.iter().enumerate()
                .filter(|(_, row)| row.contains(&vi))
                .map(|(ci, _)| ci)
                .collect();
            for &ci in &cols {
                v2c[vi][ci] = received_llrs[vi];
            }
        }

        for _ in 0..self.max_iterations {
            for ci in 0..num_checks {
                let cols = &self.parity_check_matrix[ci];
                for &vi in cols {
                    let msgs: Vec<f32> = cols.iter().filter(|&&v| v != vi)
                        .map(|&v| v2c[v][ci]).collect();
                    c2v[ci][vi] = self.boxplus_vec(&msgs);
                }
            }
            for vi in 0..n {
                let cols: Vec<usize> = self.parity_check_matrix.iter().enumerate()
                    .filter(|(_, row)| row.contains(&vi))
                    .map(|(ci, _)| ci).collect();
                for &ci in &cols {
                    let sum: f32 = cols.iter().filter(|&&c| c != ci)
                        .map(|&c| c2v[c][vi]).sum();
                    v2c[vi][ci] = received_llrs[vi] + sum;
                }
            }
            let mut decoded = vec![0u8; n];
            for vi in 0..n {
                let cols: Vec<usize> = self.parity_check_matrix.iter().enumerate()
                    .filter(|(_, row)| row.contains(&vi))
                    .map(|(ci, _)| ci).collect();
                let llr: f32 = cols.iter().map(|&ci| c2v[ci][vi]).sum::<f32>() + received_llrs[vi];
                decoded[vi] = if llr < 0.0 { 1u8 } else { 0u8 };
            }
            if self.syndrome_check(&decoded) { return decoded; }
        }

        let mut decoded = vec![0u8; n];
        for vi in 0..n {
            let cols: Vec<usize> = self.parity_check_matrix.iter().enumerate()
                .filter(|(_, row)| row.contains(&vi))
                .map(|(ci, _)| ci).collect();
            let llr: f32 = cols.iter().map(|&ci| c2v[ci][vi]).sum::<f32>() + received_llrs[vi];
            decoded[vi] = if llr < 0.0 { 1u8 } else { 0u8 };
        }
        decoded
    }

    fn boxplus_vec(&self, msgs: &[f32]) -> f32 {
        if msgs.is_empty() { return 0.0; }
        let mut result = msgs[0];
        for &m in &msgs[1..] { result = self.boxplus(result, m); }
        result
    }

    fn boxplus(&self, a: f32, b: f32) -> f32 {
        let sign = a.signum() * b.signum();
        let abs_a = a.abs().max(1e-10);
        let abs_b = b.abs().max(1e-10);
        let la = abs_a.ln();
        let lb = abs_b.ln();
        let lmax = la.max(lb);
        let lmin = la.min(lb);
        sign * ((lmax - (lmax - lmin).exp() + 1.0).ln()
            - (lmax - (lmax - lmin).exp() - 1.0).ln().max(-80.0))
    }

    fn syndrome_check(&self, decoded: &[u8]) -> bool {
        for row in &self.parity_check_matrix {
            let mut sum: i32 = 0;
            for &col in row { sum += decoded[col] as i32; }
            if (sum % 2 + 2) % 2 != 0 { return false; }
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_polar_sc_decoder_noiseless() {
        let frozen = vec![0usize, 1];
        let decoder = PolarSCDecoder::new(frozen, 4);
        let llrs = vec![10.0, 10.0, 10.0, 10.0];
        let decoded = decoder.decode(&llrs);
        assert_eq!(decoded.len(), 2);
    }

    #[test]
    fn test_polar_scl_decoder() {
        let frozen = vec![0usize, 1];
        let decoder = PolarSCLDecoder::new(frozen, 4, 2);
        let llrs = vec![10.0, 10.0, 10.0, 10.0];
        let decoded = decoder.decode(&llrs);
        assert_eq!(decoded.len(), 2);
    }

    #[test]
    fn test_polar_scl_vs_sc() {
        let frozen = vec![0usize, 1, 2, 3, 4, 5];
        let n = 8;
        let sc_dec = PolarSCDecoder::new(frozen.clone(), n);
        let scl_dec = PolarSCLDecoder::new(frozen, n, 1);
        let llrs = vec![10.0, 10.0, 10.0, 10.0, 10.0, -5.0, 10.0, 10.0];
        let sc_out = sc_dec.decode(&llrs);
        let scl_out = scl_dec.decode(&llrs);
        assert_eq!(sc_out, scl_out);
    }

    #[test]
    fn test_polar_bp_decoder_simple() {
        let frozen = vec![0usize, 1];
        let n = 4;
        let h = vec![vec![0, 1], vec![1, 0]];
        let decoder = PolarBPDecoder::new(h, 20);
        let llrs = vec![10.0, 10.0, 10.0, 10.0];
        let decoded = decoder.decode(&llrs);
        assert_eq!(decoded.len(), 4);
    }

    #[test]
    fn test_sc_decoder_large() {
        let n = 16;
        let frozen = vec![0usize, 1, 2, 3, 4, 5, 6, 7];
        let decoder = PolarSCDecoder::new(frozen, n);
        let llrs = vec![10.0; n];
        let decoded = decoder.decode(&llrs);
        assert_eq!(decoded.len(), 8);
        assert!(decoded.iter().all(|&b| b == 0));
    }
}
