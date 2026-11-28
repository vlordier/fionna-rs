//! Linear block code encoding.
//!
//! Generic linear block encoder with generator matrix, and utilities for
//! converting between generator and parity-check matrices.

/// Generic linear block encoder.
///
/// Codeword = message @ G mod 2.
pub struct LinearEncoder {
    pub generator_matrix: Vec<Vec<u8>>,
    k: usize,
    n: usize,
}

impl LinearEncoder {
    /// Create a new linear encoder from a generator matrix G of shape (k, n).
    ///
    /// # Panics
    /// If the matrix is empty or rows have inconsistent widths.
    pub fn new(generator_matrix: Vec<Vec<u8>>) -> Self {
        let k = generator_matrix.len();
        assert!(k > 0, "generator matrix must have at least one row");
        let n = generator_matrix[0].len();
        for row in &generator_matrix {
            assert_eq!(row.len(), n, "generator matrix rows must have consistent width");
        }
        Self {
            generator_matrix,
            k,
            n,
        }
    }

    /// Encode message bits: c = m @ G mod 2.
    pub fn encode(&self, bits: &[u8]) -> Vec<u8> {
        assert_eq!(bits.len(), self.k, "input length must match k");
        let mut codeword = vec![0u8; self.n];
        for j in 0..self.n {
            let mut sum: u8 = 0;
            for i in 0..self.k {
                sum = (sum + bits[i] * self.generator_matrix[i][j]) % 2;
            }
            codeword[j] = sum;
        }
        codeword
    }

    /// Generator matrix dimensions (k, n).
    #[must_use]
    pub const fn dims(&self) -> (usize, usize) {
        (self.k, self.n)
    }

    /// Number of info bits.
    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    /// Codeword length.
    #[must_use]
    pub const fn n(&self) -> usize {
        self.n
    }
}

/// Generate a systematic generator matrix from a parity-check matrix H = [P | I].
///
/// Returns G = [I | P^T] such that H @ G^T = 0 over GF(2).
#[must_use]
pub fn gm_from_pcm(h: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let (r, n) = (h.len(), h[0].len());
    let k = n - r;

    let mut mat: Vec<Vec<u8>> = h.to_vec();

    let mut pivot_cols: Vec<usize> = Vec::with_capacity(r);
    let mut pivot_row = 0;

    for col in 0..n {
        if pivot_row >= r {
            break;
        }
        let mut found = false;
        for row in pivot_row..r {
            if mat[row][col] == 1 {
                mat.swap(row, pivot_row);
                found = true;
                break;
            }
        }
        if found {
            for row in 0..r {
                if row != pivot_row && mat[row][col] == 1 {
                    for j in 0..n {
                        mat[row][j] ^= mat[pivot_row][j];
                    }
                }
            }
            pivot_cols.push(col);
            pivot_row += 1;
        }
    }

    let info_cols: Vec<usize> = (0..n).filter(|&c| !pivot_cols.contains(&c)).collect();
    let mut g = vec![vec![0u8; n]; k];

    for i in 0..k {
        g[i][info_cols[i]] = 1;
        for j in 0..r {
            g[i][pivot_cols[j]] = mat[j][info_cols[i]];
        }
    }

    g
}

/// Convert generator matrix to parity-check matrix.
///
/// If G = [I | P], then H = [P^T | I] over GF(2).
pub fn pcm_from_gm(g: &[Vec<u8>]) -> Vec<Vec<u8>> {
    let (k, n) = (g.len(), g[0].len());
    let n_minus_k = n - k;

    // Extract P from G = [I | P]
    let mut p = vec![vec![0u8; n_minus_k]; k];
    for i in 0..k {
        for j in 0..n_minus_k {
            p[i][j] = g[i][k + j];
        }
    }

    // H = [P^T | I]
    let mut h = vec![vec![0u8; n]; n_minus_k];
    for i in 0..n_minus_k {
        for j in 0..k {
            h[i][j] = p[j][i];
        }
        h[i][k + i] = 1;
    }
    h
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_linear_encoder_7_4() {
        let g = vec![
            vec![1, 0, 0, 0, 1, 1, 0],
            vec![0, 1, 0, 0, 1, 0, 1],
            vec![0, 0, 1, 0, 0, 1, 1],
            vec![0, 0, 0, 1, 1, 1, 1],
        ];
        let enc = LinearEncoder::new(g);
        assert_eq!(enc.k(), 4);
        assert_eq!(enc.n(), 7);

        let bits = vec![1, 0, 1, 1];
        let codeword = enc.encode(&bits);
        assert_eq!(codeword.len(), 7);

        // Check H @ c^T = 0
        let h = pcm_from_gm(&enc.generator_matrix);
        for hi in &h {
            let mut dot: u8 = 0;
            for (a, b) in hi.iter().zip(codeword.iter()) {
                dot = (dot + a * b) % 2;
            }
            assert_eq!(dot, 0);
        }
    }

    #[test]
    fn test_gm_from_pcm() {
        let h = vec![
            vec![1, 0, 1, 0, 1, 0, 1],
            vec![0, 1, 1, 0, 0, 1, 1],
            vec![0, 0, 0, 1, 1, 1, 1],
        ];
        let g = gm_from_pcm(&h);
        assert_eq!(g.len(), 4);
        assert_eq!(g[0].len(), 7);

        // H @ G^T = 0
        for hi in &h {
            for gj in g.iter() {
                let mut dot: u8 = 0;
                for (a, b) in hi.iter().zip(gj.iter()) {
                    dot = (dot + a * b) % 2;
                }
                assert_eq!(dot, 0);
            }
        }
    }

    #[test]
    fn test_pcm_from_gm() {
        let g = vec![
            vec![1, 0, 0, 1, 1],
            vec![0, 1, 0, 1, 0],
            vec![0, 0, 1, 0, 1],
        ];
        let h = pcm_from_gm(&g);
        assert_eq!(h.len(), 2);
        assert_eq!(h[0].len(), 5);

        // H @ G^T = 0
        for hi in &h {
            for gj in &g {
                let mut dot: u8 = 0;
                for (a, b) in hi.iter().zip(gj.iter()) {
                    dot = (dot + a * b) % 2;
                }
                assert_eq!(dot, 0);
            }
        }
    }
}
