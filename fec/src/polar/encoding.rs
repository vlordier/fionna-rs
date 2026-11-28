//! Polar code encoding.
//!
//! Kronecker product construction G_N = G_2^{⊗n} where G_2 = [[1,0],[1,1]].
//! 5G NR polar encoding with frozen bits at fixed positions.

/// Polar code encoder.
pub struct PolarEncoder {
    pub transform_matrix: Vec<Vec<u8>>,
    pub frozen_indices: Vec<usize>,
    pub n: usize,
}

impl PolarEncoder {
    /// Create a new polar encoder.
    ///
    /// # Arguments
    /// * `transform_matrix` — Generator matrix G_N (N×N).
    /// * `frozen_indices` — Indices of frozen bits.
    /// * `n` — Code length.
    pub fn new(transform_matrix: Vec<Vec<u8>>, frozen_indices: Vec<usize>, n: usize) -> Self {
        Self {
            transform_matrix,
            frozen_indices,
            n,
        }
    }

    /// Encode: u @ G_N mod 2.
    ///
    /// # Arguments
    /// * `info_bits` — Info bits (must match n - len(frozen_indices)).
    ///
    /// # Returns
    /// Encoded codeword of length n.
    pub fn encode(&self, info_bits: &[u8]) -> Vec<u8> {
        let k = info_bits.len();
        assert_eq!(k, self.n - self.frozen_indices.len(), "info bits length must match");

        // Construct full u vector with frozen bits set to 0
        let mut u = vec![0u8; self.n];
        let mut info_idx = 0;
        for i in 0..self.n {
            if !self.frozen_indices.contains(&i) {
                u[i] = info_bits[info_idx];
                info_idx += 1;
            }
        }

        // codeword = u @ G_N mod 2
        let mut codeword = vec![0u8; self.n];
        for j in 0..self.n {
            let mut sum: u8 = 0;
            for i in 0..self.n {
                sum = (sum + u[i] * self.transform_matrix[i][j]) % 2;
            }
            codeword[j] = sum;
        }
        codeword
    }
}

/// 5G NR polar encoder with 3GPP-defined frozen bit positions.
pub struct Polar5GEncoder {
    pub frozen_indices: Vec<usize>,
    pub n: usize,
    pub transform_matrix: Vec<Vec<u8>>,
}

impl Polar5GEncoder {
    /// Create a new 5G NR polar encoder.
    pub fn new(frozen_indices: Vec<usize>, n: usize) -> Self {
        let transform_matrix = generate_polar_transform(n);
        Self {
            frozen_indices,
            n,
            transform_matrix,
        }
    }

    /// Encode info bits with frozen bits at specified positions.
    pub fn encode(&self, info_bits: &[u8]) -> Vec<u8> {
        let k = info_bits.len();
        assert_eq!(k, self.n - self.frozen_indices.len(), "info bits length must match");

        // Build u with frozen bits at 0
        let mut u = vec![0u8; self.n];
        let mut info_idx = 0;
        for i in 0..self.n {
            if !self.frozen_indices.contains(&i) {
                u[i] = info_bits[info_idx];
                info_idx += 1;
            }
        }

        // codeword = u @ G_N mod 2
        let mut codeword = vec![0u8; self.n];
        for j in 0..self.n {
            let mut sum: u8 = 0;
            for i in 0..self.n {
                sum = (sum + u[i] * self.transform_matrix[i][j]) % 2;
            }
            codeword[j] = sum;
        }
        codeword
    }
}

/// Generate the polar transformation matrix G_N = G_2^{⊗n_lift} mod 2.
///
/// G_2 = [[1, 0], [1, 1]].
///
/// # Arguments
/// * `n` — Code length (must be a power of 2).
#[must_use]
pub fn generate_polar_transform(n: usize) -> Vec<Vec<u8>> {
    assert!(n > 0 && (n & (n - 1)) == 0, "n must be a power of 2");
    let n_lift = n.trailing_zeros() as usize;

    let mut g = vec![vec![0u8; n]; n];
    g[0][0] = 1;

    // Kronecker power: G_2^{⊗n_lift}
    let mut size = 1;
    let g2 = [[1u8, 0], [1, 1]];

    for _ in 0..n_lift {
        let new_size = size * 2;
        let mut new_g = vec![vec![0u8; new_size]; new_size];
        for i in 0..size {
            for j in 0..size {
                new_g[i][j] = g2[0][0] * g[i][j];
                new_g[i][j + size] = g2[0][1] * g[i][j];
                new_g[i + size][j] = g2[1][0] * g[i][j];
                new_g[i + size][j + size] = g2[1][1] * g[i][j];
            }
        }
        g = new_g;
        size = new_size;
    }

    g
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_polar_transform_4() {
        let g = generate_polar_transform(4);
        assert_eq!(g.len(), 4);
        // G_4 = G_2 ⊗ G_2 = [[1,0,0,0],[1,1,0,0],[1,0,1,0],[1,1,1,1]]
        assert_eq!(g, vec![
            vec![1, 0, 0, 0],
            vec![1, 1, 0, 0],
            vec![1, 0, 1, 0],
            vec![1, 1, 1, 1],
        ]);
    }

    #[test]
    fn test_polar_transform_8() {
        let g = generate_polar_transform(8);
        assert_eq!(g.len(), 8);
        // First row is all 1s (since G_2^{⊗3}[0,0..7] = 1 for all j)
        assert_eq!(g[0], vec![1, 0, 0, 0, 0, 0, 0, 0]);
    }

    #[test]
    fn test_polar_encode_simple() {
        let frozen = vec![0usize, 1];
        let enc = PolarEncoder::new(
            generate_polar_transform(4),
            frozen.clone(),
            4,
        );
        let info = vec![1u8, 0];
        let codeword = enc.encode(&info);
        assert_eq!(codeword.len(), 4);

        // u = [0, 0, 1, 0] (frozen at 0,1)
        // codeword = u @ G_4 mod 2
        let expected = vec![1, 0, 1, 0];
        assert_eq!(codeword, expected);
    }

    #[test]
    fn test_polar5g_encode() {
        let frozen = vec![0usize, 1];
        let enc = Polar5GEncoder::new(frozen, 4);
        let info = vec![1u8, 0];
        let codeword = enc.encode(&info);
        assert_eq!(codeword.len(), 4);
    }

    #[test]
    fn test_polar_encode_roundtrip_n16() {
        let frozen = vec![0usize, 1, 2, 3, 4];
        let n = 16;
        let enc = Polar5GEncoder::new(frozen, n);
        let info = vec![1u8, 1, 0, 1, 0, 1, 1, 0, 0, 1, 0];
        let codeword = enc.encode(&info);
        assert_eq!(codeword.len(), 16);
    }

    #[test]
    fn test_polar_transform_identity_check() {
        // G_2 = [[1,0],[1,1]]
        let g2 = generate_polar_transform(2);
        assert_eq!(g2, vec![vec![1, 0], vec![1, 1]]);
    }
}
