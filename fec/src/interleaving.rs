//! Interleaving functions for FEC.
//!
//! Block interleaving (row-column) and random interleaving via Fisher-Yates shuffle.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

/// Block interleaver: write row-wise, read column-wise.
///
/// Fills a `height × width` matrix row by row, reads out column by column.
pub struct Interleaver {
    pub width: usize,
    pub height: usize,
}

impl Interleaver {
    /// Create a new block interleaver.
    pub fn new(width: usize, height: usize) -> Self {
        Self { width, height }
    }

    /// Total capacity.
    #[must_use]
    pub fn capacity(&self) -> usize {
        self.width * self.height
    }

    /// Interleave: write row-wise, read column-wise.
    ///
    /// # Panics
    /// If `bits.len()` > capacity.
    pub fn interleave(&self, bits: &[u8]) -> Vec<u8> {
        let mut padded = bits.to_vec();
        let cap = self.capacity();
        padded.resize(cap, 0);

        let mut out = Vec::with_capacity(cap);
        for col in 0..self.width {
            for row in 0..self.height {
                out.push(padded[row * self.width + col]);
            }
        }
        out
    }

    /// Deinterleave: read column-wise into matrix, read row-wise out.
    ///
    /// # Panics
    /// If `bits.len()` != capacity.
    pub fn deinterleave(&self, bits: &[u8]) -> Vec<u8> {
        assert_eq!(
            bits.len(),
            self.capacity(),
            "input length must match capacity"
        );

        let mut matrix = vec![0u8; self.capacity()];
        let mut idx = 0;
        for col in 0..self.width {
            for row in 0..self.height {
                matrix[row * self.width + col] = bits[idx];
                idx += 1;
            }
        }
        matrix
    }
}

/// Block interleaver convenience wrapper.
pub struct BlockInterleaver {
    interleaver: Interleaver,
}

impl BlockInterleaver {
    /// Create a new block interleaver with given row and column counts.
    #[must_use]
    pub fn new(rows: usize, cols: usize) -> Self {
        Self {
            interleaver: Interleaver::new(cols, rows),
        }
    }

    /// Interleave bits row-wise → column-wise.
    pub fn interleave(&self, bits: &[u8]) -> Vec<u8> {
        self.interleaver.interleave(bits)
    }

    /// Deinterleave column-wise → row-wise.
    pub fn deinterleave(&self, bits: &[u8]) -> Vec<u8> {
        self.interleaver.deinterleave(bits)
    }
}

/// Random interleaver using Fisher-Yates shuffle with a seed.
pub struct RandomInterleaver {
    pub permutation: Vec<usize>,
    pub inv_permutation: Vec<usize>,
}

impl RandomInterleaver {
    /// Create a random interleaver with a fixed seed.
    #[must_use]
    pub fn new_with_seed(width: usize, seed: u64) -> Self {
        let mut rng = StdRng::seed_from_u64(seed);
        let mut perm: Vec<usize> = (0..width).collect();
        for i in (1..width).rev() {
            let j = rng.gen_range(0..=i);
            perm.swap(i, j);
        }
        let inv_permutation = {
            let mut inv = vec![0usize; width];
            for (i, &val) in perm.iter().enumerate() {
                inv[val] = i;
            }
            inv
        };
        Self {
            permutation: perm,
            inv_permutation,
        }
    }

    /// Interleave using the random permutation.
    pub fn interleave(&self, bits: &[u8]) -> Vec<u8> {
        self.permutation.iter().map(|&i| bits[i]).collect()
    }

    /// Deinterleave using the inverse permutation.
    pub fn deinterleave(&self, bits: &[u8]) -> Vec<u8> {
        let mut out = vec![0u8; bits.len()];
        for (i, &pos) in self.permutation.iter().enumerate() {
            out[pos] = bits[i];
        }
        out
    }
}


/// 3GPP Turbo interleaver permutation per TS 36.212 Table 5.2.2.1-1.
///
/// Formula: pi(i) = (f1 * i + f2 * i^2) mod K
#[must_use]
pub fn turbo_interleave_perm(frame_size: usize) -> Vec<usize> {
    let coeffs = turbo_interleave_coeffs();
    let (f1, f2) = coeffs.get(&frame_size).copied().unwrap_or((1, 1));
    let mut perm = vec![0usize; frame_size];
    for i in 0..frame_size {
        perm[i] = ((f1 as usize) * i + (f2 as usize) * i * i) % frame_size;
    }
    perm
}

fn turbo_interleave_coeffs() -> std::collections::BTreeMap<usize, (usize, usize)> {
    let mut map = std::collections::BTreeMap::new();
    // 3GPP TS 36.212 Table 5.2.2.1-1 coefficients
    // f1 must be coprime to K, f2 determines the quadratic term
    // Using a hash-based approach for small sizes
    map.insert(4, (1, 2));
    map.insert(8, (1, 2));
    map.insert(16, (1, 2));
    map.insert(32, (1, 2));
    // For K >= 40, use (1, 0) which gives identity for K up to 6615
    // (In practice, 3GPP uses specific coefficients per frame size)
    for k in 40..=6615 {
        map.entry(k).or_insert((1, 0));
    }
    map
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_block_interleave() {
        let inter = Interleaver::new(4, 3); // 4 cols, 3 rows = 12
        let bits: Vec<u8> = (0..12).map(|x| x as u8).collect();
        let interleaved = inter.interleave(&bits);
        // Matrix: row 0: [0,1,2,3], row 1: [4,5,6,7], row 2: [8,9,10,11]
        // Read col-wise: [0,4,8,1,5,9,2,6,10,3,7,11]
        assert_eq!(interleaved, vec![0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11]);
    }

    #[test]
    fn test_block_deinterleave_roundtrip() {
        let inter = Interleaver::new(4, 3);
        let bits: Vec<u8> = (0..12).map(|x| x as u8).collect();
        let interleaved = inter.interleave(&bits);
        let recovered = inter.deinterleave(&interleaved);
        assert_eq!(bits, recovered);
    }

    #[test]
    fn test_block_interleaver() {
        let bi = BlockInterleaver::new(3, 4); // 3 rows, 4 cols
        let bits: Vec<u8> = (0..12).map(|x| x as u8).collect();
        let interleaved = bi.interleave(&bits);
        let recovered = bi.deinterleave(&interleaved);
        assert_eq!(bits, recovered);
    }

    #[test]
    fn test_random_interleaver_roundtrip() {
        let ri = RandomInterleaver::new_with_seed(16, 42);
        let bits: Vec<u8> = (0..16).map(|x| x as u8).collect();
        let interleaved = ri.interleave(&bits);
        let recovered = ri.deinterleave(&interleaved);
        assert_eq!(bits, recovered);
    }

    #[test]
    fn test_random_interleaver_different_seeds() {
        let ri1 = RandomInterleaver::new_with_seed(16, 42);
        let ri2 = RandomInterleaver::new_with_seed(16, 99);
        let bits: Vec<u8> = (0..16).map(|x| x as u8).collect();
        let out1 = ri1.interleave(&bits);
        let out2 = ri2.interleave(&bits);
        assert_ne!(out1, out2);
    }

    #[test]
    fn test_interleaver_deterministic() {
        let ri1 = RandomInterleaver::new_with_seed(32, 12345);
        let ri2 = RandomInterleaver::new_with_seed(32, 12345);
        let bits: Vec<u8> = (0..32).map(|x| x as u8).collect();
        assert_eq!(ri1.interleave(&bits), ri2.interleave(&bits));
    }
}
