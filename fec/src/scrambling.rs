//! 5G NR sequence scrambling with pseudo-random Gold sequences.
//!
//! Length-31 LFSR for scrambling sequence generation per 3GPP TS 38.211.

/// Generic scrambler: XOR bits with a pseudo-random or explicit sequence.
pub struct Scrambler;

impl Scrambler {
    /// Scramble bits by XOR with the given sequence.
    ///
    /// Sequence is cycled if shorter than input.
    #[must_use]
    pub fn scramble(bits: &[u8], sequence: &[u8]) -> Vec<u8> {
        if sequence.is_empty() {
            return bits.to_vec();
        }
        bits.iter()
            .enumerate()
            .map(|(i, &b)| b ^ sequence[i % sequence.len()])
            .collect()
    }
}

/// 5G NR transport block scrambler per 3GPP 38.212/38.211.
///
/// Generates a Gold sequence using a length-31 LFSR seeded by `c_init`.
pub struct TB5GScrambler {
    scrambling_id: u32,
    n_layers: usize,
}

impl TB5GScrambler {
    /// Create a new 5G NR scrambler.
    ///
    /// # Arguments
    /// * `scrambling_id` — c_init per 3GPP TS 38.211 Sec. 5.2.1.
    /// For PUSCH: `n_rnti * 2^15 + n_id`.
    /// * `n_layers` — Number of MIMO layers.
    pub fn new(scrambling_id: u32, n_layers: usize) -> Self {
        Self {
            scrambling_id,
            n_layers,
        }
    }

    /// Generate a Gold pseudo-random sequence of given length.
    ///
    /// Matches 3GPP TS 38.211 Sec. 5.2.1 / Sionna's `generate_prng_seq`:
    /// length-31 LFSR pair, `n_c = 1600` offset, `c(i) = x1[i+1600] ^ x2[i+1600]`.
    pub fn generate_sequence(&self, length: usize) -> Vec<u8> {
        let n_seq = 31u32;
        let n_c = 1600u32;
        let c_init = self.scrambling_id;

        let mut x1 = vec![0u8; (length + n_c as usize + n_seq as usize).max(1)];
        let mut x2 = vec![0u8; (length + n_c as usize + n_seq as usize).max(1)];

        x1[0] = 1;
        for i in 0..n_seq as usize {
            x2[i] = ((c_init >> i) & 1) as u8;
        }

        let total = length + n_c as usize;
        for idx in 0..total {
            x1[idx + n_seq as usize] = x1[idx + 3] ^ x1[idx];
            x2[idx + n_seq as usize] = x2[idx + 3] ^ x2[idx + 2] ^ x2[idx + 1] ^ x2[idx];
        }

        let mut seq = Vec::with_capacity(length);
        for idx in 0..length {
            seq.push(x1[idx + n_c as usize] ^ x2[idx + n_c as usize]);
        }
        seq
    }

    /// Scramble bits with the generated Gold sequence.
    pub fn scramble(&self, bits: &[u8]) -> Vec<u8> {
        let seq = self.generate_sequence(bits.len());
        Scrambler::scramble(bits, &seq)
    }

    /// Scrambling ID.
    #[must_use]
    pub const fn scrambling_id(&self) -> u32 {
        self.scrambling_id
    }

    /// Number of layers.
    #[must_use]
    pub const fn n_layers(&self) -> usize {
        self.n_layers
    }
}

/// Descrambler: same as scrambler (XOR is its own inverse).
pub struct Descrambler;

impl Descrambler {
    /// Descramble bits by XOR with the given sequence.
    #[must_use]
    pub fn descramble(bits: &[u8], sequence: &[u8]) -> Vec<u8> {
        Scrambler::scramble(bits, sequence)
    }

    /// Descramble a TB5G-scrambled stream.
    pub fn descramble_with_id(bits: &[u8], scrambling_id: u32, n_layers: usize) -> Vec<u8> {
        let scrambler = TB5GScrambler::new(scrambling_id, n_layers);
        scrambler.scramble(bits)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_scrambler_basic() {
        let bits = vec![1u8, 0, 1, 1, 0, 0, 1, 0];
        let seq = vec![0u8, 1, 1, 0, 1, 0, 0, 1];
        let scrambled = Scrambler::scramble(&bits, &seq);
        assert_eq!(scrambled, vec![1, 1, 0, 1, 1, 0, 1, 1]);
    }

    #[test]
    fn test_scramble_descramble_roundtrip() {
        let bits = vec![1u8, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1];
        let seq = vec![0u8, 1, 1, 0, 1, 0, 0, 1, 0, 1, 1, 0];
        let scrambled = Scrambler::scramble(&bits, &seq);
        let recovered = Scrambler::scramble(&scrambled, &seq);
        assert_eq!(bits, recovered);
    }

    #[test]
    fn test_tb5g_scrambler() {
        let scrambler = TB5GScrambler::new(42, 1);
        let seq = scrambler.generate_sequence(31);
        assert_eq!(seq.len(), 31);
        // All bits should be 0 or 1
        assert!(seq.iter().all(|&b| b == 0 || b == 1));
    }

    #[test]
    fn test_tb5g_scramble_roundtrip() {
        let bits = vec![1u8, 0, 1, 1, 0, 0, 1, 0];
        let scrambler = TB5GScrambler::new(100, 2);
        let scrambled = scrambler.scramble(&bits);
        let recovered = scrambler.scramble(&scrambled);
        assert_eq!(bits, recovered);
    }

    #[test]
    fn test_descramble() {
        let bits = vec![1u8, 0, 1, 1, 0, 0, 1];
        let seq = vec![0u8, 1, 0, 1, 1, 0, 1];
        let scrambled = Scrambler::scramble(&bits, &seq);
        let recovered = Descrambler::descramble(&scrambled, &seq);
        assert_eq!(bits, recovered);
    }

    #[test]
    fn test_scramble_cycling() {
        // Sequence shorter than bits — should cycle
        let bits = vec![1u8, 0, 1, 0, 1, 0, 1, 0];
        let seq = vec![1u8, 0];
        let scrambled = Scrambler::scramble(&bits, &seq);
        assert_eq!(scrambled, vec![0, 0, 0, 0, 0, 0, 0, 0]);
    }
}
