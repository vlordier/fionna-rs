//! Utility functions for FEC operations.
//!
//! Binary conversion, modulo-2 arithmetic, hard decisions, LLR helpers,
//! rate matching.

/// Modulo 2 for signed integers. Returns 0 or 1.
#[inline]
#[must_use]
pub fn int_mod_2(a: i32, m: i32) -> i32 {
    ((a % m) + m) % m
}

/// XOR two binary arrays (element-wise mod 2).
#[must_use]
pub fn xor_slices(a: &[u8], b: &[u8]) -> Vec<u8> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x ^ y).collect()
}

/// Hamming weight: number of 1-bits in a binary array.
#[must_use]
pub fn hamming_weight(bits: &[u8]) -> usize {
    bits.iter().map(|&b| b as usize).sum()
}

/// Hamming distance between two binary arrays.
#[must_use]
pub fn hamming_distance(a: &[u8], b: &[u8]) -> usize {
    a.iter().zip(b.iter()).map(|(&x, &y)| (x ^ y) as usize).sum()
}

/// Hard decision from LLRs: 1 if LLR < 0, 0 otherwise.
#[must_use]
pub fn llr_to_bits(llrs: &[f32]) -> Vec<u8> {
    llrs.iter().map(|&llr| if llr < 0.0 { 1u8 } else { 0u8 }).collect()
}

/// Convert bits to LLRs for channel output (BPSK over AWGN).
///
/// For BPSK: `LLR = 2 * y / σ²` where `y = 1 - 2*b` and `σ² = 1/Eb0`.
#[must_use]
pub fn bits_to_llr(bits: &[u8], ed0: f32) -> Vec<f32> {
    if ed0 <= 0.0 {
        return vec![0.0; bits.len()];
    }
    bits.iter()
        .map(|&b| {
            let y = if b == 0 { 1.0 } else { -1.0 };
            2.0 * y / ed0
        })
        .collect()
}

/// Circular buffer rate matching per 3GPP 38.212.
///
/// Extracts `num_output_bits` from `coded_bits` using circular buffer
/// bit selection starting from index 0.
#[must_use]
pub fn rate_match(coded_bits: &[u8], num_output_bits: usize) -> Vec<u8> {
    if coded_bits.is_empty() || num_output_bits == 0 {
        return vec![0u8; num_output_bits];
    }
    (0..num_output_bits)
        .map(|i| coded_bits[i % coded_bits.len()])
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_int_mod_2() {
        assert_eq!(int_mod_2(5, 2), 1);
        assert_eq!(int_mod_2(4, 2), 0);
        assert_eq!(int_mod_2(-1, 2), 1);
    }

    #[test]
    fn test_xor_slices() {
        let a = vec![1, 0, 1, 1];
        let b = vec![0, 1, 1, 0];
        assert_eq!(xor_slices(&a, &b), vec![1, 1, 0, 1]);
    }

    #[test]
    fn test_hamming_weight() {
        assert_eq!(hamming_weight(&[1, 0, 1, 1]), 3);
        assert_eq!(hamming_weight(&[0, 0, 0]), 0);
    }

    #[test]
    fn test_hamming_distance() {
        assert_eq!(hamming_distance(&[1, 0, 1], &[0, 1, 1]), 2);
        assert_eq!(hamming_distance(&[1, 0, 1], &[1, 0, 1]), 0);
    }

    #[test]
    fn test_llr_to_bits() {
        let llrs = vec![10.0, -5.0, 0.0, -1.0];
        assert_eq!(llr_to_bits(&llrs), vec![0, 1, 0, 1]);
    }

    #[test]
    fn test_bits_to_llr() {
        let bits = vec![0u8, 1];
        let llrs = bits_to_llr(&bits, 1.0);
        assert!((llrs[0] - 2.0).abs() < 1e-6); // bit 0 -> y=1 -> LLR=2
        assert!((llrs[1] - (-2.0)).abs() < 1e-6); // bit 1 -> y=-1 -> LLR=-2
    }

    #[test]
    fn test_rate_match() {
        let coded = vec![1, 0, 1, 1, 0];
        let matched = rate_match(&coded, 7);
        assert_eq!(matched, vec![1, 0, 1, 1, 0, 1, 0]);
    }
}
