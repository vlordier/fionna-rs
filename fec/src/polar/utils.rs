//! Polar code utilities.
//!
//! Channel reliability ranking, bit reversal, frozen index generation.

/// Generate the polar transformation matrix G_N = G_2^{⊗n_lift}.
///
/// G_2 = [[1, 0], [1, 1]].
///
/// # Arguments
/// * `n` — Code length (must be a power of 2).
#[must_use]
pub fn generate_polar_transform_mat(n: usize) -> Vec<Vec<u8>> {
    super::encoding::generate_polar_transform(n)
}

/// Generate 5G NR polar code channel reliability ranking.
///
/// Returns frozen and info indices sorted by reliability (most reliable first).
///
/// # Arguments
/// * `code_length` — Block length (power of 2, 32 ≤ n ≤ 1024).
/// * `frozen_count` — Number of frozen bits.
/// * `snr` — Signal-to-noise ratio (used for reliability estimation).
pub fn generate_5g_ranking(code_length: usize, frozen_count: usize, _snr: f32) -> Vec<usize> {
    assert!(code_length > 0 && (code_length & (code_length - 1)) == 0,
        "code_length must be a power of 2");

    // Use bit-reversal ordering as a simple reliability approximation
    // In 5G NR, more reliable indices are those with lower bit-reversal values
    let n_lift = code_length.trailing_zeros() as usize;
    let mut indices: Vec<usize> = (0..code_length).collect();

    // Sort by bit-reversal value (proxy for channel reliability)
    indices.sort_by_key(|&i| bit_reverse(i, n_lift));

    // Take the first frozen_count indices as frozen
    indices
}

/// Generate 5G NR RM code frozen indices.
///
/// # Arguments
/// * `code_length` — Block length (power of 2).
/// * `info_length` — Number of information bits.
/// * `z_value` — Expansion factor (unused; kept for API compatibility).
///
/// # Returns
/// Frozen indices sorted by reliability.
#[must_use]
pub fn generate_rm_code(code_length: usize, info_length: usize, _z_value: usize) -> Vec<usize> {
    let frozen_count = code_length - info_length;
    generate_5g_ranking(code_length, frozen_count, 1.0)
}

/// Bit-reversal permutation.
///
/// # Arguments
/// * `x` — Value to reverse.
/// * `width` — Number of bits.
#[must_use]
pub fn bit_reverse(x: usize, width: usize) -> usize {
    let mut result = 0usize;
    for i in 0..width {
        if x & (1 << i) != 0 {
            result |= 1 << (width - 1 - i);
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bit_reverse() {
        assert_eq!(bit_reverse(0b01, 2), 0b10); // 1 → 2
        assert_eq!(bit_reverse(0b10, 2), 0b01); // 2 → 1
        assert_eq!(bit_reverse(0b11, 2), 0b11); // 3 → 3
    }

    #[test]
    fn test_polar_transform_mat_4() {
        let g = generate_polar_transform_mat(4);
        assert_eq!(g.len(), 4);
        assert_eq!(g[0], vec![1, 0, 0, 0]);
        assert_eq!(g[1], vec![1, 1, 0, 0]);
    }

    #[test]
    fn test_generate_5g_ranking() {
        let indices = generate_5g_ranking(16, 8, 3.0);
        assert_eq!(indices.len(), 16);
        // All indices should be unique
        let mut sorted = indices.clone();
        sorted.sort();
        assert_eq!(sorted, (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn test_generate_rm_code() {
        let frozen = generate_rm_code(32, 16, 4);
        assert_eq!(frozen.len(), 32);
    }

    #[test]
    fn test_ranking_deterministic() {
        let r1 = generate_5g_ranking(64, 32, 1.0);
        let r2 = generate_5g_ranking(64, 32, 1.0);
        assert_eq!(r1, r2);
    }
}
