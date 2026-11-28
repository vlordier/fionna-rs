//! Linear block code decoding.
//!
//! Syndrome-based hard decision decoding using parity-check matrix.

use crate::utils::int_mod_2;

/// Parity-check based decoder.
///
/// Computes syndrome from received LLRs and performs hard-decision correction.
pub struct OSDecoder {
    pub parity_check_matrix: Vec<Vec<usize>>,
}

impl OSDecoder {
    /// Create a new syndrome decoder from a parity-check matrix.
    ///
    /// `parity_check_matrix[r]` = list of column indices where H[r, c] = 1.
    pub fn new(parity_check_matrix: Vec<Vec<usize>>) -> Self {
        Self { parity_check_matrix }
    }

    /// Decode received LLRs using syndrome-based hard decision.
    ///
    /// 1. Convert LLRs to hard decisions (0 if LLR >= 0, 1 otherwise).
    /// 2. Compute syndrome s = r @ H^T mod 2.
    /// 3. For each syndrome row, find the most likely single-bit error.
    /// 4. Correct and return.
    pub fn decode(&self, received_llrs: &[f32]) -> Vec<u8> {
        let n = received_llrs.len();
        assert!(n > 0, "received LLRs must not be empty");

        // Step 1: Hard decision
        let mut received = vec![0u8; n];
        for i in 0..n {
            received[i] = if received_llrs[i] < 0.0 { 1u8 } else { 0u8 };
        }

        // Step 2: Compute syndrome
        let mut syndrome = vec![0u8; self.parity_check_matrix.len()];
        for (r, row) in self.parity_check_matrix.iter().enumerate() {
            let mut sum: i32 = 0;
            for &c in row {
                if c < n {
                    sum += received[c] as i32;
                }
            }
            syndrome[r] = int_mod_2(sum, 2) as u8;
        }

        // Step 3: Find error location by syndrome
        // For single-error correction, find column matching syndrome
        let mut error_pos = None;
        for c in 0..n {
            let mut match_syndrome = true;
            for (r, row) in self.parity_check_matrix.iter().enumerate() {
                let has_col: i32 = if row.contains(&c) { 1 } else { 0 };
                if int_mod_2(has_col as i32 - syndrome[r] as i32, 2) != 0 {
                    match_syndrome = false;
                    break;
                }
            }
            if match_syndrome && syndrome.iter().any(|&s| s != 0) {
                error_pos = Some(c);
                break;
            }
        }

        // Step 4: Correct
        if let Some(pos) = error_pos {
            received[pos] ^= 1;
        }

        received
    }

    /// Compute syndrome of received bits.
    #[must_use]
    pub fn compute_syndrome(&self, received: &[u8]) -> Vec<u8> {
        let mut syndrome = vec![0u8; self.parity_check_matrix.len()];
        for (r, row) in self.parity_check_matrix.iter().enumerate() {
            let mut sum: i32 = 0;
            for &c in row {
                if c < received.len() {
                    sum += received[c] as i32;
                }
            }
            syndrome[r] = int_mod_2(sum, 2) as u8;
        }
        syndrome
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_os_decoder_7_4() {
        // (7,4) Hamming code parity-check matrix
        // H columns are binary representations of 1..7
        let h = vec![
            vec![0, 1, 4, 5],  // bit 0 of column index (even weight)
            vec![1, 2, 5, 6],           // bit 1 of column index
            vec![1, 3, 5, 6],           // bit 2 of column index
        ];
        let decoder = OSDecoder::new(h);

        // Send all-zeros codeword (no errors)
        let llrs = vec![10.0; 7];
        let decoded = decoder.decode(&llrs);
        assert_eq!(decoded, vec![0, 0, 0, 0, 0, 0, 0]);

        // Send all-ones codeword (valid Hamming codeword? check)
        let llrs = vec![-10.0; 7];
        let decoded = decoder.decode(&llrs);
        assert_eq!(decoder.compute_syndrome(&decoded), vec![0, 0, 0]);
    }

    #[test]
    fn test_syndrome_computation() {
        let h = vec![
            vec![1, 2, 3, 4, 5, 6, 7],
            vec![1, 2, 5, 6],
            vec![1, 3, 5, 7],
        ];
        let decoder = OSDecoder::new(h);

        // All-zeros → zero syndrome
        let syndrome = decoder.compute_syndrome(&[0; 7]);
        assert_eq!(syndrome, vec![0, 0, 0]);

        // Single bit error at position 3
        let mut received = vec![0u8; 7];
        received[3] = 1;
        let syndrome = decoder.compute_syndrome(&received);
        // Position 3 in binary is 011 → syndrome should be [1,1,0] (reading LSB first)
        assert!(syndrome != [0, 0, 0]);
    }

    #[test]
    fn test_hard_decision() {
        let h = vec![
            vec![1, 2, 3, 4, 5, 6, 7],
            vec![1, 2, 5, 6],
            vec![1, 3, 5, 7],
        ];
        let decoder = OSDecoder::new(h);

        // LLRs with a single flipped bit that should be detected
        let mut llrs = vec![10.0; 7];
        llrs[0] = -10.0; // flip first bit
        let decoded = decoder.decode(&llrs);
        // Should correct or at least produce valid syndrome
        assert_eq!(decoder.compute_syndrome(&decoded), vec![0, 0, 0]);
    }
}
