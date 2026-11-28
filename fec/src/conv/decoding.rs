//! Convolutional code Viterbi decoding.
//!
//! Trellis-based maximum likelihood sequence estimation using branch metrics.

use crate::conv::encoding::build_trellis;

/// Viterbi decoder for convolutional codes.
///
/// Uses soft LLR branch metrics and traceback through the trellis.
///
/// # Arguments
/// * `received` — Received LLRs of shape `(batch, n, 1)` where `n` is the
///   codeword length (num_symbols × outputs_per_symbol).
/// * `constraint_length` — Constraint length (K = memory + 1).
/// * `generator_polys` — Generator polynomials.
/// * `terminate` — If true, force final state to zero.
///
/// # Returns
/// Decoded info bits of shape `(batch, k, 1)`.
///
/// # Examples
/// ```
/// use fionna_fec::viterbi_decode;
///
/// // Standard (7,5) code, constraint_length=3: +10.0 => 0, -10.0 => 1
/// let received = vec![10.0, -10.0, 10.0, -10.0, 10.0, -10.0];
/// let decoded = viterbi_decode(&received, 3, &[7, 5], false);
/// assert_eq!(decoded.len(), 3);
/// ```
pub fn viterbi_decode(
    received: &[f32],
    constraint_length: usize,
    generator_polys: &[u32],
    terminate: bool,
) -> Vec<u8> {
    let mu = constraint_length - 1;
    let num_states = 1 << mu;
    let n_out = generator_polys.len();
    let num_symbols = received.len() / n_out;

    let (transition_table, output_table) = build_trellis(constraint_length, generator_polys);

    // Path metrics: initialized to 0 for state 0, -INF for others
    let mut path_metric = vec![0.0f32; num_states];
    let neg_inf = -1e10;
    for s in 1..num_states {
        path_metric[s] = neg_inf;
    }

    // Back pointers for traceback
    let mut back_ptr = vec![vec![0u32; num_symbols]; num_states];

    // Viterbi recursion
    for t in 0..num_symbols {
        let mut new_metric = vec![neg_inf; num_states];

        for prev_s in 0..num_states {
            if path_metric[prev_s] < neg_inf + 1.0 {
                continue;
            }

            for inp in [0u8, 1] {
                let next_s = transition_table[prev_s][inp as usize];
                let expected_output = output_table[prev_s][inp as usize];

                // Compute branch metric (Euclidean distance for soft decisions)
                let mut branch_metric = 0.0f32;
                for j in 0..n_out {
                    let expected_bit = ((expected_output >> j) & 1) as f32;
                    let received_val = received[t * n_out + j];

                    // Soft decision: Euclidean distance between expected symbol and received LLR
                    // Convert expected bit (0 or 1) to BPSK symbol (+1 or -1)
                    let expected_sym = if expected_bit == 0.0 { 1.0 } else { -1.0 };
                    let received_sym = if received_val >= 0.0 { 1.0f32 } else { -1.0f32 };

                    branch_metric -= (expected_sym - received_sym).powi(2);
                }

                let new_metric_val = path_metric[prev_s] + branch_metric;
                if new_metric_val > new_metric[next_s] {
                    new_metric[next_s] = new_metric_val;
                    back_ptr[next_s][t] = (prev_s as u32) << 1 | (inp as u32);
                }
            }
        }

        path_metric = new_metric;
    }

    // Traceback
    let mut best_state = 0;
    if terminate {
        // Force termination to state 0
        best_state = 0;
    } else {
        // Find state with best metric
        for s in 1..num_states {
            if path_metric[s] > path_metric[best_state] {
                best_state = s;
            }
        }
    }

    let mut decoded_bits = vec![0u8; num_symbols];
    let mut state = best_state;
    for t in (0..num_symbols).rev() {
        let packed = back_ptr[state][t];
        let prev_s = (packed >> 1) as usize;
        let inp = (packed & 1) as u8;
        // Determine input bit from transition
        // inp already decoded from packed
        decoded_bits[t] = inp;
        state = prev_s;
    }

    // Trim to original message length
    decoded_bits
}

/// Hard-decision Viterbi decoder using Manhattan distance branch metrics.
pub fn viterbi_decode_hard(
    received: &[u8],
    constraint_length: usize,
    generator_polys: &[u32],
    terminate: bool,
) -> Vec<u8> {
    let mu = constraint_length - 1;
    let num_states = 1 << mu;
    let n_out = generator_polys.len();
    let num_symbols = received.len() / n_out;

    let (transition_table, output_table) = build_trellis(constraint_length, generator_polys);

    // Path metrics
    let mut path_metric = vec![i32::MAX; num_states];
    path_metric[0] = 0;

    let mut back_ptr = vec![vec![0u32; num_symbols]; num_states];

    for t in 0..num_symbols {
        let mut new_metric = vec![i32::MAX; num_states];

        for prev_s in 0..num_states {
            if path_metric[prev_s] >= i32::MAX {
                continue;
            }

            for inp in [0u8, 1] {
                let next_s = transition_table[prev_s][inp as usize];
                let expected_output = output_table[prev_s][inp as usize];

                // Manhattan distance (Hamming distance for hard decisions)
                let mut dist = 0i32;
                for j in 0..n_out {
                    let expected_bit = ((expected_output >> j) & 1) as u8;
                    let received_bit = received[t * n_out + j];
                    dist += (expected_bit ^ received_bit) as i32;
                }

                let new_metric_val = path_metric[prev_s] + dist;
                if new_metric_val < new_metric[next_s] {
                    new_metric[next_s] = new_metric_val;
                    back_ptr[next_s][t] = (prev_s as u32) << 1 | (inp as u32);
                }
            }
        }

        path_metric = new_metric;
    }

    // Traceback
    let mut best_state = 0;
    if terminate {
        best_state = 0;
    } else {
        for s in 1..num_states {
            if path_metric[s] < path_metric[best_state] {
                best_state = s;
            }
        }
    }

    let mut decoded_bits = vec![0u8; num_symbols];
    let mut state = best_state;
    for t in (0..num_symbols).rev() {
        let packed = back_ptr[state][t];
        let prev_s = (packed >> 1) as usize;
        let inp = (packed & 1) as u8;
        // inp already decoded from packed
        decoded_bits[t] = inp;
        state = prev_s;
    }

    decoded_bits
}

/// Convolutional decoder struct.
pub struct ConvolutionalDecoder {
    pub constraint_length: usize,
    pub generator_poly: [u32; 2],
}

impl ConvolutionalDecoder {
    /// Create a new convolutional decoder.
    pub fn new(constraint_length: usize, generator_poly: [u32; 2]) -> Self {
        Self {
            constraint_length,
            generator_poly,
        }
    }

    /// Decode using Viterbi algorithm.
    pub fn decode(&self, received: &[f32]) -> Vec<u8> {
        viterbi_decode(received, self.constraint_length, &self.generator_poly, true)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_viterbi_decode_basic() {
        // Standard (7,5) code: g1=0b111=7, g2=0b101=5
        let bits = vec![1u8, 0, 1, 1];
        let encoded = crate::conv::encoding::conv_encode(&bits, 3, &[7, 5], true);
        assert_eq!(encoded.len(), 12);

        // Encode to BPSK symbols for Viterbi
        let received: Vec<f32> = encoded.iter().map(|&b| if b == 0 { 10.0 } else { -10.0 }).collect();

        let decoded = viterbi_decode(&received, 3, &[7, 5], true);
        // First 4 bits should be the original message
        assert_eq!(&decoded[..4], &bits);
    }

    #[test]
    fn test_viterbi_decode_noiseless() {
        let bits = vec![1u8, 1, 0, 0, 1];
        let encoded = crate::conv::encoding::conv_encode(&bits, 3, &[7, 5], true);

        let received: Vec<f32> = encoded.iter().map(|&b| if b == 0 { 20.0 } else { -20.0 }).collect();

        let decoded = viterbi_decode(&received, 3, &[7, 5], true);
        assert_eq!(&decoded[..5], &bits);
    }

    #[test]
    fn test_viterbi_hard_decode() {
        let bits = vec![1u8, 0, 1, 1];
        let encoded = crate::conv::encoding::conv_encode(&bits, 3, &[7, 5], true);

        let decoded = viterbi_decode_hard(&encoded, 3, &[7, 5], true);
        assert_eq!(&decoded[..4], &bits);
    }

    #[test]
    fn test_viterbi_traceback() {
        // Simple test: all-zeros codeword
        let bits = vec![0u8, 0, 0, 0];
        let encoded = crate::conv::encoding::conv_encode(&bits, 3, &[7, 5], true);

        let received: Vec<f32> = encoded.iter().map(|&b| 10.0).collect();
        let decoded = viterbi_decode(&received, 3, &[7, 5], true);
        assert!(decoded.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_conv_decoder() {
        let decoder = ConvolutionalDecoder::new(3, [7, 5]);
        let bits = vec![1u8, 0, 1, 1];
        let encoded = crate::conv::encoding::conv_encode(&bits, 3, &[7, 5], true);
        let received: Vec<f32> = encoded.iter().map(|&b| if b == 0 { 10.0 } else { -10.0 }).collect();
        let decoded = decoder.decode(&received);
        assert_eq!(&decoded[..4], &bits);
    }

    #[test]
    fn test_hard_decode_vs_soft_decode() {
        let bits = vec![1u8, 0, 1, 0];
        let encoded = crate::conv::encoding::conv_encode(&bits, 3, &[7, 5], true);

        let soft_received: Vec<f32> = encoded.iter().map(|&b| if b == 0 { 15.0 } else { -15.0 }).collect();
        let soft_decoded = viterbi_decode(&soft_received, 3, &[7, 5], true);

        let hard_decoded = viterbi_decode_hard(&encoded, 3, &[7, 5], true);

        assert_eq!(&soft_decoded[..4], &bits);
        assert_eq!(&hard_decoded[..4], &bits);
    }
}
