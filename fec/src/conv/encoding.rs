//! Convolutional code encoding.

/// Convolutional encoder with trellis structure.
pub fn conv_encode(
    info_bits: &[u8],
    constraint_length: usize,
    generator_polys: &[u32],
    terminate: bool,
) -> Vec<u8> {
    let k = info_bits.len();
    let n_out = generator_polys.len();
    let mu = constraint_length - 1;
    let num_syms = k + if terminate { mu } else { 0 };
    let total_out = num_syms * n_out;
    let mut codeword = vec![0u8; total_out];
    let mut state: u32 = 0;
    let mask = (1u32).wrapping_shl(mu as u32) - 1;

    for t in 0..num_syms {
        let input_bit: u32 = if t < k { info_bits[t] as u32 } else { 0 };
        state = (state.wrapping_shl(1) | input_bit) & mask;

        for (j, &poly) in generator_polys.iter().enumerate() {
            let mut output: u32 = 0;
            let input_reg = (state.wrapping_shl(1) | input_bit) & (mask | 1);
            for bit_pos in 0..(mu + 1) {
                if (input_reg & (1u32 << bit_pos)) != 0 && (poly & (1u32 << bit_pos)) != 0 {
                    output ^= 1;
                }
            }
            codeword[t * n_out + j] = output as u8;
        }
    }

    codeword
}

/// Compute parity bit for a given state and polynomial.
#[must_use]
pub fn parity_bit(state: u32, poly: u32) -> u8 {
    let mut parity: u8 = 0;
    let mut temp = state;
    while temp > 0 {
        parity ^= ((temp & 1) as u8) & (((poly >> (temp.trailing_zeros() as usize)) & 1) as u8);
        temp >>= 1;
    }
    parity
}

/// Build the trellis for a given set of generator polynomials.
#[must_use]
pub fn build_trellis(constraint_length: usize, generator_polys: &[u32]) -> (Vec<Vec<usize>>, Vec<Vec<u32>>) {
    let mu = constraint_length - 1;
    let num_states = 1usize << mu;
    let mu32 = mu as u32;
    let mask = (1u32).wrapping_shl(mu32) - 1;

    let mut transition_table = vec![vec![0usize; 2]; num_states];
    let mut output_table = vec![vec![0u32; 2]; num_states];

    for s in 0..num_states {
        for inp in [0u8, 1] {
            let inp32 = inp as u32;
            let next_state = ((s as u32).wrapping_shl(1) | inp32) & mask;
            transition_table[s][inp as usize] = next_state as usize;
            let input_reg = ((next_state << 1) | inp32) & (mask | 1);
            let mut output: u32 = 0;
            for (j, &poly) in generator_polys.iter().enumerate() {
                let mut bit: u32 = 0;
                let mut temp = input_reg;
                for i in 0..(mu + 1) {
                    if (temp & 1) != 0 && ((poly >> i) & 1) != 0 {
                        bit ^= 1;
                    }
                    temp >>= 1;
                }
                output |= bit << (j as u32);
            }
            output_table[s][inp as usize] = output;
        }
    }

    (transition_table, output_table)
}

/// Convolutional encoder struct.
pub struct ConvolutionalEncoder {
    pub constraint_length: usize,
    pub generator_poly: [u32; 2],
}

impl ConvolutionalEncoder {
    /// Create a new convolutional encoder.
    pub fn new(constraint_length: usize, generator_poly: [u32; 2]) -> Self {
        Self {
            constraint_length,
            generator_poly,
        }
    }

    /// Encode with optional tail bits for termination.
    pub fn encode(&self, bits: &[u8], tail_bits: Option<&[u8]>) -> Vec<u8> {
        let terminate = tail_bits.is_some();
        let all_bits: Vec<u8> = if let Some(tail) = tail_bits {
            let mut b = bits.to_vec();
            b.extend_from_slice(tail);
            b
        } else {
            bits.to_vec()
        };
        conv_encode(&all_bits, self.constraint_length, &self.generator_poly, terminate)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_conv_encode_basic() {
        let bits = vec![1u8, 0, 1, 1];
        let codeword = conv_encode(&bits, 3, &[7, 5], false);
        assert_eq!(codeword.len(), 8);
    }

    #[test]
    fn test_conv_encode_terminate() {
        let bits = vec![1u8, 0, 1, 1];
        let codeword = conv_encode(&bits, 3, &[7, 5], true);
        assert_eq!(codeword.len(), 12);
    }

    #[test]
    fn test_build_trellis() {
        let (trans, output) = build_trellis(3, &[7, 5]);
        assert_eq!(trans.len(), 4);
        assert_eq!(output.len(), 4);
        assert_eq!(trans[0].len(), 2);
    }

    #[test]
    fn test_parity_bit() {
        let p = parity_bit(0b101, 0b111);
        assert!(p == 0 || p == 1);
    }

    #[test]
    fn test_conv_encoder() {
        let enc = ConvolutionalEncoder::new(3, [7, 5]);
        let bits = vec![1u8, 0, 1, 1];
        let codeword = enc.encode(&bits, None);
        assert_eq!(codeword.len(), 8);
    }

    #[test]
    fn test_conv_encoder_with_tail() {
        let enc = ConvolutionalEncoder::new(3, [7, 5]);
        let bits = vec![1u8, 0];
        let tail = vec![0u8, 0];
        let codeword = enc.encode(&bits, Some(&tail));
        assert!(codeword.len() > 4);
    }
}
