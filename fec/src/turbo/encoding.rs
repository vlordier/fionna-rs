//! Turbo code encoding.

use crate::interleaving::turbo_interleave_perm;

/// 3GPP Turbo code generator polynomials for RSC encoders.
#[must_use]
pub fn turbo_gen_poly(constraint_length: usize) -> (u32, u32) {
    match constraint_length {
        3 => (0b111, 0b101),
        4 => (0b1111, 0b1011),
        5 => (0b11111, 0b11011),
        6 => (0b111111, 0b111011),
        _ => panic!("constraint_length must be 3, 4, 5, or 6"),
    }
}

/// RSC encoder for a single constituent code.
fn rsc_encode(bits: &[u8], constraint_length: usize, g0: u32, g1: u32) -> Vec<u8> {
    let mu: u32 = (constraint_length - 1) as u32;
    let num_syms: usize = bits.len();
    let mask: u32 = (1u32 << mu) - 1;
    let reg_mask: u32 = (1u32 << (mu + 1)) - 1;

    let mut parity = Vec::with_capacity(num_syms + mu as usize);

    let mut state: u32 = 0;

    for &bit in bits {
        let b: u32 = (bit & 1) as u32;
        let input_reg = ((state << 1) | b) & reg_mask;

        let mut parity_bit: u32 = 0;
        let mut temp = input_reg;
        for _ in 0..(mu + 1) {
            parity_bit ^= temp & 1;
            temp >>= 1;
        }

        state = ((state << 1) | b) & mask;
        parity.push((parity_bit & 1) as u8);
    }

    let mut last_parity: u32 = 0;
    for _ in 0..mu {
        let input_bit: u32 = last_parity ^ (state & 1);
        let input_reg = ((state << 1) | input_bit) & reg_mask;

        let mut new_parity: u32 = 0;
        let mut temp = input_reg;
        for _ in 0..(mu + 1) {
            new_parity ^= temp & 1;
            temp >>= 1;
        }

        parity.push((new_parity & 1) as u8);
        last_parity = new_parity & 1;
        state = ((state << 1) | input_bit) & mask;
    }

    parity
}

/// Turbo encoder.
pub struct TurboEncoder {
    pub constraint_length: usize,
    pub generator_poly: (u32, u32),
    num_bits: usize,
}

impl TurboEncoder {
    pub fn new(constraint_length: usize) -> Self {
        let (g0, g1) = turbo_gen_poly(constraint_length);
        Self {
            constraint_length,
            generator_poly: (g0, g1),
            num_bits: 0,
        }
    }

    pub fn encode(&mut self, bits: &[u8]) -> (Vec<u8>, Vec<u8>, Vec<u8>) {
        let (g0, g1) = self.generator_poly;
        let _ = (g0, g1);
        let k = bits.len();
        self.num_bits = k;

        let systematic = bits.to_vec();
        let parity1_full = rsc_encode(bits, self.constraint_length, g0, g1);
        let parity1_only: Vec<u8> = parity1_full.iter().take(k).cloned().collect();

        let perm = turbo_interleave_perm(k);
        let interleaved_bits: Vec<u8> = (0..k).map(|i| bits[perm[i]]).collect();

        let parity2_full = rsc_encode(&interleaved_bits, self.constraint_length, g0, g1);
        let parity2_only: Vec<u8> = parity2_full.iter().take(k).cloned().collect();

        (systematic, parity1_only, parity2_only)
    }

    #[must_use]
    pub const fn num_bits(&self) -> usize {
        self.num_bits
    }

    #[must_use]
    pub const fn constraint_length(&self) -> usize {
        self.constraint_length
    }
}

/// Turbo interleaver.
pub struct TurboInterleaver {
    pub width: usize,
    pub height: usize,
    pub permutation: Vec<usize>,
}

impl TurboInterleaver {
    pub fn new(width: usize) -> Self {
        let perm = turbo_interleave_perm(width);
        let height = (width as f64).sqrt().ceil() as usize;
        Self {
            width,
            height,
            permutation: perm,
        }
    }

    #[must_use]
    pub fn generate_permutation(frame_size: usize, _row: usize) -> Vec<usize> {
        turbo_interleave_perm(frame_size)
    }

    pub fn interleave(&self, bits: &[u8]) -> Vec<u8> {
        self.permutation.iter().map(|&i| bits[i]).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_turbo_gen_poly() {
        let (g0, g1) = turbo_gen_poly(4);
        assert_eq!(g0, 0b1111);
        assert_eq!(g1, 0b1011);
    }

    #[test]
    fn test_rsc_encode_basic() {
        let bits = vec![1u8, 0, 1, 1];
        let out = rsc_encode(&bits, 3, 0b111, 0b101);
        assert!(!out.is_empty());
    }

    #[test]
    fn test_turbo_encode_basic() {
        let mut encoder = TurboEncoder::new(4);
        let bits = vec![1u8, 0, 1, 1, 0, 1, 0, 0];
        let (sys, par1, par2) = encoder.encode(&bits);
        assert_eq!(sys.len(), 8);
        assert_eq!(par1.len(), 8);
        assert_eq!(par2.len(), 8);
    }

    #[test]
    fn test_turbo_interleaver_perm() {
        let perm = turbo_interleave_perm(16);
        assert_eq!(perm.len(), 16);
        let mut sorted = perm.clone();
        sorted.sort();
        assert_eq!(sorted, (0..16).collect::<Vec<_>>());
    }

    #[test]
    fn test_turbo_interleaver() {
        let ti = TurboInterleaver::new(16);
        let bits: Vec<u8> = (0..16).map(|x| x as u8).collect();
        let interleaved = ti.interleave(&bits);
        assert_ne!(interleaved, bits);
    }

    #[test]
    fn test_turbo_constraints() {
        assert!(turbo_gen_poly(3).0 != 0);
        assert!(turbo_gen_poly(5).0 != 0);
    }
}
