//! Fionna FEC — Forward Error Correction for 5G NR.
//!
//! Complete FEC implementations: CRC, block interleaving, scrambling,
//! LDPC, Polar, Turbo, Convolutional, and Linear block codes.
//!
//! Uses `num-complex` for complex arithmetic, `ndarray` for matrix ops,
//! and `rand` for RNG.

// ─── Modules ────────────────────────────────────────────────────────────────

pub mod crc;
pub mod interleaving;
pub mod rate_matching;
pub mod scrambling;
pub mod utils;

pub mod ldpc {
    pub mod encoding;
    pub mod decoding;
    pub mod tables;
}

pub mod polar {
    pub mod encoding;
    pub mod decoding;
    pub mod utils;
}

pub mod turbo {
    pub mod encoding;
    pub mod decoding;
    pub mod coeffs;
}

pub mod conv {
    pub mod encoding;
    pub mod decoding;
}

pub mod linear {
    pub mod encoding;
    pub mod decoding;
}

// ─── Re-exports (convenience) ───────────────────────────────────────────────

pub use crc::{CRCEncoder, CRCDecoder};
pub use interleaving::{Interleaver, BlockInterleaver, RandomInterleaver};
pub use scrambling::{Scrambler, TB5GScrambler, Descrambler};
pub use utils::{int_mod_2, xor_slices, hamming_weight, hamming_distance, llr_to_bits, bits_to_llr, rate_match};
pub use ldpc::encoding::{LDPC5GEncoder, BaseGraph};
pub use ldpc::decoding::{LDPCBPDecoder, LDPC5GDecoder, UpdateFunction};
pub use polar::encoding::{PolarEncoder, Polar5GEncoder};
pub use polar::utils::generate_polar_transform_mat;
pub use polar::decoding::{PolarSCDecoder, PolarSCLDecoder, PolarBPDecoder};
pub use turbo::encoding::{TurboEncoder, TurboInterleaver, turbo_gen_poly};
pub use turbo::decoding::{TurboDecoder, BCJRDecoder};
pub use conv::encoding::{ConvolutionalEncoder, conv_encode, build_trellis};
pub use conv::decoding::{ConvolutionalDecoder, viterbi_decode, viterbi_decode_hard};
pub use linear::encoding::LinearEncoder;
pub use linear::decoding::OSDecoder;

/// 5G NR CRC degree selection.
pub use crc::CRCDegree;

/// Convenience: compute and append CRC to data.
///
/// # Arguments
/// * `data` — Input bits (as bytes, MSB first).
/// * `degree` — CRC polynomial type.
///
/// # Returns
/// Data bytes followed by CRC bytes.
#[must_use]
pub fn crc_encode(data: &[u8], degree: CRCDegree) -> Vec<u8> {
    let encoder = CRCEncoder::new(degree, data.len());
    encoder.encode(data)
}

/// Convenience: check CRC in data and return info bits + validity.
///
/// # Arguments
/// * `codeword` — Full codeword (data + CRC).
/// * `degree` — CRC polynomial type.
///
/// # Returns
/// `(info_bits, valid)` where info_bits is data without CRC, and valid
/// indicates CRC check result.
#[must_use]
pub fn crc_decode(codeword: &[u8], degree: CRCDegree) -> (Vec<u8>, bool) {
    let crc_len = degree.length();
    let info_len = codeword.len() - crc_len;
    if info_len <= 0 {
        return (codeword.to_vec(), false);
    }
    let decoder = CRCDecoder::new(degree, info_len);
    decoder.decode(codeword)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crc_encode_decode() {
        let data = vec![0u8, 1, 1, 0, 1, 0, 0, 1];
        let codeword = crc_encode(&data, CRCDegree::Crc24A);
        let (decoded, valid) = crc_decode(&codeword, CRCDegree::Crc24A);
        assert!(valid);
        assert_eq!(decoded, data);
    }

    #[test]
    fn test_crc_encode_decode_invalid() {
        let data = vec![0u8, 1, 1, 0, 1, 0, 0, 1];
        let codeword = crc_encode(&data, CRCDegree::Crc24A);
        let mut corrupted = codeword.clone();
        corrupted[0] ^= 1;
        let (_decoded, valid) = crc_decode(&corrupted, CRCDegree::Crc24A);
        assert!(!valid);
    }

    #[test]
    fn test_scramble_descramble() {
        let seq = TB5GScrambler::new(42, 1).generate_sequence(16);
        let bits = vec![1, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 1, 0, 0, 1, 1];
        let scrambled = Scrambler::scramble(&bits, &seq);
        let recovered = Descrambler::descramble(&scrambled, &seq);
        assert_eq!(bits, recovered);
    }

    #[test]
    fn test_block_interleave_deinterleave() {
        let bits: Vec<u8> = (0..12).map(|x| x as u8).collect();
        let bi = BlockInterleaver::new(3, 4);
        let interleaved = bi.interleave(&bits);
        let recovered = bi.deinterleave(&interleaved);
        assert_eq!(bits, recovered);
    }

    #[test]
    fn test_polar_sc_decode_noiseless() {
        let frozen = vec![0usize, 1];
        let decoder = PolarSCDecoder::new(frozen, 4);
        let llrs = vec![10.0, 10.0, 10.0, 10.0];
        let decoded = decoder.decode(&llrs);
        assert_eq!(decoded.len(), 2);
        assert!(decoded.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_conv_encode_simple() {
        let bits = vec![1u8, 0, 1, 1];
        let codeword = conv_encode(&bits, 3, &[7, 5], false);
        assert_eq!(codeword.len(), 8);
    }

    #[test]
    fn test_viterbi_traceback() {
        let bits = vec![1u8, 0, 1, 1];
        let encoded = crate::conv::encoding::conv_encode(&bits, 3, &[7, 5], true);
        let received: Vec<f32> = encoded.iter().map(|&b| if b == 0 { 10.0 } else { -10.0 }).collect();
        let decoded = viterbi_decode(&received, 3, &[7, 5], true);
        assert_eq!(&decoded[..4], &bits);
    }

    #[test]
    fn test_linear_encoder_simple() {
        let g = vec![
            vec![1, 0, 0, 1, 1],
            vec![0, 1, 0, 1, 0],
            vec![0, 0, 1, 0, 1],
        ];
        let enc = LinearEncoder::new(g);
        let message = vec![1u8, 0, 1];
        let codeword = enc.encode(&message);
        assert_eq!(codeword.len(), 5);
    }

    #[test]
    fn test_ldpc_decode_noiseless() {
        // Simple (6,3) code: H = [[1,1,0,1,0,0],[1,0,1,0,1,0],[0,1,1,0,0,1]]
        let h = vec![
            vec![0, 1, 3],
            vec![0, 2, 4],
            vec![1, 2, 5],
        ];
        let decoder = crate::ldpc::decoding::LDPCBPDecoder::new(h, 50, UpdateFunction::Sum);
        let llrs = vec![10.0, -10.0, 10.0, -10.0, 10.0, -10.0];
        let decoded = decoder.decode(&llrs);
        assert_eq!(decoded, vec![0, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn test_turbo_encode_decode() {
        let mut encoder = TurboEncoder::new(4);
        let bits = vec![1u8, 0, 1, 1, 0, 1, 0, 0];
        let (sys, par1, par2) = encoder.encode(&bits);

        // Convert to LLRs for decoding
        let sys_llrs: Vec<f32> = sys.iter().map(|&b| if b == 0 { 10.0 } else { -10.0 }).collect();
        let par1_llrs: Vec<f32> = par1.iter().map(|&b| if b == 0 { 10.0 } else { -10.0 }).collect();
        let par2_llrs: Vec<f32> = par2.iter().map(|&b| if b == 0 { 10.0 } else { -10.0 }).collect();

        let mut decoder = TurboDecoder::new(4, 10);
        let decoded = decoder.decode(&sys_llrs, &par1_llrs, &par2_llrs);
        assert_eq!(decoded.len(), 8);
    }

    #[test]
    fn test_utils_xor() {
        assert_eq!(xor_slices(&[1, 0, 1], &[0, 1, 1]), vec![1, 1, 0]);
    }

    #[test]
    fn test_utils_hamming() {
        assert_eq!(hamming_weight(&[1, 0, 1, 1]), 3);
        assert_eq!(hamming_distance(&[1, 0, 1], &[0, 1, 1]), 2);
    }

    #[test]
    fn test_rate_match() {
        let coded = vec![1, 0, 1, 1, 0];
        let matched = rate_match(&coded, 7);
        assert_eq!(matched, vec![1, 0, 1, 1, 0, 1, 0]);
    }
}
