//! CRC generation and checking for 5G NR.
//!
//! Implements the CRC polynomial and systematic generator-matrix approach
//! from 3GPP TS 38.212 (Table 7.3.1-1), matching Sionna's
//! `sionna.phy.fec.crc` bit-for-bit.

/// 5G NR CRC degree selection (3GPP TS 38.212, Table 7.3.1-1).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CRCDegree {
    Crc24A,
    Crc24B,
    Crc24C,
    Crc16,
    Crc11,
    Crc6,
}

impl CRCDegree {
    /// CRC length in bits.
    #[must_use]
    pub const fn length(&self) -> usize {
        match self {
            CRCDegree::Crc24A | CRCDegree::Crc24B | CRCDegree::Crc24C => 24,
            CRCDegree::Crc16 => 16,
            CRCDegree::Crc11 => 11,
            CRCDegree::Crc6 => 6,
        }
    }

    /// CRC coefficients (polynomial powers with non-zero terms), highest first.
    fn coeffs(&self) -> &'static [usize] {
        match self {
            CRCDegree::Crc24A => &[24usize, 23, 18, 17, 14, 11, 10, 7, 6, 5, 4, 3, 1, 0][..],
            CRCDegree::Crc24B => &[24usize, 23, 6, 5, 1, 0][..],
            CRCDegree::Crc24C => &[24usize, 23, 21, 20, 17, 15, 13, 12, 8, 4, 2, 1, 0][..],
            CRCDegree::Crc16 => &[16usize, 12, 5, 0][..],
            CRCDegree::Crc11 => &[11usize, 10, 9, 5, 0][..],
            CRCDegree::Crc6 => &[6usize, 5, 0][..],
        }
    }

    /// Build the inverted generator polynomial (MSB-first), matching Sionna.
    fn poly_inv(&self) -> Vec<u8> {
        let len = self.length();
        let mut pol = vec![0u8; len + 1];
        for &c in self.coeffs() {
            pol[len - c] = 1;
        }
        pol
    }

    /// Build the (k, crc_length) generator matrix via LFSR recursion, matching Sionna.
    /// g_mat[i] is the parity contribution of the unit vector with a single 1 at position i.
    fn build_g_matrix(&self, k: usize) -> Vec<Vec<u8>> {
        let crc_len = self.length();
        let pol = self.poly_inv();
        let mut g_mat = vec![vec![0u8; crc_len]; k];
        let mut x_crc = vec![0u8; crc_len];
        x_crc[0] = 1;
        for i in 0..k {
            // Shift by one position
            let mut shifted = vec![0u8; crc_len + 1];
            shifted[..crc_len].copy_from_slice(&x_crc);
            shifted[crc_len] = 0;
            if shifted[0] == 1 {
                for j in 0..crc_len + 1 {
                    if j < pol.len() {
                        shifted[j] ^= pol[j];
                    }
                }
            }
            x_crc = shifted[1..].to_vec();
            g_mat[k - i - 1] = x_crc.clone();
        }
        g_mat
    }
}

/// CRC encoder that appends parity bits.
pub struct CRCEncoder {
    pub crc_degree: CRCDegree,
    pub k: usize,
    g_matrix: Vec<Vec<u8>>,
}

impl CRCEncoder {
    /// Create a new CRC encoder with a specified k (information bits).
    pub fn new(crc_degree: CRCDegree, k: usize) -> Self {
        let g_matrix = crc_degree.build_g_matrix(k);
        Self {
            crc_degree,
            k,
            g_matrix,
        }
    }

    /// Compute the CRC parity bits for the given information bits.
    pub fn encode(&self, bits: &[u8]) -> Vec<u8> {
        assert_eq!(bits.len(), self.k, "input length must match encoder k");
        let crc_len = self.crc_degree.length();

        let mut crc_parity = vec![0u8; crc_len];
        for (i, &b) in bits.iter().enumerate() {
            if b == 1 {
                for j in 0..crc_len {
                    crc_parity[j] ^= self.g_matrix[i][j];
                }
            }
        }

        let mut out = bits.to_vec();
        out.extend(crc_parity);
        out
    }

    #[must_use]
    pub const fn degree(&self) -> CRCDegree {
        self.crc_degree
    }

    #[must_use]
    pub const fn k(&self) -> usize {
        self.k
    }

    #[must_use]
    pub fn n(&self) -> usize {
        self.k + self.crc_degree.length()
    }
}

/// CRC decoder that verifies CRC and strips parity bits.
pub struct CRCDecoder {
    pub crc_degree: CRCDegree,
    encoder: CRCEncoder,
}

impl CRCDecoder {
    pub fn new(crc_degree: CRCDegree, k: usize) -> Self {
        Self {
            crc_degree,
            encoder: CRCEncoder::new(crc_degree, k),
        }
    }

    /// Verify CRC and strip parity bits. Returns `(info_bits, crc_valid)`.
    pub fn decode(&self, received: &[u8]) -> (Vec<u8>, bool) {
        let crc_len = self.crc_degree.length();
        let expected_total = self.encoder.k + crc_len;

        if received.len() != expected_total {
            return (received.to_vec(), false);
        }

        let (info_bits, received_crc) = received.split_at(self.encoder.k);

        let expected_crc = {
            let mut crc = vec![0u8; crc_len];
            for (i, &b) in info_bits.iter().enumerate() {
                if b == 1 {
                    for j in 0..crc_len {
                        crc[j] ^= self.encoder.g_matrix[i][j];
                    }
                }
            }
            crc
        };

        let crc_valid = received_crc == expected_crc.as_slice();
        (info_bits.to_vec(), crc_valid)
    }

    #[must_use]
    pub const fn degree(&self) -> CRCDegree {
        self.crc_degree
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_crc24a_encode_decode() {
        let info = vec![1u8, 0, 1, 1, 0, 0, 1, 0, 1, 1];
        let encoder = CRCEncoder::new(CRCDegree::Crc24A, info.len());
        let codeword = encoder.encode(&info);
        assert_eq!(codeword.len(), info.len() + 24);

        let decoder = CRCDecoder::new(CRCDegree::Crc24A, info.len());
        let (decoded, valid) = decoder.decode(&codeword);
        assert!(valid);
        assert_eq!(decoded, info);
    }

    #[test]
    fn test_crc24b_error_detection() {
        let info = vec![0u8, 1, 1, 0, 1, 0, 0, 1];
        let encoder = CRCEncoder::new(CRCDegree::Crc24B, info.len());
        let mut codeword = encoder.encode(&info);

        codeword[3] ^= 1;

        let decoder = CRCDecoder::new(CRCDegree::Crc24B, info.len());
        let (_decoded, valid) = decoder.decode(&codeword);
        assert!(!valid);
    }

    #[test]
    fn test_crc16_simple() {
        let info = vec![1u8, 1, 1];
        let encoder = CRCEncoder::new(CRCDegree::Crc16, info.len());
        let codeword = encoder.encode(&info);
        assert_eq!(codeword.len(), 3 + 16);

        let decoder = CRCDecoder::new(CRCDegree::Crc16, info.len());
        let (decoded, valid) = decoder.decode(&codeword);
        assert!(valid);
        assert_eq!(decoded, info);
    }

    #[test]
    fn test_crc24a_matches_sionna() {
        // Reference vector: Sionna CRCEncoder("CRC24A") on this input.
        // Computed with sionna==2.2.6 (biliary, see bench/reference/sionna_reference.py).
        let info = vec![1u8, 0, 1, 1, 0, 0, 1, 0, 1, 1];
        let encoder = CRCEncoder::new(CRCDegree::Crc24A, info.len());
        let codeword = encoder.encode(&info);
        let parity = &codeword[info.len()..];
        // Expected parity computed via Sionna (see test_vector in bench/reference)
        let expected_parity: Vec<u8> = vec![0, 1, 0, 0, 1, 0, 1, 0, 1, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 0, 0, 1];
        assert_eq!(parity, expected_parity.as_slice());
    }

    #[test]
    fn test_crc8_roundtrip() {
        let info = vec![0u8, 1, 0, 1];
        let encoder = CRCEncoder::new(CRCDegree::Crc6, info.len());
        let codeword = encoder.encode(&info);
        let decoder = CRCDecoder::new(CRCDegree::Crc6, info.len());
        let (decoded, valid) = decoder.decode(&codeword);
        assert!(valid);
        assert_eq!(decoded, info);
    }
}
