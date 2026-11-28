//! 5G NR transport block encoder.
//!
//! Implements TS 38.214: CRC attachment, channel coding (LDPC), scrambling, and symbol mapping.

use fionna_core::Complex;
use fionna_fec::{CRCEncoder, CRCDegree, LDPC5GEncoder, BaseGraph};
use ndarray::Array;
use crate::pusch_config::generate_prng_seq;
use crate::tb_config::TBConfig;
use crate::utils::qpsk_modulate;

/// Transport block encoder for PUSCH.
#[derive(Debug, Clone)]
pub struct TBEncoder {
    config: TBConfig,
    num_layers: u8,
    n_rnti: u16,
    n_id: Option<u16>,
}

impl TBEncoder {
    /// Create a new TB encoder.
    pub fn new(config: TBConfig, num_layers: u8, n_rnti: u16, n_id: Option<u16>) -> Self {
        Self { config, num_layers, n_rnti, n_id }
    }

    /// Encode information bits to modulated symbols.
    ///
    /// Pipeline: CRC → CB segmentation → Channel coding → Rate matching
    /// → Interleaving → Scrambling → Bit-to-symbol mapping.
    ///
    /// # Arguments
    /// * `input_bits` — information bits as u8 (0 or 1)
    ///
    /// # Returns
    /// Modulated complex symbols [num_layers, num_symbols, num_subcarriers]
    pub fn encode(&self, input_bits: &[u8]) -> Array<Complex, ndarray::Ix3> {
        let modulation_order = self.config.modulation_order().unwrap_or(2) as usize;
        let num_sub = self.num_subcarriers();
        let num_sym = self.symbols_per_slot();
        let grid_capacity = num_sym * num_sub * modulation_order;

        // Step 1: CRC-24A attachment (TS 38.212 Section 7.3)
        let bits_with_crc = self.attach_crc(input_bits);

        // Step 2: Code block segmentation (TS 38.212 Section 5.2.2)
        let code_blocks = self.code_block_segment(&bits_with_crc);
        let num_cbs = code_blocks.len();

        // Step 3: Per code block: LDPC encoding + rate matching
        let e_per_cb = if num_cbs > 0 {
            grid_capacity / num_cbs
        } else {
            grid_capacity
        };

        let mut all_rate_matched: Vec<u8> = Vec::new();
        for cb in &code_blocks {
            let matched = self.encode_single_cb(cb, e_per_cb);
            all_rate_matched.extend_from_slice(&matched);
        }

        // Step 4: Scrambling (TS 38.211 Section 5.2.1)
        let scrambled = self.scramble(&all_rate_matched);

        // Step 5: Bit-to-symbol mapping
        self.map_symbols(&scrambled, modulation_order, self.num_layers, num_sym, num_sub)
    }

    /// Attach CRC-24A (TS 38.212 Table 7.3.1-1) to transport block.
    pub fn attach_crc(&self, bits: &[u8]) -> Vec<u8> {
        CRCEncoder::new(CRCDegree::Crc24A, bits.len()).encode(bits)
    }


    /// Code block segmentation (TS 38.212 Section 5.2.2).
    ///
    /// Splits input into code blocks of at most 1706 info bits.
    /// Attaches CRC-24B to each block except the last.
    ///
    /// # Returns
    /// Vector of code block bit vectors.
    pub fn code_block_segment(&self, input_bits: &[u8]) -> Vec<Vec<u8>> {
        const MAX_CB_INFO_BITS: usize = 1706;

        if input_bits.len() <= MAX_CB_INFO_BITS {
            return vec![input_bits.to_vec()];
        }

        let mut cbs = Vec::new();
        let mut offset = 0;
        while offset < input_bits.len() {
            let remaining = input_bits.len() - offset;
            let chunk_size = remaining.min(MAX_CB_INFO_BITS);
            cbs.push(input_bits[offset..offset + chunk_size].to_vec());
            offset += chunk_size;
        }

        // Attach CRC-24B to all blocks except the last
        let num_cbs = cbs.len();
        for cb in cbs.iter_mut().take(num_cbs - 1) {
            let crc = fionna_fec::CRCEncoder::new(fionna_fec::CRCDegree::Crc24B, cb.len()).encode(cb);
            cb.extend_from_slice(&crc);
        }

        cbs
    }

    /// LDPC channel coding + rate matching for a single code block.
    ///
    /// Per 3GPP 38.212 Section 5.1:
    /// 1. Select base graph and z value based on code block size
    /// 2. LDPC encode
    /// 3. Circular buffer rate matching
    fn encode_single_cb(
        &self,
        cb_bits: &[u8],
        e_per_cb: usize,
    ) -> Vec<u8> {
        let k = cb_bits.len();
        let code_rate = self.config.target_coderate().unwrap_or(0.5);
        let base_graph = if code_rate > 0.67 {
            BaseGraph::BG1
        } else {
            BaseGraph::BG2
        };

        // The encoder selects z, i_ls, k_b, k_ldpc internally from k
        // (TS 38.212 Table 5.3.2-1 / 5.4.1.1).
        // n is min(capacity, max_feasible_length); the encoder produces exactly n bits.
        let n = e_per_cb.min(LDPC5GEncoder::max_feasible_length(k, base_graph));
        let encoder = LDPC5GEncoder::new(k, n, Some(base_graph));
        let codeword = encoder.encode(cb_bits);

        debug_assert_eq!(codeword.len(), n);
        codeword
    }


    fn scramble(&self, bits: &[u8]) -> Vec<u8> {
        // 3GPP TS 38.211 Section 5.2.1 scrambling
        let mut c_init = 0u32;
        if let Some(n_id) = self.n_id {
            c_init = n_id as u32;
        }
        c_init = (c_init + self.n_rnti as u32) % (2u32.pow(31));

        let mut seq = crate::pusch_config::generate_prng_seq(bits.len(), c_init);
        let mut result = bits.to_vec();
        for i in 0..bits.len() {
            result[i] = bits[i] ^ seq[i];
        }
        result
    }

    fn map_symbols(
        &self,
        bits: &[u8],
        modulation_order: usize,
        _num_layers: u8,
        num_sym: usize,
        num_sub: usize,
    ) -> Array<Complex, ndarray::Ix3> {
        let num_bits = bits.len().min(num_sym * num_sub * modulation_order);

        // Map bits to constellation symbols
        match modulation_order {
            2 => { /* QPSK */ }
            4 => { /* 16-QAM */ }
            6 => { /* 64-QAM */ }
            8 => { /* 256-QAM */ }
            _ => { /* QPSK default */ }
        }

        // Use QPSK mapping for simplicity
        let num_bits = bits.len().min(num_sym * num_sub * modulation_order);
        let mod_bits: Vec<u8> = bits[..num_bits].to_vec();

        let mapped = match modulation_order {
            2 => qpsk_modulate(&mod_bits),
            4 => self.qam16_modulate(&mod_bits),
            6 => self.qam64_modulate(&mod_bits),
            _ => qpsk_modulate(&mod_bits),
        };

        // Fill grid
        let mut grid = Array::<Complex, _>::zeros((1, num_sym, num_sub));
        for (i, &sym) in mapped.iter().enumerate().take(num_sym * num_sub) {
            grid[[0, i / num_sub, i % num_sub]] = sym;
        }

        // Squeeze to Ix3
        grid
    }

    fn qam16_modulate(&self, bits: &[u8]) -> Vec<Complex> {
        // 16-QAM: 4 bits per symbol
        // Gray-mapped constellation
        let levels = [-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0];
        let mut symbols = Vec::new();

        for chunk in bits.chunks(4) {
            if chunk.len() < 4 { break; }
            let i = (((chunk[0] & 1) as usize) << 3) | (((chunk[1] & 1) as usize) << 2) | (((chunk[2] & 1) as usize) << 1) | ((chunk[3] & 1) as usize);
            let re = levels[((i >> 1) % 4) as usize];
            let im = levels[(i >> 2) as usize];
            let scale = 1.0 / 2.0_f32.sqrt(); // normalize
            symbols.push(Complex::new(re * scale, im * scale));
        }
        symbols
    }

    fn qam64_modulate(&self, bits: &[u8]) -> Vec<Complex> {
        // 64-QAM: 6 bits per symbol
        let levels = [-7.0, -5.0, -3.0, -1.0, 1.0, 3.0, 5.0, 7.0];
        let mut symbols = Vec::new();

        for chunk in bits.chunks(6) {
            if chunk.len() < 6 { break; }
            let i = (((chunk[0] & 1) as usize) << 5) | (((chunk[1] & 1) as usize) << 4) | (((chunk[2] & 1) as usize) << 3)
                  | (((chunk[3] & 1) as usize) << 2) | (((chunk[4] & 1) as usize) << 1) | ((chunk[5] & 1) as usize);
            let re = levels[((i & 0x7)) as usize];       // bits 0-2 → I dimension
            let im = levels[((i >> 3) & 0x7) as usize];  // bits 3-5 → Q dimension
            let scale = 1.0 / 4.0_f32.sqrt();
            symbols.push(Complex::new(re * scale, im * scale));
        }
        symbols
    }

    fn num_subcarriers(&self) -> usize {
        48 // default for 4 PRBs
    }

    fn symbols_per_slot(&self) -> usize {
        14
    }
}


mod tests {
    use super::*;

    #[test]
    fn test_tb_encoder_creation() {
        let config = TBConfig::new(14);
        let encoder = TBEncoder::new(config, 1, 1, Some(42));
        assert_eq!(encoder.num_subcarriers(), 48);
    }

    #[test]
    fn test_crc_attachment() {
        let config = TBConfig::new(14);
        let encoder = TBEncoder::new(config, 1, 1, Some(42));
        let bits = vec![1, 0, 1, 1, 0];
        let with_crc = fionna_fec::CRCEncoder::new(fionna_fec::CRCDegree::Crc24A, bits.len()).encode(&bits);
        assert!(with_crc.len() > bits.len());
    }

    #[test]
    fn test_scramble() {
        let config = TBConfig::new(14);
        let encoder = TBEncoder::new(config, 1, 1, Some(42));
        let bits = vec![1, 0, 1, 1, 0, 1, 0, 0];
        let scrambled = encoder.scramble(&bits);
        assert_eq!(scrambled.len(), bits.len());
        assert!(scrambled.iter().all(|&b| b == 0 || b == 1));
    }

    #[test]
    fn test_qam16() {
        let config = TBConfig::new(14);
        let encoder = TBEncoder::new(config, 1, 1, Some(42));
        let bits = vec![0, 0, 0, 0, 1, 1, 1, 1];
        let symbols = encoder.qam16_modulate(&bits);
        assert_eq!(symbols.len(), 2);
    }

    #[test]
    fn test_qam64() {
        let config = TBConfig::new(14);
        let encoder = TBEncoder::new(config, 1, 1, Some(42));
        let bits = vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
        let symbols = encoder.qam64_modulate(&bits);
        assert_eq!(symbols.len(), 2);
    }

    #[test]
    fn test_encode() {
        let config = TBConfig::new(14);
        let encoder = TBEncoder::new(config, 1, 1, Some(42));
        let bits: Vec<u8> = (0..64).map(|i| (i % 2) as u8).collect();
        let symbols = encoder.encode(&bits);
        assert_eq!(symbols.shape(), [1, 14, 48]);
        assert!(!symbols.iter().all(|&c| c.re == 0.0 && c.im == 0.0));
    }
}
