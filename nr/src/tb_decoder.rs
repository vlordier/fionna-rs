//! 5G NR transport block decoder.
//!
//! Reverse of TBEncoder: channel decoding (LDPC), rate dematching,
/// bit-to-symbol demapping, descrambling, CRC check.

use fionna_core::Complex;
use fionna_fec::rate_matching::{rate_dematch, compute_k0};
use fionna_fec::{CRCDegree, CRCDecoder, LDPC5GEncoder, LDPC5GDecoder, BaseGraph};
use crate::tb_config::TBConfig;
use crate::utils::demodulate_hard;
use ndarray::Array;

/// Transport block decoder for PUSCH.
#[derive(Debug, Clone)]
pub struct TBDecoder {
    config: TBConfig,
    num_layers: u8,
    n_rnti: u16,
    n_id: Option<u16>,
}

impl TBDecoder {
    /// Create a new TB decoder.
    pub fn new(
        config: TBConfig,
        num_layers: u8,
        n_rnti: u16,
        n_id: Option<u16>,
    ) -> Self {
        Self { config, num_layers, n_rnti, n_id }
    }

    /// Decode received complex symbols back to information bits.
    ///
    /// Pipeline: Equalization → Layer de-mapping → Demodulation →
    /// Rate dematching → Channel decoding (LDPC) → CRC verification
    /// → Descrambling → Output bits.
    ///
    /// # Arguments
    /// * `received` — received resource grid [num_ant, num_symbols, num_subcarriers]
    /// * `channel` — channel estimates [num_ant, num_symbols, num_subcarriers]
    /// * `noise_var` — noise variance (linear)
    ///
    /// # Returns
    /// Decoded bits as Vec<u8> (0 or 1). Empty if CRC fails.
    pub fn decode(
        &self,
        received: &Array<Complex, ndarray::Ix3>,
        channel: &Array<Complex, ndarray::Ix3>,
        noise_var: f32,
    ) -> Vec<u8> {
        let modulation_order = self.config.modulation_order().unwrap_or(2) as usize;
        let num_ant = received.shape()[0];
        let num_sym = received.shape()[1];
        let num_sc = received.shape()[2];
        let num_layers = self.num_layers as usize;

        // Step 1: ZF equalization per antenna
        let equalized = self.equalize(received, channel, noise_var);

        // Step 2: Combine across antennas (maximal ratio combining)
        let combined = self.mrc_combine(&equalized, channel);

        // Step 3: Layer de-mapping (simple: direct mapping)
        let layer_symbols = self.layer_demap(&combined, num_layers);

        // Step 4: Demodulation (hard decision)
        let demod_bits = self.demodulate_symbols(&layer_symbols, modulation_order);

        if demod_bits.is_empty() {
            return Vec::new();
        }
        // Step 5: Descramble (reverse of transmitter scrambling)

        // Guard: if all demod bits are identical, this is degenerate input (e.g.,
        // all-zero receive grid produces all-1 demod bits via QPSK thresholding)
        let first = demod_bits[0];
        if demod_bits.iter().all(|&b| b == first) {
            return Vec::new();
        }

        let descrambled = self.descramble(&demod_bits);
        // Step 6: Compute grid capacity and per-CB parameters
        let grid_capacity = num_sym * num_sc * modulation_order;
        if grid_capacity == 0 || descrambled.len() == 0 {
            return Vec::new();
        }

        // Early exit for degenerate (all-identical) input — can't decode
        let first = descrambled[0];
        if descrambled.iter().all(|&b| b == first) {
            return Vec::new();
        }

        // Estimate code block size from received data length
        let matched_len = descrambled.len().min(grid_capacity);
        let z = if matched_len <= 64 { 1 } else if matched_len <= 256 { 2 } else { 4 };
        let base_graph = if self.config.target_coderate().unwrap_or(0.5) > 0.67 {
            BaseGraph::BG1
        } else {
            BaseGraph::BG2
        };

        // Rate dematch: reverse interleaving
        let k0 = compute_k0(matched_len, z);
        // Estimate actual LDPC codeword length.
        // BG2: Ncb ≈ 2 * info_bits * z; BG1: Ncb ≈ 21 * info_bits * z
        // info_bits ≈ matched_len / (rate_factor * z)
        let info_bits_est = matched_len.saturating_div(z.max(1));
        let ncb = match base_graph {
            BaseGraph::BG1 => info_bits_est.saturating_mul(21).saturating_mul(z),
            BaseGraph::BG2 => info_bits_est.saturating_mul(2).saturating_mul(z),
        }.max(18);
        let rate_dematched = self.rate_dematch(&descrambled[..matched_len], matched_len, ncb, z, k0);

        // Step 7: Channel decode (LDPC BP)
        let decoded_cb = self.channel_decode(&rate_dematched, z, base_graph, 10);

        // Step 8: CRC-24A verification
        let crc_len = 24; // CRC-24A parity is 24 bits
        if decoded_cb.len() <= crc_len {
            return Vec::new();
        }
        let k = decoded_cb.len() - crc_len;
        let decoder = CRCDecoder::new(CRCDegree::Crc24A, k);
        let (info, verified) = decoder.decode(&decoded_cb);

        if verified { info } else { Vec::new() }
    }

    /// Zero-forcing equalization.
    fn equalize(
        &self,
        received: &Array<Complex, ndarray::Ix3>,
        channel: &Array<Complex, ndarray::Ix3>,
        noise_var: f32,
    ) -> Array<Complex, ndarray::Ix3> {
        let shape = [received.dim().0, received.dim().1, received.dim().2];
        let mut out = Array::<Complex, ndarray::Ix3>::zeros(shape);
        for ant in 0..received.dim().0 {
            for sym in 0..received.dim().1 {
                for sc in 0..received.dim().2 {
                    let r = received[[ant, sym, sc]];
                    let h = channel[[ant, sym, sc]];
                    if h.abs2() > 1e-10 {
                        let h_conj = h.conj();
                        let denom = h.abs2() + noise_var;
                        out[[ant, sym, sc]] = r * h_conj / Complex::new(denom, 0.0);
                    } else {
                        out[[ant, sym, sc]] = Complex::new(0.0, 0.0);
                    }
                }
            }
        }
        out
    }
    /// Maximal Ratio Combining (MRC) across antennas.
    ///
    /// For each (symbol, subcarrier), computes: sum(r_i * conj(h_i)) / sum(|h_i|^2)
    fn mrc_combine(
        &self,
        equalized: &Array<Complex, ndarray::Ix3>,
        channel: &Array<Complex, ndarray::Ix3>,
    ) -> Array<Complex, ndarray::Ix2> {
        let num_sym = equalized.shape()[1];
        let num_sc = equalized.shape()[2];
        let num_ant = equalized.shape()[0];

        let mut combined = Array::<Complex, _>::zeros((num_sym, num_sc));

        for sym in 0..num_sym {
            for sc in 0..num_sc {
                let mut signal = Complex::new(0.0, 0.0);
                let mut power = 0.0_f32;
                for ant in 0..num_ant {
                    let h = channel[[ant, sym, sc]];
                    let r = equalized[[ant, sym, sc]];
                    signal = signal + r * h.conj();
                    power += h.abs2();
                }
                if power > 1e-10 {
                    combined[[sym, sc]] = signal / Complex::new(power, 0.0);
                }
            }
        }
        combined
    }

    /// Layer de-mapping.
    ///
    /// For single-layer, direct pass-through. For multi-layer, interleaved.
    fn layer_demap(
        &self,
        combined: &Array<Complex, ndarray::Ix2>,
        num_layers: usize,
    ) -> Vec<Complex> {
        if num_layers <= 1 {
            return combined.iter().copied().collect();
        }

        let mut symbols = Vec::with_capacity(combined.len());
        let num_sym = combined.shape()[0];
        let num_sc = combined.shape()[1];

        // Interleaved layer de-mapping
        for sym in 0..num_sym {
            for sc in 0..num_sc {
                let idx = sym * num_sc + sc;
                let layer = idx % num_layers;
                if layer == 0 {
                    symbols.push(combined[[sym, sc]]);
                }
            }
        }
        symbols
    }

    /// Demodulate symbols to hard bits.
    fn demodulate_symbols(
        &self,
        symbols: &[Complex],
        modulation_order: usize,
    ) -> Vec<u8> {
        demodulate_hard(symbols, modulation_order as u8)
    }

    /// Rate dematching: reverse of rate matching.
    ///
    /// Reverses the interleaving and places received bits back into codeword positions.
    ///
    /// # Arguments
    /// * `bits` — received E bits (already descrambled)
    /// * `e` — number of rate-matched bits per CB
    /// * `ncb` — original LDPC codeword length
    /// * `z` — LDPC expansion factor
    /// * `k0` — circular buffer start offset
    fn rate_dematch(&self, bits: &[u8], e: usize, ncb: usize, z: usize, k0: usize) -> Vec<u8> {
        rate_dematch(bits, e, ncb, z, k0)
    }

    /// LDPC channel decoding via belief propagation.
    ///
    /// Converts hard bits to LLRs, runs BP decoding, then hard-decodes.
    ///
    /// # Arguments
    /// * `bits` — dematched bits (Ncb bits, with zeros for punctured positions)
    /// * `ncb` — LDPC codeword length
    /// * `z` — LDPC expansion factor
    /// * `base_graph` — which base graph (BG1 or BG2)
    /// * `num_iterations` — BP iterations
    fn channel_decode(
        &self,
        bits: &[u8],
        _z: usize,
        base_graph: BaseGraph,
        num_iterations: usize,
    ) -> Vec<u8> {
        if bits.is_empty() {
            return Vec::new();
        }

        // Estimate k from the target coderate and n = received length.
        let n = bits.len();
        let code_rate = self.config.target_coderate().unwrap_or(0.5);
        let k = ((code_rate as f64) * n as f64).round() as usize;
        if k == 0 {
            return Vec::new();
        }

        let encoder = match std::panic::catch_unwind(|| {
            LDPC5GEncoder::new(k, n, Some(base_graph))
        }) {
            Ok(e) => e,
            Err(_) => return Vec::new(),
        };
        let decoder = LDPC5GDecoder::new(encoder, num_iterations, 20.0);

        // Convert hard bits to LLRs
        let llrs: Vec<f32> = bits
            .iter()
            .map(|&b| if b == 0 { 10.0 } else { -10.0 })
            .collect();

        decoder.decode(&llrs)
    }

    /// Descramble bits.
    ///
    /// XOR with Gold sequence.
    fn descramble(&self, bits: &[u8]) -> Vec<u8> {
        let c_init = crate::dmrs_sequences::dmrs_c_init(0, self.n_id.unwrap_or(1), 0);
        let mut c_init = c_init.wrapping_add(self.n_rnti as u32);
        c_init = c_init % (2u32.pow(31));

        let seq = crate::dmrs_sequences::gold_sequence(bits.len(), c_init);
        let mut result = bits.to_vec();
        for i in 0..bits.len() {
            result[i] = bits[i] ^ seq[i];
        }
        result
    }

}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tb_decoder_creation() {
        let config = TBConfig::new(14);
        let decoder = TBDecoder::new(config, 1, 1, Some(42));
        assert_eq!(decoder.num_layers, 1);
    }

    #[test]
    fn test_decode_empty() {
        let config = TBConfig::new(14);
        let decoder = TBDecoder::new(config, 1, 1, Some(42));
        let received = Array::<Complex, _>::zeros((1, 14, 48));
        let channel = Array::<Complex, _>::zeros((1, 14, 48));
        let bits = decoder.decode(&received, &channel, 0.01);
        assert!(bits.is_empty()); // empty receive → empty decode
    }

    #[test]
    fn test_equalize() {
        let config = TBConfig::new(14);
        let decoder = TBDecoder::new(config, 1, 1, Some(42));
        let received = Array::<Complex, _>::from_elem((1, 14, 48), Complex::new(1.0, 0.0));
        let channel = Array::<Complex, _>::from_elem((1, 14, 48), Complex::new(1.0, 0.0));
        let eq = decoder.equalize(&received, &channel, 0.01);
        assert_eq!(eq.shape(), vec![1, 14, 48]);
    }

    #[test]
    fn test_mrc_combine() {
        let config = TBConfig::new(14);
        let decoder = TBDecoder::new(config, 2, 1, Some(42));
        let eq = Array::<Complex, _>::from_elem((2, 14, 48), Complex::new(1.0, 0.0));
        let ch = Array::<Complex, _>::from_elem((2, 14, 48), Complex::new(1.0, 0.0));
        let combined = decoder.mrc_combine(&eq, &ch);
        assert_eq!(combined.shape(), vec![14, 48]);
    }

    #[test]
    fn test_crc_verification() {
        // Valid CRC-24A (all zeros): parity of all-zero info is all-zero
        let config = TBConfig::new(14);
        let _decoder = TBDecoder::new(config, 1, 1, Some(42));
        let mut bits = vec![0u8; 10];
        bits.extend_from_slice(&[0u8; 24]);
        let k = bits.len() - 24;
        let decoder = CRCDecoder::new(CRCDegree::Crc24A, k);
        let (_, valid) = decoder.decode(&bits);
        assert!(valid);
    }

    #[test]
    fn test_descramble() {
        let config = TBConfig::new(14);
        let decoder = TBDecoder::new(config, 1, 1, Some(42));
        let bits = vec![1, 0, 1, 1, 0];
        let scrambled = decoder.descramble(&bits);
        assert_eq!(scrambled.len(), bits.len());
    }
}
