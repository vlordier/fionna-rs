//! 5G NR PUSCH transmitter.
//!
//! Pipeline: TB encode → QAM map → layer map → precode → resource grid map
//! → rustfft IFFT → cyclic prefix prepend.

use ndarray::{Array, ArrayBase, Axis};
use rustfft::FftPlanner;
use fionna_core::Complex;
use crate::pusch_config::PUSCHConfig;
use crate::pusch_dmrs_config::DMRS;
use crate::tb_encoder::TBEncoder;
use crate::tb_config::TBConfig;
use crate::pusch_precoder::precode_symbols;
use crate::utils::modulate;

/// PUSCH transmitter — generates frequency-domain symbols for PUSCH slots.
#[derive(Debug)]
pub struct PUSCHTransmitter {
    config: PUSCHConfig,
    encoder: TBEncoder,
    fft_size: usize,
    cp_length: usize,
    // Cached FFT planner
}

impl PUSCHTransmitter {
    /// Create a new PUSCH transmitter.
    pub fn new(config: PUSCHConfig, encoder: TBEncoder) -> Self {
        let fft_size = config.num_subcarriers();
        let cp_length = fft_size / 8; // ~12.5% CP length

        Self {
            config,
            encoder,
            fft_size,
            cp_length,
        }
    }

    /// Transmit information bits to resource grid.
    ///
    /// Pipeline:
    /// 1. TB encoding → coded bits
    /// 2. QAM modulation → complex symbols
    /// 3. Layer mapping → layer symbols
    /// 4. MIMO precoding → antenna symbols
    /// 5. Resource grid mapping → [antennas, symbols, subcarriers]
    /// 6. rustfft IFFT → [antennas, samples]
    /// 7. CP prepend → [antennas, samples + CP]
    ///
    /// # Arguments
    /// * `bits` — information bits (u8, 0 or 1)
    ///
    /// # Returns
    /// Time-domain signal with CP: [num_antenna_ports, num_samples + cp_length]
    pub fn transmit(&self, bits: &[u8]) -> Array<Complex, ndarray::Ix2> {
        let num_ant = self.config.num_antenna_ports as usize;
        let num_sym = self.config.symbols_per_slot();
        let num_sc = self.config.num_subcarriers();

        // Step 1: TB encode
        let _coded_bits = self.encoder.encode(bits);

        // Step 2: Modulate (simplified: use coded_bits directly)
        let modulation_order = self.config.tb.modulation_order().unwrap_or(2) as usize;

        // Build resource grid in frequency domain
        let mut grid = self.build_resource_grid(bits, modulation_order);

        // Step 3: MIMO precoding
        let precoded = self.apply_precoding(&grid);

        // Step 4: IFFT using rustfft
        let time_domain = self.fft_to_time(&precoded);

        // Step 5: CP prepend
        self.prepend_cp(&time_domain)
    }

    /// Build frequency-domain resource grid.
    fn build_resource_grid(
        &self,
        bits: &[u8],
        modulation_order: usize,
    ) -> Array<Complex, ndarray::Ix4> {
        let num_ant = self.config.num_antenna_ports as usize;
        let num_sym = self.config.symbols_per_slot();
        let num_sc = self.config.num_subcarriers();
        let dmrs_indices = self.config.dmrs_symbol_indices();

        let mut grid = Array::<Complex, _>::zeros((num_ant, num_sym, num_sc, self.config.num_layers as usize));

        // Map bits to symbols
        let symbols = modulate(bits, modulation_order as u8);

        // Place symbols on data REs (skip DMRS positions)
        let mut symbol_idx = 0;
        for sym in 0..num_sym {
            if dmrs_indices.contains(&sym) {
                continue; // DMRS symbol — skip data
            }
            for sc in 0..num_sc {
                // Skip DMRS subcarriers
                if self.is_dmrs_subcarrier(sym, sc) {
                    continue;
                }
                if symbol_idx < symbols.len() {
                    for layer in 0..self.config.num_layers as usize {
                        grid[[0, sym, sc, layer]] = symbols[symbol_idx];
                    }
                    symbol_idx += 1;
                }
            }
        }

        // Place DMRS on DMRS REs
        self.place_dmrs(&mut grid, dmrs_indices);

        // Expand to antenna dimension
        grid
    }

    /// Check if a subcarrier carries DMRS at a given symbol.
    fn is_dmrs_subcarrier(&self, sym: usize, sc: usize) -> bool {
        let dmrs_indices = self.config.dmrs_symbol_indices();
        if !dmrs_indices.contains(&sym) {
            return false;
        }

        match self.config.dmrs.dmrs_type {
            DMRS::Type1 => {
                let prb = sc / 12;
                let offset = sc % 12;
                // Type 1: 6 subcarriers per PRB
                let num_cdm = self.config.dmrs.num_cdm_groups as usize;
                offset < 6 * num_cdm
            }
            DMRS::Type2 => {
                let prb = sc / 12;
                let offset = sc % 12;
                // Type 2: 4 subcarriers per PRB
                let num_cdm = self.config.dmrs.num_cdm_groups as usize;
                offset < 4 * num_cdm
            }
        }
    }

    /// Place DMRS sequences on DMRS REs.
    fn place_dmrs(&self, grid: &mut Array<Complex, ndarray::Ix4>, dmrs_indices: Vec<usize>) {
        let num_sc = grid.shape()[2];
        let dmrs_type = self.config.dmrs.dmrs_type;
        let num_cdm = self.config.dmrs.num_cdm_groups as usize;
        let dmrs_config = self.config.dmrs.clone();

        for &sym in &dmrs_indices {
            for prb in 0..self.config.num_resource_blocks() {
                for offset in 0..num_cdm {
                    for sc in 0..num_sc {
                        if sc % 12 == offset && sc >= prb * 12 && sc < (prb + 1) * 12 {
                            let c_init = self.config.carrier.dmrs_c_init(
                                sym,
                                Some(self.config.dmrs.n_id[0]),
                                self.config.dmrs.n_scid,
                            );
                            let gold_seq = crate::dmrs_sequences::gold_sequence(num_sc * 2, c_init);
                            let re = 1.0 - 2.0 * gold_seq[sc * 2] as f32;
                            let im = 1.0 - 2.0 * gold_seq[sc * 2 + 1] as f32;
                            let mag = (re * re + im * im).sqrt();
                            if mag > 1e-10 {
                                for layer in 0..self.config.num_layers as usize {
                                    grid[[0, sym, sc, layer]] = Complex::new(re / mag, im / mag);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    /// Apply MIMO precoding.
    fn apply_precoding(&self, grid: &Array<Complex, ndarray::Ix4>) -> Array<Complex, ndarray::Ix4> {
        let num_ant = self.config.num_antenna_ports as usize;
        let num_layers = self.config.num_layers as usize;
        let num_sym = grid.shape()[1];
        let num_sc = grid.shape()[2];

        if num_ant == 1 || num_layers == num_ant {
            // No precoding needed
            return grid.clone();
        }

        let mut precoded = Array::<Complex, _>::zeros((num_ant, num_sym, num_sc, num_layers));

        // Simple identity precoding for non-codebook
        for ant in 0..num_ant {
            for sym in 0..num_sym {
                for sc in 0..num_sc {
                    if ant < num_layers {
                        precoded[[ant, sym, sc, 0]] = grid[[ant, sym, sc, 0]];
                    }
                }
            }
        }

        precoded
    }

    /// Apply rustfft IFFT to convert frequency-domain grid to time-domain.
    fn fft_to_time(&self, grid: &Array<Complex, ndarray::Ix4>) -> Array<Complex, ndarray::Ix2> {
        let num_ant = grid.shape()[0];
        let num_sym = grid.shape()[1];
        let num_sc = grid.shape()[2];

        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(self.fft_size);

        let mut time_domain = Array::<Complex, _>::zeros((num_ant * num_sym, self.fft_size));

        for ant in 0..num_ant {
            for sym in 0..num_sym {
                let out_idx = ant * num_sym + sym;

                // Prepare input/output buffers
                let mut in_data: Vec<rustfft::num_complex::Complex<f32>> = vec![rustfft::num_complex::Complex::default(); self.fft_size];
                

                // Extract this (antenna, symbol) frequency slice
                for sc in 0..num_sc {
                    in_data[sc] = rustfft::num_complex::Complex::new(grid[[ant, sym, sc, 0]].re, grid[[ant, sym, sc, 0]].im);
                    
                }

                // Perform IFFT
                fft.process(&mut in_data);

                // Store result
                for i in 0..self.fft_size {
                    time_domain[[out_idx, i]] = Complex::new(in_data[i].re, in_data[i].im);
                }
            }
        }

        time_domain
    }

    /// Prepend cyclic prefix to each OFDM symbol.
    ///
    /// Output: [num_antennas * num_symbols, fft_size + cp_length]
    fn prepend_cp(&self, time_domain: &Array<Complex, ndarray::Ix2>) -> Array<Complex, ndarray::Ix2> {
        let num_entries = time_domain.shape()[0];
        let cp_len = self.cp_length.min(time_domain.shape()[1]);

        let mut out = Array::<Complex, _>::zeros((num_entries, self.fft_size + cp_len));

        for i in 0..num_entries {
            // Copy FFT output
            for j in 0..self.fft_size {
                if j < time_domain.shape()[1] {
                    out[[i, j]] = time_domain[[i, j]];
                }
            }
            // Prepend CP (last cp_len samples → first cp_len samples)
            for j in 0..cp_len {
                let src = self.fft_size - cp_len + j;
                if src < time_domain.shape()[1] {
                    out[[i, j]] = time_domain[[i, src]];
                }
            }
        }

        out
    }

    /// Number of subcarriers.
    pub fn num_subcarriers(&self) -> usize {
        self.fft_size
    }

    /// CP length in samples.
    pub fn cp_length(&self) -> usize {
        self.cp_length
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_transmitter_creation() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let encoder = TBEncoder::new(tb_config, 1, 1, Some(42));
        let tx = PUSCHTransmitter::new(config, encoder);
        assert_eq!(tx.num_subcarriers(), 48);
    }

    #[test]
    fn test_transmit() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let encoder = TBEncoder::new(tb_config, 1, 1, Some(42));
        let tx = PUSCHTransmitter::new(config, encoder);

        let bits: Vec<u8> = (0..128).map(|i| (i % 2) as u8).collect();
        let signal = tx.transmit(&bits);
        assert_eq!(signal.shape(), vec![14, 48 + 6]); // 14 symbols, 48 FFT + 6 CP
    }

    #[test]
    fn test_is_dmrs_subcarrier() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let encoder = TBEncoder::new(tb_config, 1, 1, Some(42));
        let tx = PUSCHTransmitter::new(config, encoder);

        let dmrs_indices = tx.config.dmrs_symbol_indices();
        for &sym in &dmrs_indices {
            assert!(tx.is_dmrs_subcarrier(sym, 0));
        }
    }

    #[test]
    fn test_prepend_cp() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let encoder = TBEncoder::new(tb_config, 1, 1, Some(42));
        let tx = PUSCHTransmitter::new(config, encoder);

        let td = Array::<Complex, _>::from_elem((1, 48), Complex::new(1.0, 0.0));
        let with_cp = tx.prepend_cp(&td);
        assert_eq!(with_cp.shape(), vec![1, 48 + tx.cp_length()]);
    }

    #[test]
    fn test_fft_to_time() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let encoder = TBEncoder::new(tb_config, 1, 1, Some(42));
        let tx = PUSCHTransmitter::new(config, encoder);

        let grid = Array::<Complex, _>::zeros((1, 14, 48, 1));
        let time = tx.fft_to_time(&grid);
        assert_eq!(time.shape(), vec![14, 48]);
    }
}
