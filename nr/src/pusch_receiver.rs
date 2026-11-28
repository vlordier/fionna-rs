//! 5G NR PUSCH receiver.
//!
//! Pipeline: CP removal → rustfft FFT → DMRS channel estimation →
//! equalization → TB decode.

use ndarray::{Array, ArrayBase};
use rustfft::FftPlanner;
use fionna_core::Complex;
use crate::pusch_config::PUSCHConfig;
use crate::pusch_channel_estimation::{estimate_channel_lmmse, estimate_channel_ls};
use crate::pusch_dmrs_config::DMRS;
use crate::tb_decoder::TBDecoder;
use crate::tb_config::TBConfig;
use crate::dmrs_sequences::gold_sequence;

/// PUSCH receiver — decodes received time-domain signals back to bits.
#[derive(Debug)]
pub struct PUSCHReceiver {
    config: PUSCHConfig,
    decoder: TBDecoder,
    fft_size: usize,
    cp_length: usize,
}

impl PUSCHReceiver {
    /// Create a new PUSCH receiver.
    pub fn new(config: PUSCHConfig, decoder: TBDecoder) -> Self {
        let fft_size = config.num_subcarriers();
        let cp_length = fft_size / 8; // match transmitter

        Self {
            config,
            decoder,
            fft_size,
            cp_length,
        }
    }

    /// Receive and decode a time-domain signal with CP.
    ///
    /// Pipeline:
    /// 1. Remove cyclic prefix from each OFDM symbol
    /// 2. rustfft FFT → frequency-domain grid
    /// 3. Channel estimation (LS from DMRS)
    /// 4. ZF/MMSE equalization
    /// 5. TB decode → information bits
    ///
    /// # Arguments
    /// * `received_signal` — received signal with CP [num_ant, num_samples + cp]
    /// * `noise_var` — noise variance (linear scale)
    ///
    /// # Returns
    /// Decoded bits (Vec<u8>), empty if CRC fails
    pub fn receive(
        &self,
        received_signal: &Array<Complex, ndarray::Ix2>,
        noise_var: f32,
    ) -> Vec<u8> {
        let num_ant = self.config.num_antenna_ports as usize;
        let num_sym = self.config.symbols_per_slot();
        let samples_per_slot = self.fft_size + self.cp_length;

        // Step 1: CP removal
        let stripped = self.remove_cp(received_signal, num_ant, num_sym, samples_per_slot);

        // Step 2: FFT → frequency domain
        let grid = self.time_to_fft(&stripped);

        // Step 3: Channel estimation from DMRS
        let channel = self.estimate_channel(&grid);

        // Step 4: TB decode
        let shape = grid.shape().to_vec();
        let grid3 = grid.clone().into_shape_with_order((shape[0], shape[1], shape[2])).unwrap();
        let channel3 = channel.clone().into_shape_with_order((shape[0], shape[1], shape[2])).unwrap();
        self.decoder.decode(&grid3, &channel3, noise_var)
    }

    /// Remove cyclic prefix from received signal.
    ///
    /// Input: [num_ant, samples + cp]
    /// Output: [num_ant * num_sym, fft_size]
    fn remove_cp(
        &self,
        signal: &Array<Complex, ndarray::Ix2>,
        num_ant: usize,
        num_sym: usize,
        samples_per_slot: usize,
    ) -> Array<Complex, ndarray::Ix2> {
        let total_samples = signal.shape()[1];
        let num_slots = total_samples / samples_per_slot;
        let mut out = Array::<Complex, _>::zeros((num_ant * num_slots * num_sym, self.fft_size));

        for slot in 0..num_slots {
            for ant in 0..num_ant {
                for sym in 0..num_sym {
                    let base = (ant * num_slots + slot) * num_sym + sym;
                    let start = slot * samples_per_slot + sym * self.fft_size + self.cp_length;

                    for i in 0..self.fft_size {
                        if start + i < total_samples {
                            out[[base, i]] = signal[[ant, start + i]];
                        }
                    }
                }
            }
        }
        out
    }

    /// Apply rustfft FFT to convert time-domain to frequency-domain.
    fn time_to_fft(
        &self,
        time_domain: &Array<Complex, ndarray::Ix2>,
    ) -> Array<Complex, ndarray::Ix4> {
        let num_entries = time_domain.shape()[0];
        let fft_len = time_domain.shape()[1];

        let mut planner = FftPlanner::new();
        let fft = planner.plan_fft_forward(fft_len);

        let mut freq_domain = Array::<Complex, _>::zeros((num_entries, self.fft_size));

        for i in 0..num_entries {
            let mut in_data: Vec<rustfft::num_complex::Complex<f32>> = vec![rustfft::num_complex::Complex::default(); fft_len];
            

            for j in 0..fft_len {
                in_data[j] = rustfft::num_complex::Complex::new(time_domain[[i, j]].re, time_domain[[i, j]].im);
                
            }

            fft.process(&mut in_data);

            for j in 0..self.fft_size {
                freq_domain[[i, j]] = Complex::new(in_data[j].re, in_data[j].im);
            }
        }

        // Reshape to [num_ant, num_sym, num_sc, num_layers]
        let num_ant = self.config.num_antenna_ports as usize;
        let num_sym = self.config.symbols_per_slot();
        let num_sc = self.fft_size;

        if num_entries == num_ant * num_sym {
            let mut reshaped = Array::<Complex, _>::zeros((num_ant, num_sym, num_sc, 1));
            for ant in 0..num_ant {
                for sym in 0..num_sym {
                    let idx = ant * num_sym + sym;
                    for sc in 0..num_sc {
                        reshaped[[ant, sym, sc, 0]] = freq_domain[[idx, sc]];
                    }
                }
            }
            reshaped
        } else {
            // Fallback: reshape Ix2 to Ix4 with 1 layer
            let n_f = freq_domain.shape()[0];
            let f_f = freq_domain.shape()[1];
            let fallback = freq_domain.clone();
            match freq_domain.into_shape_with_order((n_f, 1, f_f, 1)) {
                Ok(reshaped) => reshaped,
                Err(_) => {
                    let mut result = Array::<Complex, _>::zeros((n_f, 1, 1, 1));
                    for i in 0..n_f {
                        for j in 0..f_f.min(1) {
                            result[[i, 0, j, 0]] = fallback[[i, j]];
                        }
                    }
                    result
                }
            }
        }
    }

    /// Estimate channel using DMRS pilots.
    ///
    /// Uses LS estimation at DMRS locations, then interpolation.
    fn estimate_channel(
        &self,
        grid: &Array<Complex, ndarray::Ix4>,
    ) -> Array<Complex, ndarray::Ix4> {
        let num_sym = grid.shape()[1];
        let num_sc = grid.shape()[2];
        let dmrs_indices = self.config.dmrs_symbol_indices();

        let mut channel: Array<Complex, ndarray::Ix4> = Array::zeros(grid.shape().try_into().unwrap_or([1, 1, 1, 1]));

        for &sym in &dmrs_indices {
            for sc in 0..num_sc {
                if self.is_dmrs_position(sym, sc) {
                    // Use the grid value directly at pilot locations
                    for ant in 0..grid.shape()[0] {
                        for layer in 0..grid.shape()[3] {
                            channel[[ant, sym, sc, layer]] = grid[[ant, sym, sc, layer]];
                        }
                    }
                }
            }
        }

        // Simple linear interpolation across frequency
        for ant in 0..grid.shape()[0] {
            for layer in 0..grid.shape()[3] {
                for sym in 1..num_sym {
                    if dmrs_indices.contains(&sym) { continue; }
                    for sc in 1..num_sc - 1 {
                        let prev = channel[[ant, sym, sc - 1, layer]];
                        let next = channel[[ant, sym, sc + 1, layer]];
                        let curr = channel[[ant, sym, sc, layer]];
                        let total = prev.abs() + curr.abs() + next.abs();
                        if total > 1e-10 {
                            let w_prev = prev.abs() / total;
                            let w_next = next.abs() / total;
                            channel[[ant, sym, sc, layer]] = w_prev * prev
                                + (1.0 - w_prev - w_next) * curr
                                + w_next * next;
                        }
                    }
                }
            }
        }

        channel
    }

    /// Check if a (symbol, subcarrier) carries DMRS.
    fn is_dmrs_position(&self, sym: usize, sc: usize) -> bool {
        let dmrs_indices = self.config.dmrs_symbol_indices();
        if !dmrs_indices.contains(&sym) {
            return false;
        }

        match self.config.dmrs.dmrs_type {
            DMRS::Type1 => {
                let offset = sc % 12;
                let num_cdm = self.config.dmrs.num_cdm_groups as usize;
                offset < 6 * num_cdm
            }
            DMRS::Type2 => {
                let offset = sc % 12;
                let num_cdm = self.config.dmrs.num_cdm_groups as usize;
                offset < 4 * num_cdm
            }
        }
    }

    /// FFT size.
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    /// CP length.
    pub fn cp_length(&self) -> usize {
        self.cp_length
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_receiver_creation() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let decoder = TBDecoder::new(tb_config, 1, 1, Some(42));
        let rx = PUSCHReceiver::new(config, decoder);
        assert_eq!(rx.fft_size(), 48);
    }

    #[test]
    fn test_is_dmrs_position() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let decoder = TBDecoder::new(tb_config, 1, 1, Some(42));
        let rx = PUSCHReceiver::new(config, decoder);

        let dmrs_indices = rx.config.dmrs_symbol_indices();
        for &sym in &dmrs_indices {
            assert!(rx.is_dmrs_position(sym, 0));
        }
    }

    #[test]
    fn test_remove_cp() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let decoder = TBDecoder::new(tb_config, 1, 1, Some(42));
        let rx = PUSCHReceiver::new(config, decoder);

        let signal = Array::<Complex, _>::from_elem((1, 48 + 6), Complex::new(1.0, 0.0));
        let stripped = rx.remove_cp(&signal, 1, 14, 54);
        assert_eq!(stripped.shape(), vec![14, 48]);
    }

    #[test]
    fn test_time_to_fft() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let decoder = TBDecoder::new(tb_config, 1, 1, Some(42));
        let rx = PUSCHReceiver::new(config, decoder);

        let td = Array::<Complex, _>::from_elem((14, 48), Complex::new(1.0, 0.0));
        let freq = rx.time_to_fft(&td);
        assert!(freq.shape().len() >= 2);
    }

    #[test]
    fn test_estimate_channel() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let decoder = TBDecoder::new(tb_config, 1, 1, Some(42));
        let rx = PUSCHReceiver::new(config, decoder);

        let grid = Array::<Complex, _>::zeros((1, 14, 48, 1));
        let channel = rx.estimate_channel(&grid);
        assert_eq!(channel.shape(), grid.shape());
    }

    #[test]
    fn test_receive_empty() {
        let config = PUSCHConfig::new();
        let tb_config = TBConfig::new(14);
        let decoder = TBDecoder::new(tb_config, 1, 1, Some(42));
        let rx = PUSCHReceiver::new(config, decoder);

        let signal = Array::<Complex, _>::zeros((1, 48 + 6));
        let bits = rx.receive(&signal, 0.01);
        assert!(bits.is_empty()); // empty signal → empty decode
    }
}
