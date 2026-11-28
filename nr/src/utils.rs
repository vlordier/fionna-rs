//! NR PHY utility functions: QAM modulation, bit operations.
//!
//! Implements bit-to-symbol mapping for QPSK, 16-QAM, 64-QAM, 256-QAM
//! as defined in 3GPP TS 38.211.

use fionna_core::Complex;

/// QPSK modulation.
///
/// # Arguments
/// * `bits` — bit array (pairs of bits → one symbol)
///
/// # Returns
/// Complex symbols array
pub fn qpsk_modulate(bits: &[u8]) -> Vec<Complex> {
    let symbols: Vec<Complex> = bits
        .chunks(2)
        .filter_map(|chunk| {
            if chunk.len() < 2 { return None; }
            let b0 = (chunk[0] & 1) as f32;
            let b1 = (chunk[1] & 1) as f32;
            // Gray mapping: b=0 → +1/sqrt(2), b=1 → -1/sqrt(2)
            let re = (1.0 - 2.0 * b0) / 2.0_f32.sqrt();
            let im = (1.0 - 2.0 * b1) / 2.0_f32.sqrt();
            Some(Complex::new(re, im))
        })
        .collect();
    symbols
}

/// 16-QAM modulation (Gray-mapped).
///
/// # Arguments
/// * `bits` — bit array (4 bits per symbol)
///
/// # Returns
/// Complex symbols array
pub fn qam16_modulate(bits: &[u8]) -> Vec<Complex> {
    let symbols: Vec<Complex> = bits
        .chunks(4)
        .filter_map(|chunk| {
            if chunk.len() < 4 { return None; }
            let i0 = (chunk[0] & 1) as f32;
            let i1 = (chunk[1] & 1) as f32;
            let q0 = (chunk[2] & 1) as f32;
            let q1 = (chunk[3] & 1) as f32;

            // Gray mapping for 16-QAM
            // I branch: bits 0,1 → -3, -1, +1, +3
            let i_level = -3.0 + 2.0 * (i0 + 2.0 * i1);
            // Q branch: bits 2,3 → -3, -1, +1, +3
            let q_level = -3.0 + 2.0 * (q0 + 2.0 * q1);

            // Normalize so average power = 1
            let scale = 1.0 / 10.0_f32.sqrt(); // sqrt(sum of squared levels / 16)
            Some(Complex::new(i_level * scale, q_level * scale))
        })
        .collect();
    symbols
}

/// 64-QAM modulation (Gray-mapped).
///
/// # Arguments
/// * `bits` — bit array (6 bits per symbol)
///
/// # Returns
/// Complex symbols array
pub fn qam64_modulate(bits: &[u8]) -> Vec<Complex> {
    let symbols: Vec<Complex> = bits
        .chunks(6)
        .filter_map(|chunk| {
            if chunk.len() < 6 { return None; }
            let i0 = (chunk[0] & 1) as f32;
            let i1 = (chunk[1] & 1) as f32;
            let i2 = (chunk[2] & 1) as f32;
            let q0 = (chunk[3] & 1) as f32;
            let q1 = (chunk[4] & 1) as f32;
            let q2 = (chunk[5] & 1) as f32;

            // Gray mapping for 64-QAM
            let i_level = -3.0 + 2.0 * (i0 + 2.0 * i1 + 4.0 * i2);
            let q_level = -3.0 + 2.0 * (q0 + 2.0 * q1 + 4.0 * q2);

            // Normalize
            let scale = 1.0 / 28.0_f32.sqrt();
            Some(Complex::new(i_level * scale, q_level * scale))
        })
        .collect();
    symbols
}

/// 256-QAM modulation (Gray-mapped).
///
/// # Arguments
/// * `bits` — bit array (8 bits per symbol)
///
/// # Returns
/// Complex symbols array
pub fn qam256_modulate(bits: &[u8]) -> Vec<Complex> {
    let symbols: Vec<Complex> = bits
        .chunks(8)
        .filter_map(|chunk| {
            if chunk.len() < 8 { return None; }
            let i0 = (chunk[0] & 1) as f32;
            let i1 = (chunk[1] & 1) as f32;
            let i2 = (chunk[2] & 1) as f32;
            let i3 = (chunk[3] & 1) as f32;
            let q0 = (chunk[4] & 1) as f32;
            let q1 = (chunk[5] & 1) as f32;
            let q2 = (chunk[6] & 1) as f32;
            let q3 = (chunk[7] & 1) as f32;

            let i_level = -3.0 + 2.0 * (i0 + 2.0 * i1 + 4.0 * i2 + 8.0 * i3);
            let q_level = -3.0 + 2.0 * (q0 + 2.0 * q1 + 4.0 * q2 + 8.0 * q3);

            let scale = 1.0 / 85.0_f32.sqrt();
            Some(Complex::new(i_level * scale, q_level * scale))
        })
        .collect();
    symbols
}

/// Bit-to-symbol mapping based on modulation order.
///
/// # Arguments
/// * `bits` — bit array
/// * `mod_order` — modulation order (2=QPSK, 4=16QAM, 6=64QAM, 8=256QAM)
///
/// # Returns
/// Complex symbols
pub fn modulate(bits: &[u8], mod_order: u8) -> Vec<Complex> {
    match mod_order {
        2 => qpsk_modulate(bits),
        4 => qam16_modulate(bits),
        6 => qam64_modulate(bits),
        8 => qam256_modulate(bits),
        _ => qpsk_modulate(bits),
    }
}

/// Symbol-to-bit demapping (hard decision).
///
/// # Arguments
/// * `symbols` — complex symbols
/// * `mod_order` — modulation order
///
/// # Returns
/// Bit array
pub fn demodulate_hard(symbols: &[Complex], mod_order: u8) -> Vec<u8> {
    let bits_per_symbol = mod_order as usize;
    let mut bits = Vec::with_capacity(symbols.len() * bits_per_symbol);

    for &sym in symbols {
        match mod_order {
            2 => {
                // QPSK: hard decision on I and Q
                bits.push(if sym.re >= 0.0 { 1 } else { 0 });
                bits.push(if sym.im >= 0.0 { 1 } else { 0 });
            }
            4 => {
                // 16-QAM: 4 bits
                bits.push(if sym.re >= -1.0 / 2.0_f32.sqrt() { 1 } else { 0 });
                bits.push(if sym.re >= 0.0 { 1 } else { 0 });
                bits.push(if sym.im >= -1.0 / 2.0_f32.sqrt() { 1 } else { 0 });
                bits.push(if sym.im >= 0.0 { 1 } else { 0 });
            }
            6 => {
                // 64-QAM: 6 bits (simplified)
                bits.push(if sym.re >= -1.5 / 4.0_f32.sqrt() { 1 } else { 0 });
                bits.push(if sym.re >= -0.5 / 4.0_f32.sqrt() { 1 } else { 0 });
                bits.push(if sym.re >= 0.5 / 4.0_f32.sqrt() { 1 } else { 0 });
                bits.push(if sym.im >= -1.5 / 4.0_f32.sqrt() { 1 } else { 0 });
                bits.push(if sym.im >= -0.5 / 4.0_f32.sqrt() { 1 } else { 0 });
                bits.push(if sym.im >= 0.5 / 4.0_f32.sqrt() { 1 } else { 0 });
            }
            _ => {
                // Fallback: QPSK
                bits.push(if sym.re >= 0.0 { 1 } else { 0 });
                bits.push(if sym.im >= 0.0 { 1 } else { 0 });
            }
        }
    }
    bits
}

/// Convert bits to log-likelihood ratios (LLRs).
///
/// # Arguments
/// * `symbols` — received complex symbols
/// * `channel_gain` — channel gain magnitude
/// * `noise_var` — noise variance
/// * `mod_order` — modulation order
///
/// # Returns
/// LLR values for each bit
pub fn symbols_to_llrs(symbols: &[Complex], channel_gain: f32, noise_var: f32, mod_order: u8) -> Vec<f32> {
    let bits_per_symbol = mod_order as usize;
    let mut llrs = Vec::new();
    let ln2 = 1.0 / 0.69314718056; // 1/ln(2)

    for &sym in symbols {
        let received_re = sym.re;
        let received_im = sym.im;

        for bit_pos in 0..bits_per_symbol {
            let mut llr_sum = 0.0_f32;

            // Simplified LLR calculation
            let var = noise_var + 1e-10;
            if bit_pos < bits_per_symbol / 2 {
                // Real part bit
                let dist_0 = if bit_pos % 2 == 0 {
                    (received_re - channel_gain * 3.0 / 2.0_f32.sqrt()).powi(2)
                } else {
                    (received_re - channel_gain * 1.0 / 2.0_f32.sqrt()).powi(2)
                };
                let dist_1 = if bit_pos % 2 == 0 {
                    (received_re - channel_gain * (-3.0) / 2.0_f32.sqrt()).powi(2)
                } else {
                    (received_re - channel_gain * (-1.0) / 2.0_f32.sqrt()).powi(2)
                };
                llr_sum = (dist_0 - dist_1) / (2.0 * var * channel_gain) * ln2;
            } else {
                // Imaginary part bit
                let dist_0 = if bit_pos % 2 == 0 {
                    (received_im - channel_gain * 3.0 / 2.0_f32.sqrt()).powi(2)
                } else {
                    (received_im - channel_gain * 1.0 / 2.0_f32.sqrt()).powi(2)
                };
                let dist_1 = if bit_pos % 2 == 0 {
                    (received_im - channel_gain * (-3.0) / 2.0_f32.sqrt()).powi(2)
                } else {
                    (received_im - channel_gain * (-1.0) / 2.0_f32.sqrt()).powi(2)
                };
                llr_sum = (dist_0 - dist_1) / (2.0 * var * channel_gain) * ln2;
            }

            llrs.push(llr_sum);
        }
    }
    llrs
}

/// Calculate the number of bits that can be transmitted in the given
/// resource grid configuration.
///
/// # Arguments
/// * `num_subcarriers` — total subcarriers
/// * `num_symbols` — total OFDM symbols
/// * `num_dmrs_symbols` — OFDM symbols used for DMRS
/// * `mod_order` — modulation order (2, 4, 6, 8)
/// * `num_layers` — number of MIMO layers
/// * `dmrs_type` — DMRS type (1=Type1, 2=Type2)
/// * `num_cdm_groups` — number of CDM groups
pub fn calculate_num_coded_bits(
    num_subcarriers: usize,
    num_symbols: usize,
    num_dmrs_symbols: usize,
    mod_order: u8,
    num_layers: u8,
    dmrs_type: u8,
    num_cdm_groups: u8,
) -> usize {
    let data_symbols = num_symbols - num_dmrs_symbols;
    let dmrs_re_per_sym = match dmrs_type {
        1 => (num_subcarriers / 12) * 6 - (num_subcarriers / 12) * 6 * (num_cdm_groups as usize / 2),
        2 => (num_subcarriers / 12) * 4 - (num_subcarriers / 12) * 4 * (num_cdm_groups as usize / 2),
        _ => 0,
    };
    let data_re = num_subcarriers * data_symbols;
    let overhead_re = dmrs_re_per_sym * num_dmrs_symbols;
    let usable_re = data_re.saturating_sub(overhead_re);

    usable_re * (mod_order as usize) * (num_layers as usize)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_qpsk_modulate() {
        let bits = vec![0, 0, 1, 1]; // 2 symbols
        let symbols = qpsk_modulate(&bits);
        assert_eq!(symbols.len(), 2);
        assert!(symbols.iter().all(|c| c.abs() < 1.0));
    }

    #[test]
    fn test_qam16_modulate() {
        let bits = vec![0, 0, 0, 0, 1, 1, 1, 1]; // 2 symbols
        let symbols = qam16_modulate(&bits);
        assert_eq!(symbols.len(), 2);
    }

    #[test]
    fn test_qam64_modulate() {
        let bits = vec![0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]; // 2 symbols
        let symbols = qam64_modulate(&bits);
        assert_eq!(symbols.len(), 2);
    }

    #[test]
    fn test_qam256_modulate() {
        let bits = vec![0; 16]; // 2 symbols (8 bits each)
        let symbols = qam256_modulate(&bits);
        assert_eq!(symbols.len(), 2);
    }

    #[test]
    fn test_demodulate_hard() {
        let symbols = vec![Complex::new(0.5, 0.5), Complex::new(-0.5, -0.5)];
        let bits = demodulate_hard(&symbols, 2);
        assert_eq!(bits.len(), 4); // 2 symbols * 2 bits
    }

    #[test]
    fn test_modulate_dispatch() {
        let bits = vec![0, 1, 1, 0];
        let s = modulate(&bits, 2);
        assert_eq!(s.len(), 2);
        let s = modulate(&bits, 4);
        assert_eq!(s.len(), 1);
    }

    #[test]
    fn test_symbols_to_llrs() {
        let symbols = vec![Complex::new(0.5, 0.3)];
        let llrs = symbols_to_llrs(&symbols, 1.0, 0.1, 2);
        assert_eq!(llrs.len(), 2);
    }

    #[test]
    fn test_calculate_num_coded_bits() {
        let bits = calculate_num_coded_bits(48, 14, 2, 4, 1, 1, 2);
        assert!(bits > 0);
    }
}
