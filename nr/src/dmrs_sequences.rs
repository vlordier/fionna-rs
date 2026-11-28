//! DM-RS sequence generation for DMRS (3GPP TS 38.211 Section 6.4.1.1).
//!
//! Gold sequence generation (Section 5.2.1) and c_init computation.

use fionna_core::Complex;
/// Generate DMRS sequence for a specific port and symbol.
///
/// # Arguments
/// * `l_symbol` — OFDM symbol index within slot
/// * `n_scid` — Scrambling ID (0 or 1)
/// * `n_id` — Cell/scrambling ID
/// * `num_subcarriers` — Number of subcarriers in the allocation
/// * `dmrs_type` — DMRS Type 1 or Type 2
/// * `config` — DMRS configuration
///
/// # Returns
/// Complex sequence of length `num_subcarriers` for the given port.
pub fn dmrs_sequence(
    l_symbol: usize,
    n_scid: u8,
    n_id: u16,
    num_subcarriers: usize,
    dmrs_type: crate::pusch_dmrs_config::DMRS,
    config: &crate::pusch_dmrs_config::DMRSConfig,
) -> Vec<Complex> {
    // Generate c_init for this symbol
    let c_init = dmrs_c_init(l_symbol, n_id, n_scid);

    // Generate Gold sequence
    let len = num_subcarriers * 2;
    let gold_seq = gold_sequence(len, c_init);

    // Convert to complex with alternating real/imag parts
    let mut seq = Vec::with_capacity(num_subcarriers);
    for i in 0..num_subcarriers {
        let re = 1.0_f32 - 2.0 * gold_seq[i * 2] as f32;
        let im = 1.0_f32 - 2.0 * gold_seq[i * 2 + 1] as f32;
        // BPSK-like: normalize to unit magnitude
        let mag = (re * re + im * im).sqrt();
        if mag > 1e-10 {
            seq.push(Complex::new(re / mag, im / mag));
        } else {
            seq.push(Complex::new(1.0, 0.0));
        }
    }

    seq
}

/// Compute c_init for DMRS (TS 38.211 Section 6.4.1.1.1.1).
///
/// c_init = 2^17 * (num_symbols_per_slot * slot_number + l + 1) * (2 * n_id + 1)
///          + 2 * n_id + n_scid   (mod 2^31)
///
/// Note: slot_number is currently hardcoded to 0; l is the OFDM symbol index
/// within the slot.
pub fn dmrs_c_init(l_symbol: usize, n_id: u16, n_scid: u8) -> u32 {
    let slot_number = 0; // Default slot number
    let symbols_per_slot = 14;
    (2u32.pow(17)
        * ((symbols_per_slot as u32 * (slot_number as u32) + (l_symbol as u32)) + 1)
        * (2 * (n_id as u32) + 1)
        + 2 * (n_id as u32)
        + (n_scid as u32))
        % (2u32.pow(31))
}

/// Generate a Gold sequence of given length with given c_init.
///
/// TS 38.211 Section 5.2.1.
pub fn gold_sequence(length: usize, c_init: u32) -> Vec<u8> {
    let n_seq = 31u32;
    let n_c = 1600u32;

    let total = length + n_c as usize;
    let mut x1 = vec![0u8; total + n_seq as usize];
    let mut x2 = vec![0u8; total + n_seq as usize];

    x1[0] = 1;
    for i in 0..n_seq as usize {
        x2[i] = ((c_init >> i) & 1) as u8;
    }

    for idx in 0..total {
        x1[idx + n_seq as usize] = x1[idx + 3] ^ x1[idx];
        x2[idx + n_seq as usize] = x2[idx + 3] ^ x2[idx + 2] ^ x2[idx + 1] ^ x2[idx];
    }

    let mut seq = Vec::with_capacity(length);
    for idx in 0..length {
        seq.push(x1[idx + n_c as usize] ^ x2[idx + n_c as usize]);
    }
    seq
}

/// Generate the full DMRS resource grid for all ports and symbols.
///
/// # Arguments
/// * `config` — PUSCH configuration
///
/// # Returns
/// Array of shape [num_antenna_ports, num_symbols, num_subcarriers]
pub fn generate_dmrs_grid_full(config: &crate::pusch_config::PUSCHConfig) -> Vec<Vec<Vec<Complex>>> {
    let num_ports = config.num_antenna_ports as usize;
    let num_sym = config.symbols_per_slot();
    let num_sub = config.num_subcarriers();
    let dmrs_indices = config.dmrs_symbol_indices();

    let mut grid = vec![vec![vec![Complex::new(0.0, 0.0); num_sub]; num_sym]; num_ports];

    for port in 0..num_ports {
        for &sym in &dmrs_indices {
            let c_init = config.carrier.dmrs_c_init(sym, Some(config.dmrs.n_id[0]), config.dmrs.n_scid);
            let seq = gold_sequence(num_sub * 2, c_init);

            let dmrs_type = config.dmrs.dmrs_type;
            let mut applied = vec![false; num_sub];

            match dmrs_type {
                crate::pusch_dmrs_config::DMRS::Type1 => {
                    // Type 1: 6 subcarriers per PRB
                    for prb in 0..config.num_resource_blocks() {
                        for offset in 0..6 {
                            let sc = offset + 12 * prb;
                            if sc < num_sub && !applied[sc] {
                                applied[sc] = true;
                                let re = 1.0 - 2.0 * seq[sc * 2] as f32;
                                let im = 1.0 - 2.0 * seq[sc * 2 + 1] as f32;
                                let mag = (re * re + im * im).sqrt();
                                if mag > 1e-10 {
                                    grid[port][sym][sc] = Complex::new(re / mag, im / mag);
                                }
                            }
                        }
                    }
                }
                crate::pusch_dmrs_config::DMRS::Type2 => {
                    // Type 2: 4 subcarriers per PRB
                    for prb in 0..config.num_resource_blocks() {
                        for offset in 0..4 {
                            let sc = offset + 12 * prb;
                            if sc < num_sub && !applied[sc] {
                                applied[sc] = true;
                                let re = 1.0 - 2.0 * seq[sc * 2] as f32;
                                let im = 1.0 - 2.0 * seq[sc * 2 + 1] as f32;
                                let mag = (re * re + im * im).sqrt();
                                if mag > 1e-10 {
                                    grid[port][sym][sc] = Complex::new(re / mag, im / mag);
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    grid
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gold_sequence() {
        let seq = gold_sequence(100, 12345);
        assert_eq!(seq.len(), 100);
        assert!(seq.iter().all(|&b| b == 0 || b == 1));
    }

    #[test]
    fn test_gold_sequence_reproducible() {
        let seq1 = gold_sequence(100, 42);
        let seq2 = gold_sequence(100, 42);
        assert_eq!(seq1, seq2);
    }

    #[test]
    fn test_gold_sequence_different_init() {
        let seq1 = gold_sequence(100, 42);
        let seq2 = gold_sequence(100, 43);
        assert_ne!(seq1, seq2);
    }

    #[test]
    fn test_dmrs_c_init() {
        let c1 = dmrs_c_init(0, 1, 0);
        let c2 = dmrs_c_init(0, 2, 0);
        assert_ne!(c1, c2);
        assert!(c1 < 2u32.pow(31));
    }
}
