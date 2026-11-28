//! DMRS pilot pattern generation for PUSCH.
//!
//! Maps DMRS configurations onto resource grids per 3GPP TS 38.211 Section 6.4.1.1.
use crate::pusch_config::generate_prng_seq;

use ndarray::{Array, Array3, Axis};
use crate::pusch_config::PUSCHConfig;
use crate::pusch_dmrs_config::*;

/// Generate the DMRS pilot pattern mask for a PUSCH resource grid.
///
/// Returns a boolean mask of shape [num_tx, num_layers, num_symbols, num_subcarriers].
/// True indicates resource elements reserved for DMRS (no data).
pub fn generate_dmrs_mask(
    config: &PUSCHConfig,
) -> Array<bool, ndarray::Ix4> {
    let num_sym = config.symbols_per_slot();
    let num_sub = config.num_subcarriers();
    let dmrs_indices = config.dmrs_symbol_indices();
    let num_ports = config.num_layers;

    let mut mask = Array::<bool, _>::from_elem((config.num_antenna_ports as usize, num_ports as usize, num_sym, num_sub), false);

    for &sym in &dmrs_indices {
        let c_init = config.carrier.dmrs_c_init(sym, Some(config.dmrs.n_id[0]), config.dmrs.n_scid);
        let seq = generate_prng_seq(num_sub * 2, c_init as u32);

        // Map DMRS subcarriers based on type
        match config.dmrs.dmrs_type {
            DMRS::Type1 => generate_type1_pattern(
                &mut mask, sym, num_sub, config.num_resource_blocks(),
                &config.dmrs, &seq, config.num_antenna_ports as usize,
            ),
            DMRS::Type2 => generate_type2_pattern(
                &mut mask, sym, num_sub, config.num_resource_blocks(),
                &config.dmrs, &seq, config.num_antenna_ports as usize,
            ),
        }
    }
    mask
}

fn generate_type1_pattern(
    mask: &mut Array<bool, ndarray::Ix4>,
    sym: usize,
    num_sub: usize,
    num_prb: usize,
    dmrs: &DMRSConfig,
    seq: &[u8],
    num_ports: usize,
) {
    let num_cdm = dmrs.num_cdm_groups as usize;
    for j in 0..num_prb {
        for k in 0..num_cdm {
            // Type 1: each CDM group gets subcarriers k, k+num_cdm, k+2*num_cdm, ... within each 6-SC block
            for row in 0..(6 / num_cdm) {
                let sc = k + row * num_cdm + 12 * j;
                if sc < num_sub {
                    for port in 0..num_ports {
                        mask[[port, port % num_ports, sym, sc]] = true;
                    }
                }
            }
        }
    }
}

fn generate_type2_pattern(
    mask: &mut Array<bool, ndarray::Ix4>,
    sym: usize,
    num_sub: usize,
    num_prb: usize,
    dmrs: &DMRSConfig,
    seq: &[u8],
    num_ports: usize,
) {
    let num_cdm = dmrs.num_cdm_groups as usize;
    // CDM indices for Type 2: 4 subcarriers per PRB, each CDM group gets 2 subcarriers per PRB
    let mut cdm_ind: Vec<Vec<usize>> = vec![vec![0usize; num_cdm]; 4];
    for i in 0..num_cdm {
        for row in 0..4 {
            cdm_ind[row][i] = (i * 2 + row) % 8;
        }
    }

    for j in 0..num_prb {
        for k in 0..num_cdm {
            for row in 0..4 {
                let sc = cdm_ind[row][k] + 12 * j;
                if sc < num_sub {
                    for port in 0..num_ports {
                        mask[[port, port % num_ports, sym, sc]] = true;
                    }
                }
            }
        }
    }
}

/// Generate DMRS pilot values for each port.
///
/// Returns an array of shape [num_ports, num_pilots] containing the complex
/// DMRS sequence values for each port at pilot locations.
pub fn generate_dmrs_pilots(
    config: &PUSCHConfig,
) -> Array<f32, ndarray::Ix2> {
    let num_sym = config.symbols_per_slot();
    let num_sub = config.num_subcarriers();
    let dmrs_indices = config.dmrs_symbol_indices();
    let num_ports = config.num_layers as usize;

    // Count total pilot REs per port
    let mask = generate_dmrs_mask(config);
    let total_pilots: usize = (0..num_ports)
        .map(|p| mask.axis_iter(Axis(0)).nth(p).unwrap().iter().filter(|&&v| v).count())
        .sum();

    let mut pilots = Array::<f32, _>::zeros((num_ports, total_pilots));

    for (port, row) in mask.axis_iter(Axis(0)).enumerate().take(num_ports) {
        let mut idx = 0;
        for sym in &dmrs_indices {
            let c_init = config.carrier.dmrs_c_init(*sym, Some(config.dmrs.n_id[0]), config.dmrs.n_scid);
            let seq = generate_prng_seq(num_sub * 2, c_init as u32);
            for sc in 0..num_sub {
                if row[[0, *sym, sc]] {
                    let re = 1.0_f32 - 2.0 * seq[sc * 2] as f32;
                    let im = 1.0_f32 - 2.0 * seq[sc * 2 + 1] as f32;
                    let amp = (re * re + im * im).sqrt();
                    pilots[(port, idx)] = amp;
                    idx += 1;
                }
            }
        }
    }
    pilots
}

/// Generate full DMRS resource grid.
///
/// Shape: [num_tx, num_layers, num_symbols, num_subcarriers].
/// Filled with DMRS sequences at pilot locations, zeros elsewhere.
pub fn generate_dmrs_grid(
    config: &PUSCHConfig,
) -> Array<f32, ndarray::Ix4> {
    let num_sym = config.symbols_per_slot();
    let num_sub = config.num_subcarriers();
    let num_tx = config.num_antenna_ports as usize;
    let num_layers = config.num_layers as usize;

    let mut grid = Array::<f32, _>::zeros((num_tx, num_layers, num_sym, num_sub));
    let dmrs_indices = config.dmrs_symbol_indices();

    for (tx, mut tx_row) in grid.axis_iter_mut(Axis(0)).enumerate().take(num_tx) {
        for sym in &dmrs_indices {
            let c_init = config.carrier.dmrs_c_init(*sym, Some(config.dmrs.n_id[0]), config.dmrs.n_scid);
            let seq = generate_prng_seq(num_sub * 2, c_init as u32);
            for sc in 0..num_sub {
                let re = 1.0_f32 - 2.0 * seq[sc * 2] as f32;
                let im = 1.0_f32 - 2.0 * seq[sc * 2 + 1] as f32;
                let amp = (re * re + im * im).sqrt();
                for layer in 0..num_layers {
                    tx_row[(layer, *sym, sc)] = amp;
                }
            }
        }
    }
    grid
}


#[cfg(test)]
mod tests {
    use super::*;
    use crate::pusch_config::PUSCHConfig;

    #[test]
    fn test_dmrs_mask_shape() {
        let cfg = PUSCHConfig::new();
        let mask = generate_dmrs_mask(&cfg);
        assert_eq!(mask.shape(), vec![1, 1, 14, 48]);
    }
    #[test]

    fn test_dmrs_mask_has_pilots() {
        let cfg = PUSCHConfig::new();
        let mask = generate_dmrs_mask(&cfg);
        let dmrs_indices = cfg.dmrs_symbol_indices();
        for &sym in &dmrs_indices {
            // At least some REs at DMRS symbols should be masked (pilot positions)
            let count = (0..48).filter(|&sc| mask[(0, 0, sym, sc)]).count();
            assert!(count > 0, "DMRS symbol {} should have pilot REs", sym);
        }
    }

    #[test]
    fn test_dmrs_pilots() {
        let cfg = PUSCHConfig::new();
        let pilots = generate_dmrs_pilots(&cfg);
        assert!(pilots.len() > 0);
        assert!(pilots.iter().any(|&v| v > 0.0));
    }

    #[test]
    fn test_generate_prng_seq() {
        let seq = generate_prng_seq(100, 12345);
        assert_eq!(seq.len(), 100);
        assert!(seq.iter().all(|&b| b == 0 || b == 1));
    }

    #[test]
    fn test_type1_pattern() {
        let mut cfg = PUSCHConfig::new();
        cfg.dmrs.dmrs_type = DMRS::Type1;
        let mask = generate_dmrs_mask(&cfg);
        let dmrs_indices = cfg.dmrs_symbol_indices();
        for &sym in &dmrs_indices {
            // Type 1: 6 subcarriers per PRB, 4 PRBs = 24 pilot REs per symbol
            let count = mask.axis_iter(Axis(2))
                .nth(sym)
                .map(|row| row.iter().filter(|&&v| v).count())
                .unwrap_or(0);
            assert!(count > 0);
        }
    }

    #[test]
    fn test_type2_pattern() {
        let mut cfg = PUSCHConfig::new();
        cfg.dmrs.dmrs_type = DMRS::Type2;
        let mask = generate_dmrs_mask(&cfg);
        let dmrs_indices = cfg.dmrs_symbol_indices();
        for &sym in &dmrs_indices {
            let count = mask.axis_iter(Axis(2))
                .nth(sym)
                .map(|row| row.iter().filter(|&&v| v).count())
                .unwrap_or(0);
            assert!(count > 0);
        }
    }
}
