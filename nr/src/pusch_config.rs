//! PUSCH configuration — binds carrier, TB, and DMRS configs.

use ndarray::Array;
use crate::carrier_config::{CarrierConfig, CPType};
use crate::tb_config::{TBConfig, ChannelType};
use crate::pusch_dmrs_config::*;

/// PUSCH configuration — 3GPP TS 38.211/38.214.
#[derive(Debug, Clone)]
pub struct PUSCHConfig {
    /// Carrier configuration (numerology, bandwidth).
    pub carrier: CarrierConfig,
    /// Transport block configuration (MCS, coderate).
    pub tb: TBConfig,
    /// DMRS configuration.
    pub dmrs: DMRSConfig,
    /// Number of transmission layers (1-4).
    pub num_layers: u8,
    /// Number of antenna ports (1, 2, 4).
    pub num_antenna_ports: u8,
    /// Mapping type: "A" (slot start) or "B" (flexible).
    pub mapping_type: MappingType,
    /// Symbol allocation [start_symbol, num_symbols].
    pub symbol_allocation: [usize; 2],
    /// RNTI (0-65535).
    pub n_rnti: u16,
    /// Precoding: "codebook" or "non-codebook".
    pub precoding: PrecodingType,
    /// TPMI (transmit precoding matrix indicator).
    pub tpmi: u8,
}

/// Mapping type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MappingType {
    A, // starts at symbol 0
    B, // flexible start
}

/// Precoding type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrecodingType {
    Codebook,
    NonCodebook,
}

impl Default for PUSCHConfig {
    fn default() -> Self {
        Self {
            carrier: CarrierConfig::default(),
            tb: TBConfig::default(),
            dmrs: DMRSConfig::default(),
            num_layers: 1,
            num_antenna_ports: 1,
            mapping_type: MappingType::A,
            symbol_allocation: [0, 14],
            n_rnti: 1,
            precoding: PrecodingType::NonCodebook,
            tpmi: 0,
        }
    }
}

impl PUSCHConfig {
    /// Create a default PUSCH config.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a PUSCH config with the given numerology and PRB count.
    pub fn with_bandwidth(numerology: u8, prb_count: usize) -> Self {
        let mut cfg = Self::default();
        cfg.carrier.numerology = numerology;
        cfg.carrier.bandwidth_prb = prb_count;
        cfg
    }

    /// Number of resource blocks.
    pub fn num_resource_blocks(&self) -> usize {
        self.carrier.bandwidth_prb
    }

    /// Number of subcarriers (PRBs * 12).
    #[inline]
    #[must_use]
    pub fn num_subcarriers(&self) -> usize {
        self.num_resource_blocks() * 12
    }

    /// Number of OFDM symbols per slot.
    #[inline]
    #[must_use]
    pub fn symbols_per_slot(&self) -> usize {
        self.carrier.symbols_per_slot()
    }

    /// Length of symbol allocation (l_d).
    #[inline]
    #[must_use]
    pub fn l_d(&self) -> usize {
        self.symbol_allocation[1]
    }

    /// Reference OFDM symbol index for DMRS.
    #[inline]
    #[must_use]
    pub fn l_ref(&self) -> usize {
        match self.mapping_type {
            MappingType::A => 0,
            MappingType::B => self.symbol_allocation[0],
        }
    }

    /// Position of first DMRS symbol.
    #[inline]
    #[must_use]
    pub fn l_0(&self) -> usize {
        match self.mapping_type {
            MappingType::A => self.dmrs.position as usize,
            MappingType::B => self.symbol_allocation[0],
        }
    }

    /// DMRS symbol indices within a slot.
    ///
    /// Returns a sorted list of OFDM symbol indices carrying DMRS.
    pub fn dmrs_symbol_indices(&self) -> Vec<usize> {
        let mut indices = Vec::new();
        let l_ref = self.l_ref();
        let l_0 = self.l_0();
        let l_prime: Vec<usize> = match self.dmrs.length {
            DMRSLength::Single => vec![0],
            DMRSLength::Double => vec![0, 1],
        };
        // Build l_bar from length and additional_position
        let l_bar = self.l_bar();
        for &lb in &l_bar {
            for &lp in &l_prime {
                indices.push(l_ref + lb + lp);
            }
        }
        indices.sort();
        indices.dedup();
        indices
    }

    /// Build the l_bar list.
    fn l_bar(&self) -> Vec<usize> {
        let l_0 = self.l_0();
        let l_d = self.l_d();
        let ind = if l_d < 4 { 0 } else { l_d - 3 };
        let n_add = self.dmrs.additional_position as usize;

        if self.mapping_type == MappingType::A {
            match self.dmrs.length {
                DMRSLength::Single => {
                    // Simplified: return [l_0] plus additional
                    let mut v = vec![l_0];
                    for _ in 0..n_add { v.push(l_0 + 7); }
                    v
                }
                DMRSLength::Double => {
                    let mut v = vec![l_0];
                    if n_add > 0 { v.push(l_0 + 8); }
                    v
                }
            }
        } else {
            // mapping_type B
            let mut v = vec![l_0];
            if n_add > 0 { v.push(l_0 + 4); }
            v
        }
    }

    /// Number of resource elements per PRB available for data.
    pub fn num_res_per_prb(&self) -> usize {
        let num_dmrs = self.dmrs_symbol_indices().len();
        let num_data = self.l_d() - num_dmrs;
        let num_res_dmrs = match self.dmrs.dmrs_type {
            DMRS::Type1 => 12 - 6 * (self.dmrs.num_cdm_groups as u8),
            DMRS::Type2 => 12 - 4 * (self.dmrs.num_cdm_groups as u8),
        };
        let num_res_data: usize = 12;
        num_data * num_res_data + num_dmrs * (num_res_dmrs as usize)
    }

    /// Number of coded bits that fit in one PUSCH slot.
    pub fn num_coded_bits(&self) -> usize {
        let n_re_per_prb = self.num_res_per_prb();
        let n_re = n_re_per_prb * self.num_resource_blocks();
        let mod_order = self.tb.modulation_order().unwrap_or(2) as usize;
        n_re * mod_order * self.num_layers as usize
    }

    /// Generate DMRS resource grid for each port.
    ///
    /// Shape: [num_ports, num_subcarriers, num_symbols_per_slot].
    pub fn dmrs_grid(&self) -> Array<f32, ndarray::Ix3> {
        let dmrs_indices = self.dmrs_symbol_indices();
        let num_sub = self.num_subcarriers();
        let num_sym = self.symbols_per_slot();
        let mut grid = Array::<f32, _>::zeros((1, num_sub, num_sym));

        for &sym in &dmrs_indices {
            let c_init = self.carrier.dmrs_c_init(sym, Some(self.dmrs.n_id[0]), self.dmrs.n_scid);
            let seq = generate_prng_seq(num_sub * 2, c_init as u32);
            for j in 0..num_sub {
                let re = 1.0_f32 - 2.0 * seq[j * 2] as f32;
                let im = 1.0_f32 - 2.0 * seq[j * 2 + 1] as f32;
                grid[(0, j, sym)] = (re * re + im * im).sqrt();
            }
        }
        grid
    }

    /// Validate the configuration.
    pub fn check(&self) -> Result<(), String> {
        self.dmrs.check()?;
        if self.num_layers < 1 || self.num_layers > 4 {
            return Err(String::from("num_layers must be 1-4"));
        }
        if !matches!(self.num_antenna_ports, 1 | 2 | 4) {
            return Err(String::from("num_antenna_ports must be 1, 2, or 4"));
        }
        if self.num_layers > self.num_antenna_ports {
            return Err(String::from("num_layers must <= num_antenna_ports"));
        }
        if self.symbol_allocation[0] + self.symbol_allocation[1] > self.symbols_per_slot() {
            return Err(String::from("symbol_allocation exceeds slot length"));
        }
        Ok(())
    }
}

/// Generate length-31 Gold sequence for DMRS.
///
/// TS 38.211 Section 5.2.1 (used in Section 6.4.1.1.1.1 for DMRS).
pub fn generate_prng_seq(length: usize, c_init: u32) -> Vec<u8> {
    let n_seq = 31u32;
    let n_c = 1600u32;

    let mut x1 = vec![0u8; (length + n_c as usize + n_seq as usize).max(1)];
    let mut x2 = vec![0u8; (length + n_c as usize + n_seq as usize).max(1)];

    // Init x1: x1[0] = 1 (always)
    x1[0] = 1;

    // Init x2: bit representation of c_init (LSB first, 31 bits)
    for i in 0..n_seq as usize {
        x2[i] = ((c_init >> i) & 1) as u8;
    }

    let total = length + n_c as usize;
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let cfg = PUSCHConfig::new();
        assert_eq!(cfg.num_resource_blocks(), 4);
        assert_eq!(cfg.num_subcarriers(), 48);
        assert_eq!(cfg.symbols_per_slot(), 14);
        assert!(cfg.check().is_ok());
    }

    #[test]
    fn test_with_bandwidth() {
        let cfg = PUSCHConfig::with_bandwidth(1, 50);
        assert_eq!(cfg.carrier.numerology, 1);
        assert_eq!(cfg.carrier.bandwidth_prb, 50);
        assert_eq!(cfg.num_subcarriers(), 600);
    }

    #[test]
    fn test_dmrs_symbol_indices() {
        let cfg = PUSCHConfig::new();
        let indices = cfg.dmrs_symbol_indices();
        assert!(!indices.is_empty());
        assert!(*indices.first().unwrap() < 14);
    }

    #[test]
    fn test_l_ref() {
        let cfg = PUSCHConfig::new();
        assert_eq!(cfg.l_ref(), 0); // mapping type A
    }

    #[test]
    fn test_dmrs_c_init() {
        let cfg = PUSCHConfig::new();
        let c_init = cfg.carrier.dmrs_c_init(0, None, 0);
        assert!(c_init < 2u32.pow(31));
    }

    #[test]
    fn test_generate_prng_seq() {
        let seq = generate_prng_seq(100, 12345);
        assert_eq!(seq.len(), 100);
        assert!(seq.iter().all(|&b| b == 0 || b == 1));
    }

    #[test]
    fn test_invalid_layers() {
        let mut cfg = PUSCHConfig::new();
        cfg.num_layers = 5;
        assert!(cfg.check().is_err());
    }

    #[test]
    fn test_num_coded_bits() {
        let cfg = PUSCHConfig::new();
        let bits = cfg.num_coded_bits();
        assert!(bits > 0);
    }
}
