//! DMRS configuration for PUSCH — types, positions, CDM groups.
//!
//! Implements 3GPP TS 38.211 Section 6.4.1.1 DMRS configuration.

/// DMRS type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DMRS {
    /// Type 1: 6 subcarriers per PRB per port, 2 CDM groups.
    Type1 = 1,
    /// Type 2: 4 subcarriers per PRB per port, 3 CDM groups.
    Type2 = 2,
}

impl DMRS {
    #[inline]
    #[must_use]
    pub fn value(self) -> u8 {
        self as u8
    }
}

/// DMRS position in slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DMRSPosition {
    Position2 = 2,
    Position3 = 3,
}

/// Number of additional DMRS positions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AdditionalDMRS {
    Zero = 0,
    One = 1,
    Two = 2,
    Three = 3,
}

/// DMRS port set index (for predefined sets).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DMRSPortSet {
    Ports01 = 0,
    Ports0123 = 1,
    Ports012345 = 2,
}

/// DMRS configuration.
#[derive(Debug, Clone)]
pub struct DMRSConfig {
    /// DMRS type (1 or 2).
    pub dmrs_type: DMRS,
    /// Position of first DMRS symbol.
    pub position: DMRSPosition,
    /// Additional DMRS positions.
    pub additional_position: AdditionalDMRS,
    /// DMRS length (single or double symbol).
    pub length: DMRSLength,
    /// Number of CDM groups without data.
    pub num_cdm_groups: CDMGroups,
    /// DMRS port set (empty = auto from num_layers).
    pub port_set: Vec<u8>,
    /// Scrambling identities [n_id_0, n_id_1].
    pub n_id: [u16; 2],
    /// SCID (scrambling ID).
    pub n_scid: u8,
}

/// DMRS length (single or double symbol).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DMRSLength {
    Single = 1,
    Double = 2,
}

/// Number of CDM groups.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CDMGroups {
    One = 1,
    Two = 2,
    Three = 3,
}

impl Default for DMRSConfig {
    fn default() -> Self {
        Self {
            dmrs_type: DMRS::Type1,
            position: DMRSPosition::Position2,
            additional_position: AdditionalDMRS::Zero,
            length: DMRSLength::Single,
            num_cdm_groups: CDMGroups::Two,
            port_set: Vec::new(),
            n_id: [1, 1],
            n_scid: 0,
        }
    }
}

impl DMRSConfig {
    pub fn new(dmrs_type: DMRS) -> Self {
        let mut cfg = Self::default();
        cfg.dmrs_type = dmrs_type;
        cfg
    }

    /// Check configuration validity.
    pub fn check(&self) -> Result<(), String> {
        match self.length {
            DMRSLength::Double => {
                if self.additional_position != AdditionalDMRS::Zero
                    && self.additional_position != AdditionalDMRS::One
                {
                    return Err("additional_position must be 0 or 1 for length=2".into());
                }
            }
            _ => {}
        }
        if self.dmrs_type == DMRS::Type1 && self.num_cdm_groups == CDMGroups::Three {
            return Err("num_cdm_groups=3 is invalid for DMRS Type 1".into());
        }
        Ok(())
    }

    /// Get allowed DMRS ports for this configuration.
    pub fn allowed_ports(&self) -> Vec<u8> {
        if self.port_set.is_empty() {
            return (0..self.max_ports()).collect();
        }
        self.port_set.clone()
    }

    /// Maximum number of DMRS ports.
    pub fn max_ports(&self) -> u8 {
        match (self.length, self.dmrs_type, self.num_cdm_groups) {
            (DMRSLength::Single, DMRS::Type1, CDMGroups::One) => 2,
            (DMRSLength::Single, DMRS::Type1, CDMGroups::Two) => 4,
            (DMRSLength::Single, DMRS::Type2, CDMGroups::One) => 2,
            (DMRSLength::Single, DMRS::Type2, CDMGroups::Two) => 4,
            (DMRSLength::Single, DMRS::Type2, CDMGroups::Three) => 6,
            (DMRSLength::Double, DMRS::Type1, CDMGroups::One) => 4,
            (DMRSLength::Double, DMRS::Type1, CDMGroups::Two) => 8,
            (DMRSLength::Double, DMRS::Type2, CDMGroups::One) => 4,
            (DMRSLength::Double, DMRS::Type2, CDMGroups::Two) => 8,
            (DMRSLength::Double, DMRS::Type2, CDMGroups::Three) => 12,
            (DMRSLength::Single, DMRS::Type1, CDMGroups::Three) => 2,
            (DMRSLength::Double, DMRS::Type1, CDMGroups::Three) => 4,
        }
    }

    /// Frequency density per port (subcarriers per PRB).
    #[inline]
    #[must_use]
    pub fn freq_density(&self) -> u8 {
        match self.dmrs_type {
            DMRS::Type1 => 6,
            DMRS::Type2 => 4,
        }
    }

    /// Delta (frequency shift) for a given port.
    pub fn delta(&self, port: u8) -> u8 {
        match self.dmrs_type {
            DMRS::Type1 => [0, 0, 1, 1, 0, 0, 1, 1][port as usize % 8],
            DMRS::Type2 => [0, 0, 2, 2, 4, 4, 0, 0, 2, 2, 4, 4][port as usize % 12],
        }
    }

    /// Frequency weight vector w_f for a given port.
    pub fn w_f(&self, port: u8, k_prime: u8) -> i8 {
        match self.dmrs_type {
            DMRS::Type1 => {
                let idx = port as usize % 8;
                let w = [1, -1, 1, -1, 1, -1, 1, -1];
                w[idx] * (if k_prime == 0 { 1 } else { 1 })
            }
            DMRS::Type2 => {
                let idx = port as usize % 12;
                let w = [1, -1, 1, -1, 1, -1, 1, -1, 1, -1, 1, -1];
                w[idx] * (if k_prime == 0 { 1 } else { 1 })
            }
        }
    }

    /// Time weight vector w_t for a given port and l_prime.
    pub fn w_t(&self, port: u8, l_prime: u8) -> i8 {
        if self.length == DMRSLength::Single {
            // Single symbol: always 1
            1
        } else {
            // Double symbol
            let idx = port as usize % 12;
            match self.dmrs_type {
                DMRS::Type1 => {
                    if idx < 4 { 1 } else { -1 }
                }
                DMRS::Type2 => {
                    if idx < 6 { 1 } else { -1 }
                }
            }
        }
    }

    /// Beta scaling factor for DMRS EPRE to PUSCH EPRE ratio.
    #[inline]
    #[must_use]
    pub fn beta(&self) -> f32 {
        match self.num_cdm_groups {
            CDMGroups::One => 1.0,
            CDMGroups::Two => 2.0_f32.sqrt(),
            CDMGroups::Three => 3.0_f32.sqrt(),
        }
    }

    /// Get CDM group for a port.
    pub fn cdm_group(&self, port: u8) -> u8 {
        match self.dmrs_type {
            DMRS::Type1 => (port / 2) % 2,
            DMRS::Type2 => (port / 2) % 3,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let cfg = DMRSConfig::default();
        assert_eq!(cfg.dmrs_type, DMRS::Type1);
        assert!(cfg.check().is_ok());
    }

    #[test]
    fn test_dmrs_type1_freq_density() {
        let cfg = DMRSConfig::new(DMRS::Type1);
        assert_eq!(cfg.freq_density(), 6);
    }

    #[test]
    fn test_dmrs_type2_freq_density() {
        let cfg = DMRSConfig::new(DMRS::Type2);
        assert_eq!(cfg.freq_density(), 4);
    }

    #[test]
    fn test_max_ports() {
        assert_eq!(DMRSConfig::new(DMRS::Type1).max_ports(), 4);
        let mut cfg = DMRSConfig::new(DMRS::Type2);
        cfg.length = DMRSLength::Double;
        cfg.num_cdm_groups = CDMGroups::Three;
        assert_eq!(cfg.max_ports(), 12);
    }

    #[test]
    fn test_delta() {
        let cfg = DMRSConfig::new(DMRS::Type1);
        assert_eq!(cfg.delta(0), 0);
        assert_eq!(cfg.delta(1), 0);
        assert_eq!(cfg.delta(2), 1);
        let cfg2 = DMRSConfig::new(DMRS::Type2);
        assert_eq!(cfg2.delta(0), 0);
        assert_eq!(cfg2.delta(2), 2);
        assert_eq!(cfg2.delta(4), 4);
    }

    #[test]
    fn test_beta() {
        let cfg = DMRSConfig::new(DMRS::Type1);
        assert!((cfg.beta() - 2.0_f32.sqrt()).abs() < 1e-6);
        let mut cfg = DMRSConfig::new(DMRS::Type1);
        cfg.num_cdm_groups = CDMGroups::One;
        assert!((cfg.beta() - 1.0).abs() < 1e-6);
        let mut cfg2 = DMRSConfig::new(DMRS::Type2);
        cfg2.num_cdm_groups = CDMGroups::Three;
        assert!((cfg2.beta() - 3.0_f32.sqrt()).abs() < 1e-6);
    }

    #[test]
    fn test_double_length_restriction() {
        let mut cfg = DMRSConfig::default();
        cfg.length = DMRSLength::Double;
        cfg.additional_position = AdditionalDMRS::Two;
        assert!(cfg.check().is_err());
    }
}
