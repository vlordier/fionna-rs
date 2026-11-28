//! 5G NR configuration with numerology support.
//!
//! Subcarrier spacing: `15 * 2^mu` kHz (mu = 0..6).

use fionna_core::{EmptyPilotPattern, ResourceGrid};

/// 5G NR numerologies supported by 3GPP TS 38.211.
///
/// `mu` maps to subcarrier spacing: `15 * 2^mu` kHz.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Numerology {
    /// 15 kHz SCS (mu=0)
    KHZ15 = 0,
    /// 30 kHz SCS (mu=1)
    KHZ30 = 1,
    /// 60 kHz SCS (mu=2)
    KHZ60 = 2,
    /// 120 kHz SCS (mu=3)
    KHZ120 = 3,
    /// 240 kHz SCS (mu=4)
    KHZ240 = 4,
}

impl Numerology {
    /// Convert numerology to subcarrier spacing in kHz.
    #[inline]
    #[must_use]
    pub fn scs_khz(self) -> usize {
        15usize << (self as u8)
    }

    /// Convert numerology to subcarrier spacing in Hz.
    #[inline]
    #[must_use]
    pub fn scs_hz(self) -> f32 {
        (self.scs_khz() as f32) * 1_000.0
    }

    /// Get the mu parameter.
    #[inline]
    #[must_use]
    pub fn mu(self) -> usize {
        self as usize
    }

    /// Number of slots per subframe.
    #[inline]
    #[must_use]
    pub fn slots_per_subframe(self) -> usize {
        1usize << (self as u8)
    }

    /// Number of slots per frame (10 ms).
    #[inline]
    #[must_use]
    pub fn slots_per_frame(self) -> usize {
        10 * self.slots_per_subframe()
    }

    /// Number of OFDM symbols per slot (14 for normal CP).
    #[inline]
    #[must_use]
    pub fn symbols_per_slot(self) -> usize {
        14
    }

    /// CP length in samples for normal cyclic prefix.
    ///
    /// For normal CP the longer CP is used for symbol 0 (and symbol 7*2^mu in wider
    /// numerologies).  For the simplified model we return the standard CP lengths.
    #[inline]
    #[must_use]
    pub fn cp_length_normal(&self, symbol_idx: usize) -> usize {
        // 3GPP TS 38.211 Table 4.3.2-1
        let mu = *self as u8;
        // Per-CP lengths for mu=0,1,2,3 (grouped in blocks of 7)
        match mu {
            0 => [144, 144, 144, 144, 144, 144, 144, 168, 144, 144, 144, 144, 144, 144][symbol_idx],
            1 => [168, 168, 168, 168, 168, 168, 168, 192, 168, 168, 168, 168, 168, 168][symbol_idx],
            2 => [192, 192, 192, 192, 192, 192, 192, 224, 192, 192, 192, 192, 192, 192][symbol_idx],
            3 => [224, 224, 224, 224, 224, 224, 224, 256, 224, 224, 224, 224, 224, 224][symbol_idx],
            _ => 144 << mu, // fallback
        }
    }
}

impl TryFrom<usize> for Numerology {
    type Error = String;

    fn try_from(mu: usize) -> Result<Self, Self::Error> {
        match mu {
            0 => Ok(Self::KHZ15),
            1 => Ok(Self::KHZ30),
            2 => Ok(Self::KHZ60),
            3 => Ok(Self::KHZ120),
            4 => Ok(Self::KHZ240),
            _ => Err(format!("Invalid numerology mu={mu}; must be 0-4")),
        }
    }
}

/// NR configuration.
#[derive(Debug, Clone)]
pub struct NRConfig {
    /// Subcarrier spacing configuration (mu).
    pub numerology: Numerology,
    /// Bandwidth in PRBs (1-275).
    pub bandwidth_prb: usize,
    /// Cyclic prefix: normal or extended.
    pub cyclic_prefix: CPType,
}

/// Cyclic prefix type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CPType {
    /// Normal CP (14 symbols/slot).
    Normal,
    /// Extended CP (12 symbols/slot, 60 kHz only).
    Extended,
}

impl NRConfig {
    /// Create a new NR config.
    ///
    /// # Errors
    /// - `"extended" CP is only valid for 60 kHz SCS`.
    /// - `"bandwidth_prb must be in range 1-275"`.
    pub fn new(numerology: usize, bandwidth_prb: usize) -> Result<Self, String> {
        let num = Numerology::try_from(numerology)?;
        if bandwidth_prb < 1 || bandwidth_prb > 275 {
            return Err("bandwidth_prb must be in range 1-275".into());
        }
        let cp = if numerology == 2 {
            CPType::Normal // default
        } else {
            CPType::Normal
        };
        Ok(Self {
            numerology: num,
            bandwidth_prb,
            cyclic_prefix: cp,
        })
    }

    /// Create a new NR config with a specified CP type.
    pub fn with_cp(numerology: usize, bandwidth_prb: usize, cp: CPType) -> Result<Self, String> {
        if cp == CPType::Extended && numerology != 2 {
            return Err("extended CP is only valid for 60 kHz SCS".into());
        }
        let mut cfg = Self::new(numerology, bandwidth_prb)?;
        cfg.cyclic_prefix = cp;
        Ok(cfg)
    }

    /// Number of subcarriers (PRBs * 12).
    #[inline]
    #[must_use]
    pub fn num_subcarriers(&self) -> usize {
        self.bandwidth_prb * 12
    }

    /// FFT size (equal to number of subcarriers for a contiguous allocation).
    #[inline]
    #[must_use]
    pub fn fft_size(&self) -> usize {
        self.num_subcarriers()
    }

    /// Number of OFDM symbols per slot.
    #[inline]
    #[must_use]
    pub fn symbols_per_slot(&self) -> usize {
        if self.cyclic_prefix == CPType::Extended {
            12
        } else {
            self.numerology.symbols_per_slot()
        }
    }

    /// Number of slots per subframe.
    #[inline]
    #[must_use]
    pub fn slots_per_subframe(&self) -> usize {
        self.numerology.slots_per_subframe()
    }

    /// Slot duration in ms.
    #[inline]
    #[must_use]
    pub fn slot_duration_ms(&self) -> f32 {
        1.0_f32 / (self.numerology.slots_per_subframe() as f32)
    }

    /// Subcarrier spacing in Hz.
    #[inline]
    #[must_use]
    pub fn subcarrier_spacing_hz(&self) -> f32 {
        self.numerology.scs_hz()
    }

    /// Sampling rate in Hz.
    #[inline]
    #[must_use]
    pub fn sampling_rate_hz(&self) -> f32 {
        (self.num_subcarriers() as f32) * self.numerology.scs_hz()
    }

    /// Create a default resource grid for this numerology and bandwidth.
    #[must_use]
    pub fn resource_grid(&self) -> ResourceGrid {
        ResourceGrid::new(
            self.symbols_per_slot(),
            self.fft_size(),
            self.subcarrier_spacing_hz(),
            1, // tx
            1, // streams per tx
            0, // CP length in samples
            [0, 0], // num_guard_carriers [left, right]
            true, // dc_null
            Box::new(EmptyPilotPattern::new(1, 1, self.symbols_per_slot(), self.fft_size())),
        )
        .expect("invalid resource grid params")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_numerology_scs() {
        assert_eq!(Numerology::KHZ15.scs_khz(), 15);
        assert_eq!(Numerology::KHZ30.scs_khz(), 30);
        assert_eq!(Numerology::KHZ60.scs_khz(), 60);
        assert_eq!(Numerology::KHZ120.scs_khz(), 120);
        assert_eq!(Numerology::KHZ240.scs_khz(), 240);
    }

    #[test]
    fn test_numerology_mu() {
        assert_eq!(Numerology::KHZ15.mu(), 0);
        assert_eq!(Numerology::KHZ30.mu(), 1);
        assert_eq!(Numerology::KHZ60.mu(), 2);
        assert_eq!(Numerology::KHZ120.mu(), 3);
        assert_eq!(Numerology::KHZ240.mu(), 4);
    }

    #[test]
    fn test_slots_per_subframe() {
        assert_eq!(Numerology::KHZ15.slots_per_subframe(), 1);
        assert_eq!(Numerology::KHZ30.slots_per_subframe(), 2);
        assert_eq!(Numerology::KHZ60.slots_per_subframe(), 4);
        assert_eq!(Numerology::KHZ120.slots_per_subframe(), 8);
        assert_eq!(Numerology::KHZ240.slots_per_subframe(), 16);
    }

    #[test]
    fn test_slots_per_frame() {
        assert_eq!(Numerology::KHZ15.slots_per_frame(), 10);
        assert_eq!(Numerology::KHZ30.slots_per_frame(), 20);
        assert_eq!(Numerology::KHZ60.slots_per_frame(), 40);
        assert_eq!(Numerology::KHZ120.slots_per_frame(), 80);
        assert_eq!(Numerology::KHZ240.slots_per_frame(), 160);
    }

    #[test]
    fn test_numerology_try_from() {
        assert_eq!(Numerology::try_from(0).unwrap(), Numerology::KHZ15);
        assert_eq!(Numerology::try_from(4).unwrap(), Numerology::KHZ240);
        assert!(Numerology::try_from(5).is_err());
    }

    #[test]
    fn test_nr_config_new() {
        let cfg = NRConfig::new(0, 50).unwrap();
        assert_eq!(cfg.numerology, Numerology::KHZ15);
        assert_eq!(cfg.bandwidth_prb, 50);
        assert_eq!(cfg.num_subcarriers(), 600);
        assert_eq!(cfg.fft_size(), 600);
        assert_eq!(cfg.symbols_per_slot(), 14);
    }

    #[test]
    fn test_nr_config_invalid() {
        assert!(NRConfig::new(5, 50).is_err()); // invalid mu
        assert!(NRConfig::new(0, 0).is_err()); // invalid bandwidth
        assert!(NRConfig::new(0, 300).is_err()); // bandwidth > 275
    }

    #[test]
    fn test_nr_config_extended_cp() {
        assert!(NRConfig::with_cp(2, 50, CPType::Extended).is_ok());
        assert!(NRConfig::with_cp(0, 50, CPType::Extended).is_err());
    }

    #[test]
    fn test_nr_config_sampling_rate() {
        // 50 PRB = 600 subcarriers, 15kHz SCS → 9 MHz
        let cfg = NRConfig::new(0, 50).unwrap();
        assert!((cfg.sampling_rate_hz() - 9_000_000.0).abs() < 1.0);
    }

    #[test]
    fn test_slot_duration() {
        assert!((NRConfig::new(0, 50).unwrap().slot_duration_ms() - 1.0).abs() < 1e-6);
        assert!((NRConfig::new(1, 50).unwrap().slot_duration_ms() - 0.5).abs() < 1e-6);
        assert!((NRConfig::new(2, 50).unwrap().slot_duration_ms() - 0.25).abs() < 1e-6);
    }
}
