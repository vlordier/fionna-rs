//! Carrier configuration for 5G NR numerology.
//!
//! Subcarrier spacing, PRB count, cell ID, and frame/slot timing.

/// Carrier configuration.
#[derive(Debug, Clone)]
pub struct CarrierConfig {
    /// Physical layer cell identity (0-1007).
    pub n_cell_id: u16,
    /// Subcarrier spacing configuration (mu).
    pub numerology: u8,
    /// Bandwidth in PRBs (1-275).
    pub bandwidth_prb: usize,
    /// Cyclic prefix type.
    pub cyclic_prefix: CPType,
    /// Slot number within a frame.
    pub slot_number: usize,
    /// Frame number (0-1023).
    pub frame_number: u16,
}

/// Cyclic prefix type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CPType {
    Normal,
    Extended,
}

impl Default for CarrierConfig {
    fn default() -> Self {
        Self {
            n_cell_id: 1,
            numerology: 0,
            bandwidth_prb: 4,
            cyclic_prefix: CPType::Normal,
            slot_number: 0,
            frame_number: 0,
        }
    }
}

impl CarrierConfig {
    /// Create a new carrier config.
    pub fn new(numerology: u8, bandwidth_prb: usize, n_cell_id: u16) -> Self {
        Self {
            n_cell_id,
            numerology,
            bandwidth_prb,
            ..Default::default()
        }
    }

    /// Subcarrier spacing in kHz.
    #[inline]
    #[must_use]
    pub fn subcarrier_spacing_khz(&self) -> f32 {
        15.0 * 2.0_f32.powi(self.numerology as i32)
    }

    /// Subcarrier spacing in Hz.
    #[inline]
    #[must_use]
    pub fn subcarrier_spacing_hz(&self) -> f32 {
        self.subcarrier_spacing_khz() * 1_000.0
    }

    /// Number of subcarriers (PRBs * 12).
    #[inline]
    #[must_use]
    pub fn num_subcarriers(&self) -> usize {
        self.bandwidth_prb * 12
    }

    /// FFT size.
    #[inline]
    #[must_use]
    pub fn fft_size(&self) -> usize {
        self.num_subcarriers()
    }

    /// Number of OFDM symbols per slot.
    #[inline]
    #[must_use]
    pub fn symbols_per_slot(&self) -> usize {
        if self.cyclic_prefix == CPType::Extended { 12 } else { 14 }
    }

    /// Slots per subframe.
    #[inline]
    #[must_use]
    pub fn slots_per_subframe(&self) -> usize {
        1usize << self.numerology
    }

    /// Slots per frame (10 ms).
    #[inline]
    #[must_use]
    pub fn slots_per_frame(&self) -> usize {
        10 * self.slots_per_subframe()
    }

    /// Slot duration in ms.
    #[inline]
    #[must_use]
    pub fn slot_duration_ms(&self) -> f32 {
        1.0_f32 / (self.slots_per_subframe() as f32)
    }

    /// Frame duration in ms.
    #[inline]
    #[must_use]
    pub fn frame_duration_ms(&self) -> f32 { 10.0 }

    /// Sampling rate in Hz.
    #[inline]
    #[must_use]
    pub fn sampling_rate_hz(&self) -> f32 {
        (self.num_subcarriers() as f32) * self.subcarrier_spacing_hz()
    }

    /// Generate the DMRS initialization seed c_init.
    ///
    /// 3GPP TS 38.211 Section 6.4.1.1.1.1.
    pub fn dmrs_c_init(&self, l: usize, n_id: Option<u16>, n_scid: u8) -> u32 {
        let num_symbols = self.symbols_per_slot();
        let n_id_val = n_id.unwrap_or(self.n_cell_id as u16) as u32;
        let c_init = (2u32.pow(17)
            * ((num_symbols as u32 * (self.slot_number as u32) + (l as u32)) + 1)
            * (2 * n_id_val + 1)
            + 2u32.pow(17)
            + 2 * n_id_val
            + n_scid as u32)
            % (2u32.pow(31));
        c_init
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default() {
        let cfg = CarrierConfig::default();
        assert_eq!(cfg.n_cell_id, 1);
        assert_eq!(cfg.numerology, 0);
        assert!((cfg.subcarrier_spacing_khz() - 15.0).abs() < 1e-6);
    }

    #[test]
    fn test_scs_30khz() {
        let cfg = CarrierConfig::new(1, 50, 42);
        assert!((cfg.subcarrier_spacing_khz() - 30.0).abs() < 1e-6);
        assert_eq!(cfg.slots_per_subframe(), 2);
    }

    #[test]
    fn test_scs_60khz() {
        let cfg = CarrierConfig::new(2, 100, 0);
        assert!((cfg.subcarrier_spacing_khz() - 60.0).abs() < 1e-6);
        assert_eq!(cfg.slots_per_subframe(), 4);
        assert_eq!(cfg.num_subcarriers(), 1200);
    }

    #[test]
    fn test_scs_120khz() {
        let cfg = CarrierConfig::new(3, 275, 107);
        assert!((cfg.subcarrier_spacing_khz() - 120.0).abs() < 1e-6);
        assert_eq!(cfg.slots_per_subframe(), 8);
        assert_eq!(cfg.num_subcarriers(), 3300);
    }

    #[test]
    fn test_scs_240khz() {
        let cfg = CarrierConfig::new(4, 275, 107);
        assert!((cfg.subcarrier_spacing_khz() - 240.0).abs() < 1e-6);
        assert_eq!(cfg.slots_per_subframe(), 16);
        assert_eq!(cfg.slots_per_frame(), 160);
    }

    #[test]
    fn test_frame_timing() {
        let cfg = CarrierConfig::new(0, 50, 1);
        assert_eq!(cfg.frame_duration_ms(), 10.0);
        assert_eq!(cfg.slots_per_frame(), 10);
    }

    #[test]
    fn test_dmrs_c_init() {
        let cfg = CarrierConfig::new(0, 50, 42);
        let c_init = cfg.dmrs_c_init(0, None, 0);
        assert!(c_init < 2u32.pow(31));
    }
}
