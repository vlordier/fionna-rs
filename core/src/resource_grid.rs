//! Resource grid — the central data structure for OFDM systems.
//!
//! Mirrors sionna's `ResourceGrid` class. A resource grid defines how data
//! and pilot symbols are mapped onto OFDM symbols with a given FFT size.
//! Subcarriers are indexed from 0 to N-1, where index 0 = lowest frequency.

use std::fmt;
use crate::pilot_pattern::PilotPattern;

/// A resource grid spanning multiple OFDM symbols and subcarriers.
///
/// In 4G/5G parlance, a resource grid corresponds to a slot.
///
/// # Invariants (checked in constructor)
/// - `num_ofdm_symbols > 0`
/// - `fft_size > 0`
/// - `cyclic_prefix_length >= 0 && <= fft_size`
/// - `num_tx > 0`
/// - `num_streams_per_tx > 0`
/// - `num_guard_carriers.len() == 2`
/// - `guard_carriers >= 0`
/// - `guard_carriers_sum <= fft_size - dc_null`
/// - Left/right guard carriers must not overlap DC carrier
/// - `num_effective_subcarriers > 0`
///
/// These invariants are maintained for the lifetime of the struct.
pub struct ResourceGrid {
    num_ofdm_symbols: usize,
    fft_size: usize,
    subcarrier_spacing: f32, // Hz
    num_tx: usize,
    num_streams_per_tx: usize,
    cyclic_prefix_length: usize,
    num_guard_carriers: [usize; 2], // [left, right]
    dc_null: bool,
    pilot_pattern: Box<dyn PilotPattern>,
    // Precomputed caches for fast access
    num_guard_carriers_sum: usize,
    dc_ind: usize,
    num_effective_subcarriers: usize,
}

impl ResourceGrid {
    /// Create a new resource grid. Validates all invariants.
    ///
    /// # Arguments
    /// * `num_ofdm_symbols` — number of OFDM symbols in the slot
    /// * `fft_size` — FFT size (number of subcarriers)
    /// * `subcarrier_spacing` — subcarrier spacing in Hz (e.g. 15e3, 30e3)
    /// * `num_tx` — number of transmitters
    /// * `num_streams_per_tx` — number of streams per transmitter
    /// * `cyclic_prefix_length` — cyclic prefix length in samples
    /// * `num_guard_carriers` — [left_guard, right_guard] subcarriers
    /// * `dc_null` — whether the DC subcarrier is nulled
    /// * `pilot_pattern` — pilot pattern implementation
    /// * `pilot_ofdm_symbol_indices` — OFDM symbol indices for pilots (kronecker)
    pub fn new(
        num_ofdm_symbols: usize,
        fft_size: usize,
        subcarrier_spacing: f32,
        num_tx: usize,
        num_streams_per_tx: usize,
        cyclic_prefix_length: usize,
        num_guard_carriers: [usize; 2],
        dc_null: bool,
        pilot_pattern: Box<dyn PilotPattern>,
    ) -> Result<Self, String> {
        Self::validate(
            num_ofdm_symbols,
            fft_size,
            cyclic_prefix_length,
            num_tx,
            num_streams_per_tx,
            &num_guard_carriers,
            dc_null,
            pilot_pattern.num_effective_subcarriers(),
            pilot_pattern.num_pilot_symbols(num_ofdm_symbols, fft_size),
        )?;

        let dc_ind = if fft_size % 2 == 0 {
            fft_size / 2
        } else {
            (fft_size - 1) / 2
        };

        // Check DC carrier overlap with guard carriers
        if dc_null {
            if num_guard_carriers[0] > dc_ind {
                return Err(format!(
                    "Left guard carriers ({}) exceed DC index ({})",
                    num_guard_carriers[0], dc_ind
                ));
            }
            if num_guard_carriers[1] > fft_size - dc_ind - 1 {
                return Err(format!(
                    "Right guard carriers ({}) exceed DC index ({})",
                    num_guard_carriers[1], fft_size - dc_ind
                ));
            }
        }

        let num_effective = fft_size - if dc_null { 1 } else { 0 } - num_guard_carriers[0] - num_guard_carriers[1];

        Ok(Self {
            num_ofdm_symbols,
            fft_size,
            subcarrier_spacing,
            num_tx,
            num_streams_per_tx,
            cyclic_prefix_length,
            num_guard_carriers,
            dc_null,
            pilot_pattern,
            num_guard_carriers_sum: num_guard_carriers[0] + num_guard_carriers[1],
            dc_ind,
            num_effective_subcarriers: num_effective,
        })
    }

    /// Validate all invariants without constructing the struct.
    fn validate(
        num_ofdm_symbols: usize,
        fft_size: usize,
        cyclic_prefix_length: usize,
        num_tx: usize,
        num_streams_per_tx: usize,
        num_guard_carriers: &[usize; 2],
        dc_null: bool,
        _num_effective_subcarriers: usize,
        _num_pilot_symbols: usize,
    ) -> Result<(), String> {
        if num_ofdm_symbols == 0 {
            return Err("num_ofdm_symbols must be positive".into());
        }
        if fft_size == 0 {
            return Err("fft_size must be positive".into());
        }
        if cyclic_prefix_length > fft_size {
            return Err("cyclic_prefix_length cannot exceed fft_size".into());
        }
        if num_tx == 0 {
            return Err("num_tx must be positive".into());
        }
        if num_streams_per_tx == 0 {
            return Err("num_streams_per_tx must be positive".into());
        }
        if num_guard_carriers.iter().any(|&g| g > fft_size) {
            return Err("guard carriers cannot exceed fft_size".into());
        }
        let effective = fft_size - if dc_null { 1 } else { 0 } - num_guard_carriers[0] - num_guard_carriers[1];
        if effective <= 0 {
            return Err("must have at least one effective subcarrier".into());
        }
        Ok(())
    }

    // ─── Properties ───────────────────────────────────────────────────────

    #[inline]
    #[must_use]
    pub fn num_ofdm_symbols(&self) -> usize {
        self.num_ofdm_symbols
    }

    #[inline]
    #[must_use]
    pub fn fft_size(&self) -> usize {
        self.fft_size
    }

    #[inline]
    #[must_use]
    pub fn subcarrier_spacing(&self) -> f32 {
        self.subcarrier_spacing
    }

    #[inline]
    #[must_use]
    pub fn num_tx(&self) -> usize {
        self.num_tx
    }

    #[inline]
    #[must_use]
    pub fn num_streams_per_tx(&self) -> usize {
        self.num_streams_per_tx
    }

    #[inline]
    #[must_use]
    pub fn cyclic_prefix_length(&self) -> usize {
        self.cyclic_prefix_length
    }

    #[inline]
    #[must_use]
    pub fn num_guard_carriers(&self) -> [usize; 2] {
        self.num_guard_carriers
    }

    #[inline]
    #[must_use]
    pub fn dc_null(&self) -> bool {
        self.dc_null
    }

    #[inline]
    #[must_use]
    pub fn dc_ind(&self) -> usize {
        self.dc_ind
    }

    #[inline]
    #[must_use]
    pub fn num_resource_elements(&self) -> usize {
        self.fft_size * self.num_ofdm_symbols
    }

    #[inline]
    #[must_use]
    pub fn num_effective_subcarriers(&self) -> usize {
        self.num_effective_subcarriers
    }

    #[inline]
    #[must_use]
    pub fn num_pilot_symbols(&self) -> usize {
        self.pilot_pattern.num_pilot_symbols(self.num_ofdm_symbols, self.fft_size)
    }

    #[inline]
    #[must_use]
    pub fn num_data_symbols(&self) -> usize {
        let effective = self.num_effective_subcarriers * self.num_ofdm_symbols;
        effective - self.num_pilot_symbols()
    }

    #[inline]
    #[must_use]
    pub fn num_zero_symbols(&self) -> usize {
        (self.fft_size - self.num_effective_subcarriers) * self.num_ofdm_symbols
    }

    #[inline]
    #[must_use]
    pub fn ofdm_symbol_duration(&self) -> f32 {
        (1.0 + self.cyclic_prefix_length as f32 / self.fft_size as f32)
            / self.subcarrier_spacing
    }

    #[inline]
    #[must_use]
    pub fn bandwidth(&self) -> f32 {
        self.fft_size as f32 * self.subcarrier_spacing
    }

    #[inline]
    #[must_use]
    pub fn num_time_samples(&self) -> usize {
        (self.fft_size + self.cyclic_prefix_length) * self.num_ofdm_symbols
    }

    #[inline]
    #[must_use]
    pub fn pilot_pattern(&self) -> &dyn PilotPattern {
        &*self.pilot_pattern
    }

    /// Build a type grid tensor: for each resource element, indicate type.
    ///
    /// Returns shape `[num_tx, num_streams_per_tx, num_ofdm_symbols, fft_size]`.
    /// Types: 0=data, 1=pilot, 2=guard, 3=dc.
    pub fn build_type_grid(&self) -> Vec<Vec<Vec<Vec<u32>>>> {
        let mut grid = vec![
            vec![
                vec![vec![0u32; self.fft_size]; self.num_ofdm_symbols];
                self.num_streams_per_tx
            ];
            self.num_tx
        ];

        for tx in 0..self.num_tx {
            for stream in 0..self.num_streams_per_tx {
                for sym in 0..self.num_ofdm_symbols {
                    for sc in 0..self.fft_size {
                        let mut type_val: u32 = 0; // default: data

                        // Check guard carriers
                        if sc < self.num_guard_carriers[0] || sc >= self.fft_size - self.num_guard_carriers[1] {
                            type_val = 2;
                        }
                        // Check DC null
                        else if self.dc_null && sc == self.dc_ind {
                            type_val = 3;
                        }
                        // Check pilots
                        else if self.pilot_pattern.is_pilot(sym, sc, self.num_ofdm_symbols, self.fft_size) {
                            type_val = 1;
                        }

                        grid[tx][stream][sym][sc] = type_val;
                    }
                }
            }
        }

        grid
    }

    /// Get the subcarrier indices that carry data + pilots (excluding guards and DC).
    #[inline]
    #[must_use]
    pub fn effective_subcarrier_indices(&self) -> Vec<usize> {
        let mut indices = Vec::with_capacity(self.num_effective_subcarriers);
        let left = self.num_guard_carriers[0];
        let right = self.fft_size - self.num_guard_carriers[1];

        for sc in left..right {
            if !(self.dc_null && sc == self.dc_ind) {
                indices.push(sc);
            }
        }
        indices
    }
}

impl fmt::Debug for ResourceGrid {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ResourceGrid")
            .field("num_ofdm_symbols", &self.num_ofdm_symbols)
            .field("fft_size", &self.fft_size)
            .field("subcarrier_spacing_Hz", &self.subcarrier_spacing)
            .field("num_tx", &self.num_tx)
            .field("num_streams_per_tx", &self.num_streams_per_tx)
            .field("cyclic_prefix_length", &self.cyclic_prefix_length)
            .field("guard_carriers", &self.num_guard_carriers)
            .field("dc_null", &self.dc_null)
            .field("num_effective_subcarriers", &self.num_effective_subcarriers)
            .field("num_pilot_symbols", &self.num_pilot_symbols())
            .field("num_data_symbols", &self.num_data_symbols())
            .field("bandwidth_Hz", &self.bandwidth())
            .field("symbol_duration_s", &self.ofdm_symbol_duration())
            .field("num_time_samples", &self.num_time_samples())
            .finish()
    }
}

/// Create a default resource grid (14 OFDM symbols, FFT=72, 30kHz SCS, 1 TX).
///
/// This is the 5G NR slot configuration for 14 symbols with 12 PRBs (72 subcarriers).
pub fn default_nr_slot() -> ResourceGrid {
    use crate::pilot_pattern::EmptyPilotPattern;

    ResourceGrid::new(
        14,           // num_ofdm_symbols
        72,           // fft_size (12 PRBs * 6 subcarriers = 72)
        30_000.0,     // 30 kHz subcarrier spacing
        1,            // num_tx
        1,            // num_streams_per_tx
        7,            // cyclic_prefix_length (1/14 of FFT for normal CP)
        [2, 2],       // guard carriers: 2 left, 2 right
        true,         // dc_null
        Box::new(EmptyPilotPattern::new(1, 1, 14, 68)),
    )
    .expect("default NR slot should be valid")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_nr_slot() {
        let rg = default_nr_slot();
        assert_eq!(rg.num_ofdm_symbols(), 14);
        assert_eq!(rg.fft_size(), 72);
        assert!((rg.subcarrier_spacing() - 30_000.0).abs() < 1.0);
        assert_eq!(rg.num_tx(), 1);
        assert_eq!(rg.cyclic_prefix_length(), 7);
        assert_eq!(rg.num_guard_carriers(), [2, 2]);
        assert!(rg.dc_null());
    }

    #[test]
    fn test_validate_rejects_zero_symbols() {
        let result = ResourceGrid::validate(
            0, 64, 0, 1, 1, &[0, 0], false, 64, 0,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_rejects_cp_exceeds_fft() {
        let result = ResourceGrid::validate(
            14, 64, 70, 1, 1, &[0, 0], false, 64, 0,
        );
        assert!(result.is_err());
    }

    #[test]
    fn test_validate_accepts_valid() {
        let result = ResourceGrid::validate(
            14, 72, 7, 1, 1, &[2, 2], true, 68, 0,
        );
        assert!(result.is_ok());
    }

    #[test]
    fn test_resource_elements() {
        let rg = default_nr_slot();
        assert_eq!(rg.num_resource_elements(), 72 * 14);
    }

    #[test]
    fn test_time_samples() {
        let rg = default_nr_slot();
        assert_eq!(rg.num_time_samples(), (72 + 7) * 14);
    }

    #[test]
    fn test_bandwidth() {
        let rg = default_nr_slot();
        assert!((rg.bandwidth() - 72.0 * 30_000.0).abs() < 1.0);
    }
}
