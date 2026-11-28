//! Pilot pattern trait for resource grids.
//!
//! Each resource element can be data, pilot, guard, or DC.
//! The pilot pattern determines which subcarrier/symbol pairs are pilots.

/// Trait for pilot patterns in a resource grid.
pub trait PilotPattern {
    /// Number of effective subcarriers this pattern expects.
    fn num_effective_subcarriers(&self) -> usize;

    /// Total number of pilot symbols in the grid.
    fn num_pilot_symbols(&self, num_ofdm_symbols: usize, fft_size: usize) -> usize;

    /// Is this resource element a pilot?
    fn is_pilot(&self, symbol: usize, subcarrier: usize, num_ofdm_symbols: usize, fft_size: usize) -> bool;
}

/// Empty pilot pattern — no pilots in the grid.
#[derive(Clone, Debug)]
pub struct EmptyPilotPattern {
    num_tx: usize,
    num_streams_per_tx: usize,
    num_effective_subcarriers: usize,
}

impl EmptyPilotPattern {
    pub fn new(num_tx: usize, num_streams_per_tx: usize, num_ofdm_symbols: usize, num_effective_subcarriers: usize) -> Self {
        Self {
            num_tx,
            num_streams_per_tx,
            num_effective_subcarriers,
        }
    }
}

impl PilotPattern for EmptyPilotPattern {
    fn num_effective_subcarriers(&self) -> usize {
        self.num_effective_subcarriers
    }

    fn num_pilot_symbols(&self, _num_ofdm_symbols: usize, _fft_size: usize) -> usize {
        0
    }

    fn is_pilot(&self, _symbol: usize, _subcarrier: usize, _num_ofdm_symbols: usize, _fft_size: usize) -> bool {
        false
    }
}

/// Kronecker pilot pattern — pilots at fixed symbol/subcarrier positions.
///
/// Pilots occupy specific OFDM symbol indices at every other effective subcarrier.
#[derive(Clone, Debug)]
pub struct KroneckerPilotPattern {
    pilot_symbol_indices: Vec<usize>,
    pilot_subcarrier_spacing: usize, // every N-th effective subcarrier
    num_effective_subcarriers: usize,
}

impl KroneckerPilotPattern {
    pub fn new(
        pilot_symbol_indices: Vec<usize>,
        pilot_subcarrier_spacing: usize,
        num_effective_subcarriers: usize,
    ) -> Self {
        Self {
            pilot_symbol_indices,
            pilot_subcarrier_spacing,
            num_effective_subcarriers,
        }
    }
}

impl PilotPattern for KroneckerPilotPattern {
    fn num_effective_subcarriers(&self) -> usize {
        self.num_effective_subcarriers
    }

    fn num_pilot_symbols(&self, num_ofdm_symbols: usize, fft_size: usize) -> usize {
        let pilot_symbols_per_tx = self.pilot_symbol_indices.len()
            * (self.num_effective_subcarriers / self.pilot_subcarrier_spacing + 1);
        // Total pilots across all TX and streams
        pilot_symbols_per_tx
    }

    fn is_pilot(&self, symbol: usize, subcarrier: usize, num_ofdm_symbols: usize, fft_size: usize) -> bool {
        if !self.pilot_symbol_indices.contains(&symbol) {
            return false;
        }
        // Pilots at every N-th effective subcarrier
        let effective_sc = subcarrier; // simplified: assume no guard/DC adjustment
        effective_sc % self.pilot_subcarrier_spacing == 0
    }
}
