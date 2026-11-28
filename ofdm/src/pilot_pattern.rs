//! Pilot patterns for OFDM resource grids.

use ndarray::Array2;
use fionna_core::Complex;

/// Trait for pilot patterns.
///
/// Generates a pilot grid at specific subcarrier/symbol positions.
pub trait PilotPattern {
    /// Generate pilot symbols: shape (num_symbols, fft_size).
    fn generate(&self, fft_size: usize, num_symbols: usize) -> Array2<Complex>;
}

/// Empty pilot pattern — all zeros.
#[derive(Clone, Debug, Default)]
pub struct EmptyPilotPattern;

impl EmptyPilotPattern {
    pub fn new() -> Self {
        Self
    }
}

impl PilotPattern for EmptyPilotPattern {
    fn generate(&self, fft_size: usize, num_symbols: usize) -> Array2<Complex> {
        Array2::<Complex>::zeros((num_symbols, fft_size))
    }
}

/// Kronecker pilot pattern — sparse pilots at specific positions.
///
/// Pilots are placed at `symbol_indices × subcarrier_indices` positions.
#[derive(Clone, Debug)]
pub struct KroneckerPilotPattern {
    pub symbol_indices: Vec<usize>,
    pub subcarrier_indices: Vec<usize>,
}

impl KroneckerPilotPattern {
    pub fn new(symbol_indices: Vec<usize>, subcarrier_indices: Vec<usize>) -> Self {
        Self {
            symbol_indices,
            subcarrier_indices,
        }
    }
}

impl PilotPattern for KroneckerPilotPattern {
    fn generate(&self, fft_size: usize, num_symbols: usize) -> Array2<Complex> {
        // Deterministic QPSK values: 1/sqrt(2) * exp(i * (pi/4 + k*pi/2)).
        // Sionna draws random QPSK per tx/stream; we keep a scalar per-symbol
        // pattern with deterministic phases for audit/testing.
        let mut grid = Array2::<Complex>::zeros((num_symbols, fft_size));
        let sqrt2 = std::f32::consts::SQRT_2;
        for (idx, &sym) in self.symbol_indices.iter().enumerate() {
            if sym >= num_symbols {
                continue;
            }
            for (k, &sc) in self.subcarrier_indices.iter().enumerate() {
                if sc < fft_size {
                    let phase = std::f32::consts::FRAC_PI_4 + (idx + k) as f32 * std::f32::consts::FRAC_PI_2;
                    grid[[sym, sc]] = Complex::new(phase.cos() / sqrt2, phase.sin() / sqrt2);
                }
            }
        }
        grid
    }
}

#[cfg(test)]
mod tests {
        use super::*;

    #[test]
    fn test_empty_pilot_pattern() {
        let p = EmptyPilotPattern::new();
        let grid = p.generate(64, 14);
        assert_eq!(grid.shape(), &[14, 64]);
        assert!(grid.iter().all(|c| c.re == 0.0 && c.im == 0.0));
    }

    #[test]
    fn test_kronecker_pilot_pattern() {
        let p = KroneckerPilotPattern::new(vec![2, 11], vec![5, 15, 25]);
        let grid = p.generate(64, 14);
        assert_eq!(grid.shape(), &[14, 64]);

        // Pilots should have non-zero values at expected positions
        assert!(grid[[2, 5]].abs() > 0.0);
        assert!(grid[[2, 15]].abs() > 0.0);
        assert!(grid[[11, 25]].abs() > 0.0);

        // Non-pilot positions should be zero
        assert_eq!(grid[[0, 5]].abs(), 0.0);
        assert_eq!(grid[[2, 0]].abs(), 0.0);
        assert_eq!(grid[[3, 15]].abs(), 0.0);
    }

    #[test]
    fn test_kronecker_boundary() {
        let p = KroneckerPilotPattern::new(vec![13], vec![60]);
        let grid = p.generate(64, 14);
        assert!(grid[[13, 60]].abs() > 0.0);
        assert_eq!(grid[[13, 63]].abs(), 0.0); // out of range
    }
}
