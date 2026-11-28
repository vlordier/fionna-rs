//! OFDM resource grid, mapping, and null subcarrier handling.

use ndarray::{Array2, Array3};
use fionna_core::Complex;

/// Maps logical streams to TX antenna layers for resource grid mapping.
#[derive(Clone, Debug, Default)]
pub struct StreamManagement {
    num_tx: usize,
    num_streams_per_tx: usize,
}

impl StreamManagement {
    pub fn new(num_tx: usize, num_streams_per_tx: usize) -> Self {
        Self {
            num_tx,
            num_streams_per_tx,
        }
    }

    /// Total number of streams.
    #[must_use]
    pub fn num_streams(&self) -> usize {
        self.num_tx * self.num_streams_per_tx
    }
}

/// OFDM resource grid spanning symbols and subcarriers.
#[derive(Clone, Debug)]
pub struct OFDMResourceGrid {
    pub fft_size: usize,
    pub num_subcarriers: usize,   // effective subcarriers (excluding nulls)
    pub num_symbols: usize,
    pub null_subcarriers: Vec<usize>,
}

impl OFDMResourceGrid {
    /// Create a new resource grid.
    pub fn new(
        fft_size: usize,
        num_symbols: usize,
        null_subcarriers: Vec<usize>,
    ) -> Self {
        let num_subcarriers = fft_size - null_subcarriers.len();
        Self {
            fft_size,
            num_subcarriers,
            num_symbols,
            null_subcarriers,
        }
    }

    /// Build the mapping from effective subcarrier index to full FFT index.
    pub fn subcarrier_map(&self) -> Vec<usize> {
        let mut map = Vec::with_capacity(self.fft_size);
        let null_set: std::collections::HashSet<usize> =
            self.null_subcarriers.iter().cloned().collect();
        for i in 0..self.fft_size {
            if !null_set.contains(&i) {
                map.push(i);
            }
        }
        map
    }

    /// Build the inverse mapping from FFT index to effective subcarrier index.
    pub fn inverse_subcarrier_map(&self) -> Vec<Option<usize>> {
        let mut inv = vec![None; self.fft_size];
        for (eff, full) in self.subcarrier_map().iter().enumerate() {
            inv[*full] = Some(eff);
        }
        inv
    }
}

/// Maps symbols onto resource grid positions.
///
/// Input: `[num_symbols, num_data_symbols]` symbols.
/// Output: `[num_symbols, fft_size]` grid.
#[derive(Clone, Debug)]
pub struct ResourceGridMapper {
    pub stream_management: Option<StreamManagement>,
}

impl ResourceGridMapper {
    pub fn new(stream_management: Option<StreamManagement>) -> Self {
        Self { stream_management }
    }

    /// Map symbols onto grid positions, leaving null subcarriers as zero.
    ///
    /// - `symbols`: shape `[num_symbols, num_data_symbols]` — data symbols in order
    /// - `grid`: the OFDM resource grid config
    /// - returns: shape `[num_symbols, fft_size]`
    pub fn map(
        &self,
        symbols: &Array2<Complex>,
        grid: &OFDMResourceGrid,
    ) -> Array2<Complex> {
        let mut out = Array2::<Complex>::zeros((grid.num_symbols, grid.fft_size));
        let map = grid.subcarrier_map();

        for sym in 0..grid.num_symbols {
            for (eff_idx, &full_idx) in map.iter().enumerate() {
                if eff_idx < symbols.ncols() {
                    out[[sym, full_idx]] = symbols[[sym, eff_idx]];
                }
            }
        }
        out
    }
}

/// Extracts symbols from resource grid positions.
///
/// Input: `[num_symbols, fft_size]` grid.
/// Output: `[num_symbols, num_data_symbols]` symbols.
#[derive(Clone, Debug)]
pub struct ResourceGridDemapper {
    pub stream_management: Option<StreamManagement>,
}

impl ResourceGridDemapper {
    pub fn new(stream_management: Option<StreamManagement>) -> Self {
        Self { stream_management }
    }

    /// Extract data symbols from grid, removing null subcarriers.
    ///
    /// - `grid`: shape `[num_symbols, fft_size]`
    /// - `grid_config`: resource grid config
    /// - returns: shape `[num_symbols, num_effective_subcarriers]`
    pub fn demap(
        &self,
        grid: &Array2<Complex>,
        grid_config: &OFDMResourceGrid,
    ) -> Array2<Complex> {
        let map = grid_config.subcarrier_map();
        let num_data = map.len();
        let mut out = Array2::<Complex>::zeros((grid_config.num_symbols, num_data));

        for sym in 0..grid_config.num_symbols {
            for (eff_idx, &full_idx) in map.iter().enumerate() {
                out[[sym, eff_idx]] = grid[[sym, full_idx]];
            }
        }
        out
    }
}

/// Removes null/guard/DC subcarriers from a grid.
#[derive(Clone, Debug, Default)]
pub struct RemoveNulledSubcarriers;

impl RemoveNulledSubcarriers {
    /// Remove null subcarriers.
    ///
    /// - `grid`: shape `[num_symbols, fft_size]`
    /// - `grid_config`: resource grid config
    /// - returns: shape `[num_symbols, num_effective_subcarriers]`
    pub fn process(
        &self,
        grid: &Array2<Complex>,
        grid_config: &OFDMResourceGrid,
    ) -> Array2<Complex> {
        let map = grid_config.subcarrier_map();
        let num_eff = map.len();
        let mut out = Array2::<Complex>::zeros((grid_config.num_symbols, num_eff));

        for sym in 0..grid_config.num_symbols {
            for (eff_idx, &full_idx) in map.iter().enumerate() {
                out[[sym, eff_idx]] = grid[[sym, full_idx]];
            }
        }
        out
    }
}

/// Add null subcarriers back.
///
/// - `effective_grid`: shape `[num_symbols, num_effective_subcarriers]`
/// - `grid_config`: resource grid config
/// - returns: shape `[num_symbols, fft_size]`
pub fn add_null_subcarriers(
    effective_grid: &Array2<Complex>,
    grid_config: &OFDMResourceGrid,
) -> Array2<Complex> {
    let mut out = Array2::<Complex>::zeros((grid_config.num_symbols, grid_config.fft_size));
    let map = grid_config.subcarrier_map();

    for sym in 0..grid_config.num_symbols {
        for (eff_idx, &full_idx) in map.iter().enumerate() {
            if eff_idx < effective_grid.ncols() {
                out[[sym, full_idx]] = effective_grid[[sym, eff_idx]];
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use rand::Rng;
    use super::*;

    #[test]
    fn test_resource_grid_mapper() {
        let grid_config = OFDMResourceGrid::new(16, 4, vec![0, 15]); // null outer subcarriers
        let mapper = ResourceGridMapper::new(None);

        // 4 symbols, 14 effective subcarriers (16 - 2 nulls)
        let symbols = Array2::from_shape_vec(
            (4, 14),
            (0..56).map(|i| Complex::new(i as f32, 0.0)).collect(),
        )
        .unwrap();

        let mapped = mapper.map(&symbols, &grid_config);
        assert_eq!(mapped.shape(), &[4, 16]);

        // Null subcarriers should be zero
        for sym in 0..4 {
            assert_eq!(mapped[[sym, 0]].abs(), 0.0);
            assert_eq!(mapped[[sym, 15]].abs(), 0.0);
        }

        // Non-null subcarriers should have data
        assert_eq!(mapped[[0, 1]].re, 0.0);
        assert_eq!(mapped[[0, 14]].re, 13.0);
    }

    #[test]
    fn test_resource_grid_demapper_roundtrip() {
        let grid_config = OFDMResourceGrid::new(16, 4, vec![0, 15]);
        let demapper = ResourceGridDemapper::new(None);

        let symbols = Array2::from_shape_vec(
            (4, 14),
            (0..56).map(|i| Complex::new(i as f32, i as f32 * 0.5)).collect(),
        )
        .unwrap();

        // Map then demap
        let mapper = ResourceGridMapper::new(None);
        let grid = mapper.map(&symbols, &grid_config);
        let recovered = demapper.demap(&grid, &grid_config);

        assert_eq!(recovered.shape(), symbols.shape());
        for sym in 0..4 {
            for sc in 0..14 {
                assert!(
                    (recovered[[sym, sc]].re - symbols[[sym, sc]].re).abs() < 1e-5,
                    "Mismatch at [{},{}]",
                    sym,
                    sc
                );
                assert!(
                    (recovered[[sym, sc]].im - symbols[[sym, sc]].im).abs() < 1e-5,
                    "IM mismatch at [{},{}]",
                    sym,
                    sc
                );
            }
        }
    }

    #[test]
    fn test_remove_nulled_subcarriers() {
        let grid_config = OFDMResourceGrid::new(16, 4, vec![7, 15]); // DC + right edge
        let remover = RemoveNulledSubcarriers;

        let grid = Array2::from_shape_vec(
            (4, 16),
            (0..64).map(|i| Complex::new(i as f32, 0.0)).collect(),
        )
        .unwrap();

        let effective = remover.process(&grid, &grid_config);
        // 16 - 2 nulls = 14 effective
        assert_eq!(effective.shape(), &[4, 14]);

        // Check effective indices: subcarriers 0-6 map to 0-6, 8-14 map to 7-13
        assert_eq!(effective[[0, 0]].re, 0.0);  // full idx 0
        assert_eq!(effective[[0, 6]].re, 6.0);   // full idx 6
        assert_eq!(effective[[0, 7]].re, 8.0);   // full idx 8 (skipped 7)
        assert_eq!(effective[[0, 13]].re, 14.0); // full idx 14 (skipped 15)
    }

    #[test]
    fn test_add_null_subcarriers_roundtrip() {
        let grid_config = OFDMResourceGrid::new(8, 2, vec![0, 7]);
        let effective = Array2::from_shape_vec(
            (2, 6),
            (0..12).map(|i| Complex::new(i as f32, 0.0)).collect(),
        )
        .unwrap();

        let restored = add_null_subcarriers(&effective, &grid_config);
        assert_eq!(restored.shape(), &[2, 8]);
        assert_eq!(restored[[0, 0]].re, 0.0);
        assert_eq!(restored[[0, 1]].re, 0.0);
        assert_eq!(restored[[0, 6]].re, 5.0);
        assert_eq!(restored[[0, 7]].re, 0.0);
    }
}
