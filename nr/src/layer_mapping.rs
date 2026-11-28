//! 5G NR layer mapping — TS 38.211 Section 5.2.2.
//!
//! Maps one or two codewords onto transmission layers for spatial multiplexing.
//!
//! Mapping is strided (interleaved): a codeword of `N` symbols is spread
//! across `num_layers` layers with `layer l` receiving symbols
//! `l, l + num_layers, l + 2 * num_layers, ...`. This matches Sionna's
//! `LayerMapper` (`split_dim` along the last axis + swapaxes) and
//! TS 38.211 Sec 6.3.1.3 / 7.3.1.3.

use fionna_core::Complex;

/// Layer mapper configuration.
///
/// # 3GPP layer-count rules (PUSCH — TS 38.211 6.3.1.3)
/// | Layers | Codewords | Layers (CW0) | Layers (CW1) |
/// |--------|-----------|--------------|--------------|
/// | 1      | 1         | 1            | 0            |
/// | 2      | 1         | 2            | 0            |
/// | 4      | 2         | 2            | 2            |
/// | 8      | 2         | 4            | 4            |
#[derive(Debug, Clone, Copy)]
pub struct LayerMapper {
    /// Number of transport codewords (1 or 2).
    pub num_codewords: usize,
    /// Total number of transmission layers.
    pub num_layers: usize,
    /// Layers carrying codeword 0.
    pub num_layers0: usize,
    /// Layers carrying codeword 1 (0 when num_codewords == 1).
    pub num_layers1: usize,
}

impl LayerMapper {
    /// Create a layer mapper for the given layer count.
    ///
    /// Valid layer counts are 1, 2, 4, and 8 per 3GPP TS 38.211.
    pub fn new(num_layers: usize) -> Result<Self, String> {
        match num_layers {
            1 => Ok(Self {
                num_codewords: 1,
                num_layers: 1,
                num_layers0: 1,
                num_layers1: 0,
            }),
            2 => Ok(Self {
                num_codewords: 1,
                num_layers: 2,
                num_layers0: 2,
                num_layers1: 0,
            }),
            4 => Ok(Self {
                num_codewords: 2,
                num_layers: 4,
                num_layers0: 2,
                num_layers1: 2,
            }),
            8 => Ok(Self {
                num_codewords: 2,
                num_layers: 8,
                num_layers0: 4,
                num_layers1: 4,
            }),
            _ => Err(format!(
                "Invalid layer count: {} (must be 1, 2, 4, or 8)",
                num_layers
            )),
        }
    }

    /// Spread a flat symbol sequence across layers (strided).
    fn split_blocks(symbols: &[Complex], layers: usize) -> Vec<Vec<Complex>> {
        if layers <= 0 {
            return Vec::new();
        }
        let n = symbols.len();
        assert!(
            n % layers == 0,
            "symbol count {} is not divisible by layer count {}",
            n,
            layers
        );
        let per_layer = n / layers;
        (0..layers)
            .map(|l| {
                (0..per_layer)
                    .map(|k| symbols[k * layers + l])
                    .collect()
            })
            .collect()
    }

    /// Map a single codeword to layers.
    ///
    /// Input: flat symbol sequence of length divisible by `num_layers`.
    /// Output: `num_layers` vectors of equal length.
    pub fn map_single(&self, codeword: &[Complex]) -> Vec<Vec<Complex>> {
        if self.num_layers == 1 {
            return vec![codeword.to_vec()];
        }
        Self::split_blocks(codeword, self.num_layers)
    }

    /// Map two codewords to layers.
    ///
    /// CW0 occupies layers `0..num_layers0`, CW1 occupies
    /// `num_layers0..num_layers`.
    ///
    /// Inputs: flat symbol sequences whose lengths are divisible by
    /// `num_layers0` and `num_layers1` respectively.
    /// Output: `num_layers` vectors.
    pub fn map_double(
        &self,
        codeword0: &[Complex],
        codeword1: &[Complex],
    ) -> Vec<Vec<Complex>> {
        let mut out = Vec::new();
        if self.num_layers0 > 0 {
            out.extend(Self::split_blocks(codeword0, self.num_layers0));
        }
        if self.num_layers1 > 0 {
            out.extend(Self::split_blocks(codeword1, self.num_layers1));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_layer_mapper_single() {
        let mapper = LayerMapper::new(1).unwrap();
        assert_eq!(mapper.num_layers, 1);
        assert_eq!(mapper.num_codewords, 1);

        let codeword = vec![Complex::new(1.0, 0.0)];
        let result = mapper.map_single(&codeword);
        assert_eq!(result.len(), 1);
        assert!((result[0][0] - codeword[0]).abs() < 1e-10);
    }

    #[test]
    fn test_layer_mapper_invalid() {
        assert!(LayerMapper::new(3).is_err());
        assert!(LayerMapper::new(5).is_err());
        assert!(LayerMapper::new(7).is_err());
    }

    #[test]
    fn test_layer_mapper_all_counts() {
        for &layers in &[1, 2, 4, 8] {
            let mapper = LayerMapper::new(layers).unwrap();
            assert_eq!(mapper.num_layers, layers);
        }
    }

    #[test]
    fn test_strided_mapping_two_layers() {
        // 2-layer PUSCH: 1 codeword, 2 layers
        let mapper = LayerMapper::new(2).unwrap();
        assert_eq!(mapper.num_codewords, 1);
        let symbols: Vec<Complex> = (0..4).map(|i| Complex::new(i as f32, 0.0)).collect();
        let layers = mapper.map_single(&symbols);
        assert_eq!(layers.len(), 2);
        assert!((layers[0][0] - Complex::new(0.0, 0.0)).abs() < 1e-10);
        assert!((layers[0][1] - Complex::new(2.0, 0.0)).abs() < 1e-10);
        assert!((layers[1][0] - Complex::new(1.0, 0.0)).abs() < 1e-10);
        assert!((layers[1][1] - Complex::new(3.0, 0.0)).abs() < 1e-10);
    }

    #[test]
    fn test_strided_mapping_four_layers() {
        // 4-layer PUSCH: 2 codewords, 2 layers each
        let mapper = LayerMapper::new(4).unwrap();
        let cw0: Vec<Complex> = (0..4).map(|i| Complex::new(i as f32, 0.0)).collect();
        let cw1: Vec<Complex> = (4..8).map(|i| Complex::new(i as f32, 0.0)).collect();
        let layers = mapper.map_double(&cw0, &cw1);
        assert_eq!(layers.len(), 4);
        // CW0 strided across layers 0..2: layer0 = [0,2], layer1 = [1,3]
        assert!((layers[0][0] - Complex::new(0.0, 0.0)).abs() < 1e-10);
        assert!((layers[0][1] - Complex::new(2.0, 0.0)).abs() < 1e-10);
        assert!((layers[1][0] - Complex::new(1.0, 0.0)).abs() < 1e-10);
        assert!((layers[1][1] - Complex::new(3.0, 0.0)).abs() < 1e-10);
        // CW1 strided across layers 2..4: layer2 = [4,6], layer3 = [5,7]
        assert!((layers[2][0] - Complex::new(4.0, 0.0)).abs() < 1e-10);
        assert!((layers[2][1] - Complex::new(6.0, 0.0)).abs() < 1e-10);
        assert!((layers[3][0] - Complex::new(5.0, 0.0)).abs() < 1e-10);
        assert!((layers[3][1] - Complex::new(7.0, 0.0)).abs() < 1e-10);
    }
}
