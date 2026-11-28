//! Downsampling by retaining every factor-th sample.

use ndarray::Array1;
use fionna_core::Complex;

/// Downsampler that keeps every `factor`-th sample, optionally starting at `offset`.
pub struct Downsampling {
    factor: usize,
    offset: usize,
    num_symbols: Option<usize>,
}

impl Downsampling {
    pub fn new(factor: usize) -> Self {
        Self::with_offset(factor, 0, None)
    }

    pub fn with_offset(factor: usize, offset: usize, num_symbols: Option<usize>) -> Self {
        assert!(factor >= 1, "Downsampling factor must be >= 1");
        assert!(offset == 0 || factor > 1, "offset requires factor >= 2");
        Self { factor, offset, num_symbols }
    }

    pub fn factor(&self) -> usize { self.factor }

    pub fn process(&self, signal: &Array1<Complex>) -> Array1<Complex> {
        let n = signal.len();
        if n <= self.offset {
            return Array1::zeros(0);
        }
        let k_available = (n - self.offset + self.factor - 1) / self.factor;
        let k = match self.num_symbols {
            Some(ns) => k_available.min(ns),
            None => k_available,
        };
        let mut out = Array1::zeros(k);
        for i in 0..k {
            out[i] = signal[self.offset + i * self.factor];
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_downsample_factor_2() {
        let sig = Array1::from_vec((0..8).map(|i| Complex::new(i as f32, 0.0)).collect());
        let down = Downsampling::new(2);
        let out = down.process(&sig);
        assert_eq!(out.len(), 4);
        assert!((out[0].re - 0.0).abs() < 1e-6);
        assert!((out[3].re - 6.0).abs() < 1e-6);
    }

    #[test]
    fn test_downsample_offset() {
        let sig = Array1::from_vec((0..8).map(|i| Complex::new(i as f32, 0.0)).collect());
        let down = Downsampling::with_offset(4, 2, None);
        let out = down.process(&sig);
        assert_eq!(out.len(), 2);
        assert!((out[0].re - 2.0).abs() < 1e-6);
        assert!((out[1].re - 6.0).abs() < 1e-6);
    }

    #[test]
    fn test_downsample_num_symbols() {
        let sig = Array1::from_vec((0..8).map(|i| Complex::new(i as f32, 0.0)).collect());
        let down = Downsampling::with_offset(2, 0, Some(2));
        let out = down.process(&sig);
        assert_eq!(out.len(), 2);
    }
}
