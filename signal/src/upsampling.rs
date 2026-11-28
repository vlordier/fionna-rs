//! Upsampling by zero-insertion between samples.

use ndarray::Array1;
use fionna_core::Complex;

/// Upsampler that inserts `factor - 1` zeros between each input sample.
///
/// Input:  N samples -> Output: N * factor samples
pub struct Upsampling {
    factor: usize,
}

impl Upsampling {
    /// Create a new upsampler with the given integer factor.
    pub fn new(factor: usize) -> Self {
        assert!(factor >= 1, "Upsampling factor must be >= 1");
        Self { factor }
    }

    /// Process signal: insert zeros between samples.
    pub fn process(&self, signal: &Array1<Complex>) -> Array1<Complex> {
        let n = signal.len();
        let m = n * self.factor;
        let mut out = Array1::zeros(m);
        for i in 0..n {
            out[i * self.factor] = signal[i];
        }
        out
    }

    /// Return the upsampling factor.
    pub fn factor(&self) -> usize {
        self.factor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_upsample_factor_2() {
        let sig = Array1::from_vec(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0),
            Complex::new(4.0, 0.0),
        ]);
        let upsampler = Upsampling::new(2);
        let out = upsampler.process(&sig);
        assert_eq!(out.len(), 8);
        assert!((out[0].re - 1.0).abs() < 1e-6);
        assert!(out[1].abs() < 1e-6);
        assert!((out[2].re - 2.0).abs() < 1e-6);
        assert!(out[3].abs() < 1e-6);
        assert!((out[4].re - 3.0).abs() < 1e-6);
        assert!((out[6].re - 4.0).abs() < 1e-6);
    }

    #[test]
    fn test_upsample_factor_4() {
        let sig = Array1::from_vec(vec![Complex::new(1.0, 0.0); 2]);
        let upsampler = Upsampling::new(4);
        let out = upsampler.process(&sig);
        assert_eq!(out.len(), 8);
        assert!((out[0].re - 1.0).abs() < 1e-6);
        assert!((out[4].re - 1.0).abs() < 1e-6);
    }

    #[test]
    fn test_upsample_identity() {
        let sig = Array1::from_vec(vec![Complex::new(1.0, 2.0); 5]);
        let upsampler = Upsampling::new(1);
        let out = upsampler.process(&sig);
        for i in 0..5 {
            assert!((out[i].re - 1.0).abs() < 1e-6);
            assert!((out[i].im - 2.0).abs() < 1e-6);
        }
    }
}
