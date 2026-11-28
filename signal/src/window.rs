//! Window functions: Hann, Hamming, Blackman, and custom windows.

use ndarray::Array1;
use fionna_core::Complex;

/// Abstract window base class.
pub struct Window {
    /// Window coefficients.
    pub values: Vec<f32>,
}

impl Window {
    /// Apply the window to a signal via element-wise multiplication.
    pub fn apply(&self, signal: &Array1<Complex>) -> Array1<Complex> {
        assert_eq!(
            self.values.len(),
            signal.len(),
            "Window length {} must match signal length {}",
            self.values.len(),
            signal.len()
        );
        let mut result = Array1::zeros(signal.len());
        for i in 0..signal.len() {
            result[i] = Complex::new(
                signal[i].re * self.values[i],
                signal[i].im * self.values[i],
            );
        }
        result
    }
}

/// Hann window: W[n] = sin^2(pi*n/N).
pub struct HannWindow {
    pub window: Window,
}

impl HannWindow {
    pub fn new(length: usize) -> Self {
        Self {
            window: Self::build_window(length),
        }
    }

    fn build_window(length: usize) -> Window {
        let values = if length == 1 {
            vec![1.0]
        } else {
            let denom = length as f32;
            (0..length)
                .map(|n| {
                    let s = (std::f32::consts::PI * n as f32 / denom).sin();
                    s * s
                })
                .collect()
        };
        Window { values }
    }

    /// Apply the window to a signal.
    pub fn apply(&self, signal: &Array1<Complex>) -> Array1<Complex> {
        self.window.apply(signal)
    }
}

/// Hamming window: W[n] = a0 - (1-a0) * cos(2*pi*n/N), a0 = 25/46.
pub struct HammingWindow {
    pub window: Window,
}

impl HammingWindow {
    pub fn new(length: usize) -> Self {
        Self {
            window: Self::build_window(length),
        }
    }

    fn build_window(length: usize) -> Window {
        let values = if length == 1 {
            vec![1.0]
        } else {
            let denom = length as f32;
            let a0 = 25.0 / 46.0;
            let a1 = 1.0 - a0;
            (0..length)
                .map(|n| {
                    let c = (2.0 * std::f32::consts::PI * n as f32 / denom).cos();
                    a0 - a1 * c
                })
                .collect()
        };
        Window { values }
    }

    /// Apply the window to a signal.
    pub fn apply(&self, signal: &Array1<Complex>) -> Array1<Complex> {
        self.window.apply(signal)
    }
}

/// Blackman window (3-term): a0 - a1*cos(2*pi*n/N) + a2*cos(4*pi*n/N).
pub struct BlackmanWindow {
    pub window: Window,
}

impl BlackmanWindow {
    pub fn new(length: usize) -> Self {
        Self {
            window: Self::build_window(length),
        }
    }

    fn build_window(length: usize) -> Window {
        let values = if length == 1 {
            vec![1.0]
        } else {
            let a0 = 7938.0 / 18608.0;
            let a1 = 9240.0 / 18608.0;
            let a2 = 1430.0 / 18608.0;
            let denom = length as f32;
            (0..length)
                .map(|n| {
                    let nf = n as f32;
                    a0
                        - a1 * (2.0 * std::f32::consts::PI * nf / denom).cos()
                        + a2 * (4.0 * std::f32::consts::PI * nf / denom).cos()
                })
                .collect()
        };
        Window { values }
    }

    /// Apply the window to a signal.
    pub fn apply(&self, signal: &Array1<Complex>) -> Array1<Complex> {
        self.window.apply(signal)
    }
}

/// Custom window with user-provided coefficients.
pub struct CustomWindow {
    pub window: Window,
}

impl CustomWindow {
    pub fn new(values: Vec<f32>) -> Self {
        Self {
            window: Window { values },
        }
    }

    /// Apply the window to a signal.
    pub fn apply(&self, signal: &Array1<Complex>) -> Array1<Complex> {
        self.window.apply(signal)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hann_window_properties() {
        // Sionna: W[n] = sin^2(pi*n/N)
        let w = HannWindow::new(8);
        assert_eq!(w.window.values.len(), 8);
        assert!(w.window.values[0].abs() < 1e-6);
        for (n, &v) in w.window.values.iter().enumerate() {
            let expected = (std::f32::consts::PI * n as f32 / 8.0).sin().powi(2);
            assert!((v - expected).abs() < 1e-6, "n={} got {:.6} expected {:.6}", n, v, expected);
        }
    }

    #[test]
    fn test_hamming_apply() {
        let signal = Array1::from_vec(vec![
            Complex::new(1.0, 0.0),
            Complex::new(2.0, 1.0),
            Complex::new(0.0, 1.0),
            Complex::new(1.0, -1.0),
        ]);
        let window = HammingWindow::new(4);
        let result = window.apply(&signal);
        assert_eq!(result.len(), 4);
        assert!(
            (result[0].re - signal[0].re * window.window.values[0]).abs() < 1e-6
        );
    }

    #[test]
    fn test_blackman_window_properties() {
        let w = BlackmanWindow::new(16);
        assert_eq!(w.window.values.len(), 16);
        for &v in &w.window.values {
            assert!(v >= 0.0 && v <= 1.0 + 1e-6);
        }
        for (n, &v) in w.window.values.iter().enumerate() {
            let n_f = n as f32;
            let expected = 7938.0 / 18608.0
                - (9240.0 / 18608.0) * (2.0 * std::f32::consts::PI * n_f / 16.0).cos()
                + (1430.0 / 18608.0) * (4.0 * std::f32::consts::PI * n_f / 16.0).cos();
            assert!((v - expected).abs() < 1e-6, "n={} got {:.6} expected {:.6}", n, v, expected);
        }
    }

    #[test]
    fn test_custom_window_apply() {
        let values = vec![0.1, 0.3, 0.6, 0.9, 1.0];
        let w = CustomWindow::new(values);
        let signal = Array1::from_vec(vec![Complex::new(1.0, 0.0); 5]);
        let result = w.apply(&signal);
        assert!((result[0].re - 0.1).abs() < 1e-6);
    }

    #[test]
    fn test_hamming_nonzero_endpoints() {
        let w = HammingWindow::new(8);
        assert!(w.window.values[0] > 0.05);
        assert!(w.window.values[7] > 0.05);
    }
}
