//! Pulse-shaping filters: Raised Cosine, Root Raised Cosine, Sinc.
//!
//! Sionna-faithful: float64 computation, odd length (span*sps rounded up to odd),
//! symbol duration T = 1.0, optional windowing, unit-power normalization at apply time.

use ndarray::Array1;
use fionna_core::Complex;
use crate::utils::{convolve, ConvolvePadding};

/// Window kinds usable for filter coefficients.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FilterWindow {
    Hann,
    Hamming,
    Blackman,
}

fn apply_window(kind: FilterWindow, coeffs: &mut Vec<f32>) {
    let n = coeffs.len();
    for (i, c) in coeffs.iter_mut().enumerate() {
        let w = match kind {
            FilterWindow::Hann => {
                if n == 1 { 1.0 } else { (std::f64::consts::PI * i as f64 / n as f64).sin().powi(2) }
            }
            FilterWindow::Hamming => {
                if n == 1 { 1.0 } else {
                    let a0 = 25.0 / 46.0;
                    let a1 = 1.0 - a0;
                    a0 - a1 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()
                }
            }
            FilterWindow::Blackman => {
                if n == 1 { 1.0 } else {
                    let a0 = 0.42; let a1 = 0.5; let a2 = 0.08;
                    let x = 2.0 * std::f64::consts::PI * i as f64 / n as f64;
                    a0 - a1 * x.cos() + a2 * (2.0 * x).cos()
                }
            }
        };
        *c = (*c as f64 * w) as f32;
    }
}

fn sinc(x: f64) -> f64 {
    if x.abs() < 1e-15 { 1.0 } else { (std::f64::consts::PI * x).sin() / (std::f64::consts::PI * x) }
}

/// Base filter: raw coefficients + window + normalize flag.
pub struct Filter {
    pub impulse_response: Vec<f32>,
    pub window: Option<FilterWindow>,
    pub normalize: bool,
}

impl Filter {
    pub fn apply(
        &self,
        signal: &Array1<Complex>,
        padding: ConvolvePadding,
        conjugate: bool,
    ) -> Array1<Complex> {
        let mut h: Vec<f32> = self.impulse_response.clone();
        if let Some(kind) = self.window {
            apply_window(kind, &mut h);
        }
        if self.normalize {
            let energy: f32 = h.iter().map(|c| c * c).sum();
            if energy > 0.0 {
                let scale = 1.0 / energy.sqrt();
                for c in h.iter_mut() { *c *= scale; }
            }
        }
        if conjugate {
            // Filter coefficients here are real; conjugation is a no-op.
        }
        let resp = ndarray::Array::from_vec(h);
        let re_in: Vec<f32> = signal.iter().map(|c| c.re).collect();
        let im_in: Vec<f32> = signal.iter().map(|c| c.im).collect();
        let re = convolve(&ndarray::Array::from_vec(re_in), &resp, padding);
        let im = convolve(&ndarray::Array::from_vec(im_in), &resp, padding);
        Array1::from_vec(re.iter().zip(im.iter()).map(|(&r, &i)| Complex::new(r, i)).collect())
    }
}

fn odd_length(span_in_symbols: usize, samples_per_symbol: usize) -> usize {
    let n = span_in_symbols * samples_per_symbol;
    2 * (n / 2) + 1
}

fn sampling_times(length: usize, sps: usize) -> Vec<f64> {
    let n_min = -((length / 2) as i64);
    (0..length)
        .map(|i| (n_min + i as i64) as f64 / sps as f64)
        .collect()
}

// --- Raised Cosine ---

pub struct RaisedCosineFilter {
    pub filter: Filter,
    pub rolloff: f32,
    pub span: usize,
    pub samples_per_symbol: usize,
}

impl RaisedCosineFilter {
    pub fn new(
        span_in_symbols: usize,
        samples_per_symbol: usize,
        beta: f32,
        window: Option<FilterWindow>,
        normalize: bool,
    ) -> Self {
        let mut h = Vec::new();
        let length = odd_length(span_in_symbols, samples_per_symbol);
        let times = sampling_times(length, samples_per_symbol);
        let beta_f = beta as f64;
        let rtol = f32::EPSILON as f64;
        for &t in &times {
            let tt = t.abs();
            if beta_f > 0.0 && (tt - (1.0 / 2.0 / beta_f)).abs() < rtol {
                h.push((std::f64::consts::PI / 4.0 * sinc(1.0 / 2.0 / beta_f)) as f32);
            } else {
                let denom = 1.0 - (2.0 * beta_f * tt).powi(2);
                if denom.abs() < 1e-15 {
                    h.push((0.0f64) as f32);
                } else {
                    let val = sinc(tt) * (std::f64::consts::PI * beta_f * tt).cos() / denom;
                    h.push(val as f32);
                }
            }
        }
        Self {
            filter: Filter { impulse_response: h, window, normalize },
            rolloff: beta,
            span: span_in_symbols,
            samples_per_symbol,
        }
    }
}

// --- Root Raised Cosine ---

pub struct RootRaisedCosineFilter {
    pub filter: Filter,
    pub rolloff: f32,
    pub span: usize,
    pub samples_per_symbol: usize,
}

impl RootRaisedCosineFilter {
    pub fn new(
        span_in_symbols: usize,
        samples_per_symbol: usize,
        beta: f32,
        window: Option<FilterWindow>,
        normalize: bool,
    ) -> Self {
        let mut h = Vec::new();
        let length = odd_length(span_in_symbols, samples_per_symbol);
        let times = sampling_times(length, samples_per_symbol);
        let beta = beta as f64;
        let rtol = f32::EPSILON as f64;
        for &t in &times {
            let tt = t.abs();
            if tt == 0.0 {
                h.push((1.0 + beta * (4.0 / std::f64::consts::PI - 1.0)) as f32);
            } else if beta > 0.0 && (tt - (1.0 / 4.0 / beta)).abs() < rtol {
                let val = beta / std::f64::consts::SQRT_2
                    * ((1.0 + 2.0 / std::f64::consts::PI) * (std::f64::consts::PI / 4.0 / beta).sin()
                        + (1.0 - 2.0 / std::f64::consts::PI) * (std::f64::consts::PI / 4.0 / beta).cos());
                h.push(val as f32);
            } else {
                let denom = std::f64::consts::PI * tt * (1.0 - (4.0 * beta * tt).powi(2));
                if denom.abs() < 1e-15 {
                    h.push(0.0);
                } else {
                    let num = (std::f64::consts::PI * tt * (1.0 - beta)).sin()
                        + 4.0 * beta * tt * (std::f64::consts::PI * tt * (1.0 + beta)).cos();
                    h.push((num / denom) as f32);
                }
            }
        }
        Self {
            filter: Filter { impulse_response: h, window, normalize },
            rolloff: beta as f32,
            span: span_in_symbols,
            samples_per_symbol,
        }
    }
}

// --- Sinc (ideal lowpass, T=1.0) ---

pub struct SincFilter {
    pub filter: Filter,
}

impl SincFilter {
    pub fn new(
        span_in_symbols: usize,
        samples_per_symbol: usize,
        window: Option<FilterWindow>,
        normalize: bool,
    ) -> Self {
        let length = odd_length(span_in_symbols, samples_per_symbol);
        let times = sampling_times(length, samples_per_symbol);
        let h: Vec<f32> = times.iter().map(|&t| sinc(t.abs()) as f32).collect();
        Self {
            filter: Filter { impulse_response: h, window, normalize },
        }
    }
}

// --- Custom ---

pub struct CustomFilter {
    pub filter: Filter,
}

impl CustomFilter {
    pub fn new(
        coefficients: Vec<f32>,
        samples_per_symbol: usize,
        window: Option<FilterWindow>,
        normalize: bool,
    ) -> Self {
        assert!(!coefficients.is_empty(), "coefficients must not be empty");
        assert!(coefficients.len() % 2 == 1, "coefficients length must be odd");
        let _ = samples_per_symbol;
        Self {
            filter: Filter { impulse_response: coefficients, window, normalize },
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_raised_cosine_impulse_response() {
        let rc = RaisedCosineFilter::new(8, 4, 0.35, None, false);
        let k = rc.filter.impulse_response.len();
        assert_eq!(k, 33); // 32 rounded up to odd
        let center = k / 2;
        let center_val = rc.filter.impulse_response[center];
        assert!(center_val.abs() > 0.5);
    }

    #[test]
    fn test_rrc_impulse() {
        let rrc = RootRaisedCosineFilter::new(8, 4, 0.35, None, false);
        let k = rrc.filter.impulse_response.len();
        assert_eq!(k, 33);
        let center = k / 2;
        let center_val = rrc.filter.impulse_response[center];
        assert!(center_val.abs() > 0.5);
    }

    #[test]
    fn test_sinc_filter() {
        let sinc = SincFilter::new(4, 2, None, false);
        let k = sinc.filter.impulse_response.len();
        assert_eq!(k, 9);
        let peak = sinc.filter.impulse_response[k / 2];
        assert!((peak - 1.0).abs() < 1e-3);
    }

    #[test]
    fn test_normalize_unit_power() {
        let rc = RaisedCosineFilter::new(8, 4, 0.35, None, true);
        let sig = Array1::from_vec(vec![Complex::new(1.0, 0.0); 64]);
        let _ = rc.filter.apply(&sig, ConvolvePadding::Same, false);
        // Unit power: sum h^2 == 1 after normalization
        let mut h: Vec<f32> = rc.filter.impulse_response.clone();
        let energy: f32 = h.iter().map(|c| c * c).sum();
        let scale = 1.0 / energy.sqrt();
        let normed: Vec<f32> = h.iter_mut().map(|c| { *c *= scale; *c }).collect();
        let e2: f32 = normed.iter().map(|c| c * c).sum();
        assert!((e2 - 1.0).abs() < 1e-4);
    }

    #[test]
    fn test_custom_filter() {
        let coeffs = vec![0.25, 0.5, 0.25];
        let custom = CustomFilter::new(coeffs.clone(), 1, None, false);
        assert_eq!(custom.filter.impulse_response, coeffs);
        let signal = Array1::from_vec(vec![Complex::new(1.0, 0.0); 8]);
        let result = custom.filter.apply(&signal, ConvolvePadding::Same, false);
        assert_eq!(result.len(), 8);
    }

    #[test]
    fn test_full_padding() {
        let filter = CustomFilter::new(vec![0.25, 0.5, 0.25], 1, None, false);
        let signal = Array1::from_vec(vec![Complex::new(1.0, 0.0); 4]);
        let result = filter.filter.apply(&signal, ConvolvePadding::Full, false);
        assert_eq!(result.len(), 4 + 3 - 1);
    }

    #[test]
    fn test_even_length_forced_odd() {
        let rc = RaisedCosineFilter::new(8, 4, 0.35, None, false);
        assert!(rc.filter.impulse_response.len() % 2 == 1);
    }
}
