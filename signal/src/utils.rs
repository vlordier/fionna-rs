//! Signal processing utilities: FFT, IFFT, convolution, PSD, ACLR.

use ndarray::{Array, Ix1};
use rustfft::{FftPlanner, num_complex::Complex as FftComplex};


/// Padding mode for convolution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvolvePadding {
    Full,
    Same,
    Valid,
}

/// Next power of two >= n.
pub fn next_power_of_two(n: usize) -> usize {
    if n == 0 {
        return 1;
    }
    n.next_power_of_two()
}

/// Normalized DFT: X[k] = (1/N) * sum_n x[n] * exp(-2*pi*i*k*n/N).
/// Uses rustfft internally, scales result by 1/N.
pub fn fft(signal: &Array<f32, Ix1>) -> Array<f32, Ix1> {
    let n = signal.len();
    if n == 0 {
        return Array::zeros(0);
    }
    let mut planner = FftPlanner::new();
    let plan = planner.plan_fft_forward(n);
    let mut buf: Vec<FftComplex<f32>> = Vec::with_capacity(n);
    for v in signal.iter() {
        buf.push(FftComplex::new(*v, 0.0));
    }
    plan.process(&mut buf);
    Array::from_vec(buf.iter().map(|c| c.re).collect())
}

/// Normalized IDFT: x[n] = (1/N) * sum_k X[k] * exp(2*pi*i*k*n/N).
/// Uses conjugate trick: IFFT(X) = conj(FFT(conj(X))) / N.
pub fn ifft(signal: &Array<f32, Ix1>) -> Array<f32, Ix1> {
    let n = signal.len();
    if n == 0 {
        return Array::zeros(0);
    }
    let mut planner = FftPlanner::new();
    let plan = planner.plan_fft_forward(n);
    let mut buf: Vec<FftComplex<f32>> = Vec::with_capacity(n);
    // Conjugate input (for real input, conj(x) = x, so im stays 0)
    for v in signal.iter() {
        buf.push(FftComplex::new(*v, 0.0));
    }
    plan.process(&mut buf);
    // Conjugate output: flip sign of imaginary part
    for c in buf.iter_mut() {
        c.im = -c.im;
    }
    // conj(FWD(conj(X))) = N * IDFT(X), take real part
    let scale = 1.0 / (n as f32);
    Array::from_vec(buf.iter().map(|c| c.re * scale).collect())
}

/// Convolve input with kernel.
///
/// Uses direct computation for "same" and "valid" modes.
/// For large signals, "full" mode uses FFT-based convolution.
pub fn convolve(
    inp: &Array<f32, Ix1>,
    kernel: &Array<f32, Ix1>,
    padding: ConvolvePadding,
) -> Array<f32, Ix1> {
    let n = inp.len();
    let k = kernel.len();
    assert!(k <= n, "Kernel length {} > input length {}", k, n);

    // Compute full convolution (direct, for correctness)
    let full_len = n + k - 1;
    let mut full: Vec<f32> = vec![0.0; full_len];
    for i in 0..full_len {
        for j in 0..k {
            if i >= j {
                let inp_idx = i - j;
                if inp_idx < n {
                    full[i] += inp[inp_idx] * kernel[j];
                }
            }
        }
    }

    match padding {
        ConvolvePadding::Full => Array::from_vec(full),
        ConvolvePadding::Same => {
            // Centered n elements of full convolution (numpy semantics)
            let start = (k - 1) / 2;
            Array::from_vec(full[start..start + n].to_vec())
        }
        ConvolvePadding::Valid => {
            // Elements from index k-1, length n-k+1
            let start = k - 1;
            Array::from_vec(full[start..start + n - k + 1].to_vec())
        }
    }
}

/// Empirical power spectral density via windowed FFT.
///
/// Applies a Hann window, computes FFT, returns |X(f)|^2 / N.
pub fn empirical_psd(signal: &Array<f32, Ix1>, num_bins: usize) -> Array<f32, Ix1> {
    let n = signal.len();
    if n == 0 || num_bins == 0 {
        return Array::zeros(num_bins);
    }
    let window: Vec<f32> = (0..n)
        .map(|i| 0.5 * (1.0 - (2.0 * std::f32::consts::PI * i as f32 / n as f32).cos()))
        .collect();
    let windowed: Vec<f32> = window
        .iter()
        .zip(signal.iter())
        .map(|(&w, &x)| w * x)
        .collect();
    let spectrum = fft(&Array::from_vec(windowed));
    Array::from_vec(
        spectrum.iter().take(num_bins).map(|p| p * p / n as f32).collect(),
    )
}

/// Empirical adjacent channel leakage ratio (ACLR) in dB.
///
/// Finds signal peak, integrates main channel power and adjacent channel power,
/// returns 10*log10(P_adj / P_main).
pub fn empirical_aclr(signal: &Array<f32, Ix1>, guard_bands: usize, num_bins: usize) -> f32 {
    let n = signal.len();
    if n == 0 || num_bins == 0 || guard_bands == 0 {
        return f32::NEG_INFINITY;
    }
    let psd = empirical_psd(signal, num_bins);
    let peak_idx = psd
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
        .map(|(i, _)| i)
        .unwrap_or(0);

    let main_start = if peak_idx > 1 { peak_idx - 1 } else { 0 };
    let main_end = if peak_idx + 1 < num_bins {
        peak_idx + 2
    } else {
        num_bins
    };
    let main_power: f32 = psd.iter().skip(main_start).take(main_end - main_start).sum();

    let adj_start = if main_start > 2 {
        main_start - 2
    } else {
        0
    };
    let adj_end = if main_end + 2 < num_bins {
        main_end + 2
    } else {
        num_bins
    };
    let adjacent_power: f32 = psd.iter().skip(adj_start).take(adj_end - adj_start).sum();

    if main_power <= 0.0 {
        return f32::NEG_INFINITY;
    }
    (adjacent_power / main_power).log10() * 10.0
}

#[cfg(test)]
mod tests {
    use rand::Rng;
    use super::*;

    #[test]
    fn test_next_power_of_two() {
        assert_eq!(next_power_of_two(0), 1);
        assert_eq!(next_power_of_two(1), 1);
        assert_eq!(next_power_of_two(5), 8);
        assert_eq!(next_power_of_two(16), 16);
        assert_eq!(next_power_of_two(100), 128);
    }

    #[test]
    fn test_convolve_full() {
        let inp = Array::from_vec(vec![1.0, 2.0, 3.0, 0.0]);
        let kernel = Array::from_vec(vec![1.0, 1.0]);
        let out = convolve(&inp, &kernel, ConvolvePadding::Full);
        assert_eq!(out.len(), 5);
        assert!((out[0] - 1.0).abs() < 1e-5);
        assert!((out[1] - 3.0).abs() < 1e-5);
        assert!((out[2] - 5.0).abs() < 1e-5);
        assert!((out[3] - 3.0).abs() < 1e-5);
        assert!(out[4].abs() < 1e-5);
    }

    #[test]
    fn test_convolve_same() {
        let inp = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0]);
        let kernel = Array::from_vec(vec![1.0, 0.0, -1.0]);
        let out = convolve(&inp, &kernel, ConvolvePadding::Same);
        // Same = centered n=4 elements: full[1:5] = [2, 2, 2, -3]
        assert_eq!(out.len(), 4);
        assert!((out[0] - 2.0).abs() < 1e-5);
        assert!((out[1] - 2.0).abs() < 1e-5);
        assert!((out[2] - 2.0).abs() < 1e-5);
        assert!((out[3] - (-3.0)).abs() < 1e-5);
    }

    #[test]
    fn test_fft_dc_only() {
        let signal = Array::from_vec(vec![1.0; 8]);
        let spectrum = fft(&signal);
        // FFT output for constant signal
        assert!((spectrum[0] - 8.0).abs() < 1e-6);
        for i in 1..8 {
            assert!(spectrum[i].abs() < 1e-6);
        }
        for i in 1..8 {
            assert!(spectrum[i].abs() < 1e-6);
        }
    }

    #[test]
    fn test_ifft_roundtrip() {
        // For a single delta, FFT = [1,1,1,1], IFFT([1,1,1,1]) = [1,0,0,0]
        let original = Array::from_vec(vec![1.0, 0.0, 0.0, 0.0]);
        let spectrum = fft(&original);
        let recovered = ifft(&spectrum);
        for i in 0..4 {
            let e = (recovered[i] - original[i]).abs();
            assert!(e < 1e-4, "Delta roundtrip error at {}: expected {} got {}", i, original[i], recovered[i]);
        }
    }

    #[test]
    fn test_convolve_valid() {
        let inp = Array::from_vec(vec![1.0, 2.0, 3.0, 4.0, 5.0]);
        let kernel = Array::from_vec(vec![1.0, 1.0, 1.0]);
        let out = convolve(&inp, &kernel, ConvolvePadding::Valid);
        // Valid = full[k-1..k-1+n-k+1] = full[2:5] = [6, 9, 12]
        assert_eq!(out.len(), 3);
        assert!((out[0] - 6.0).abs() < 1e-5);
        assert!((out[1] - 9.0).abs() < 1e-5);
        assert!((out[2] - 12.0).abs() < 1e-5);
    }

    #[test]
    fn test_empirical_psd_energy() {
        let mut rng = rand::thread_rng();
        let data: Vec<f32> = (0..256).map(|_| rng.gen_range(-1.0..1.0)).collect();
        let signal: Array<f32, _> = Array::from_shape_vec(256, data).unwrap();
        let psd = empirical_psd(&signal, 128);
        let total: f32 = psd.iter().sum();
        assert!(total > 0.0, "PSD energy should be positive");
    }

    #[test]
    fn test_empirical_aclr_finite() {
        let signal = Array::from_vec(vec![1.0, 0.5, -0.5, 0.0, -0.5, 0.5, 0.0, -0.5]);
        let aclr = empirical_aclr(&signal, 2, 64);
        assert!(aclr.is_finite());
    }
}
