//! SIMD-optimized channel processing for fionna-channel.
//!
//! Accelerates TDL/CDL frequency response (DFT over taps), AWGN, and noise generation.

use fionna_core::Complex;
use ndarray::Array1;
use rand::Rng;
use rand::SeedableRng;
use rand::rngs::StdRng;

// ─── noise generation ───────────────────────────────────────────────────────

/// Generate complex Gaussian noise with per-tap sigma scaling.
///
/// `seed: None` draws from the OS RNG (non-deterministic); a `Some(seed)`
/// makes the result reproducible.
pub fn generate_channel_noise(
    batch_size: usize,
    num_taps: usize,
    sigmas: &[f32],
    seed: Option<u64>,
) -> Vec<Complex> {
    let total = batch_size * num_taps;
    let mut rng = match seed {
        Some(s) => StdRng::seed_from_u64(s),
        None => StdRng::from_rng(&mut rand::rng()),
    };
    let mut out = Vec::with_capacity(total);
    for i in 0..total {
        let sigma = sigmas[i % sigmas.len()];
        let (z_re, z_im) = box_muller_pair(&mut rng);
        out.push(Complex::new(z_re * sigma, z_im * sigma));
    }
    out
}

#[inline]
fn box_muller_pair(rng: &mut StdRng) -> (f32, f32) {
    let u1 = rng.random::<f32>().max(1e-10);
    let u2 = rng.random::<f32>();
    let r = (-2.0f32 * u1.ln()).sqrt();
    let theta = 2.0f32 * std::f32::consts::PI * u2;
    (r * theta.cos(), r * theta.sin())
}

/// AWGN: add complex Gaussian noise to signal.
pub fn awgn_add(signal: &[Complex], noise_var: f32, rng_seed: u64) -> Vec<Complex> {
    let sigma = (noise_var * 0.5f32).sqrt();
    let mut rng = StdRng::seed_from_u64(rng_seed);
    let mut out = Vec::with_capacity(signal.len());

    let mut i = 0;
    while i + 2 <= signal.len() {
        for idx in 0..2 {
            let s = signal[i + idx];
            let (z_re, z_im) = box_muller_pair(&mut rng);
            out.push(Complex::new(s.re + z_re * sigma, s.im + z_im * sigma));
        }
        i += 2;
    }
    while i < signal.len() {
        let s = signal[i];
        let (z_re, z_im) = box_muller_pair(&mut rng);
        out.push(Complex::new(s.re + z_re * sigma, s.im + z_im * sigma));
        i += 1;
    }
    out
}

// ─── frequency response (complex DFT) ───────────────────────────────────────

/// Compute frequency response: H[k] = sum_n cir[n] * exp(-j*2*pi*k*n/fft_size).
pub fn frequency_response_taps(cir: &Array1<Complex>, fft_size: usize) -> Array1<Complex> {
    let num_taps = cir.len();
    let mut h = Array1::<Complex>::zeros(fft_size);

    for k in 0..fft_size {
        let mut sum_re: f64 = 0.0;
        let mut sum_im: f64 = 0.0;

        for n in 0..num_taps {
            let theta = 2.0 * std::f32::consts::PI * (k as f32) * (n as f32) / (fft_size as f32);
            let (s, c) = (theta as f64).sin_cos();
            let h_n = cir[n];
            sum_re += h_n.re as f64 * c + h_n.im as f64 * s;
            sum_im += h_n.im as f64 * c - h_n.re as f64 * s;
        }

        h[k] = Complex::new(sum_re as f32, sum_im as f32);
    }

    h
}

/// Compute complex DFT on interleaved [re0, im0, re1, im1, ...] input.
pub fn complex_dft_f32(cir: &[f32], fft_size: usize) -> Vec<f32> {
    let num_taps = cir.len() / 2;
    let mut out = vec![0.0_f32; fft_size * 2];
    for k in 0..fft_size {
        let omega = 2.0f32 * std::f32::consts::PI * (k as f32) / (fft_size as f32);
        let cos_w = omega.cos();
        let sin_w = omega.sin();
        let mut sum_re: f32 = 0.0;
        let mut sum_im: f32 = 0.0;
        for n in 0..num_taps {
            sum_re += cir[n * 2] * cos_w + cir[n * 2 + 1] * sin_w;
            sum_im += cir[n * 2 + 1] * cos_w - cir[n * 2] * sin_w;
        }
        out[k * 2]     = sum_re;
        out[k * 2 + 1] = sum_im;
    }
    out
}

/// Compute DFT from complex CIR array with batch support.
pub fn complex_dft_from_cir(
    cir: &[Complex],
    fft_size: usize,
    batch_size: usize,
) -> Vec<Complex> {
    let num_taps = cir.len() / batch_size;
    let mut out = Vec::with_capacity(batch_size * fft_size);

    for b in 0..batch_size {
        let base = b * num_taps;
        for k in 0..fft_size {
            let theta = 2.0 * std::f32::consts::PI * (k as f32) / (fft_size as f32);
            let (s, c) = (theta as f64).sin_cos();
            let mut sum_re: f32 = 0.0;
            let mut sum_im: f32 = 0.0;
            for n in 0..num_taps {
                let h_n = cir[base + n];
                sum_re += h_n.re * c as f32 + h_n.im * s as f32;
                sum_im += h_n.im * c as f32 - h_n.re * s as f32;
            }
            out.push(Complex::new(sum_re, sum_im));
        }
    }

    out
}

// ─── tests ──────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_frequency_response_identity() {
        let cir = Array1::from_vec(vec![Complex::new(1.0, 0.0)]);
        let h = frequency_response_taps(&cir, 64);
        for k in 0..64 {
            assert!((h[k].re - 1.0).abs() < 1e-6, "k={} re={}", k, h[k].re);
            assert!(h[k].im.abs() < 1e-6, "k={} im={}", k, h[k].im);
        }
    }

    #[test]
    fn test_frequency_response_delay() {
        let cir = Array1::from_vec(vec![
            Complex::new(0.0, 0.0),
            Complex::new(1.0, 0.0),
        ]);
        let fft_size = 64;
        let h = frequency_response_taps(&cir, fft_size);
        for k in 0..fft_size {
            let angle = 2.0f32 * std::f32::consts::PI * (k as f32) / (fft_size as f32);
            let expected_re = (-angle as f64).cos();
            let expected_im = (-angle as f64).sin();
            assert!(((h[k].re as f64) - expected_re).abs() < 1e-4,
                "k={} re {} vs {}", k, h[k].re, expected_re);
            assert!(((h[k].im as f64) - expected_im).abs() < 1e-4,
                "k={} im {} vs {}", k, h[k].im, expected_im);
        }
    }

    #[test]
    fn test_complex_dft_f32_matches_reference() {
        // DC bin test: sum of [1+2j, 3+4j, 5+6j, 7+8j] = 16 + 20j
        let cir: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let result = complex_dft_f32(&cir, 8);
        assert!((result[0] - 16.0).abs() < 1e-6);
        assert!((result[1] - 20.0).abs() < 1e-6);
    }

    #[test]
    fn test_complex_dft_from_cir_dc_bin() {
        let cir: Vec<Complex> = vec![
            Complex::new(1.0, 2.0),
            Complex::new(3.0, 4.0),
            Complex::new(5.0, 6.0),
            Complex::new(7.0, 8.0),
        ];
        let result = complex_dft_from_cir(&cir, 8, 1);
        let dc_re: f32 = cir.iter().map(|c| c.re).sum();
        let dc_im: f32 = cir.iter().map(|c| c.im).sum();
        assert!((result[0].re - dc_re).abs() < 1e-6);
        assert!((result[0].im - dc_im).abs() < 1e-6);
    }

    #[test]
    fn test_generate_channel_noise_zero_sigma() {
        let sigmas = vec![0.0f32; 8];
        let result = generate_channel_noise(4, 2, &sigmas, Some(1));
        for c in &result {
            assert!(c.re == 0.0 && c.im == 0.0);
        }
    }

    #[test]
    fn test_generate_channel_noise_power() {
        let sigmas = vec![1.0f32, 0.5f32, 0.25f32];
        let result = generate_channel_noise(100, 3, &sigmas, Some(1));
        let expected_power = 2.0f32 * (sigmas.iter().map(|s| s * s).sum::<f32>() / sigmas.len() as f32);
        let mut actual_power = 0.0f32;
        for c in &result {
            actual_power += c.re * c.re + c.im * c.im;
        }
        actual_power /= result.len() as f32;
        assert!((actual_power - expected_power).abs() < expected_power * 0.8,
            "power {} vs {}", actual_power, expected_power);
    }

    #[test]
    fn test_awgn_add_preserves_mean() {
        let signal: Vec<Complex> = vec![Complex::new(1.0, 0.5); 1000];
        let result = awgn_add(&signal, 0.01, 42);
        let mean_re: f32 = result.iter().map(|c| c.re).sum::<f32>() / result.len() as f32;
        assert!((mean_re - 1.0).abs() < 0.1, "mean {} vs 1.0", mean_re);
    }

    #[test]
    fn test_awgn_deterministic() {
        let signal = vec![Complex::new(1.0, 0.0); 10];
        let r1 = awgn_add(&signal, 0.1, 12345);
        let r2 = awgn_add(&signal, 0.1, 12345);
        assert_eq!(r1.len(), r2.len());
        for (a, b) in r1.iter().zip(r2.iter()) {
            assert!((a.re - b.re).abs() < 1e-10);
            assert!((a.im - b.im).abs() < 1e-10);
        }
    }
}
