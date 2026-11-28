//! Reference implementations for correctness verification.

use rand::Rng;
use fionna_core::Complex;
pub use super::benchmarks::fft_radix2_inplace;

// ─── FFT verification ────────────────────────────────────────────────────────

/// Verify FFT against a naive DFT (O(n²) reference).
pub fn verify_fft_against_numpy(fft_size: usize) -> bool {
    let mut rng = rand::rng();
    let data: Vec<Complex> = (0..fft_size)
        .map(|_| Complex::new(rng.random(), rng.random()))
        .collect();

    // FFT implementation (normalized by 1/N)
    let mut fft_result = data.clone();
    fft_radix2_inplace(&mut fft_result);

    // Naive DFT: X[k] = Σ x[n] · e^{-2πi·n·k/N}
    let dft_result = dft_naive(&data, fft_size);
    // Normalize DFT by 1/sqrt(N) to match the unitary FFT
    let dft_normalized: Vec<Complex> = dft_result.iter()
        .map(|c| Complex::new(c.re / (fft_size as f32).sqrt(), c.im / (fft_size as f32).sqrt()))
        .collect();

    fft_result.iter().zip(dft_normalized.iter())
        .all(|(a, b)| (a.re - b.re).abs() < 1e-2 && (a.im - b.im).abs() < 1e-2)
}

/// Naive DFT: X[k] = Σ x[n] · e^{-2πi·n·k/N} (unnormalized).
fn dft_naive(x: &[Complex], n: usize) -> Vec<Complex> {
    (0..n).map(|k| {
        let mut sum = Complex::new(0.0, 0.0);
        for (n_idx, xn) in x.iter().enumerate() {
            let angle = -2.0 * std::f32::consts::PI * n_idx as f32 * k as f32 / n as f32;
            sum = sum + (*xn * Complex::new(angle.cos(), angle.sin()));
        }
        sum
    }).collect()
}

// ─── Complex operations verification ─────────────────────────────────────────

pub fn verify_complex_operations() -> bool {
    let a = Complex::new(1.0, 2.0);
    let b = Complex::new(3.0, 4.0);
    let c = Complex::new(-1.0, -1.0);

    // (a + b) * c == a * c + b * c
    let lhs = (a + b) * c;
    let rhs = a * c + b * c;
    (lhs.re - rhs.re).abs() < 1e-6 && (lhs.im - rhs.im).abs() < 1e-6
}

pub fn verify_complex_identity() -> bool {
    let z = Complex::new(5.0, 12.0);
    let prod = z * z.conj();
    (prod.re - 169.0).abs() < 1e-6 && prod.im.abs() < 1e-6
}

pub fn verify_complex_distributive() -> bool {
    let a = Complex::new(1.0, 2.0);
    let b = Complex::new(3.0, 4.0);
    let c = Complex::new(0.5, -0.5);
    let lhs = (a + b) * c;
    let rhs = a * c + b * c;
    (lhs.re - rhs.re).abs() < 1e-6 && (lhs.im - rhs.im).abs() < 1e-6
}

// ─── OFDM roundtrip verification ─────────────────────────────────────────────

/// Verify FFT(IFft(x)) = x.
///
/// Our fft_radix2_inplace implements a unitary FFT: X = DFT(x)/sqrt(N).
/// IFFT via conjugate trick: IFFT(x) = conj(FFT(conj(x))) (no scaling needed).
/// Roundtrip: IFFT(FFT(x)) = x.
pub fn verify_ofdm_roundtrip(fft_size: usize, _cp_length: usize) -> bool {
    assert!(fft_size.is_power_of_two());
    let mut rng = rand::rng();
    let mut data: Vec<Complex> = (0..fft_size)
        .map(|_| Complex::new(rng.random(), rng.random()))
        .collect();
    let original = data.clone();

    // Step 1: FFT(x) = DFT(x)/N
    fft_radix2_inplace(&mut data);

    // Step 2: IFFT(y) = conj(FFT(conj(y))) — no scaling needed for unitary FFT
    for z in data.iter_mut() { z.im = -z.im; }  // conj
    fft_radix2_inplace(&mut data);               // FFT(conj(y))
    for z in data.iter_mut() { z.im = -z.im; }

    println!("After IFFT+scale: {:?}", &data);
    println!("Original: {:?}", &original);
    data.iter().zip(original.iter())
        .all(|(a, b)| (a.re - b.re).abs() < 1e-3 && (a.im - b.im).abs() < 1e-3)
}

// ─── Channel statistical verification ─────────────────────────────────────────

pub fn verify_channel_consistency() -> bool {
    const N: usize = 100_000;
    let mut rng = rand::rng();

    // Generate CN(0,1) noise using Box-Muller
    let noise: Vec<Complex> = (0..N).map(|_| {
        let u1 = rng.random::<f32>().max(f32::EPSILON);
        let u2 = rng.random::<f32>();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 2.0 * std::f32::consts::PI * u2;
        Complex::new(r * theta.cos(), r * theta.sin())
    }).collect();

    let mean_re: f32 = noise.iter().map(|n| n.re).sum::<f32>() / N as f32;
    let mean_im: f32 = noise.iter().map(|n| n.im).sum::<f32>() / N as f32;

    // With N=100k, std dev of mean ≈ 1/sqrt(100k) ≈ 0.003
    // Tolerance of 0.05 is very generous
    let mean_ok = mean_re.abs() < 0.05 && mean_im.abs() < 0.05;

    let var_re: f32 = noise.iter().map(|n| (n.re - mean_re).powi(2)).sum::<f32>() / N as f32;
    let var_im: f32 = noise.iter().map(|n| (n.im - mean_im).powi(2)).sum::<f32>() / N as f32;
    let var_ok = (var_re - 1.0).abs() < 0.05 && (var_im - 1.0).abs() < 0.05;

    mean_ok && var_ok
}

// ─── Tests ────────────────────────────────────────────────────────────────────

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fft_vs_dft_size_4() { assert!(verify_fft_against_numpy(4)); }

    #[test]
    fn test_fft_vs_dft_size_8() { assert!(verify_fft_against_numpy(8)); }

    #[test]
    fn test_fft_vs_dft_size_16() { assert!(verify_fft_against_numpy(16)); }

    #[test]
    fn test_fft_vs_dft_size_1024() { assert!(verify_fft_against_numpy(1024)); }

    #[test]
    fn test_complex_operations() { assert!(verify_complex_operations()); }

    #[test]
    fn test_complex_identity() { assert!(verify_complex_identity()); }

    #[test]
    fn test_complex_distributive() { assert!(verify_complex_distributive()); }

    #[test]
    fn test_ofdm_roundtrip_8() { assert!(verify_ofdm_roundtrip(8, 2)); }

    #[test]
    fn test_ofdm_roundtrip_64() { assert!(verify_ofdm_roundtrip(64, 8)); }

    #[test]
    fn test_channel_consistency() { assert!(verify_channel_consistency()); }
}

#[test]
fn debug_roundtrip_4() {
    use rand::Rng;
    let mut rng = rand::rng();
    let mut data: Vec<Complex> = (0..4)
        .map(|_| Complex::new(rng.random(), rng.random()))
        .collect();
    let original = data.clone();
    
    // FFT
    fft_radix2_inplace(&mut data);
    
    // IFFT via conjugate trick: conj(FFT(conj(y))) — no scaling for unitary FFT
    for z in data.iter_mut() { z.im = -z.im; }  // conjugate
    fft_radix2_inplace(&mut data);               // FFT(conj)
    for z in data.iter_mut() { z.im = -z.im; }  // conjugate back
    
    assert!(data.iter().zip(original.iter()).all(|(a, b)| (a.re - b.re).abs() < 0.01 && (a.im - b.im).abs() < 0.01));
}
