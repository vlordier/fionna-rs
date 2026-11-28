//! OFDM demodulator: time-domain samples with CP → frequency-domain grid.

use ndarray::{Array1, Array2};
use rustfft::{FftPlanner, num_complex::Complex as FftComplex};
use fionna_core::Complex;

#[inline]
fn to_fftc(c: Complex) -> FftComplex<f32> {
    FftComplex::new(c.re, c.im)
}

#[inline]
fn from_fftc(c: FftComplex<f32>) -> Complex {
    Complex::new(c.re, c.im)
}

/// Shift a frequency-domain grid by `n / 2` (even) to move the DC
/// subcarrier to the center — Sionna's `torch.fft.fftshift`.
fn fftshift(x: &mut Vec<Complex>) {
    let n = x.len();
    let half = if n % 2 == 0 { n / 2 } else { (n - 1) / 2 };
    x.rotate_right(half);
}

/// Perform FFT on a vector of complex samples.
/// Matches Sionna's unitary normalization (1/sqrt(N)).
fn fft_vec(input: &[FftComplex<f32>]) -> Vec<Complex> {
    let n = input.len();
    let mut buf: Vec<FftComplex<f32>> = input.iter().copied().collect();
    let mut planner = FftPlanner::<f32>::new();
    let plan = planner.plan_fft_forward(buf.len());
    plan.process(&mut buf);
    let scale = 1.0 / (n as f32).sqrt();
    buf.into_iter().map(|c| from_fftc(FftComplex::new(c.re * scale, c.im * scale))).collect()
}


/// Perform IFFT on a vector of complex samples, returning normalized results.
/// Uses conjugate trick: IFFT(x) = conj(FFT(conj(x))) / sqrt(N).
/// Matches Sionna's unitary normalization (1/sqrt(N)).
fn ifft_vec(input: &[FftComplex<f32>]) -> Vec<Complex> {
    let n = input.len();
    let mut planner = FftPlanner::<f32>::new();
    let plan = planner.plan_fft_forward(n);
    let buf: Vec<FftComplex<f32>> = input.iter().map(|c| FftComplex::new(c.re, -c.im)).collect();
    let mut buf = buf;
    plan.process(&mut buf);
    let scale = 1.0 / (n as f32).sqrt();
    buf.into_iter().map(|c| from_fftc(FftComplex::new(c.re * scale, -c.im * scale))).collect()
}

/// OFDM demodulator.
///
/// Input: `[num_symbols * (fft_size + cp_length)]` time-domain signal.
/// Output: `[num_symbols, fft_size]` frequency-domain grid.
pub struct OFDMDemodulator {
    pub cyclic_prefix_length: usize,
    pub fft_size: usize,
    /// Largest negative time lag of the discrete-time channel (must be <= 0).
    /// Phase-shift compensation: exp(-2*pi*i*l_min/fft_size*n) per subcarrier.
    pub l_min: i32,
}

impl OFDMDemodulator {
    pub fn new(cyclic_prefix_length: usize, fft_size: usize, l_min: i32) -> Self {
        assert!(l_min <= 0, "l_min must be nonpositive");
        Self {
            cyclic_prefix_length,
            fft_size,
            l_min,
        }
    }

    /// Phase-compensation rotation per subcarrier (Sionna:
    /// exp(i * (-2*pi*l_min/fft_size) * n)).
    fn phase_compensation(&self) -> Vec<Complex> {
        (0..self.fft_size)
            .map(|n| {
                let angle = -2.0 * std::f32::consts::PI * self.l_min as f32 / self.fft_size as f32 * n as f32;
                Complex::new(angle.cos(), angle.sin())
            })
            .collect()
    }

    /// Demodulate time-domain signal to frequency grid with uniform CP length.
    ///
    /// - `inputs`: shape `[num_symbols * (fft_size + cp_length)]`
    /// - returns: shape `[num_symbols, fft_size]`
    pub fn process(&self, inputs: &Array1<Complex>) -> Array2<Complex> {
        let fft_size = self.fft_size;
        let cp_len = self.cyclic_prefix_length;
        let symbol_len = fft_size + cp_len;
        let input_len = inputs.len();
        let num_symbols = input_len / symbol_len;

        let mut out = Array2::<Complex>::zeros((num_symbols, fft_size));

        for sym in 0..num_symbols {
            let base = sym * symbol_len;

            // Remove cyclic prefix
            let time: Vec<Complex> = (0..fft_size)
                .map(|i| inputs[base + cp_len + i])
                .collect();

            let freq: Vec<FftComplex<f32>> = time.iter().copied().map(to_fftc).collect();
            let mut freq_result = fft_vec(&freq);

            // Phase compensation (Sionna: applied right after FFT, before fftshift)
            let rot = self.phase_compensation();
            for j in 0..fft_size {
                let r = freq_result[j];
                let c = rot[j];
                freq_result[j] = Complex::new(
                    r.re * c.re - r.im * c.im,
                    r.re * c.im + r.im * c.re,
                );
            }

            // Shift DC subcarrier to the center (Sionna: fftshift)
            fftshift(&mut freq_result);

            for j in 0..fft_size {
                out[[sym, j]] = freq_result[j];
            }
        }

        out
    }

    /// Demodulate with per-symbol cyclic prefix length.
    ///
    /// - `inputs`: shape `[fft_size + sum(cp_lengths)]`
    /// - `cp_lengths`: per-symbol CP lengths
    /// - returns: shape `[num_symbols, fft_size]`
    pub fn process_per_symbol(
        &self,
        inputs: &Array1<Complex>,
        cp_lengths: &[usize],
    ) -> Array2<Complex> {
        let fft_size = self.fft_size;
        let num_symbols = cp_lengths.len();
        let mut out = Array2::<Complex>::zeros((num_symbols, fft_size));

        let mut offset = 0;
        for sym in 0..num_symbols {
            let cp_len = cp_lengths[sym];
            let symbol_len = fft_size + cp_len;

            // Remove cyclic prefix
            let time: Vec<Complex> = (0..fft_size)
                .map(|i| inputs[offset + cp_len + i])
                .collect();

            let freq: Vec<FftComplex<f32>> = time.iter().copied().map(to_fftc).collect();
            let mut freq_result = fft_vec(&freq);

            // Phase compensation (Sionna: applied right after FFT, before fftshift)
            let rot = self.phase_compensation();
            for j in 0..fft_size {
                let r = freq_result[j];
                let c = rot[j];
                freq_result[j] = Complex::new(
                    r.re * c.re - r.im * c.im,
                    r.re * c.im + r.im * c.re,
                );
            }

            // Shift DC subcarrier to the center (Sionna: fftshift)
            fftshift(&mut freq_result);

            for j in 0..fft_size {
                out[[sym, j]] = freq_result[j];
            }

            offset += symbol_len;
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use rand::Rng;
    use crate::OFDMModulator;
    use super::*;
    use crate::pilot_pattern::EmptyPilotPattern;
    

    #[test]
    fn test_demodulate_basic() {
        let demodulator = OFDMDemodulator::new(4, 16, 0);
        let time = Array1::from_vec(vec![Complex::new(1.0, 0.0); 40]);
        let grid = demodulator.process(&time);
        assert_eq!(grid.shape(), &[2, 16]); // 40 / 20 = 2
    }

    #[test]
    fn test_demodulate_per_symbol() {
        let demodulator = OFDMDemodulator::new(0, 8, 0);
        let time = Array1::from_vec(vec![Complex::new(1.0, 0.0); 30]);
        let cp_lengths = vec![2, 3, 1];
        let grid = demodulator.process_per_symbol(&time, &cp_lengths);
        assert_eq!(grid.shape(), &[3, 8]);
    }

    #[test]
    fn test_roundtrip() {
        let fft_size = 16;
        let cp_length = 4;
        let num_symbols = 3;
        let grid = Array2::from_shape_vec(
            (num_symbols, fft_size),
            (0..num_symbols * fft_size)
                .map(|i| Complex::new((i % 5) as f32, (i % 3) as f32 * 0.5))
                .collect(),
        )
        .unwrap();

        let modulator = OFDMModulator::new(cp_length, fft_size);
        let time = modulator.process(&grid);

        let demodulator = OFDMDemodulator::new(cp_length, fft_size, 0);
        let recovered = demodulator.process(&time);

        // Unitary normalization: roundtrip should be near-exact
        for s in 0..num_symbols {
            for c in 0..fft_size {
                assert!(
                    (recovered[[s, c]].re - grid[[s, c]].re).abs() < 1e-4,
                    "Re mismatch at [{},{}]: got {}, expected {}",
                    s,
                    c,
                    recovered[[s, c]].re,
                    grid[[s, c]].re
                );
                assert!(
                    (recovered[[s, c]].im - grid[[s, c]].im).abs() < 1e-4,
                    "IM mismatch at [{},{}]",
                    s,
                    c
                );
            }
        }
    }
}
