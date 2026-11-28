//! OFDM modulator: frequency-domain grid → time-domain samples with CP.

use ndarray::{Array1, Array2};
use rustfft::{FftPlanner, num_complex::Complex as FftComplex};
use fionna_core::Complex;

/// Convert between `fionna_core::Complex` and `rustfft` complex.
#[inline]
fn to_fftc(c: Complex) -> FftComplex<f32> {
    FftComplex::new(c.re, c.im)
}

#[inline]
fn from_fftc(c: FftComplex<f32>) -> Complex {
    Complex::new(c.re, c.im)
}

/// Shift a frequency-domain grid by `n / 2` (even) to place the DC
/// subcarrier at position 0 — the inverse of `fftshift`.
/// Matches Sionna's `torch.fft.ifftshift` (numpy semantics).
fn ifftshift(x: &mut Vec<FftComplex<f32>>) {
    let n = x.len();
    let half = if n % 2 == 0 { n / 2 } else { (n + 1) / 2 };
    x.rotate_right(half);
}

/// Perform IFFT on a vector of complex samples, returning `Array1<Complex>`.
/// Uses conjugate trick: IFFT(x) = conj(FFT(conj(x))) / sqrt(N).
/// Matches Sionna's unitary normalization (1/sqrt(N)).
fn ifft_vec(input: &[FftComplex<f32>]) -> Vec<Complex> {
    let n = input.len();
    let mut planner = FftPlanner::<f32>::new();
    let plan = planner.plan_fft_forward(n);
    let mut buf: Vec<FftComplex<f32>> = input.iter().map(|c| FftComplex::new(c.re, -c.im)).collect();
    plan.process(&mut buf);
    let scale = 1.0 / (n as f32).sqrt();
    buf.into_iter().map(|c| from_fftc(FftComplex::new(c.re * scale, -c.im * scale))).collect()
}

/// Perform FFT on a vector of complex samples, returning `Array1<Complex>`.
fn fft_vec(input: &[FftComplex<f32>]) -> Vec<Complex> {
    let n = input.len();
    let mut planner = FftPlanner::<f32>::new();
    let plan = planner.plan_fft_forward(n);
    let mut buf: Vec<FftComplex<f32>> = input.iter().copied().collect();
    plan.process(&mut buf);
    buf.into_iter().map(from_fftc).collect()
}

/// OFDM modulator.
///
/// Input: `[num_symbols, fft_size]` frequency-domain grid.
/// Output: `[num_symbols * (fft_size + cp_length)]` time-domain signal.
pub struct OFDMModulator {
    pub cyclic_prefix_length: usize,
    pub fft_size: usize,
}

impl OFDMModulator {
    pub fn new(cyclic_prefix_length: usize, fft_size: usize) -> Self {
        Self {
            cyclic_prefix_length,
            fft_size,
        }
    }

    /// Modulate frequency grid to time-domain with uniform cyclic prefix.
    ///
    /// - `inputs`: shape `[num_symbols, fft_size]`
    /// - returns: shape `[num_symbols * (fft_size + cyclic_prefix_length)]`
    pub fn process(&self, inputs: &Array2<Complex>) -> Array1<Complex> {
        let num_symbols = inputs.nrows();
        let fft_size = self.fft_size;
        let cp_len = self.cyclic_prefix_length;
        let symbol_len = fft_size + cp_len;
        let mut out = Array1::<Complex>::zeros(num_symbols * symbol_len);

        for sym in 0..num_symbols {
            // Extract frequency-domain symbol
            let mut freq: Vec<FftComplex<f32>> = inputs
                .row(sym)
                .iter()
                .map(|&c| to_fftc(c))
                .collect();

            // Shift DC subcarrier to first position (Sionna: ifftshift)
            ifftshift(&mut freq);

            // IFFT
            let time = ifft_vec(&freq);

            // Prepend cyclic prefix (last cp_len samples)
            let cp_start = if cp_len > 0 && fft_size > cp_len {
                fft_size - cp_len
            } else {
                0
            };

            let base = sym * symbol_len;
            // CP part
            for j in 0..cp_len {
                out[base + j] = time[cp_start + j];
            }
            // Main symbol
            for j in 0..fft_size {
                out[base + cp_len + j] = time[j];
            }
        }

        out
    }

    /// Modulate with per-symbol cyclic prefix length.
    ///
    /// - `inputs`: shape `[num_symbols, fft_size]`
    /// - `cp_lengths`: per-symbol CP lengths, length `num_symbols`
    /// - returns: shape `[fft_size + sum(cp_lengths)]`
    pub fn process_per_symbol(
        &self,
        inputs: &Array2<Complex>,
        cp_lengths: &[usize],
    ) -> Array1<Complex> {
        let num_symbols = inputs.nrows();
        let fft_size = self.fft_size;
        let cp_total: usize = cp_lengths.iter().map(|&x| x as usize).sum();
        let total_len = inputs.nrows() * fft_size + cp_total;
        let mut out = Array1::<Complex>::zeros(total_len);

        let mut offset = 0;
        for sym in 0..num_symbols {
            let cp_len = cp_lengths[sym];
            let symbol_len = fft_size + cp_len;

            let mut freq: Vec<FftComplex<f32>> = inputs
                .row(sym)
                .iter()
                .map(|&c| to_fftc(c))
                .collect();

            // Shift DC subcarrier to first position (Sionna: ifftshift)
            ifftshift(&mut freq);

            let time = ifft_vec(&freq);

            let cp_start = if cp_len > 0 && fft_size > cp_len {
                fft_size - cp_len
            } else {
                0
            };

            // CP part
            for j in 0..cp_len {
                out[offset + j] = time[cp_start + j];
            }
            // Main symbol
            for j in 0..fft_size {
                out[offset + cp_len + j] = time[j];
            }

            offset += symbol_len;
        }

        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_modulate_basic() {
        let modulator = OFDMModulator::new(4, 16);
        let grid = Array2::from_shape_vec(
            (2, 16),
            (0..32).map(|i| Complex::new(i as f32, 0.0)).collect(),
        )
        .unwrap();
        let out = modulator.process(&grid);
        assert_eq!(out.len(), 2 * 20); // 2 symbols * (16 + 4)
    }

    #[test]
    fn test_modulate_per_symbol() {
        let modulator = OFDMModulator::new(0, 8);
        let grid = Array2::from_shape_vec(
            (3, 8),
            (0..24).map(|i| Complex::new(i as f32, i as f32 * 0.1)).collect(),
        )
        .unwrap();
        let cp_lengths = vec![2, 3, 1];
        let out = modulator.process_per_symbol(&grid, &cp_lengths);
        // Total: sum(fft_size + cp_len) = 10 + 11 + 9 = 30
        assert_eq!(out.len(), 30); // sum(8+2, 8+3, 8+1) = 30
    }

    #[test]
    fn test_modulate_zero_cp() {
        let modulator = OFDMModulator::new(0, 8);
        let grid = Array2::from_shape_vec(
            (2, 8),
            vec![Complex::new(1.0, 0.0); 16],
        )
        .unwrap();
        let out = modulator.process(&grid);
        assert_eq!(out.len(), 16); // 2 * 8
    }
}
