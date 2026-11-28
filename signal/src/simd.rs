//! Portable SIMD acceleration for signal processing hot paths.
//!
//! Uses architecture-specific intrinsics:
//! - aarch64: ARM NEON (64-bit)
//! - x86_64: SSE4.2 / AVX2
//! Falls back to scalar operations when SIMD is unavailable.

/// SIMD element-wise multiply: out[i] = a[i] * b[i].
#[inline]
pub fn simd_mul(a: &[f32], b: &[f32], out: &mut [f32]) {
    let len = a.len();
    assert_eq!(b.len(), len);
    assert_eq!(out.len(), len);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut i = 0;
        while i + 4 <= len {
            let va = vld1q_f32(a[i..].as_ptr());
            let vb = vld1q_f32(b[i..].as_ptr());
            let vr = vmulq_f32(va, vb);
            vst1q_f32(out[i..].as_mut_ptr(), vr);
            i += 4;
        }
        while i < len {
            out[i] = a[i] * b[i];
            i += 1;
        }
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let mut i = 0;
        if is_x86_feature_detected!("avx2") {
            while i + 8 <= len {
                let va = _mm256_loadu_ps(&a[i]);
                let vb = _mm256_loadu_ps(&b[i]);
                let vr = _mm256_mul_ps(va, vb);
                _mm256_storeu_ps(&mut out[i], vr);
                i += 8;
            }
        }
        while i + 4 <= len {
            let va = _mm_loadu_ps(&a[i]);
            let vb = _mm_loadu_ps(&b[i]);
            let vr = _mm_mul_ps(va, vb);
            _mm_storeu_ps(&mut out[i], vr);
            i += 4;
        }
        while i < len {
            out[i] = a[i] * b[i];
            i += 1;
        }
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        for i in 0..len {
            out[i] = a[i] * b[i];
        }
    }
}

/// SIMD dot product: sum(a[i] * b[i]) for chunks.
#[inline]
pub fn dot_product_vec(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len();
    assert_eq!(b.len(), len);

    #[cfg(target_arch = "aarch64")]
    unsafe {
        use std::arch::aarch64::*;
        let mut sum = vdupq_n_f32(0.0);
        let mut i = 0;
        while i + 4 <= len {
            let va = vld1q_f32(a[i..].as_ptr());
            let vb = vld1q_f32(b[i..].as_ptr());
            sum = vaddq_f32(sum, vmulq_f32(va, vb));
            i += 4;
        }
        let mut acc: [f32; 4] = [0.0; 4];
        vst1q_f32(acc.as_mut_ptr(), sum);
        let mut result = acc[0] + acc[1] + acc[2] + acc[3];
        for k in i..len {
            result += a[k] * b[k];
        }
        result
    }

    #[cfg(target_arch = "x86_64")]
    unsafe {
        use std::arch::x86_64::*;
        let mut sum = _mm256_setzero_ps();
        let mut i = 0;
        if is_x86_feature_detected!("avx2") {
            while i + 8 <= len {
                let va = _mm256_loadu_ps(&a[i]);
                let vb = _mm256_loadu_ps(&b[i]);
                sum = _mm256_add_ps(sum, _mm256_mul_ps(va, vb));
                i += 8;
            }
        } else {
            while i + 4 <= len {
                let va = _mm_loadu_ps(&a[i]);
                let vb = _mm_loadu_ps(&b[i]);
                sum = _mm_add_ps(sum, _mm_mul_ps(va, vb));
                i += 4;
            }
        }
        let lo = _mm256_extractf128_ps(sum, 0);
        let hi = _mm256_extractf128_ps(sum, 1);
        let total = _mm_add_ps(lo, hi);
        let mut result = _mm_cvtss_f32(total);
        let v: [f32; 4] = std::mem::transmute(total);
        for k in 0..4 {
            result += v[k];
        }
        for k in i..len {
            result += a[k] * b[k];
        }
        result
    }

    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
    }
}

/// Window apply using SIMD: real and imaginary halves of signal, shared window.
/// signal is [real_part..., im_part...] with each half matching window length.
pub fn window_apply(signal: &[f32], window: &[f32], out: &mut [f32]) {
    let half = signal.len() / 2;
    assert_eq!(window.len(), half);
    assert_eq!(out.len(), signal.len());

    simd_mul(&signal[..half], window, &mut out[..half]);
    simd_mul(&signal[half..], window, &mut out[half..]);
}

/// Convolve using SIMD dot product: y[i] = sum(inp[i-j] * kern[j]).
pub fn convolve_simd(input: &[f32], kernel: &[f32], padding_mode: usize) -> Vec<f32> {
    let n = input.len();
    let k = kernel.len();
    let full_len = n + k - 1;
    let mut full = vec![0.0f32; full_len];

    for i in 0..full_len {
        // j range: max(0, i-n+1) to min(i, k-1)
        let j_start = i.saturating_sub(n - 1);
        let j_end = if i < k { i } else { k - 1 };
        let count = if j_end >= j_start { j_end - j_start + 1 } else { 0 };

        if count == 0 { continue; }

        // Input window: [i-j_end .. i-j_start]
        let inp_start = i - j_end;
        // Kernel reversed: kern[j_end], kern[j_end-1], ..., kern[j_start]
        let kernel_reversed: Vec<f32> = (0..count).map(|m| kernel[j_end - m]).collect();

        let input_slice = &input[inp_start..inp_start + count];
        full[i] = dot_product_vec(input_slice, &kernel_reversed);
    }

    match padding_mode {
        0 => full, // Full
        1 => full[full_len - n..].to_vec(), // Same: last n elements
        2 => full[full_len - (n - k + 1)..].to_vec(), // Valid: last (n-k+1) elements
        _ => full,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dot_product_match_scalar() {
        let a: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let b: Vec<f32> = (0..100).map(|i| (i * 3) as f32).collect();
        let simd_result = dot_product_vec(&a, &b);
        let scalar_result: f32 = a.iter().zip(b.iter()).map(|(x, y)| x * y).sum();
        assert!((simd_result - scalar_result).abs() < 1e-4);
    }

    #[test]
    fn test_simd_mul_match_scalar() {
        let a: Vec<f32> = (0..16).map(|f| f as f32).collect();
        let b: Vec<f32> = (0..16).map(|f| (f as f32) * 0.1).collect();
        let mut out = vec![0.0f32; 16];
        simd_mul(&a, &b, &mut out);

        for i in 0..16 {
            let expected = a[i] * b[i];
            assert!((out[i] - expected).abs() < 1e-4, "at {}: {} vs {}", i, out[i], expected);
        }
    }

    #[test]
    fn test_window_apply_basic() {
        let signal: Vec<f32> = (0..8).map(|f| f as f32).collect();
        let window: Vec<f32> = (0..4).map(|f| (f as f32) * 0.1 + 0.5).collect();
        let mut out = vec![0.0f32; 8];
        window_apply(&signal, &window, &mut out);

        for i in 0..4 {
            let expected = signal[i] * window[i];
            assert!((out[i] - expected).abs() < 1e-4);
        }
        for i in 0..4 {
            let expected = signal[4 + i] * window[i];
            assert!((out[4 + i] - expected).abs() < 1e-4);
        }
    }

    #[test]
    fn test_convolve_simd_full() {
        let inp = vec![1.0, 2.0, 3.0, 4.0];
        let kern = vec![1.0, 2.0];
        let result = convolve_simd(&inp, &kern, 0);
        let expected = vec![1.0, 4.0, 7.0, 10.0, 8.0];
        for (r, e) in result.iter().zip(expected.iter()) {
            assert!((r - e).abs() < 1e-6);
        }
    }

    #[test]
    fn test_convolve_simd_same() {
        let inp = vec![1.0, 2.0, 3.0, 4.0];
        let kern = vec![1.0, 2.0];
        let result = convolve_simd(&inp, &kern, 1);
        let expected = vec![4.0, 7.0, 10.0, 8.0];
        for (r, e) in result.iter().zip(expected.iter()) {
            assert!((r - e).abs() < 1e-6);
        }
    }

    #[test]
    fn test_convolve_simd_valid() {
        let inp = vec![1.0, 2.0, 3.0, 4.0];
        let kern = vec![1.0, 2.0];
        let result = convolve_simd(&inp, &kern, 2);
        let expected = vec![7.0, 10.0, 8.0];
        for (r, e) in result.iter().zip(expected.iter()) {
            assert!((r - e).abs() < 1e-6);
        }
    }
}
