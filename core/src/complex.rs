//! Complex number type with power/phase decomposition.
//!
//! Mirrors sionna's use of `np.complex64` / `torch.complex64` for all PHY math.
//! Single precision is the default and only mode in this crate.

use std::fmt;
use std::ops::{Add, Sub, Mul, Div};

use bytemuck::{Pod, Zeroable};
use ndarray::{Array, ArrayView, ShapeBuilder};
use num_traits::Zero;
use rand_distr::{Distribution, Normal};

/// Complex number in single precision (maps to `np.complex64` / `torch.complex64`).
#[derive(Clone, Copy, PartialEq, Pod, Zeroable, Default)]
#[repr(C)]
pub struct Complex {
    pub re: f32,
    pub im: f32,
}


impl Complex {
    /// Create a new complex number.
    #[inline]
    #[must_use]
    pub const fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    /// Magnitude (absolute value).
    #[inline]
    #[must_use]
    pub fn abs(self) -> f32 {
        (self.re * self.re + self.im * self.im).sqrt()
    }

    /// Power (|z|^2), avoids the sqrt for efficiency.
    #[inline]
    #[must_use]
    pub fn abs2(self) -> f32 {
        self.re * self.re + self.im * self.im
    }

    /// Phase (argument) in [-pi, pi].
    #[inline]
    #[must_use]
    pub fn arg(self) -> f32 {
        self.im.atan2(self.re)
    }

    /// Conjugate.
    #[inline]
    #[must_use]
    pub fn conj(self) -> Self {
        Self::new(self.re, -self.im)
    }

    /// Reciprocal: 1/z = conj(z) / |z|^2.
    #[inline]
    #[must_use]
    pub fn recip(self) -> Self {
        let s = self.re * self.re + self.im * self.im;
        debug_assert!(s > 0.0, "reciprocal of zero");
        Self::new(self.re / s, -self.im / s)
    }

    /// Check if finite (no NaN/Inf).
    #[inline]
    #[must_use]
    pub fn is_finite(self) -> bool {
        self.re.is_finite() && self.im.is_finite()
    }

    /// Convert dBm to linear power (mW), then to complex amplitude assuming
    /// a unit resistance. `p_dbm` is in dBm, returns the complex amplitude
    /// whose power equals `10^(p_dbm/10) mW`.
    #[inline]
    #[must_use]
    pub fn from_dbm(p_dbm: f32) -> Self {
        // p_linear = 10^(p_dbm/10) in mW
        // For a complex baseband signal, power = |h|^2
        // So |h| = sqrt(10^(p_dbm/10) / 1000)  (convert mW to W, assume 1 Ohm)
        let p_w = 10.0_f32.powf(p_dbm / 10.0) / 1000.0;
        Self::new(p_w.sqrt(), 0.0)
    }

    /// Convert linear power (W) to dBm.
    #[inline]
    #[must_use]
    pub fn to_dbm(self) -> f32 {
        10.0 * (self.abs2() * 1000.0).log10()
    }
}

impl Zero for Complex {
    fn is_zero(&self) -> bool {
        self.re == 0.0 && self.im == 0.0
    }
    fn zero() -> Self {
        Complex::new(0.0, 0.0)
    }
    fn set_zero(&mut self) {
        self.re = 0.0;
        self.im = 0.0;
    }
}

impl fmt::Debug for Complex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.im >= 0.0 {
            write!(f, "{}+{}j", self.re, self.im)
        } else {
            write!(f, "{}{}j", self.re, self.im)
        }
    }
}

impl fmt::Display for Complex {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:9.5e}{:+9.5e}j", self.re, self.im)
    }
}

// ─── Arithmetic ───────────────────────────────────────────────────────────────

impl Add for Complex {
    type Output = Self;
    #[inline]
    fn add(self, rhs: Self) -> Self {
        Self::new(self.re + rhs.re, self.im + rhs.im)
    }
}

impl Sub for Complex {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: Self) -> Self {
        Self::new(self.re - rhs.re, self.im - rhs.im)
    }
}

impl Mul for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: Self) -> Self {
        // Standard complex multiplication
        Self::new(
            self.re * rhs.re - self.im * rhs.im,
            self.re * rhs.im + self.im * rhs.re,
        )
    }
}

impl Div for Complex {
    type Output = Self;
    #[inline]
    fn div(self, rhs: Self) -> Self {
        self * rhs.recip()
    }
}

impl Mul<f32> for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: f32) -> Self {
        Self::new(self.re * rhs, self.im * rhs)
    }
}

impl Mul<Complex> for f32 {
    type Output = Complex;
    #[inline]
    fn mul(self, rhs: Complex) -> Self::Output {
        rhs * self
    }
}

impl<'a> Add<&'a Complex> for Complex {
    type Output = Self;
    #[inline]
    fn add(self, rhs: &'a Complex) -> Self {
        self + *rhs
    }
}

impl<'a> Sub<&'a Complex> for Complex {
    type Output = Self;
    #[inline]
    fn sub(self, rhs: &'a Complex) -> Self {
        self - *rhs
    }
}

impl<'a> Mul<&'a Complex> for Complex {
    type Output = Self;
    #[inline]
    fn mul(self, rhs: &'a Complex) -> Self {
        self * *rhs
    }
}

// ─── NDArray helpers ──────────────────────────────────────────────────────────

/// Allocate an array of zeros with the given shape.
#[inline]
#[must_use]
pub fn zeros(shape: [usize; 3]) -> Array<Complex, ndarray::Ix3> {
    Array::zeros(shape)
}

/// Allocate an array of complex Gaussian noise: CN(0, 1).
#[inline]
#[must_use]
pub fn randn(shape: [usize; 3]) -> Array<Complex, ndarray::Ix3> {
    let mut rng = rand::rng();
    let normal = Normal::new(0.0f32, 1.0f32).unwrap();
    let mut arr = Array::<Complex, ndarray::Ix3>::zeros(shape);
    for elem in arr.iter_mut() {
        elem.re = normal.sample(&mut rng);
        elem.im = normal.sample(&mut rng);
    }
    arr
}

/// Apply element-wise power operation: |x_i|^{p}.
#[inline]
pub fn pow_abs(arr: &ArrayView<Complex, ndarray::Ix3>, p: f32, out: &mut Array<Complex, ndarray::Ix3>) {
    debug_assert_eq!(arr.shape(), out.shape());
    for (a, o) in arr.iter().zip(out.iter_mut()) {
        let mag = a.abs();
        *o = Complex::new(mag.powf(p), 0.0);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_complex_add() {
        let a = Complex::new(1.0, 2.0);
        let b = Complex::new(3.0, 4.0);
        assert_eq!(a + b, Complex::new(4.0, 6.0));
    }

    #[test]
    fn test_complex_mul() {
        let a = Complex::new(1.0, 2.0);
        let b = Complex::new(3.0, 4.0);
        // (1+2j)(3+4j) = 3+4j+6j+8j^2 = 3-8 + 10j = -5+10j
        assert_eq!(a * b, Complex::new(-5.0, 10.0));
    }

    #[test]
    fn test_complex_abs() {
        let z = Complex::new(3.0, 4.0);
        assert!((z.abs() - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_complex_abs2() {
        let z = Complex::new(3.0, 4.0);
        assert!((z.abs2() - 25.0).abs() < 1e-6);
    }

    #[test]
    fn test_complex_conj() {
        let z = Complex::new(3.0, 4.0);
        assert_eq!(z.conj(), Complex::new(3.0, -4.0));
    }

    #[test]
    fn test_complex_recip() {
        let z = Complex::new(2.0, 1.0);
        let r = z.recip();
        // z * z^{-1} should be 1+0j
        let prod = z * r;
        assert!((prod.re - 1.0).abs() < 1e-6);
        assert!((prod.im).abs() < 1e-6);
    }

    #[test]
    fn test_from_dbm_to_dbm() {
        let original_dbm = 10.0;
        let z = Complex::from_dbm(original_dbm);
        assert!((z.to_dbm() - original_dbm).abs() < 1e-3);
    }

    #[test]
    fn test_zeros() {
        let a = zeros([2, 3, 4]);
        assert_eq!(a.shape(), &[2, 3, 4]);
        assert!(a.iter().all(|c| c.is_finite()));
    }

    #[test]
    fn test_randn_shape() {
        let a = randn([5, 10, 2]);
        assert_eq!(a.shape(), &[5, 10, 2]);
    }
}
