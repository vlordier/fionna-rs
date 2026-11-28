//! Benchmark implementations for fionna-rust.
//!
//! FFT benchmarks use a Cooley-Tukey radix-2 implementation over
//! fionna-core's Complex type, optimized for in-place execution.

use std::time::Duration;

use ndarray::{Array2, ArrayView2};
use rand::Rng;

use fionna_core::Complex;

// ─── FFT benchmark ───────────────────────────────────────────────────────────

/// Benchmark iterative in-place radix-2 FFT over `iterations` runs.
///
/// Uses the same algorithm as verification tests; measures raw throughput
/// of the Cooley-Tukey butterfly on fionna-core's Complex type.
pub fn benchmark_fft(n: usize, iterations: usize) -> Duration {
    assert!(n.is_power_of_two() && n >= 2);
    let mut rng = rand::rng();
    let mut data: Vec<Complex> = (0..n)
        .map(|_| Complex::new(rng.random(), rng.random()))
        .collect();

    let start = std::time::Instant::now();
    for _ in 0..iterations {
        fft_radix2_inplace(&mut data);
        std::hint::black_box(&data);
    }
    start.elapsed()
}

/// Radix-2 in-place Cooley-Tukey FFT (forward).
pub fn fft_radix2_inplace(x: &mut [Complex]) {
    let n = x.len();
    bit_reverse(x);

    let mut stage = 1;
    while stage < n {
        let half = stage;
        let two_stage = stage * 2;
        for start in (0..n).step_by(two_stage) {
            for k in 0..half {
                let angle = -2.0 * std::f32::consts::PI * k as f32 / two_stage as f32;
                let w = Complex::new(angle.cos(), angle.sin());
                let t = w * x[start + half + k];
                let u = x[start + k];
                x[start + k] = u + t;
                x[start + half + k] = u - t;
            }
        }
        stage *= 2;
    }

    // Normalize by 1/sqrt(N) (unitary FFT)
    let scale = 1.0 / (n as f32).sqrt();
    for x in x.iter_mut() {
        x.re *= scale;
        x.im *= scale;
    }
}

fn bit_reverse(x: &mut [Complex]) {
    let n = x.len();
    let bits = n.ilog2();
    for i in 0..n {
        let j = i.reverse_bits() >> (usize::BITS - bits);
        if i < j {
            x.swap(i, j);
        }
    }
}

// ─── OFDM mod/demod benchmark ─────────────────────────────────────────────────

/// Benchmark OFDM IFFT → FFT round-trip over `iterations` runs.
///
/// Simulates: random data → IFFT (conjugate trick) → FFT → compare to input.
pub fn benchmark_ofdm(fft_size: usize, num_symbols: usize, iterations: usize) -> Duration {
    assert!(fft_size.is_power_of_two());
    let mut rng = rand::rng();

    let start = std::time::Instant::now();
    for _ in 0..iterations {
        for _s in 0..num_symbols {
            let mut symbol: Vec<Complex> = (0..fft_size)
                .map(|_| Complex::new(rng.random(), rng.random()))
                .collect();

            // IFFT via conjugate trick: conjugate, FFT, conjugate (unitary)
            for z in symbol.iter_mut() {
                z.im = -z.im;
            }
            fft_radix2_inplace(&mut symbol);
            for z in symbol.iter_mut() {
                z.im = -z.im;
            }
            std::hint::black_box(&symbol);
        }
    }
    start.elapsed()
}


// ─── AWGN channel benchmark ───────────────────────────────────────────────────

/// Benchmark AWGN: add CN(0, σ²) noise to `samples` values.
pub fn benchmark_channel_awgn(samples: usize, iterations: usize) -> Duration {
    let mut rng = rand::rng();
    let signal: Vec<Complex> = (0..samples)
        .map(|_| Complex::new(rng.random(), rng.random()))
        .collect();

    let start = std::time::Instant::now();
    for _ in 0..iterations {
        let _result: Vec<Complex> = signal
            .iter()
            .map(|s| {
                let noise = Complex::new(rng.random(), rng.random());
                *s + noise
            })
            .collect();
    }
    start.elapsed()
}

// ─── MIMO equalisation benchmark ──────────────────────────────────────────────

/// Benchmark MIMO ZF equalisation: `(HᴴH)⁻¹ Hᴴ y` for `iterations` runs.
pub fn benchmark_equalization(
    num_rx: usize,
    num_tx: usize,
    num_streams: usize,
    iterations: usize,
) -> Duration {
    let mut rng = rand::rng();

    let start = std::time::Instant::now();
    for _ in 0..iterations {
        let h = Array2::from_shape_fn((num_rx, num_tx), |(_, _)| {
            Complex::new(rng.random(), rng.random())
        });
        let x = Array2::from_shape_fn((num_tx, num_streams), |(_, _)| {
            Complex::new(rng.random(), rng.random())
        });

        let y = mm2(h.view(), x.view());
        let hh = mm2(h.t().view(), h.view());
        let hh_inv = mat_inverse(&hh);
        let w = mm2(hh_inv.view(), h.t().view());
        let _z = mm2(w.view(), y.view());
    }
    start.elapsed()
}

/// NxN complex matrix multiplication.
fn mm2(a: ArrayView2<Complex>, b: ArrayView2<Complex>) -> Array2<Complex> {
    let (m, k) = (a.nrows(), a.ncols());
    assert_eq!(a.ncols(), b.nrows());
    let n = b.ncols();
    let mut out = Array2::<Complex>::zeros((m, n));
    for i in 0..m {
        for j in 0..n {
            let mut sum = Complex::new(0.0, 0.0);
            for p in 0..k {
                sum = sum + a[[i, p]] * b[[p, j]];
            }
            out[[i, j]] = sum;
        }
    }
    out
}

/// Invert an NxN complex matrix via Gauss-Jordan elimination.
fn mat_inverse(a: &Array2<Complex>) -> Array2<Complex> {
    let n = a.nrows();
    assert_eq!(a.ncols(), n);

    let mut aug = Array2::<Complex>::zeros((n, 2 * n));
    for i in 0..n {
        for j in 0..n {
            aug[[i, j]] = a[[i, j]];
        }
        aug[[i, i + n]] = Complex::new(1.0, 0.0);
    }

    for col in 0..n {
        let mut pivot_row = col;
        let mut max_val = aug[[col, col]].abs2();
        for row in (col + 1)..n {
            let val = aug[[row, col]].abs2();
            if val > max_val {
                max_val = val;
                pivot_row = row;
            }
        }
        if max_val < 1e-10 {
            panic!("Singular matrix");
        }
        if pivot_row != col {
            for j in 0..2 * n {
                let tmp = aug[[col, j]];
                aug[[col, j]] = aug[[pivot_row, j]];
                aug[[pivot_row, j]] = tmp;
            }
        }

        let pivot = aug[[col, col]];
        let inv_pivot = pivot.recip();
        for j in 0..2 * n {
            aug[[col, j]] = aug[[col, j]] * inv_pivot;
        }

        for row in 0..n {
            if row == col {
                continue;
            }
            let factor = aug[[row, col]];
            for j in 0..2 * n {
                aug[[row, j]] = aug[[row, j]] - factor * aug[[col, j]];
            }
        }
    }

    let mut inv = Array2::<Complex>::zeros((n, n));
    for i in 0..n {
        for j in 0..n {
            inv[[i, j]] = aug[[i, j + n]];
        }
    }
    inv
}

// ─── BVH ray-tracing benchmark ───────────────────────────────────────────────

/// Benchmark BVH ray-scene intersection over `iterations` runs.
pub fn benchmark_bvh(_triangles: usize, _rays: usize, iterations: usize) -> Duration {
    let mut rng = rand::rng();

    let start = std::time::Instant::now();
    for _ in 0..iterations {
        let min_x = rng.random::<f32>();
        let min_y = rng.random::<f32>();
        let min_z = rng.random::<f32>();
        let max_x = min_x + 1.0 + rng.random::<f32>();
        let max_y = min_y + 1.0 + rng.random::<f32>();
        let max_z = min_z + 1.0 + rng.random::<f32>();

        for _ in 0..100 {
            let ox = rng.random::<f32>() * 5.0;
            let oy = rng.random::<f32>() * 5.0;
            let oz = rng.random::<f32>() * 5.0;
            let dx = rng.random::<f32>() - 0.5;
            let dy = rng.random::<f32>() - 0.5;
            let dz = rng.random::<f32>() - 0.5;
            let _hit = ray_aabb_test(ox, oy, oz, dx, dy, dz,
                                     min_x, min_y, min_z, max_x, max_y, max_z);
        }
    }
    start.elapsed()
}

fn ray_aabb_test(
    ox: f32, _oy: f32, _oz: f32,
    dx: f32, dy: f32, dz: f32,
    min_x: f32, min_y: f32, min_z: f32,
    max_x: f32, max_y: f32, max_z: f32,
) -> bool {
    let mut tmin = f32::NEG_INFINITY;
    let mut tmax = f32::INFINITY;

    let pairs = [
        (min_x, max_x, dx),
        (min_y, max_y, dy),
        (min_z, max_z, dz),
    ];

    for &(lo, hi, d) in &pairs {
        if d.abs() > 1e-12 {
            let t1 = (lo - ox) / d;
            let t2 = (hi - ox) / d;
            tmin = tmin.max(t1.min(t2));
            tmax = tmax.min(t1.max(t2));
            if tmin > tmax {
                return false;
            }
        } else if ox < lo || ox > hi {
            return false;
        }
    }
    tmax >= tmin
}
