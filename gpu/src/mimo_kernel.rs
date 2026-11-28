//! MIMO equalization on GPU via wgpu compute shaders.
//!
//! GPU: complex matrix-vector multiply (G * y)
//! CPU: Gram matrix (H^H*H), Cholesky, inversion/solve

use fionna_core::Complex;
use crate::pipeline::GpuContext;
use crate::GpuError;

/// GPU-accelerated MMSE equalizer.
/// G = (H^H H + σ²I)^{-1} H^H, then x_hat = G * y
pub fn lmmse_equalizer_gpu(
    ctx: &GpuContext,
    h: &[Complex],
    y: &[Complex],
    num_rx: usize,  // m: rows of H (rx antennas)
    num_tx: usize,  // k: cols of H (tx antennas)
    noise_power: f64,
) -> Result<(Vec<Complex>, f64), GpuError> {
    let m = num_rx;
    let k = num_tx;

    // H is m×k stored row-major: h[i*m + j] is row i, col j... actually m rows of k cols
    // Standard: H[row][col] where row is rx (0..m), col is tx (0..k)
    // Stored as: h[i*k + j] for i=0..m-1, j=0..k-1
    let g_cpu = build_equalizer_matrix_cpu(h, m, k, noise_power as f32)?;

    let result = gpu_matvec(ctx, &g_cpu, y, k, m)?;
    let eff_noise = compute_eff_noise_cpu(&g_cpu, k) * noise_power;
    Ok((result, eff_noise))
}

/// Build equalizer G = (H^H H + σ²I)^{-1} H^H on CPU.
/// H is m×k, G is k×m.
fn build_equalizer_matrix_cpu(h: &[Complex], m: usize, k: usize, noise: f32) -> Result<Vec<Complex>, GpuError> {
    // Step 1: Compute gram = H^H H (k×k)
    let gram = compute_gram(h, m, k)?;

    // Step 2: Add noise regularization
    let mut gram_reg = gram.clone();
    for i in 0..k {
        gram_reg[i * k + i].re += noise;
    }

    // Step 3: Cholesky gram_reg = L * L^H
    let L = cholesky_decompose(&gram_reg, k)?;

    // Step 4: Compute H^H (k×m)
    let h_h = compute_hherm(h, m, k);

    // Step 5: Solve gram_reg * G = H^H for G
    solve_for_g(&L, &gram_reg, &h_h, k, m)
}

fn compute_gram(h: &[Complex], m: usize, k: usize) -> Result<Vec<Complex>, GpuError> {
    let mut gram = vec![Complex::default(); k * k];
    for i in 0..k {
        for j in 0..k {
            let mut s_re: f32 = 0.0;
            let mut s_im: f32 = 0.0;
            for l in 0..m {
                // H^H[i][j] = sum_l conj(H[l][i]) * H[l][j]
                let hi = h[l * k + i];  // H[l][i]
                let hj = h[l * k + j];  // H[l][j]
                s_re += hi.re * hj.re + hi.im * hj.im;
                s_im += hi.im * hj.re - hi.re * hj.im;
            }
            gram[i * k + j] = Complex::new(s_re, s_im);
        }
    }
    Ok(gram)
}

/// Compute H^H (k×m matrix) from H (m×k).
fn compute_hherm(h: &[Complex], m: usize, k: usize) -> Vec<Complex> {
    let mut hh = vec![Complex::default(); k * m];
    for i in 0..m {
        for j in 0..k {
            // H^H[j][i] = conj(H[i][j])
            let src = h[i * k + j];
            hh[j * m + i] = Complex::new(src.re, -src.im);
        }
    }
    hh
}

fn cholesky_decompose(a: &[Complex], k: usize) -> Result<Vec<Complex>, GpuError> {
    let mut l = vec![Complex::default(); k * k];
    for i in 0..k {
        for j in 0..=i {
            let mut sum = Complex::default();
            for p in 0..j {
                let lp_i = l[i * k + p];
                let lp_j = l[j * k + p];
                // conj(lp_j) * lp_i
                sum = Complex::new(
                    sum.re + lp_i.re * lp_j.re + lp_i.im * lp_j.im,
                    sum.im + lp_i.im * lp_j.re - lp_i.re * lp_j.im,
                );
            }
            if i == j {
                let diag = a[i * k + i] - sum;
                if diag.re <= 0.0 {
                    return Err(GpuError::Pipeline("Cholesky: non-positive definite".into()));
                }
                l[i * k + i] = Complex::new(diag.re.sqrt(), 0.0);
            } else {
                let val = a[i * k + j] - sum;
                l[i * k + j] = Complex::new(val.re / l[j * k + j].re, val.im / l[j * k + j].re);
            }
        }
    }
    Ok(l)
}

/// Solve gram_reg * G = rhs for G, where gram_reg = L * L^H.
/// L is lower-triangular k×k, rhs is k×m. Output G is k×m.
fn solve_for_g(l: &[Complex], _gram_reg: &[Complex], rhs: &[Complex], k: usize, m: usize) -> Result<Vec<Complex>, GpuError> {
    let mut g = vec![Complex::default(); k * m];

    for j in 0..m {
        // Solve L * y = rhs[:,j] (forward substitution)
        let mut y = vec![Complex::default(); k];
        for i in 0..k {
            let mut sum = Complex::default();
            for p in 0..i {
                let lp = l[i * k + p];
                sum = Complex::new(
                    sum.re + lp.re * y[p].re - lp.im * y[p].im,
                    sum.im + lp.im * y[p].re + lp.re * y[p].im,
                );
            }
            let rhs_val = rhs[j * k + i]; // Wait, rhs is k×m stored row-major: rhs[row][col]
            // rhs[:,j] means column j: rhs[i][j] for i=0..k-1
            // Stored row-major: rhs[i * m + j]
            let rhs_col = rhs[i * m + j];
            let denom = l[i * k + i].re;
            y[i] = Complex::new((rhs_col.re - sum.re) / denom, (rhs_col.im - sum.im) / denom);
        }

        // Solve L^H * g[:,j] = y (backward substitution)
        for i in (0..k).rev() {
            let mut sum = Complex::default();
            for p in (i + 1)..k {
                let lp_i = l[p * k + i]; // L^H[p][i] = conj(L[i][p])
                // sum += conj(lp_i) * g[p*m+j]
                sum = Complex::new(
                    sum.re + lp_i.re * g[p * m + j].re + lp_i.im * g[p * m + j].im,
                    sum.im + lp_i.re * g[p * m + j].im - lp_i.im * g[p * m + j].re,
                );
            }
            let lhs = y[i] - sum;
            g[i * m + j] = Complex::new(lhs.re / l[i * k + i].re, lhs.im / l[i * k + i].re);
        }
    }

    Ok(g)
}

fn compute_eff_noise_cpu(g: &[Complex], k: usize) -> f64 {
    // Sum of |G[i,i]|^2 for i=0..k-1, averaged
    let mut total = 0.0f32;
    for i in 0..k {
        let gi = g[i * 2 + i]; // diagonal of k×m matrix: g[i][i]
        total += gi.re * gi.re + gi.im * gi.im;
    }
    total as f64 / k as f64
}

fn gpu_matvec(
    ctx: &GpuContext,
    g: &[Complex],
    y: &[Complex],
    k: usize,
    m: usize,
) -> Result<Vec<Complex>, GpuError> {
    let g_packed: Vec<f32> = g.iter().flat_map(|c| [c.re, c.im]).collect();
    let y_packed: Vec<f32> = y.iter().flat_map(|c| [c.re, c.im]).collect();
    let g_buf = ctx.upload(&g_packed);
    let y_buf = ctx.upload(&y_packed);

    let x_size = k * 2;
    let x_buf = ctx.create_rw::<f32>(x_size);

    let shader = ctx.device().create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cmatvec"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../src/shaders/cmatvec.wgsl").into()),
    });

    let params_buf = ctx.upload_uniform(&[k as u32, m as u32]);

    let bg_layout = ctx.device().create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cmatvec"),
        entries: &[
            bg_layout_entry(0, true, &ctx.device()),
            bg_layout_entry(1, true, &ctx.device()),
            bg_layout_entry(2, false, &ctx.device()),
            uniform_layout_entry(3, &ctx.device()),
        ],
    });

    let pipeline = ctx.device().create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("cmatvec"),
        layout: Some(&ctx.device().create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cmatvec_layout"),
            bind_group_layouts: &[&bg_layout],
            push_constant_ranges: &[],
        })),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let bg = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("cmatvec_bg"),
        layout: &bg_layout,
        entries: &[
            bg_entry(0, &g_buf),
            bg_entry(1, &y_buf),
            bg_entry(2, &x_buf),
            bg_entry(3, &params_buf),
        ],
    });

    let mut enc = ctx.device().create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cmatvec") });
    let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &bg, &[]);
    pass.dispatch_workgroups((k as u32 + 63) / 64, 1, 1);
    drop(pass);
    ctx.queue().submit(std::iter::once(enc.finish()));
    ctx.poll();

    let result: Vec<f32> = ctx.download(&x_buf, x_size);
    let output: Vec<Complex> = result.chunks_exact(2)
        .map(|c| Complex::new(c[0], c[1]))
        .collect();
    Ok(output)
}

fn bg_layout_entry(binding: u32, read_only: bool, _device: &wgpu::Device) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Storage { read_only },
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn uniform_layout_entry(binding: u32, _device: &wgpu::Device) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }
}

fn bg_entry(binding: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry {
    wgpu::BindGroupEntry {
        binding,
        resource: buf.as_entire_binding(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gram_identity() {
        let h = vec![
            Complex::new(1.0, 0.0), Complex::new(0.0, 0.0),
            Complex::new(0.0, 0.0), Complex::new(1.0, 0.0),
        ];
        let gram = compute_gram(&h, 2, 2).unwrap();
        assert!((gram[0].re - 1.0).abs() < 1e-6);
        assert!((gram[3].re - 1.0).abs() < 1e-6);
        assert!((gram[1].re).abs() < 1e-6);
        assert!((gram[2].re).abs() < 1e-6);
    }

    #[test]
    fn test_gram_all_ones() {
        let h = vec![
            Complex::new(1.0, 0.0), Complex::new(1.0, 0.0),
            Complex::new(1.0, 0.0), Complex::new(1.0, 0.0),
        ];
        let gram = compute_gram(&h, 2, 2).unwrap();
        // Each entry = sum of 2 ones = 2
        for i in 0..4 {
            assert!((gram[i].re - 2.0).abs() < 1e-6);
        }
    }

    #[test]
    fn test_cholesky_diag() {
        let a = vec![
            Complex::new(4.0, 0.0), Complex::default(),
            Complex::default(), Complex::new(9.0, 0.0),
        ];
        let l = cholesky_decompose(&a, 2).unwrap();
        assert!((l[0].re - 2.0).abs() < 1e-6);
        assert!((l[3].re - 3.0).abs() < 1e-6);
        assert_eq!(l[1].re, 0.0);
        assert_eq!(l[2].re, 0.0);
    }

    #[test]
    fn test_cholesky_offdiag() {
        let a = vec![
            Complex::new(4.0, 0.0), Complex::new(2.0, 0.0),
            Complex::new(2.0, 0.0), Complex::new(5.0, 0.0),
        ];
        let l = cholesky_decompose(&a, 2).unwrap();
        // Verify L * L^H = A
        let mul00 = l[0].re*l[0].re + l[0].im*l[0].im;
        let mul01 = l[0].re*l[2].re + l[0].im*l[2].im;
        let mul22 = l[2].re*l[2].re + l[2].im*l[2].im + l[3].re*l[3].re + l[3].im*l[3].im;
        assert!((mul00 - 4.0).abs() < 1e-6);
        assert!((mul01 - 2.0).abs() < 1e-6);
        assert!((mul22 - 5.0).abs() < 1e-6);
    }

    #[test]
    fn test_hherm_simple() {
        let h = vec![
            Complex::new(1.0, 0.0), Complex::new(2.0, 0.0),
            Complex::new(3.0, 0.0), Complex::new(4.0, 0.0),
        ];
        // H = [[1,2],[3,4]] (2×2)
        // H^H = [[1,3],[2,4]]
        let hh = compute_hherm(&h, 2, 2);
        assert!((hh[0].re - 1.0).abs() < 1e-6);
        assert!((hh[2].re - 2.0).abs() < 1e-6);
        assert!((hh[1].re - 3.0).abs() < 1e-6);
        assert!((hh[3].re - 4.0).abs() < 1e-6);
    }

    #[test]
    fn test_solve_identity_2x2() {
        // L = I, gram_reg = I, H^H = I → G = I
        let l = vec![
            Complex::new(1.0, 0.0), Complex::default(),
            Complex::default(), Complex::new(1.0, 0.0),
        ];
        let gram_reg = vec![
            Complex::new(1.0, 0.0), Complex::default(),
            Complex::default(), Complex::new(1.0, 0.0),
        ];
        let h_h = vec![
            Complex::new(1.0, 0.0), Complex::default(),
            Complex::default(), Complex::new(1.0, 0.0),
        ];
        let g = solve_for_g(&l, &gram_reg, &h_h, 2, 2).unwrap();
        assert!((g[0].re - 1.0).abs() < 1e-6, "g[0]={}", g[0].re);
        assert!((g[3].re - 1.0).abs() < 1e-6, "g[3]={}", g[3].re);
        assert_eq!(g[1].re, 0.0);
        assert_eq!(g[2].re, 0.0);
    }

    #[test]
    fn test_eff_noise() {
        let g = vec![Complex::new(0.5, 0.0); 4];
        let noise = compute_eff_noise_cpu(&g, 2);
        assert!((noise - 0.25).abs() < 1e-6);
    }
}
