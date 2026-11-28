//! AWGN channel simulation on GPU using wgpu compute shaders.
use fionna_core::Complex;
use crate::pipeline::GpuContext;
use std::sync::Arc;
use crate::GpuError;
/// AWGN on CPU: y = x + noise, noise ~ CN(0, σ²)
pub fn awgn_cpu(input: &[Complex], noise_var: f64, output: &mut [Complex]) {
    let sigma = noise_var.sqrt();
    for (i, &x) in input.iter().enumerate() {
        // LCG for reproducible pseudo-random
        let seed = (i as u64).wrapping_mul(6364136223846793005).wrapping_add(1);
        let u1 = 1.0 - (((seed >> 8) % 16777216) as f64 + 1.0) / 16777216.0; // (1, 1] to avoid log(0)
        let u2 = ((seed % 16777216) as f64) / 16777216.0;
        // Box-Muller
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = 6.283185307179586 * u2;
        let noise_re = r * sigma * theta.cos();
        let noise_im = r * sigma * theta.sin();
        output[i] = Complex::new(x.re + noise_re as f32, x.im + noise_im as f32);
    }
}
/// AWGN on GPU via wgpu compute shader.
pub fn awgn_gpu(ctx: &GpuContext, input: &[Complex], noise_var: f32) -> Result<Vec<Complex>, GpuError> {
    let num_symbols = input.len() as u32;
    let packed: Vec<f32> = input.iter().flat_map(|c| [c.re, c.im]).collect();
    let input_buf = ctx.upload(&packed);
    let output_buf = ctx.create_rw::<f32>(packed.len());
    let shader_src = include_str!("../src/shaders/awgn.wgsl");
    let shader = ctx.device().create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("awgn"),
        source: wgpu::ShaderSource::Wgsl(shader_src.into()),
    });
    let mut params_data = [0u32; 2];
    params_data[0] = num_symbols;
    params_data[1] = f32::to_bits(noise_var);
    let params_buf = ctx.upload_uniform(&params_data);
    let bind_group_layout = ctx.device().create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("awgn_bg"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let pipeline = ctx.device().create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("awgn_pipeline"),
        layout: Some(&ctx.device().create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("awgn_layout"),
            bind_group_layouts: &[&bind_group_layout],
            push_constant_ranges: &[],
        })),
        module: &shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });
    let bind_group = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("awgn_bind"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: input_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: output_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: params_buf.as_entire_binding() },
        ],
    });
    let mut encoder = ctx.device().create_command_encoder(&wgpu::CommandEncoderDescriptor {
        label: Some("awgn"),
    });
    let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
    pass.set_pipeline(&pipeline);
    pass.set_bind_group(0, &bind_group, &[]);
    let wg = (num_symbols + 255) / 256;
    pass.dispatch_workgroups(wg, 1, 1);
    drop(pass);
    ctx.queue().submit(std::iter::once(encoder.finish()));
    ctx.poll();
    let result: Vec<f32> = ctx.download(&output_buf, packed.len());
    let output: Vec<Complex> = result.chunks_exact(2)
        .map(|c| Complex::new(c[0], c[1]))
        .collect();
    Ok(output)
}
/// AWGN on GPU via batched dispatch.
/// Wraps bind group in Arc for batch sharing; pipeline is cached by shader source.
pub fn awgn_batch(
    ctx: &GpuContext,
    batch: &mut crate::pipeline::GpuBatch,
    input: &[Complex],
    noise_var: f32,
    output_buf: wgpu::Buffer,
)  {
    let num_symbols = input.len() as u32;
    let packed: Vec<f32> = input.iter().flat_map(|c| [c.re, c.im]).collect();
    let input_buf = ctx.upload(&packed);
    let shader_src = include_str!("../src/shaders/awgn.wgsl");
    let mut params_data = [0u32; 2];
    params_data[0] = num_symbols;
    params_data[1] = f32::to_bits(noise_var);
    let params_buf = ctx.upload_uniform(&params_data);
    let bind_group_layout = ctx.device().create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("awgn_bg_batch"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: true },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Storage { read_only: false },
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2,
                visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    });
    let bind_group = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("awgn_bind_batch"),
        layout: &bind_group_layout,
        entries: &[
            wgpu::BindGroupEntry { binding: 0, resource: input_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 1, resource: output_buf.as_entire_binding() },
            wgpu::BindGroupEntry { binding: 2, resource: params_buf.as_entire_binding() },
        ],
    });
    let wg = (num_symbols + 255) / 256;
    batch.dispatch(
        ctx,
        shader_src,
        Arc::new(bind_group),
        Arc::new(bind_group_layout),
        [wg, 1, 1],
        vec![(output_buf, packed.len())],
    );
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn test_awgn_cpu_no_noise() {
        let input: Vec<Complex> = vec![Complex::new(1.0, 2.0); 100];
        let mut output = vec![Complex::default(); input.len()];
        awgn_cpu(&input, 0.0, &mut output);
        for (a, b) in input.iter().zip(output.iter()) {
            assert!((a.re - b.re).abs() < 1e-6, "re diff: {} vs {}", a.re, b.re);
            assert!((a.im - b.im).abs() < 1e-6, "im diff: {} vs {}", a.im, b.im);
        }
    }
    #[test]
    fn test_awgn_cpu_noise_variance() {
        use rand::Rng;
        let mut rng = rand::rng();
        let input: Vec<Complex> = (0..10000).map(|_| {
            Complex::new(rng.random_range(-5.0..5.0), rng.random_range(-5.0..5.0))
        }).collect();
        let noise_var = 0.5;
        let mut output = vec![Complex::default(); input.len()];
        awgn_cpu(&input, noise_var, &mut output);
        let mean_in: f64 = input.iter().map(|c| c.re as f64).sum::<f64>() / input.len() as f64;
        let mean_out: f64 = output.iter().map(|c| c.re as f64).sum::<f64>() / output.len() as f64;
        let var_in: f64 = input.iter().map(|c| (c.re as f64 - mean_in).powi(2)).sum::<f64>() / input.len() as f64;
        let var_out: f64 = output.iter().map(|c| (c.re as f64 - mean_out).powi(2)).sum::<f64>() / output.len() as f64;
        assert!(!var_out.is_nan(), "var_out is NaN: out={:.3} in={:.3} noise={:.3}", var_out, var_in, noise_var);
        assert!((var_out - var_in - noise_var).abs() < noise_var * 0.15,
            "var mismatch: out={:.3} in={:.3} noise={:.3}", var_out, var_in, noise_var);
    }
}
