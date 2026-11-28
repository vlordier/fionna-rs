//! LDPC belief propagation decoder on GPU via wgpu compute shaders.
//!
//! Tanh-domain sum-product for numerically stable check node updates.

use crate::pipeline::GpuContext;
use crate::GpuError;

#[derive(Clone, Debug)]
pub struct LDPCConfig {
    pub h_matrix: Vec<Vec<usize>>,
    pub max_iterations: usize,
}

pub fn ldpc_decode_cpu(config: &LDPCConfig, llrs: &[f32]) -> Vec<u8> {
    let num_checks = config.h_matrix.len();
    let n = llrs.len();
    let mut c2v = vec![vec![0.0f32; n]; num_checks];
    let mut v2c = vec![vec![0.0f32; num_checks]; n];

    for _iter in 0..config.max_iterations {
        for ci in 0..num_checks {
            let cols = &config.h_matrix[ci];
            if cols.is_empty() { continue; }
            for &vi in cols {
                let msgs: Vec<f32> = cols.iter().filter(|&&v| v != vi).map(|&v| v2c[v][ci]).collect();
                c2v[ci][vi] = cn_update_tanh(&msgs);
            }
        }
        for vi in 0..n {
            let cols = find_connected_checks(&config.h_matrix, vi);
            for &ci in &cols {
                let sum: f32 = cols.iter().filter(|&&c| c != ci).map(|&c| c2v[c][vi]).sum();
                v2c[vi][ci] = llrs[vi] + sum;
            }
        }
        let mut decoded = vec![0u8; n];
        for vi in 0..n {
            let cols = find_connected_checks(&config.h_matrix, vi);
            let llr: f32 = cols.iter().map(|&ci| v2c[vi][ci]).sum::<f32>() + llrs[vi];
            decoded[vi] = if llr < 0.0 { 1u8 } else { 0u8 };
        }
        if syndrome_check(&config.h_matrix, &decoded) { return decoded; }
    }
    let mut decoded = vec![0u8; n];
    for vi in 0..n {
        let cols = find_connected_checks(&config.h_matrix, vi);
        let llr: f32 = cols.iter().map(|&ci| v2c[vi][ci]).sum::<f32>() + llrs[vi];
        decoded[vi] = if llr < 0.0 { 1u8 } else { 0u8 };
    }
    decoded
}

pub async fn ldpc_decode_gpu(
    ctx: &GpuContext,
    config: &LDPCConfig,
    llrs: &[f32],
) -> Result<Vec<u8>, GpuError> {
    let num_checks = config.h_matrix.len();
    let n = llrs.len();

    let mut h_row = vec![0u32; num_checks + 1];
    let mut h_col = Vec::with_capacity(config.h_matrix.iter().map(|r| r.len()).sum());
    for (i, row) in config.h_matrix.iter().enumerate() {
        h_row[i] = h_col.len() as u32;
        for &col in row {
            h_col.push(col as u32);
        }
    }
    h_row[num_checks] = h_col.len() as u32;
    let num_ones = h_col.len() as u32;

    let h_row_buf = ctx.upload(&h_row);
    let h_col_buf = ctx.upload(&h_col);
    let llr_ch_buf = ctx.upload(llrs);
    let c2v_buf = ctx.create_rw::<f32>(h_col.len());
    let v2c_buf = ctx.create_rw::<f32>(h_col.len());

    // CN pipeline
    let cn_shader = ctx.device().create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ldpc_cn"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../src/shaders/ldpc_cn.wgsl").into()),
    });
    let cn_params_buf = ctx.upload(&[num_checks as u32, num_ones]);
    let cn_bg = ctx.device().create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("cn"),
        entries: &[
            s_ro(0), s_ro(1), s_ro(2), s_rw(3), u(4),
        ],
    });
    let cn_pl = ctx.device().create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ldpc_cn"),
        layout: Some(&ctx.device().create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("cn_layout"),
            bind_group_layouts: &[&cn_bg],
            push_constant_ranges: &[],
        })),
        module: &cn_shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    // VN pipeline
    let vn_shader = ctx.device().create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("ldpc_vn"),
        source: wgpu::ShaderSource::Wgsl(include_str!("../src/shaders/ldpc_vn.wgsl").into()),
    });
    let vn_params_buf = ctx.upload(&[num_ones]);
    let vn_bg = ctx.device().create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("vn"),
        entries: &[
            s_ro(0), s_ro(1), s_ro(2), s_ro(3), s_rw(4), s_rw(5), u(6),
        ],
    });
    let vn_pl = ctx.device().create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: Some("ldpc_vn"),
        layout: Some(&ctx.device().create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("vn_layout"),
            bind_group_layouts: &[&vn_bg],
            push_constant_ranges: &[],
        })),
        module: &vn_shader,
        entry_point: Some("main"),
        compilation_options: Default::default(),
        cache: None,
    });

    let bit_sum_buf = ctx.create_rw::<f32>(n);

    for _iter in 0..config.max_iterations {
        // CPU bit_sum
        let c2v_data: Vec<u8> = ctx.download(&c2v_buf, c2v_buf.size() as usize);
        let c2v_slice: &[f32] = bytemuck::cast_slice(&c2v_data);
        let bit_sum = compute_bit_sum(&h_col, c2v_slice, n);

        let bit_sum_buf = ctx.upload(&bit_sum);

        // VN
        {
            let bg = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("vn"),
                layout: &vn_bg,
                entries: &[
                    bind(0, &h_col_buf),
                    bind(1, &llr_ch_buf),
                    bind(2, &c2v_buf),
                    bind(3, &v2c_buf),
                    bind_rw(4, &bit_sum_buf),
                    bind(6, &vn_params_buf),
                ],
            });
            let mut enc = ctx.device().create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("vn") });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&vn_pl);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((num_ones + 255) / 256, 1, 1);
            drop(pass);
            ctx.queue().submit(std::iter::once(enc.finish()));
            ctx.poll();
        }

        // CN
        {
            let bg = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("cn"),
                layout: &cn_bg,
                entries: &[
                    bind(0, &h_row_buf),
                    bind(1, &h_col_buf),
                    bind(2, &v2c_buf),
                    bind_rw(3, &c2v_buf),
                    bind(4, &cn_params_buf),
                ],
            });
            let mut enc = ctx.device().create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("cn") });
            let mut pass = enc.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&cn_pl);
            pass.set_bind_group(0, &bg, &[]);
            pass.dispatch_workgroups((num_checks as u32 + 255) / 256, 1, 1);
            drop(pass);
            ctx.queue().submit(std::iter::once(enc.finish()));
            ctx.poll();
        }
    }

    let final_c2v: Vec<u8> = ctx.download(&c2v_buf, c2v_buf.size() as usize);
    let final_llrs: &[f32] = bytemuck::cast_slice(&final_c2v);
    let decoded = compute_final_decision(&h_col, llrs, final_llrs, n);
    Ok(decoded)
}

fn compute_bit_sum(h_col: &[u32], c2v: &[f32], n: usize) -> Vec<f32> {
    let mut sums = vec![0.0f32; n];
    for (e, &col) in h_col.iter().enumerate() {
        sums[col as usize] += c2v[e];
    }
    sums
}

fn compute_final_decision(h_col: &[u32], llr_ch: &[f32], c2v: &[f32], n: usize) -> Vec<u8> {
    let mut sums = vec![0.0f32; n];
    for (e, &col) in h_col.iter().enumerate() {
        sums[col as usize] += c2v[e];
    }
    llr_ch.iter().zip(sums.iter())
        .map(|(c, &s)| if (*c + s) < 0.0 { 1u8 } else { 0u8 })
        .take(n)
        .collect()
}

fn find_connected_checks(h: &[Vec<usize>], vi: usize) -> Vec<usize> {
    h.iter().enumerate().filter(|(_, row)| row.contains(&vi)).map(|(ci, _)| ci).collect()
}

fn cn_update_tanh(msgs: &[f32]) -> f32 {
    if msgs.is_empty() { return 0.0; }
    let sign: f32 = msgs.iter().map(|&m| m.signum()).product();
    let log_sum: f32 = msgs.iter()
        .map(|&m| (m.abs() * 0.5).tanh().abs().ln().max(-20.0))
        .sum();
    sign * log_sum.exp()
}

fn syndrome_check(h: &[Vec<usize>], decoded: &[u8]) -> bool {
    for row in h {
        let sum: i32 = row.iter().map(|&col| decoded[col] as i32).sum();
        if (sum % 2 + 2) % 2 != 0 { return false; }
    }
    true
}

fn s_ro(b: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: b, visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}
fn s_rw(b: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: b, visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}
fn u(b: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding: b, visibility: wgpu::ShaderStages::COMPUTE,
        ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None },
        count: None,
    }
}
fn bind(b: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding: b, resource: buf.as_entire_binding() }
}
fn bind_rw(b: u32, buf: &wgpu::Buffer) -> wgpu::BindGroupEntry<'_> {
    wgpu::BindGroupEntry { binding: b, resource: buf.as_entire_binding() }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cn_update_tanh() {
        assert_eq!(cn_update_tanh(&[]), 0.0);
        let r = cn_update_tanh(&[2.0, -3.0, 1.5]);
        assert!(r.is_finite());
    }

    #[test]
    fn test_simple_ldpc_cpu() {
        let config = LDPCConfig {
            h_matrix: vec![vec![0,1,3], vec![0,2,4], vec![1,2,5]],
            max_iterations: 50,
        };
        let llrs = vec![10.0, -10.0, 10.0, -10.0, 10.0, -10.0];
        assert_eq!(ldpc_decode_cpu(&config, &llrs), vec![0,1,0,1,0,1]);
    }

    #[test]
    fn test_ldpc_cpu_converges() {
        let config = LDPCConfig {
            h_matrix: vec![vec![0,1,2], vec![0,3], vec![1,3], vec![2,3]],
            max_iterations: 50,
        };
        let llrs = vec![5.0, 5.0, 5.0, 5.0];
        let d = ldpc_decode_cpu(&config, &llrs);
        assert!(syndrome_check(&config.h_matrix, &d));
    }

    #[test]
    fn test_compute_bit_sum() {
        let h_col = vec![0u32, 0, 1, 1, 2, 2];
        let c2v = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let sums = compute_bit_sum(&h_col, &c2v, 3);
        assert!((sums[0] - 3.0).abs() < 1e-6);
        assert!((sums[1] - 7.0).abs() < 1e-6);
        assert!((sums[2] - 11.0).abs() < 1e-6);
    }
}
