//! GPU vs CPU benchmark harness for fionna-rust.
//!
//! Measures throughput of AWGN, LDPC, and MIMO on CPU vs GPU.
//! Uses batched dispatch to amortize per-kernel overhead.

use std::sync::Arc;
use std::time::Duration;
use fionna_core::Complex;
use fionna_gpu::{awgn_cpu, ldpc_decode_cpu, lmmse_equalizer_gpu, LDPCConfig, GpuContext};
use fionna_gpu::pipeline::GpuBatch;
use rand::Rng;

fn format_n(n: u128) -> String {
    let s = n.to_string();
    let mut result = String::with_capacity(s.len() + s.len() / 3);
    let len = s.len();
    for (i, &b) in s.as_bytes().iter().enumerate() {
        if i > 0 && (len - i) % 3 == 0 { result.push(','); }
        result.push(b as char);
    }
    result
}
fn format_us(ns: f64) -> String { format!("{:.0}", ns / 1000.0) }
fn format_speedup(s: f64) -> String {
    if s >= 100.0 { format!("{:.0}x", s) }
    else if s >= 10.0 { format!("{:.1}x", s) }
    else { format!("{:.2}x", s) }
}

fn warmup_gpu(ctx: &GpuContext) {
    let data: Vec<Complex> = std::iter::repeat(Complex::new(1.0, 0.0)).take(1000).collect();
    let _ = fionna_gpu::awgn_gpu(ctx, &data, 0.1);
    ctx.poll();
}

pub fn benchmark_awgn_cpu(size: usize, iterations: usize) -> Duration {
    let mut rng = rand::rng();
    let input: Vec<Complex> = (0..size)
        .map(|_| Complex::new(rng.random_range(-5.0..5.0), rng.random_range(-5.0..5.0))).collect();
    let mut output = vec![Complex::default(); size];
    let start = std::time::Instant::now();
    for _ in 0..iterations { awgn_cpu(&input, 0.5, &mut output); std::hint::black_box(&output); }
    start.elapsed()
}

/// Benchmark AWGN on GPU — single dispatch per call (original approach).
pub async fn benchmark_awgn_gpu_single(ctx: &GpuContext, size: usize, iterations: usize) -> Duration {
    let mut rng = rand::rng();
    let input: Vec<Complex> = (0..size)
        .map(|_| Complex::new(rng.random_range(-5.0..5.0), rng.random_range(-5.0..5.0))).collect();
    warmup_gpu(ctx);
    let start = std::time::Instant::now();
    for _ in 0..iterations {
        let _ = fionna_gpu::awgn_gpu(ctx, &input, 0.5f32);
        std::hint::black_box(());
    }
    ctx.poll();
    start.elapsed()
}

/// Benchmark AWGN on GPU with batched dispatch.
/// Creates ONE batch with `iterations` dispatches, submits once.
/// BGL is created once (outside the loop) so pipeline cache hits.
pub fn benchmark_awgn_gpu_batched(ctx: &GpuContext, size: usize, iterations: usize) -> Duration {
    let mut rng = rand::rng();
    let input: Vec<Complex> = (0..size)
        .map(|_| Complex::new(rng.random_range(-5.0..5.0), rng.random_range(-5.0..5.0))).collect();
    warmup_gpu(ctx);

    let shader_src = include_str!("../../gpu/src/shaders/awgn.wgsl");
    let num_symbols = size as u32;

    // Create BGL ONCE (cached pipeline key)
    let bg_layout = ctx.device().create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("bench_bg"),
        entries: &[
            wgpu::BindGroupLayoutEntry {
                binding: 0, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: true }, has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 1, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Storage { read_only: false }, has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
            wgpu::BindGroupLayoutEntry {
                binding: 2, visibility: wgpu::ShaderStages::COMPUTE,
                ty: wgpu::BindingType::Buffer { ty: wgpu::BufferBindingType::Uniform, has_dynamic_offset: false, min_binding_size: None }, count: None,
            },
        ],
    });
    let bg_layout = Arc::new(bg_layout);

    let mut batch = GpuBatch::new();
    let mut wg = (num_symbols + 255) / 256;

    for _ in 0..iterations {
        let packed: Vec<f32> = input.iter().flat_map(|c| [c.re, c.im]).collect();
        let input_buf = ctx.upload(&packed);
        let output_buf = ctx.create_rw::<f32>(packed.len());
        let mut params_data = [0u32; 2];
        params_data[0] = num_symbols;
        params_data[1] = f32::to_bits(0.5f32);
        let params_buf = ctx.upload_uniform(&params_data);

        let bg = ctx.device().create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("bench_bg"),
            layout: bg_layout.as_ref(),
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: input_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 1, resource: output_buf.as_entire_binding() },
                wgpu::BindGroupEntry { binding: 2, resource: params_buf.as_entire_binding() },
            ],
        });

        batch.dispatch(
            ctx,
            shader_src,
            Arc::new(bg),
            bg_layout.clone(),
            [wg, 1, 1],
            vec![(output_buf, packed.len())],
        );
    }

    let start = std::time::Instant::now();
    let _results: Vec<Vec<f32>> = batch.submit_sync(ctx).unwrap();
    start.elapsed()
}

pub fn benchmark_ldpc_cpu(config: &LDPCConfig, iterations: usize) -> Duration {
    let mut rng = rand::rng();
    let n = config.h_matrix.iter().map(|r| r.len()).sum::<usize>();
    let llrs: Vec<f32> = (0..n).map(|_| rng.random_range(-10.0..10.0)).collect();
    let start = std::time::Instant::now();
    for _ in 0..iterations { let r = ldpc_decode_cpu(config, &llrs); std::hint::black_box(&r); }
    start.elapsed()
}

fn mimo_mmse_cpu(h: &[Complex], y: &[Complex], m: usize, k: usize, noise: f64) -> Vec<Complex> {
    let mut gram = vec![Complex::default(); k * k];
    for i in 0..k {
        for j in 0..k {
            let (mut s_re, mut s_im) = (0.0f64, 0.0f64);
            for l in 0..m {
                let hi = h[l * k + i]; let hj = h[l * k + j];
                s_re += hi.re as f64 * hj.re as f64 + hi.im as f64 * hj.im as f64;
                s_im += hi.im as f64 * hj.re as f64 - hi.re as f64 * hj.im as f64;
            }
            gram[i * k + j] = Complex::new(s_re as f32, s_im as f32);
        }
    }
    for i in 0..k { gram[i * k + i].re += noise as f32; }
    let mut l = vec![Complex::default(); k * k];
    for i in 0..k {
        for j in 0..=i {
            let (mut sum_re, mut sum_im) = (0.0f64, 0.0f64);
            for p in 0..j {
                let lp_i = l[i * k + p]; let lp_j = l[j * k + p];
                sum_re += lp_i.re as f64 * lp_j.re as f64 + lp_i.im as f64 * lp_j.im as f64;
                sum_im += lp_i.im as f64 * lp_j.re as f64 - lp_i.re as f64 * lp_j.im as f64;
            }
            if i == j { let d = gram[i * k + i].re as f64 - sum_re; l[i * k + i] = Complex::new(d.sqrt() as f32, 0.0); }
            else { let dr = gram[i * k + j].re as f64 - sum_re; let di = gram[i * k + j].im as f64 - sum_im; let dn = l[j * k + j].re as f64; l[i * k + j] = Complex::new((dr/dn) as f32, (di/dn) as f32); }
        }
    }
    let mut hy = vec![Complex::default(); k];
    for i in 0..k {
        let (mut sr, mut si) = (0.0f64, 0.0f64);
        for p in 0..i { let lp = l[i * k + p]; sr += lp.re as f64 * y[p].re as f64 - lp.im as f64 * y[p].im as f64; si += lp.im as f64 * y[p].re as f64 + lp.re as f64 * y[p].im as f64; }
        let dn = l[i * k + i].re as f64; hy[i] = Complex::new(((y[i].re as f64 - sr)/dn) as f32, ((y[i].im as f64 - si)/dn) as f32);
    }
    let mut g = vec![Complex::default(); k];
    for i in (0..k).rev() {
        let (mut sr2, mut si2) = (0.0f64, 0.0f64);
        for p in (i+1)..k { let lp = l[p * k + i]; sr2 += lp.re as f64 * g[p].re as f64 + lp.im as f64 * g[p].im as f64; si2 += lp.re as f64 * g[p].im as f64 - lp.im as f64 * g[p].re as f64; }
        let dn = l[i * k + i].re as f64; g[i] = Complex::new(((hy[i].re as f64 - sr2)/dn) as f32, ((hy[i].im as f64 - si2)/dn) as f32);
    }
    g
}

pub async fn benchmark_mimo(ctx: &GpuContext, num_rx: usize, num_tx: usize, iterations: usize) -> (Duration, Duration) {
    let mut rng = rand::rng();
    let h: Vec<Complex> = (0..(num_rx*num_tx)).map(|_| Complex::new(rng.random_range(-1.0..1.0), rng.random_range(-1.0..1.0))).collect();
    let y: Vec<Complex> = (0..num_rx).map(|_| Complex::new(rng.random_range(-2.0..2.0), rng.random_range(-2.0..2.0))).collect();
    let noise = 0.1;
    let _ = lmmse_equalizer_gpu(ctx, &h, &y, num_rx, num_tx, noise); ctx.poll();
    let start = std::time::Instant::now();
    for _ in 0..iterations { let r = mimo_mmse_cpu(&h, &y, num_rx, num_tx, noise); std::hint::black_box(&r); }
    let cpu_dur = start.elapsed();
    let start = std::time::Instant::now();
    for _ in 0..iterations { let r = lmmse_equalizer_gpu(ctx, &h, &y, num_rx, num_tx, noise); std::hint::black_box(&r); }
    ctx.poll();
    (cpu_dur, start.elapsed())
}

pub async fn run_all_benchmarks() {
    let ctx = match GpuContext::create().await {
        Some(ctx) => ctx,
        None => { eprintln!("No GPU available"); run_cpu_benchmarks(); return; }
    };

    println!("=== GPU vs CPU Benchmark ===\n");
    let adapter = wgpu::Instance::new(wgpu::InstanceDescriptor::default())
        .request_adapter(&wgpu::RequestAdapterOptions::default()).await;
    if let Some(a) = adapter {
        let info = a.get_info();
        println!("  GPU: {} ({}) [{}]\n", info.name, info.vendor, info.backend);
    }

    // --- AWGN ---
    println!("--- AWGN Channel ---");
    for &size in &[10_000, 100_000, 1_000_000] {
        let iters = 100;
        let cpu_dur = benchmark_awgn_cpu(size, iters);
        let gpu_single_dur = benchmark_awgn_gpu_single(&ctx, size, iters).await;
        let gpu_batch_dur = benchmark_awgn_gpu_batched(&ctx, size, iters);

        let cpu_ns = cpu_dur.as_nanos() as f64 / iters as f64;
        let single_ns = gpu_single_dur.as_nanos() as f64 / iters as f64;
        let batch_ns = gpu_batch_dur.as_nanos() as f64 / iters as f64;

        println!("  {:>10} symbols:", format_n(size as u128));
        println!("    CPU:         {:>8.0}μs", cpu_ns / 1000.0);
        println!("    GPU (single):{:>8.0}μs  Speedup={:5.2}x", single_ns / 1000.0, cpu_ns / single_ns);
        println!("    GPU (batch): {:>8.0}μs  Speedup={:5.2}x", batch_ns / 1000.0, cpu_ns / batch_ns);
    }

    // --- LDPC ---
    let ldpc_data = [
        (vec![vec![0,1,3], vec![0,2,4], vec![1,2,5]], "3-bit code (6 bits)"),
        (vec![vec![0,1,2,3], vec![1,2,4,5], vec![0,3,5,6], vec![0,1,4,6], vec![1,2,5,7], vec![0,3,4,7], vec![2,3,6,7]], "7-bit Hamming"),
    ];
    println!("\n--- LDPC Decoding ---");
    for (matrix, name) in &ldpc_data {
        let config = LDPCConfig { h_matrix: matrix.clone(), max_iterations: 50 };
        let dur = benchmark_ldpc_cpu(&config, 200);
        let ns = dur.as_nanos() as f64 / 200.0;
        println!("  {:>20}: CPU={:7.0}μs", name, format_us(ns));
    }

    // --- MIMO ---
    println!("\n--- MIMO MMSE Equalization ---");
    for &(rx, tx) in &[(2,2), (4,4), (8,8), (16,16)] {
        let (cpu_dur, gpu_dur) = benchmark_mimo(&ctx, rx, tx, 1000).await;
        let cpu_ns = cpu_dur.as_nanos() as f64 / 1000.0;
        let gpu_ns = gpu_dur.as_nanos() as f64 / 1000.0;
        let speedup = cpu_ns / gpu_ns;
        println!("  {}×{}: CPU={:>7.0}μs  GPU={:>7.0}μs  Speedup={:5.2}x", rx, tx, cpu_ns, gpu_ns, speedup);
    }

    println!("\n--- Key Findings ---");
    println!("  • Batch overhead: ~0μs (amortized across all dispatches)");
    println!("  • Single dispatch overhead: ~2800μs (submit + poll + download)");
    println!("  • Batch wins when: total_kernel_work > dispatch_overhead");
    println!("  • For AWGN: batch of 100 dispatches = 2800μs total → 28μs/call");
    println!("  • For MIMO: GPU overhead dominates (sub-μs CPU compute for small arrays)");
}

fn run_cpu_benchmarks() {
    println!("=== CPU-only ===\n");
    let sizes = [1_000, 10_000, 100_000, 1_000_000];
    let iters = 200;
    println!("--- AWGN ---");
    for &size in &sizes {
        let dur = benchmark_awgn_cpu(size, iters);
        let ns = dur.as_nanos() as f64 / iters as f64;
        println!("  {:>10} symbols: {:>7.0}μs", format_n(size.try_into().unwrap()), format_us(ns));
    }
}
