#[test]
fn gpu_smoke_awgn_gpu() {
    let rt = futures::executor::block_on(fionna_gpu::pipeline::GpuContext::create());
    match rt {
        Some(ctx) => {
            let data: Vec<fionna_core::Complex> = (0..256).map(|i| fionna_core::Complex::new(i as f32, 0.0)).collect();
            let out = fionna_gpu::awgn_gpu(&ctx, &data, 0.5).expect("awgn_gpu failed");
            assert_eq!(out.len(), 256);
            println!("GPU OK: first = {:?}", out.first());
        }
        None => println!("GPU unavailable on this machine — skipping"),
    }
}

#[test]
fn gpu_awgn_matches_cpu_statistically() {
    let rt = futures::executor::block_on(fionna_gpu::pipeline::GpuContext::create());
    let ctx = match rt {
        Some(c) => c,
        None => { println!("GPU unavailable — skipping"); return; }
    };
    let n = 4096;
    let noise_var: f32 = 0.5;
    let data: Vec<fionna_core::Complex> = (0..n).map(|i| fionna_core::Complex::new((i % 7) as f32, (i % 5) as f32)).collect();

    let mut cpu_out = vec![fionna_core::Complex::new(0.0, 0.0); n];
    fionna_gpu::awgn_cpu(&data, noise_var as f64, &mut cpu_out);

    let gpu_out = fionna_gpu::awgn_gpu(&ctx, &data, noise_var).expect("awgn_gpu failed");

    // Noise = output - input; compute sample variance of imaginary/real parts
    let cpu_re_var = {
        let noise: Vec<f32> = cpu_out.iter().zip(data.iter()).map(|(o, i)| o.re - i.re).collect();
        let mean = noise.iter().sum::<f32>() / n as f32;
        noise.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32
    };
    let gpu_re_var = {
        let noise: Vec<f32> = gpu_out.iter().zip(data.iter()).map(|(o, i)| o.re - i.re).collect();
        let mean = noise.iter().sum::<f32>() / n as f32;
        noise.iter().map(|v| (v - mean).powi(2)).sum::<f32>() / n as f32
    };
    // complex noise: each of re/im carries variance noise_var on its half
    // (Box-Muller: re = r*sigma*cos, im = r*sigma*sin; each is ~ N(0, sigma^2/2))
    // just require same order of magnitude and close to noise_var/2
    assert!(cpu_re_var > 0.1 && cpu_re_var < 1.5, "CPU noise variance out of range: {cpu_re_var}");
    assert!(gpu_re_var > 0.1 && gpu_re_var < 1.5, "GPU noise variance out of range: {gpu_re_var}");
    // relative error between CPU and GPU noise variance < 50% (both estimate same distribution)
    let rel = (gpu_re_var - cpu_re_var).abs() / cpu_re_var;
    assert!(rel < 0.5, "CPU {} vs GPU {} rel err {:.1}%", cpu_re_var, gpu_re_var, rel * 100.0);
    println!("CPU re var={cpu_re_var:.3} GPU re var={gpu_re_var:.3}");
}
