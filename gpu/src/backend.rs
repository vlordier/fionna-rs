//! Backend trait and implementations.

use fionna_core::Complex;
use num_traits::Zero;
use crate::pipeline::GpuContext;
use crate::awgn_kernel::{awgn_cpu, awgn_gpu};
use crate::GpuError;

/// Trait for accelerated backends.
pub trait Backend: Send + Sync {
    fn gpu_available(&self) -> bool;
    fn apply_awgn(&self, input: &[Complex], noise_var: f64) -> Vec<Complex>;
    fn sync(&self);
}

pub struct CpuBackend;

impl Backend for CpuBackend {
    fn gpu_available(&self) -> bool { false }
    fn apply_awgn(&self, input: &[Complex], noise_var: f64) -> Vec<Complex> {
        let mut output = vec![Complex::default(); input.len()];
        awgn_cpu(input, noise_var, &mut output);
        output
    }
    fn sync(&self) {}
}

pub struct GpuBackend {
    ctx: GpuContext,
}

impl GpuBackend {
    pub async fn try_new() -> Option<Self> {
        let ctx = GpuContext::create().await?;
        Some(Self { ctx })
    }
    pub fn from_context(ctx: GpuContext) -> Self { Self { ctx } }
}

impl Backend for GpuBackend {
    fn gpu_available(&self) -> bool { true }
    fn apply_awgn(&self, input: &[Complex], noise_var: f64) -> Vec<Complex> {
        match awgn_gpu(&self.ctx, input, noise_var as f32) {
            Ok(output) => output,
            Err(e) => {
                eprintln!("GPU AWGN failed, CPU fallback: {}", e);
                let mut out = vec![Complex::default(); input.len()];
                awgn_cpu(input, noise_var, &mut out);
                out
            }
        }
    }
    fn sync(&self) { self.ctx.poll(); }
}

pub struct AcceleratedBackend {
    cpu: CpuBackend,
    gpu: Option<GpuBackend>,
}

impl AcceleratedBackend {
    pub async fn new(prefer_gpu: bool) -> Self {
        let gpu = if prefer_gpu { GpuBackend::try_new().await } else { None };
        Self { cpu: CpuBackend, gpu }
    }
    fn active(&self) -> &dyn Backend {
        self.gpu.as_ref().map(|g| g as &dyn Backend).unwrap_or(&self.cpu)
    }
}

impl Backend for AcceleratedBackend {
    fn gpu_available(&self) -> bool { self.gpu.is_some() }
    fn apply_awgn(&self, input: &[Complex], noise_var: f64) -> Vec<Complex> {
        self.active().apply_awgn(input, noise_var)
    }
    fn sync(&self) {
        if let Some(ref gpu) = self.gpu { gpu.sync(); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_backend_no_noise() {
        let input: Vec<Complex> = vec![Complex::new(1.0, 0.0); 100];
        let backend = CpuBackend;
        let output = backend.apply_awgn(&input, 0.0);
        for (a, b) in input.iter().zip(output.iter()) {
            assert!((a.re - b.re).abs() < 1e-10);
            assert!((a.im - b.im).abs() < 1e-10);
        }
    }
}
