//! Fionna GPU compute backend — cross-platform via wgpu/naga.
//!
//! Provides CPU and GPU backends for AWGN channel, LDPC decoding, and MIMO equalization.
//! Supports Metal (macOS), Vulkan (Linux), and DX12 (Windows).

mod backend;
mod awgn_kernel;
mod ldpc_kernel;
mod mimo_kernel;
pub mod pipeline;

pub use backend::{Backend, CpuBackend, GpuBackend, AcceleratedBackend};
pub use awgn_kernel::{awgn_gpu, awgn_cpu};
pub use ldpc_kernel::{ldpc_decode_gpu, ldpc_decode_cpu, LDPCConfig};
pub use mimo_kernel::{lmmse_equalizer_gpu};
pub use pipeline::GpuContext;

#[derive(thiserror::Error, Debug)]
pub enum GpuError {
    #[error("device not available")]
    DeviceNotAvailable,
    #[error("wgpu: {0}")]
    Wgpu(#[from] wgpu::RequestDeviceError),
    #[error("pipeline: {0}")]
    Pipeline(String),
}

pub type GpuResult<T> = std::result::Result<T, GpuError>;
