//! Fionna Ray Tracing — GPU-accelerated radio propagation simulation.
//!
//! Replaces Sionna RT's Mitsuba 3 + Dr.Jit dependency stack with native Rust:
//! - **bvh** crate for BVH ray-scene intersection (no CUDA needed)
//! - **wgpu** crate for GPU compute on Metal (Apple Silicon), Vulkan, or DX12
//! - CPU-only mode via the `bvh` crate's built-in traversal
//!
//! # Architecture
//! ```ignore
//! Scene (Meshes + Materials)
//!   ├── BVH (bounding volume hierarchy for acceleration)
//!   ├── Transmitter (position, antenna pattern, power)
//!   ├── Receiver (position, antenna pattern)
//!   ├── RadioMaterials (reflection, diffraction, scattering)
//!   └── PropagationEngine (CPU: bvh traversal, GPU: wgpu compute)
//! ```
//!
//! # Backend selection
//! ```ignore
//! // CPU-only (default)
//! let engine = PropagationEngine::cpu(scene);
//!
//! // GPU with wgpu (Metal on Apple Silicon)
//! let engine = PropagationEngine::gpu(scene).await?;
//! ```

pub mod scene;
pub mod ray;
pub mod bvh;
pub mod propagation;
pub mod materials;

pub use scene::{Scene, SceneObject, Mesh, Triangle};
pub use ray::{Ray, Intersection};
pub use bvh::BVH;
pub use propagation::{PropagationEngine, Paths, Path};
pub use materials::RadioMaterial;
