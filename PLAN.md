# Fionna Rust: Reimplementation Architecture

## Overview

| Aspect | Sionna RT / Fionna (Python) | Fionna Rust |
|--------|---------------------------|-------------|
| Language | Python 3.11+ | Rust 2021 |
| Ray tracing engine | Mitsuba 3 + Dr.Jit (CUDA/Metal/LLVM) | bvh crate (CPU) + wgpu (GPU) |
| Math backend | torch.complex64 / np.complex64 | Custom Complex<f32> with ndarray |
| GPU acceleration | CUDA / Metal via Dr.Jit | wgpu (Metal/Vulkan/DX12) |
| Formal verification | None | Kani + Verus + Proptest + TLA+ |
| License | Apache-2.0 | Apache-2.0 |

## Workspace Structure

```
fionna-rust/
├── Cargo.toml          # Workspace root
├── core/               # Core types: Complex, ResourceGrid, PilotPattern
├── rt/                 # Ray tracing: BVH, Scene, Materials, PropagationEngine
├── signal/             # Signal processing: FFT, filters, windows
├── ofdm/               # OFDM: modulator, demodulator, resource grids
├── channel/            # Channel models: AWGN, Rayleigh, TDL, CDL, 3GPP TR38901
├── mimo/               # MIMO: detection, equalization, precoding
├── fec/                # FEC: LDPC, Polar, Turbo, Convolutional
├── nr/                 # 5G NR: PUSCH tx/rx, DMRS, scheduling
├── sys/                # System level: topology, link adaptation, metrics
├── gpu/                # wgpu GPU compute backend (not a workspace member in early versions)
├── bench/              # Benchmarks and correctness verification
```

## Phase 1: Core + RT (DONE — ~2,300 lines, 42 tests passing)

### Core Types
- **Complex**: Single-precision complex numbers, power/phase decomposition
  - Matches `np.complex64` / `torch.complex64` semantics
  - Implements `num_traits::Zero`, arithmetic ops, ndarray array support
  - `from_dbm()` / `to_dbm()` for RF power conversion
  
- **ResourceGrid**: OFDM resource grid with strict invariants
  - Validates: `num_ofdm_symbols > 0`, `fft_size > 0`, `cp_length <= fft_size`, etc.
  - Precomputed caches: `num_effective_subcarriers`, `dc_ind`, `bandwidth`
  - Type grid builder: 0=data, 1=pilot, 2=guard, 3=DC

- **PilotPattern**: Trait for pilot patterns (Empty, Kronecker)

### Ray Tracing (RT)
- **Triangle/Mesh**: Bounding volume with face normals, AABB computation
  - OBJ file parser for scene import
  - `Triangle::aabb()` → `[min_x, min_y, min_z, max_x, max_y, max_z]`

- **BVH**: Bounding Volume Hierarchy wrapping `bvh` crate v0.13
  - SAH (Surface Area Heuristic) build
  - **NaN fallback**: Handles rays perpendicular to axes (bvh crate bug: `0 * inf = NaN`)
  - `nearest()` — nearest hit, `hit_all()` — all hits, `intersects()` — boolean
  - Stores `original_index` to map BVH-ordered shapes back to scene triangles

- **Ray**: Möller-Trumbore triangle intersection test
  - Standard algorithm with back-face culling
  - AABB intersection test for acceleration structure traversal

- **RadioMaterial**: Fresnel reflection coefficients
  - Perpendicular and parallel polarization
  - Complex permittivity with lossy materials (conductivity)
  - Presets: air, concrete, glass, wood, water, ground, copper
  - Uses `num-complex::Complex32` for electromagnetic math

- **PropagationEngine**: Path computation
  - LOS detection (ray-triangle intersection)
  - First-order and higher-order reflections
  - Path gain calculation and delay computation

### Backends
- **CPU (default)**: `bvh` crate SAH BVH + manual ray-triangle intersection
  - Works on any hardware (Apple Silicon, x86, ARM)
  - No GPU driver required
  - ~O(log n) traversal + O(n) brute-force fallback for edge cases

- **GPU (planned)**: wgpu compute shaders
  - Metal on Apple Silicon, Vulkan on Linux, DX12 on Windows
  - Parallel ray generation and intersection on GPU
  - wgpu dispatch for `compute_paths` kernel

## Phase 2: Signal Processing + OFDM (DONE — ~3,500 lines, 86 tests passing)

### signal/ — Baseband signal processing
- `ifft()`: Inverse FFT (radix-2 butterfly)
- `fft()`: FFT
- `filter()`: FIR/IIR filtering
- `window()`: Hamming, Hann, Blackman windows
- `upsampling()` / `downsampling()`

### ofdm/ — OFDM modulation
- `OFDMModulator`: Frequency→time (IFFT + cyclic prefix)
- `OFDMDemodulator`: Time→frequency (remove CP + FFT)
- `ResourceGridMapper`: Data→resource grid
- `ResourceGridDemapper`: Resource grid→data

## Phase 3: Channel Models (DONE — ~1,700 lines, 55 tests passing)

### channel/ — Wireless propagation channels
- `AWGNChannel`: Additive white Gaussian noise
- `FlatFadingChannel`: Rayleigh, Rician, Nakagami fading
- `TimeChannel`: Time-varying impulse response
- `3GPP_TR38901`: TDL (Tap Delay Line), CDL (Cluster Delay Line)
- `SpatialCorrelation`: Antenna correlation models

## Phase 4: MIMO + FEC (DONE — ~5,200 lines, 143 tests passing)

### mimo/ — Multiple-input multiple-output
- `StreamManagement`: Stream-to-layer mapping
- `MIMOEqualization`: Zero-forcing, MMSE
- `MIMODetection`: ZF, MMSE, sphere detection
- `MIMOPrecoding`: Water-filling, SVD precoding

### fec/ — Forward error correction
- `LDPC`: Belief propagation decoding (Turbo-style)
- `Polar`: Successive cancellation list decoding
- `Turbo`: MAP decoding with interleaving
- `Convolutional`: Viterbi decoding
- `CRC`: Cyclic redundancy check

## Phase 5: 5G NR (DONE — ~4,200 lines, 98 tests passing)

### nr/ — 5G New Radio physical layer
- `PUSCHTransmitter`: Full PUSCH tx chain (scramble → encode → map → OFDM)
- `PUSCHReceiver`: Full PUSCH rx chain (OFDM → equalize → demap → decode)
- `DMRSConfig`: DMRS pattern configuration
- `TBConfig`: Transport block configuration
- `TBEncoder`/`TBDecoder`: Transport block level encoding/decoding

## Phase 6: Formal Verification (NOT STARTED — specs/ and verification/ empty)

### Kani (Safety proofs)
- BVH traversal: no out-of-bounds access
- Ray-triangle intersection: no arithmetic overflow
- Complex number operations: no NaN propagation in deterministic code
- Resource grid indices: bounds-checked access

### Verus (Functional correctness)
- Fresnel reflection: matches electromagnetic theory
- FFT: bit-reversal + butterfly correctness
- LDPC decoding: parity check satisfaction
- OFDM: time↔frequency domain equivalence

### Proptest (Property-based testing)
- Complex number algebra: commutativity, distributivity
- Resource grid: pilot/data element classification consistency
- Ray tracing: triangle hit invariance under rotation
- Channel models: statistical properties match theory

### TLA+ (System specification)
- Resource grid slot structure
- OFDM symbol timing
- PUSCH transmission sequence
- Channel state machine

## GPU Backend (wgpu)
## TDL Fix (2025-11-27)

Replaced hardcoded 5-tap simplified TDL models with full 3GPP TR 38.901 parameter sets from Sionna:
- **Scalable profiles (A-E):** 23-24 taps from JSON spec, delays × `delay_spread`
- **Fixed-delay profiles (A10-D30):** 10-16 taps with absolute ns delays
- **LoS models (D, E):** specular component on first tap
- **Doppler:** sum-of-sinusoids model (20 sinusoids)


`gpu/` is now a workspace member. Provides AWGN, LDPC, and MIMO kernels with wgpu shaders.
CPU fallback always available; GPU paths exercised in tests (Metal on macOS).
**Note**: Ray-tracing GPU kernel not yet implemented — GPU backend covers signal processing only.

## Comparison to Sionna RT

| Feature | Sionna RT (Python) | Fionna RT (Rust) |
|---------|-------------------|------------------|
| Ray-triangle | Mitsuba 3 (C++) | Custom Möller-Trumbore + bvh |
| Acceleration | Dr.Jit BVH (C++) | bvh crate (SAH) |
| GPU backend | CUDA / Metal (Dr.Jit) | wgpu (Metal/Vulkan/DX12) |
| CPU fallback | Dr.Jit LLVM | bvh crate (built-in) |
| Materials | Pre-built CSV tables | Fresnel equations (real-time) |
| Paths | Automatic differentiation | Numeric only (no gradients) |
| Memory | Python GC | Manual/RAII |
| Safety | Runtime errors | Compile-time + Kani proofs |
| Portability | Python + CUDA/Metal | Any Rust target |
| License | Apache-2.0 | Apache-2.0 |

## Build Commands

```bash
# Build all
cargo build --release

# Run all tests
cargo test --lib

# Run Kani proofs
cargo kani --tests

# Run Proptest
cargo test --lib

# Build with GPU backend
cargo build --release --features gpu --package fionna-rt
```

## Dependencies

| Crate | Purpose | Version |
|-------|---------|---------|
| ndarray | n-dimensional arrays | 0.16 |
| bytemuck | POD/zeroable types | 1.21 |
| rand / rand_distr | Random number generation | 0.9 / 0.5 |
| bvh | BVH construction & traversal | 0.13 |
| nalgebra | Linear algebra (Vector3, Point3) | 0.35 |
| num-complex | Complex numbers for EM math | 0.4 |
| wgpu | GPU compute (optional) | 24 |
| fionna-gpu  | wgpu GPU compute (AWGN/LDPC/MIMO kernels) | 23   |
