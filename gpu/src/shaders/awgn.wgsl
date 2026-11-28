/// AWGN channel: y = x + noise, noise ~ CN(0, sigma²)
/// Input/output: packed [re0, im0, re1, im1, ...]
/// Each workgroup (256 threads) processes 256 complex symbols.

struct KernelParams {
    num_symbols: u32,
    noise_var: f32,
}

@group(0) @binding(0) var<storage, read> input: array<f32>;
@group(0) @binding(1) var<storage, read_write> output: array<f32>;
@group(0) @binding(2) var<uniform> params: KernelParams;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let idx = gid.x;
    if (idx >= params.num_symbols) { return; }

    let base = idx * 2u;
    let x_re = input[base];
    let x_im = input[base + 1u];

    // Hash-based pseudo-random for per-symbol noise
    let h = bitcast<u32>(idx * 2654435761u);
    let u1 = f32((h >> 8u) % 16777216u) / 16777216.0;
    let u2 = f32(h % 16777216u) / 16777216.0;

    // Box-Muller transform for Gaussian noise
    let r = sqrt(-2.0 * log(u1 + 1e-10));
    let theta = 6.283185307179586 * u2;
    let n_re = r * cos(theta);
    let n_im = r * sin(theta);

    let sigma = sqrt(params.noise_var);
    output[base] = x_re + n_re * sigma;
    output[base + 1u] = x_im + n_im * sigma;
}
