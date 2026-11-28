/// Complex matrix-vector multiply: x = G * y
/// G: k×m matrix, y: m×1 vector, x: k×1 vector
/// All packed as [re0, im0, re1, im1, ...]
///
/// Each thread computes one element of x.

struct Params {
    k: u32,  // rows of G
    m: u32,  // cols of G (rows of y)
}

@group(0) @binding(0) var<storage, read> g: array<f32>;
@group(0) @binding(1) var<storage, read> y: array<f32>;
@group(0) @binding(2) var<storage, read_write> x: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(64)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    if (i >= params.k) { return; }

    var sum_re: f32 = 0.0;
    var sum_im: f32 = 0.0;

    for (var l: u32 = 0u; l < params.m; l = l + 1u) {
        let g_base = i * params.m + l;
        let g_re = g[g_base];
        let g_im = g[g_base + params.m];
        let y_re = y[l * 2u];
        let y_im = y[l * 2u + 1u];
        sum_re += g_re * y_re - g_im * y_im;
        sum_im += g_re * y_im + g_im * y_re;
    }

    x[i * 2u] = sum_re;
    x[i * 2u + 1u] = sum_im;
}
