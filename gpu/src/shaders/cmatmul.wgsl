/// Complex matrix multiply: C = A^H * B (or C = A * B for non-conjugate)
/// All inputs packed as [re0, im0, re1, im1, ...] row-major.
///
/// A: m×k matrix (transposed for A^H)
/// B: m×n matrix
/// C: k×n matrix (output)
///
/// Each thread computes one element C[i][j].

struct Params {
    m: u32,  // rows of A, B
    k: u32,  // cols of A (rows of A^H)
    n: u32,  // cols of B
}

@group(0) @binding(0) var<storage, read> a: array<f32>;
@group(0) @binding(1) var<storage, read> b: array<f32>;
@group(0) @binding(2) var<storage, read_write> c: array<f32>;
@group(0) @binding(3) var<uniform> params: Params;

@compute @workgroup_size(16, 16, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let i = gid.x;
    let j = gid.y;
    if (i >= params.k || j >= params.n) { return; }

    // C[i][j] = sum_{l=0}^{m-1} conj(A[l][i]) * B[l][j]
    // A is stored row-major: A[l][i] = a[l * k + i]
    // conj(A[l][i]) = (a[l*k+i].re, -a[l*k+i].im)
    // B is stored row-major: B[l][j] = b[l * n + j]
    // Complex multiply: (a_re + j*a_im) * (b_re + j*b_im)
    //   = (a_re*b_re - a_im*b_im) + j(a_re*b_im + a_im*b_re)

    var sum_re: f32 = 0.0;
    var sum_im: f32 = 0.0;

    for (var l: u32 = 0u; l < params.m; l = l + 1u) {
        let a_base = l * params.k + i;
        let a_re = a[a_base];
        let a_im = -a[a_base + 1u];  // conjugate: negate imaginary
        let b_base = l * params.n + j;
        let b_re = b[b_base];
        let b_im = b[b_base + 1u];
        sum_re += a_re * b_re - a_im * b_im;
        sum_im += a_re * b_im + a_im * b_re;
    }

    let c_base = i * params.n + j;
    c[c_base] = sum_re;
    c[c_base + params.n] = sum_im;
}
