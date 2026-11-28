/// LDPC Check Node Update — Tanh-domain sum-product (numerically stable).
///
/// Layout (CSR-like):
///   h_row[i] = start index for check i
///   h_col[edge_idx] = column (bit) index for edge
///   v2c[edge_idx] = incoming variable-to-check message on this edge
///   c2v[edge_idx] = outgoing check-to-variable message on this edge
///
/// Each thread processes one check node, computing c2v for all edges at that check.

struct Params {
    num_checks: u32,
    num_ones: u32,
}

@group(0) @binding(0) var<storage, read> h_row: array<u32>;
@group(0) @binding(1) var<storage, read> h_col: array<u32>;
@group(0) @binding(2) var<storage, read> v2c: array<f32>;
@group(0) @binding(3) var<storage, read_write> c2v: array<f32>;
@group(0) @binding(4) var<uniform> params: Params;

// sign function
fn sign(x: f32) -> f32 {
    if (x > 0.0) { return 1.0; }
    if (x < 0.0) { return -1.0; }
    return 0.0;
}

// boxplus: numerically stable LLR addition using tanh identity
// boxplus(a, b) = sign(a*b) * ln((1 + tanh(|a|/2)*tanh(|b|/2)) / (1 - tanh(|a|/2)*tanh(|b|/2)))
fn boxplus(a: f32, b: f32) -> f32 {
    let sa = sign(a);
    let sb = sign(b);
    let prod_sign = sa * sb;
    if (prod_sign == 0.0) { return 0.0; }
    let ta = abs(a) * 0.5;
    let tb = abs(b) * 0.5;
    let t1 = tanh(ta);
    let t2 = tanh(tb);
    let product = t1 * t2;
    let denom = 1.0 - product;
    if (abs(denom) < 1e-7) {
        return 1e10 * prod_sign;
    }
    return prod_sign * ((1.0 + product) / denom).ln();
}

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let check_id = gid.x;
    if (check_id >= params.num_checks) { return; }

    // CSR: find row start/end
    let start = h_row[check_id];
    let end = if (check_id + 1u < params.num_checks) {
        h_row[check_id + 1u]
    } else {
        params.num_ones
    };

    // Compute product of signs and sum of log-tanh-abs values
    var sign_prod: f32 = 1.0;
    var log_tanh_sum: f32 = 0.0;
    let num_edges = end - start;

    for (var e: u32 = start; e < end; e = e + 1u) {
        let m = v2c[e];
        let s = sign(m);
        if (s != 0.0) {
            sign_prod *= s;
            let abs_m = abs(m);
            log_tanh_sum += (abs_m * 0.5).tanh().abs().ln();
        }
    }

    // For each edge, compute c2v excluding that edge's message
    for (var e: u32 = start; e < end; e = e + 1u) {
        let m_e = v2c[e];
        let s_e = sign(m_e);

        if (s_e == 0.0) {
            // Excluded message is zero, result is product of all other signs times exp(sum)
            c2v[e] = sign_prod * log_tanh_sum.exp();
        } else {
            // Remove this message: multiply sign by -1 (sign / s_e = -1),
            // subtract log-tanh(abs_m) from sum
            let new_sign_prod = sign_prod * (-s_e);
            let new_log_tanh_sum = log_tanh_sum - (abs(m_e) * 0.5).tanh().abs().ln();
            c2v[e] = new_sign_prod * new_log_tanh_sum.exp();
        }
    }
}
