/// LDPC Variable Node Update.
///
/// Layout (COO format):
///   h_row[edge_idx] = check (row) index for edge
///   h_col[edge_idx] = bit (column) index for edge
///   llr_ch[bit_idx] = channel LLR for each bit
///   c2v[edge_idx] = incoming check-to-variable message on this edge
///   v2c[edge_idx] = outgoing variable-to-check message on this edge
///
/// Each thread processes one edge. The variable node update is:
///   v2c[edge] = llr_ch[bit] + sum(c2v[other_edges_at_same_bit])
///
/// We precompute for each bit: total_sum = sum of all c2v at that bit
/// Then: v2c[edge] = llr_ch[bit] + total_sum - c2v[edge]

struct Params {
    num_ones: u32,
}

@group(0) @binding(0) var<storage, read> h_row: array<u32>;
@group(0) @binding(1) var<storage, read> h_col: array<u32>;
@group(0) @binding(2) var<storage, read> llr_ch: array<f32>;
@group(0) @binding(3) var<storage, read> c2v: array<f32>;
@group(0) @binding(4) var<storage, read_write> v2c: array<f32>;
@group(0) @binding(5) var<storage, read> bit_sum: array<f32>;
@group(0) @binding(6) var<uniform> params: Params;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    let edge_idx = gid.x;
    if (edge_idx >= params.num_ones) { return; }

    let bit = h_col[edge_idx];
    let total = bit_sum[bit];
    v2c[edge_idx] = llr_ch[bit] + total - c2v[edge_idx];
}
