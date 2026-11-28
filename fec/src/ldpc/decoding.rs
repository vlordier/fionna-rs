//! LDPC belief propagation (sum-product) decoding.
//!
//! Iterative message-passing between variable and check nodes using LLRs.

use super::encoding::BaseGraph;
/// Belief propagation update function for check nodes.
#[derive(Clone, Debug)]
pub enum UpdateFunction {
    /// Sum-product (exact).
    Sum,
    /// Min-sum (approximation).
    MinSum,
    /// Offset-corrected min-sum.
    OffsetMinSum { offset: f32 },
    /// Tanh-domain sum-product.
    Tanh,
    /// Phi-function (log-domain).
    Phi,
}

/// LDPC belief propagation decoder.
pub struct LDPCBPDecoder {
    pub parity_check_matrix: Vec<Vec<usize>>,
    pub max_iterations: usize,
    pub update_fn: UpdateFunction,
}

impl LDPCBPDecoder {
    /// Create a new BP decoder.
    ///
    /// # Arguments
    /// * `parity_check_matrix` — Sparse H: each row is a list of column indices where H = 1.
    /// * `max_iterations` — Maximum number of iterations.
    /// * `update_fn` — Check node update function.
    pub fn new(parity_check_matrix: Vec<Vec<usize>>, max_iterations: usize, update_fn: UpdateFunction) -> Self {
        Self {
            parity_check_matrix,
            max_iterations,
            update_fn,
        }
    }

    /// Decode received LLRs using belief propagation.
    ///
    /// # Arguments
    /// * `received_llrs` — Channel LLRs for each bit position.
    ///
    /// # Returns
    /// Hard-decoded bits (0 or 1).
    pub fn decode(&self, received_llrs: &[f32]) -> Vec<u8> {
        let n = received_llrs.len();
        let num_checks = self.parity_check_matrix.len();

        // Messages: c2v[check][var] = message from check to var
        let mut c2v = vec![vec![0.0f32; n]; num_checks];
        // Messages: v2c[var][check] = message from var to check
        let mut v2c = vec![vec![0.0f32; num_checks]; n];

        for iteration in 0..self.max_iterations {
            // ── Check-to-variable updates ──
            for ci in 0..num_checks {
                let cols = &self.parity_check_matrix[ci];
                if cols.is_empty() {
                    continue;
                }

                for &vi in cols {
                    // Compute check node update excluding v2c[vi][*ci]
                    let msgs: Vec<f32> = cols
                        .iter()
                        .filter(|&&v| v != vi)
                        .map(|&v| v2c[v][ci])
                        .collect();

                    c2v[ci][vi] = self.cn_update(&msgs);
                }
            }

            // ── Variable-to-check updates ──
            for vi in 0..n {
                let cols = &self.parity_check_matrix
                    .iter()
                    .enumerate()
                    .filter(|(_, row)| row.contains(&vi))
                    .map(|(ci, _)| ci)
                    .collect::<Vec<_>>();

                for ci in cols {
                    let sum: f32 = cols.iter()
                        .filter(|&&c| c != *ci)
                        .map(|c| c2v[*c][vi])
                        .sum();
                    v2c[vi][*ci] = received_llrs[vi] + sum;
                }
            }

            // ── Hard decision ──
            let mut decoded = vec![0u8; n];
            for vi in 0..n {
                let cols = &self.parity_check_matrix
                    .iter()
                    .enumerate()
                    .filter(|(_, row)| row.contains(&vi))
                    .map(|(ci, _)| ci)
                    .collect::<Vec<_>>();

                let llr: f32 = cols.iter().map(|&ci| v2c[vi][ci]).sum::<f32>() + received_llrs[vi];
                decoded[vi] = if llr < 0.0 { 1u8 } else { 0u8 };
            }
            // ── Syndrome check ──
            if self.syndrome_check(&decoded) {
                return decoded;
            }

            // Safety: limit iterations
            if iteration >= 1000 {
                break;
            }
        }

        // Return final hard decision
        let mut decoded = vec![0u8; n];
        for vi in 0..n {
            let cols = &self.parity_check_matrix
                .iter()
                .enumerate()
                .filter(|(_, row)| row.contains(&vi))
                .map(|(ci, _)| ci)
                .collect::<Vec<_>>();
            let llr: f32 = cols.iter().map(|&ci| v2c[vi][ci]).sum::<f32>() + received_llrs[vi];
            decoded[vi] = if llr < 0.0 { 1u8 } else { 0u8 };
        }
        decoded
    }

    /// Check if decoded bits satisfy all parity checks.
    fn syndrome_check(&self, decoded: &[u8]) -> bool {
        for row in &self.parity_check_matrix {
            let mut sum: i32 = 0;
            for &col in row {
                sum += decoded[col] as i32;
            }
            if (sum % 2 + 2) % 2 != 0 {
                return false;
            }
        }
        true
    }

    /// Check node update based on configured function.
    fn cn_update(&self, msg_v2c: &[f32]) -> f32 {
        if msg_v2c.is_empty() {
            return 0.0;
        }

        match &self.update_fn {
            UpdateFunction::Sum => {
                // Sum-product: boxplus operation
                let mut result = msg_v2c[0];
                for &m in &msg_v2c[1..] {
                    result = self.boxplus(result, m);
                }
                result
            }
            UpdateFunction::MinSum => {
                let sign: i32 = msg_v2c.iter().map(|&m| if m >= 0.0 { 1 } else { -1 }).product();
                let min_abs = msg_v2c.iter().map(|&m| m.abs()).fold(f32::INFINITY, f32::min);
                sign as f32 * min_abs
            }
            UpdateFunction::OffsetMinSum { offset } => {
                let sign: i32 = msg_v2c.iter().map(|&m| if m >= 0.0 { 1 } else { -1 }).product();
                let min_abs = msg_v2c.iter().map(|&m| m.abs()).fold(f32::INFINITY, f32::min);
                let corrected = (min_abs - offset).max(0.0);
                sign as f32 * corrected
            }
            UpdateFunction::Tanh => {
                let product: f32 = msg_v2c.iter().map(|&m| m.signum()).product();
                let log_product: f32 = msg_v2c.iter()
                    .map(|&m| m.abs().ln().max(-20.0))
                    .sum();
                let result = -log2_exp(-log_product);
                product.signum() * result
            }
            UpdateFunction::Phi => {
                // Log-domain: phi(x) = ln((e^x + 1)/(e^x - 1))
                let mut result: f32 = 0.0;
                for &m in msg_v2c {
                    let abs_m = m.abs().max(1e-10);
                    let phi_val = ( (-abs_m).exp() + 1.0 ).ln() - ((-abs_m).exp() - 1.0).max(1e-20).ln();
                    result = self.boxplus(result, phi_val * m.signum());
                }
                result
            }
        }
    }

    /// Boxplus operation: a ⊕ b = -ln((1+e^{-|a|})(1+e^{-|b|}) / ((1-e^{-|a|})(1-e^{-|b|}))) * sign(a*b)
    fn boxplus(&self, a: f32, b: f32) -> f32 {
        let sign = a.signum() * b.signum();
        if sign == 0.0 {
            return 0.0;
        }
        let t1 = a.abs().tanh();
        let t2 = b.abs().tanh();
        let product = t1 * t2;
        if (1.0 - product).abs() < 1e-10 {
            return f32::INFINITY * sign;
        }
        let result = ((1.0 + product) / (1.0 - product)).ln();
        sign * result
    }
}

/// Helper: -ln(1 - e^{-x}).
fn log2_exp(x: f32) -> f32 {
    -((-x as f32).exp() - 1.0).max(-80.0)
}

/// 5G NR LDPC decoder.
pub struct LDPC5GDecoder {
    encoder: super::encoding::LDPC5GEncoder,
    max_iterations: usize,
    llr_max: f32,
}

impl LDPC5GDecoder {
    /// Create a new 5G NR LDPC decoder from an encoder.
    ///
    /// # Arguments
    /// * `encoder` — The encoder carrying all code parameters (k, z_p, n).
    /// * `max_iterations` — Maximum number of BP iterations.
    /// * `llr_max` — Clipping threshold for filler/channel LLRs (0 disables).
    pub fn new(
        encoder: super::encoding::LDPC5GEncoder,
        max_iterations: usize,
        llr_max: f32,
    ) -> Self {
        Self {
            encoder,
            max_iterations,
            llr_max,
        }
    }

    /// Decode received rate-matched LLRs into `k` info bits.
    ///
    /// `received` must have length `n` (the encoder's shortened codeword
    /// length), matching the encoder's `output_bits`.
    pub fn decode(&self, received: &[f32]) -> Vec<u8> {
        let enc = &self.encoder;
        let z = enc.z;
        let k = enc.k;
        let k_ldpc = enc.k_ldpc;
        let n_ldpc = enc.n_ldpc;
        let n_cb = n_ldpc - 2 * z;
        let k_filler = k_ldpc - k;
        let buf_len = n_cb - k_filler;
        assert!(
            received.len() <= buf_len,
            "received length {} must be <= n_cb_comp {}",
            received.len(),
            buf_len
        );

        // Reassemble full 5G buffer (2z punctured positions + info + filler + tail).
        // Received LLRs are the shortened rate-matched codeword; remaining
        // positions are zero-padded and then overwritten by the filler part.
        let n_sys_rm = k - 2 * z;
        let mut llr_buf = vec![0.0f32; buf_len];
        llr_buf[..received.len()].copy_from_slice(received);
        let mut llr_5g = vec![0.0f32; n_ldpc];
        llr_5g[..2 * z].fill(0.0);
        llr_5g[2 * z..2 * z + n_sys_rm].copy_from_slice(&llr_buf[..n_sys_rm]);
        let filler_val = -self.llr_max;
        let filler_start = 2 * z + n_sys_rm;
        llr_5g[filler_start..filler_start + k_filler].fill(filler_val);
        let tail_start = filler_start + k_filler;
        llr_5g[tail_start..].copy_from_slice(&llr_buf[n_sys_rm..]);

        // Clip channel LLRs (except first 2z, which are punctured/zero)
        if self.llr_max > 0.0 {
            for (i, v) in llr_5g.iter_mut().enumerate() {
                if i >= 2 * z {
                    *v = v.clamp(-self.llr_max, self.llr_max);
                }
            }
        }

        // Sparse H
        let h_rows = &enc.h_full().rows;
        let num_cns = h_rows.len();
        let num_vns = n_ldpc;

        // Variable-to-check and check-to-variable messages
        // Variable-to-check map (built once)
        let mut vn_checks: Vec<Vec<usize>> = vec![Vec::new(); num_vns];
        for (ci, cols) in h_rows.iter().enumerate() {
            for &vi in cols {
                vn_checks[vi].push(ci);
            }
        }

        let mut v2c: Vec<Vec<f32>> = vec![vec![0.0; num_cns]; num_vns];
        let mut c2v: Vec<Vec<f32>> = vec![vec![0.0; num_vns]; num_cns];

        for _ in 0..self.max_iterations {
            // CN update: boxplus-phi (extrinsic)
            for ci in 0..num_cns {
                let cols = &h_rows[ci];
                let m = cols.len();
                if m == 0 {
                    continue;
                }
                let mut phi_vals = vec![0.0f32; m];
                let mut phi_sum = 0.0f32;
                for (idx, &vi) in cols.iter().enumerate() {
                    let pv = phi(v2c[vi][ci].abs());
                    phi_vals[idx] = pv;
                    phi_sum += pv;
                }
                for (idx, &vi) in cols.iter().enumerate() {
                    let msg_sum = phi_sum - phi_vals[idx];
                    let msg_phi = phi(msg_sum);
                    let sign = cols
                        .iter()
                        .filter(|&&v| v != vi)
                        .map(|&v| v2c[v][ci].signum() as i32)
                        .product::<i32>();
                    c2v[ci][vi] = sign as f32 * msg_phi;
                }
            }

            // VN update: sum (extrinsic)
            for vi in 0..num_vns {
                let checks = &vn_checks[vi];
                let mut total = llr_5g[vi];
                for &ci in checks {
                    total += c2v[ci][vi];
                }
                for &ci in checks {
                    v2c[vi][ci] = total - c2v[ci][vi];
                }
            }
        }

        // Hard decision (positive LLR → bit 1)
        let mut decoded = vec![0u8; num_vns];
        for vi in 0..num_vns {
            let mut total = llr_5g[vi];
            for &ci in &vn_checks[vi] {
                total += c2v[ci][vi];
            }
            decoded[vi] = if total > 0.0 { 1u8 } else { 0u8 };
        }

        // Info bits live at 5G positions 0..k (first 2z of them are punctured,
        // but they are still constrained by the graph and recovered)
        decoded[..k].to_vec()
    }
}

/// phi(x) = -ln(tanh(x/2)), numerically stable.
fn phi(x: f32) -> f32 {
    if x <= 1e-10 {
        f32::MAX / 4.0
    } else {
        let tanh_half = (x * 0.5).tanh();
        -(tanh_half.max(1e-10)).ln()
    }
}

// Simplified offset tables for BG1 (partial, full table from 38.212)
const BG1_OFFSETS: &[(usize, usize, i32)] = &[];
const BG2_OFFSETS: &[(usize, usize, i32)] = &[];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simple_ldpc_decode_noiseless() {
        // Simple (6,3) code: H = [[1,1,0,1,0,0],[1,0,1,0,1,0],[0,1,1,0,0,1]]
        let h = vec![
            vec![0, 1, 3],
            vec![0, 2, 4],
            vec![1, 2, 5],
        ];
        let decoder = LDPCBPDecoder::new(h, 50, UpdateFunction::Sum);

        // Noiseless channel: all LLRs positive for 0, negative for 1
        let llrs = vec![10.0, -10.0, 10.0, -10.0, 10.0, -10.0];
        let decoded = decoder.decode(&llrs);
        assert_eq!(decoded, vec![0, 1, 0, 1, 0, 1]);
    }

    #[test]
    fn test_ldpc_decode_converges() {
        // H = [[1,1,1,0],[1,0,0,1],[0,1,0,1],[0,0,1,1]]
        let h = vec![
            vec![0, 1, 2],
            vec![0, 3],
            vec![1, 3],
            vec![2, 3],
        ];
        let decoder = LDPCBPDecoder::new(h, 50, UpdateFunction::MinSum);

        let llrs = vec![5.0, 5.0, 5.0, 5.0];
        let decoded = decoder.decode(&llrs);
        assert!(decoder.syndrome_check(&decoded));
    }

    #[test]
    fn test_tanh_update() {
        let msgs = vec![2.0, -3.0, 1.5];
        let decoder = LDPCBPDecoder::new(vec![], 1, UpdateFunction::Tanh);
        let result = decoder.cn_update(&msgs);
        // Result should be finite
        assert!(result.is_finite());
    }

    #[test]
    fn test_offset_minsum() {
        let msgs = vec![1.0, 2.0, 3.0];
        let decoder = LDPCBPDecoder::new(vec![], 1, UpdateFunction::OffsetMinSum { offset: 0.5 });
        let result = decoder.cn_update(&msgs);
        assert!(result > 0.0);
        // Min-sum with offset 0.5: min(|1|,|2|,|3|) - 0.5 = 1 - 0.5 = 0.5
    }

    #[test]
    fn test_ldpc_5g_decoder_create() {
        let enc = super::super::encoding::LDPC5GEncoder::new(100, 200, Some(BaseGraph::BG1));
        let dec = LDPC5GDecoder::new(enc, 20, 20.0);
        assert_eq!(dec.max_iterations, 20);
    }

    #[test]
    fn test_ldpc_5g_roundtrip_noiseless() {
        // Encode k bits, decode the rate-matched LLRs, expect recovery.
        let enc = super::super::encoding::LDPC5GEncoder::new(100, 200, None);
        let bits: Vec<u8> = (0..enc.k).map(|i| (i % 3 == 0) as u8).collect();
        let codeword = enc.encode(&bits);
        assert_eq!(codeword.len(), 200);

        let llrs: Vec<f32> = codeword
            .iter()
            .map(|&b| if b == 0 { -10.0 } else { 10.0 })
            .collect();

        let dec = LDPC5GDecoder::new(enc.clone(), 50, 20.0);
        let decoded = dec.decode(&llrs);
        assert_eq!(decoded.len(), enc.k);
        assert_eq!(decoded, bits);
    }
}
