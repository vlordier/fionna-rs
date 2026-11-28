//! Turbo code BCJR (Max-Log-MAP) decoder.

use crate::turbo_gen_poly;
use crate::interleaving::turbo_interleave_perm;

/// BCJR decoder for a single constituent convolutional code.
#[derive(Clone)]
pub struct BCJRDecoder {
    pub constraint_length: usize,
    pub max_iterations: usize,
    pub generator_poly: (u32, u32),
}

impl BCJRDecoder {
    pub fn new(constraint_length: usize, generator_poly: (u32, u32), max_iterations: usize) -> Self {
        Self {
            constraint_length,
            generator_poly,
            max_iterations,
        }
    }

    pub fn decode(&self, llrs_sys: &[f32], llrs_par: &[f32]) -> Vec<f32> {
        let k = llrs_sys.len();
        let mu: usize = self.constraint_length - 1;
        let num_states: usize = 1 << mu;
        let n = k + mu;


        // Pad parity LLRs to length n for tail transitions
        let mut llrs_par_padded = llrs_par.to_vec();
        while llrs_par_padded.len() < n {
            llrs_par_padded.push(0.0);
        }

        // Pad systematic LLRs to length n for tail transitions
        let mut llrs_sys_padded = llrs_sys.to_vec();
        while llrs_sys_padded.len() < n {
            llrs_sys_padded.push(0.0);
        }
        let mut alpha = vec![vec![-1e10f32; num_states]; n + 1];
        let mut beta = vec![vec![-1e10f32; num_states]; n + 1];
        alpha[0][0] = 0.0;

        for t in 0..n {
            for s in 0..num_states {
                if alpha[t][s] < -50.0 {
                    continue;
                }
                for inp in [0usize, 1] {
                    let next_s = ((s << 1) | inp) & ((1 << mu) - 1);
                    let prev_s = (next_s >> 1) | (inp << (mu - 1));
                    let gamma = self.branch_metric(inp as u8, prev_s as u32, t, &llrs_sys_padded, &llrs_par_padded);
                    let log_prob = alpha[t][s] + gamma;
                    if log_prob > alpha[t + 1][next_s] {
                        alpha[t + 1][next_s] = log_prob;
                    }
                }
            }
        }

        beta[n][0] = 0.0;
        for t in (0..n).rev() {
            for s in 0..num_states {
                if beta[t + 1][s] < -50.0 {
                    continue;
                }
                for inp in [0usize, 1] {
                    let prev_s = (s >> 1) | (inp << (mu - 1));
                    let gamma = self.branch_metric(inp as u8, prev_s as u32, t, &llrs_sys_padded, &llrs_par_padded);
                    let log_prob = beta[t + 1][s] + gamma;
                    if log_prob > beta[t][prev_s] {
                        beta[t][prev_s] = log_prob;
                    }
                }
            }
        }

        let mut llrs = vec![0.0f32; k];
        for t in 0..k {
            let mut log_p0 = -1e10f32;
            let mut log_p1 = -1e10f32;
            for s in 0..num_states {
                for inp in [0usize, 1] {
                    let next_s = ((s << 1) | inp) & ((1 << mu) - 1);
                    let prev_s = (next_s >> 1) | (inp << (mu - 1));
                    let gamma = self.branch_metric(inp as u8, prev_s as u32, t, &llrs_sys_padded, &llrs_par_padded);
                    let log_prob = alpha[t][s] + gamma + beta[t + 1][next_s];
                    if inp == 0 {
                        log_p0 = max_sum_exp_f32(log_p0, log_prob);
                    } else {
                        log_p1 = max_sum_exp_f32(log_p1, log_prob);
                    }
                }
            }
            llrs[t] = (log_p0 - log_p1).max(-20.0).min(20.0);
        }

        llrs
    }

    fn branch_metric(&self, input: u8, _current_state: u32, t: usize, llrs_sys: &[f32], llrs_par: &[f32]) -> f32 {
        let sys_llr: f32 = if t < llrs_sys.len() { llrs_sys[t] } else { 0.0 };
        let par_llr: f32 = if t < llrs_par.len() { llrs_par[t] } else { 0.0 };
        let sign: f32 = if input == 0 { 1.0 } else { -1.0 };
        (sys_llr + par_llr) * sign / 2.0
    }
}

fn max_sum_exp_f32(a: f32, b: f32) -> f32 {
    if a < -50.0 { return b; }
    if b < -50.0 { return a; }
    let m = a.max(b);
    let diff = (a - b).abs();
    m + ((-diff).exp() + 1.0).ln()
}

/// Turbo decoder.
pub struct TurboDecoder {
    pub constraint_length: usize,
    pub generator_poly: (u32, u32),
    num_bits: usize,
    pub max_iterations: usize,
}

impl TurboDecoder {
    pub fn new(constraint_length: usize, max_iterations: usize) -> Self {
        let (g0, g1) = turbo_gen_poly(constraint_length);
        Self {
            constraint_length,
            generator_poly: (g0, g1),
            num_bits: 0,
            max_iterations,
        }
    }

    pub fn decode(&mut self, systematic: &[f32], parity1: &[f32], parity2: &[f32]) -> Vec<u8> {
        let k = systematic.len();
        self.num_bits = k;

        let mu = self.constraint_length - 1;
        let n = k + mu;
        let mut par1_padded = parity1.to_vec();
        while par1_padded.len() < n { par1_padded.push(0.0); }
        let mut par2_padded = parity2.to_vec();
        while par2_padded.len() < n { par2_padded.push(0.0); }
        let bcjr = BCJRDecoder::new(self.constraint_length, self.generator_poly, self.max_iterations);
        let mut extrinsic1 = bcjr.decode(systematic, &par1_padded);

        let perm = turbo_interleave_perm(k);
        let interleaved_ext: Vec<f32> = (0..k).map(|i| extrinsic1[perm[i]]).collect();

        let mut llrs_sys2 = Vec::with_capacity(k);
        for i in 0..k {
            llrs_sys2.push(systematic[i] + interleaved_ext[i]);
        }
        let mut extrinsic2 = bcjr.decode(&llrs_sys2, &par2_padded);

        let inv_perm = inv_permutation(&perm);
        let deinterleaved_ext: Vec<f32> = (0..k).map(|i| extrinsic2[inv_perm[i]]).collect();

        let mut llrs = Vec::with_capacity(k);
        for i in 0..k {
            llrs.push(systematic[i] + deinterleaved_ext[i]);
        }

        llrs.iter().map(|&llr| if llr < 0.0 { 1u8 } else { 0u8 }).collect()
    }

    #[must_use]
    pub const fn num_bits(&self) -> usize {
        self.num_bits
    }

    #[must_use]
    pub const fn constraint_length(&self) -> usize {
        self.constraint_length
    }
}

fn inv_permutation(perm: &[usize]) -> Vec<usize> {
    let n = perm.len();
    let mut inv = vec![0usize; n];
    for (i, &p) in perm.iter().enumerate() {
        inv[p] = i;
    }
    inv
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bcjrr_decoder_create() {
        let decoder = BCJRDecoder::new(4, (0b1111, 0b1011), 10);
        assert_eq!(decoder.constraint_length, 4);
    }

    #[test]
    fn test_bcjrr_decode_convergence() {
        let mut decoder = BCJRDecoder::new(4, (0b1111, 0b1011), 10);
        let sys = vec![10.0, 10.0, 10.0, 10.0];
        let par = vec![10.0, 10.0, 10.0, 10.0];
        let llrs = decoder.decode(&sys, &par);
        assert_eq!(llrs.len(), 4);
    }

    #[test]
    fn test_bcjrr_decode_neg_llrs() {
        let mut decoder = BCJRDecoder::new(4, (0b1111, 0b1011), 10);
        let sys = vec![-10.0; 4];
        let par = vec![-10.0; 4];
        let llrs = decoder.decode(&sys, &par);
        eprintln!("BCJR neg_llrs test: llrs = {:?}", llrs);
        let bits: Vec<u8> = llrs.iter().map(|&llr| if llr < 0.0 { 1 } else { 0 }).collect();
        assert_eq!(bits, vec![1, 1, 1, 1]);
    }

    #[test]
    fn test_turbo_decoder_basic() {
        let mut decoder = TurboDecoder::new(4, 10);
        let sys = vec![10.0, 10.0, 10.0, 10.0, -10.0, 10.0, 10.0, 10.0];
        let par1 = vec![10.0, 10.0, 10.0, 10.0];
        let par2 = vec![10.0, 10.0, 10.0, 10.0];
        let decoded = decoder.decode(&sys, &par1, &par2);
        assert_eq!(decoded.len(), 8);
    }

    #[test]
    fn test_turbo_decoder_noiseless() {
        let mut decoder = TurboDecoder::new(4, 10);
        let sys = vec![20.0; 8];
        let par1 = vec![20.0; 8];
        let par2 = vec![20.0; 8];
        let decoded = decoder.decode(&sys, &par1, &par2);
        assert!(decoded.iter().all(|&b| b == 0));
    }

    #[test]
    fn test_max_sum_exp() {
        assert!((max_sum_exp_f32(0.0, 0.0) - 0.693147181).abs() < 1e-6);
        assert_eq!(max_sum_exp_f32(-100.0, 5.0), 5.0);
        assert_eq!(max_sum_exp_f32(5.0, -100.0), 5.0);
    }

    #[test]
    fn test_inv_permutation() {
        let perm = vec![2, 0, 3, 1];
        let inv = inv_permutation(&perm);
        assert_eq!(inv, vec![1, 3, 0, 2]);
    }
}

