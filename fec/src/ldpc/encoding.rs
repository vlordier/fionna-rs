//! LDPC (Low-Density Parity-Check) encoding for 5G NR — faithful port of
//! Sionna's `LDPC5GEncoder` (3GPP TS 38.212 Sec 5.2/5.4).
//!
//! Uses the real BG1/BG2 basegraph tables embedded under `ldpc/data/`.
//! Encoding uses the systematic construction from 38.212:
//!   p_a = hm_b_inv @ hm_a @ s
//!   p_b = hm_c1 @ s ^ hm_c2 @ p_a
//!   c   = [s | p_a | p_b]
//! followed by compression + puncturing (2z skip) and truncation to n bits.

use super::tables::{self, BaseGraphForTables};

/// 5G NR LDPC base graph selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BaseGraph {
    /// Base graph 1 — higher rate codes (r > 0.67).
    BG1,
    /// Base graph 2 — lower rate codes (r <= 0.67).
    BG2,
}

impl BaseGraph {
    fn as_tables(self) -> BaseGraphForTables {
        match self {
            BaseGraph::BG1 => BaseGraphForTables::BG1,
            BaseGraph::BG2 => BaseGraphForTables::BG2,
        }
    }
}

/// Sparse GF(2) matrix: row i lists the column indices where H[i][j] == 1.
#[derive(Clone, Debug, Default)]
pub struct SparseMatrix {
    pub rows: Vec<Vec<usize>>,
}

impl SparseMatrix {
    pub fn new(num_rows: usize) -> Self {
        Self { rows: vec![Vec::new(); num_rows] }
    }

    pub fn set_cell(&mut self, row: usize, cols: impl IntoIterator<Item = usize>) {
        self.rows[row] = cols.into_iter().collect();
    }

    /// GF(2) matrix-vector product.
    pub fn matvec(&self, v: &[u8]) -> Vec<u8> {
        self.rows
            .iter()
            .map(|cols| {
                let mut s = 0u8;
                for &c in cols {
                    s ^= v[c];
                }
                s
            })
            .collect()
    }
}

/// Real 5G NR LDPC encoder (BG1/BG2, 3GPP TS 38.212 Sec 5.2.2 / 5.4).
#[derive(Clone, Debug)]
pub struct LDPC5GEncoder {
    pub base_graph: BaseGraph,
    pub k: usize,
    pub n: usize,
    pub z: usize,
    pub i_ls: usize,
    pub k_b: usize,
    pub k_ldpc: usize,
    pub n_ldpc: usize,
    rows_bm: usize,
    hm_a: SparseMatrix,
    hm_b_inv: SparseMatrix,
    hm_c1: SparseMatrix,
    hm_c2: SparseMatrix,
    h_full: SparseMatrix,
}

impl LDPC5GEncoder {
    /// Maximum feasible shortened length for a given k and base graph.
    ///
    /// Equals `k + (n_ldpc - k_ldpc) - 2z` (TS 38.212 Sec 5.4.1.1).
    pub fn max_feasible_length(k: usize, bg: BaseGraph) -> usize {
        let (z, _i_ls, _k_b, k_ldpc) = tables::select_lifting(k, bg.as_tables());
        let cols = match bg {
            BaseGraph::BG1 => tables::BG1_COLS,
            BaseGraph::BG2 => tables::BG2_COLS,
        };
        let n_ldpc = cols * z;
        let buf_len = k + (n_ldpc - k_ldpc) - 2 * z;
        // 3GPP 38.212 Sec 5.2.2: BG1 coderate >= 1/3, BG2 >= 1/5
        let rate_cap = match bg {
            BaseGraph::BG1 => 3 * k,
            BaseGraph::BG2 => 5 * k,
        };
        buf_len.min(rate_cap)
    }

    /// Create a new encoder for the given info bits (`k`) and output bits (`n`).
    ///
    /// `bg` of `None` selects BG1/BG2 per TS 38.212 Sec 5.2.2.
    ///
    /// # Panics
    /// Panics if the parameters are inconsistent (k/n out of range, or n
    /// exceeds the maximum feasible length `k - 2z + (n_ldpc - k_ldpc)`).
    pub fn new(k: usize, n: usize, bg: Option<BaseGraph>) -> Self {
        assert!(k > 0 && n > 0, "k and n must be positive");
        assert!(k <= 3824 + 256, "k too large");

        let coderate = k as f64 / n as f64;
        let bg_choice = match bg {
            Some(b) => b,
            None => {
                if k <= 292 {
                    BaseGraph::BG2
                } else if k <= 3824 && coderate <= 0.67 {
                    BaseGraph::BG2
                } else if coderate <= 0.25 {
                    BaseGraph::BG2
                } else {
                    BaseGraph::BG1
                }
            }
        };

        // Consistency checks from 38.212
        match bg_choice {
            BaseGraph::BG1 => {
                assert!(k <= 8448, "K is not supported by BG1 (too large), k={k}");
                assert!(coderate >= 1.0 / 3.0, "Only coderate>1/3 supported for BG1");
            }
            BaseGraph::BG2 => {
                assert!(k <= 3840, "K is not supported by BG2 (too large), k={k}");
                assert!(coderate >= 1.0 / 5.0, "Only coderate>1/5 supported for BG2");
            }
        }

        let tables_bg = bg_choice.as_tables();
        let (z, i_ls, k_b, k_ldpc) = tables::select_lifting(k, tables_bg);
        let (bm_rows, bm_cols) = match bg_choice {
            BaseGraph::BG1 => (tables::BG1_ROWS, tables::BG1_COLS),
            BaseGraph::BG2 => (tables::BG2_ROWS, tables::BG2_COLS),
        };
        let n_ldpc = bm_cols * z;

        // Feasibility: n <= buf_len where buf_len = k + (n_ldpc - k_ldpc) - 2z
        let buf_len = k + (n_ldpc - k_ldpc) - 2 * z;
        assert!(
            n <= buf_len,
            "n={n} exceeds feasible length buf_len={buf_len} for bg={:?} z={z} k={k}",
            bg_choice
        );

        let bm = tables::load_bm(tables_bg, i_ls);

        // Split basegraph into 4 x k_b blocks
        let bm_a = bm[0..4].iter().map(|row| row[0..k_b].to_vec()).collect::<Vec<_>>();
        let bm_b = bm[0..4].iter().map(|row| row[k_b..k_b + 4].to_vec()).collect::<Vec<_>>();
        let bm_c1 = bm[4..].iter().map(|row| row[0..k_b].to_vec()).collect::<Vec<_>>();
        let bm_c2 = bm[4..].iter().map(|row| row[k_b..k_b + 4].to_vec()).collect::<Vec<_>>();

        let hm_a = tables::lift_bm(&bm_a, z);
        let hm_c1 = tables::lift_bm(&bm_c1, z);
        let hm_c2 = tables::lift_bm(&bm_c2, z);
        let hm_b_inv = find_hm_b_inv(&bm_b, z, bg_choice);
        let h_full = tables::lift_bm(&bm, z);

        let hm_a = sparse_from_rows(hm_a);
        let hm_b_inv = sparse_from_rows(hm_b_inv);
        let hm_c1 = sparse_from_rows(hm_c1);
        let hm_c2 = sparse_from_rows(hm_c2);
        let h_full = sparse_from_rows(h_full);

        Self {
            base_graph: bg_choice,
            k,
            n,
            z,
            i_ls,
            k_b,
            k_ldpc,
            n_ldpc,
            rows_bm: bm_rows,
            hm_a,
            hm_b_inv,
            hm_c1,
            hm_c2,
            h_full,
        }
    }

    /// Expose the full parity-check matrix (rows) for decoding.
    pub fn h_full(&self) -> &SparseMatrix {
        &self.h_full
    }

    pub fn z_value(&self) -> usize {
        self.z
    }

    pub fn k_ldpc(&self) -> usize {
        self.k_ldpc
    }

    pub fn n_ldpc(&self) -> usize {
        self.n_ldpc
    }

    /// Encode `k` info bits into `n` output bits.
    ///
    /// # Panics
    /// Panics if `bits.len() != self.k`.
    pub fn encode(&self, bits: &[u8]) -> Vec<u8> {
        assert_eq!(bits.len(), self.k, "bits length must equal k={}", self.k);

        // Pad to k_ldpc with zeros
        let mut u_fill = vec![0u8; self.k_ldpc];
        u_fill[..self.k].copy_from_slice(bits);

        // Parity: p_a = hm_b_inv @ hm_a @ s
        let p_a_raw = self.hm_a.matvec(&u_fill);
        let p_a = self.hm_b_inv.matvec(&p_a_raw);

        // p_b = hm_c1 @ s ^ hm_c2 @ p_a
        let p_b_1 = self.hm_c1.matvec(&u_fill);
        let p_b_2 = self.hm_c2.matvec(&p_a);
        let p_b: Vec<u8> = p_b_1
            .iter()
            .zip(p_b_2.iter())
            .map(|(a, b)| a ^ b)
            .collect();

        // Full codeword: [s | p_a | p_b]
        let mut c = Vec::with_capacity(self.n_ldpc);
        c.extend_from_slice(&u_fill);
        c.extend_from_slice(&p_a);
        c.extend_from_slice(&p_b);

        // Compress: drop filler bits
        let mut c_no_filler = Vec::with_capacity(self.k + (self.n_ldpc - self.k_ldpc));
        c_no_filler.extend_from_slice(&c[..self.k]);
        c_no_filler.extend_from_slice(&c[self.k_ldpc..]);

        // Puncture first 2z positions
        let c_rm = &c_no_filler[2 * self.z..];

        // Truncate to n bits
        let out_len = self.n.min(c_rm.len());
        c_rm[..out_len].to_vec()
    }

    /// Check that the full n_ldpc codeword satisfies the parity check matrix.
    /// Used to validate the encoding construction.
    pub fn check_parity(&self, full_codeword: &[u8]) -> bool {
        assert_eq!(full_codeword.len(), self.n_ldpc);
        self.h_full.matvec(full_codeword).iter().all(|&b| b == 0)
    }

    /// Build the full pre-rate-match codeword for parity checking.
    pub fn full_codeword(&self, bits: &[u8]) -> Vec<u8> {
        assert_eq!(bits.len(), self.k);
        let mut u_fill = vec![0u8; self.k_ldpc];
        u_fill[..self.k].copy_from_slice(bits);
        let p_a_raw = self.hm_a.matvec(&u_fill);
        let p_a = self.hm_b_inv.matvec(&p_a_raw);
        let p_b_1 = self.hm_c1.matvec(&u_fill);
        let p_b_2 = self.hm_c2.matvec(&p_a);
        let p_b: Vec<u8> = p_b_1
            .iter()
            .zip(p_b_2.iter())
            .map(|(a, b)| a ^ b)
            .collect();
        let mut c = Vec::with_capacity(self.n_ldpc);
        c.extend_from_slice(&u_fill);
        c.extend_from_slice(&p_a);
        c.extend_from_slice(&p_b);
        c
    }
}

fn sparse_from_rows(rows: Vec<Vec<usize>>) -> SparseMatrix {
    SparseMatrix { rows }
}

/// Find hm_b_inv from the basegraph structure (formulaic, per Sionna).
fn find_hm_b_inv(bm_b: &[Vec<i32>], z: usize, bg: BaseGraph) -> Vec<Vec<usize>> {
    // bm_b is 4 rows x 4 cols of shifts
    let pm_a = bm_b[0][0];
    let pm_b_inv = match bg {
        BaseGraph::BG1 => -bm_b[1][0],
        BaseGraph::BG2 => -bm_b[2][0],
    };
    let pm_a = pm_a.rem_euclid(z as i32) as usize;
    let pm_b_inv = pm_b_inv.rem_euclid(z as i32) as usize;

    // ab_inv is a rolled identity: entry row i -> col (i + pm_a + pm_b_inv) % z
    let ab_inv = |i: usize| -> usize { (i + pm_a + pm_b_inv) % z };
    let b_inv = |i: usize| -> usize { (i + pm_b_inv) % z };

    let mut hm_b_inv = vec![Vec::new(); 4 * z];

    // Row 0: b_inv in each sub-block
    for i in 0..z {
        let mut row = Vec::with_capacity(4);
        for j in 0..4 {
            row.push(j * z + b_inv(i));
        }
        hm_b_inv[i] = row;
    }

    // Row 1: [im+ab_inv, ab_inv, ab_inv, ab_inv]
    for i in 0..z {
        let mut row = Vec::with_capacity(8);
        // block 0: identity + ab_inv
        let mut sub = Vec::new();
        sub.push(0 * z + i);
        sub.push(0 * z + ab_inv(i));
        if sub[0] != sub[1] {
            row.push(sub[0]);
            row.push(sub[1]);
        }
        // blocks 1..3: ab_inv only
        for j in 1..4 {
            row.push(j * z + ab_inv(i));
        }
        hm_b_inv[z + i] = row;
    }

    // Row 2: bg-dependent
    for i in 0..z {
        let mut row = Vec::with_capacity(8);
        match bg {
            BaseGraph::BG1 => {
                // [ab_inv, ab_inv, im+ab_inv, im+ab_inv]
                for (j, kind) in ["ab", "ab", "im_ab", "im_ab"].iter().enumerate() {
                    if *kind == "ab" {
                        row.push(j * z + ab_inv(i));
                    } else {
                        let mut sub = Vec::new();
                        sub.push(j * z + i);
                        sub.push(j * z + ab_inv(i));
                        if sub[0] != sub[1] {
                            row.push(sub[0]);
                            row.push(sub[1]);
                        }
                    }
                }
            }
            BaseGraph::BG2 => {
                // [im+ab_inv, im+ab_inv, ab_inv, ab_inv]
                for (j, kind) in ["im_ab", "im_ab", "ab", "ab"].iter().enumerate() {
                    if *kind == "ab" {
                        row.push(j * z + ab_inv(i));
                    } else {
                        let mut sub = Vec::new();
                        sub.push(j * z + i);
                        sub.push(j * z + ab_inv(i));
                        if sub[0] != sub[1] {
                            row.push(sub[0]);
                            row.push(sub[1]);
                        }
                    }
                }
            }
        }
        hm_b_inv[2 * z + i] = row;
    }

    // Row 3: [ab_inv, ab_inv, ab_inv, im+ab_inv]
    for i in 0..z {
        let mut row = Vec::with_capacity(8);
        for j in 0..4 {
            if j < 3 {
                row.push(j * z + ab_inv(i));
            } else {
                let mut sub = Vec::new();
                sub.push(j * z + i);
                sub.push(j * z + ab_inv(i));
                if sub[0] != sub[1] {
                    row.push(sub[0]);
                    row.push(sub[1]);
                }
            }
        }
        hm_b_inv[3 * z + i] = row;
    }

    hm_b_inv
}

/// Check that hm_b_inv is a valid inverse of the lifted hm_b (used in tests).
pub fn check_hm_b_inv(bm_b: &[Vec<i32>], z: usize, bg: BaseGraph) -> bool {
    // Reconstruct hm_b (4z x 4z) from basegraph cells
    // Cell (r, c) -> lifted z*z rolled identity: entry (r*z+i, c*z+(i+shift)%z)
    let mut hm_b: Vec<Vec<usize>> = vec![Vec::new(); 4 * z];
    for r in 0..4 {
        for c in 0..4 {
            let shift = bm_b[r][c];
            if shift < 0 {
                continue;
            }
            let shift = shift as usize % z;
            for i in 0..z {
                let row = r * z + i;
                let col = c * z + (i + shift) % z;
                hm_b[row].push(col);
            }
        }
    }
    let hm_b_inv = find_hm_b_inv(bm_b, z, bg);
    // Verify hm_b_inv * hm_b = I (GF(2))
    // i.e., for each row r, result of hm_b_inv @ hm_b @ e_r = e_r
    for r in 0..4 * z {
        // Compute hm_b @ e_r: (hm_b @ e_r)[c] = hm_b[c][r] = 1 iff r in hm_b[c]
        let mut hm_b_er = vec![0u8; 4 * z];
        for c in 0..4 * z {
            if hm_b[c].contains(&r) {
                hm_b_er[c] ^= 1;
            }
        }
        // Compute hm_b_inv @ (hm_b @ e_r)
        let mut result = vec![0u8; 4 * z];
        for i in 0..4 * z {
            let mut s = 0u8;
            for &c in &hm_b_inv[i] {
                s ^= hm_b_er[c];
            }
            result[i] = s;
        }
        // result should equal e_r
        for i in 0..4 * z {
            let expected = if i == r { 1 } else { 0 };
            if result[i] != expected {
                return false;
            }
        }
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rand_bits(seed: &mut u64, n: usize) -> Vec<u8> {
        // Simple xorshift for determinism
        (0..n)
            .map(|_| {
                *seed ^= *seed << 13;
                *seed ^= *seed >> 7;
                *seed ^= *seed << 17;
                (*seed >> 63) as u8
            })
            .collect()
    }

    #[test]
    fn test_bg1_params() {
        let enc = LDPC5GEncoder::new(100, 150, Some(BaseGraph::BG1));
        assert_eq!(enc.z, 5); // 22*5 = 110 >= 100, min feasible
        assert_eq!(enc.k_b, 22);
    }

    #[test]
    fn test_bg1_encoding_parity_check() {
        let enc = LDPC5GEncoder::new(100, 150, Some(BaseGraph::BG1));
        let mut seed = 0x12345678u64;
        let bits = rand_bits(&mut seed, 100);
        let full = enc.full_codeword(&bits);
        assert!(enc.check_parity(&full), "BG1 encoding must satisfy H @ c = 0");
    }

    #[test]
    fn test_bg2_encoding_parity_check() {
        let enc = LDPC5GEncoder::new(100, 150, Some(BaseGraph::BG2));
        let mut seed = 0xabcdef12u64;
        let bits = rand_bits(&mut seed, 100);
        let full = enc.full_codeword(&bits);
        assert!(enc.check_parity(&full), "BG2 encoding must satisfy H @ c = 0");
    }

    #[test]
    fn test_hm_b_inv_formula_bg1() {
        let enc = LDPC5GEncoder::new(100, 150, Some(BaseGraph::BG1));
        // Access the internal bm by reconstructing via tables and split
        let bm = tables::load_bm(BaseGraphForTables::BG1, enc.i_ls);
        let bm_b = bm[0..4].iter().map(|row| row[enc.k_b..enc.k_b + 4].to_vec()).collect::<Vec<_>>();
        assert!(check_hm_b_inv(&bm_b, enc.z, BaseGraph::BG1));
    }

    #[test]
    fn test_hm_b_inv_formula_bg2() {
        let enc = LDPC5GEncoder::new(100, 150, Some(BaseGraph::BG2));
        let bm = tables::load_bm(BaseGraphForTables::BG2, enc.i_ls);
        let bm_b = bm[0..4].iter().map(|row| row[enc.k_b..enc.k_b + 4].to_vec()).collect::<Vec<_>>();
        assert!(check_hm_b_inv(&bm_b, enc.z, BaseGraph::BG2));
    }

    #[test]
    fn test_encode_output_length() {
        let enc = LDPC5GEncoder::new(100, 150, Some(BaseGraph::BG1));
        let bits = vec![1u8; 100];
        let out = enc.encode(&bits);
        assert_eq!(out.len(), 150);
    }

    #[test]
    fn test_encode_all_zero() {
        let enc = LDPC5GEncoder::new(100, 150, Some(BaseGraph::BG1));
        let bits = vec![0u8; 100];
        let out = enc.encode(&bits);
        // All-zero input should produce all-zero codeword (systematic)
        assert!(out.iter().all(|&b| b == 0));
    }
}
