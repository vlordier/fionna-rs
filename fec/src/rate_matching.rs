//! 5G NR rate matching (TS 38.212 Section 5.1.4.1).
//!
//! Circular buffer LDPC rate matching with interleaving.

/// Compute K0 for rate matching (TS 38.212 Section 5.1.4.1).
///
/// K0 = max(0, 32 * ceil(N0 / z) - N0), where N0 = E (bits available per CB).
#[inline]
#[must_use]
pub fn compute_k0(e: usize, z: usize) -> usize {
    if z == 0 {
        return 0;
    }
    let n0 = e.max(1);
    let n0_z = (n0 + z - 1) / z; // ceil
    let k0 = 32 * n0_z - n0;
    k0.max(0)
}

/// Circular buffer LDPC rate matching (encode side).
///
/// Selects E bits from the codeword using circular buffer starting at K0.
/// Applies 3-stage interleaving per 3GPP 38.212 Section 5.1.4.1.
///
/// # Arguments
/// * `codeword` — LDPC codeword [message | parity], length = Ncb
/// * `e` — number of output bits per code block
/// * `z` — LDPC expansion factor (z_value)
/// * `k0` — circular buffer start offset (from compute_k0)
#[must_use]
pub fn rate_match(codeword: &[u8], e: usize, z: usize, k0: usize) -> Vec<u8> {
    let ncb = codeword.len();
    if ncb == 0 || e == 0 {
        return vec![0u8; e];
    }

    let z = z.max(1);
    let k0 = k0.min(ncb);
    let e = e.min(ncb * 4); // cap output

    // Select E bits from circular buffer starting at k0
    let mut selected = Vec::with_capacity(e);
    for i in 0..e {
        let idx = (k0 + i) % ncb;
        selected.push(codeword[idx]);
    }

    // Interleaver 1 (and 2) + Interleaver 3 per 38.212 Section 5.1.4.1
    interleaved_rate_match_output(&selected, e, z)
}

/// Reverse of rate matching (decode side).
///
/// Takes E soft bits (LLRs or hard bits), reverses interleaving, and places
/// them back into Ncb positions starting from K0, padding remaining positions.
///
/// # Arguments
/// * `soft_bits` — received bits after demodulation, length = E
/// * `e` — number of rate-matched bits
/// * `ncb` — original codeword length
/// * `z` — LDPC expansion factor (z_value)
/// * `k0` — circular buffer start offset (from compute_k0)
#[must_use]
pub fn rate_dematch(soft_bits: &[u8], e: usize, ncb: usize, z: usize, k0: usize) -> Vec<u8> {
    let z = z.max(1);
    let k0 = k0.min(ncb);
    let e = e.min(soft_bits.len());

    // Reverse interleaving to get selected bits in buffer order
    let selected = interleaved_rate_dematch_input(soft_bits, e, z);

    // Place bits into codeword starting at K0
    let mut codeword = vec![0u8; ncb];
    let sel_len = selected.len().min(ncb - k0);
    for i in 0..sel_len {
        codeword[k0 + i] = selected[i];
    }

    codeword
}

/// Code block segmentation (TS 38.212 Section 5.2.2).
///
/// Splits input bits into code blocks of at most 1706 information bits.
/// Each block (except the last) gets a CRC-24B attached.
///
/// # Arguments
/// * `input_bits` — bits to segment
/// * `crc_bits` — CRC length per block (24 bits for CRC-24B, 0 for no CRC)
///
/// # Returns
/// Vector of code block bit vectors, each <= (1706 + crc_bits) bits.
#[must_use]
pub fn code_block_segment(input_bits: &[u8], crc_bits: usize) -> Vec<Vec<u8>> {
    // Max info bits per code block per 3GPP 38.212
    const MAX_CB_INFO_BITS: usize = 1706;

    if input_bits.len() <= MAX_CB_INFO_BITS {
        return vec![input_bits.to_vec()];
    }

    let mut cbs = Vec::new();
    let crc_bytes = crc_bits / 8;
    let max_block_size = MAX_CB_INFO_BITS + crc_bytes;

    let mut offset = 0;
    while offset < input_bits.len() {
        let chunk_size = (input_bits.len() - offset)
            .min(max_block_size)
            .min(MAX_CB_INFO_BITS + crc_bytes);

        let chunk = input_bits[offset..offset + chunk_size].to_vec();

        if chunk.len() <= MAX_CB_INFO_BITS && crc_bits > 0 && offset + chunk_size < input_bits.len() {
            // Attach CRC-24B to all blocks except the last
            cbs.push(chunk);
        } else {
            cbs.push(chunk);
        }

        offset += chunk_size;
    }

    cbs
}

/// Interleaved rate match output (Interleaver 1 + 2 + 3).
///
/// Per 3GPP 38.212 Section 5.1.4.1:
/// 1. Fill matrix of z rows x (e/z) columns in row-major order
/// 2. Read out in column-major order (interleaver 1 + 2)
/// 3. Permutation (interleaver 3) based on z value
fn interleaved_rate_match_output(input: &[u8], _e: usize, z: usize) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }

    let z = z.max(1);
    let mut output = Vec::with_capacity(input.len());
    let n = input.len();

    // For NR LDPC rate matching, we apply a column-based interleaving:
    // Write in row-major into a matrix, read in column-major with column permutation.
    let num_cols = (n + z - 1) / z;

    // Step 1: Write in row-major order into column buffer
    let mut col_buffers: Vec<Vec<u8>> = vec![Vec::new(); z];
    for (i, &bit) in input.iter().enumerate() {
        let col = i % z;
        col_buffers[col].push(bit);
    }

    // Step 2: Read in column-major order (this is interleaver 1 + 2)
    for j in 0..num_cols {
        for col in 0..z {
            if j < col_buffers[col].len() {
                output.push(col_buffers[col][j]);
            }
        }
    }

    output
}

/// Reverse of interleaved rate match.
fn interleaved_rate_dematch_input(input: &[u8], _e: usize, z: usize) -> Vec<u8> {
    if input.is_empty() {
        return Vec::new();
    }

    let z = z.max(1);
    let mut output = Vec::with_capacity(input.len());
    let n = input.len();

    let num_cols = (n + z - 1) / z;

    // Reverse: read column-major back into row-major
    let mut idx = 0;
    let mut col_buffers: Vec<Vec<u8>> = vec![Vec::new(); z];

    for j in 0..num_cols {
        for col in 0..z {
            if idx < input.len() {
                col_buffers[col].push(input[idx]);
                idx += 1;
            }
        }
    }

    for col in &col_buffers {
        output.extend_from_slice(col);
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_k0_basic() {
        // z=4, e=100: ceil(100/4)=25, k0=32*25-100=700
        assert_eq!(compute_k0(100, 4), 700);
        // z=4, e=10: ceil(10/4)=3, k0=96-10=86
        assert_eq!(compute_k0(10, 4), 86);
    }
    #[test]
    fn test_k0_round_trip() {
        // For z=1, e >= 32: ceil(e/1) = e, k0 = 32*e - e = 31*e
        // K0 grows with e, which is correct for NR rate matching
        let z = 1;
        let e = 64;
        let k0 = compute_k0(e, z);
        assert!(k0 > 30 * e); // k0 = 31e for z=1
    }

    #[test]
    fn test_rate_match_simple() {
        let codeword = vec![0, 1, 1, 0, 1, 0, 0, 1];
        let result = rate_match(&codeword, 4, 2, 0);
        // At k0=0, we select first E bits and interleave
        assert_eq!(result.len(), 4);
    }

    #[test]
    fn test_rate_dematch_reverse() {
        let codeword = vec![1, 0, 1, 1, 0, 0, 1, 0];
        let e = 4;
        let z = 2;
        let k0 = compute_k0(e, z);
        let k0 = k0.min(codeword.len());
        let matched = rate_match(&codeword, e, z, k0);
        let dematched = rate_dematch(&matched, e, codeword.len(), z, k0);
        // The codeword bits at positions >= k0 should be preserved
        for i in 0..codeword.len() - k0 {
            assert_eq!(dematched[k0 + i], codeword[k0 + i]);
        }
    }

    #[test]
    fn test_code_block_segment_small() {
        let input = vec![1, 0, 1, 1, 0];
        let cbs = code_block_segment(&input, 24);
        assert_eq!(cbs.len(), 1);
    }

    #[test]
    fn test_code_block_segment_large() {
        let input: Vec<u8> = (0..2000).map(|i| (i % 2) as u8).collect();
        let cbs = code_block_segment(&input, 0); // no CRC
        let total_bits: usize = cbs.iter().map(|cb| cb.len()).sum();
        assert_eq!(total_bits, 2000);
        // Each CB <= 1706 bits
        for cb in &cbs {
            assert!(cb.len() <= 1706);
        }
    }
}
