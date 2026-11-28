/// dBm to Watts.
pub fn dbm_to_w(dbm: f32) -> f32 { 1e3 * 10.0_f32.powf(dbm / 10.0) }

/// Watts to dBm.
pub fn w_to_dbm(w: f32) -> f32 { 10.0 * (w / 1e3).log10() }

/// dB to linear.
pub fn db_to_lin(db: f32) -> f32 { 10.0_f32.powf(db / 10.0) }

/// Linear to dB.
pub fn lin_to_db(lin: f32) -> f32 { 10.0 * lin.log10() }

/// Check if scheduled in given slot with given period.
pub fn is_scheduled_in_slot(slot: usize, period: usize) -> bool {
    slot % period == 0
}

/// Spread bits across subcarriers.
pub fn spread_across_subcarriers(num_bits: usize, num_subcarriers: usize) -> Vec<u8> {
    let mut bits = Vec::with_capacity(num_bits);
    for i in 0..num_bits {
        bits.push((i % 2) as u8);
    }
    bits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dbm_to_w_roundtrip() {
        let dbm = 30.0;
        let w = dbm_to_w(dbm);
        assert!((w_to_dbm(w) - dbm).abs() < 0.1);
    }

    #[test]
    fn test_scheduled_in_slot() {
        assert!(is_scheduled_in_slot(0, 5));
        assert!(is_scheduled_in_slot(5, 5));
        assert!(!is_scheduled_in_slot(3, 5));
    }
}
