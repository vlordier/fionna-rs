/// Outer loop link adaptation: adjust MCS based on observed BLER.
pub fn outer_loop_la(current_mcs: u8, bler_observed: f32, bler_target: f32) -> u8 {
    if bler_observed > bler_target + 0.01 {
        current_mcs.saturating_sub(1)
    } else if bler_observed < bler_target - 0.02 {
        current_mcs.saturating_add(1).min(31)
    } else {
        current_mcs
    }
}

/// Inner loop link adaptation: find MCS that meets BLER target for given SINR.
pub fn inner_loop_la(sinr_db: f32) -> u8 {
    // Approximate MCS-SINR thresholds from 3GPP BLER curves at BLER=0.1
    let thresholds: [(f32, u8); 16] = [
        (-3.0, 0), (0.0, 2), (3.0, 5), (5.0, 7),
        (7.0, 9), (9.0, 12), (10.5, 13), (12.0, 16),
        (13.5, 19), (15.0, 22), (16.5, 24), (18.0, 26),
        (20.0, 27), (22.0, 28), (24.0, 29), (26.0, 30),
    ];
    let mut mcs = 0u8;
    for &(thresh, idx) in &thresholds {
        if sinr_db >= thresh {
            mcs = idx;
        } else {
            break;
        }
    }
    mcs
}

/// BLER approximation using logistic function per MCS.
pub fn bler_curve(mcs: u8, sinr_db: f32) -> f32 {
    // Parameters for different MCS ranges
    let (a, sinr_50) = match mcs {
        0..=12 => (0.8, 5.0),
        13..=23 => (1.0, 10.0),
        24..=31 => (1.2, 15.0),
        _ => (1.0, 10.0),
    };
    1.0 / (1.0 + ((sinr_db - sinr_50) * a).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_outer_loop_decreases_mcs() {
        assert_eq!(outer_loop_la(15, 0.15, 0.1), 14);
    }

    #[test]
    fn test_outer_loop_increases_mcs() {
        assert_eq!(outer_loop_la(10, 0.01, 0.1), 11);
    }

    #[test]
    fn test_inner_loop_returns_valid_mcs() {
        let mcs = inner_loop_la(10.0);
        assert!(mcs <= 31);
        assert!(mcs >= 0);
    }
}
