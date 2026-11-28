use crate::topology::{BS, UE};

/// Open-loop uplink power control per 3GPP 38.213.
/// P_pusch = min(P_max, p0 + alpha * PL + 10*log10(M) + delta_TF)
pub fn open_loop_uplink_power_control(
    path_loss_db: f32,
    p0_dbm: f32,
    alpha: f32,
    num_prb: usize,
    max_power_dbm: f32,
) -> f32 {
    let p_10logm = 10.0 * (num_prb as f32).log10();
    let p_tx = p0_dbm + alpha * path_loss_db + p_10logm;
    p_tx.min(max_power_dbm)
}

/// Downlink fair power control — proportional fair allocation.
pub fn downlink_fair_power_control(bses: &[BS], ues: &[UE]) -> Vec<f32> {
    let n_bs = bses.len();
    let mut powers = vec![0.0f32; n_bs];
    for ue in ues.iter() {
        if let Some(bs_id) = ue.serving_bs {
            let idx = bs_id as usize;
            if idx < n_bs {
                let sinr_wt = (ue.sinr_db + 100.0).max(0.0);
                powers[idx] += sinr_wt;
            }
        }
    }
    let total: f32 = powers.iter().sum();
    if total > 0.0 {
        for p in powers.iter_mut() {
            *p = *p / total * 46.0; // normalize to max TX power
        }
    }
    powers
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_open_loop_pc() {
        let p = open_loop_uplink_power_control(100.0, -50.0, 0.8, 100, 23.0);
        assert!(p <= 23.0);
    }
}
