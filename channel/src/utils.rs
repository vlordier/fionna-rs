//! Channel processing utility functions.

use rand::SeedableRng;

/// Create a deterministic `StdRng` from an explicit seed.
///
/// Production code paths draw from the non-deterministic OS RNG; tests and
/// reproducible experiments pass an explicit seed.
#[inline]
pub fn seeded_rng(seed: u64) -> rand::rngs::StdRng {
    rand::rngs::StdRng::seed_from_u64(seed)
}

/// Box-Muller transform for N(0, 1) using the given Rng.
#[inline]
#[must_use]
pub fn normal_box_muller<R: rand::Rng + ?Sized>(rng: &mut R) -> f32 {
    let u1 = rng.random::<f32>().max(1e-10);
    let u2 = rng.random::<f32>();
    (-2.0_f32 * u1.ln()).sqrt() * (2.0 * std::f32::consts::PI * u2).cos()
}

/// Complex sample with total variance 1.0 (per-component std sqrt(0.5)),
/// matching Sionna's `complex_normal` default.
#[inline]
#[must_use]
pub fn complex_normal_sample<R: rand::Rng + ?Sized>(rng: &mut R) -> fionna_core::Complex {
    let sigma = (0.5_f32).sqrt();
    fionna_core::Complex::new(
        normal_box_muller(rng) * sigma,
        normal_box_muller(rng) * sigma,
    )
}

/// Convert path loss in dB to linear gain.
#[inline]
#[must_use]
pub fn pl_db_to_linear(pl_db: f64) -> f64 {
    10.0_f64.powf(-pl_db / 10.0)
}

/// Compute 3GPP TR 38.901 path loss.
pub fn path_loss_3gpp(
    tx_pos: &[f32; 3],
    rx_pos: &[f32; 3],
    freq_ghz: f32,
    is_up: bool,
    is_umi: bool,
) -> f32 {
    let dx = tx_pos[0] - rx_pos[0];
    let dy = tx_pos[1] - rx_pos[1];
    let dz = tx_pos[2] - rx_pos[2];
    let d_3d = (dx * dx + dy * dy + dz * dz).sqrt();
    let d_2d = (dx * dx + dy * dy).sqrt();
    let fc = freq_ghz;

    if is_up {
        if is_umi {
            28.0 + 22.0 * d_3d.log10() + 20.0 * fc.log10()
        } else {
            36.9 * d_2d.log10() + 26.0 * fc.log10() + 22.0
        }
    } else if is_umi {
        22.7 * d_3d.log10() + 26.0 * fc.log10() + 20.4
    } else {
        let h = rx_pos[2].abs().max(1.0);
        20.0 * d_2d.log10() + 28.0 + 40.0 * h.log10() + 26.0 * fc.log10()
    }
}

/// Convert SNR in dB to noise power.
#[inline]
#[must_use]
pub fn snr_to_noise_power(snr_db: f32, signal_power: f32, _bandwidth_hz: f32) -> f32 {
    signal_power / 10.0_f32.powf(snr_db / 10.0)
}

/// Convert dBm to Watts.
#[inline]
#[must_use]
pub fn dbm_to_w(dbm: f32) -> f32 {
    10.0_f32.powf((dbm - 30.0) / 10.0)
}

/// Convert Watts to dBm.
#[inline]
#[must_use]
pub fn w_to_dbm(w: f32) -> f32 {
    10.0 * w.log10() + 30.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_normal_box_muller_zero_mean() {
        let mut rng = rand::rng();
        let mut sum = 0.0_f64;
        for _ in 0..10000 {
            sum += normal_box_muller(&mut rng) as f64;
        }
        assert!((sum / 10000.0).abs() < 0.05, "Mean should be near 0");
    }

    #[test]
    fn test_dbm_to_w() {
        assert!((dbm_to_w(30.0) - 1.0).abs() < 1e-10);
        assert!((dbm_to_w(0.0) - 0.001).abs() < 1e-10);
    }

    #[test]
    fn test_w_to_dbm() {
        assert!((w_to_dbm(1.0) - 30.0).abs() < 1e-10);
        assert!((w_to_dbm(0.001) - 0.0).abs() < 1e-10);
    }

    #[test]
    fn test_path_loss_uma_los_increases_with_distance() {
        let tx = [0.0f32, 0.0, 25.0];
        let near = [100.0, 0.0, 1.5];
        let far = [1000.0, 0.0, 1.5];
        assert!(path_loss_3gpp(&tx, &far, 2.6, true, true) > path_loss_3gpp(&tx, &near, 2.6, true, true));
    }

    #[test]
    fn test_path_loss_umi_los_increases_with_distance() {
        let tx = [0.0f32, 0.0, 15.0];
        let near = [20.0, 0.0, 1.5];
        let far = [200.0, 0.0, 1.5];
        assert!(path_loss_3gpp(&tx, &far, 3.5, false, true) > path_loss_3gpp(&tx, &near, 3.5, false, true));
    }

    #[test]
    fn test_path_loss_uma_nlos_increases_with_distance() {
        let tx = [0.0f32, 0.0, 25.0];
        let near = [50.0, 0.0, 1.5];
        let far = [500.0, 0.0, 1.5];
        assert!(path_loss_3gpp(&tx, &far, 2.6, true, false) > path_loss_3gpp(&tx, &near, 2.6, true, false));
    }

    #[test]
    fn test_snr_to_noise_power() {
        assert!((snr_to_noise_power(0.0, 1.0, 10e6) - 1.0).abs() < 1e-10);
        assert!((snr_to_noise_power(10.0, 100.0, 10e6) - 10.0).abs() < 1e-10);
    }

    #[test]
    fn test_dbm_w_roundtrip() {
        let w = 0.5_f32;
        assert!((w - dbm_to_w(w_to_dbm(w))).abs() < 1e-6);
    }
}
