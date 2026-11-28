/// System-level metrics.
#[derive(Clone, Debug)]
pub struct Metrics {
    pub throughput_mbps: f32,
    pub latency_ms: f32,
    pub bler: f32,
    pub spectral_efficiency: f32,
    pub sinr_db: f32,
}

impl Metrics {
    pub fn new() -> Self {
        Self {
            throughput_mbps: 0.0,
            latency_ms: 0.0,
            bler: 0.0,
            spectral_efficiency: 0.0,
            sinr_db: 0.0,
        }
    }
}

/// Compute throughput from spectral efficiency.
pub fn compute_throughput(spectral_efficiency: f32, bandwidth_mhz: f32, num_slots: usize) -> f32 {
    spectral_efficiency * bandwidth_mhz * (num_slots as f32) * 0.1
}

/// Spectral efficiency from MCS index (5G NR approximate values).
pub fn compute_spectral_efficiency(mcs: u8) -> f32 {
    match mcs {
        0..=12 => 0.15 + (mcs as f32) * 0.06,
        13..=23 => 2.5 + (mcs as f32 - 13.0) * 0.12,
        24..=31 => 3.5 + (mcs as f32 - 24.0) * 0.12,
        _ => 0.0,
    }
}

/// Compute latency from number of slots.
pub fn compute_latency(num_slots: usize, slot_duration_ms: f32) -> f32 {
    num_slots as f32 * slot_duration_ms
}

/// Free space coupling loss: 20*log10(4*pi*d/lambda).
pub fn coupling_loss_db(distance_m: f32, freq_ghz: f32) -> f32 {
    if distance_m <= 0.0 { return 0.0; }
    let c = 3e8f32;
    let freq_hz = freq_ghz * 1e9;
    let wavelength = c / freq_hz;
    20.0 * ((4.0 * std::f32::consts::PI * distance_m / wavelength).log10())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_spectral_efficiency() {
        assert!(compute_spectral_efficiency(0) > 0.0);
        assert!(compute_spectral_efficiency(30) > 3.0);
    }

    #[test]
    fn test_coupling_loss_increases_with_distance() {
        let loss1 = coupling_loss_db(10.0, 3.5);
        let loss2 = coupling_loss_db(100.0, 3.5);
        assert!(loss2 > loss1);
    }
}
