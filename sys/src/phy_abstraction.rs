/// PHY abstraction layer — maps channel conditions to SINR.
pub struct PHYAbstraction {
    pub bandwidth_mhz: f32,
    pub noise_figure_db: f32,
}

impl PHYAbstraction {
    pub fn new(bandwidth_mhz: f32, noise_figure_db: f32) -> Self {
        Self { bandwidth_mhz, noise_figure_db }
    }

    /// Compute received power from TX power and path loss.
    pub fn compute_received_power(&self, tx_power_dbm: f32, path_loss_db: f32) -> f32 {
        tx_power_dbm - path_loss_db
    }

    /// Compute SNR from received power and noise.
    pub fn compute_snr(&self, received_power_dbm: f32, bandwidth_hz: f32) -> f32 {
        let noise_power_dbm = -174.0 + 10.0 * (bandwidth_hz.log10()) + self.noise_figure_db;
        received_power_dbm - noise_power_dbm
    }

    /// Abstract a channel to effective SINR.
    pub fn abstract_channel(&self, path_loss_db: f32, tx_power_dbm: f32, bandwidth_hz: f32) -> f32 {
        let rx_power = self.compute_received_power(tx_power_dbm, path_loss_db);
        self.compute_snr(rx_power, bandwidth_hz)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phy_abstraction() {
        let pa = PHYAbstraction::new(10.0, 5.0);
        let sinr = pa.abstract_channel(100.0, 46.0, 10e6);
        assert!(sinr > -100.0);
    }
}
