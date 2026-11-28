/// Exponential Effective SINR Mapping (EESM).
pub struct EESM {
    beta: f32,
}

impl EESM {
    pub fn new(beta: f32) -> Self {
        Self { beta }
    }

    /// Compute effective SINR from per-subcarrier SINR values.
    /// sinr_eff = -beta * ln(1/M * sum(exp(-sinr_m / beta)))
    pub fn compute(&self, sinr_values: &[f32]) -> f32 {
        if sinr_values.is_empty() {
            return -100.0;
        }
        let m = sinr_values.len() as f32;
        let sum_exp: f32 = sinr_values.iter()
            .map(|s| (-s / self.beta).exp())
            .sum();
        -self.beta * (sum_exp / m).ln()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eesm_uniform() {
        let eesm = EESM::new(1.0);
        let sinrs = vec![10.0; 100];
        let eff = eesm.compute(&sinrs);
        assert!((eff - 10.0).abs() < 0.01);
    }

    #[test]
    fn test_eesm_variable() {
        let eesm = EESM::new(1.0);
        let sinrs = vec![0.0, 10.0, 20.0, 30.0];
        let eff = eesm.compute(&sinrs);
        // Effective SINR should be between min and max
        assert!(eff > 0.0 && eff < 30.0);
    }
}
