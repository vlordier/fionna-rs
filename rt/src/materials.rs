//! Radio materials with electromagnetic properties.
//!
//! Mirrors sionna-rt's radio_materials.py. Each material defines:
//! - Permittivity (relative dielectric constant)
//! - Conductivity (S/m)
//! - Permeability (relative, usually 1 for non-magnetic)
//!
//! These properties determine the Fresnel reflection coefficients at
//! material interfaces.

use std::f32::consts::PI;
use num_complex::Complex32;

/// Radio material with electromagnetic properties.
#[derive(Clone, Copy, Debug)]
pub struct RadioMaterial {
    /// Relative permittivity (dielectric constant). εᵣ
    pub permittivity: f32,
    /// Conductivity in S/m
    pub conductivity: f32,
    /// Relative permeability (usually 1.0 for non-magnetic materials)
    pub permeability: f32,
}

impl RadioMaterial {
    /// Fresnel reflection coefficient for perpendicular (⊥) polarization.
    ///
    /// Matches Sionna's `fresnel_reflection_coefficients_simplified`:
    /// a = sqrt(eta - sin^2(theta)); r_te = (cos(theta) - a) / (cos(theta) + a),
    /// where eta = epsilon_r - j*sigma/(omega*eps0) is the complex relative permittivity.
    ///
    /// # Arguments
    /// * `theta_inc` — incident angle in radians (0 = normal, π/2 = grazing)
    /// * `frequency_hz` — carrier frequency in Hz
    pub fn fresnel_reflection_perp(&self, theta_inc: f32, frequency_hz: f32) -> f32 {
        const EPSILON_0: f32 = 8.854_187_817e-12;

        let omega = 2.0 * PI * frequency_hz;
        let sigma_over_omega_eps0 = self.conductivity / (omega * EPSILON_0);

        // Complex relative permittivity: eps_r - j*sigma/(omega*eps0)
        let eta = Complex32::new(self.permittivity, -sigma_over_omega_eps0);

        let cos_theta = theta_inc.cos();
        let sin_theta_sqr = 1.0 - cos_theta * cos_theta;
        let a = (eta - Complex32::new(sin_theta_sqr, 0.0)).sqrt();

        // r_te = (cos_theta - a) / (cos_theta + a)
        let r = (Complex32::new(cos_theta, 0.0) - a) / (Complex32::new(cos_theta, 0.0) + a);
        r.norm()
    }

    /// Fresnel reflection coefficient for parallel (∥) polarization.
    ///
    /// Matches Sionna's `fresnel_reflection_coefficients_simplified`:
    /// a = sqrt(eta - sin^2(theta));
    /// r_tm = (eta*cos(theta) - a) / (eta*cos(theta) + a).
    pub fn fresnel_reflection_parallel(&self, theta_inc: f32, frequency_hz: f32) -> f32 {
        const EPSILON_0: f32 = 8.854_187_817e-12;

        let omega = 2.0 * PI * frequency_hz;
        let sigma_over_omega_eps0 = self.conductivity / (omega * EPSILON_0);

        // Complex relative permittivity: eps_r - j*sigma/(omega*eps0)
        let eta = Complex32::new(self.permittivity, -sigma_over_omega_eps0);

        let cos_theta = theta_inc.cos();
        let sin_theta_sqr = 1.0 - cos_theta * cos_theta;
        let a = (eta - Complex32::new(sin_theta_sqr, 0.0)).sqrt();

        // r_tm = (eta*cos_theta - a) / (eta*cos_theta + a)
        let r = (eta * Complex32::new(cos_theta, 0.0) - a) / (eta * Complex32::new(cos_theta, 0.0) + a);
        r.norm()
    }

    /// Effective reflection coefficient (average of perpendicular and parallel).
    pub fn fresnel_reflection_avg(&self, theta_inc: f32, frequency_hz: f32) -> f32 {
        let r_perp = self.fresnel_reflection_perp(theta_inc, frequency_hz);
        let r_parallel = self.fresnel_reflection_parallel(theta_inc, frequency_hz);
        (r_perp + r_parallel) / 2.0
    }
}

impl Default for RadioMaterial {
    fn default() -> Self {
        Self {
            permittivity: 10.0,
            conductivity: 0.001,
            permeability: 1.0,
        }
    }
}

/// Common building material presets.
pub mod presets {
    use super::RadioMaterial;

    #[inline]
    #[must_use]
    pub fn air() -> RadioMaterial {
        RadioMaterial { permittivity: 1.0, conductivity: 0.0, permeability: 1.0 }
    }

    #[inline]
    #[must_use]
    pub fn concrete() -> RadioMaterial {
        RadioMaterial { permittivity: 10.0, conductivity: 0.001, permeability: 1.0 }
    }

    #[inline]
    #[must_use]
    pub fn glass() -> RadioMaterial {
        RadioMaterial { permittivity: 7.5, conductivity: 0.0, permeability: 1.0 }
    }

    #[inline]
    #[must_use]
    pub fn wood() -> RadioMaterial {
        RadioMaterial { permittivity: 3.0, conductivity: 0.0, permeability: 1.0 }
    }

    #[inline]
    #[must_use]
    pub fn water() -> RadioMaterial {
        RadioMaterial { permittivity: 80.0, conductivity: 0.0, permeability: 1.0 }
    }

    #[inline]
    #[must_use]
    pub fn ground() -> RadioMaterial {
        RadioMaterial { permittivity: 15.0, conductivity: 0.01, permeability: 1.0 }
    }

    #[inline]
    #[must_use]
    pub fn copper() -> RadioMaterial {
        RadioMaterial { permittivity: 1.0, conductivity: 5.8e7, permeability: 1.0 }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fresnel_normal_incidence() {
        let mat = presets::concrete();
        let r = mat.fresnel_reflection_perp(0.0, 3.5e9);
        assert!(r >= 0.0 && r <= 1.0);
    }

    #[test]
    fn test_fresnel_grazing_incidence() {
        let mat = presets::concrete();
        let r = mat.fresnel_reflection_perp(1.55, 3.5e9);
        assert!(r > 0.5);
    }

    #[test]
    fn test_conductor_reflection() {
        let copper = presets::copper();
        let r = copper.fresnel_reflection_perp(0.0, 3.5e9);
        assert!((r - 1.0).abs() < 0.01);
    }

    #[test]
    fn test_material_defaults() {
        let mat = RadioMaterial::default();
        assert_eq!(mat.permittivity, 10.0);
        assert_eq!(mat.conductivity, 0.001);
        assert_eq!(mat.permeability, 1.0);
    }

    #[test]
    fn test_fresnel_matches_sionna() {
        // Reference: Sionna's fresnel_reflection_coefficients_simplified
        // (verified against sionna 2.2.6 Python reference).
        let mat = presets::concrete(); // permittivity 10, conductivity 0.001, 3.5 GHz
        let perp = mat.fresnel_reflection_perp(0.0, 3.5e9);
        let par = mat.fresnel_reflection_parallel(0.0, 3.5e9);
        assert!((perp - 0.519494).abs() < 1e-3, "perp={perp}");
        assert!((par - 0.519494).abs() < 1e-3, "par={par}");

        let perp_g = mat.fresnel_reflection_perp(1.55, 3.5e9);
        let par_g = mat.fresnel_reflection_parallel(1.55, 3.5e9);
        assert!((perp_g - 0.986233).abs() < 1e-3, "perp_g={perp_g}");
        assert!((par_g - 0.870357).abs() < 1e-3, "par_g={par_g}");

        let copper = presets::copper(); // conductivity 5.8e7, 3.5 GHz
        let perp_c = copper.fresnel_reflection_perp(0.0, 3.5e9);
        let par_c = copper.fresnel_reflection_parallel(0.0, 3.5e9);
        assert!((perp_c - 0.999918).abs() < 1e-3, "copper perp={perp_c}");
        assert!((par_c - 0.999918).abs() < 1e-3, "copper par={par_c}");
    }
}
