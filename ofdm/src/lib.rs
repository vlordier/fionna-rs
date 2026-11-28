//! fionna-ofdm: OFDM mod/demod, resource grids, detection, equalization,
//! channel estimation, precoding.
//!
//! High-level OFDM processing aligned with sionna's `sionna.phy.ofdm` module.

pub mod matrix_utils;
pub mod pilot_pattern;
pub mod modulator;
pub mod demodulator;
pub mod resource_grid;
pub mod detection;
pub mod equalization;
pub mod channel_estimation;
pub mod precoding;

pub use pilot_pattern::{PilotPattern, EmptyPilotPattern, KroneckerPilotPattern};
pub use modulator::OFDMModulator;
pub use demodulator::OFDMDemodulator;
pub use resource_grid::{OFDMResourceGrid, ResourceGridMapper, ResourceGridDemapper, RemoveNulledSubcarriers};
pub use equalization::{OFDMEqualizer, LMMSEEqualizer, ZFEqualizer, MFEqualizer, PostEqualizationSINR, LMMSEPostEqualizationSINR};
