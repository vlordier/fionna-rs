//! Fionna NR — 5G NR PUSCH transmitter/receiver.
//!
//! Complete implementation of the 5G NR physical uplink shared channel
//! (PUSCH) chain: numerology, MCS tables, DMRS, encoding, precoding,
//! and OFDM modulation via rustfft.
//!
//! # Modules
//! - `config` — NR numerology, CP types
//! - `carrier_config` — Carrier parameters (SCS, PRB count, cell ID)
//! - `tb_config` — Transport block config, MCS tables
//! - `pusch_config` — Full PUSCH config binding carrier + TB + DMRS
//! - `pusch_dmrs_config` — DMRS type, CDM groups, positions
//! - `dmrs_sequences` — Gold sequence generation for DM-RS
//! - `pusch_pilot_pattern` — DMRS pilot pattern on resource grid
//! - `pusch_precoder` — MIMO precoding matrices
//! - `pusch_channel_estimation` — LS and LMMSE channel estimation
//! - `tb_encoder` — CRC → CB segmentation → LDPC → scrambling → QAM
//! - `tb_decoder` — Equalization → demodulation → LDPC → CRC check
//! - `pusch_transmitter` — Full PUSCH TX chain (encode → IFFT → CP)
//! - `pusch_receiver` — Full PUSCH RX chain (CP removal → FFT → decode)
//! - `layer_mapping` — Codeword-to-layer mapping (TS 38.211 Sec 5.2.2)
//! - `utils` — QAM modulation/demodulation helpers

pub mod config;
pub mod carrier_config;
pub mod tb_config;
pub mod pusch_config;
pub mod pusch_dmrs_config;
pub mod dmrs_sequences;
pub mod pusch_pilot_pattern;
pub mod pusch_precoder;
pub mod pusch_channel_estimation;
pub mod tb_encoder;
pub mod tb_decoder;
pub mod pusch_transmitter;
pub mod pusch_receiver;
pub mod layer_mapping;
pub mod utils;

// Re-export key types
pub use config::{NRConfig, Numerology, CPType};
pub use carrier_config::CarrierConfig;
pub use tb_config::{TBConfig, MCSTable, ChannelType, decode_mcs_index, spectral_efficiency};
pub use pusch_config::{PUSCHConfig, MappingType, PrecodingType, generate_prng_seq};
pub use pusch_dmrs_config::{
    DMRSConfig, DMRS, DMRSPosition, AdditionalDMRS, DMRSPortSet,
    DMRSLength, CDMGroups,
};
pub use dmrs_sequences::{
    dmrs_sequence, dmrs_c_init,
    gold_sequence, generate_dmrs_grid_full,
};
pub use pusch_pilot_pattern::{generate_dmrs_mask, generate_dmrs_pilots, generate_dmrs_grid};
pub use pusch_precoder::{precode_symbols, dft_precoding_matrix, tpmi_precoding_matrix};
pub use pusch_channel_estimation::{
    estimate_channel_ls, estimate_channel_lmmse,
    equalize_zf, equalize_mmse, compute_sinr,
};
pub use tb_encoder::TBEncoder;
pub use tb_decoder::TBDecoder;
pub use pusch_transmitter::PUSCHTransmitter;
pub use pusch_receiver::PUSCHReceiver;
pub use layer_mapping::LayerMapper;
pub use utils::{
    qpsk_modulate, qam16_modulate, qam64_modulate, qam256_modulate,
    modulate, demodulate_hard, symbols_to_llrs,
    calculate_num_coded_bits,
};
