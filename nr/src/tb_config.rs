//! Transport block configuration — MCS tables, modulation, coderate.
//!
//! Implements MCS tables defined in 3GPP TS 38.214 Tables 5.1.3.1-1 through 5.1.3.1-4.

/// Modulation and coding scheme (MCS) table index.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum MCSTable {
    /// Table 1 (PDSCH/PUSCH, default)
    Table1 = 1,
    /// Table 2 (PDSCH low spectral efficiency)
    Table2 = 2,
    /// Table 3 (PUSCH low spectral efficiency)
    Table3 = 3,
    /// Table 4 (1024QAM, Release 17)
    Table4 = 4,
}

impl MCSTable {
    #[inline]
    #[must_use]
    pub fn index(self) -> u8 {
        self as u8
    }
}

impl TryFrom<u8> for MCSTable {
    type Error = String;
    fn try_from(v: u8) -> Result<Self, Self::Error> {
        match v {
            1 => Ok(Self::Table1),
            2 => Ok(Self::Table2),
            3 => Ok(Self::Table3),
            4 => Ok(Self::Table4),
            _ => Err(format!("Invalid MCS table index {v}; must be 1-4")),
        }
    }
}

/// 3GPP TS 38.214 MCS tables indexed by MCS index (0-28).
/// Each entry: [modulation_order, target_rate_x1024].
const MCS_TABLES: [[(u8, u16); 29]; 4] = [
    // Table 1 (PDSCH/PUSCH default) - 38.214 Table 5.1.3.1-1
    [(2, 120), (2, 157), (2, 193), (2, 251), (2, 308), (2, 379), (2, 449), (2, 526),
     (2, 602), (2, 679), (4, 340), (4, 378), (4, 434), (4, 490), (4, 553), (4, 616),
     (4, 658), (6, 438), (6, 466), (6, 517), (6, 567), (6, 616), (6, 666), (6, 719),
     (6, 772), (6, 822), (6, 873), (6, 910), (6, 948)],
    // Table 2 (PDSCH low SE)
    [(2, 120), (2, 193), (2, 308), (2, 449), (2, 602), (4, 378), (4, 434), (4, 490),
     (4, 553), (4, 616), (4, 658), (6, 466), (6, 517), (6, 567), (6, 616), (6, 666),
     (6, 719), (6, 772), (6, 822), (6, 873), (8, 682), (8, 711), (8, 754), (8, 797),
     (8, 841), (8, 885), (8, 916), (8, 948), (0, 0)],
    // Table 3 (PUSCH low SE)
    [(2, 30), (2, 40), (2, 50), (2, 64), (2, 78), (2, 99), (2, 120), (2, 157),
     (2, 193), (2, 251), (2, 308), (2, 379), (2, 449), (2, 526), (2, 602), (4, 340),
     (4, 378), (4, 434), (4, 490), (4, 553), (4, 616), (6, 438), (6, 466), (6, 517),
     (6, 567), (6, 616), (6, 666), (6, 719), (6, 772)],
    // Table 4 (PUSCH transform precoding)
    [(1, 240), (1, 314), (2, 193), (2, 251), (2, 308), (2, 379), (2, 449), (2, 526),
     (2, 602), (2, 679), (4, 340), (4, 378), (4, 434), (4, 490), (4, 553), (4, 616),
     (4, 658), (6, 466), (6, 517), (6, 567), (6, 616), (6, 666), (6, 719), (6, 772),
     (6, 822), (6, 873), (6, 910), (6, 948), (0, 0)],
];
/// Decode MCS index → (modulation_order, target_coderate).
pub fn decode_mcs_index(mcs_index: u8, table_index: u8) -> Result<(u8, f32), String> {
    if mcs_index >= 29 {
        return Err(format!("mcs_index must be 0-28, got {mcs_index}"));
    }
    let tbl = MCSTable::try_from(table_index)?;
    let tbl_idx = (tbl.index() - 1) as usize;
    let (mod_order, rate_x1024) = MCS_TABLES[tbl_idx][mcs_index as usize];
    if mod_order == 0 {
        return Err(format!("MCS index {mcs_index} is invalid for table {table_index}"));
    }
    Ok((mod_order, rate_x1024 as f32 / 1024.0))
}

/// Spectral efficiency (bits/s/Hz) for a given MCS index.
pub fn spectral_efficiency(mcs_index: u8, table_index: u8) -> Result<f32, String> {
    let (mod_order, rate) = decode_mcs_index(mcs_index, table_index)?;
    Ok((mod_order as f32) * rate)
}

/// TBS quantization table (TS 38.214 Table 5.1.3.2-1).
#[rustfmt::skip]
const TBS_TABLE: [i32; 108] = [
      32,     40,     48,     56,     64,     72,     80,     88,     96,    104,
     112,    120,    128,    136,    144,    152,    160,    168,    176,    184,
     192,    200,    208,    216,    224,    232,    240,    256,    272,    288,
     304,    320,    336,    352,    368,    384,    408,    424,    440,    456,
     472,    488,    504,    520,    536,    552,    568,    584,    600,    616,
     632,    648,    664,    680,    696,    704,    720,    736,    752,    768,
     784,    800,    816,    832,    848,    864,    880,    896,    912,    928,
     944,    960,    976,    992,   1008,   1024,   1056,   1088,   1120,   1152,
    1184,   1216,   1232,   1248,   1264,   1280,   1312,   1344,   1376,   1408,
    1440,   1456,   1472,   1488,   1504,   1520,   1536,   1600,   1664,   1728,
    1792,   1856,   1920,   1960,   2000,   2040,   2080,   2112,
];

pub const TBS_TABLE_LEN: usize = TBS_TABLE.len();

/// Quantization parameter T based on I_T.
#[inline]
#[must_use]
pub fn tbs_quant(t_idx: usize) -> i32 {
    if t_idx < 9 { 4 }
    else if t_idx < 18 { 8 }
    else if t_idx < 39 { 16 }
    else if t_idx < 71 { 32 }
    else { 128 }
}


/// TBSConfig — configuration for transport block encoding.
#[derive(Debug, Clone)]
pub struct TBConfig {
    pub mcs_index: u8,
    pub mcs_table: MCSTable,
    pub channel_type: ChannelType,
    pub n_id: Option<u16>,
}

/// Channel type.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChannelType {
    PUSCH,
    PDSCH,
}

impl Default for TBConfig {
    fn default() -> Self {
        Self {
            mcs_index: 14, // 16-QAM, r=0.54
            mcs_table: MCSTable::Table1,
            channel_type: ChannelType::PUSCH,
            n_id: None,
        }
    }
}

impl TBConfig {
    pub fn new(mcs_index: u8) -> Self {
        Self {
            mcs_index,
            ..Default::default()
        }
    }

    /// Target coderate for the configured MCS.
    pub fn target_coderate(&self) -> Result<f32, String> {
        let (_, rate) = decode_mcs_index(self.mcs_index, self.mcs_table.index())?;
        Ok(rate)
    }

    /// Modulation order (bits per symbol).
    pub fn modulation_order(&self) -> Result<u8, String> {
        let (mod_order, _) = decode_mcs_index(self.mcs_index, self.mcs_table.index())?;
        Ok(mod_order)
    }

    /// Spectral efficiency (bits/s/Hz).
    pub fn spectral_efficiency(&self) -> Result<f32, String> {
        spectral_efficiency(self.mcs_index, self.mcs_table.index())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decode_mcs_table1() {
        let (q, r) = decode_mcs_index(0, 1).unwrap();
        assert_eq!(q, 2);
        assert!((r - 120.0 / 1024.0).abs() < 1e-6);
        let (q, r) = decode_mcs_index(14, 1).unwrap();
        assert_eq!(q, 4);
        assert!((r - 553.0 / 1024.0).abs() < 1e-6);
        let (q, r) = decode_mcs_index(28, 1).unwrap();
        assert_eq!(q, 6);
        assert!((r - 948.0 / 1024.0).abs() < 1e-6);
    }

    #[test]
    fn test_decode_mcs_table3() {
        let (q, r) = decode_mcs_index(0, 3).unwrap();
        assert_eq!(q, 2);
        assert!((r - 30.0 / 1024.0).abs() < 1e-6);
    }

    #[test]
    fn test_decode_mcs_invalid() {
        assert!(decode_mcs_index(29, 1).is_err());
        assert!(decode_mcs_index(0, 5).is_err());
    }

    #[test]
    fn test_spectral_efficiency() {
        let se = spectral_efficiency(14, 1).unwrap();
        assert!((se - 2.1602).abs() < 0.01);
    }

    #[test]
    fn test_tbs_quant() {
        assert_eq!(tbs_quant(0), 4);
        assert_eq!(tbs_quant(5), 4);
        assert_eq!(tbs_quant(10), 8);
        assert_eq!(tbs_quant(20), 16);
        assert_eq!(tbs_quant(40), 32);
        assert_eq!(tbs_quant(80), 128);
    }

    #[test]
    fn test_tb_config_default() {
        let cfg = TBConfig::default();
        assert_eq!(cfg.mcs_index, 14);
        assert!(cfg.modulation_order().unwrap() == 4);
        assert!(cfg.target_coderate().unwrap() > 0.5);
    }

    #[test]
    fn test_tb_config_new() {
        let cfg = TBConfig::new(0);
        assert_eq!(cfg.modulation_order().unwrap(), 2);
    }
}
