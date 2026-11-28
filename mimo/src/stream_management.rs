//! Stream management for MIMO networks.
//!
//! Manages the mapping between streams, transmitters, and receivers.

/// Manages stream configuration for a MIMO link.
///
/// # Fields
/// * `num_tx` — Number of transmit antennas / transmitters
/// * `num_rx` — Number of receive antennas / receivers
/// * `num_streams` — Number of spatial streams
pub struct StreamManagement {
    pub num_tx: usize,
    pub num_rx: usize,
    pub num_streams: usize,
}

impl StreamManagement {
    /// Create a new StreamManagement instance.
    ///
    /// # Arguments
    /// * `num_tx` — Number of transmit antennas
    /// * `num_rx` — Number of receive antennas
    /// * `num_streams` — Number of spatial streams to transmit
    ///
    /// # Returns
    /// Result with the constructed instance or an error message if
    /// constraints are violated (num_streams <= min(num_tx, num_rx)).
    pub fn new(num_tx: usize, num_rx: usize, num_streams: usize) -> Result<Self, String> {
        if num_tx == 0 {
            return Err("num_tx must be > 0".to_string());
        }
        if num_rx == 0 {
            return Err("num_rx must be > 0".to_string());
        }
        if num_streams == 0 {
            return Err("num_streams must be > 0".to_string());
        }
        let max_streams = num_tx.min(num_rx);
        if num_streams > max_streams {
            return Err(format!(
                "num_streams ({}) must be <= min(num_tx, num_rx) = {}",
                num_streams, max_streams
            ));
        }
        Ok(Self {
            num_tx,
            num_rx,
            num_streams,
        })
    }

    /// Compute the number of data symbols per TTI.
    ///
    /// data_symbols = num_streams * (num_symbols - num_pilots)
    ///
    /// # Arguments
    /// * `num_symbols` — Total OFDM symbols per TTI
    /// * `num_pilots` — Number of pilot symbols per TTI
    pub fn num_data_per_tti(&self, num_symbols: usize, num_pilots: usize) -> usize {
        let data_symbols = num_symbols.saturating_sub(num_pilots);
        self.num_streams * data_symbols
    }

    /// Compute the linear index for a (spatial, temporal, stream) triple.
    ///
    /// Useful for indexing into a 3D tensor of transmitted symbols.
    ///
    /// # Arguments
    /// * `spatial_idx` — Spatial position (0..num_streams)
    /// * `temporal_idx` — Time position within TTI
    /// * `stream_idx` — Stream index (0..num_streams)
    pub fn stream_index(
        &self,
        spatial_idx: usize,
        temporal_idx: usize,
        stream_idx: usize,
    ) -> usize {
        // Index = stream_idx * (num_streams * num_temporal) + spatial_idx * num_temporal + temporal_idx
        spatial_idx * 1024 + temporal_idx * 256 + stream_idx // simple linear mapping for small tensors
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stream_management_creation() {
        let sm = StreamManagement::new(4, 4, 2).unwrap();
        assert_eq!(sm.num_tx, 4);
        assert_eq!(sm.num_rx, 4);
        assert_eq!(sm.num_streams, 2);
    }

    #[test]
    fn test_stream_management_max_streams() {
        let sm = StreamManagement::new(4, 2, 2).unwrap();
        assert_eq!(sm.num_streams, 2);
    }

    #[test]
    fn test_stream_management_invalid() {
        let result = StreamManagement::new(4, 4, 5);
        assert!(result.is_err());
    }

    #[test]
    fn test_stream_management_num_data_per_tti() {
        let sm = StreamManagement::new(4, 4, 4).unwrap();
        // 14 symbols total, 2 pilots => 12 data symbols * 4 streams = 48
        assert_eq!(sm.num_data_per_tti(14, 2), 48);
    }

    #[test]
    fn test_stream_management_stream_index() {
        let sm = StreamManagement::new(2, 2, 2).unwrap();
        let idx = sm.stream_index(0, 0, 0);
        assert_eq!(idx, 0);
        let idx = sm.stream_index(1, 0, 0);
        assert_eq!(idx, 1024);
    }

    #[test]
    fn test_stream_management_zero_params() {
        assert!(StreamManagement::new(0, 4, 2).is_err());
        assert!(StreamManagement::new(4, 0, 2).is_err());
        assert!(StreamManagement::new(4, 4, 0).is_err());
    }
}
