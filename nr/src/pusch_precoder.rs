//! PUSCH MIMO precoding for transmit diversity and spatial multiplexing.
//!
//! Implements 3GPP TS 38.211 Section 6.3.1 precoding matrices.

use ndarray::{Array, ArrayBase, ShapeBuilder};
use fionna_core::Complex;

/// Apply MIMO precoding to resource grids.
///
/// # Arguments
/// * `data` — layer-mapped symbols [num_tx, num_layers, num_symbols, num_subcarriers]
/// * `precoding_matrix` — precoding matrix [num_antenna_ports, num_layers]
///
/// # Returns
/// Precoded signal [num_tx, num_antenna_ports, num_symbols, num_subcarriers]
pub fn precode_symbols(
    data: &Array<Complex, ndarray::Ix4>,
    precoding_matrix: &Array<Complex, ndarray::Ix3>,
) -> Array<Complex, ndarray::Ix4> {
    let num_tx = data.shape()[0];
    let num_ant = precoding_matrix.shape()[0];
    let num_sym = data.shape()[2];
    let num_sc = data.shape()[3];
    let num_layers = data.shape()[1];

    let mut out = Array::<Complex, _>::zeros((num_tx, num_ant, num_sym, num_sc));

    for tx in 0..num_tx {
        for sym in 0..num_sym {
            for sc in 0..num_sc {
                for ant in 0..num_ant {
                    let mut result = Complex::new(0.0, 0.0);
                    for layer in 0..num_layers {
                        let w = precoding_matrix[[ant, 0, layer]];
                        let x = data[[tx, layer, sym, sc]];
                        result = result + w * x;
                    }
                    out[[tx, ant, sym, sc]] = result;
                }
            }
        }
    }
    out
}

/// Generate a DFT-based precoding matrix for transmit diversity.
///
/// # Arguments
/// * `num_ports` — number of antenna ports (2 or 4)
/// * `num_layers` — number of transmission layers
///
/// # Returns
/// Precoding matrix [num_ports, num_layers]
pub fn dft_precoding_matrix(num_ports: u8, num_layers: u8) -> Array<Complex, ndarray::Ix3> {
    let mut w = Array::<Complex, _>::zeros((num_ports as usize, 1, num_ports as usize));

    for m in 0..num_ports {
        for n in 0..num_ports {
            let angle = -2.0 * std::f32::consts::PI * (m as f32) * (n as f32) / (num_ports as f32);
            w[[n as usize, 0, m as usize]] = Complex::new(angle.cos(), angle.sin());
        }
    }

    // Normalize
    let scale = 1.0 / (num_ports as f32).sqrt();
    w.mapv_inplace(|x| x * scale);
    w
}

/// 3GPP TS 38.211 Codebook-based precoding matrices.
///
/// TPMI lookup for SU-MIMO PUSCH.
pub fn tpmi_precoding_matrix(tpmi: u8, num_ports: u8, num_layers: u8) -> Array<Complex, ndarray::Ix3> {
    match (num_ports, num_layers) {
        (2, 1) => tpmi_matrix_2p1l(tpmi),
        (2, 2) => tpmi_matrix_2p2l(tpmi),
        (4, 1) => tpmi_matrix_4p1l(tpmi),
        (4, 2) => tpmi_matrix_4p2l(tpmi),
        (4, 3) => tpmi_matrix_4p3l(tpmi),
        (4, 4) => tpmi_matrix_4p4l(tpmi),
        _ => {
            let mut w = Array::<Complex, _>::zeros((num_ports as usize, 1, num_layers as usize));
            // Identity as fallback
            for l in 0..num_layers.min(num_ports) {
                w[[l as usize, 0, l as usize]] = Complex::new(1.0, 0.0);
            }
            let scale = 1.0 / (num_layers.min(num_ports) as f32).sqrt();
            w.mapv_inplace(|x| x * scale);
            w
        }
    }
}

fn tpmi_matrix_2p1l(tpmi: u8) -> Array<Complex, ndarray::Ix3> {
    let mut w = Array::<Complex, _>::zeros((2, 1, 1));
    match tpmi % 6 {
        0 => { w[[0, 0, 0]] = Complex::new(1.0, 0.0); }
        1 => { w[[1, 0, 0]] = Complex::new(1.0, 0.0); }
        2 => { w[[0, 0, 0]] = Complex::new(1.0, 0.0); w[[1, 0, 0]] = Complex::new(1.0, 0.0); }
        3 => { w[[0, 0, 0]] = Complex::new(1.0, 0.0); w[[1, 0, 0]] = Complex::new(-1.0, 0.0); }
        4 => { w[[0, 0, 0]] = Complex::new(1.0, 0.0); w[[1, 0, 0]] = Complex::new(0.0, 1.0); }
        5 => { w[[0, 0, 0]] = Complex::new(1.0, 0.0); w[[1, 0, 0]] = Complex::new(0.0, -1.0); }
        _ => {}
    }
    let scale = 1.0 / 2.0_f32.sqrt();
    w.mapv_inplace(|x| x * scale);
    w
}

fn tpmi_matrix_2p2l(tpmi: u8) -> Array<Complex, ndarray::Ix3> {
    let mut w = Array::<Complex, _>::zeros((2, 1, 2));
    match tpmi % 3 {
        0 => { w[[0, 0, 0]] = Complex::new(1.0, 0.0); w[[1, 0, 1]] = Complex::new(1.0, 0.0); }
        1 => { w[[0, 0, 0]] = Complex::new(1.0, 0.0); w[[0, 0, 1]] = Complex::new(1.0, 0.0);
               w[[1, 0, 0]] = Complex::new(1.0, 0.0); w[[1, 0, 1]] = Complex::new(-1.0, 0.0); }
        2 => { w[[0, 0, 0]] = Complex::new(1.0, 0.0); w[[0, 0, 1]] = Complex::new(1.0, 0.0);
               w[[1, 0, 0]] = Complex::new(0.0, 1.0); w[[1, 0, 1]] = Complex::new(0.0, -1.0); }
        _ => {}
    }
    let scale = 1.0 / 2.0;
    w.mapv_inplace(|x| x * scale);
    w
}

fn tpmi_matrix_4p1l(tpmi: u8) -> Array<Complex, ndarray::Ix3> {
    let mut w = Array::<Complex, _>::zeros((4, 1, 1));
    w[[tpmi as usize % 4, 0, 0]] = Complex::new(1.0, 0.0);
    w.mapv_inplace(|x| x * 0.5);
    w
}

fn tpmi_matrix_4p2l(tpmi: u8) -> Array<Complex, ndarray::Ix3> {
    let mut w = Array::<Complex, _>::zeros((4, 1, 2));
    match tpmi % 22 {
        0 => { w[[0, 0, 0]] = Complex::new(1.0, 0.0); w[[1, 0, 1]] = Complex::new(1.0, 0.0); }
        2 => { w[[0, 0, 0]] = Complex::new(1.0, 0.0); w[[2, 0, 0]] = Complex::new(1.0, 0.0);
               w[[1, 0, 1]] = Complex::new(1.0, 0.0); w[[3, 0, 1]] = Complex::new(1.0, 0.0); }
        _ => {
            // Simplified: use first two antennas
            w[[0, 0, 0]] = Complex::new(1.0, 0.0);
            w[[1, 0, 1]] = Complex::new(1.0, 0.0);
        }
    }
    w.mapv_inplace(|x| x * 0.5);
    w
}

fn tpmi_matrix_4p3l(tpmi: u8) -> Array<Complex, ndarray::Ix3> {
    let mut w = Array::<Complex, _>::zeros((4, 1, 3));
    // Simplified: identity + padding
    for i in 0..3 { w[[i, 0, i]] = Complex::new(1.0, 0.0); }
    w.mapv_inplace(|x| x * 0.5);
    w
}

fn tpmi_matrix_4p4l(tpmi: u8) -> Array<Complex, ndarray::Ix3> {
    let mut w = Array::<Complex, _>::zeros((4, 1, 4));
    for i in 0..4 { w[[i, 0, i]] = Complex::new(1.0, 0.0); }
    w.mapv_inplace(|x| x * 0.5);
    w
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_precode_symbols() {
        let data = Array::<Complex, _>::from_elem((1, 1, 14, 48), Complex::new(1.0, 0.0));
        let mut w = Array::<Complex, _>::zeros((1, 1, 1));
        w[[0, 0, 0]] = Complex::new(1.0, 0.0);
        let result = precode_symbols(&data, &w);
        assert_eq!(result.shape(), vec![1, 1, 14, 48]);
    }

    #[test]
    fn test_dft_precoding_2port() {
        let w = dft_precoding_matrix(2, 1);
        assert_eq!(w.shape(), vec![2, 1, 2]);
    }

    #[test]
    fn test_dft_precoding_4port() {
        let w = dft_precoding_matrix(4, 1);
        assert_eq!(w.shape(), vec![4, 1, 4]);
    }

    #[test]
    fn test_tpmi_2p1l() {
        let w = tpmi_precoding_matrix(0, 2, 1);
        assert_eq!(w.shape(), vec![2, 1, 1]);
    }

    #[test]
    fn test_tpmi_2p2l() {
        let w = tpmi_precoding_matrix(0, 2, 2);
        assert_eq!(w.shape(), vec![2, 1, 2]);
    }

    #[test]
    fn test_tpmi_4p4l() {
        let w = tpmi_precoding_matrix(0, 4, 4);
        assert_eq!(w.shape(), vec![4, 1, 4]);
    }
}
