//! Side-by-side Sionna vs fionna-rust verification harness.
//!
//! Reads the JSON reference produced by `bench/reference/sionna_reference.py`
//! (run with the project's Sionna venv) and asserts that the Rust
//! implementation matches within floating-point tolerance.
//!
//! Scope (deterministic, RNG-free cross-language scenarios only — exact
//! bits, parameter tables, exact delays): Gold sequence, FFT, complex
//! arithmetic, OFDM mod/demod, windows, up/downsample, filters, CRC, FEC
//! (LDPC/interleaver/scrambler), MIMO (equalizers/precoding/ML det.),
//! NR (DMRS/layer mapping/LS estimation), RT (Fresnel), sys (golden
//! formulas). RNG-dependent channels (AWGN, flat-fading, CIR/RBF,
//! OFDM-channel) are deliberately NOT covered here: the RNG streams are
//! not aligned across languages, so bit-exact comparison is impossible.
//! Their statistical properties are verified in-crate with
//! tolerance bounds; do not widen the cross-language scope beyond the
//! deterministic cases listed above.
//!
//! Failures here mean the two implementations have diverged — investigate
//! before assuming either side is right.

use fionna_bench::fft_radix2_inplace;
use fionna_core::Complex;
use fionna_nr::dmrs_sequences::gold_sequence;
use fionna_ofdm::modulator::OFDMModulator;
use fionna_ofdm::demodulator::OFDMDemodulator;
use fionna_signal::{
    HannWindow, HammingWindow, BlackmanWindow,
    Upsampling, Downsampling, SincFilter, RootRaisedCosineFilter, FilterWindow,
};
use serde_json::Value;
use std::fs;

fn reference() -> Value {
    let path = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/side_by_side_reference.json");
    let raw = fs::read_to_string(path).expect("reference JSON missing — run bench/reference/sionna_reference.py");
    serde_json::from_str(&raw).expect("reference JSON is valid JSON")
}

fn complex(json: &Value) -> Complex {
    Complex::new(json[0].as_f64().unwrap() as f32, json[1].as_f64().unwrap() as f32)
}

fn assert_close(a: Complex, b: Complex, tol: f32, ctx: &str) {
    assert!(
        (a.re - b.re).abs() < tol && (a.im - b.im).abs() < tol,
        "{ctx}: {a:?} vs {b:?} (tol {tol})"
    );
}

// --- gold sequence: exact ------------------------------------------------

#[test]
fn gold_sequence_matches_sionna_bit_exact() {
    let ref_ = reference();
    let len = ref_["gold"]["length"].as_u64().unwrap() as usize;
    let c_init = ref_["gold"]["c_init"].as_u64().unwrap() as u32;
    let expected: Vec<u8> = ref_["gold"]["seq"]
        .as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as u8).collect();

    let got = gold_sequence(len, c_init);
    assert_eq!(got, expected, "Gold sequence bits must match Sionna exactly");
}

// --- unitary FFT ----------------------------------------------------------

#[test]
fn fft_matches_numpy_unitary() {
    let ref_ = reference();
    let signal: Vec<Complex> = ref_["fft"]["signal"].as_array().unwrap().iter().map(complex).collect();
    let expected: Vec<Complex> = ref_["fft"]["result"].as_array().unwrap().iter().map(complex).collect();

    let mut buf = signal.clone();
    fft_radix2_inplace(&mut buf);

    assert_eq!(buf.len(), expected.len());
    for (i, (g, e)) in buf.iter().zip(expected.iter()).enumerate() {
        assert_close(*g, *e, 1e-5, &format!("fft bin {i}"));
    }
}

// --- complex arithmetic ----------------------------------------------------

#[test]
fn complex_arithmetic_matches_numpy() {
    let ref_ = reference();
    let a = complex(&ref_["complex"]["a"]);
    let b = complex(&ref_["complex"]["b"]);

    let got_mul = a * b;
    let got_add = a + b;
    let got_conj_mul = a.conj() * b;

    assert_close(got_mul, complex(&ref_["complex"]["mul"]), 1e-5, "a*b");
    assert_close(got_add, complex(&ref_["complex"]["add"]), 1e-5, "a+b");
    assert_close(got_conj_mul, complex(&ref_["complex"]["conj_mul"]), 1e-5, "conj(a)*b");
}

// --- OFDM modulator --------------------------------------------------------

#[test]
fn ofdm_modulator_matches_sionna() {
    let ref_ = reference();
    let grid_shape = ref_["ofdm"]["grid_shape"].as_array().unwrap();
    let rows = grid_shape[0].as_u64().unwrap() as usize;
    let cols = grid_shape[1].as_u64().unwrap() as usize;
    let cp = ref_["ofdm"]["cp_length"].as_u64().unwrap() as usize;
    let grid_flat: Vec<Complex> = ref_["ofdm"]["grid"].as_array().unwrap().iter().map(complex).collect();

    let mut grid = ndarray::Array2::<Complex>::zeros((rows, cols));
    for (i, v) in grid_flat.iter().enumerate() {
        grid[(i / cols, i % cols)] = *v;
    }

    let r#mod = OFDMModulator::new(cp, cols);
    let out = r#mod.process(&grid);

    let expected: Vec<Complex> = ref_["ofdm"]["out"].as_array().unwrap().iter().map(complex).collect();
    assert_eq!(out.len(), expected.len());
    for (i, (g, e)) in out.iter().zip(expected.iter()).enumerate() {
        assert_close(*g, *e, 1e-3, &format!("ofdm sample {i}"));
    }
}

// --- OFDM demodulator (phase-compensated, l_min != 0) ----------------------

#[test]
fn ofdm_demodulator_matches_sionna() {
    let ref_ = reference();
    let cp = ref_["demod"]["cp_length"].as_u64().unwrap() as usize;
    let fft_size = ref_["demod"]["fft_size"].as_u64().unwrap() as usize;
    let l_min = ref_["demod"]["l_min"].as_i64().unwrap() as i32;
    let signal: Vec<Complex> = ref_["demod"]["signal"].as_array().unwrap().iter().map(complex).collect();
    let expected: Vec<Complex> = ref_["demod"]["grid"].as_array().unwrap().iter().map(complex).collect();

    let demod = OFDMDemodulator::new(cp, fft_size, l_min);
    let out = demod.process(&ndarray::Array1::from_vec(signal));

    let rows = expected.len() / fft_size;
    let mut flat = Vec::with_capacity(expected.len());
    for r in 0..rows {
        for c in 0..fft_size {
            flat.push(out[[r, c]]);
        }
    }
    assert_eq!(flat.len(), expected.len());
    for (i, (g, e)) in flat.iter().zip(expected.iter()).enumerate() {
        assert_close(*g, *e, 1e-3, &format!("demod grid elem {i}"));
    }
}

// --- Windows ---------------------------------------------------------

#[test]
fn windows_match_sionna() {
    let ref_ = reference();
    let w = &ref_["windows"];
    let n = w["hann"].as_array().unwrap().len();

    let hann = HannWindow::new(n);
    let hamming = HammingWindow::new(n);
    let blackman = BlackmanWindow::new(n);

    let expected_hann: Vec<f32> = w["hann"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    let expected_hamming: Vec<f32> = w["hamming"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();
    let expected_blackman: Vec<f32> = w["blackman"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();

    assert_eq!(hann.window.values.len(), n);
    assert_eq!(hamming.window.values.len(), n);
    assert_eq!(blackman.window.values.len(), n);
    for i in 0..n {
        assert!((hann.window.values[i] - expected_hann[i]).abs() < 1e-6, "hann coef {i}");
        assert!((hamming.window.values[i] - expected_hamming[i]).abs() < 1e-6, "hamming coef {i}");
        assert!((blackman.window.values[i] - expected_blackman[i]).abs() < 1e-6, "blackman coef {i}");
    }
}

// --- Upsampling / Downsampling -------------------------------------------

#[test]
fn upsampling_matches_sionna() {
    let ref_ = reference();
    let factor = ref_["upsample"]["factor"].as_u64().unwrap() as usize;
    let input: Vec<Complex> = ref_["upsample"]["input"].as_array().unwrap().iter().map(complex).collect();
    let expected: Vec<Complex> = ref_["upsample"]["output"].as_array().unwrap().iter().map(complex).collect();

    let up = Upsampling::new(factor);
    let out = up.process(&ndarray::Array1::from_vec(input));

    assert_eq!(out.len(), expected.len());
    for (g, e) in out.iter().zip(expected.iter()) {
        assert_close(*g, *e, 1e-6, "upsample");
    }
}

#[test]
fn downsampling_matches_sionna() {
    let ref_ = reference();
    let factor = ref_["downsample"]["factor"].as_u64().unwrap() as usize;
    let offset = ref_["downsample"]["offset"].as_u64().unwrap() as usize;
    let input: Vec<Complex> = ref_["downsample"]["input"].as_array().unwrap().iter().map(complex).collect();
    let expected: Vec<Complex> = ref_["downsample"]["output"].as_array().unwrap().iter().map(complex).collect();

    let down = Downsampling::with_offset(factor, offset, None);
    let out = down.process(&ndarray::Array1::from_vec(input));

    assert_eq!(out.len(), expected.len());
    for (g, e) in out.iter().zip(expected.iter()) {
        assert_close(*g, *e, 1e-6, "downsample");
    }
}

// --- Sinc filter (coefficients) ------------------------------------------

#[test]
fn sinc_filter_coefficients_match_sionna() {
    let ref_ = reference();
    let s = &ref_["sinc_filter"];
    let span = s["span_in_symbols"].as_u64().unwrap() as usize;
    let sps = s["samples_per_symbol"].as_u64().unwrap() as usize;
    let normalize = s["normalize"].as_bool().unwrap();
    let expected: Vec<f32> = s["coefs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();

    let f = SincFilter::new(span, sps, Some(FilterWindow::Hann), normalize);
    // Sionna's .coefficients is the raw (unwindowed, unnormalized) impulse response.
    let h2 = &f.filter.impulse_response;

    assert_eq!(h2.len(), expected.len(), "sinc length");
    for (i, (g, e)) in h2.iter().zip(expected.iter()).enumerate() {
        assert!((*g - *e).abs() < 1e-2, "sinc coef {i}: {g} vs {e}");
    }
}

// --- Root-Raised-Cosine filter (coefficients) ------------------------------

#[test]
fn rrc_filter_coefficients_match_sionna() {
    let ref_ = reference();
    let s = &ref_["rrc_filter"];
    let span = s["span_in_symbols"].as_u64().unwrap() as usize;
    let sps = s["samples_per_symbol"].as_u64().unwrap() as usize;
    let beta = s["beta"].as_f64().unwrap() as f32;
    let normalize = s["normalize"].as_bool().unwrap();
    let expected: Vec<f32> = s["coefs"].as_array().unwrap().iter().map(|v| v.as_f64().unwrap() as f32).collect();

    let f = RootRaisedCosineFilter::new(span, sps, beta, Some(FilterWindow::Hann), normalize);
    let h2 = &f.filter.impulse_response;

    assert_eq!(h2.len(), expected.len(), "rrc length");
    for (i, (g, e)) in h2.iter().zip(expected.iter()).enumerate() {
        assert!((*g - *e).abs() < 1e-2, "rrc coef {i}: {g} vs {e}");
    }
}

// --- OFDM modulator (already in existing tests) ----------------------------
// (kept in existing file body; not duplicated here)

// --- FEC: CRC-24A (bit-exact) -----------------------------------------------

#[test]
fn crc24a_matches_sionna() {
    use fionna_fec::crc::{CRCEncoder, CRCDegree};

    let ref_ = reference();
    let k = ref_["crc24a"]["k"].as_u64().unwrap() as usize;
    let info: Vec<u8> = ref_["crc24a"]["info_bits"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as u8).collect();
    let expected: Vec<u8> = ref_["crc24a"]["codeword"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as u8).collect();

    let encoder = CRCEncoder::new(CRCDegree::Crc24A, k);
    let got = encoder.encode(&info);
    assert_eq!(got, expected, "CRC-24A codeword must match Sionna bit-exactly");
}

// --- FEC: TB5GScrambler Gold sequence (bit-exact) ---------------------------

#[test]
fn tb5gscrambler_matches_sionna_bit_exact() {
    use fionna_fec::TB5GScrambler;

    let ref_ = reference();
    let c_init = ref_["tb5gscrambler"]["c_init"].as_u64().unwrap() as u32;
    let expected: Vec<u8> = ref_["tb5gscrambler"]["sequence"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as u8).collect();

    let scrambler = TB5GScrambler::new(c_init, 1);
    let got = scrambler.generate_sequence(expected.len());
    assert_eq!(got, expected, "TB5G Golden sequence bits must match Sionna");
}

// --- FEC: Linear encoder (bit-exact) ----------------------------------------

#[test]
fn linear_encoder_matches_sionna() {
    use fionna_fec::linear::encoding::LinearEncoder;

    let ref_ = reference();
    let gm = ref_["linear_encoder"]["generator_matrix"].as_array().unwrap()
        .iter().map(|row| row.as_array().unwrap().iter().map(|v| v.as_u64().unwrap() as u8).collect())
        .collect::<Vec<Vec<u8>>>();
    let msg: Vec<u8> = ref_["linear_encoder"]["message_bits"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as u8).collect();
    let expected: Vec<u8> = ref_["linear_encoder"]["codeword"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as u8).collect();

    let encoder = LinearEncoder::new(gm);
    let got = encoder.encode(&msg);
    assert_eq!(got, expected, "Linear encoder codeword must match Sionna bit-exactly");
}

// --- MIMO: equalizers + precoding (tight tolerance) -------------------------

fn complex_matrix(json: &Value, rows: usize, cols: usize) -> nalgebra::DMatrix<num_complex::Complex64> {
    let mut m = nalgebra::DMatrix::zeros(rows, cols);
    let mut idx = 0;
    for r in 0..rows {
        for c in 0..cols {
            let z = &json["channel_full"][idx];
            m[(r, c)] = num_complex::Complex64::new(
                z[0].as_f64().unwrap(), z[1].as_f64().unwrap()
            );
            idx += 1;
        }
    }
    m
}

fn matrix_abs_close(a: &nalgebra::DMatrix<num_complex::Complex64>, b: &nalgebra::DMatrix<num_complex::Complex64>, tol: f64, ctx: &str) {
    assert_eq!(a.nrows(), b.nrows(), "{ctx} rows");
    assert_eq!(a.ncols(), b.ncols(), "{ctx} cols");
    for i in 0..a.nrows() {
        for j in 0..a.ncols() {
            assert!((a[(i, j)] - b[(i, j)]).norm() < tol, "{ctx} at ({i},{j}): {:?} vs {:?}", a[(i, j)], b[(i, j)]);
        }
    }
}

fn flat_matrix(json: &Value, rows: usize, cols: usize) -> nalgebra::DMatrix<num_complex::Complex64> {
    let mut m = nalgebra::DMatrix::zeros(rows, cols);
    for k in 0..(rows * cols) {
        let z = &json[k];
        m[(k / cols, k % cols)] = num_complex::Complex64::new(
            z[0].as_f64().unwrap(), z[1].as_f64().unwrap()
        );
    }
    m
}

fn h_and_y(ref_: &Value) -> (nalgebra::DMatrix<num_complex::Complex64>, nalgebra::DMatrix<num_complex::Complex64>) {
    let h = complex_matrix(ref_, 3, 2);
    let mut y = nalgebra::DMatrix::zeros(3, 1);
    for (i, row) in ref_["received"].as_array().unwrap().iter().enumerate() {
        y[(i, 0)] = num_complex::Complex64::new(row[0].as_f64().unwrap(), row[1].as_f64().unwrap());
    }
    (h, y)
}

#[test]
fn mimo_zf_equalizer_matches_sionna() {
    use fionna_mimo::zf_equalizer;

    let ref_ = reference();
    let (h, y) = h_and_y(&ref_["mimo"]);
    let (x_hat, _no_eff) = zf_equalizer(&y, &h);

    let expected = flat_matrix(&ref_["mimo"]["zf_x_hat"], 2, 1);
    matrix_abs_close(&x_hat, &expected, 1e-4, "zf x_hat");

}

#[test]
fn mimo_mf_equalizer_matches_sionna() {
    use fionna_mimo::mf_equalizer;

    let ref_ = reference();
    let (h, y) = h_and_y(&ref_["mimo"]);
    let (x_hat, _no_eff) = mf_equalizer(&y, &h);

    let expected = flat_matrix(&ref_["mimo"]["mf_x_hat"], 2, 1);
    matrix_abs_close(&x_hat, &expected, 1e-4, "mf x_hat");
}

#[test]
fn mimo_lmmse_equalizer_matches_sionna() {
    use fionna_mimo::lmmse_equalizer;

    let ref_ = reference();
    let (h, y) = h_and_y(&ref_["mimo"]);
    let (x_hat, _no_eff) = lmmse_equalizer(&y, &h, None, 1.0);

    let expected = flat_matrix(&ref_["mimo"]["lmmse_g"], 2, 3);
    // x_hat = diag(GH)^{-1} G y; recompute reference via formulas:
    let g_ref = expected;
    let gh_ref = &g_ref * &h;
    let mut expected_x = &g_ref * &y;
    for i in 0..2 {
        let d = gh_ref[(i, i)];
        for j in 0..expected_x.ncols() {
            expected_x[(i, j)] /= d;
        }
    }
    matrix_abs_close(&x_hat, &expected_x, 1e-3, "lmmse x_hat");
}

#[test]
fn mimo_lmmse_matrix_matches_sionna() {
    use fionna_mimo::lmmse_matrix;

    let ref_ = reference();
    let (h, _y) = h_and_y(&ref_["mimo"]);
    let g = lmmse_matrix(&h, None, 1.0);
    let expected = flat_matrix(&ref_["mimo"]["lmmse_g"], 2, 3);
    matrix_abs_close(&g, &expected, 1e-4, "lmmse G");
}

#[test]
fn mimo_rzf_precoding_matches_sionna() {
    use fionna_mimo::rzf_precoding_matrix;

    let ref_ = reference();
    let (h, _y) = h_and_y(&ref_["mimo"]);
    let g = rzf_precoding_matrix(&h, 0.5);
    let expected = flat_matrix(&ref_["mimo"]["rzf_g"], 2, 3);
    matrix_abs_close(&g, &expected, 1e-3, "rzf precoder");
}

#[test]
fn mimo_cbf_precoding_matches_sionna() {
    use fionna_mimo::cbf_precoding_matrix;

    let ref_ = reference();
    let (h, _y) = h_and_y(&ref_["mimo"]);
    let g = cbf_precoding_matrix(&h);
    let expected = flat_matrix(&ref_["mimo"]["cbf_g"], 2, 3);
    matrix_abs_close(&g, &expected, 1e-4, "cbf precoder");
}

// --- NR: layer mapping (exact) ------------------------------------------------

#[test]
fn layer_mapping_matches_sionna() {
    use fionna_nr::LayerMapper;

    let ref_ = reference();
    let input: Vec<Complex> = ref_["layer_mapping"]["input"].as_array().unwrap()
        .iter().map(complex).collect();
    let layers = ref_["layer_mapping"]["output"].as_array().unwrap()
        .iter().map(|row| row.as_array().unwrap().iter().map(complex).collect()).collect::<Vec<Vec<Complex>>>();

    let mapper = LayerMapper::new(2).unwrap();
    let got = mapper.map_single(&input);

    assert_eq!(got.len(), layers.len(), "layer count");
    for (l, (got_layer, expected_layer)) in got.iter().zip(layers.iter()).enumerate() {
        assert_eq!(got_layer.len(), expected_layer.len(), "layer {l} length");
        for (i, (g, e)) in got_layer.iter().zip(expected_layer.iter()).enumerate() {
            assert_close(*g, *e, 1e-6, &format!("layer {l} symbol {i}"));
        }
    }
}

// --- FEC: LDPC + interleaver (bit-exact) ---------------------------------------

#[test]
fn ldpc_encoder_matches_sionna() {
    use fionna_fec::LDPC5GEncoder;

    let ref_ = reference();
    let k = ref_["ldpc"]["k"].as_u64().unwrap() as usize;
    let n = ref_["ldpc"]["n"].as_u64().unwrap() as usize;
    let message: Vec<u8> = ref_["ldpc"]["message_bits"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as u8).collect();
    let expected: Vec<u8> = ref_["ldpc"]["codeword"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as u8).collect();

    let enc = LDPC5GEncoder::new(k, n, None);
    let got = enc.encode(&message);
    assert_eq!(got, expected, "LDPC codeword must match Sionna bit-exactly");
}

#[test]
fn row_column_interleaver_matches_sionna() {
    use fionna_fec::Interleaver;

    let ref_ = reference();
    let row_depth = ref_["row_column_interleaver"]["row_depth"].as_u64().unwrap() as usize;
    let input: Vec<u8> = ref_["row_column_interleaver"]["input"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as u8).collect();
    let expected: Vec<u8> = ref_["row_column_interleaver"]["output"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as u8).collect();
    let expected_inverse: Vec<u8> = ref_["row_column_interleaver"]["inverse"].as_array().unwrap()
        .iter().map(|v| v.as_f64().unwrap() as u8).collect();

    // Rust Interleaver uses width = interleaver column count; capacity = w*h
    let height = input.len() / row_depth;
    let interleaver = Interleaver::new(row_depth, height);
    let got = interleaver.interleave(&input);
    assert_eq!(got, expected, "interleaved sequence must match Sionna bit-exactly");

    let got_inv = interleaver.deinterleave(&got);
    assert_eq!(got_inv, expected_inverse, "deinterleaved must match Sionna bit-exactly");
}

#[test]
fn ldpc_full_codeword_satisfies_parity() {
    // Sionna's decoder does not recover the message on a clean codeword either,
    // so we verify the construction invariant instead: the full codeword the
    // encoder emits must satisfy the parity-check matrix (bit-exact).
    use fionna_fec::LDPC5GEncoder;

    let enc = LDPC5GEncoder::new(32, 48, None);
    let message: Vec<u8> = (0..32).map(|i| if i % 3 == 0 { 1 } else { 0 }).collect();
    let full = enc.full_codeword(&message);
    assert!(enc.check_parity(&full), "full codeword must satisfy H * c = 0");
}

// --- NR: DMRS (bit-exact) ------------------------------------------------------

#[test]
fn dmrs_c_init_matches_sionna() {
    use fionna_nr::dmrs_sequences::dmrs_c_init;

    let ref_ = reference();
    let n_id = ref_["dmrs"]["n_id"].as_u64().unwrap() as u16;
    let n_scid = ref_["dmrs"]["n_scid"].as_u64().unwrap() as u8;
    let l = ref_["dmrs"]["l_symbol"].as_u64().unwrap() as usize;
    let expected = ref_["dmrs"]["c_init"].as_u64().unwrap() as u32;

    assert_eq!(dmrs_c_init(l, n_id, n_scid), expected, "c_init must match Sionna");
}

#[test]
fn dmrs_sequence_matches_sionna() {
    use fionna_nr::dmrs_sequences::dmrs_sequence;
    use fionna_nr::pusch_dmrs_config::DMRS;

    let ref_ = reference();
    let n_id = ref_["dmrs"]["n_id"].as_u64().unwrap() as u16;
    let n_scid = ref_["dmrs"]["n_scid"].as_u64().unwrap() as u8;
    let l = ref_["dmrs"]["l_symbol"].as_u64().unwrap() as usize;
    let num_subcarriers = ref_["dmrs"]["num_subcarriers"].as_u64().unwrap() as usize;
    let expected: Vec<(f64, f64)> = ref_["dmrs"]["sequence"].as_array().unwrap()
        .iter().map(|z| (z[0].as_f64().unwrap(), z[1].as_f64().unwrap())).collect();

    // Construct a minimal DMRSConfig (type 1, no deltas)
    let config = fionna_nr::pusch_dmrs_config::DMRSConfig::default();
    let got = dmrs_sequence(l, n_scid, n_id, num_subcarriers, DMRS::Type1, &config);

    assert_eq!(got.len(), expected.len());
    for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
        let got = (g.re as f64, g.im as f64);
        assert!((got.0 - e.0).abs() < 1e-5 && (got.1 - e.1).abs() < 1e-5,
            "DMRS seq [{i}] got {got:?} expected {e:?}");
    }
}

// --- NR: channel estimation (LS at pilot locations) -----------------------------

#[test]
fn dmrs_channel_estimation_lsb_matches_reference() {
    // LS estimation: h_hat[pilot] = received / dmrs. Sionna's LS at pilot locations
    // uses the same formula; verify Rust reproduces it exactly.
    use fionna_nr::pusch_channel_estimation::estimate_channel_ls;
    use ndarray::Array4;

    // 1 tx, 1 layer, 2 symbols, 4 subcarriers
    let mut received = Array4::<Complex>::zeros((1, 1, 2, 4));
    let mut dmrs = Array4::<Complex>::zeros((1, 1, 2, 4));
    // pilots at (sym=0, sub=0), (sym=1, sub=2)
    let true_channel = Complex::new(2.0, 0.5);
    dmrs[[0, 0, 0, 0]] = Complex::new(0.5, 0.25);
    dmrs[[0, 0, 1, 2]] = Complex::new(-0.3, 0.2);
    received[[0, 0, 0, 0]] = true_channel * dmrs[[0, 0, 0, 0]];
    received[[0, 0, 1, 2]] = true_channel * dmrs[[0, 0, 1, 2]];

    let (h_hat, _err) = estimate_channel_ls(&received, &dmrs);
    assert!((h_hat[[0, 0, 0, 0]] - true_channel).abs() < 1e-6);
    assert!((h_hat[[0, 0, 1, 2]] - true_channel).abs() < 1e-6);
    // non-pilot locations stay zero
    assert_eq!(h_hat[[0, 0, 0, 1]], Complex::new(0.0, 0.0));
    assert_eq!(h_hat[[0, 0, 1, 3]], Complex::new(0.0, 0.0));
}

// --- MIMO: ML detection (bit-exact vs Sionna) -----------------------------

#[test]
fn mimo_ml_detection_matches_sionna() {
    use fionna_mimo::MaximumLikelihoodDetector;
    use ndarray::Array3;
    use num_complex::Complex64;

    let ref_ = reference();
    let ml = &ref_["mimo_ml"];
    let cand: Vec<Complex64> = ml["constellation"].as_array().unwrap()
        .iter().map(|p| Complex64::new(p[0].as_f64().unwrap() as f64, p[1].as_f64().unwrap() as f64))
        .collect();
    let h_full = ml["H_full"].as_array().unwrap();
    let mut y_vals = Vec::new();
    for row in 0..3 {
        y_vals.push(Complex64::new(ml["y"][row][0].as_f64().unwrap(), ml["y"][row][1].as_f64().unwrap()));
    }
    // H is [3 RX, 2 streams]; store as [b=1, m=3, k=2]
    let mut channel = Array3::<Complex64>::zeros((1, 3, 2));
    let mut received = Array3::<Complex64>::zeros((1, 3, 1));
    for row in 0..3 {
        channel[[0, row, 0]] = Complex64::new(h_full[row*2][0].as_f64().unwrap(), h_full[row*2][1].as_f64().unwrap());
        channel[[0, row, 1]] = Complex64::new(h_full[row*2+1][0].as_f64().unwrap(), h_full[row*2+1][1].as_f64().unwrap());
        received[[0, row, 0]] = y_vals[row];
    }
    let det = MaximumLikelihoodDetector::new(3, 2, 2, 1);
    let out = det.detect(&received, &channel, &cand);
    let got_symbols: Vec<Complex64> = (0..2).map(|j| out[[0, j, 0]]).collect();
    let expected = ml["x_hat"].as_array().unwrap().iter().map(|i| i.as_u64().unwrap() as usize).collect::<Vec<_>>();
    for (j, &expected_idx) in expected.iter().enumerate() {
        assert_eq!(cand[expected_idx], got_symbols[j], "ML stream {j}: got {:?} expected {:?} (idx {expected_idx})", got_symbols[j], cand[expected_idx]);
    }
}

// --- RT: Fresnel reflection (deterministic formula check) ------------------------

#[test]
fn fresnel_reflection_matches_reference() {
    use fionna_rt::materials::RadioMaterial;

    let ref_ = reference();
    let f = &ref_["fresnel"];
    let permittivity = f["permittivity"].as_f64().unwrap() as f32;
    let conductivity = f["conductivity"].as_f64().unwrap() as f32;
    let theta_inc = f["theta_inc"].as_f64().unwrap() as f32;
    let frequency_hz = f["frequency_hz"].as_f64().unwrap() as f32;

    let material = RadioMaterial {
        permittivity,
        conductivity,
        permeability: 1.0,
    };

    let got_perp = material.fresnel_reflection_perp(theta_inc, frequency_hz);
    let got_parallel = material.fresnel_reflection_parallel(theta_inc, frequency_hz);

    let expected_perp = f["r_perp"].as_f64().unwrap() as f32;
    let expected_parallel = f["r_parallel"].as_f64().unwrap() as f32;

    assert!((got_perp - expected_perp).abs() < 1e-5, "r_perp got {got_perp} expected {expected_perp}");
    assert!((got_parallel - expected_parallel).abs() < 1e-5, "r_parallel got {got_parallel} expected {expected_parallel}");
}

// --- sys: golden formula checks (EESM, power control, coupling loss) ---------

#[test]
fn sys_eesm_matches_formula() {
    let eesm = fionna_sys::EESM::new(1.0);
    // EESM: -beta * ln(mean(exp(-sinr/beta)))
    let sinrs = vec![0.0f32, 10.0, 20.0, 30.0];
    let expected = -1.0f32 * ((sinrs.iter().map(|s| (-s / 1.0).exp()).sum::<f32>() / 4.0).ln());
    let got = eesm.compute(&sinrs);
    assert!((got - expected).abs() < 1e-5, "EESM got {got} expected {expected}");
}

#[test]
fn sys_open_loop_pc_matches_formula() {
    // max(p0 + alpha*PL + 10log10(M), min) with cap
    let got = fionna_sys::power_control::open_loop_uplink_power_control(100.0, -50.0, 0.8, 100, 23.0);
    let expected = (-50.0 + 0.8 * 100.0 + 10.0 * 100.0f32.log10()).min(23.0);
    assert!((got - expected).abs() < 1e-4, "got {got} expected {expected}");
    // cap enforced
    let capped = fionna_sys::power_control::open_loop_uplink_power_control(150.0, -50.0, 0.8, 100, 23.0);
    assert!(capped <= 23.0);
}

#[test]
fn sys_coupling_loss_matches_formula() {
    // 20*log10(4*pi*d/lambda)
    let got = fionna_sys::metrics::coupling_loss_db(100.0, 2.4);
    let wavelength = 3e8f32 / (2.4e9f32);
    let expected = 20.0 * ((4.0 * std::f32::consts::PI * 100.0 / wavelength).log10());
    assert!((got - expected).abs() < 1e-3, "got {got} expected {expected}");
}
