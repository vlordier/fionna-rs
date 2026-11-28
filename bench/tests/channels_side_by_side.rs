//! Side-by-side Sionna vs fionna-rust verification for TR 38.901 channel models.
//!
//! Cases verified (1:1 against the golden JSON in bench/reference/):
//!   TDL: parameter tables (delays, powers), num_clusters, los_power, has_los
//!   CDL: parameter tables (raw delays/powers), num_clusters, delays_s, xpr_db
//!   TDL/CDL CIR: per-cluster mean |h|^2 (statistical, 256 realizations)
//!
//! CIR generation (sum-of-sinusoids) and ray-sampling are NOT bit-verified;
//! only parameter tables and statistical CIR power are.

use fionna_channel::tr38901::{CDL, CDLModel, TDL, TDLModel};
use serde_json::Value;
use std::fs;

fn load_reference() -> Value {
    let candidates = vec![
        "bench/tests/side_by_side_reference.json".to_string(),
        "../bench/tests/side_by_side_reference.json".to_string(),
    ];
    if let Some(home) = std::env::var_os("CARGO_TARGET_DIR") {
        let _ = home; // fallbacks below cover workspace layouts
    }
    for c in &candidates {
        if let Ok(raw) = fs::read_to_string(c) {
            return serde_json::from_str(&raw).expect("golden JSON must be valid JSON");
        }
    }
    panic!("could not find bench/tests/side_by_side_reference.json");
}

fn num(json: &Value, field: &str) -> f64 {
    json.get(field).and_then(|v| v.as_f64()).expect("numeric field")
}

fn f32_arr(json: &Value, field: &str) -> Vec<f64> {
    json.get(field).and_then(|v| v.as_array()).expect("array field")
        .iter()
        .map(|v| v.as_f64().expect("numeric array element"))
        .collect()
}

fn tdl_model_from(s: &str) -> TDLModel {
    match s {
        "A" => TDLModel::A,
        "B" => TDLModel::B,
        "C" => TDLModel::C,
        "D" => TDLModel::D,
        "E" => TDLModel::E,
        "A10" => TDLModel::A10,
        "A30" => TDLModel::A30,
        "B100" => TDLModel::B100,
        "C60" => TDLModel::C60,
        "C300" => TDLModel::C300,
        "D10" => TDLModel::D10,
        "D30" => TDLModel::D30,
        other => panic!("unknown TDL model {other}"),
    }
}

fn cdl_model_from(s: &str) -> CDLModel {
    match s {
        "A" => CDLModel::A,
        "B" => CDLModel::B,
        "C" => CDLModel::C,
        "D" => CDLModel::D,
        "E" => CDLModel::E,
        other => panic!("unknown CDL model {other}"),
    }
}

// --- TDL parameter tables ----------------------------------------------------

#[test]
fn tdl_parameter_tables_match_sionna() {
    let ref_ = load_reference();
    let tdl = ref_.get("tdl").expect("tdl table");
    for (name, expect) in tdl.as_object().expect("tdl table") {
        let model = tdl_model_from(name);
        let mut rust_tdl = TDL::new(model);
        if model.is_scalable() {
            rust_tdl.set_delay_spread(num(expect, "delay_spread") as f32);
        }

        assert_eq!(
            rust_tdl.model.num_paths(),
            expect.get("num_clusters").and_then(|v| v.as_u64()).expect("num_clusters") as usize,
            "{name}: num_paths mismatch"
        );

        assert_eq!(
            rust_tdl.model.has_los(),
            expect.get("los").and_then(|v| v.as_bool()).expect("los flag"),
            "{name}: has_los mismatch"
        );

        assert_eq!(
            rust_tdl.model.is_scalable(),
            expect.get("scale_delays").and_then(|v| v.as_bool()).expect("scale_delays flag"),
            "{name}: is_scalable mismatch"
        );

        let expected_delays = f32_arr(expect, "delays");
        assert_eq!(
            rust_tdl.tap_delays.len(),
            expected_delays.len(),
            "{name}: tap count mismatch"
        );
        for (i, &exp) in expected_delays.iter().enumerate() {
            let got = rust_tdl.tap_delays[i];
            assert!(
                (got - exp).abs() < 1e-4,
                "{name}: delay[{i}] = {got}, expected {exp}"
            );
        }

        let expected_powers = f32_arr(expect, "mean_powers");
        assert_eq!(rust_tdl.tap_powers().len(), expected_powers.len());
        for (i, &exp) in expected_powers.iter().enumerate() {
            let got = rust_tdl.tap_powers()[i];
            assert!(
                (got - exp).abs() < 1e-6,
                "{name}: mean_power[{i}] = {got}, expected {exp}"
            );
        }

        let expected_los = num(expect, "los_power");
        let got_los = rust_tdl.los_power();
        assert!(
            (got_los - expected_los).abs() < 1e-6,
            "{name}: los_power = {got_los}, expected {expected_los}"
        );

        let total: f64 = rust_tdl.tap_powers().iter().sum::<f64>() + rust_tdl.los_power();
        assert!((total - 1.0).abs() < 1e-9, "{name}: total power {total}");
    }
}

// --- CDL parameter tables ------------------------------------------------------

#[test]
fn cdl_parameter_tables_match_sionna() {
    let ref_ = load_reference();
    let cdl = ref_.get("cdl").expect("cdl table");
    for (name, expect) in cdl.as_object().expect("cdl table") {
        let model = cdl_model_from(name);
        let mut rust_cdl = CDL::new(model);
        rust_cdl.set_delay_spread(num(expect, "delay_spread") as f32);

        assert_eq!(
            rust_cdl.num_clusters(),
            expect.get("num_clusters").and_then(|v| v.as_u64()).expect("num_clusters") as usize,
            "{name}: num_clusters mismatch"
        );

        assert_eq!(
            rust_cdl.model.has_los(),
            expect.get("los").and_then(|v| v.as_bool()).expect("los flag"),
            "{name}: has_los mismatch"
        );

        // Raw tables: full array including specular (LoS models)
        let expected_delays = f32_arr(expect, "raw_delays");
        assert_eq!(
            rust_cdl.model.raw_delays().len(),
            expected_delays.len(),
            "{name}: raw delay count mismatch"
        );
        for (i, &exp) in expected_delays.iter().enumerate() {
            let got = rust_cdl.model.raw_delays()[i];
            assert!(
                (got - exp).abs() < 1e-5,
                "{name}: raw_delays[{i}] = {got}, expected {exp}"
            );
        }

        let expected_powers = f32_arr(expect, "raw_powers_db");
        assert_eq!(
            rust_cdl.model.raw_powers_db().len(),
            expected_powers.len(),
            "{name}: raw power count mismatch"
        );
        for (i, &exp) in expected_powers.iter().enumerate() {
            let got = rust_cdl.model.raw_powers_db()[i];
            assert!(
                (got - exp).abs() < 1e-3,
                "{name}: raw_powers_db[{i}] = {got}, expected {exp}"
            );
        }

        // Effective normalized powers (specular excluded)
        let expected_mean = f32_arr(expect, "mean_powers");
        assert_eq!(
            rust_cdl.tap_powers().len(),
            expected_mean.len(),
            "{name}: effective power count mismatch"
        );
        for (i, &exp) in expected_mean.iter().enumerate() {
            let got = rust_cdl.tap_powers()[i];
            assert!(
                (got - exp).abs() < 1e-6,
                "{name}: mean_power[{i}] = {got}, expected {exp}"
            );
        }

        // Normalized delays in seconds
        let expected_scaled = f32_arr(expect, "delays_scaled");
        let got_scaled = rust_cdl.delays_s();
        assert_eq!(
            got_scaled.len(),
            expected_scaled.len(),
            "{name}: delays_s count mismatch"
        );
        for (i, &exp) in expected_scaled.iter().enumerate() {
            let got = got_scaled[i];
            assert!(
                (got - exp).abs() < 1e-9,
                "{name}: delays_s[{i}] = {got}, expected {exp}"
            );
        }

        // xpr_db
        if expect.get("xpr_db").is_some() {
            let exp = num(expect, "xpr_db");
            let got = rust_cdl.model.xpr_db();
            assert!(
                (got - exp).abs() < 1e-3,
                "{name}: xpr_db = {got}, expected {exp}"
            );
        }

        // angle spreads [cASD, cASA, cZSD, cZSA]
        let expected_spread = [
            num(expect, "cASD"),
            num(expect, "cASA"),
            num(expect, "cZSD"),
            num(expect, "cZSA"),
        ];
        let got_spread = rust_cdl.model.angle_spread();
        for (i, &exp) in expected_spread.iter().enumerate() {
            assert!(
                (got_spread[i] - exp).abs() < 1e-3,
                "{name}: angle_spread[{i}] = {}, expected {exp}",
                got_spread[i]
            );
        }

        // los_power (from k_factor)
        if expect.get("k_factor").is_some() {
            let k = num(expect, "k_factor");
            let exp_los = k / (1.0 + k);
            let got_los = rust_cdl.los_power();
            assert!(
                (got_los - exp_los).abs() < 1e-6,
                "{name}: los_power = {got_los}, expected {exp_los}"
            );
        }
    }
}

// --- CIR statistics ----------------------------------------------------------

fn mean_cluster_power(cir: &ndarray::Array3<fionna_core::Complex>) -> Vec<f64> {
    let shape = cir.shape();
    let batch = shape[0];
    let n_paths = shape[1];
    let mut powers = vec![0.0_f64; n_paths];
    for p in 0..n_paths {
        let mut sum = 0.0_f64;
        for b in 0..batch {
            let h = cir[(b, p, 0)];
            sum += (h.re as f64).powi(2) + (h.im as f64).powi(2);
        }
        powers[p] = sum / batch as f64;
    }
    powers
}

#[test]
fn tdl_cir_mean_power_matches_sionna() {
    let ref_ = load_reference();
    let batch = ref_.get("tdl_cir").unwrap().get("A").unwrap().get("batch").and_then(|v| v.as_u64()).expect("batch") as usize;
    for model_name in ["A", "D"] {
        let model = tdl_model_from(model_name);
        let mut tdl = TDL::new(model);
        tdl.set_delay_spread(300e-9);
        let (cir, _delays) = tdl.generate_seeded(batch, 42);
        let rust_powers = mean_cluster_power(&cir);
        let expected = f32_arr(ref_.get("tdl_cir").unwrap().get(model_name).unwrap(), "mean_power_per_cluster");
        assert_eq!(rust_powers.len(), expected.len(), "{model_name}: path count");
        for (i, (&got, &exp)) in rust_powers.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() / exp.max(1e-12) < 0.30,
                "{model_name}: cluster {i} power = {got}, Sionna = {exp}"
            );
        }
    }
}

#[test]
fn cdl_cir_mean_power_matches_sionna() {
    let ref_ = load_reference();
    let batch = ref_.get("cdl_cir").unwrap().get("A").unwrap().get("batch").and_then(|v| v.as_u64()).expect("batch") as usize;
    for model_name in ["A", "D"] {
        let model = cdl_model_from(model_name);
        let mut cdl = CDL::new(model);
        cdl.set_delay_spread(300e-9);
        let (cir, _delays) = cdl.generate_seeded(batch, 42);
        let rust_powers = mean_cluster_power(&cir);
        let expected = f32_arr(ref_.get("cdl_cir").unwrap().get(model_name).unwrap(), "mean_power_per_cluster");
        assert_eq!(rust_powers.len(), expected.len(), "{model_name}: path count");
        for (i, (&got, &exp)) in rust_powers.iter().zip(expected.iter()).enumerate() {
            assert!(
                (got - exp).abs() / exp.max(1e-12) < 0.30,
                "{model_name}: cluster {i} power = {got}, Sionna = {exp}"
            );
        }
    }
}


// --- AWGN statistics -----------------------------------------------------------

#[test]
fn awgn_noise_statistics_match_sionna() {
    use fionna_channel::AWGN;
    let ref_ = load_reference();
    let awgn = ref_.get("awgn").expect("awgn table");
    let no = num(awgn, "no") as f32;
    let batch = awgn.get("batch").and_then(|v| v.as_u64()).unwrap() as usize;
    let cols = awgn.get("shape").and_then(|v| v.as_array()).unwrap()[1].as_u64().unwrap() as usize;

    let signal = ndarray::Array2::<fionna_core::Complex>::zeros((batch, cols));
    let noisy = AWGN.add_noise_seeded(&signal, no, 42);

    let mut sum_re = 0.0_f64;
    let mut sum_im = 0.0_f64;
    let mut sum_re2 = 0.0_f64;
    let mut sum_im2 = 0.0_f64;
    let mut sum_power = 0.0_f64;
    let n = (batch * cols) as f64;
    for v in noisy.iter() {
        sum_re += v.re as f64;
        sum_im += v.im as f64;
        sum_re2 += (v.re as f64).powi(2);
        sum_im2 += (v.im as f64).powi(2);
        sum_power += (v.re as f64).powi(2) + (v.im as f64).powi(2);
    }
    let mean_re = sum_re / n;
    let mean_im = sum_im / n;
    let var_re = sum_re2 / n - mean_re * mean_re;
    let var_im = sum_im2 / n - mean_im * mean_im;
    let per_dim = (var_re + var_im) / 2.0;
    let total = sum_power / n;

    let expected_per_dim = num(awgn, "per_dim_variance");
    let expected_total = num(awgn, "total_variance");
    assert!(
        (per_dim - expected_per_dim).abs() / expected_per_dim < 0.30,
        "rust per-dim variance {per_dim}, sionna {expected_per_dim}"
    );
    assert!(
        (total - expected_total).abs() / expected_total < 0.30,
        "rust total variance {total}, sionna {expected_total}"
    );
}

// --- Flat fading channel statistics -------------------------------------------

#[test]
fn flat_fading_channel_matches_sionna() {
    use fionna_channel::GenerateFlatFadingChannel;
    let ref_ = load_reference();
    let flat = ref_.get("flat_fading").expect("flat_fading table");
    let num_tx = flat.get("num_tx").and_then(|v| v.as_u64()).unwrap() as usize;
    let num_rx = flat.get("num_rx").and_then(|v| v.as_u64()).unwrap() as usize;
    let batch = flat.get("batch").and_then(|v| v.as_u64()).unwrap() as usize;

    let gen = GenerateFlatFadingChannel::new(num_tx, num_rx);
    let h = gen.generate_seeded(batch, 42);

    let expected = flat.get("mean_power_per_element").and_then(|v| v.as_array()).expect("mean_power_per_element");
    for (r, row) in expected.iter().enumerate() {
        for (t, exp) in row.as_array().unwrap().iter().enumerate() {
            let exp = exp.as_f64().unwrap();
            let mut sum = 0.0_f64;
            for b in 0..batch {
                let v = h[(b, r, t)];
                sum += (v.re as f64).powi(2) + (v.im as f64).powi(2);
            }
            let got = sum / batch as f64;
            assert!(
                (got - exp).abs() / exp.max(1e-12) < 0.30,
                "rx{r} tx{t}: rust mean power {got}, sionna {exp}"
            );
        }
    }
}

// --- Rayleigh block fading channel statistics ---------------------------------

#[test]
fn rayleigh_block_fading_channel_matches_sionna() {
    use fionna_channel::RayleighBlockFading;
    let ref_ = load_reference();
    let ray = ref_.get("rayleigh_block_fading").expect("rayleigh_block_fading table");
    let num_tx = ray.get("num_tx").and_then(|v| v.as_u64()).unwrap() as usize;
    let num_rx = ray.get("num_rx").and_then(|v| v.as_u64()).unwrap() as usize;
    let batch = ray.get("batch").and_then(|v| v.as_u64()).unwrap() as usize;

    let ch = RayleighBlockFading::new(num_rx, num_tx, 1);
    let (cir, delays) = ch.generate_seeded(batch, 0.0, 0.0, 42);
    assert!(delays.iter().all(|&d| d == 0.0), "delays must be zero");

    let expected = ray.get("mean_power_per_element").and_then(|v| v.as_array()).expect("mean_power_per_element");
    for (r, row) in expected.iter().enumerate() {
        for (t, exp) in row.as_array().unwrap().iter().enumerate() {
            let exp = exp.as_f64().unwrap();
            let mut sum = 0.0_f64;
            for b in 0..batch {
                let v = cir[(b, 0, r, t)];
                sum += (v.re as f64).powi(2) + (v.im as f64).powi(2);
            }
            let got = sum / batch as f64;
            assert!(
                (got - exp).abs() / exp.max(1e-12) < 0.30,
                "rx{r} tx{t}: rust mean power {got}, sionna {exp}"
            );
        }
    }
}

// --- OFDM channel response statistics ------------------------------------------

#[test]
fn ofdm_channel_response_matches_sionna() {
    use fionna_channel::OFDMChannel;
    let ref_ = load_reference();
    let ofdm = ref_.get("ofdm_channel").expect("ofdm_channel table");
    let num_tx = ofdm.get("num_tx").and_then(|v| v.as_u64()).unwrap() as usize;
    let fft_size = ofdm.get("fft_size").and_then(|v| v.as_u64()).unwrap() as usize;
    let batch = ofdm.get("batch").and_then(|v| v.as_u64()).unwrap() as usize;

    let ch = OFDMChannel::new("rayleigh_block_fading", 1, num_tx, fft_size, 14);
    let h = ch.generate_channel_response_seeded(batch, 42);
    assert_eq!(h.shape(), &[batch, fft_size, num_tx]);

    let expected = ofdm.get("mean_power_per_subcarrier").and_then(|v| v.as_array()).expect("mean_power_per_subcarrier");
    for (t, row) in expected.iter().enumerate() {
        for (s, exp) in row.as_array().unwrap().iter().enumerate() {
            let exp = exp.as_f64().unwrap();
            let mut sum = 0.0_f64;
            for b in 0..batch {
                let v = h[(b, s, t)];
                sum += (v.re as f64).powi(2) + (v.im as f64).powi(2);
            }
            let got = sum / batch as f64;
            assert!(
                (got - exp).abs() / exp.max(1e-12) < 0.30,
                "tx{t} subcarrier{s}: rust mean power {got}, sionna {exp}"
            );
        }
    }
}
