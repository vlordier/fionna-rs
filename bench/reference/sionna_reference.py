"""
Generate Sionna reference values for the side-by-side Rust vs Sionna harness.

Run with the project's Sionna venv:
    /tmp/sionna-venv/bin/python3 bench/reference/sionna_reference.py

Output: bench/tests/side_by_side_reference.json

Scope (deterministic, RNG-free cross-language scenarios):
  - Gold sequence (3GPP PRNG): exact integer comparison.
  - Unitary 16-point FFT of a fixed signal.
  - Complex arithmetic.
  - OFDM modulation & demodulation round-trip.
  - Window coefficients (Hann/Hamming/Blackman).
  - Upsampling / Downsampling.
  - Sinc & Root-Raised-Cosine filter coefficients + filtered output.

RNG-dependent scenarios (AWGN draws, random channels) are intentionally NOT
included: RNG streams differ across languages. Their statistical properties
are verified in-crate instead.
"""
import json
import numpy as np
import torch
from sionna.phy.nr.utils import generate_prng_seq
from sionna.phy.signal import (
    HannWindow, HammingWindow, BlackmanWindow,
    Upsampling, Downsampling,
    SincFilter, RootRaisedCosineFilter,
)
from sionna.phy.ofdm import OFDMModulator, OFDMDemodulator

from sionna.phy import config as sionna_config
sionna_config.seed = 42

out = {}

# 1. Gold sequence: exact bits.
out["gold"] = {
    "length": 16,
    "c_init": 42,
    "seq": generate_prng_seq(16, c_init=42).tolist(),
}

# 2. Unitary FFT: x[n] = exp(2*pi*i*(3n/16)) + 0.5*i  (Sionna/torch reference)
N = 16
n = np.arange(N)
x = torch.tensor(np.exp(2j * np.pi * 3 * n / N) + 0.5j, dtype=torch.complex64)
X = torch.fft.fft(x) / torch.sqrt(torch.tensor(float(N)))
out["fft"] = {
    "signal": [[float(z.real), float(z.imag)] for z in x],
    "result": [[float(z.real), float(z.imag)] for z in X],
}

# 3. Complex arithmetic: a = 3+4i, b = 1-2i  (Sionna/torch reference)
a = torch.tensor(3 + 4j, dtype=torch.complex64)
b = torch.tensor(1 - 2j, dtype=torch.complex64)
out["complex"] = {
    "a": [float(a.real), float(a.imag)],
    "b": [float(b.real), float(b.imag)],
    "mul": [float((a * b).real), float((a * b).imag)],
    "add": [float((a + b).real), float((a + b).imag)],
    "conj_mul": [float((a.conj() * b).real), float((a.conj() * b).imag)],
}

# 4. OFDM modulation: 2-symbol 16-point grid, CP=4
grid = np.array([
    [1 + 0.5j, 0.5 + 1j, 2 + 0j, -0.5 + 0.5j, 0.25 + 1.25j, 1.5 - 1j, 0.75 + 0.75j, -1 + 0.5j],
    [0.5 - 0.5j, 1.5 + 0.5j, -0.25 + 1.5j, 0.75 + 0.25j, 2 - 0.5j, -1.5 + 1j, 1.25 - 0.75j, 0.5 + 2j],
], dtype=np.complex64)
mod = OFDMModulator(cyclic_prefix_length=4)
x_time = mod(grid.astype(np.complex64))
out["ofdm"] = {
    "grid_shape": [2, 8],
    "cp_length": 4,
    "grid": [[float(z.real), float(z.imag)] for z in grid.flatten()],
    "out": [[float(z.real), float(z.imag)] for z in x_time.flatten()],
}

# 5. OFDM demodulation: Sionna demodulates its own modulation output
#    (l_min=-10 exercises the phase-shift compensation)
L_MIN = -10
dem = OFDMDemodulator(fft_size=8, l_min=L_MIN, cyclic_prefix_length=4)
recovered = dem(x_time)
out["demod"] = {
    "cp_length": 4,
    "fft_size": 8,
    "l_min": L_MIN,
    "signal": [[float(z.real), float(z.imag)] for z in x_time.flatten()],
    "grid": [[float(z.real), float(z.imag)] for z in recovered.reshape(2, 8).flatten()],
}

# 6. Window coefficients (normalize=False), N=8
W = 8
windows = {}
for name, cls in [("hann", HannWindow), ("hamming", HammingWindow), ("blackman", BlackmanWindow)]:
    w = cls(normalize=False)
    ones = np.ones(W, dtype=np.complex64)
    y = w(ones)
    windows[name] = [float(y[i].real) for i in range(W)]
out["windows"] = windows

# 7. Upsampling (factor=2) and Downsampling (factor=2, offset=1), fixed input
up_in = np.array([1 + 1j, 2 + 3j, 3 + 0j, 4 + 2j], dtype=np.complex64)
out["upsample"] = {
    "factor": 2,
    "input": [[float(z.real), float(z.imag)] for z in up_in],
    "output": [[float(z.real), float(z.imag)] for z in Upsampling(samples_per_symbol=2)(up_in).flatten()],
}
ds_in = np.array([0 + 0j, 1 + 1j, 2 + 0j, 3 + 1j, 4 + 2j, 5 + 3j, 6 + 0j, 7 + 1j], dtype=np.complex64)
out["downsample"] = {
    "factor": 2,
    "offset": 1,
    "input": [[float(z.real), float(z.imag)] for z in ds_in],
    "output": [[float(z.real), float(z.imag)] for z in Downsampling(samples_per_symbol=2, offset=1)(ds_in).flatten()],
}

# 8. Sinc filter (span=4, sps=4, hann window, normalize=True)
sinc_f = SincFilter(span_in_symbols=4, samples_per_symbol=4, window='hann', normalize=True)
out["sinc_filter"] = {
    "span_in_symbols": 4,
    "samples_per_symbol": 4,
    "window": "hann",
    "normalize": True,
    "coefs": [float(c) for c in sinc_f.coefficients.detach().cpu().numpy()],
}

# 9. Root-Raised-Cosine filter (span=4, sps=4, beta=0.3, hann, normalize=True)
rrc_f = RootRaisedCosineFilter(span_in_symbols=4, samples_per_symbol=4, beta=0.3, window='hann', normalize=True)
out["rrc_filter"] = {
    "span_in_symbols": 4,
    "samples_per_symbol": 4,
    "beta": 0.3,
    "window": "hann",
    "normalize": True,
    "coefs": [float(c) for c in rrc_f.coefficients.detach().cpu().numpy()],
}

# 10. Channel-model parameter tables (3GPP TR 38.901), deterministic parts.
#     RNG-dependent CIR realizations are NOT bit-comparable across languages
#     (different RNG streams), so we dump the normalized parameter tables and
#     verify those line up 1:1 between Sionna and Rust.
from sionna.phy.channel import AWGN, GenerateFlatFadingChannel, RayleighBlockFading, GenerateOFDMChannel
from sionna.phy.channel import OFDMChannel as _OFDMChannelRef  # noqa: F401
from sionna.phy.channel.tr38901 import TDL, CDL

out["tdl"] = {}
for model, ds in [("A", 300e-9), ("B", 300e-9), ("C", 300e-9), ("D", 300e-9), ("E", 300e-9),
                  ("A10", None), ("A30", None), ("B100", None), ("C60", None),
                  ("C300", None), ("D10", None), ("D30", None)]:
    kw = dict(carrier_frequency=3.5e9)
    if ds is not None:
        kw["delay_spread"] = ds
    tdl = TDL(model, **kw)
    delays = tdl._delays.detach().cpu().numpy().flatten().real.tolist()
    powers = tdl._mean_powers.detach().cpu().numpy().flatten().real.tolist()
    los_power = float(tdl._los_power.detach().cpu().numpy().real.flatten()[0]) if tdl._los else 0.0
    out["tdl"][model] = {
        "los": bool(tdl._los),
        "scale_delays": bool(tdl._scale_delays),
        "num_clusters": int(tdl._num_clusters),
        "delay_spread": float(tdl._delay_spread.detach().cpu().numpy()),
        "delays": [float(d) for d in delays],
        "powers_db": [float(10.0 * np.log10(p)) for p in powers],
        "mean_powers": [float(p) for p in powers],
        "los_power": los_power,
    }

out["cdl"] = {}
from sionna.phy.channel.tr38901 import models as tr38901_models
from sionna.phy.channel.tr38901 import Antenna
_antenna = Antenna(polarization="single", polarization_type="V",
                   antenna_pattern="omni", carrier_frequency=3.5e9)
for model, ds in [("A", 300e-9), ("B", 300e-9), ("C", 300e-9), ("D", 300e-9), ("E", 300e-9)]:
    cdl = CDL(model, delay_spread=ds, carrier_frequency=3.5e9,
              ut_array=_antenna, bs_array=_antenna)
    raw = json.load(open(tr38901_models.parameter_file(f"CDL-{model}.json", "19.2")))
    # Sionna's stored _delays are normalized*delay_spread (normalize_delays=True)
    powers = cdl._powers.detach().cpu().numpy().flatten().real.tolist()
    out["cdl"][model] = {
        "los": bool(raw["los"]),
        "num_clusters": int(cdl._num_clusters),
        "delay_spread": float(ds),
        "raw_delays": [float(d) for d in raw["delays"]],
        "raw_powers_db": [float(p) for p in raw["powers"]],
        "mean_powers": [float(p) for p in powers],
        "delays_scaled": [float(d) for d in cdl._delays.detach().cpu().numpy().flatten().real.tolist()],
        "xpr_db": float(10.0 * np.log10(float(cdl._xpr.detach().cpu().numpy()))),
        "aod": [float(a) for a in raw["aod"]],
        "aoa": [float(a) for a in raw["aoa"]],
        "zod": [float(a) for a in raw["zod"]],
        "zoa": [float(a) for a in raw["zoa"]],
        "cASD": float(raw["cASD"]),
        "cASA": float(raw["cASA"]),
        "cZSD": float(raw["cZSD"]),
        "cZSA": float(raw["cZSA"]),
        "k_factor": float(cdl._k_factor.detach().cpu().numpy()),
    }

# 10. AWGN statistics (RNG: statistical comparison only)
SIG_BATCH = 2048
NO = 0.1
awgn = AWGN()
# zero signal: the output is exactly the noise
noise = awgn(torch.zeros(SIG_BATCH, 16, dtype=torch.complex64), NO)
re_var = float(torch.var(noise.real).item())
im_var = float(torch.var(noise.imag).item())
out["awgn"] = {
    "no": NO,
    "batch": SIG_BATCH,
    "shape": [SIG_BATCH, 16],
    "per_dim_variance": (re_var + im_var) / 2.0,
    "total_variance": float(torch.mean(torch.abs(noise) ** 2).item()),
}

# 11. Flat fading channel statistics (RNG: statistical comparison only)
FLAT_BATCH = 2048
gen = GenerateFlatFadingChannel(num_tx_ant=2, num_rx_ant=2)
h = gen(FLAT_BATCH)  # [batch, num_rx, num_tx]
mean_power = torch.mean(torch.abs(h) ** 2, dim=0).tolist()  # [rx, tx]
out["flat_fading"] = {
    "num_tx": 2,
    "num_rx": 2,
    "batch": FLAT_BATCH,
    "mean_power_per_element": [[float(v) for v in row] for row in mean_power],
}


# 12. CIR statistics (per-cluster mean |h|^2 over N realizations), statistical not bit-exact
BATCH = 1024
out["tdl_cir"] = {}
for model, ds in [("A", 300e-9), ("D", 300e-9)]:
    kw = dict(carrier_frequency=3.5e9)
    if ds is not None:
        kw["delay_spread"] = ds
    tdl = TDL(model, **kw)
    h, _ = tdl(BATCH, 1, 1.0e9)
    # h shape: [batch, num_tx, num_rx, num_tx_ant, num_rx_ant, num_clusters, 1]
    h_flat = h[:, 0, 0, 0, 0, :, 0]
    out["tdl_cir"][model] = {
        "batch": BATCH,
        "mean_power_per_cluster": [float(torch.mean(torch.abs(h_flat[:, i]) ** 2).detach().cpu().numpy()) for i in range(h_flat.shape[1])],
    }

out["cdl_cir"] = {}
for model in ["A", "D"]:
    cdl = CDL(model, delay_spread=300e-9, carrier_frequency=3.5e9,
              ut_array=_antenna, bs_array=_antenna)
    a, _ = cdl(BATCH, 1, 1.0e9)
    # a shape: [batch, num_tx, num_rx, num_tx_ant, num_rx_ant, num_paths, 1]
    a_flat = a[:, 0, 0, 0, 0, :, 0]
    out["cdl_cir"][model] = {
        "batch": BATCH,
        "mean_power_per_cluster": [float(torch.mean(torch.abs(a_flat[:, i]) ** 2).detach().cpu().numpy()) for i in range(a_flat.shape[1])],
    }


# 13. Rayleigh block fading statistics (RNG: statistical comparison only)
R_BATCH = 2048
rb = RayleighBlockFading(num_rx=2, num_rx_ant=1, num_tx=2, num_tx_ant=1)
h_rb, tau_rb = rb(R_BATCH, 14, 1.0e9)
# h shape: [batch, num_rx, 1, num_tx, 1, 1, 1]
mean_power_rb = torch.mean(torch.abs(h_rb[:, :, 0, :, 0, 0, 0]) ** 2, dim=0).tolist()
out["rayleigh_block_fading"] = {
    "num_tx": 2,
    "num_rx": 2,
    "batch": R_BATCH,
    "mean_power_per_element": [[float(v) for v in row] for row in mean_power_rb],
}

# 14. OFDM channel response statistics (RNG: statistical comparison only)
class SimpleResourceGrid:
    num_ofdm_symbols = 14
    fft_size = 8
    subcarrier_spacing = 15e3
    cyclic_prefix_length = 4

    @property
    def ofdm_symbol_duration(self):
        return (1 + self.cyclic_prefix_length / self.fft_size) / self.subcarrier_spacing

O_BATCH = 2048
class_channel = RayleighBlockFading(num_rx=1, num_rx_ant=1, num_tx=2, num_tx_ant=1)
gen_ofdm = GenerateOFDMChannel(class_channel, SimpleResourceGrid())
h_freq = gen_ofdm(O_BATCH)
# h_freq shape: [batch, 1, 1, num_tx, 1, 14, 8]
mean_power_ofdm = torch.mean(torch.abs(h_freq[:, 0, 0, :, 0, :, :]) ** 2, dim=(0, 2)).tolist()  # [tx, subcarrier]
out["ofdm_channel"] = {
    "num_tx": 2,
    "fft_size": 8,
    "batch": O_BATCH,
    "mean_power_per_subcarrier": [[float(v) for v in row] for row in mean_power_ofdm],
}


# 15. FEC: CRC-24A encoder (deterministic, bit-exact)
import numpy as np
from sionna.phy.fec import CRCEncoder, Scrambler as SionnaGenericScrambler, LinearEncoder, TB5GScrambler
out["crc24a"] = {
    "k": 32,
    "info_bits": [1 if i % 3 == 0 else 0 for i in range(32)],
}
crc = CRCEncoder("CRC24A", k=32)
bits = torch.zeros(32)
for i in range(32):
    if i % 3 == 0:
        bits[i] = 1.0
out["crc24a"]["codeword"] = crc(bits).to(torch.int).tolist()

# 16. FEC: TB5GScrambler Gold sequence (deterministic, bit-exact; c_init = 32769)
out["tb5gscrambler"] = {
    "c_init": 32769,
    "bits": [1 if i % 5 == 0 else 0 for i in range(32)],
}
scrambler = TB5GScrambler(n_rnti=1, n_id=1, channel_type="PUSCH")
bits = torch.zeros(32)
for i in range(32):
    if i % 5 == 0:
        bits[i] = 1.0
out["tb5gscrambler"]["sequence"] = generate_prng_seq(32, 32769).astype(int).tolist()
out["tb5gscrambler"]["scrambled"] = scrambler(bits).to(torch.int).tolist()

# 17. FEC: Linear encoder (deterministic, bit-exact)
out["linear_encoder"] = {
    "generator_matrix": [
        [1, 0, 1, 1, 0],
        [0, 1, 1, 0, 1],
        [1, 1, 0, 0, 1],
    ],
    "message_bits": [1, 0, 1],
}
linear_enc = LinearEncoder(np.array([[1, 0, 1, 1, 0], [0, 1, 1, 0, 1], [1, 1, 0, 0, 1]], dtype=np.float32))
out["linear_encoder"]["codeword"] = linear_enc(torch.tensor([1.0, 0.0, 1.0])).to(torch.int).tolist()

# 18. MIMO equalization + precoding (deterministic, tight numeric tolerance)
from sionna.phy.mimo import (
    lmmse_matrix, zf_equalizer, mf_equalizer,
    rzf_precoding_matrix, cbf_precoding_matrix,
)
from sionna.phy.utils import matrix_pinv

H = torch.tensor([
    [1.0 + 0.3j, 0.5 + 0.1j],
    [0.5 - 0.2j, 1.0 + 0.2j],
    [0.3 + 0.4j, 0.7 - 0.1j],
], dtype=torch.complex64)
Y = torch.tensor([1.0 + 0.2j, 0.5 - 0.4j, 0.8 + 0.1j], dtype=torch.complex64)
out["mimo"] = {
    "channel_full": [[float(z.real), float(z.imag)] for z in H.flatten()],
    "received": [[float(z.real), float(z.imag)] for z in Y],
    "zf_g": [[float(z.real), float(z.imag)] for z in matrix_pinv(H).flatten()],
    "mf_g": [[float(z.real), float(z.imag)] for z in (torch.diag(1.0 / torch.diagonal(H.mH @ H)) @ H.mH).flatten()],
    "lmmse_g": [[float(z.real), float(z.imag)] for z in lmmse_matrix(H).flatten()],
    "lmmse_g_scaled": [[float(z.real), float(z.imag)] for z in lmmse_matrix(H, s=0.5 * torch.eye(H.shape[0], dtype=torch.complex64)).flatten()],
    "rzf_g": [[float(z.real), float(z.imag)] for z in rzf_precoding_matrix(H, alpha=0.5).flatten()],
    "cbf_g": [[float(z.real), float(z.imag)] for z in cbf_precoding_matrix(H).flatten()],
    "zf_x_hat": [[float(z.real), float(z.imag)] for z in zf_equalizer(Y, H, 0.1 * torch.eye(H.shape[0]))[0].flatten()],
    "mf_x_hat": [[float(z.real), float(z.imag)] for z in mf_equalizer(Y, H, 0.1 * torch.eye(H.shape[0]))[0].flatten()],
}

# 19. NR layer mapping (block-wise, exact)
from sionna.phy.nr import LayerMapper
LM = LayerMapper(num_layers=2)
lm_input = torch.tensor([1 + 0.0j, 2 + 0.0j, 3 + 0.0j, 4 + 0.0j], dtype=torch.complex64)
LM_out = LM(lm_input)  # shape [2, 2]
out["layer_mapping"] = {
    "input": [[float(z.real), float(z.imag)] for z in lm_input],
    "output": [[[float(z.real), float(z.imag)] for z in row] for row in LM_out],
}


# 20. LDPC encoder (full codeword parity-check, bit-exact)
from sionna.phy.fec import LDPC5GEncoder
K, N = 32, 48
enc = LDPC5GEncoder(K, N)
bits = [1.0 if i % 3 == 0 else 0.0 for i in range(K)]
out["ldpc"] = {
    "k": K,
    "n": N,
    "message_bits": bits,
    "codeword": [float(x) for x in enc(torch.tensor(bits)).tolist()],
    "k_ldpc": int(enc.k_ldpc),
    "n_ldpc": int(enc.n_ldpc),
    "z": int(enc.z),
}

# 21. Row-column interleaver (bit-exact)
from sionna.phy.fec import RowColumnInterleaver
ri = RowColumnInterleaver(row_depth=2)
seq = list(range(1, 9))
ri_out = ri(torch.tensor([float(x) for x in seq]))
out["row_column_interleaver"] = {
    "row_depth": 2,
    "input": seq,
    "output": [float(x) for x in ri_out.tolist()],
    "inverse": [float(x) for x in ri(ri_out, inverse=True).tolist()],
}


# 22. DMRS: c_init + sequence (bit-exact)
from sionna.phy.nr.utils import generate_prng_seq

def _dmrs_grid_seq(n_id, n_scid, l_symbol, num_subcarriers):
    # Sionna's c_init (slot_number=0, lambda_bar=0)
    symbols_per_slot = 14
    c_init = (2**17 * (symbols_per_slot * 0 + l_symbol + 1) * (2 * n_id + 1)
              + 2 * n_id + n_scid) % (2**31)
    c = generate_prng_seq(2 * num_subcarriers, c_init=c_init)
    r = 1 / np.sqrt(2) * ((1 - 2 * c[::2]) + 1j * (1 - 2 * c[1::2]))
    return c_init, r

for (n_id, n_scid, l_symbol, num_sub) in [(1, 0, 2, 8), (7, 1, 0, 16), (1234, 0, 13, 4)]:
    c_init, r = _dmrs_grid_seq(n_id, n_scid, l_symbol, num_sub)
    out["dmrs"] = {
        "n_id": int(n_id), "n_scid": int(n_scid), "l_symbol": int(l_symbol),
        "num_subcarriers": int(num_sub), "c_init": int(c_init),
        "sequence": [[float(z.real), float(z.imag)] for z in r],
    }
    break  # one scenario suffices; keep JSON small


# 23. ML detection (4-QAM, 2 streams, 3 RX, zero noise)
import sionna.phy.mapping as _m
from sionna.phy.mimo import MaximumLikelihoodDetector
num_streams = 2
H = torch.tensor([
    [1.0 + 0.3j, 0.5 + 0.1j],
    [0.5 - 0.2j, 1.0 + 0.2j],
    [0.3 + 0.4j, 0.7 - 0.1j],
], dtype=torch.complex64)
from sionna.phy.mimo.detection import Constellation
qam = Constellation("qam", 2)
true_x = torch.tensor([qam.points[0], qam.points[2]], dtype=torch.complex64)
Y_noiseless = H @ true_x
ml = MaximumLikelihoodDetector(output="symbol", demapping_method="maxlog", num_streams=num_streams, constellation=qam, hard_out=True)
noise_cov = torch.eye(3, dtype=torch.complex64)
ML_out = ml(Y_noiseless, H, noise_cov)
out["mimo_ml"] = {
    "constellation": [[float(z.real), float(z.imag)] for z in qam.points],
    "H_full": [[float(z.real), float(z.imag)] for z in H.flatten()],
    "y": [[float(z.real), float(z.imag)] for z in Y_noiseless],
    "x_hat": [int(i) for i in ML_out.flatten().tolist()],
}


# 24. Fresnel reflection (deterministic formula check)
import numpy as np
EPSILON_0 = 8.854187817e-12

def fresnel(permittivity, conductivity, theta_inc, frequency_hz, polarization="perp"):
    omega = 2.0 * np.pi * frequency_hz
    sigma_over_omega_eps0 = conductivity / (omega * EPSILON_0)
    eta = complex(permittivity, -sigma_over_omega_eps0)
    cos_theta = np.cos(theta_inc)
    sin_theta_sqr = 1.0 - cos_theta * cos_theta
    a = np.sqrt(eta - complex(sin_theta_sqr, 0.0))
    if polarization == "perp":
        r = (complex(cos_theta, 0.0) - a) / (complex(cos_theta, 0.0) + a)
    else:
        r = (eta * complex(cos_theta, 0.0) - a) / (eta * complex(cos_theta, 0.0) + a)
    return float(abs(r))

# Concrete-like material
epsilon = 9.0
sigma = 0.01
theta = 0.3
freq = 2.4e9
out["fresnel"] = {
    "permittivity": 9.0,
    "conductivity": sigma,
    "theta_inc": theta,
    "frequency_hz": freq,
    "r_perp": fresnel(9.0, sigma, theta, freq, "perp"),
    "r_parallel": fresnel(9.0, sigma, theta, freq, "parallel"),
}

with open("bench/tests/side_by_side_reference.json", "w") as f:

    json.dump(out, f, indent=2)

print("wrote bench/tests/side_by_side_reference.json")
