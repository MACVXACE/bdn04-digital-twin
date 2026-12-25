"""Scenario runner: EQS-HBC channel -> RX electrode model -> AFE/ADC -> 5 chains -> BPSK decision.

Mirrored in web/src/engine/link.ts. The data path is bit-identical across the two
languages for identical inputs; the only libm call that feeds it is the channel gain
(pow / sqrt / log10 in the Cole-Cole and MNA code), which `simulate(..., gain=...)`
lets a caller pin so the parity tests can check the rest bit for bit.

Model (RX-referred, volts at the receive electrode; amplitudes are scenario assumptions):
  primary   p = G (1 + m(t)) s(t) + (h_I * i)(t) + w_p(t)
  reference r = sum_c a_c i_c(t) + w_r(t) + leak * G (1 + m(t)) s(t)
  s: BPSK at fc = fs/8, G = |H(fc)| from the MNA (ideal carrier sync, so the phase is removed)
  i: EMG + mains + motion baseline + in-band tone; h_I: short coupling FIR
  optional first-order AFE high-pass, then a clipping B-bit ADC (outputs in full-scale units)
Chains: mf (matched filter only), bpf (2 x RBJ band-pass at fc), nlms, rls, dcd (ANC with u = r, d = p).
"""
from __future__ import annotations

import json
import math
import os
from dataclasses import replace

import numpy as np

from . import adaptive
from ._jit import jit
from .detmath import dlog10, fround
from .filters import apply_biquads, biquad_coeffs, rc_highpass
from .metrics import chain_metrics, decision_stats
from .mna import config_from_dict, eqs_channel_point
from .prng import bits_fill, gauss_fill, stream_seed
from .signals import bpsk, carrier_table, emg_lo, fir, mains_lo, motion_lo, tone, upsample_linear

CHAINS = ("mf", "bpf", "nlms", "rls", "dcd")
CHAIN_LABELS = {"mf": "Matched filter only", "bpf": "Band-pass + MF", "nlms": "NLMS ANC",
                "rls": "RLS ANC (guarded)", "dcd": "DCD-RLS ANC (ridge)"}

_HERE = os.path.dirname(os.path.abspath(__file__))
PRESETS_PATH = os.path.join(os.path.dirname(_HERE), "spec", "presets.json")


def load_presets(path: str = PRESETS_PATH) -> dict:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def get_preset(presets: dict, pid: str) -> dict:
    for p in presets["presets"]:
        if p["id"] == pid:
            return p
    raise KeyError(pid)


@jit
def adc(x, full_scale, n_bits):
    """Clip to [-1, 1 - q] full-scale units, then round half up to the q grid. Returns (codes, n_clipped)."""
    n = x.shape[0]
    q = 2.0
    for _ in range(n_bits):
        q = q * 0.5
    hi = 1.0 - q
    out = np.empty(n)
    clipped = 0
    for i in range(n):
        v = x[i] / full_scale
        if v > hi:
            v = hi
            clipped += 1
        elif v < -1.0:
            v = -1.0
            clipped += 1
        out[i] = np.floor(v / q + 0.5) * q
    return out, clipped


@jit
def _sumsq(x):
    s = 0.0
    for i in range(x.shape[0]):
        s += x[i] * x[i]
    return s


def _power_db(num, den):
    a = _sumsq(num)
    b = _sumsq(den)
    if a <= 0:
        return -300.0
    if b <= 0:
        return 300.0
    return 10.0 * dlog10(a / b)


def channel_gain(preset: dict, fc: float) -> dict:
    cfg = config_from_dict(preset.get("channel", {}))
    return eqs_channel_point(fc, cfg)


def simulate(presets: dict, pid: str, seed: int = 0, gain: float | None = None,
             overrides: dict | None = None, keep_traces: bool = True,
             duration_s: float | None = None) -> dict:
    if not isinstance(seed, int) or seed < 0 or seed > 0xFFFFFFFF:
        raise ValueError("seed must be an int in [0, 2^32)")
    c = presets["common"]
    p = dict(get_preset(presets, pid))
    if overrides:
        for k, v in overrides.items():
            p[k] = v
    fs = float(c["fs"])
    period = int(c["carrier_period"])
    fc = fs / period
    rb = float(c["bit_rate"])
    spb = int(fs // rb)
    dur = float(c["duration_s"]) if duration_s is None else float(duration_s)
    if not (0.0 < dur <= 1.0):
        raise ValueError("duration_s must be in (0, 1] s")
    K = int(fround(dur * rb))
    if K < 2:
        raise ValueError("duration too short: need at least 2 bits")
    n = K * spb
    fs_lo = float(c["fs_lo"])
    D = int(fs // fs_lo)
    n_lo = n // D + 2
    anc = dict(c["anc"])
    anc.update(p.get("anc", {}))

    ch = None
    if gain is None:
        ch = channel_gain(p, fc)
        gain = ch["mag"]
    gain = float(gain)
    if not (gain > 0.0) or not math.isfinite(gain):
        raise ValueError("channel gain must be finite and > 0")

    bits = bits_fill(stream_seed(seed, 1), K)
    s = bpsk(bits, spb, period, float(c["v_tx"]))

    itf = p.get("interference", {})
    zeros = np.zeros(n)
    emg = zeros
    if itf.get("emg"):
        e = itf["emg"]
        emg = upsample_linear(emg_lo(stream_seed(seed, 2), n_lo, fs_lo, e["bursts"], e["floor"], e["rms"]), D, n)
    mains = zeros
    if itf.get("mains"):
        m = itf["mains"]
        mains = upsample_linear(mains_lo(n_lo, fs_lo, m["hz"], m["amp"], m["harmonics"], m["phases"],
                                         m.get("burst")), D, n)
    base = zeros
    gmod = zeros
    if itf.get("motion"):
        mo = itf["motion"]
        b_lo, g_lo = motion_lo(stream_seed(seed, 3), n_lo, fs_lo, mo["steps"], mo["step_amp"], mo["smooth"],
                               mo["gain_bumps"], mo["gain_depth"])
        base = upsample_linear(b_lo, D, n)
        gmod = upsample_linear(g_lo, D, n)
    inband = zeros
    if itf.get("inband"):
        ib = itf["inband"]
        inband = tone(n, float(ib["hz"]), fs, float(ib["amp"]))

    data_rx = gain * (1.0 + gmod) * s
    interf = emg + mains + base + inband
    h_i = np.asarray(c["coupling_fir"], dtype=np.float64)
    prim = data_rx + fir(h_i, interf) + float(p["noise_rms"]) * gauss_fill(stream_seed(seed, 4), n)
    ref = p["reference"]
    sees = ref["sees"]
    refs = (float(sees.get("emg", 0.0)) * emg + float(sees.get("mains", 0.0)) * mains
            + float(sees.get("motion", 0.0)) * base + float(sees.get("inband", 0.0)) * inband)
    refs = refs + float(ref["noise_rms"]) * gauss_fill(stream_seed(seed, 5), n) + float(ref["data_leak"]) * data_rx

    sir_in = _power_db(data_rx, prim - data_rx)
    afe = float(p.get("afe_hp_hz", 0.0))
    if afe > 0.0:
        prim_a = rc_highpass(prim, afe, fs)
        ref_a = rc_highpass(refs, afe, fs)
    else:
        prim_a, ref_a = prim, refs
    fsv = float(p["adc_fs"])
    nb = int(c["adc_bits"])
    pq, clip_p = adc(prim_a, fsv, nb)
    rq, clip_r = adc(ref_a, fsv, nb)

    car = carrier_table(period)
    K_eval = K - 1
    clean = data_rx / fsv
    ideal = decision_stats(clean, car, spb, K_eval, 0)
    bits_eval = np.ascontiguousarray(bits[:K_eval])

    q = float(c["bpf_q"])
    bp = biquad_coeffs("bandpass", fc, fs, q)
    bpf_delay = int(fround(4.0 * q / (6.283185307179586 * fc) * fs))
    N = int(anc["n_taps"])

    outs = {}
    tele = {}
    outs["mf"] = (pq, 0)
    outs["bpf"] = (apply_biquads(pq, [bp, bp]), bpf_delay)
    r1 = adaptive.nlms(rq, pq, N, anc["nlms_mu"], anc["nlms_eps"])
    outs["nlms"] = (r1["e"], 0)
    tele["nlms"] = {"w": r1["w"].tolist()}
    r2 = adaptive.rls(rq, pq, N, anc["rls_lam"], anc["rls_delta"], anc["rls_trace_cap"])
    outs["rls"] = (r2["e"], 0)
    tele["rls"] = {"w": r2["w"].tolist(), "resets": r2["resets"]}
    r3 = adaptive.dcd_rls(rq, pq, N, anc["dcd_lam"], anc["dcd_delta"], anc["dcd_H"], anc["dcd_Mb"], anc["dcd_Nu"])
    outs["dcd"] = (r3["e"], 0)
    tele["dcd"] = {"w": r3["w"].tolist(), "updates_per_sample": r3["updates_per_sample"],
                   "min_diag_R": r3["min_diag_R"]}

    chains = {}
    curves = {}
    statsd = {}
    for name in CHAINS:
        y, dly = outs[name]
        st = decision_stats(y, car, spb, K_eval, dly)
        m, avg = chain_metrics(st, ideal, bits_eval, rb)
        m["decision_delay_us"] = (dly + spb) / fs * 1e6
        m.update(tele.get(name, {}))
        chains[name] = m
        curves[name] = avg
        statsd[name] = st

    res = {
        "preset": pid,
        "seed": seed,
        "gain": gain,
        "gain_db": 20.0 * dlog10(gain),
        "channel": ch,
        "fs": fs, "fc": fc, "bit_rate": rb, "spb": spb, "n_samples": n, "n_bits_eval": K_eval,
        "sir_in_db": sir_in,
        "clipped_primary": int(clip_p), "clipped_reference": int(clip_r),
        "bpf_delay": bpf_delay,
        "chains": chains,
    }
    if keep_traces:
        res["traces"] = {
            "primary": pq, "reference": rq, "clean": clean,
            "out": {k: outs[k][0] for k in CHAINS},
            "curves": curves, "stats": statsd, "ideal": ideal, "bits": bits_eval,
        }
    return res
