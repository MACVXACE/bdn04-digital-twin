"""Deterministic signal sources, mirrored in web/src/engine/signals.ts.

All amplitudes in the presets are scenario assumptions in volts at the receive
electrode, not measurements. Low-frequency interferers (EMG, mains, motion) are
synthesised at fs_lo and linearly interpolated to fs (their bands sit far below
fs_lo / 2, so linear interpolation adds negligible error and is exact arithmetic).
"""
from __future__ import annotations

import numpy as np

from ._jit import jit
from .detmath import TWO_PI, dcos, dcos_cycles, dsin_cycles
from .filters import biquad, biquad_coeffs
from .prng import gauss_fill


@jit
def carrier_table(period):
    c = np.empty(period)
    for k in range(period):
        c[k] = dcos(TWO_PI * k / period)
    return c


@jit
def bpsk(bits, spb, period, amp):
    """BPSK: amp * (2b - 1) * cos(2 pi n / period), spb samples per bit."""
    car = carrier_table(period)
    n = bits.shape[0] * spb
    out = np.empty(n)
    for k in range(bits.shape[0]):
        sym = amp if bits[k] == 1 else -amp
        for j in range(spb):
            i = k * spb + j
            out[i] = sym * car[i % period]
    return out


@jit
def upsample_linear(x_lo, D, n):
    out = np.empty(n)
    for i in range(n):
        k = i // D
        frac = (i - k * D) / D
        a = x_lo[k]
        b = x_lo[k + 1]
        out[i] = a + (b - a) * frac
    return out


@jit
def hann_bump(t, t0, width):
    """Raised-cosine bump on [t0, t0 + width], 0 elsewhere."""
    if t < t0 or t > t0 + width:
        return 0.0
    return 0.5 - 0.5 * dcos(TWO_PI * (t - t0) / width)


@jit
def smoothstep(t, t0, tau):
    """0 before t0, raised-cosine rise over tau, 1 after."""
    if t <= t0:
        return 0.0
    if t >= t0 + tau:
        return 1.0
    return 0.5 - 0.5 * dcos(3.141592653589793 * (t - t0) / tau)


@jit
def _rms(x):
    s = 0.0
    for i in range(x.shape[0]):
        s += x[i] * x[i]
    return np.sqrt(s / x.shape[0]) if x.shape[0] > 0 else 0.0


@jit
def _emg_envelope(n_lo, fs_lo, bursts, floor):
    env = np.empty(n_lo)
    for i in range(n_lo):
        t = i / fs_lo
        v = floor
        for b in range(bursts.shape[0]):
            v += hann_bump(t, bursts[b, 0], bursts[b, 1])
        env[i] = v
    return env


def emg_lo(seed, n_lo, fs_lo, bursts, floor, rms):
    """sEMG-like: Gaussian -> 2nd-order HP 20 Hz -> 2nd-order LP 450 Hz -> burst envelope -> scaled to rms."""
    g = gauss_fill(seed, n_lo)
    hp = biquad_coeffs("highpass", 20.0, fs_lo, 0.7071067811865476)
    lp = biquad_coeffs("lowpass", 450.0, fs_lo, 0.7071067811865476)
    x = biquad(biquad(g, *hp), *lp)
    env = _emg_envelope(n_lo, fs_lo, np.asarray(bursts, dtype=np.float64).reshape(-1, 2), float(floor))
    x = x * env
    r = _rms(x)
    if r > 0.0:
        x = x * (rms / r)
    return x


@jit
def _mains_kernel(n_lo, fs_lo, f0, amps, phases, burst_t0, burst_w, has_burst):
    out = np.empty(n_lo)
    for i in range(n_lo):
        t = i / fs_lo
        v = 0.0
        for h in range(amps.shape[0]):
            harm = 2 * h + 1
            v += amps[h] * dsin_cycles(harm * f0 * t + phases[h])
        if has_burst:
            v = v * hann_bump(t, burst_t0, burst_w)
        out[i] = v
    return out


def mains_lo(n_lo, fs_lo, f0, amp, harmonics, phases, burst):
    """Mains hum: odd harmonics 1, 3, 5, ... with relative amplitudes `harmonics` (fundamental peak = amp)."""
    amps = np.asarray([amp * h for h in harmonics], dtype=np.float64)
    ph = np.asarray(phases, dtype=np.float64)
    if burst is None:
        return _mains_kernel(n_lo, fs_lo, float(f0), amps, ph, 0.0, 1.0, False)
    return _mains_kernel(n_lo, fs_lo, float(f0), amps, ph, float(burst[0]), float(burst[1]), True)


@jit
def _motion_kernel(n_lo, fs_lo, step_t, step_a, tau, bump_t0, bump_w, depth):
    base = np.empty(n_lo)
    gain = np.empty(n_lo)
    for i in range(n_lo):
        t = i / fs_lo
        b = 0.0
        for k in range(step_t.shape[0]):
            b += step_a[k] * smoothstep(t, step_t[k], tau)
        g = 0.0
        for k in range(bump_t0.shape[0]):
            g += hann_bump(t, bump_t0[k], bump_w[k])
        base[i] = b
        gain[i] = depth * g
    return base, gain


def motion_lo(seed, n_lo, fs_lo, steps, step_amp, smooth, gain_bumps, gain_depth):
    """Electrode motion: baseline steps of random sign/size (|a| <= step_amp) and a slow
    multiplicative gain change (return-path capacitance varies with posture)."""
    u = gauss_fill(seed, len(steps))  # step sizes: Irwin-Hall, clipped to +-1 after scaling
    a = np.asarray([step_amp * max(-1.0, min(1.0, v / 3.0)) for v in u], dtype=np.float64)
    gb = np.asarray(gain_bumps, dtype=np.float64).reshape(-1, 2)
    return _motion_kernel(n_lo, fs_lo, np.asarray(steps, dtype=np.float64), a, float(smooth),
                          np.ascontiguousarray(gb[:, 0]), np.ascontiguousarray(gb[:, 1]), float(gain_depth))


@jit
def tone(n, f, fs, amp):
    out = np.empty(n)
    r = f / fs
    for i in range(n):
        out[i] = amp * dsin_cycles(i * r)
    return out


@jit
def fir(h, x):
    n = x.shape[0]
    out = np.empty(n)
    for i in range(n):
        s = 0.0
        for k in range(h.shape[0]):
            if i - k >= 0:
                s += h[k] * x[i - k]
        out[i] = s
    return out
