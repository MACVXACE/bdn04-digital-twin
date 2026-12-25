"""RBJ-cookbook biquads (Direct Form I) and a first-order RC high-pass, mirrored in TS.

Coefficients use the deterministic dsin/dcos so both languages get identical values.
"""
from __future__ import annotations

import numpy as np

from ._jit import jit
from .detmath import TWO_PI, dcos, dsin


def biquad_coeffs(kind: str, f0: float, fs: float, q: float):
    """Return (b0, b1, b2, a1, a2), normalised by a0. kind: 'bandpass' (0 dB peak), 'lowpass', 'highpass'."""
    if not (0.0 < f0 < fs / 2.0):
        raise ValueError(f"f0 must be in (0, fs/2), got {f0}")
    if not (q > 0.0):
        raise ValueError("q must be > 0")
    w0 = TWO_PI * f0 / fs
    c = dcos(w0)
    s = dsin(w0)
    alpha = s / (2.0 * q)
    a0 = 1.0 + alpha
    if kind == "bandpass":
        b0, b1, b2 = alpha, 0.0, -alpha
    elif kind == "lowpass":
        b0, b1, b2 = (1.0 - c) / 2.0, 1.0 - c, (1.0 - c) / 2.0
    elif kind == "highpass":
        b0, b1, b2 = (1.0 + c) / 2.0, -(1.0 + c), (1.0 + c) / 2.0
    else:
        raise ValueError(kind)
    return b0 / a0, b1 / a0, b2 / a0, (-2.0 * c) / a0, (1.0 - alpha) / a0


@jit
def biquad(x, b0, b1, b2, a1, a2):
    n = x.shape[0]
    y = np.empty(n)
    x1 = 0.0
    x2 = 0.0
    y1 = 0.0
    y2 = 0.0
    for i in range(n):
        xi = x[i]
        yi = b0 * xi + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2
        x2 = x1
        x1 = xi
        y2 = y1
        y1 = yi
        y[i] = yi
    return y


def apply_biquads(x, coeffs):
    y = np.ascontiguousarray(x, dtype=np.float64)
    for c in coeffs:
        y = biquad(y, *c)
    return y


@jit
def rc_highpass(x, fc, fs):
    """y[n] = a (y[n-1] + x[n] - x[n-1]),  a = RC / (RC + dt),  RC = 1 / (2 pi fc)."""
    n = x.shape[0]
    y = np.empty(n)
    rc = 1.0 / (6.283185307179586 * fc)
    dt = 1.0 / fs
    a = rc / (rc + dt)
    yp = 0.0
    xp = 0.0
    for i in range(n):
        yi = a * (yp + x[i] - xp)
        y[i] = yi
        yp = yi
        xp = x[i]
    return y
