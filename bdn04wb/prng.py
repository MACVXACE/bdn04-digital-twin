"""mulberry32 PRNG and an Irwin-Hall Gaussian, mirrored in web/src/engine/prng.ts.

mulberry32 (public domain, T. Ettinger). All arithmetic is on unsigned 32-bit
values held in int64, with a split multiply so the numba path never overflows.
The Gaussian is the sum of 12 uniforms minus 6 (unit variance, bounded at +-6):
arithmetic only, so it is bit-identical across languages. Its tails are lighter
than a true Gaussian; BER below ~1e-6 is therefore not modelled faithfully.
"""
from __future__ import annotations

import numpy as np

from ._jit import jit

MASK = 0xFFFFFFFF


@jit
def imul32(a, b):
    lo = (a & 0xFFFF) * b
    hi = ((a >> 16) * b) & 0xFFFF
    return (lo + (hi << 16)) & 0xFFFFFFFF


@jit
def mb32_next(state):
    """Return (new_state, uniform in [0, 1))."""
    a = (state + 0x6D2B79F5) & 0xFFFFFFFF
    t = imul32(a ^ (a >> 15), a | 1)
    t = ((t + imul32(t ^ (t >> 7), t | 61)) & 0xFFFFFFFF) ^ t
    out = (t ^ (t >> 14)) & 0xFFFFFFFF
    return a, out / 4294967296.0


@jit
def stream_seed(seed, stream):
    """Independent stream seed: imul(seed, golden) + stream, mod 2^32."""
    return (imul32(seed & 0xFFFFFFFF, 0x9E3779B1) + stream) & 0xFFFFFFFF


@jit
def uniform_fill(seed, n):
    out = np.empty(n)
    s = seed & 0xFFFFFFFF
    for i in range(n):
        s, u = mb32_next(s)
        out[i] = u
    return out


@jit
def gauss_fill(seed, n):
    out = np.empty(n)
    s = seed & 0xFFFFFFFF
    for i in range(n):
        acc = 0.0
        for _ in range(12):
            s, u = mb32_next(s)
            acc += u
        out[i] = acc - 6.0
    return out


@jit
def bits_fill(seed, n):
    out = np.empty(n, dtype=np.int64)
    s = seed & 0xFFFFFFFF
    for i in range(n):
        s, u = mb32_next(s)
        out[i] = 1 if u < 0.5 else 0
    return out
