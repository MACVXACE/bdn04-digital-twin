"""Deterministic elementary functions, mirrored line for line in web/src/engine/detmath.ts.

libm sin/cos differ by an ULP between glibc and V8. Everything on the DSP path
therefore uses these arithmetic-only versions, so Python and TypeScript produce
bit-identical results for identical inputs.

dsin: range reduction to [-pi, pi], fold to [-pi/2, pi/2], Taylor series to r^21
in nested (Horner) form. Truncation error < (pi/2)^23 / 23! ~ 1.3e-18; total error
is dominated by the range reduction (absolute error ~ |x| * 2.4e-16).
"""
from __future__ import annotations

import math

from ._jit import jit

PI = 3.141592653589793
TWO_PI = 6.283185307179586
HALF_PI = 1.5707963267948966


@jit
def fround(x):
    """Round half up: floor(x + 0.5). Same as the TS port; unlike Python's round()."""
    return math.floor(x + 0.5)


@jit
def dsin(x):
    k = math.floor(x / TWO_PI + 0.5)
    r = x - k * TWO_PI
    if r > HALF_PI:
        r = PI - r
    elif r < -HALF_PI:
        r = -PI - r
    r2 = r * r
    t = 1.0
    m = 20
    while m >= 2:
        t = 1.0 - (r2 / (m * (m + 1))) * t
        m -= 2
    return r * t


@jit
def dcos(x):
    return dsin(x + HALF_PI)


@jit
def dsin_cycles(c):
    """sin(2*pi*c) after reducing c to its fractional part (keeps phase exact for long runs)."""
    f = c - math.floor(c)
    return dsin(TWO_PI * f)


@jit
def dcos_cycles(c):
    f = c - math.floor(c)
    return dcos(TWO_PI * f)


# --------------------------------------------------------------------------- #
# Deterministic log / exp / pow (added after the parity audit: the channel model's only
# cross-language drift came from 1-ULP differences in libm pow, amplified about 2e6 times
# by the ill-conditioned low-frequency MNA matrix). Arithmetic only, so Python and TS agree
# bit for bit. Accuracy: a few ULP relative to the true value.
# --------------------------------------------------------------------------- #
LN2_HI = 0.6931471803691238      # high part of ln 2 (fdlibm split)
LN2_LO = 1.9082149292705877e-10  # ln 2 - LN2_HI
LN2 = 0.6931471805599453
LN10 = 2.302585092994046
SQRT2 = 1.4142135623730951
SQRT1_2 = 0.7071067811865476


@jit
def dlog(x):
    """Natural log for finite x > 0 (NaN otherwise). x = m 2^e with m in [sqrt(1/2), sqrt(2)),
    log m = 2 atanh(s), s = (m - 1)/(m + 1), series to s^23."""
    if not (x > 0.0) or x == math.inf:
        return math.nan
    m = x
    e = 0
    while m >= SQRT2:
        m = m * 0.5
        e += 1
    while m < SQRT1_2:
        m = m * 2.0
        e -= 1
    s = (m - 1.0) / (m + 1.0)
    s2 = s * s
    t = 1.0 / 23.0
    k = 21
    while k >= 1:
        t = 1.0 / k + s2 * t
        k -= 2
    return e * LN2_HI + (e * LN2_LO + 2.0 * s * t)


@jit
def dexp(y):
    """e^y. Reduction y = k ln2 + r (|r| <= ln2/2), Taylor series to r^20, exact scaling by 2^k."""
    if y != y:
        return math.nan
    if y > 709.782712893384:
        return math.inf
    if y < -745.2:
        return 0.0
    k = math.floor(y / LN2 + 0.5)
    r = (y - k * LN2_HI) - k * LN2_LO
    t = 1.0
    n = 20
    while n >= 1:
        t = 1.0 + r * t / n
        n -= 1
    while k > 0:
        t = t * 2.0
        k -= 1
    while k < 0:
        t = t * 0.5
        k += 1
    return t


@jit
def dpow(x, p):
    """x^p for x > 0 (x = 0 with p > 0 gives 0)."""
    if x == 0.0 and p > 0.0:
        return 0.0
    return dexp(p * dlog(x))


@jit
def dlog10(x):
    return dlog(x) / LN10


@jit
def dpow10(v):
    return dexp(v * LN10)
