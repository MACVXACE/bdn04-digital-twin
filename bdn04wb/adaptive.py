"""Adaptive noise cancellers (Widrow topology), mirrored in web/src/engine/adaptive.ts.

    d(n) primary = data + coupled interference + noise
    u(n) reference = interference (+ small data leak + sensor noise)
    e(n) = d(n) - w(n-1)^T x(n)      a priori error = canceller output

NLMS     w += mu e x / (eps + x^T x)
RLS      exponentially weighted, P form. Guards added in this rewrite: P is
         symmetrised every step and reset to I/delta (counted) when trace(P)
         exceeds trace_cap * N / delta, is non-finite, or the gain denominator
         is not positive. The pre-0.2 kernel (tag v0.1.0-legacy) went to NaN after 200k silent samples.
DCD-RLS  leading-element dichotomous coordinate descent (Zakharov, White & Liu,
         IEEE Trans. Signal Process. 56(7):3150-3161, 2008), as in the pre-0.2
         kernel, plus ridge loading (1 - lam) * delta on R[0,0] each sample so the
         diagonal of R settles at >= delta instead of decaying to zero.

Every public function validates its inputs (finite, equal lengths, parameter
ranges) and returns empty outputs for empty inputs. Loop order is fixed and
identical to the TS port, so results are bit-identical for identical inputs.
"""
from __future__ import annotations

import math

import numpy as np

from ._jit import jit


def _check_signals(u, d):
    u = np.ascontiguousarray(u, dtype=np.float64)
    d = np.ascontiguousarray(d, dtype=np.float64)
    if u.ndim != 1 or d.ndim != 1:
        raise ValueError("u and d must be 1-D")
    if u.size != d.size:
        raise ValueError(f"length mismatch: u has {u.size} samples, d has {d.size}")
    if not (np.isfinite(u).all() and np.isfinite(d).all()):
        raise ValueError("u and d must be finite (NaN/Inf rejected)")
    return u, d


def _check_int(name, v, lo, hi):
    if isinstance(v, bool) or not isinstance(v, (int, np.integer)) or not (lo <= int(v) <= hi):
        raise ValueError(f"{name} must be an int in [{lo}, {hi}], got {v!r}")
    return int(v)


def _check_float(name, v, lo, hi, lo_open=False, hi_open=False):
    v = float(v)
    ok = math.isfinite(v)
    ok = ok and (v > lo if lo_open else v >= lo) and (v < hi if hi_open else v <= hi)
    if not ok:
        lb = "(" if lo_open else "["
        rb = ")" if hi_open else "]"
        raise ValueError(f"{name} must be in {lb}{lo}, {hi}{rb}, got {v}")
    return v


# --------------------------------------------------------------------------- #
@jit
def _nlms_kernel(u, d, N, mu, eps):
    T = d.shape[0]
    w = np.zeros(N)
    x = np.zeros(N)
    e = np.empty(T)
    for n in range(T):
        for i in range(N - 1, 0, -1):
            x[i] = x[i - 1]
        x[0] = u[n]
        y = 0.0
        for i in range(N):
            y += w[i] * x[i]
        en = d[n] - y
        e[n] = en
        nrm = eps
        for i in range(N):
            nrm += x[i] * x[i]
        g = mu * en / nrm
        for i in range(N):
            w[i] += g * x[i]
    return e, w


def nlms(u, d, n_taps=8, mu=0.1, eps=1e-6):
    u, d = _check_signals(u, d)
    N = _check_int("n_taps", n_taps, 1, 256)
    mu = _check_float("mu", mu, 0.0, 2.0, lo_open=True, hi_open=True)
    eps = _check_float("eps", eps, 0.0, 1e300, lo_open=True)
    e, w = _nlms_kernel(u, d, N, mu, eps)
    return {"e": e, "w": w}


# --------------------------------------------------------------------------- #
@jit
def _rls_kernel(u, d, N, lam, delta, trace_cap):
    T = d.shape[0]
    w = np.zeros(N)
    x = np.zeros(N)
    P = np.zeros((N, N))
    for i in range(N):
        P[i, i] = 1.0 / delta
    Px = np.zeros(N)
    k = np.zeros(N)
    e = np.empty(T)
    resets = 0
    tmax = trace_cap * N / delta
    for n in range(T):
        for i in range(N - 1, 0, -1):
            x[i] = x[i - 1]
        x[0] = u[n]
        y = 0.0
        for i in range(N):
            y += w[i] * x[i]
        en = d[n] - y
        e[n] = en
        for i in range(N):
            s = 0.0
            for j in range(N):
                s += P[i, j] * x[j]
            Px[i] = s
        den = lam
        for i in range(N):
            den += x[i] * Px[i]
        if not (den > 0.0) or not (den < 1e300):
            for i in range(N):
                for j in range(N):
                    P[i, j] = 0.0
                P[i, i] = 1.0 / delta
            resets += 1
            continue
        for i in range(N):
            k[i] = Px[i] / den
        for i in range(N):
            w[i] += k[i] * en
        for i in range(N):
            for j in range(N):
                P[i, j] = (P[i, j] - k[i] * Px[j]) / lam
        tr = 0.0
        for i in range(N):
            for j in range(i + 1, N):
                s = 0.5 * (P[i, j] + P[j, i])
                P[i, j] = s
                P[j, i] = s
            tr += P[i, i]
        if not (tr <= tmax) or not (tr > 0.0):
            for i in range(N):
                for j in range(N):
                    P[i, j] = 0.0
                P[i, i] = 1.0 / delta
            resets += 1
    return e, w, resets


def rls(u, d, n_taps=8, lam=0.9995, delta=1e-2, trace_cap=1e6):
    u, d = _check_signals(u, d)
    N = _check_int("n_taps", n_taps, 1, 256)
    lam = _check_float("lam", lam, 0.0, 1.0, lo_open=True)
    delta = _check_float("delta", delta, 0.0, 1e300, lo_open=True)
    trace_cap = _check_float("trace_cap", trace_cap, 1.0, 1e300)
    e, w, resets = _rls_kernel(u, d, N, lam, delta, trace_cap)
    return {"e": e, "w": w, "resets": int(resets)}


# --------------------------------------------------------------------------- #
@jit
def _dcd_kernel(u, d, N, lam, delta, H, Mb, Nu):
    T = d.shape[0]
    w = np.zeros(N)
    r = np.zeros(N)
    x = np.zeros(N)
    R = np.zeros((N, N))
    for i in range(N):
        R[i, i] = delta
    e = np.empty(T)
    upd_total = 0
    load = (1.0 - lam) * delta
    for n in range(T):
        for i in range(N - 1, 0, -1):
            x[i] = x[i - 1]
        x[0] = u[n]
        for i in range(N - 1, 0, -1):
            for j in range(N - 1, 0, -1):
                R[i, j] = R[i - 1, j - 1]
        for j in range(N):
            v = lam * R[0, j] + x[0] * x[j]
            if j == 0:
                v = v + load
            R[0, j] = v
            R[j, 0] = v
        y = 0.0
        for i in range(N):
            y += w[i] * x[i]
        en = d[n] - y
        e[n] = en
        for i in range(N):
            r[i] = lam * r[i] + en * x[i]
        alpha = H * 0.5
        m = 1
        kk = 0
        stop = False
        while kk < Nu and not stop:
            p = 0
            rmax = abs(r[0])
            for i in range(1, N):
                ai = abs(r[i])
                if ai > rmax:
                    rmax = ai
                    p = i
            while rmax <= 0.5 * alpha * R[p, p]:
                m += 1
                alpha *= 0.5
                if m > Mb:
                    stop = True
                    break
            if stop:
                break
            s = alpha if r[p] > 0.0 else -alpha
            w[p] += s
            for i in range(N):
                r[i] -= s * R[i, p]
            kk += 1
        upd_total += kk
    rmin = R[0, 0]
    for i in range(1, N):
        if R[i, i] < rmin:
            rmin = R[i, i]
    return e, w, upd_total, rmin


def dcd_rls(u, d, n_taps=8, lam=0.9995, delta=1e-2, H=1.0, Mb=16, Nu=4):
    u, d = _check_signals(u, d)
    N = _check_int("n_taps", n_taps, 1, 256)
    lam = _check_float("lam", lam, 0.0, 1.0, lo_open=True)
    delta = _check_float("delta", delta, 0.0, 1e300, lo_open=True)
    H = _check_float("H", H, 0.0, 1e300, lo_open=True)
    Mb = _check_int("Mb", Mb, 1, 52)
    Nu = _check_int("Nu", Nu, 1, 256)
    e, w, upd, rmin = _dcd_kernel(u, d, N, lam, delta, H, Mb, Nu)
    T = d.size
    return {"e": e, "w": w, "updates_per_sample": (upd / T) if T else 0.0, "min_diag_R": float(rmin)}
