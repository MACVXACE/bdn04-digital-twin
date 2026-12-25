"""Link metrics, mirrored in web/src/engine/metrics.ts.

decision statistic   stat_k = sum_{j < spb} y[i + D] c[(i + D) mod P],  i = k spb + j  (carrier aligned to the output sample)
BER                  errors / bits evaluated (all bits but the last); when errors == 0
                     the 95 % upper bound 3 / bits (rule of three) is reported too
decision SNR (dB)    on steady-state bits (last 75 %): mu = mean(s_k stat_k),
                     var = mean((s_k stat_k - mu)^2), SNR = 10 log10(mu^2 / var), clamped to [-300, 300]
error curve          r_k = (s_k stat_k - |m_k|)^2 / m_k^2 where m_k is the noise-free matched-filter
                     statistic of the clean received data; trailing 100-bit (2 ms) average
steady state         median of the curve over the last 25 % of bits
time to steady state (last bit whose curve exceeds 3 dB above steady state) + 1, in bit periods
"""
from __future__ import annotations

import math

import numpy as np

from ._jit import jit
from .detmath import dlog10

DB3 = 1.9952623149688795  # 10 ** 0.3, written as a literal so both languages use the same double
SMOOTH_BITS = 100


@jit
def decision_stats(y, car, spb, n_bits, delay):
    n = y.shape[0]
    P = car.shape[0]
    st = np.empty(n_bits)
    for k in range(n_bits):
        s = 0.0
        for j in range(spb):
            i = k * spb + j
            idx = i + delay
            v = y[idx] if idx < n else 0.0
            s += v * car[idx % P]
        st[k] = s
    return st


@jit
def _median_sorted(a):
    m = a.shape[0]
    if m == 0:
        return 0.0
    if m % 2 == 1:
        return a[m // 2]
    return 0.5 * (a[m // 2 - 1] + a[m // 2])


@jit
def _insertion_sort(a):
    b = a.copy()
    for i in range(1, b.shape[0]):
        v = b[i]
        j = i - 1
        while j >= 0 and b[j] > v:
            b[j + 1] = b[j]
            j -= 1
        b[j + 1] = v
    return b


@jit
def error_curve(stats, ideal, bits, W):
    K = stats.shape[0]
    r = np.empty(K)
    for k in range(K):
        sg = 1.0 if bits[k] == 1 else -1.0
        m2 = ideal[k] * ideal[k]
        dv = sg * stats[k] - abs(ideal[k])
        r[k] = (dv * dv) / m2 if m2 > 0.0 else 0.0
    avg = np.empty(K)
    for k in range(K):
        j0 = k - W + 1
        if j0 < 0:
            j0 = 0
        s = 0.0
        for j in range(j0, k + 1):
            s += r[j]
        avg[k] = s / (k + 1 - j0)
    return avg


@jit
def settle(avg, db3):
    K = avg.shape[0]
    if K == 0:
        return 0.0, 0
    tail = avg[(3 * K) // 4:]
    ss = _median_sorted(_insertion_sort(tail))
    thr = ss * db3
    last = -1
    for k in range(K):
        if avg[k] > thr:
            last = k
    return ss, last + 1


@jit
def _snr_terms(stats, bits, k0):
    K = stats.shape[0]
    cnt = K - k0
    if cnt <= 0:
        return 0.0, 0.0
    mu = 0.0
    for k in range(k0, K):
        sg = 1.0 if bits[k] == 1 else -1.0
        mu += sg * stats[k]
    mu = mu / cnt
    var = 0.0
    for k in range(k0, K):
        sg = 1.0 if bits[k] == 1 else -1.0
        dv = sg * stats[k] - mu
        var += dv * dv
    var = var / cnt
    return mu, var


@jit
def count_errors(stats, bits):
    e = 0
    for k in range(stats.shape[0]):
        dec = 1 if stats[k] > 0.0 else 0
        if dec != bits[k]:
            e += 1
    return e


def snr_db(mu, var):
    num = mu * mu if mu > 0.0 else 0.0
    if num <= 0.0:
        return -300.0
    if var <= 0.0:
        return 300.0
    v = 10.0 * dlog10(num / var)
    return max(-300.0, min(300.0, v))


def chain_metrics(stats, ideal, bits_eval, rb):
    K = stats.size
    errors = int(count_errors(stats, bits_eval))
    k0 = K // 4
    mu, var = _snr_terms(stats, bits_eval, k0)
    avg = error_curve(stats, ideal, bits_eval, SMOOTH_BITS)
    ss, n_settle = settle(avg, DB3)
    return {
        "errors": errors,
        "bits": int(K),
        "ber": errors / K if K else 0.0,
        "ber_upper95": (3.0 / K if errors == 0 else None) if K else None,
        "snr_db": snr_db(mu, var),
        "settle_bits": int(n_settle),
        "settle_ms": n_settle / rb * 1e3,
        "steady_error_db": 10.0 * dlog10(ss) if ss > 0 else -300.0,
    }, avg
