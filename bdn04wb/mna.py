"""EQS-HBC channel by Modified Nodal Analysis (MNA), mirrored in web/src/engine/mna.ts.

Circuit (same topology as the pre-0.2 bdn04/tissue.py (tag v0.1.0-legacy), now validated and solved by
a deterministic complex Gaussian elimination so TypeScript can reproduce it):

  TX source (ideal V between TX_OUT and TX_GND) -- R_source -- electrode Z -- body node 0
  body: distributed ladder of tissue segments (concentric Cole-Cole layers, longitudinal
        admittance), each node with a capacitance to earth (C_body apportioned by area,
        the remainder lumped at the first torso node)
  RX:   body node k -- electrode Z -- RX_PAD -- (R_load || C_load) -- RX_GND
  returns: TX_GND and RX_GND to earth through C_ret,tx and C_ret,rx
  H = (V_RX_PAD - V_RX_GND) / V_TX

Quasistatic validity: f <= 10 MHz is enforced (the pre-0.2 code allowed 30 MHz while
its docstring said 10 MHz).

Solver: partial pivoting by the L1 magnitude |re| + |im| (exact arithmetic, so pivot
choice cannot differ between languages), first maximum wins, Smith division.
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, replace
import math

import numpy as np

from ._jit import jit
from .detmath import HALF_PI, dcos, dlog10, dpow, dpow10, dsin, fround
from .tissue import TISSUES, admittivity, cdiv

TWO_PI = 6.283185307179586
F_MAX = 10e6
LEAK = 1e-15   # S, keeps floating nodes well-conditioned at low f (as in the pre-0.2 model)


# --------------------------------------------------------------------------- #
# Geometry (unchanged from the pre-0.2 bdn04/tissue.py; anatomical sizes are model assumptions)
# --------------------------------------------------------------------------- #
SKIN = 1.5e-3
REGIONS = {
    "forearm":   (0.035, (("skin_wet", SKIN), ("fat", 4e-3), ("muscle", 0.019), ("bone", 0.0))),
    "upper_arm": (0.045, (("skin_wet", SKIN), ("fat", 6e-3), ("muscle", 0.0255), ("bone", 0.0))),
    "torso":     (0.150, (("skin_wet", SKIN), ("fat", 15e-3), ("muscle", 0.1035), ("bone", 0.0))),
    "neck":      (0.055, (("skin_wet", SKIN), ("fat", 5e-3), ("muscle", 0.0335), ("bone", 0.0))),
    "head":      (0.090, (("skin_wet", SKIN), ("fat", 3e-3), ("bone", 6e-3), ("grey_matter", 0.0))),
    "thigh":     (0.080, (("skin_wet", SKIN), ("fat", 12e-3), ("muscle", 0.0525), ("bone", 0.0))),
    "shank":     (0.050, (("skin_wet", SKIN), ("fat", 6e-3), ("muscle", 0.0275), ("bone", 0.0))),
}
PATHS = {
    "wrist_to_head":  (("forearm", 0.26), ("upper_arm", 0.30), ("torso", 0.20), ("neck", 0.12), ("head", 0.12)),
    "wrist_to_wrist": (("forearm", 0.26), ("upper_arm", 0.30), ("torso", 0.36), ("upper_arm", 0.30), ("forearm", 0.26)),
    "wrist_to_ankle": (("forearm", 0.26), ("upper_arm", 0.30), ("torso", 0.50), ("thigh", 0.45), ("shank", 0.42)),
}
ELECTRODES = {
    # area m^2, r_ct Ohm, c_dl F, cpe_beta, r_series Ohm, stratum corneum thickness m  [model assumptions]
    "wet_AgAgCl": (1e-4, 2.0e4, 5.0e-8, 0.8, 10.0, 20e-6),
    "dry_metal": (1e-4, 1.0e6, 1.0e-9, 0.85, 20.0, 40e-6),
}


def path_length(path: str) -> float:
    s = 0.0
    for _, L in PATHS[path]:
        s += L
    return s


def layer_areas(region: str):
    radius, layers = REGIONS[region]
    out = []
    r_out = radius
    for i, (tissue, t) in enumerate(layers):
        r_in = 0.0 if i == len(layers) - 1 else max(r_out - t, 0.0)
        out.append((tissue, math.pi * (r_out * r_out - r_in * r_in)))
        r_out = r_in
    return out


def region_admittance_per_length(region: str, f: float):
    """Y' = sum_i gamma_i A_i  [S*m], layers in parallel (longitudinal current)."""
    yr = 0.0
    yi = 0.0
    for tissue, A in layer_areas(region):
        gr, gi = admittivity(TISSUES[tissue], f)
        yr += gr * A
        yi += gi * A
    return yr, yi


def electrode_impedance(name: str, f: float):
    area, r_ct, c_dl, beta, r_series, sc_t = ELECTRODES[name]
    w = TWO_PI * f
    x = w * r_ct * c_dl
    m = dpow(x, beta)
    pr, pi_ = m * dcos(beta * HALF_PI), m * dsin(beta * HALF_PI)
    zdr, zdi = cdiv(r_ct, 0.0, 1.0 + pr, pi_)
    gr, gi = admittivity(TISSUES["skin_dry"], f)
    zsr, zsi = cdiv(sc_t, 0.0, gr * area, gi * area)
    return r_series + zdr + zsr, zdi + zsi


@dataclass(frozen=True)
class ChannelConfig:
    path: str = "wrist_to_head"
    distance: float = 0.9          # m along the path from TX
    electrode: str = "wet_AgAgCl"
    n_seg: int = 48
    c_body_total: float = 150e-12  # whole-body capacitance to earth
    body_surface: float = 1.8      # m^2, apportions C_body along the path
    c_ret_tx: float = 0.5e-12
    c_ret_rx: float = 0.5e-12
    c_gnd_body: float = 0.0        # parasitic ground-plate-to-body coupling
    r_source: float = 50.0
    r_load: float = 10e6
    c_load: float = 5e-12


# Parameter set reported side by side with the defaults (Maity et al., arXiv:1805.05200,
# Table I / Sec. III: C_ret 1.5 pF, wearable C_L 1 pF, R_L 10 MOhm, measured C_body ~150 pF).
MAITY2019 = dict(c_ret_tx=1.5e-12, c_ret_rx=1.5e-12, c_load=1e-12, r_load=10e6, c_body_total=150e-12)


def validate_config(cfg: ChannelConfig) -> None:
    if cfg.path not in PATHS:
        raise ValueError(f"unknown path {cfg.path!r}")
    if cfg.electrode not in ELECTRODES:
        raise ValueError(f"unknown electrode {cfg.electrode!r}")
    if not isinstance(cfg.n_seg, int) or cfg.n_seg < 2 or cfg.n_seg > 400:
        raise ValueError("n_seg must be an int in [2, 400]")
    L = path_length(cfg.path)
    if not (0.0 < cfg.distance <= L):
        raise ValueError(f"distance must be in (0, {L}] m for path {cfg.path}, got {cfg.distance}")
    for name in ("c_body_total", "body_surface", "c_ret_tx", "c_ret_rx", "r_source", "r_load"):
        v = getattr(cfg, name)
        if not (v > 0.0) or not math.isfinite(v):
            raise ValueError(f"{name} must be finite and > 0, got {v}")
    for name in ("c_gnd_body", "c_load"):
        v = getattr(cfg, name)
        if not (v >= 0.0) or not math.isfinite(v):
            raise ValueError(f"{name} must be finite and >= 0, got {v}")


def validate_freq(f: float) -> None:
    if not (f > 0.0) or not math.isfinite(f) or f > F_MAX:
        raise ValueError(f"frequency must be in (0, {F_MAX:g}] Hz (quasistatic range), got {f}")


def discretize(path: str, n_seg: int):
    L = path_length(path)
    dl = L / n_seg
    bounds = []
    acc = 0.0
    for _, Lr in PATHS[path]:
        acc += Lr
        bounds.append(acc)
    regions = []
    for s in range(n_seg):
        mid = (s + 0.5) * dl
        idx = len(bounds) - 1
        for i in range(len(bounds)):
            if mid < bounds[i]:
                idx = i
                break
        regions.append(PATHS[path][idx][0])
    return regions, dl


# --------------------------------------------------------------------------- #
# Deterministic complex solver
# --------------------------------------------------------------------------- #
@jit
def _cdiv(ar, ai, br, bi):
    if abs(br) >= abs(bi):
        r = bi / br
        den = br + bi * r
        return (ar + ai * r) / den, (ai - ar * r) / den
    r = br / bi
    den = br * r + bi
    return (ar * r + ai) / den, (ai * r - ar) / den


@jit
def solve_complex(Ar_in, Ai_in, br_in, bi_in):
    """Solve A x = b (complex, split re/im). Partial pivoting by |re|+|im|, first max wins."""
    n = br_in.shape[0]
    Ar = Ar_in.copy()
    Ai = Ai_in.copy()
    br = br_in.copy()
    bi = bi_in.copy()
    for k in range(n):
        p = k
        best = abs(Ar[k, k]) + abs(Ai[k, k])
        for i in range(k + 1, n):
            v = abs(Ar[i, k]) + abs(Ai[i, k])
            if v > best:
                best = v
                p = i
        if not (best > 0.0):
            raise ValueError("singular MNA matrix")
        if p != k:
            for j in range(n):
                t = Ar[k, j]; Ar[k, j] = Ar[p, j]; Ar[p, j] = t
                t = Ai[k, j]; Ai[k, j] = Ai[p, j]; Ai[p, j] = t
            t = br[k]; br[k] = br[p]; br[p] = t
            t = bi[k]; bi[k] = bi[p]; bi[p] = t
        for i in range(k + 1, n):
            if Ar[i, k] == 0.0 and Ai[i, k] == 0.0:
                continue
            fr, fi = _cdiv(Ar[i, k], Ai[i, k], Ar[k, k], Ai[k, k])
            for j in range(k + 1, n):
                tr = fr * Ar[k, j] - fi * Ai[k, j]
                ti = fr * Ai[k, j] + fi * Ar[k, j]
                Ar[i, j] = Ar[i, j] - tr
                Ai[i, j] = Ai[i, j] - ti
            tr = fr * br[k] - fi * bi[k]
            ti = fr * bi[k] + fi * br[k]
            br[i] = br[i] - tr
            bi[i] = bi[i] - ti
            Ar[i, k] = 0.0
            Ai[i, k] = 0.0
    xr = np.zeros(n)
    xi = np.zeros(n)
    for i in range(n - 1, -1, -1):
        sr = br[i]
        si = bi[i]
        for j in range(i + 1, n):
            sr = sr - (Ar[i, j] * xr[j] - Ai[i, j] * xi[j])
            si = si - (Ar[i, j] * xi[j] + Ai[i, j] * xr[j])
        xr[i], xi[i] = _cdiv(sr, si, Ar[i, i], Ai[i, i])
    return xr, xi


class _System:
    """MNA matrix with a single ideal voltage source (extra row/column at the end)."""

    def __init__(self, n_nodes: int):
        self.n_nodes = n_nodes
        self.N = n_nodes + 1
        self.Ar = np.zeros((self.N, self.N))
        self.Ai = np.zeros((self.N, self.N))

    def stamp(self, a, b, yr, yi):
        """Admittance yr + j yi between node a and b (None = earth)."""
        Ar, Ai = self.Ar, self.Ai
        if a is not None:
            Ar[a, a] += yr; Ai[a, a] += yi
        if b is not None:
            Ar[b, b] += yr; Ai[b, b] += yi
        if a is not None and b is not None:
            Ar[a, b] -= yr; Ai[a, b] -= yi
            Ar[b, a] -= yr; Ai[b, a] -= yi

    def source(self, pos, neg, volts=1.0):
        k = self.n_nodes
        br = np.zeros(self.N)
        bi = np.zeros(self.N)
        if pos is not None:
            self.Ar[pos, k] += 1.0; self.Ar[k, pos] += 1.0
        if neg is not None:
            self.Ar[neg, k] -= 1.0; self.Ar[k, neg] -= 1.0
        br[k] = volts
        return br, bi

    def solve(self, br, bi):
        return solve_complex(self.Ar, self.Ai, br, bi)


def solve_netlist(n_nodes, branches, src, f):
    """Small generic solver used by the spec tests.

    branches: list of (a, b, kind, value) with kind 'R' (Ohm) or 'C' (F); node None = earth.
    src: (pos, neg, volts). Returns (v_re, v_im) for the n_nodes nodes.
    """
    validate_freq(f)
    w = TWO_PI * f
    sys = _System(n_nodes)
    for a, b, kind, val in branches:
        if kind == "R":
            sys.stamp(a, b, 1.0 / val, 0.0)
        elif kind == "C":
            sys.stamp(a, b, 0.0, w * val)
        else:
            raise ValueError(kind)
    br, bi = sys.source(*src)
    xr, xi = sys.solve(br, bi)
    return xr[:n_nodes], xi[:n_nodes]


def eqs_channel_point(f: float, cfg: ChannelConfig) -> dict:
    """H(f) = V_rx / V_tx for one frequency, plus diagnostics."""
    validate_freq(f)
    validate_config(cfg)
    w = TWO_PI * f
    regions, dl = discretize(cfg.path, cfg.n_seg)
    nb = cfg.n_seg + 1
    TX_OUT, TX_GND, TX_PAD, RX_PAD, RX_GND = 0, 1, 2, 3, 4
    B0 = 5
    n_nodes = B0 + nb
    sys = _System(n_nodes)
    k_rx = int(min(max(fround(cfg.distance / dl), 1), cfg.n_seg))

    yp = {}
    for r in regions:
        if r not in yp:
            yp[r] = region_admittance_per_length(r, f)
    for i, r in enumerate(regions):
        sys.stamp(B0 + i, B0 + i + 1, yp[r][0] / dl, yp[r][1] / dl)

    node_surf = [0.0] * nb
    for i, r in enumerate(regions):
        s = TWO_PI * REGIONS[r][0] * dl
        node_surf[i] += s / 2.0
        node_surf[i + 1] += s / 2.0
    c_node = [cfg.c_body_total * s / cfg.body_surface for s in node_surf]
    tot = 0.0
    for c in c_node:
        tot += c
    resid = cfg.c_body_total - tot
    if resid > 0.0:
        torso = [i for i, r in enumerate(regions) if r == "torso"]
        c_node[torso[0] if torso else nb // 2] += resid
    for i in range(nb):
        sys.stamp(B0 + i, None, 0.0, w * c_node[i])

    zr, zi = electrode_impedance(cfg.electrode, f)
    yer, yei = cdiv(1.0, 0.0, zr, zi)
    sys.stamp(TX_OUT, TX_PAD, 1.0 / cfg.r_source, 0.0)
    sys.stamp(TX_PAD, B0, yer, yei)
    sys.stamp(TX_GND, None, 0.0, w * cfg.c_ret_tx)
    sys.stamp(B0 + k_rx, RX_PAD, yer, yei)
    sys.stamp(RX_PAD, RX_GND, 1.0 / cfg.r_load, w * cfg.c_load)
    sys.stamp(RX_GND, None, 0.0, w * cfg.c_ret_rx)
    if cfg.c_gnd_body > 0.0:
        sys.stamp(TX_GND, B0, 0.0, w * cfg.c_gnd_body)
        sys.stamp(RX_GND, B0 + k_rx, 0.0, w * cfg.c_gnd_body)
    for n in range(n_nodes):
        sys.Ar[n, n] += LEAK

    br, bi = sys.source(TX_OUT, TX_GND, 1.0)
    xr, xi = sys.solve(br, bi)
    hr = xr[RX_PAD] - xr[RX_GND]
    hi = xi[RX_PAD] - xi[RX_GND]
    # body potential relative to TX ground (equipotential diagnostic)
    vb = []
    for i in range(nb):
        vr = xr[B0 + i] - xr[TX_GND]
        vi = xi[B0 + i] - xi[TX_GND]
        vb.append(math.sqrt(vr * vr + vi * vi))
    vmax, vmin = max(vb), min(vb)
    vmean = sum(vb) / nb
    mag = math.sqrt(hr * hr + hi * hi)
    return {
        "f": f, "h_re": float(hr), "h_im": float(hi), "mag": mag,
        "mag_db": 20.0 * dlog10(mag) if mag > 0 else -400.0,
        "rx_node": k_rx,
        "body_spread_pct": 100.0 * (vmax - vmin) / vmean if vmean > 0 else 0.0,
        "n_unknowns": sys.N,
    }


def eqs_channel(freqs, cfg: ChannelConfig) -> dict:
    rows = [eqs_channel_point(float(f), cfg) for f in freqs]
    return {
        "f": [r["f"] for r in rows],
        "mag_db": [r["mag_db"] for r in rows],
        "h_re": [r["h_re"] for r in rows],
        "h_im": [r["h_im"] for r in rows],
        "phase_deg": [math.degrees(math.atan2(r["h_im"], r["h_re"])) for r in rows],
    }


def closed_form_db(cfg: ChannelConfig) -> float:
    """High-Z capacitive-divider limit used by the pre-0.2 code (valid only for high-Z RX)."""
    g = (cfg.c_ret_tx / (cfg.c_body_total + cfg.c_ret_tx)) * cfg.c_ret_rx / (cfg.c_ret_rx + cfg.c_load)
    return 20.0 * dlog10(g)


def log_freqs(f_lo: float, f_hi: float, n: int):
    """n log-spaced points, computed with the same formula in TS."""
    a = dlog10(f_lo)
    b = dlog10(f_hi)
    # endpoints are returned exactly (dpow10(dlog10(1e7)) can land one ULP above 1e7)
    return [f_lo if i == 0 else f_hi if i == n - 1 else dpow10(a + (b - a) * i / (n - 1)) for i in range(n)]


def config_from_dict(d: dict) -> ChannelConfig:
    base = ChannelConfig()
    return replace(base, **d)


def config_to_dict(cfg: ChannelConfig) -> dict:
    return asdict(cfg)
