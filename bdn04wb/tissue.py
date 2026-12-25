"""Gabriel 4-pole Cole-Cole tissue dielectrics, mirrored in web/src/engine/tissue.ts.

    eps*(w) = eps_inf + sum_n d_eps_n / (1 + (j w tau_n)^(1 - alpha_n)) + sigma_i / (j w eps0)
    gamma(w) = j w eps0 eps*(w)                              [admittivity, S/m]

Parameters: Gabriel, Lau & Gabriel (1996), Phys. Med. Biol. 41:2271-2293,
Part III parameter table. Checked row by row on 2026-12-25 against the copy of
that table published by IFAC/WEBNIR (webnir.eu, "Gabriel" page).

(j x)^p is evaluated in closed form, x^p * (cos(p pi/2) + j sin(p pi/2)) for x > 0,
with deterministic dcos/dsin and x^p from the deterministic dpow, so the channel model is
bit-identical across Python and TypeScript (libm pow was the one source of drift).
"""
from __future__ import annotations

from dataclasses import dataclass

from .detmath import HALF_PI, dcos, dpow, dsin

EPS0 = 8.8541878128e-12
TWO_PI = 6.283185307179586


@dataclass(frozen=True)
class ColeCole:
    name: str
    eps_inf: float
    sigma_i: float
    d_eps: tuple
    tau: tuple
    alpha: tuple


def cdiv(ar, ai, br, bi):
    """Smith's complex division (a / b). Mirrored in TS."""
    if abs(br) >= abs(bi):
        r = bi / br
        den = br + bi * r
        return (ar + ai * r) / den, (ai - ar * r) / den
    r = br / bi
    den = br * r + bi
    return (ar * r + ai) / den, (ai * r - ar) / den


def jpow(x, p):
    """(j x)^p for x > 0 -> (re, im)."""
    m = dpow(x, p)
    return m * dcos(p * HALF_PI), m * dsin(p * HALF_PI)


def eps_complex(t: ColeCole, f: float):
    """Complex relative permittivity eps' - j eps'' (ionic term included) -> (re, im)."""
    if not (f > 0.0) or f != f or f == float("inf"):
        raise ValueError(f"frequency must be finite and > 0, got {f}")
    w = TWO_PI * f
    re = t.eps_inf
    im = 0.0
    for n in range(4):
        pr, pi_ = jpow(w * t.tau[n], 1.0 - t.alpha[n])
        qr, qi = cdiv(t.d_eps[n], 0.0, 1.0 + pr, pi_)
        re += qr
        im += qi
    im -= t.sigma_i / (w * EPS0)   # sigma/(j w eps0) = -j sigma/(w eps0)
    return re, im


def admittivity(t: ColeCole, f: float):
    """gamma = j w eps0 eps*  -> (sigma_eff, w eps0 eps')  [S/m]."""
    re, im = eps_complex(t, f)
    w = TWO_PI * f
    return -w * EPS0 * im, w * EPS0 * re


def sigma(t: ColeCole, f: float) -> float:
    return admittivity(t, f)[0]


def eps_r(t: ColeCole, f: float) -> float:
    return eps_complex(t, f)[0]


ps, ns, us, ms = 1e-12, 1e-9, 1e-6, 1e-3

# Gabriel 1996 Part III table: (eps_inf, sigma_i, d_eps1..4, tau1..4, alpha1..4)
TISSUES = {
    "muscle": ColeCole("Muscle", 4.0, 0.2, (50.0, 7000.0, 1.2e6, 2.5e7),
                       (7.234 * ps, 353.678 * ns, 318.310 * us, 2.274 * ms), (0.1, 0.1, 0.1, 0.0)),
    "fat": ColeCole("Fat (not infiltrated)", 2.5, 0.01, (3.0, 15.0, 3.3e4, 1.0e7),
                    (7.958 * ps, 15.915 * ns, 159.155 * us, 7.958 * ms), (0.2, 0.1, 0.05, 0.01)),
    "skin_dry": ColeCole("Skin (dry)", 4.0, 0.0002, (32.0, 1100.0, 0.0, 0.0),
                         (7.234 * ps, 32.481 * ns, 159.155 * us, 15.915 * ms), (0.0, 0.2, 0.2, 0.2)),
    "skin_wet": ColeCole("Skin (wet)", 4.0, 0.0004, (39.0, 280.0, 3.0e4, 3.0e4),
                         (7.958 * ps, 79.577 * ns, 1.592 * us, 1.592 * ms), (0.1, 0.0, 0.16, 0.2)),
    "bone": ColeCole("Bone (cortical)", 2.5, 0.02, (10.0, 180.0, 5000.0, 1.0e5),
                     (13.263 * ps, 79.577 * ns, 159.155 * us, 15.915 * ms), (0.2, 0.2, 0.2, 0.0)),
    "blood": ColeCole("Blood", 4.0, 0.7, (56.0, 5200.0, 0.0, 0.0),
                      (8.377 * ps, 132.629 * ns, 159.155 * us, 15.915 * ms), (0.1, 0.1, 0.2, 0.0)),
    "grey_matter": ColeCole("Brain (grey matter)", 4.0, 0.02, (45.0, 400.0, 2.0e5, 4.5e7),
                            (7.958 * ps, 15.915 * ns, 106.103 * us, 5.305 * ms), (0.1, 0.15, 0.22, 0.0)),
}
