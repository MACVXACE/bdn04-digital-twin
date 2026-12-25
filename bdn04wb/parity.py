"""Generate spec/parity.json: the cross-language parity corpus consumed by web/test/parity.test.ts.

Tiers (see the Doc / README):
  bit-exact   everything: prng, detmath (incl. dlog/dexp/dpow), tissue, MNA channel, filters, sources,
              adaptive kernels, metrics including dB values, and the whole link end to end.
  History: with the platform pow/log10 the channel drifted up to 5.3e-10 relative (1-ULP pow differences
  amplified ~2e6x by the low-frequency MNA matrix); replacing them with dpow/dlog10 removed the drift.
Usage: python -m bdn04wb.parity
"""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np

from . import adaptive
from .detmath import dexp, dlog, dsin
from .link import CHAINS, PRESETS_PATH, load_presets, simulate
from .mna import MAITY2019, ChannelConfig, config_from_dict, eqs_channel_point, log_freqs
from .prng import gauss_fill, stream_seed, uniform_fill
from .signals import fir

OUT = os.path.join(os.path.dirname(PRESETS_PATH), "parity.json")


def sha(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<f8").tobytes()).hexdigest()


def kernel_inputs(seed: int, n: int = 3000):
    u = gauss_fill(stream_seed(seed, 10), n)
    d = fir(np.array([0.7, -0.3, 0.1]), u) + 0.1 * gauss_fill(stream_seed(seed, 11), n)
    return u, d


def build() -> dict:
    P = load_presets()
    out = {"version": 1, "generator": "python -m bdn04wb.parity"}
    out["prng"] = {"uniform_12345_20": list(uniform_fill(12345, 20)), "gauss_99_5000_sha": sha(gauss_fill(99, 5000))}
    xs = [(-50.0 + i * 1.7371) for i in range(60)] + [1e4 + 0.123, -3e5 + 0.5]
    out["dsin"] = {"x": xs, "y": [dsin(x) for x in xs]}
    lx = [10.0 ** (-300 + i * 7.31) for i in range(83)] + [1e-320, 0.7071067811865476, 1.4142135623730951, 2.718281828459045]
    out["dlog"] = {"x": lx, "y": [dlog(x) for x in lx]}
    ex = [-745.0 + i * 17.4 for i in range(83)] + [0.0, 1e-12, -0.34657359027997264, 0.34657359027997264]
    out["dexp"] = {"x": ex, "y": [dexp(x) for x in ex]}
    ker = []
    for seed in (1, 2, 3):
        u, d = kernel_inputs(seed)
        r1 = adaptive.nlms(u, d, 6, 0.3, 1e-6)
        r2 = adaptive.rls(u, d, 6, 0.999, 1e-2)
        r3 = adaptive.dcd_rls(u, d, 6, 0.999, 1e-2, 1.0, 16, 4)
        ker.append({"seed": seed, "in_u_sha": sha(u), "in_d_sha": sha(d),
                    "nlms": {"e_sha": sha(r1["e"]), "w": list(r1["w"])},
                    "rls": {"e_sha": sha(r2["e"]), "w": list(r2["w"]), "resets": r2["resets"]},
                    "dcd": {"e_sha": sha(r3["e"]), "w": list(r3["w"]), "updates_per_sample": r3["updates_per_sample"]}})
    out["kernels"] = ker
    freqs = log_freqs(1e3, 1e7, 41)
    cfgs = {"default": {}, "maity2019": MAITY2019, "r50": {"r_load": 50.0}, "cret02": {"c_ret_tx": 2e-13, "c_ret_rx": 2e-13},
            "dry_ankle": {"electrode": "dry_metal", "path": "wrist_to_ankle", "distance": 1.5}}
    out["channel"] = {"freqs": freqs, "configs": {}}
    for name, d in cfgs.items():
        cfg = config_from_dict(d)
        rows = [eqs_channel_point(f, cfg) for f in freqs]
        out["channel"]["configs"][name] = {"overrides": d, "h_re": [r["h_re"] for r in rows], "h_im": [r["h_im"] for r in rows],
                                           "mag_db": [r["mag_db"] for r in rows]}
    links = []
    for pid in [p["id"] for p in P["presets"]]:
        r = simulate(P, pid, 3, duration_s=0.004)
        tr = r["traces"]
        links.append({
            "preset": pid, "seed": 3, "duration_s": 0.004, "gain": r["gain"], "sir_in_db": r["sir_in_db"],
            "clipped_primary": r["clipped_primary"], "clipped_reference": r["clipped_reference"], "bpf_delay": r["bpf_delay"],
            "chains": r["chains"],
            "sha": {"primary": sha(tr["primary"]), "reference": sha(tr["reference"]), "clean": sha(tr["clean"]),
                    "ideal": sha(tr["ideal"]),
                    **{f"out_{k}": sha(tr["out"][k]) for k in CHAINS},
                    **{f"stats_{k}": sha(tr["stats"][k]) for k in CHAINS},
                    **{f"curve_{k}": sha(tr["curves"][k]) for k in CHAINS}},
        })
    out["links"] = links
    return out


def main() -> None:
    data = build()
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(data, fh, indent=1, allow_nan=False)
        fh.write("\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
