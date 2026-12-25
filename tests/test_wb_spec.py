"""Spec-first cases from spec/spec.json (hand-derived expected values)."""
import json
import math
import os

import numpy as np
import pytest

from bdn04wb import adaptive
from bdn04wb.detmath import dcos, dexp, dlog, dlog10, dpow, dsin
from bdn04wb.link import adc
from bdn04wb.metrics import _snr_terms, snr_db
from bdn04wb.mna import ChannelConfig, closed_form_db, config_from_dict, eqs_channel_point, solve_netlist
from bdn04wb.tissue import TISSUES, ColeCole, eps_complex, eps_r, sigma

pytestmark = pytest.mark.filterwarnings("error")

with open(os.path.join(os.path.dirname(__file__), "..", "spec", "spec.json"), encoding="utf-8") as _fh:
    SPEC = json.load(_fh)
CASES = {c["id"]: c for c in SPEC["cases"]}


@pytest.mark.parametrize("cid", sorted(CASES))
def test_spec_case(cid):
    c = CASES[cid]
    fn = c["fn"]
    if fn in ("dsin", "dcos"):
        v = (dsin if fn == "dsin" else dcos)(c["x"])
        assert abs(v - c["expect"]) <= c["abs_tol"], (v, c["expect"])
    elif fn in ("dlog", "dexp", "dlog10"):
        v = {"dlog": dlog, "dexp": dexp, "dlog10": dlog10}[fn](c["x"])
        assert abs(v - c["expect"]) <= c["abs_tol"], (v, c["expect"])
    elif fn == "dpow":
        v = dpow(c["x"], c["p"])
        assert abs(v - c["expect"]) <= c["abs_tol"], (v, c["expect"])
    elif fn == "debye":
        t = ColeCole("debye", c["eps_inf"], 0.0, (c["d_eps"], 0.0, 0.0, 0.0), (c["tau"], 1.0, 1.0, 1.0), (0.0, 0.0, 0.0, 0.0))
        re, im = eps_complex(t, c["f"])
        assert math.isclose(re, c["expect_re"], rel_tol=c["rel_tol"])
        assert math.isclose(im, c["expect_im"], rel_tol=c["rel_tol"])
    elif fn == "tissue":
        t = TISSUES[c["tissue"]]
        assert math.isclose(sigma(t, c["f"]), c["expect_sigma"], rel_tol=c["rel_tol"])
        assert math.isclose(eps_r(t, c["f"]), c["expect_eps_r"], rel_tol=c["rel_tol"])
    elif fn == "netlist":
        br = [(a, b, k, v) for a, b, k, v in c["branches"]]
        vr, vi = solve_netlist(c["n_nodes"], br, tuple(c["src"]), c["f"])
        assert abs(vr[c["node"]] - c["expect_re"]) <= c["abs_tol"]
        assert abs(vi[c["node"]] - c["expect_im"]) <= c["abs_tol"]
    elif fn == "eqs_vs_closed_form":
        cfg = config_from_dict(c["channel"])
        r = eqs_channel_point(c["f"], cfg)
        assert abs(r["mag_db"] - closed_form_db(cfg)) <= c["abs_tol_db"]
    elif fn == "nlms":
        r = adaptive.nlms(c["u"], c["d"], c["n_taps"], c["mu"], c["eps"])
        np.testing.assert_allclose(r["e"], c["expect_e"], atol=c["abs_tol"], rtol=0)
        np.testing.assert_allclose(r["w"], c["expect_w"], atol=c["abs_tol"], rtol=0)
    elif fn == "rls":
        r = adaptive.rls(c["u"], c["d"], c["n_taps"], c["lam"], c["delta"])
        np.testing.assert_allclose(r["e"], c["expect_e"], atol=c["abs_tol"], rtol=0)
        np.testing.assert_allclose(r["w"], c["expect_w"], atol=c["abs_tol"], rtol=0)
        assert r["resets"] == c["expect_resets"]
    elif fn == "dcd":
        r = adaptive.dcd_rls(c["u"], c["d"], c["n_taps"], c["lam"], c["delta"], c["H"], c["Mb"], c["Nu"])
        assert list(r["e"]) == c["expect_e"]
        assert list(r["w"]) == c["expect_w"]
        assert r["updates_per_sample"] == c["expect_updates_per_sample"]
    elif fn == "snr":
        st = np.asarray(c["stats"], float)
        bits = np.asarray(c["bits"], np.int64)
        mu, var = _snr_terms(st, bits, st.size // 4)
        assert abs(snr_db(mu, var) - c["expect_db"]) <= c["abs_tol"]
    elif fn == "adc":
        out, clipped = adc(np.asarray(c["x"], float), c["full_scale"], c["bits"])
        assert list(out) == c["expect"]
        assert clipped == c["expect_clipped"]
    else:  # pragma: no cover
        raise AssertionError(f"unknown spec fn {fn}")


def test_mna_matches_numpy_oracle():
    """Deterministic solver vs LAPACK on the full EQS circuit (independent oracle)."""
    from bdn04wb import mna
    cfg = ChannelConfig()
    for f in (1e3, 5e5, 1e7):
        r = eqs_channel_point(f, cfg)
        # rebuild the same matrix and solve with numpy
        captured = {}
        orig = mna._System.solve

        def spy(self, br, bi):
            captured["A"] = self.Ar + 1j * self.Ai
            captured["b"] = br + 1j * bi
            return orig(self, br, bi)

        mna._System.solve = spy
        try:
            eqs_channel_point(f, cfg)
        finally:
            mna._System.solve = orig
        x = np.linalg.solve(captured["A"], captured["b"])
        h = x[3] - x[4]
        assert abs(abs(h) - r["mag"]) / abs(h) < 1e-9
        assert abs(math.atan2(h.imag, h.real) - math.atan2(r["h_im"], r["h_re"])) < 1e-9


def test_prng_matches_bigint_reference():
    """mulberry32 vs an independent arbitrary-precision implementation of the published algorithm."""
    from bdn04wb.prng import uniform_fill

    def ref(seed, n):
        a = seed
        out = []
        for _ in range(n):
            a = (a + 0x6D2B79F5) % 2**32
            t = ((a ^ (a >> 15)) * (a | 1)) % 2**32
            t = ((t + ((t ^ (t >> 7)) * (t | 61)) % 2**32) % 2**32) ^ t
            out.append(((t ^ (t >> 14)) % 2**32) / 2**32)
        return out

    for seed in (0, 1, 123456789, 2**32 - 1):
        assert list(uniform_fill(seed, 50)) == ref(seed, 50)
