"""Link-level properties: round trip, leak self-cancellation, determinism, numba == fallback."""
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest

from bdn04wb.link import CHAINS, load_presets, simulate
from bdn04wb.prng import bits_fill, stream_seed
from bdn04wb.signals import bpsk, carrier_table
from bdn04wb.metrics import decision_stats

pytestmark = pytest.mark.filterwarnings("error")
P = load_presets()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_noiseless_bpsk_round_trip():
    bits = bits_fill(stream_seed(3, 1), 500)
    s = bpsk(bits, 80, 8, 1.0)
    st = decision_stats(s, carrier_table(8), 80, 500, 0)
    assert np.array_equal((st > 0).astype(np.int64), bits)


def test_clean_preset_matched_filter_error_free():
    r = simulate(P, "clean", 0, keep_traces=False)
    assert r["chains"]["mf"]["errors"] == 0
    assert r["chains"]["mf"]["ber_upper95"] == pytest.approx(3 / r["n_bits_eval"])


def test_determinism_same_seed():
    a = simulate(P, "emg", 11, duration_s=0.004)
    b = simulate(P, "emg", 11, duration_s=0.004)
    for k in CHAINS:
        assert np.array_equal(a["traces"]["out"][k], b["traces"]["out"][k])


def test_leak_to_one_self_cancels_data():
    """A8: if the reference sees the data as strongly as the primary, the canceller removes the data."""
    ref = dict(next(p for p in P["presets"] if p["id"] == "emg")["reference"])
    ref["data_leak"] = 1.0
    r = simulate(P, "emg", 0, overrides={"reference": ref}, duration_s=0.01, keep_traces=False)
    base = simulate(P, "emg", 0, duration_s=0.01, keep_traces=False)
    for k in ("nlms", "rls", "dcd"):
        assert r["chains"][k]["snr_db"] < base["chains"][k]["snr_db"] - 10.0
    assert r["chains"]["mf"]["errors"] == base["chains"]["mf"]["errors"]


def test_seed_validation():
    with pytest.raises(ValueError):
        simulate(P, "clean", -1)
    with pytest.raises(ValueError):
        simulate(P, "clean", 0, duration_s=0.0)
    with pytest.raises(ValueError):
        simulate(P, "clean", 0, gain=float("nan"))


def test_numba_and_fallback_bit_identical(tmp_path):
    """Same short scenarios through the numba kernels and the pure-Python fallback."""
    script = tmp_path / "dump.py"
    script.write_text(
        "import sys, pickle\n"
        f"sys.path.insert(0, {ROOT!r})\n"
        "from bdn04wb.link import simulate, load_presets\n"
        "from bdn04wb._jit import HAVE_NUMBA\n"
        "P = load_presets()\n"
        "out = {p: simulate(P, p, 5, duration_s=0.002) for p in ('clean','emg','motion_mains','low_snr')}\n"
        "with open(sys.argv[1], 'wb') as fh:\n    pickle.dump((HAVE_NUMBA, out), fh)\n")
    res = []
    for env_val in ("0", "1"):
        out = tmp_path / f"o{env_val}.pkl"
        env = dict(os.environ, BDN04WB_NO_NUMBA=env_val)
        subprocess.run([sys.executable, "-I", str(script), str(out)], check=True, env=env)
        with open(out, "rb") as fh:
            res.append(pickle.load(fh))
    try:
        import numba  # noqa: F401
        assert res[0][0] is True
    except ImportError:
        pass
    assert res[1][0] is False
    for pid in res[0][1]:
        A, B = res[0][1][pid], res[1][1][pid]
        assert A["chains"] == B["chains"]
        for k in CHAINS:
            assert A["traces"]["out"][k].tobytes() == B["traces"]["out"][k].tobytes()
