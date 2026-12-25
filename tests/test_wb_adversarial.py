"""Adversarial and stability tests (pre-mortem points 1-3)."""
import numpy as np
import pytest

from bdn04wb import adaptive
from bdn04wb.detmath import dsin_cycles
from bdn04wb.mna import ChannelConfig, eqs_channel_point, path_length

pytestmark = pytest.mark.filterwarnings("error")
RNG = np.random.default_rng(1234)
ALGOS = {
    "nlms": lambda u, d: adaptive.nlms(u, d, 8, 0.5, 1e-6),
    "rls": lambda u, d: adaptive.rls(u, d, 8, 0.995, 1e-2),
    "dcd": lambda u, d: adaptive.dcd_rls(u, d, 8, 0.995, 1e-2, 1.0, 16, 4),
}


@pytest.mark.parametrize("algo", sorted(ALGOS))
@pytest.mark.parametrize("bad", [np.nan, np.inf, -np.inf])
def test_nonfinite_rejected(algo, bad):
    u = RNG.standard_normal(100)
    d = RNG.standard_normal(100)
    u[37] = bad
    with pytest.raises(ValueError, match="finite"):
        ALGOS[algo](u, d)
    u[37] = 0.0
    d[5] = bad
    with pytest.raises(ValueError, match="finite"):
        ALGOS[algo](u, d)


@pytest.mark.parametrize("algo", sorted(ALGOS))
def test_length_mismatch_rejected(algo):
    with pytest.raises(ValueError, match="length mismatch"):
        ALGOS[algo](np.zeros(10), np.zeros(20))


@pytest.mark.parametrize("algo", sorted(ALGOS))
def test_empty_input(algo):
    r = ALGOS[algo](np.zeros(0), np.zeros(0))
    assert r["e"].size == 0


@pytest.mark.parametrize("kw", [dict(lam=0.0), dict(lam=1.5), dict(lam=-0.1), dict(delta=0.0), dict(delta=-1.0),
                                dict(n_taps=0), dict(n_taps=2.5), dict(lam=float("nan"))])
def test_rls_params_rejected(kw):
    with pytest.raises(ValueError):
        adaptive.rls(np.zeros(4), np.zeros(4), **kw)


@pytest.mark.parametrize("kw", [dict(lam=0.0), dict(lam=1.01), dict(delta=0.0), dict(H=0.0), dict(Mb=0), dict(Mb=53),
                                dict(Nu=0), dict(n_taps=True)])
def test_dcd_params_rejected(kw):
    with pytest.raises(ValueError):
        adaptive.dcd_rls(np.zeros(4), np.zeros(4), **kw)


@pytest.mark.parametrize("kw", [dict(mu=0.0), dict(mu=2.0), dict(mu=-0.5), dict(eps=0.0)])
def test_nlms_params_rejected(kw):
    with pytest.raises(ValueError):
        adaptive.nlms(np.zeros(4), np.zeros(4), **kw)


@pytest.mark.parametrize("algo", sorted(ALGOS))
def test_windup_silence_then_burst(algo):
    """2k active samples, 300k silent samples, 2k burst: the pre-0.2 RLS went to NaN here."""
    a = RNG.standard_normal(2000)
    b = RNG.standard_normal(2000)
    u = np.r_[a, np.zeros(300_000), b]
    d = np.r_[0.5 * a, np.zeros(300_000), 0.5 * b]
    r = ALGOS[algo](u, d)
    assert np.isfinite(r["e"]).all() and np.isfinite(r["w"]).all()
    assert np.abs(r["w"]).max() < 10.0
    tail = r["e"][-500:]
    assert np.sqrt(np.mean(tail ** 2)) < 0.05 * np.sqrt(np.mean((0.5 * b[-500:]) ** 2)) * 20  # still cancelling


def test_rls_reset_counter_fires_on_silence():
    u = np.r_[RNG.standard_normal(100), np.zeros(100_000)]
    r = adaptive.rls(u, np.zeros_like(u), 4, 0.99, 1e-2, trace_cap=1e3)
    assert r["resets"] >= 1


def test_dcd_ridge_floor_keeps_diag_positive():
    u = np.r_[RNG.standard_normal(1000), np.zeros(400_000)]
    r = adaptive.dcd_rls(u, np.zeros_like(u), 8, 0.995, 1e-2)
    assert r["min_diag_R"] >= 1e-2 * 0.999


@pytest.mark.parametrize("algo", sorted(ALGOS))
def test_zero_energy_reference(algo):
    d = RNG.standard_normal(5000)
    r = ALGOS[algo](np.zeros(5000), d)
    assert np.array_equal(r["w"], np.zeros(8))
    assert np.array_equal(r["e"], d)


@pytest.mark.parametrize("algo", sorted(ALGOS))
def test_rank_one_reference_50hz_at_4msps(algo):
    """A 50 Hz reference at 4 MS/s: consecutive taps nearly identical, R nearly rank-1."""
    n = 200_000
    u = np.array([dsin_cycles(i * 50.0 / 4e6) for i in range(n)])
    d = 0.9 * u + 1e-3 * RNG.standard_normal(n)
    r = ALGOS[algo](u, d)
    assert np.isfinite(r["e"]).all() and np.abs(r["w"]).max() < 100.0
    assert np.sqrt(np.mean(r["e"][-20000:] ** 2)) < 0.05


@pytest.mark.parametrize("mu", [1e-6, 1.999])
def test_nlms_extreme_steps_stay_finite(mu):
    u = RNG.standard_normal(20_000)
    d = np.convolve(u, [0.5, -0.2])[: u.size]
    r = adaptive.nlms(u, d, 4, mu, 1e-9)
    assert np.isfinite(r["e"]).all()


def test_dcd_weights_on_power_of_two_grid():
    """Every DCD weight is a multiple of H / 2^Mb (the hardware property the algorithm is chosen for)."""
    for seed in range(5):
        rng = np.random.default_rng(seed)
        u = rng.standard_normal(3000)
        d = np.convolve(u, rng.standard_normal(4))[: u.size]
        H, Mb = 2.0, 12
        r = adaptive.dcd_rls(u, d, 6, 0.99, 1e-2, H, Mb, 3)
        q = r["w"] / (H / 2 ** Mb)
        assert np.array_equal(q, np.round(q))


@pytest.mark.parametrize("f", [0.0, -1.0, 1.0e7 + 1, float("nan"), float("inf")])
def test_channel_frequency_rejected(f):
    with pytest.raises(ValueError):
        eqs_channel_point(f, ChannelConfig())


@pytest.mark.parametrize("kw", [dict(distance=0.0), dict(distance=-3.0), dict(distance=6.0), dict(c_body_total=0.0),
                                dict(c_ret_tx=-1e-12), dict(r_load=0.0), dict(c_load=-1e-12), dict(path="nowhere"),
                                dict(n_seg=1), dict(electrode="gold")])
def test_channel_config_rejected(kw):
    with pytest.raises(ValueError):
        eqs_channel_point(5e5, ChannelConfig(**kw))


def test_channel_distance_at_path_end_accepted():
    L = path_length("wrist_to_head")
    r = eqs_channel_point(5e5, ChannelConfig(distance=L))
    assert r["rx_node"] == 48
