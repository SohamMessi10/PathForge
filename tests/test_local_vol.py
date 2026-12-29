"""Local volatility from a VolLens surface. tests/data is VolLens' noise-free synthetic market."""

import json
import math
from pathlib import Path

import numpy as np
import pytest

import mcpricer
from mcpricer import OptionType, PathContract, PathPayoff, price_local_vol
from mcpricer.local_vol import _black, implied_vol, main, price_exotic, reprice
from mcpricer.surface import ArbitrageError, Slice, Surface

DATA = Path(__file__).parent / "data"
FIT, MARKET = DATA / "vollens_fit.json", DATA / "vollens_market.json"


@pytest.fixture(scope="module")
def vollens():
    return Surface.load(FIT, MARKET)


def flat_slice(T, vol, rate=0.03, dividend=0.01, **change):
    terms = dict(T=T, a=vol * vol * T, b=0.0, rho=0.0, m=0.0, sigma=0.1, k_min=-0.5, k_max=0.5)
    terms |= dict(forward=100 * math.exp((rate - dividend) * T), discount=math.exp(-rate * T))
    return Slice(**(terms | change))


# --- the surface


def test_svi_derivatives_match_finite_differences():
    s = flat_slice(1.0, 0.2, a=0.01, b=0.1, rho=-0.6, m=0.05, sigma=0.15)
    h = 1e-4
    for k in (-0.4, 0.0, 0.3):
        w, dw, ddw = s.variance(k)
        up, down = s.variance(k + h)[0], s.variance(k - h)[0]
        assert dw == pytest.approx((up - down) / (2 * h), rel=1e-6)
        assert ddw == pytest.approx((up - 2 * w + down) / h**2, rel=1e-5)


def test_surface_passes_through_its_slices():
    early, late = flat_slice(0.5, 0.2), flat_slice(1.0, 0.25, b=0.05, rho=-0.5)
    s = Surface(100.0, (early, late))
    for one in (early, late):
        assert s.variance(-0.2, one.T)[0] == pytest.approx(one.variance(-0.2)[0])
        assert s.forward(one.T) == pytest.approx(one.forward)
    middle = (early.variance(0.1)[0] + late.variance(0.1)[0]) / 2
    assert s.variance(0.1, 0.75)[0] == pytest.approx(middle)
    with pytest.raises(ValueError, match="increasing order"):
        Surface(100.0, (late, early))


def test_load_reads_every_slice_with_its_forward(vollens):
    assert [s.T for s in vollens.slices] == [0.1, 0.25, 0.5, 1.0, 1.5, 2.0]
    for s in vollens.slices:  # the synthetic market has r = 3%, q = 1%
        assert s.forward == pytest.approx(100 * math.exp(0.02 * s.T))
        assert s.discount == pytest.approx(math.exp(-0.03 * s.T))
    assert vollens.forward(0.7) == pytest.approx(100 * math.exp(0.014))
    assert vollens.discount(0.05) == pytest.approx(math.exp(-0.0015))


def test_load_refuses_a_market_that_does_not_match(tmp_path):
    fit = json.loads(FIT.read_text())
    fit["slices"][0]["T"] = 0.11
    (tmp_path / "fit.json").write_text(json.dumps(fit))
    with pytest.raises(ValueError, match="no quotes for T = 0.11"):
        Surface.load(tmp_path / "fit.json", MARKET)
    with pytest.raises(ValueError, match="not a VolLens fit"):
        Surface.load(MARKET, MARKET)


def test_flat_and_time_dependent_vol():
    s = Surface(100.0, (flat_slice(0.5, 0.2), flat_slice(1.0, 0.25)))
    k = np.linspace(-0.4, 0.4, 5)
    np.testing.assert_allclose(s.local_variance(k, 0.3), 0.04)
    np.testing.assert_allclose(s.local_variance(k, 0.7), (0.0625 - 0.02) / 0.5)


@pytest.mark.parametrize("T", [0.05, 0.3, 0.8, 1.7])
@pytest.mark.parametrize("k", [-0.2, 0.0, 0.1])
def test_local_variance_matches_dupire_on_prices(vollens, k, T):
    """Dupire on undiscounted calls c(k, T) with F = 1: variance = 2 c_T / (c_kk - c_k)."""

    def c(k, T):
        return _black(True, 1.0, math.exp(k), float(vollens.implied_vol(k, T)) * math.sqrt(T))

    h, dt = 5e-4, 1e-5
    c_t = (c(k, T + dt) - c(k, T - dt)) / (2 * dt)
    c_k = (c(k + h, T) - c(k - h, T)) / (2 * h)
    c_kk = (c(k + h, T) - 2 * c(k, T) + c(k - h, T)) / h**2
    assert float(vollens.local_variance(k, T)) == pytest.approx(2 * c_t / (c_kk - c_k), rel=2e-3)


def test_calendar_arbitrage_is_refused():
    s = Surface(100.0, (flat_slice(0.5, 0.3), flat_slice(1.0, 0.2)))
    with pytest.raises(ArbitrageError, match="T = 0.5"):
        s.local_vol(s.time_steps(20))


def test_butterfly_arbitrage_is_refused_only_where_quoted():
    """Axel Vogt's smile (Gatheral and Jacquier 2014): butterfly for k in about [0.64, 1.26]."""
    vogt = dict(a=-0.0410, b=0.1331, rho=0.3060, m=0.3586, sigma=0.4153)
    wide = Surface(100.0, (flat_slice(1.0, 0.2, **vogt, k_min=-1.0, k_max=1.0),))
    with pytest.raises(ArbitrageError, match="k = 0.6"):
        wide.local_vol(wide.time_steps(20))
    narrow = Surface(100.0, (flat_slice(1.0, 0.2, **vogt, k_min=-0.5, k_max=0.5),))
    grid = narrow.local_vol(narrow.time_steps(20))
    assert np.isfinite(grid.vols).all()
    assert grid.wings_limited > 0
    quoted = np.abs(grid.k) <= 0.5
    assert grid.vols.max() <= 2 * grid.vols[:, quoted].max() + 1e-12


def test_wings_quoted_at_one_neighbour_are_not_limited():
    """A narrowly quoted expiry must not cap the wing that the next expiry was quoted on."""
    skew = dict(rho=-0.6, m=0.0)
    narrow = flat_slice(0.5, 0.2, a=0.005, b=0.08, sigma=0.15, k_min=-0.3, k_max=0.3, **skew)
    wide = flat_slice(1.0, 0.2, a=0.010, b=0.16, sigma=0.15, k_min=-2.0, k_max=0.5, **skew)
    s = Surface(100.0, (narrow, wide))
    grid = s.local_vol(np.array([0.7, 0.8]))
    left = (grid.k >= -2.0) & (grid.k <= 0.0)
    exact = np.sqrt(s.local_variance(grid.k[left], 0.75))
    near_the_money = exact[grid.k[left] >= -0.3]
    assert exact.max() > 2 * near_the_money.max()  # the old limit would have applied
    np.testing.assert_allclose(grid.vols[1][left], exact)


def test_time_steps_hit_every_expiry(vollens):
    t = vollens.time_steps(10, at_least=5)
    for s in vollens.slices:
        assert s.T in t
    assert np.max(np.diff(t)) <= 0.1 + 1e-12
    assert np.count_nonzero(t <= 0.1) == 5
    assert vollens.time_steps(10, last=0.6)[-1] == 0.6
    with pytest.raises(ValueError, match="outside"):
        vollens.time_steps(10, last=2.5)


# --- the simulator


def test_flat_surface_is_exact_with_the_control():
    """Under constant vol the control is the contract itself, so nothing is left to estimate."""
    s = Surface(100.0, (flat_slice(1.0, 0.2),))
    rows = reprice(s, steps_per_year=10, n_paths=20_000, seed=3)
    assert max(abs(r.error) for r in rows) < 1e-9


def test_flat_vol_exotics_match_the_gbm_pricers():
    s = Surface(100.0, (flat_slice(1.0, 0.2, rate=0.05, dividend=0.0),))
    terms = dict(option_type=OptionType.CALL, strike=100.0, n_paths=200_000)
    gbm = dict(spot=100.0, rate=0.05, vol=0.2, maturity=1.0, n_steps=12)
    pairs = [
        (
            price_exotic(s, payoff=PathPayoff.ARITHMETIC_ASIAN, T=1.0, n_dates=12, seed=5, **terms),
            mcpricer.price_asian(**terms, **gbm, seed=6, control_variate=True),
        ),
        (
            price_exotic(
                s, payoff=PathPayoff.UP_AND_OUT, barrier=130.0, T=1.0, n_dates=12, seed=5, **terms
            ),
            mcpricer.price_up_and_out(**terms, **gbm, seed=6, barrier=130.0),
        ),
    ]
    for ours, reference in pairs:
        se = math.hypot(ours.std_error, reference.std_error)
        assert abs(ours.estimate - reference.estimate) < 4 * se


def test_the_vollens_surface_reprices(vollens):
    """The stated tolerance: 0.2 vol points for every option at 200 steps a year."""
    rows = reprice(vollens, steps_per_year=200, n_paths=200_000, seed=1)
    assert len(rows) == 54
    assert max(abs(r.error) for r in rows) < 0.002


def test_finer_steps_reduce_the_error(vollens):
    def rmse(steps):
        rows = reprice(vollens, steps_per_year=steps, n_paths=100_000, seed=1)
        return math.sqrt(sum(r.error**2 for r in rows) / len(rows))

    assert rmse(100) < 0.7 * rmse(25)


def test_flat_vol_matches_the_gbm_references():
    n, vol, rate = 12, 0.2, 0.05
    times = [(i + 1) / n for i in range(n)]
    terms = dict(option_type=OptionType.CALL, strike=100.0)
    results = price_local_vol(
        k_min=-1.0,
        k_max=1.0,
        n_k=2,
        times=times,
        forwards=[100 * math.exp(rate * t) for t in times],
        discounts=[math.exp(-rate * t) for t in times],
        vols=[vol] * (2 * n),
        contracts=[
            PathContract(payoff=PathPayoff.VANILLA, expiry_step=n - 1, **terms),
            PathContract(payoff=PathPayoff.ARITHMETIC_ASIAN, expiry_step=n - 1, **terms),
            PathContract(payoff=PathPayoff.UP_AND_OUT, expiry_step=n - 1, barrier=130.0, **terms),
        ],
        n_paths=200_000,
        seed=11,
    )
    gbm = dict(spot=100.0, rate=rate, vol=vol, maturity=1.0)
    mc = dict(n_steps=n, n_paths=200_000, seed=12)
    vanilla, asian, barrier = results
    exact = mcpricer.black_scholes(**terms, **gbm)
    assert abs(vanilla.estimate - exact) < 4 * vanilla.std_error
    for ours, reference in (
        (asian, mcpricer.price_asian(**terms, **gbm, **mc)),
        (barrier, mcpricer.price_up_and_out(**terms, **gbm, **mc, barrier=130.0)),
    ):
        se = math.hypot(ours.std_error, reference.std_error)
        assert abs(ours.estimate - reference.estimate) < 4 * se


def simple(**change):
    args = dict(k_min=-1.0, k_max=1.0, n_k=3, times=[0.5, 1.0], forwards=[100.0, 101.0])
    args |= dict(discounts=[0.99, 0.98], vols=[0.3, 0.2, 0.25] * 2, n_paths=50_000, seed=9)
    kinds = [PathPayoff.VANILLA, PathPayoff.ARITHMETIC_ASIAN, PathPayoff.UP_AND_OUT]
    args["contracts"] = [
        PathContract(
            payoff=p, option_type=OptionType.CALL, strike=100.0, expiry_step=1, barrier=140.0
        )
        for p in kinds
    ]
    return price_local_vol(**(args | change))


@pytest.mark.parametrize("control_vol", [0.0, 0.2])
def test_bit_identical_for_any_thread_count(control_vol):
    one = simple(control_vol=control_vol, n_threads=1)
    for n in (2, 3, 8):
        many = simple(control_vol=control_vol, n_threads=n)
        assert [(r.estimate, r.std_error) for r in many] == [(r.estimate, r.std_error) for r in one]


def test_the_control_changes_the_noise_not_the_price():
    for plain, controlled in zip(simple(), simple(control_vol=0.2), strict=True):
        se = math.hypot(plain.std_error, controlled.std_error)
        assert abs(plain.estimate - controlled.estimate) < 4 * se
    assert simple(control_vol=0.2)[0].std_error < 0.5 * simple()[0].std_error


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(times=[1.0, 0.5]), "increasing"),
        (dict(vols=[0.2] * 5), "one row"),
        (dict(vols=[0.2] * 5 + [math.nan]), "vols must be positive"),
        (dict(forwards=[100.0, -1.0]), "forwards"),
        (dict(k_min=1.0), "k_min"),
        (dict(contracts=[]), "at least one contract"),
        (dict(control_vol=-0.1), "control_vol"),
    ],
)
def test_bad_input(change, message):
    with pytest.raises(ValueError, match=message):
        simple(**change)


def test_implied_vol_round_trip():
    for is_call, strike in ((True, 130.0), (False, 60.0)):
        price = _black(is_call, 100.0, strike, 0.27 * math.sqrt(0.4))
        assert implied_vol(is_call, 100.0, strike, 0.4, price) == pytest.approx(0.27, abs=1e-10)
    assert math.isnan(implied_vol(True, 100.0, 90.0, 1.0, 9.0))


def test_command_line(capsys):
    assert main([str(FIT), str(MARKET), "--steps-per-year", "20", "--paths", "20000"]) == 0
    out = capsys.readouterr().out
    assert "up-and-out call" in out
    assert "Asian call" in out
    assert main(["missing.json", str(MARKET)]) == 3
    assert "error" in capsys.readouterr().err
