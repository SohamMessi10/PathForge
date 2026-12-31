"""Milestone 11: Greeks, exact and by Monte Carlo."""

import math
from functools import partial

import pytest

import mcpricer
from mcpricer import OptionType

CALL, PUT = OptionType.CALL, OptionType.PUT
BASE = {"spot": 100.0, "strike": 100.0, "rate": 0.05, "vol": 0.2, "maturity": 1.0}
CASES = [
    pytest.param(BASE, id="atm"),
    pytest.param({**BASE, "strike": 80.0}, id="low-strike"),
    pytest.param({**BASE, "strike": 130.0, "vol": 0.35, "maturity": 2.0}, id="high-strike-long"),
    pytest.param({**BASE, "rate": -0.01, "maturity": 0.25}, id="negative-rate-short"),
]
M = 12  # averaging dates
FORMULAS = [
    pytest.param(
        partial(mcpricer.geometric_asian, n_steps=M),
        partial(mcpricer.geometric_asian_greeks, n_steps=M),
        id="geometric-asian",
    ),
    pytest.param(mcpricer.black_scholes, mcpricer.black_scholes_greeks, id="vanilla"),
    pytest.param(mcpricer.digital, mcpricer.digital_greeks, id="digital"),
]


def slope(price, params, name, h):
    up = price(**{**params, name: params[name] + h})
    down = price(**{**params, name: params[name] - h})
    return (up - down) / (2.0 * h)


@pytest.mark.parametrize("option_type", [CALL, PUT])
@pytest.mark.parametrize("params", CASES)
@pytest.mark.parametrize(("price", "greeks"), FORMULAS)
def test_exact_greeks_are_the_slopes_of_the_exact_price(price, greeks, params, option_type):
    params = {**params, "option_type": option_type}
    exact = greeks(**params)
    assert exact.delta == pytest.approx(slope(price, params, "spot", 1e-3), rel=1e-6, abs=1e-9)
    assert exact.vega == pytest.approx(slope(price, params, "vol", 1e-5), rel=1e-6, abs=1e-7)
    assert exact.rho == pytest.approx(slope(price, params, "rate", 1e-5), rel=1e-6, abs=1e-7)
    h = 1e-3
    up = greeks(**{**params, "spot": params["spot"] + h}).delta
    down = greeks(**{**params, "spot": params["spot"] - h}).delta
    assert exact.gamma == pytest.approx((up - down) / (2.0 * h), rel=1e-6, abs=1e-10)


@pytest.mark.parametrize("params", CASES)
def test_a_digital_call_and_put_together_pay_one_for_certain(params):
    pair = [mcpricer.digital(option_type=t, **params) for t in (CALL, PUT)]
    assert sum(pair) == pytest.approx(math.exp(-params["rate"] * params["maturity"]), rel=1e-12)


@pytest.mark.parametrize("params", CASES)
def test_a_digital_is_the_slope_of_a_call_in_its_strike(params):
    price = mcpricer.digital(option_type=CALL, **params)
    call = {**params, "option_type": CALL}
    assert price == pytest.approx(-slope(mcpricer.black_scholes, call, "strike", 1e-3), rel=1e-6)


@pytest.mark.parametrize("option_type", [CALL, PUT])
@pytest.mark.parametrize("params", CASES)
def test_an_asian_with_one_date_has_black_scholes_greeks(params, option_type):
    params = {**params, "option_type": option_type}
    one_date = mcpricer.geometric_asian_greeks(**params, n_steps=1)
    assert one_date == pytest.approx(mcpricer.black_scholes_greeks(**params), rel=1e-12)


@pytest.mark.parametrize("name", ["spot", "strike", "vol", "maturity"])
@pytest.mark.parametrize("greeks", [mcpricer.black_scholes_greeks, mcpricer.digital_greeks])
def test_exact_greeks_reject_bad_input(greeks, name):
    with pytest.raises(ValueError, match=name):
        greeks(option_type=CALL, **{**BASE, name: 0.0})


# Monte Carlo ---------------------------------------------------------------------------------

NAMES = ("delta", "gamma", "vega", "rho")
N_PATHS = 200_000


def assert_within_4_se(result, exact):
    for name in NAMES:
        estimate = getattr(result, name)
        assert estimate.std_error > 0.0, name
        assert abs(estimate.value - getattr(exact, name)) < 4.0 * estimate.std_error, name


def bits(result):
    return [(e.value, e.std_error) for e in (getattr(result, name) for name in ("price", *NAMES))]


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("option_type", [CALL, PUT])
@pytest.mark.parametrize("params", CASES)
def test_pathwise_greeks_match_black_scholes(params, option_type, seed):
    terms = {**params, "option_type": option_type}
    result = mcpricer.greeks_european(**terms, n_paths=N_PATHS, seed=seed)
    assert_within_4_se(result, mcpricer.black_scholes_greeks(**terms))


@pytest.mark.parametrize("seed", [1, 2, 3])
@pytest.mark.parametrize("option_type", [CALL, PUT])
@pytest.mark.parametrize("params", CASES)
def test_likelihood_ratio_greeks_match_the_exact_digital(params, option_type, seed):
    terms = {**params, "option_type": option_type}
    result = mcpricer.greeks_digital(**terms, n_paths=N_PATHS, seed=seed)
    assert_within_4_se(result, mcpricer.digital_greeks(**terms))
    price = result.price
    assert abs(price.value - mcpricer.digital(**terms)) < 4.0 * price.std_error


def test_the_price_beside_the_greeks_is_price_european_s():
    terms = {**BASE, "option_type": CALL, "n_paths": 50_000, "seed": 9}
    price = mcpricer.price_european(**terms)
    beside = mcpricer.greeks_european(**terms).price
    assert (beside.value, beside.std_error) == (price.estimate, price.std_error)


def test_pathwise_delta_is_the_limit_of_bumping_on_the_same_paths():
    # On the same draws, a tiny bump and the pathwise formula differ only in the few paths that
    # end within the bump of the strike.
    terms = {**BASE, "option_type": CALL, "n_paths": 50_000, "seed": 4}
    h = 1e-4
    up = mcpricer.price_european(**{**terms, "spot": 100.0 + h}).estimate
    down = mcpricer.price_european(**{**terms, "spot": 100.0 - h}).estimate
    delta = mcpricer.greeks_european(**terms).delta.value
    assert delta == pytest.approx((up - down) / (2.0 * h), abs=1e-5)


MC_GREEKS = [mcpricer.greeks_european, mcpricer.greeks_digital]


@pytest.mark.parametrize("greeks", MC_GREEKS)
def test_greeks_are_bit_identical_for_any_thread_count(greeks):
    terms = {**BASE, "option_type": PUT, "n_paths": 250_001, "seed": 11}
    one = bits(greeks(**terms, n_threads=1))
    for n_threads in (2, 3, 8, 0):
        assert bits(greeks(**terms, n_threads=n_threads)) == one


@pytest.mark.parametrize("greeks", MC_GREEKS)
@pytest.mark.parametrize(
    ("change", "message"),
    [({"vol": 0.0}, "vol"), ({"n_paths": 1}, "n_paths"), ({"n_threads": -1}, "n_threads")],
)
def test_greeks_reject_bad_input(greeks, change, message):
    terms = {**BASE, "option_type": CALL, "n_paths": 100, "seed": 1, **change}
    with pytest.raises(ValueError, match=message):
        greeks(**terms)
