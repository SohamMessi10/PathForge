"""Milestone 11: Greeks, exact and by Monte Carlo."""

import math
from functools import partial

import pytest

import mcpricer
from mcpricer import Average, OptionType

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


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("option_type", [CALL, PUT])
@pytest.mark.parametrize("params", CASES)
def test_geometric_asian_greeks_match_the_closed_form(params, option_type, seed):
    terms = {**params, "option_type": option_type, "n_steps": M}
    result = mcpricer.greeks_asian(**terms, average=Average.GEOMETRIC, n_paths=N_PATHS, seed=seed)
    assert_within_4_se(result, mcpricer.geometric_asian_greeks(**terms))


@pytest.mark.parametrize("name", ["spot", "vol", "rate"])
@pytest.mark.parametrize("option_type", [CALL, PUT])
def test_arithmetic_asian_greeks_match_bumping_on_the_same_paths(option_type, name):
    # No closed form here. On the same draws a small bump gives the same first derivative, up to
    # the few paths whose average ends within the bump of the strike.
    terms = {**BASE, "option_type": option_type, "n_steps": M, "n_paths": 50_000, "seed": 6}
    h = 1e-6 * terms[name]
    up = mcpricer.price_asian(**{**terms, name: terms[name] + h}).estimate
    down = mcpricer.price_asian(**{**terms, name: terms[name] - h}).estimate
    greek = {"spot": "delta", "vol": "vega", "rate": "rho"}[name]
    result = getattr(mcpricer.greeks_asian(**terms), greek)
    assert result.value == pytest.approx((up - down) / (2.0 * h), rel=1e-4)


def test_arithmetic_asian_gamma_matches_the_slope_of_its_delta():
    terms = {**BASE, "option_type": CALL, "n_steps": 4}
    h = 1.0
    run = partial(mcpricer.greeks_asian, n_paths=1_000_000)
    up = run(**{**terms, "spot": 100.0 + h}, seed=1).delta
    down = run(**{**terms, "spot": 100.0 - h}, seed=2).delta
    gamma = run(**terms, seed=3).gamma
    slope_se = math.hypot(up.std_error, down.std_error) / (2.0 * h)
    difference = gamma.value - (up.value - down.value) / (2.0 * h)
    assert abs(difference) < 4.0 * math.hypot(gamma.std_error, slope_se)


@pytest.mark.parametrize("average", [Average.ARITHMETIC, Average.GEOMETRIC])
def test_an_asian_with_one_date_is_the_european(average):
    terms = {**BASE, "option_type": PUT, "n_paths": 20_000, "seed": 5}
    asian = mcpricer.greeks_asian(**terms, n_steps=1, average=average)
    european = mcpricer.greeks_european(**terms)
    for name in ("price", *NAMES):
        assert getattr(asian, name).value == pytest.approx(getattr(european, name).value, rel=1e-11)


def test_the_price_beside_the_asian_greeks_is_price_asian_s():
    terms = {**BASE, "option_type": CALL, "n_steps": M, "n_paths": 50_000, "seed": 9}
    price = mcpricer.price_asian(**terms).estimate
    assert mcpricer.greeks_asian(**terms).price.value == pytest.approx(price, rel=1e-12)


@pytest.mark.parametrize("seed", [1, 2])
@pytest.mark.parametrize("params", CASES)
def test_one_date_up_and_out_greeks_match_a_portfolio_with_exact_ones(params, seed):
    # Watched only at expiry, an up-and-out call is a call struck at K, less a call struck at the
    # barrier, less (barrier - K) digitals struck at the barrier. Greeks add up the same way.
    barrier = 1.4 * max(params["spot"], params["strike"])
    at_strike = mcpricer.black_scholes_greeks(option_type=CALL, **params)
    beyond = {**params, "strike": barrier, "option_type": CALL}
    at_barrier = mcpricer.black_scholes_greeks(**beyond)
    jump = mcpricer.digital_greeks(**beyond)
    gap = barrier - params["strike"]
    exact = mcpricer.Greeks(
        *(k - b - gap * d for k, b, d in zip(at_strike, at_barrier, jump, strict=True))
    )
    result = mcpricer.greeks_up_and_out(
        **params, option_type=CALL, barrier=barrier, n_steps=1, n_paths=N_PATHS, seed=seed
    )
    assert_within_4_se(result, exact)


@pytest.mark.parametrize("option_type", [CALL, PUT])
def test_many_date_up_and_out_with_an_unreachable_barrier_is_european(option_type):
    # Exercises the sums over steps in vega and rho against exact values.
    terms = {**BASE, "option_type": option_type}
    result = mcpricer.greeks_up_and_out(**terms, barrier=1e9, n_steps=M, n_paths=N_PATHS, seed=3)
    assert_within_4_se(result, mcpricer.black_scholes_greeks(**terms))


@pytest.mark.parametrize(
    ("greek", "name", "h"), [("delta", "spot", 0.5), ("vega", "vol", 0.005), ("rho", "rate", 0.005)]
)
def test_many_date_up_and_out_greeks_match_the_slope_of_the_price(greek, name, h):
    terms = {**BASE, "option_type": CALL, "barrier": 130.0, "n_steps": M, "n_paths": 2_000_000}
    up = mcpricer.price_up_and_out(**{**terms, name: terms[name] + h}, seed=1)
    down = mcpricer.price_up_and_out(**{**terms, name: terms[name] - h}, seed=2)
    result = getattr(mcpricer.greeks_up_and_out(**terms, seed=3), greek)
    slope_se = math.hypot(up.std_error, down.std_error) / (2.0 * h)
    difference = result.value - (up.estimate - down.estimate) / (2.0 * h)
    assert abs(difference) < 4.0 * math.hypot(result.std_error, slope_se)


def test_the_price_beside_the_up_and_out_greeks_is_price_up_and_out_s():
    terms = {**BASE, "option_type": CALL, "barrier": 130.0, "n_steps": M}
    terms |= {"n_paths": 50_000, "seed": 9}
    price = mcpricer.price_up_and_out(**terms).estimate
    assert mcpricer.greeks_up_and_out(**terms).price.value == pytest.approx(price, rel=1e-12)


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


MC_GREEKS = [
    pytest.param(mcpricer.greeks_european, id="european"),
    pytest.param(mcpricer.greeks_digital, id="digital"),
    pytest.param(partial(mcpricer.greeks_asian, n_steps=M), id="asian"),
    pytest.param(partial(mcpricer.greeks_up_and_out, barrier=130.0, n_steps=M), id="up-and-out"),
]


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


@pytest.mark.parametrize("n_steps", [0, 100_001])
@pytest.mark.parametrize(
    "greeks", [mcpricer.greeks_asian, partial(mcpricer.greeks_up_and_out, barrier=130.0)]
)
def test_path_greeks_reject_bad_step_counts(greeks, n_steps):
    with pytest.raises(ValueError, match="n_steps"):
        greeks(**BASE, option_type=CALL, n_steps=n_steps, n_paths=100, seed=1)


@pytest.mark.parametrize("barrier", [100.0, 90.0, math.inf, math.nan])
def test_up_and_out_greeks_reject_bad_barriers(barrier):
    terms = {**BASE, "option_type": CALL, "n_steps": M, "n_paths": 100, "seed": 1}
    with pytest.raises(ValueError, match="barrier"):
        mcpricer.greeks_up_and_out(**terms, barrier=barrier)
