"""Milestone 11: Greeks, exact and by Monte Carlo."""

import math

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
FORMULAS = [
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


@pytest.mark.parametrize("name", ["spot", "strike", "vol", "maturity"])
@pytest.mark.parametrize("greeks", [mcpricer.black_scholes_greeks, mcpricer.digital_greeks])
def test_exact_greeks_reject_bad_input(greeks, name):
    with pytest.raises(ValueError, match=name):
        greeks(option_type=CALL, **{**BASE, name: 0.0})
