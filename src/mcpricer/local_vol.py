"""Price options off a VolLens surface under local volatility (needs numpy)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ._core import OptionType, PathContract, PathPayoff, PricingResult, price_local_vol
from .surface import Surface


def _black(is_call: bool, forward: float, strike: float, sd: float) -> float:
    """Undiscounted Black price."""
    if sd <= 0:
        return max(forward - strike if is_call else strike - forward, 0.0)
    cdf = lambda x: 0.5 * math.erfc(-x / math.sqrt(2))  # noqa: E731
    d1 = math.log(forward / strike) / sd + sd / 2
    d2 = d1 - sd
    if is_call:
        return forward * cdf(d1) - strike * cdf(d2)
    return strike * cdf(-d2) - forward * cdf(-d1)


def implied_vol(is_call: bool, forward: float, strike: float, T: float, price: float) -> float:
    """Implied vol of an undiscounted price by bisection. NaN outside the no-arbitrage bounds."""
    low, high = 0.0, 10.0 * math.sqrt(T)
    if not _black(is_call, forward, strike, low) < price < _black(is_call, forward, strike, high):
        return math.nan
    for _ in range(100):
        middle = (low + high) / 2
        if _black(is_call, forward, strike, middle) < price:
            low = middle
        else:
            high = middle
    return (low + high) / 2 / math.sqrt(T)


def _simulate(
    surface: Surface, times, vols, k, contracts, control_vol, n_paths, seed, n_threads
) -> list[PricingResult]:
    return price_local_vol(
        k_min=float(k[0]),
        k_max=float(k[-1]),
        n_k=len(k),
        times=times.tolist(),
        forwards=[surface.forward(t) for t in times],
        discounts=[surface.discount(t) for t in times],
        vols=np.ravel(vols).tolist(),
        contracts=contracts,
        control_vol=control_vol,
        n_paths=n_paths,
        seed=seed,
        n_threads=n_threads,
    )


@dataclass(frozen=True)
class Repriced:
    """One vanilla: the surface's vol, the vol of the Monte Carlo price, and its standard error."""

    T: float
    k: float
    surface_vol: float
    model_vol: float
    std_error: float

    @property
    def error(self) -> float:
        return self.model_vol - self.surface_vol


def reprice(
    surface: Surface, *, steps_per_year: int, n_paths: int, seed: int, per_slice: int = 9,
    n_threads: int = 0,
) -> list[Repriced]:  # fmt: skip
    """Reprice out-of-the-money vanillas across each expiry's quoted range. Vols, not percent.

    A correct local volatility returns the surface it came from, so `error` is Monte Carlo noise
    (see `std_error`) plus time-step bias (which shrinks as steps_per_year grows).
    """
    times = surface.time_steps(steps_per_year, at_least=max(1, steps_per_year // 4))
    grid = surface.local_vol(times)
    contracts, wanted = [], []
    for s in surface.slices:
        step = int(np.argmin(np.abs(times - s.T)))
        for k in np.linspace(s.k_min, s.k_max, per_slice):
            contracts.append(
                PathContract(
                    payoff=PathPayoff.VANILLA,
                    option_type=OptionType.CALL if k >= 0 else OptionType.PUT,
                    strike=s.forward * math.exp(k),
                    expiry_step=step,
                )
            )
            wanted.append((s, float(k)))
    atm = float(surface.implied_vol(0.0, surface.last_expiry))
    results = _simulate(surface, times, grid.vols, grid.k, contracts, atm, n_paths, seed, n_threads)
    out = []
    for (s, k), r in zip(wanted, results, strict=True):
        vol = float(surface.implied_vol(k, s.T))
        strike = s.forward * math.exp(k)
        sd = vol * math.sqrt(s.T)
        d1 = -k / sd + sd / 2
        vega = s.discount * s.forward * math.exp(-d1 * d1 / 2) / math.sqrt(2 * math.pi)
        vega *= math.sqrt(s.T)
        model = implied_vol(k >= 0, s.forward, strike, s.T, r.estimate / s.discount)
        out.append(Repriced(s.T, k, vol, model, r.std_error / vega))
    return out


def price_exotic(
    surface: Surface, *, payoff: PathPayoff, option_type: OptionType, strike: float, T: float,
    n_dates: int, n_paths: int, seed: int, barrier: float = 0.0, flat_vol: float | None = None,
    steps_per_year: int = 200, n_threads: int = 0,
) -> PricingResult:  # fmt: skip
    """Price an Asian or up-and-out option observed on n_dates equally spaced dates to T.

    flat_vol replaces the local volatility with one constant, for comparison on the same paths.
    """
    if n_dates < 1:
        raise ValueError("n_dates must be at least 1")
    if payoff is PathPayoff.UP_AND_OUT and not barrier > surface.spot:
        raise ValueError("barrier must be above spot (otherwise already knocked out)")
    every = max(1, math.ceil(T * steps_per_year / n_dates))
    times = T * np.arange(1, n_dates * every + 1) / (n_dates * every)
    if flat_vol is None:
        grid = surface.local_vol(times)
        k, vols = grid.k, grid.vols
    else:
        k, vols = np.array([-1.0, 1.0]), np.full((times.size, 2), flat_vol)
    contract = PathContract(
        payoff=payoff, option_type=option_type, strike=strike, barrier=barrier,
        expiry_step=times.size - 1, monitor_every=every,
    )  # fmt: skip
    control = float(surface.implied_vol(0.0, T))
    return _simulate(surface, times, vols, k, [contract], control, n_paths, seed, n_threads)[0]
