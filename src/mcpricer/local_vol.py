"""Black prices and implied volatility, for pricing under local volatility."""

from __future__ import annotations

import math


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
