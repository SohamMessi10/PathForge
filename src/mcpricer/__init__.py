"""Monte Carlo option-pricing engine with a C++20 core."""

from importlib.metadata import version

from ._core import (
    Average,
    Estimate,
    GreeksResult,
    OptionType,
    PathContract,
    PathPayoff,
    Payoff,
    PricingResult,
    build_info,
    greeks_digital,
    greeks_european,
    price_asian,
    price_european,
    price_heston,
    price_local_vol,
    price_qmc,
    price_up_and_out,
)
from .reference import (
    Greeks,
    black_scholes,
    black_scholes_greeks,
    digital,
    digital_greeks,
    geometric_asian,
    geometric_asian_greeks,
    heston,
)

__version__ = version("mcpricer")
__all__ = [
    "Average",
    "Estimate",
    "Greeks",
    "GreeksResult",
    "OptionType",
    "PathContract",
    "PathPayoff",
    "Payoff",
    "PricingResult",
    "__version__",
    "black_scholes",
    "black_scholes_greeks",
    "build_info",
    "digital",
    "digital_greeks",
    "geometric_asian",
    "geometric_asian_greeks",
    "greeks_digital",
    "greeks_european",
    "heston",
    "price_asian",
    "price_european",
    "price_heston",
    "price_local_vol",
    "price_qmc",
    "price_up_and_out",
]
