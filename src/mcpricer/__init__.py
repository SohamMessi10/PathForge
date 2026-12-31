"""Monte Carlo option-pricing engine with a C++20 core."""

from importlib.metadata import version

from ._core import (
    Average,
    OptionType,
    PathContract,
    PathPayoff,
    Payoff,
    PricingResult,
    build_info,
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
    heston,
)

__version__ = version("mcpricer")
__all__ = [
    "Average",
    "Greeks",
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
    "heston",
    "price_asian",
    "price_european",
    "price_heston",
    "price_local_vol",
    "price_qmc",
    "price_up_and_out",
]
