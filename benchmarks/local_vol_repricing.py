"""Reprice the vanillas behind a VolLens surface under local volatility, at several step sizes.

error = implied vol of the Monte Carlo price - surface vol. The statistical error is reported next
to it; what is left is time-step bias, which should shrink as the steps get finer.

Usage: python benchmarks/local_vol_repricing.py [--paths N] [--fit FILE --market FILE]
"""

import argparse
from pathlib import Path

import numpy as np
from env import print_environment

from mcpricer import OptionType, PathPayoff
from mcpricer.local_vol import price_exotic, reprice
from mcpricer.surface import Surface

DATA = Path(__file__).resolve().parents[1] / "tests" / "data"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=int, default=1_000_000)
    parser.add_argument("--fit", default=DATA / "vollens_fit.json")
    parser.add_argument("--market", default=DATA / "vollens_market.json")
    args = parser.parse_args()
    print_environment()
    surface = Surface.load(args.fit, args.market)

    print(f"\nVanillas, {args.paths:,} paths, 9 strikes per expiry, vol points")
    print("steps/year   RMSE   largest error   largest std error")
    for steps in (25, 50, 100, 200, 400):
        rows = reprice(surface, steps_per_year=steps, n_paths=args.paths, seed=1)
        e = 100 * np.array([r.error for r in rows])
        se = 100 * max(r.std_error for r in rows)
        rmse, worst = np.sqrt(np.mean(e**2)), np.abs(e).max()
        print(f"{steps:10d} {rmse:6.3f} {worst:15.3f} {se:19.3f}")

    T = min(1.0, surface.last_expiry)
    flat = float(surface.implied_vol(0.0, T))
    print(f"\nExotics, T = {T:g}, strike = forward, 12 dates, 200 steps/year")
    print(f"flat vol = at-the-forward vol {100 * flat:.2f}%")
    common = {
        "option_type": OptionType.CALL,
        "strike": surface.forward(T),
        "T": T,
        "n_dates": 12,
        "n_paths": args.paths,
        "seed": 1,
    }
    for name, more in (
        ("up-and-out call, 120%", {"payoff": PathPayoff.UP_AND_OUT, "barrier": 1.2 * surface.spot}),
        ("arithmetic Asian call", {"payoff": PathPayoff.ARITHMETIC_ASIAN}),
    ):
        local = price_exotic(surface, **common, **more)
        constant = price_exotic(surface, **common, **more, flat_vol=flat)
        change = 100 * (local.estimate / constant.estimate - 1)
        print(
            f"{name}: local {local.estimate:.4f} (se {local.std_error:.4f}), "
            f"flat {constant.estimate:.4f} (se {constant.std_error:.4f}), {change:+.1f}%"
        )


if __name__ == "__main__":
    main()
