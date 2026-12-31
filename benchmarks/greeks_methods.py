"""How far each way of estimating a Greek lands from the exact value.

RMSE over many seeds against the closed form, at the same path count:
  direct   the engine's own estimator (pathwise for the call, likelihood ratio for the digital)
  bump     (V(x + h) - V(x - h)) / 2h on the same draws, for several relative bumps h
           (gamma: (V(S + h) - 2 V(S) + V(S - h)) / h^2)
A second table shows how the errors grow with the number of dates.

Usage: python benchmarks/greeks_methods.py [--paths N] [--seeds R]
"""

import argparse
import math
import statistics

from env import print_environment

import mcpricer
from mcpricer import OptionType

TERMS = {"spot": 100.0, "strike": 100.0, "rate": 0.05, "vol": 0.2, "maturity": 1.0}
CALL = {**TERMS, "option_type": OptionType.CALL}
BUMPS = [0.05, 0.01, 0.001]  # relative
INPUT = {"delta": "spot", "gamma": "spot", "vega": "vol"}


def call_price(params, n_paths, seed):
    return mcpricer.price_european(**params, n_paths=n_paths, seed=seed).estimate


def digital_price(params, n_paths, seed):
    return mcpricer.greeks_digital(**params, n_paths=n_paths, seed=seed).price.value


def bump(price, greek, relative, n_paths, seed):
    name = INPUT[greek]
    h = relative * CALL[name]
    up = price({**CALL, name: CALL[name] + h}, n_paths, seed)
    down = price({**CALL, name: CALL[name] - h}, n_paths, seed)
    if greek == "gamma":
        return (up - 2.0 * price(CALL, n_paths, seed) + down) / (h * h)
    return (up - down) / (2.0 * h)


def rmse(values, exact):
    return math.sqrt(statistics.fmean((v - exact) ** 2 for v in values))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--paths", type=int, default=100_000)
    parser.add_argument("--seeds", type=int, default=200)
    args = parser.parse_args()
    seeds = range(1, args.seeds + 1)

    print_environment()
    print(f"{'paths':>18}: {args.paths:,} per price; RMSE over seeds 1 to {args.seeds}\n")

    columns = " | ".join(f"bump {b:.1%}" for b in BUMPS)
    print(f"| product | Greek | exact | direct | {columns} |")
    print("|---|---|---:|---:|" + "---:|" * len(BUMPS))
    products = [
        ("call", call_price, mcpricer.greeks_european, mcpricer.black_scholes_greeks),
        ("digital call", digital_price, mcpricer.greeks_digital, mcpricer.digital_greeks),
    ]
    for product, price, greeks, exact_greeks in products:
        exact = exact_greeks(**CALL)
        direct = [greeks(**CALL, n_paths=args.paths, seed=s) for s in seeds]
        for greek in INPUT:
            target = getattr(exact, greek)
            cells = [rmse([getattr(r, greek).value for r in direct], target)]
            for relative in BUMPS:
                cells.append(
                    rmse([bump(price, greek, relative, args.paths, s) for s in seeds], target)
                )
            print(
                f"| {product} | {greek} | {target:.6f} | "
                + " | ".join(f"{c:.2e}" for c in cells)
                + " |"
            )

    print(f"\nStandard error relative to the value, {args.paths:,} paths, seed 1:\n")
    print("| dates | Asian delta | Asian gamma | up-and-out delta | up-and-out vega |")
    print("|---:|---:|---:|---:|---:|")
    for n_steps in (1, 4, 16, 64, 256):
        common = {**CALL, "n_steps": n_steps, "n_paths": args.paths, "seed": 1}
        asian = mcpricer.greeks_asian(**common)
        barrier = mcpricer.greeks_up_and_out(**common, barrier=130.0)
        cells = [asian.delta, asian.gamma, barrier.delta, barrier.vega]
        print(
            f"| {n_steps} | "
            + " | ".join(f"{e.std_error / abs(e.value):.2%}" for e in cells)
            + " |"
        )


if __name__ == "__main__":
    main()
