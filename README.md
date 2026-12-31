# PathForge: Monte Carlo pricing engine

[![CI](https://github.com/SohamMessi10/PathForge/actions/workflows/ci.yml/badge.svg)](https://github.com/SohamMessi10/PathForge/actions/workflows/ci.yml)

A C++20 Monte Carlo option-pricing engine with Python bindings (`mcpricer`): multithreaded with
`std::thread`, bit-identical for any thread count, with variance reduction, path-dependent
products, randomized quasi-Monte Carlo and the Heston model. Every price is checked against a
closed-form or semi-analytic reference in tests, and every number below was measured; the full
outputs, with hardware, compiler and flags, are in [`benchmarks/results/`](benchmarks/results/).

## Highlights

Measured on an Apple M3 (4 performance + 4 efficiency cores), AppleClang 17, `-O3`:

- **Throughput:** 50.5 M paths/s on one thread for a European call; 5.57× on 8 threads
  (3.83× on the 4 performance cores), with bit-identical results at every thread count.
- **Variance reduction:** antithetic + control variate cut the variance of an ATM call
  28.8× (513× in the money) at the same path count.
- **Quasi-Monte Carlo:** randomized Sobol with a Brownian bridge reaches 107× lower RMSE than
  plain MC at 262,144 paths on a European call (fitted slope −0.90 vs −0.43), 48× lower on a
  64-step Asian.
- **Heston:** full-truncation Euler bias measured against a semi-analytic price from 1 to 1024
  steps, including a Feller-violating case that needs ~1000 steps to get within 2 SE.
- **Local volatility:** turns a [VolLens](https://github.com/SohamMessi10/volatility-surface-lab)
  surface into local volatility and reprices its vanillas within 0.13 vol points at 200 steps a
  year (synthetic market, measured on a Linux container). The same surface prices a one-year
  up-and-out call 78% above flat volatility.
- **Greeks:** delta, gamma, vega and rho with standard errors, from the same paths as the price.
  For a digital option's gamma the error is 7.5× smaller than the best bump-and-reprice tried and
  2,900× smaller than the worst, at 100,000 paths (measured on a Linux container).
- **Testing:** 541 tests with fixed seeds and tolerances in standard errors; CI on Ubuntu and
  macOS plus an AddressSanitizer + UndefinedBehaviorSanitizer job.

## The maths in one page

**Risk-neutral pricing.** A derivative's price is the discounted expected payoff under the
risk-neutral measure, V = e^{−rT} E[f(S)]. Monte Carlo averages f over n simulated paths; the
estimate's standard error is s/√n (s = sample standard deviation), so error falls as n^{−1/2}
whatever the dimension.

**GBM, exact.** S_T = S_0 exp((r − σ²/2)T + σ√T Z), Z ~ N(0, 1). Path-dependent products use
the grid t_i = iT/m and the same formula step by step, so there is no discretization error.

**Antithetic variates.** Pair every Z with −Z and average the two payoffs. For a monotone payoff
the pair is negatively correlated, so the pair average has lower variance than two independent
draws. The standard error comes from the i.i.d. pair averages.

**Control variates.** With a control X of known mean (here S_T, mean S_0 e^{rT}):

  Ȳ(b) = Ȳ − b (X̄ − E[X]),  b* = Cov(X, Y) / Var(X),  Var(Ȳ(b*)) = Var(Ȳ)(1 − ρ²).

b is estimated from the same paths (O(1/n) bias). The arithmetic Asian uses the geometric
Asian as its control: log G is normal, so its price has a closed form (Kemna–Vorst; discrete
monitoring gives mean log S_0 + (r − σ²/2)T(m+1)/(2m) and variance σ²T(m+1)(2m+1)/(6m²)).

**Barrier.** Up-and-out, monitored at the grid dates. A knocked-out path still draws all its
normals, so a given seed produces the same paths for every barrier level.

**Randomized QMC.** Sobol points (Joe–Kuo direction numbers) fill the unit cube more evenly than
random points, so the error can fall nearly as n^{−1}. An unrandomized Sobol estimate is
deterministic and has no usable error estimate, so each replication XORs every coordinate with
a random 32-bit integer (random digital shift). Each replication is then an unbiased estimate,
and R independent replications give a standard error sd/√R. A **Brownian bridge** builds
W(T) first, then midpoints, so the best-distributed coordinates fix the path's large-scale shape.

**Heston.** dv = κ(θ − v)dt + ξ√v dW_2 with corr(dW_1, dW_2) = ρ. Euler can push v below zero;
**full truncation** keeps v as simulated but uses v⁺ = max(v, 0) in the drift and diffusion
(Lord, Koekkoek & van Dijk 2010). The reference price uses the "little Heston trap"
characteristic function (Albrecher et al. 2007), which avoids the branch-cut jumps of the
original formula, and Gil-Pelaez inversion with `scipy.integrate.quad`.

**Local volatility.** With x = log(S/F) and total implied variance w(k, T), Dupire's formula is

  σ²(k, T) = (∂w/∂T) / g(k),  g = (1 − k w′/2w)² − (w′²/4)(1/w + 1/4) + w″/2.

The numerator is positive when there is no calendar arbitrage and g when there is no butterfly
arbitrage. A surface with arbitrage inside its quotes is refused. Outside the quotes the fitted
wings are used while they are arbitrage-free, within limits, and held flat after that. Paths are
simulated for x, so rates and dividends enter only through the forwards.

**Greeks.** Two ways to differentiate V = e^{−rT} E[f(S)] without re-pricing at bumped inputs:

- *Pathwise:* hold the random numbers fixed and differentiate the payoff, for example
  dV/dS_0 = e^{−rT} E[1{S_T > K} S_T / S_0]. It needs a payoff without jumps, so it serves calls,
  puts and Asians.
- *Likelihood ratio:* hold the path fixed and differentiate its density, which only multiplies the
  payoff by a score, for example Z / (S_0 σ√T) for delta. Jumps don't matter, so it serves digitals
  and barriers. The price is more noise, and it grows as the time step shrinks.

Gamma of a call mixes the two, because its delta jumps at the strike: it takes the pathwise
derivative of the likelihood-ratio delta.

## Architecture

```mermaid
flowchart TD
    PY["Python: mcpricer<br/>price_european, price_asian, price_up_and_out,<br/>price_qmc, price_heston, price_local_vol, greeks_*"] --> B["pybind11 module mcpricer._core<br/>validates input → ValueError<br/>releases the GIL"]
    B --> P["Pricers (C++20)<br/>european · path_dependent · qmc · heston · local_vol · greeks"]
    P --> R["run_chunks / collect_chunks<br/>std::thread pool; threads take chunk<br/>indices from an atomic counter"]
    R --> C["simulate one chunk (16,384 paths)<br/>RNG seeded from (seed, chunk) only"]
    C --> G1["xoshiro256** seeded by SplitMix64<br/>+ own inverse normal CDF (AS241)"]
    C --> G2["Sobol (Joe–Kuo) + random digital shift<br/>+ Brownian bridge"]
    C --> S["per-chunk RunningStats / CovStats<br/>(Welford)"]
    S --> M["merge in chunk order<br/>(Chan et al.)"]
    M --> OUT["PricingResult<br/>estimate · std_error · n_paths · elapsed_seconds"]
    REF["Python references: Black–Scholes,<br/>Kemna–Vorst, Heston (little trap)"] -.-> T["pytest: fixed seeds,<br/>tolerances in standard errors"]
    OUT -.-> T
```

**Why the result does not depend on the thread count.** Each chunk's random numbers depend only
on (seed, chunk index), never on which thread runs it. Floating-point addition is not
associative, so threads never accumulate into a shared total: each chunk writes its statistics
to its own slot, and the slots are merged in chunk order after `join()`.

**Why our own normal generator.** `std::normal_distribution` is implemented differently in
libc++ and libstdc++, so the same seed gives different numbers on macOS and Linux. We map
uniforms through Wichura's AS241 inverse CDF instead, so every platform runs the same algorithm.

## Install

Requires a C++20 compiler, CMake ≥ 3.26 and Python ≥ 3.11 (pip ≥ 25.1 for `--group`).

```bash
git clone https://github.com/SohamMessi10/PathForge.git
cd PathForge
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install --group dev
python -m pip install --no-build-isolation -e .
python -m pytest
```

The package has no runtime dependencies; the semi-analytic `mcpricer.heston()` reference needs
scipy (`pip install ".[reference]"` from a checkout, or the `dev` group above).

## Usage

```python
import mcpricer
from mcpricer import Average, OptionType, Payoff

terms = dict(spot=100.0, strike=100.0, rate=0.05, vol=0.2, maturity=1.0)

r = mcpricer.price_european(
    option_type=OptionType.CALL,
    **terms,
    n_paths=1_000_000,
    seed=42,
    antithetic=True,
    control_variate=True,
)
print(r.estimate, r.std_error, r.n_paths, r.elapsed_seconds)
print(mcpricer.black_scholes(option_type=OptionType.CALL, **terms))

asian = mcpricer.price_asian(
    option_type=OptionType.CALL, **terms, n_steps=12, n_paths=500_000, seed=1, control_variate=True
)
barrier = mcpricer.price_up_and_out(
    option_type=OptionType.CALL, **terms, barrier=130.0, n_steps=252, n_paths=500_000, seed=1
)
qmc = mcpricer.price_qmc(
    option_type=OptionType.CALL,
    **terms,
    n_steps=64,
    n_points=2**14,
    n_replications=16,
    seed=1,
    payoff=Payoff.ARITHMETIC_ASIAN,
)
heston = mcpricer.price_heston(
    option_type=OptionType.CALL,
    spot=100.0,
    strike=100.0,
    rate=0.03,
    maturity=1.0,
    v0=0.04,
    kappa=2.0,
    theta=0.04,
    xi=0.3,
    rho=-0.7,
    n_steps=200,
    n_paths=500_000,
    seed=1,
)
greeks = mcpricer.greeks_up_and_out(
    option_type=OptionType.CALL, **terms, barrier=130.0, n_steps=12, n_paths=500_000, seed=1
)
delta, delta_error = greeks.delta.value, greeks.delta.std_error
```

`greeks_european`, `greeks_digital`, `greeks_asian` and `greeks_up_and_out` each return `price`,
`delta`, `gamma`, `vega` and `rho`. Vega is per 1.0 of volatility and rho per 1.0 of rate, so divide
by 100 for the change per percentage point.

Every pricer takes `n_threads` (0 = one per hardware thread) and returns the estimate, its
standard error, the number of paths and the elapsed time. Invalid input raises `ValueError`.

## Results

All numbers below come from `python benchmarks/run_all.py` on code commit 635a169: Apple M3
(4 performance + 4 efficiency cores), macOS 15.5, AppleClang 17.0.0.17000013, Release
`-O3 -DNDEBUG`, Python 3.13.18, NumPy 2.5.4. Timings are medians of 5 repeats. Full outputs:
[`benchmarks/results/`](benchmarks/results/).

### Thread scaling

European call, 20,000,000 paths:

| threads | median s | M paths/s | speedup |
|--------:|---------:|----------:|--------:|
|       1 |   0.3959 |      50.5 |    1.00 |
|       2 |   0.2013 |      99.4 |    1.97 |
|       4 |   0.1033 |     193.7 |    3.83 |
|       8 |   0.0711 |     281.3 |    5.57 |

Every run was bit-identical to the one-thread result. Scaling is close to linear up to 4
threads; threads 5–8 most likely land on the slower efficiency cores (not separately measured).

![Thread scaling](benchmarks/figures/thread_scaling.png)

### Variance reduction

1,000,000 paths, seed 42. VRF = (plain SE / method SE)², at equal path counts.

| option           | antithetic | control (S_T) | both  |
|------------------|-----------:|--------------:|------:|
| call K=80 (ITM)  |       8.73 |         64.00 | 513.51|
| call K=100 (ATM) |       2.00 |          6.87 | 28.79 |
| call K=130 (OTM) |       1.08 |          1.68 | 13.30 |
| put K=100 (ATM)  |       1.71 |          2.38 |  9.98 |

The control variate weakens out of the money, where the payoff is less linear in S_T. The ATM
call and put get identical standard errors under the control (0.00561): call − put = S_T − K is
linear in the control, so the regression removes exactly that difference.

### Quasi-Monte Carlo

RMSE over 20 seeds against the exact price; N = paths per estimate (QMC: 2 random shifts of
N/2 points).

| product                        | method         | fitted slope | RMSE at N = 262,144 |
|--------------------------------|----------------|-------------:|--------------------:|
| European call (1 dimension)    | MC             |       −0.429 |           3.581e-02 |
| European call (1 dimension)    | QMC            |       −0.900 |           3.353e-04 |
| Geometric Asian (64 dimensions)| MC             |       −0.491 |           1.335e-02 |
| Geometric Asian (64 dimensions)| QMC + bridge   |       −0.803 |           2.757e-04 |
| Geometric Asian (64 dimensions)| QMC, no bridge |       −0.618 |           1.766e-03 |

![QMC convergence](benchmarks/figures/qmc_convergence.png)

### Heston discretization bias

ATM call, 1,000,000 paths, bias = MC − semi-analytic price (selected rows).

| steps | Feller holds: bias (SE units) | Feller violated: bias (SE units) |
|------:|------------------------------:|---------------------------------:|
|     4 |                +0.0878 (+7.4) |                  +3.0528 (+295.3) |
|    16 |                +0.0143 (+1.2) |                  +1.0725 (+169.7) |
|    64 |                −0.0047 (−0.4) |                   +0.2237 (+43.4) |
|   256 |                +0.0027 (+0.2) |                    +0.0443 (+9.0) |
|  1024 |                +0.0221 (+1.9) |                    +0.0091 (+1.8) |

Feller holds: κ = 2, θ = 0.04, ξ = 0.3, ρ = −0.7. Feller violated: κ = 0.5, θ = 0.04, ξ = 1,
ρ = −0.9 (v0 = 0.04 for both). When the variance often touches zero the bias falls by about
2.1–2.4× per doubling of steps and needs ~1000 steps to get within 2 SE.

![Heston bias](benchmarks/figures/heston_bias.png)

### Greeks: direct estimators against bumping

RMSE against the exact Greek over 200 seeds, 100,000 paths per price. A bump re-prices at x ± h on
the same random numbers; the columns give h as a share of x.

| option | Greek | exact | direct | bump 5% | bump 1% | bump 0.1% |
|--------|-------|------:|-------:|--------:|--------:|----------:|
| call | delta | 0.636831 | 1.90e-03 | 2.87e-03 | 1.90e-03 | 1.90e-03 |
| call | gamma | 0.018762 | 8.83e-05 | 1.43e-04 | 3.47e-04 | 1.09e-03 |
| call | vega | 37.524035 | 2.34e-01 | 2.35e-01 | 2.34e-01 | 2.34e-01 |
| digital call | delta | 0.018762 | 8.83e-05 | 1.87e-04 | 2.91e-04 | 9.96e-04 |
| digital call | gamma | −0.000328 | 6.75e-06 | 5.09e-05 | 5.46e-04 | 1.96e-02 |
| digital call | vega | −0.656671 | 1.35e-02 | 1.85e-02 | 3.94e-02 | 1.22e-01 |

For a call's delta and vega, bumping is just as accurate; the direct method only saves the extra
runs and the choice of h. Where a jump is involved (a call's gamma, everything on a digital),
bumping has no good h: a large one is biased and a small one is noisy.

The likelihood ratio has its own cost. Standard error as a share of the value, 100,000 paths:

| dates | Asian delta | Asian gamma | up-and-out delta | up-and-out vega |
|------:|------------:|------------:|-----------------:|----------------:|
| 1 | 0.29% | 0.47% | 0.64% | 0.45% |
| 16 | 0.28% | 1.41% | 6.15% | 2.72% |
| 256 | 0.28% | 5.19% | 27.16% | 10.36% |

Measured on a Linux container, not the M3:
[`greeks_methods.txt`](benchmarks/results/greeks_methods.txt).

### C++ against vectorized NumPy

Same estimator and path count, wall-clock time from Python:

| product                        | NumPy   | C++, 1 thread   | C++, 8 threads  |
|--------------------------------|--------:|----------------:|----------------:|
| European call, 10M paths       | 0.117 s | 0.198 s (0.59×) | 0.034 s (3.42×) |
| Arithmetic Asian, 64 steps, 1M | 0.650 s | 0.643 s (1.01×) | 0.128 s (5.09×) |

Single-threaded, NumPy is **faster** on the European call and level on the Asian; the C++
speedup comes from multithreading. NumPy draws normals with the ziggurat method, while this
engine uses an inverse CDF to stay deterministic across platforms; that is the likely cause,
but it has not been profiled.

## Testing strategy

- **Against closed forms, in standard errors.** Every Monte Carlo price must be within 4
  standard errors of Black–Scholes, Kemna–Vorst, a single-date barrier formula or the Heston
  reference. Seeds are fixed, so every test is deterministic; tolerances are in SE units, not
  absolute numbers that drift with path counts.
- **Exact checks where they exist.** First 10 Sobol points equal Joe–Kuo's published output;
  all 1024 Sobol dimensions are stratified; the control variate is exact for a linear payoff;
  one Euler step of Heston is Black–Scholes with vol √v0; AS241 matches `scipy.special.ndtri`.
- **Structural properties.** Put–call parity; arithmetic ≥ geometric Asian on the same paths;
  barrier price monotone in the barrier; QMC beats MC; Heston bias shrinks with steps.
- **Determinism.** Bit-identical results for 1, 2, 3, 4 and 8 threads; concurrent calls from
  Python threads.
- **Input validation.** Every invalid parameter raises a `ValueError` naming it.
- **CI.** Ruff; build with warnings as errors and test on Ubuntu and macOS (Python 3.11 and
  3.13); a Linux job running the whole suite with AddressSanitizer + UndefinedBehaviorSanitizer;
  and a ThreadSanitizer job: a standalone C++ program (`tests/cpp/tsan_test.cpp`, no Python, so
  everything it runs is instrumented) that runs every multithreaded pricer and checks 1 and 8
  threads give identical bits.

### Local volatility from a VolLens surface

1,000,000 paths, 9 strikes at each of 6 expiries, on VolLens' noise-free synthetic market. The error
is the implied vol of the Monte Carlo price minus the surface's vol, in vol points.

| steps per year | RMSE | largest error | largest std error |
|---------------:|-----:|--------------:|------------------:|
|             25 | 0.356 |        1.121 |             0.050 |
|             50 | 0.186 |        0.557 |             0.052 |
|            100 | 0.089 |        0.258 |             0.054 |
|            200 | 0.045 |        0.130 |             0.055 |
|            400 | 0.017 |        0.040 |             0.055 |

The error roughly halves when the steps double, as expected for time-step bias of an Euler scheme.
The standard errors use a constant-vol path as control variate. The tests hold every option within
0.2 vol points at 200 steps a year.

One-year options struck at the forward, observed on 12 dates, 200 steps a year:

| product | local vol | flat vol (18.96%) | change |
|---------|----------:|------------------:|-------:|
| Up-and-out call, barrier 120% of spot | 2.5845 ± 0.0046 | 1.4501 ± 0.0035 | +78.2% |
| Arithmetic Asian call | 4.0739 ± 0.0029 | 4.1434 ± 0.0037 | −1.7% |

± is one standard error. The Asian barely moves, but the barrier option depends on how volatility
falls as the price rises, which one flat number cannot show. These numbers were measured on a
Linux container, not the M3 used above:
[`local_vol_repricing.txt`](benchmarks/results/local_vol_repricing.txt).

To price from your own VolLens fit, install the `surface` extra and pass the fit and its market:

```bash
python -m pip install --no-build-isolation -e ".[surface]"
python -m mcpricer.local_vol fit.json market.json
```

## Limitations

- Single-threaded, the European pricer is slower than vectorized NumPy (0.59×); not profiled.
- Heston uses Euler: with the Feller condition badly violated it needs ~1000 steps per year.
- QMC supports up to 1024 dimensions (time steps) and 2^32 points per replication; 32-bit
  Sobol points limit the most extreme normal to about ±6.35 (u ≥ 2^−33).
- Results are bit-identical across thread counts on one machine. All platforms run the same
  algorithms, but `exp`/`log` come from each platform's math library, so bitwise equality
  across operating systems is not guaranteed or tested.
- Up-and-out Greeks get noisy with many monitoring dates (27% standard error on delta at 256 dates
  and 100,000 paths). Greeks don't support antithetic or control variates, and cover GBM only.
- Each pricing call starts its own threads; for runs of a few milliseconds that start-up is a
  noticeable share of the time (no persistent thread pool).
- QMC accepts any `n_points`, but Sobol's balance properties hold for powers of 2; use those.
- Local volatility has been checked on synthetic surfaces only, not yet on real quotes. It treats
  every option as European, and SPY options are American.
- Dividends are supported only through the forwards of a VolLens surface; barrier monitoring is discrete only, with no continuity correction.
- Antithetic variates are implemented for European options only.
- Benchmarks come from one machine; QMC slopes use 20 seeds per point.

## Future work

- **Less noisy barrier Greeks** for many dates, and Greeks under Heston and local volatility.
- **Andersen's QE scheme** for Heston, to cut the discretization bias at coarse grids.
- **GPU** path generation (CUDA or Metal); the chunked, counter-based seeding maps directly to
  thread blocks.
- Profile the single-thread loop; try a faster normal generator without losing determinism.
- Broadie–Glasserman–Kou continuity correction for discretely monitored barriers.

## Repository layout

```
cpp/include/mcpricer/   headers: RNG, Sobol, Brownian bridge, stats, thread pool, pricers
cpp/src/                pricers: european, path_dependent, qmc, heston, local_vol, greeks
cpp/bindings/           pybind11 module
src/mcpricer/           Python package and closed-form references
tests/                  pytest suite; tests/cpp/ holds the ThreadSanitizer program
benchmarks/             benchmark scripts, saved results and figures
scripts/                Sobol direction-number header generator
third_party/joe-kuo/    licence for the Joe–Kuo direction numbers
```

## Licence

MIT, see [LICENSE](LICENSE). The Sobol direction numbers are from Joe & Kuo
(https://web.maths.unsw.edu.au/~fkuo/sobol/), used under their BSD-style licence, reproduced in
[`third_party/joe-kuo/LICENSE`](third_party/joe-kuo/LICENSE) and in the generated header.
