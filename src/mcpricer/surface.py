"""Local volatility from a surface fitted by VolLens (needs numpy).

VolLens (https://github.com/SohamMessi10/volatility-surface-lab) fits raw SVI per expiry,

    w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)),   k = log(K / F),   w = iv^2 T,

and writes the parameters to fit.json. The forwards and discount factors are in the market file the
fit was made from. Between expiries w is linear in T at fixed k, as in VolLens; before the first
expiry it is proportional to T. Nothing is extrapolated beyond the last expiry.

Dupire's formula in these coordinates (Gatheral, The Volatility Surface, eq. 1.10) is

    local variance(k, T) = (dw/dT) / g(k),
    g = (1 - k w' / (2 w))^2 - (w'^2 / 4) (1 / w + 1 / 4) + w'' / 2.

The numerator is VolLens' calendar condition and the denominator its butterfly condition, so a
surface has a local volatility exactly where it has no static arbitrage.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

_SAME_T = 1e-9
_WING = 1.0  # how far in k the grid extends past the widest quotes


class ArbitrageError(ValueError):
    """The surface has static arbitrage where it was quoted, so it has no local volatility there."""


@dataclass(frozen=True)
class Slice:
    """One expiry: raw SVI, the quoted range of k, and the forward and discount factor."""

    T: float
    a: float
    b: float
    rho: float
    m: float
    sigma: float
    k_min: float
    k_max: float
    forward: float
    discount: float

    def __post_init__(self) -> None:
        if not all(math.isfinite(v) for v in vars(self).values()):
            raise ValueError(f"slice values must be finite: {self}")
        if not (self.T > 0 and self.forward > 0 and self.discount > 0):
            raise ValueError("T, forward and discount must be positive")
        if not (self.b >= 0 and abs(self.rho) < 1 and self.sigma > 0):
            raise ValueError("SVI needs b >= 0, |rho| < 1 and sigma > 0")
        if not self.k_min < 0 < self.k_max:
            raise ValueError(f"T = {self.T:g}: quotes must cover both sides of the forward")

    def variance(self, k):
        """w, dw/dk and d2w/dk2."""
        y = np.asarray(k, dtype=float) - self.m
        root = np.sqrt(y * y + self.sigma**2)
        w = self.a + self.b * (self.rho * y + root)
        return w, self.b * (self.rho + y / root), self.b * self.sigma**2 / root**3


@dataclass(frozen=True)
class LocalVolGrid:
    """Inputs of `price_local_vol`. `wings_limited` is the share of time steps where the surface's
    own wings could not be used everywhere (see `Surface.local_vol`)."""

    k: np.ndarray
    times: np.ndarray
    vols: np.ndarray  # one row per time step
    wings_limited: float


@dataclass(frozen=True)
class Surface:
    spot: float
    slices: tuple[Slice, ...]

    def __post_init__(self) -> None:
        if not (self.spot > 0 and math.isfinite(self.spot)):
            raise ValueError("spot must be positive and finite")
        T = [s.T for s in self.slices]
        if not T or any(b <= a for a, b in zip(T, T[1:], strict=False)):
            raise ValueError("a surface needs at least one slice, in increasing order of expiry")

    @classmethod
    def load(cls, fit: str | Path, market: str | Path) -> Surface:
        """Read VolLens' fit.json and the market.json it was fitted to."""
        fitted = json.loads(Path(fit).read_text())
        quotes = json.loads(Path(market).read_text())
        try:
            terms = {
                float(r["expiry"]): (float(r["forward"]), float(r["discount_factor"]))
                for r in quotes["rows"]
            }
            slices = []
            for s in sorted(fitted["slices"], key=lambda s: s["T"]):
                match = [v for T, v in terms.items() if abs(T - s["T"]) < _SAME_T]
                if not match:
                    raise ValueError(f"the market file has no quotes for T = {s['T']:g}")
                slices.append(
                    Slice(s["T"], **s["params"], k_min=s["k_min"], k_max=s["k_max"],
                          forward=match[0][0], discount=match[0][1])
                )  # fmt: skip
            return cls(float(quotes["metadata"]["spec"]["spot"]), tuple(slices))
        except (KeyError, TypeError) as exc:
            raise ValueError(f"not a VolLens fit and its market file: {exc!r}") from exc

    @property
    def last_expiry(self) -> float:
        return self.slices[-1].T

    def _around(self, T: float) -> tuple[Slice | None, Slice, float]:
        """The slices before and after T, and T's weight on the later one."""
        if not 0 < T <= self.last_expiry * (1 + 1e-12):
            raise ValueError(f"T = {T:g} is outside (0, {self.last_expiry:g}], the fitted expiries")
        i = next((i for i, s in enumerate(self.slices) if T <= s.T), len(self.slices) - 1)
        after = self.slices[i]
        if i == 0:
            return None, after, T / after.T
        before = self.slices[i - 1]
        return before, after, (T - before.T) / (after.T - before.T)

    def variance(self, k, T: float):
        """Total variance, its two k-derivatives and its T-derivative."""
        before, after, weight = self._around(T)
        late = after.variance(k)
        if before is None:
            return *(weight * v for v in late), late[0] / after.T
        early = before.variance(k)
        mixed = ((1 - weight) * e + weight * v for e, v in zip(early, late, strict=True))
        return *mixed, (late[0] - early[0]) / (after.T - before.T)

    def implied_vol(self, k, T: float):
        return np.sqrt(self.variance(k, T)[0] / T)

    def _curve(self, T: float, field: str, start: float) -> float:
        """Log-linear in T, from `start` at T = 0."""
        before, after, weight = self._around(T)
        early = start if before is None else getattr(before, field)
        return float(early ** (1 - weight) * getattr(after, field) ** weight)

    def forward(self, T: float) -> float:
        return self._curve(T, "forward", self.spot)

    def discount(self, T: float) -> float:
        return self._curve(T, "discount", 1.0)

    def local_variance(self, k, T: float):
        """Dupire's local variance. NaN where the surface has calendar or butterfly arbitrage."""
        w, dw, ddw, dw_dt = self.variance(k, T)
        with np.errstate(divide="ignore", invalid="ignore"):
            g = (1 - k * dw / (2 * w)) ** 2 - dw**2 / 4 * (1 / w + 0.25) + ddw / 2
            return np.where((w > 0) & (g > 0) & (dw_dt > 0), dw_dt / g, np.nan)

    def quoted(self, T: float) -> tuple[float, float]:
        """The range of k quoted at both neighbouring expiries."""
        before, after, _ = self._around(T)
        before = before or after
        return max(before.k_min, after.k_min), min(before.k_max, after.k_max)

    def time_steps(self, steps_per_year: int, last: float | None = None, at_least: int = 1):
        """Step ends up to `last`, with every expiry on a step.

        Steps are at most 1/steps_per_year long, and each stretch between expiries has at least
        `at_least` of them, so that short expiries are not simulated in a handful of steps.
        """
        if steps_per_year < 1 or at_least < 1:
            raise ValueError("steps_per_year and at_least must be at least 1")
        last = self.last_expiry if last is None else last
        self._around(last)
        ends, start = [], 0.0
        for stop in [*(s.T for s in self.slices if s.T < last - _SAME_T), last]:
            n = max(at_least, math.ceil((stop - start) * steps_per_year - 1e-9))
            ends.append(start + (stop - start) * np.arange(1, n + 1) / n)
            ends[-1][-1] = stop
            start = stop
        return np.concatenate(ends)

    def local_vol(self, times, n_k: int = 1601) -> LocalVolGrid:
        """Local volatility at the middle of every time step.

        Raises ArbitrageError if it does not exist somewhere both neighbouring expiries were
        quoted. Beyond the quotes the SVI wings are extrapolation and often have arbitrage. There
        the surface's own local volatility is used up to the last point where it exists and held
        flat after it, and it is kept between half the lowest and twice the highest value in the
        range quoted at either neighbour, because it can blow up just before an arbitrage.
        """
        times = np.asarray(times, dtype=float)
        k = np.linspace(
            min(s.k_min for s in self.slices) - _WING,
            max(s.k_max for s in self.slices) + _WING,
            n_k,
        )
        rows, held = [], 0
        for start, stop in zip(np.concatenate([[0.0], times[:-1]]), times, strict=True):
            T = 0.5 * (start + stop)
            v = self.local_variance(k, T)
            bad = np.isnan(v)
            near = [s for s in self._around(T)[:2] if s is not None]
            lo, hi = self.quoted(T)
            quoted = (k >= lo) & (k <= hi)
            if (bad & quoted).any():
                where = k[bad & quoted][0]
                raise ArbitrageError(
                    f"no local volatility at T = {T:.4g}, k = {where:.3g}: the surface "
                    "has static arbitrage inside the quoted range (run `vsl check`)"
                )
            inside = np.flatnonzero(quoted)
            stops = np.flatnonzero(bad)
            first = max(stops[stops < inside[0]], default=-1) + 1
            last = min(stops[stops > inside[-1]], default=k.size) - 1
            vol = np.sqrt(v[np.clip(np.arange(k.size), first, last)])
            known = (k >= min(s.k_min for s in near)) & (k <= max(s.k_max for s in near))
            limited = np.clip(vol, vol[known].min() / 2, 2 * vol[known].max())
            held += bool(stops.size or (limited != vol).any())
            rows.append(limited)
        return LocalVolGrid(k, times, np.array(rows), held / len(rows))
