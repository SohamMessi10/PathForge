"""Local volatility from a surface fitted by VolLens (needs numpy).

VolLens (https://github.com/SohamMessi10/volatility-surface-lab) fits raw SVI per expiry,

    w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)),   k = log(K / F),   w = iv^2 T.

Between expiries w is linear in T at fixed k, as in VolLens; before the first
expiry it is proportional to T. Nothing is extrapolated beyond the last expiry.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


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
class Surface:
    spot: float
    slices: tuple[Slice, ...]

    def __post_init__(self) -> None:
        if not (self.spot > 0 and math.isfinite(self.spot)):
            raise ValueError("spot must be positive and finite")
        T = [s.T for s in self.slices]
        if not T or any(b <= a for a, b in zip(T, T[1:], strict=False)):
            raise ValueError("a surface needs at least one slice, in increasing order of expiry")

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
