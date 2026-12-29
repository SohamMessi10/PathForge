"""A surface fitted by VolLens (needs numpy).

VolLens (https://github.com/SohamMessi10/volatility-surface-lab) fits raw SVI per expiry,

    w(k) = a + b (rho (k - m) + sqrt((k - m)^2 + sigma^2)),   k = log(K / F),   w = iv^2 T.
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
