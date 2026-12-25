"""Variance components and the intraclass correlation (ICC).

The ICC answers "how different are the stores, really" and is the decision signal
for how much pooling the data supports:

    ICC = tau^2 / (tau^2 + sigma^2)

Near 0: groups barely differ, pool almost completely. Near 1: groups differ a lot
relative to within-group noise, pool little.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any


def icc(between_var: float, within_var: float) -> float:
    """Intraclass correlation: the between-group share of total variance."""
    total = between_var + within_var
    return between_var / total if total > 0 else 0.0


@dataclass
class VarianceComponents:
    """Between- and within-group variances with their ICC."""

    between: float
    within: float

    @property
    def icc(self) -> float:
        return icc(self.between, self.within)

    @property
    def total(self) -> float:
        return self.between + self.within

    def as_dict(self) -> dict[str, float]:
        return {
            "between": self.between,
            "within": self.within,
            "total": self.total,
            "icc": self.icc,
        }


def variance_components(fit: Any) -> VarianceComponents:
    """Read the between/within variances off any fit exposing ``tau2`` and ``sigma2``."""
    return VarianceComponents(between=float(fit.tau2), within=float(fit.sigma2))
