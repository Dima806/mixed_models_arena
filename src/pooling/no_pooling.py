"""No pooling: a separate estimate per store, using only that store's own data.

Respects the differences but lets every small store's estimate swing wildly on a
handful of observations. The raw-average leaderboard is exactly this estimator.
"""

from __future__ import annotations

import pandas as pd


def no_pooling(visits: pd.DataFrame, value: str = "sales", group: str = "store") -> pd.Series:
    """Each store's own raw average of ``value`` (the raw-average leaderboard)."""
    means = visits.groupby(group)[value].mean()
    means.name = "estimate"
    return means


def no_pooling_slopes(
    visits: pd.DataFrame, value: str = "sales", covariate: str = "promo", group: str = "store"
) -> pd.Series:
    """Each store's own OLS slope of ``value`` on ``covariate`` (per-store, unpooled).

    Computed vectorised as ``cov(x, y) / var(x)`` within each group. Stores with no
    variation in ``covariate`` (e.g. too few promo visits) get ``NaN``.
    """
    grouped = visits.groupby(group)
    x = visits[covariate].astype(float)
    y = visits[value].astype(float)
    x_mean = grouped[covariate].transform("mean")
    y_mean = grouped[value].transform("mean")
    cov = ((x - x_mean) * (y - y_mean)).groupby(visits[group]).sum()
    var = ((x - x_mean) ** 2).groupby(visits[group]).sum()
    slopes = cov / var.where(var > 0)
    slopes.name = "slope"
    return slopes
