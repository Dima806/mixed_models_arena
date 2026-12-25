"""Partial pooling from scratch: the empirical-Bayes random-intercept estimator.

The heart of the project, built by hand. Model::

    y_gi = theta_g + eps_gi,   eps ~ N(0, sigma^2),   theta_g ~ N(mu, tau^2)

The variance components are estimated by the classic one-way random-effects
(ANOVA / method-of-moments) estimator, which handles unequal group sizes:

    sigma^2  = within-group mean square (pooled)
    tau^2    = max(0, (between MS - sigma^2) / n0)

and each store's estimate is the shrinkage blend

    theta_hat_g = w_g * ybar_g + (1 - w_g) * mu,   w_g = tau^2 / (tau^2 + sigma^2 / n_g).

No library fit is used here; statsmodels MixedLM validates this in ``src/models``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class PartialPoolingFit:
    """Result of the from-scratch empirical-Bayes fit."""

    estimates: pd.DataFrame  # index = group; columns: ybar, n, weight, estimate, se
    tau2: float  # between-group (between-store) variance
    sigma2: float  # within-group (within-store) variance
    grand_mean: float  # the shrinkage target (precision-weighted global mean)

    @property
    def icc(self) -> float:
        """Intraclass correlation: share of variation that is between groups."""
        return self.tau2 / (self.tau2 + self.sigma2)

    def predict_new(self, y: np.ndarray | list[float] | None = None) -> tuple[float, float]:
        """Estimate a brand-new group from its first few observations (or none).

        With no data the estimate is the global mean with prior SD ``sqrt(tau^2)``.
        With a little data it is the usual shrinkage blend; because the group is
        drawn from the learned population, a sensible number is available at once.
        """
        if y is None or len(y) == 0:
            return self.grand_mean, float(np.sqrt(self.tau2))
        obs = np.asarray(y, dtype=float)
        n = obs.size
        weight = self.tau2 / (self.tau2 + self.sigma2 / n)
        estimate = weight * float(obs.mean()) + (1.0 - weight) * self.grand_mean
        se = float(np.sqrt((1.0 - weight) * self.tau2))
        return float(estimate), se


def fit_partial_pooling(
    visits: pd.DataFrame, value: str = "sales", group: str = "store"
) -> PartialPoolingFit:
    """Fit the empirical-Bayes random-intercept shrinkage estimator by hand."""
    grouped = visits.groupby(group)[value]
    ybar = grouped.mean()
    n = grouped.size()
    n_total = int(len(visits))
    n_groups = int(len(ybar))

    # within-group variance: pooled residual mean square
    centered = visits[value] - visits[group].map(ybar)
    within_ss = float((centered**2).sum())
    sigma2 = within_ss / (n_total - n_groups)

    # between-group variance: one-way random-effects method of moments (unequal n)
    weighted_grand = float((n * ybar).sum() / n_total)
    ms_between = float((n * (ybar - weighted_grand) ** 2).sum() / (n_groups - 1))
    sum_sq_sizes = float((n.to_numpy() ** 2).sum())
    n0 = (n_total - sum_sq_sizes / n_total) / (n_groups - 1)
    tau2 = max(0.0, (ms_between - sigma2) / n0)

    # shrinkage target: the GLS (precision-weighted) global mean
    precision = 1.0 / (tau2 + sigma2 / n)
    grand_mean = float((precision * ybar).sum() / precision.sum())

    weight = tau2 / (tau2 + sigma2 / n)
    estimate = weight * ybar + (1.0 - weight) * grand_mean
    se = np.sqrt((1.0 - weight) * tau2)

    estimates = pd.DataFrame(
        {"ybar": ybar, "n": n, "weight": weight, "estimate": estimate, "se": se}
    )
    estimates.index.name = group
    return PartialPoolingFit(
        estimates=estimates, tau2=float(tau2), sigma2=float(sigma2), grand_mean=grand_mean
    )
