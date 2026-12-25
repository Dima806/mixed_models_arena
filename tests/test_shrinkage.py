"""The shrinkage weight is correct and shrinks small stores harder."""

from __future__ import annotations

import numpy as np

from src.pooling.shrinkage import shrink, shrinkage_weight


def test_weight_matches_formula() -> None:
    tau2, sigma2, n = 100.0, 400.0, 25.0
    assert shrinkage_weight(tau2, sigma2, n) == tau2 / (tau2 + sigma2 / n)


def test_weight_vectorised() -> None:
    tau2, sigma2 = 120.0, 500.0
    n = np.array([5, 50, 500, 5000], dtype=float)
    w = np.asarray(shrinkage_weight(tau2, sigma2, n))
    expected = tau2 / (tau2 + sigma2 / n)
    assert np.allclose(w, expected)


def test_small_stores_shrink_more() -> None:
    tau2, sigma2 = 120.0, 500.0
    w_tiny = float(shrinkage_weight(tau2, sigma2, 2))
    w_small = float(shrinkage_weight(tau2, sigma2, 10))
    w_large = float(shrinkage_weight(tau2, sigma2, 2000))
    # weight = fraction of own data kept; fewer observations => shrink harder
    assert w_tiny < w_small < w_large
    # a 2-observation store keeps less than half of its own (noisy) average
    assert w_tiny < 0.5 < w_large


def test_weight_bounds() -> None:
    # no between-group variance => complete pooling (weight 0)
    assert float(shrinkage_weight(0.0, 400.0, 50)) == 0.0
    # infinite data => no pooling (weight -> 1)
    assert float(shrinkage_weight(100.0, 400.0, 10_000_000)) > 0.999


def test_shrink_blends_toward_global() -> None:
    tau2, sigma2, n = 100.0, 400.0, 16.0
    ybar, global_mean = 130.0, 100.0
    w = tau2 / (tau2 + sigma2 / n)
    expected = w * ybar + (1 - w) * global_mean
    assert np.isclose(shrink(ybar, global_mean, tau2, sigma2, n), expected)
    # the estimate lands strictly between the raw average and the global mean
    assert global_mean < shrink(ybar, global_mean, tau2, sigma2, n) < ybar
