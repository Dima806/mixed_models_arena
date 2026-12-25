"""The shrinkage weight: the one idea that makes hierarchical models indispensable.

Each group's estimate is a precision-weighted blend of its own noisy average and
the global average::

    estimate_g = w_g * ybar_g + (1 - w_g) * global
    w_g        = between_var / (between_var + within_var / n_g)

A small group (small ``n_g``) has a noisy average, so ``w_g`` is small and its
estimate is pulled hard toward the global mean. A large group has ``w_g -> 1`` and
keeps its own data. This is exactly the shrinkage behind James-Stein estimation
and ridge regression: ``within_var / n_g`` plays the role of the ridge penalty, so
partial pooling is regularization applied to group effects.
"""

from __future__ import annotations

import numpy as np

ArrayLike = np.ndarray | float


def shrinkage_weight(between_var: ArrayLike, within_var: ArrayLike, n: ArrayLike) -> ArrayLike:
    """Return ``w = between_var / (between_var + within_var / n)``.

    ``w`` is the fraction of a group's own average that survives; ``1 - w`` is the
    fraction pulled to the global mean. Monotonically increasing in both ``n`` and
    ``between_var``, and decreasing in ``within_var``. Returns 0 when ``between_var``
    is 0 (complete pooling) and approaches 1 as ``n -> infinity`` (no pooling).
    """
    between = np.asarray(between_var, dtype=float)
    within = np.asarray(within_var, dtype=float)
    count = np.asarray(n, dtype=float)
    weight = between / (between + within / count)
    return weight if weight.ndim else float(weight)


def shrink(
    group_mean: ArrayLike,
    global_mean: float,
    between_var: ArrayLike,
    within_var: ArrayLike,
    n: ArrayLike,
) -> ArrayLike:
    """Apply the shrinkage estimate ``w * group_mean + (1 - w) * global_mean``."""
    weight = np.asarray(shrinkage_weight(between_var, within_var, n), dtype=float)
    estimate = weight * np.asarray(group_mean, dtype=float) + (1.0 - weight) * global_mean
    return estimate if estimate.ndim else float(estimate)


def james_stein_estimate(group_means: np.ndarray, within_var: float, n: np.ndarray) -> np.ndarray:
    """The classic James-Stein shrinkage toward the grand mean (equal or unequal ``n``).

    Shown alongside the empirical-Bayes estimator to make the connection explicit:
    both pull noisy group means toward a common center by a data-driven amount.
    """
    means = np.asarray(group_means, dtype=float)
    counts = np.asarray(n, dtype=float)
    grand = float(np.mean(means))
    k = means.size
    if k < 4:
        return means.copy()
    se2 = within_var / counts
    spread = float(np.sum((means - grand) ** 2))
    factor = 1.0 - (k - 3) * float(np.mean(se2)) / max(spread, 1e-12)
    factor = max(factor, 0.0)
    return grand + factor * (means - grand)
