"""Estimated vs planted: how well each strategy recovers the truth, by sample size."""

from __future__ import annotations

import numpy as np
import pandas as pd


def _aligned_error(estimate: pd.Series, truth: pd.Series) -> np.ndarray:
    aligned = estimate.reindex(truth.index)
    return (aligned - truth).to_numpy(dtype=float)


def mse(estimate: pd.Series, truth: pd.Series) -> float:
    """Mean squared error of ``estimate`` against ``truth`` (aligned on the index)."""
    return float(np.mean(_aligned_error(estimate, truth) ** 2))


def mae(estimate: pd.Series, truth: pd.Series) -> float:
    """Mean absolute error of ``estimate`` against ``truth`` (aligned on the index)."""
    return float(np.mean(np.abs(_aligned_error(estimate, truth))))


def recovery_by_size(
    estimates: dict[str, pd.Series],
    truth: pd.Series,
    sizes: pd.Series,
    edges: tuple[int, ...] = (0, 20, 50, 150, 10**9),
) -> pd.DataFrame:
    """MSE of each strategy within store-size buckets, where partial pooling earns its keep."""
    labels = []
    for lo, hi in zip(edges[:-1], edges[1:], strict=False):
        labels.append(f"{lo + 1}-{hi}" if hi < 10**8 else f"{lo + 1}+")
    bucket = pd.cut(sizes.reindex(truth.index), bins=list(edges), labels=labels)

    records: dict[str, list[float]] = {}
    for name, estimate in estimates.items():
        err2 = pd.Series(_aligned_error(estimate, truth) ** 2, index=truth.index)
        records[name] = [float(err2[bucket == lab].mean()) for lab in labels]
    out = pd.DataFrame(records, index=pd.Index(labels, name="store_size"))
    out["n_stores"] = [int((bucket == lab).sum()) for lab in labels]
    return out
