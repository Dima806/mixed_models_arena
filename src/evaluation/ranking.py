"""Honest rankings vs raw-average rankings, both measured against the planted truth."""

from __future__ import annotations

import pandas as pd
from scipy.stats import spearmanr


def spearman(estimate: pd.Series, truth: pd.Series) -> float:
    """Rank correlation between an estimate's ordering and the true ordering.

    Returns NaN for a constant estimate (e.g. complete pooling), where a ranking
    is undefined, rather than warning.
    """
    aligned = estimate.reindex(truth.index)
    if aligned.nunique() <= 1 or truth.nunique() <= 1:
        return float("nan")
    return float(spearmanr(aligned, truth).statistic)


def top_k_overlap(estimate: pd.Series, truth: pd.Series, k: int = 20) -> int:
    """How many of the true top-``k`` stores the estimate also places in its top-``k``."""
    est_top = set(estimate.reindex(truth.index).sort_values(ascending=False).head(k).index)
    true_top = set(truth.sort_values(ascending=False).head(k).index)
    return len(est_top & true_top)


def false_top_k(
    estimate: pd.Series, truth: pd.Series, sizes: pd.Series, k: int = 20
) -> pd.DataFrame:
    """The stores an estimate wrongly crowns in its top-``k`` (not truly top-``k``).

    Returns those false entries with their sample size, to show the raw-average
    leaderboard's extremes are dominated by small stores that got lucky.
    """
    est_top = estimate.reindex(truth.index).sort_values(ascending=False).head(k)
    true_top = set(truth.sort_values(ascending=False).head(k).index)
    false_ids = [s for s in est_top.index if s not in true_top]
    return pd.DataFrame(
        {
            "estimate": est_top.reindex(false_ids),
            "truth": truth.reindex(false_ids),
            "n": sizes.reindex(false_ids),
        }
    )


def rank_comparison(
    estimates: dict[str, pd.Series], truth: pd.Series, sizes: pd.Series, k: int = 20
) -> pd.DataFrame:
    """Per-strategy: Spearman vs truth, true top-``k`` hits, and median size of false hits."""
    records = []
    for name, estimate in estimates.items():
        false = false_top_k(estimate, truth, sizes, k=k)
        records.append(
            {
                "strategy": name,
                "spearman": spearman(estimate, truth),
                "top_k_hits": top_k_overlap(estimate, truth, k=k),
                "n_false_top_k": int(len(false)),
                "median_size_false": float(false["n"].median()) if len(false) else float("nan"),
            }
        )
    return pd.DataFrame(records).set_index("strategy")
