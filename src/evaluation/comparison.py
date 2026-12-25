"""The arena harness: run every pooling strategy and score it against the truth.

Shared by the tests and the notebooks so the comparison is defined in exactly one
place. Works on the baseline (no-promo) visits, where a store's mean estimates its
true baseline ``alpha``.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.evaluation.ranking import spearman
from src.evaluation.recovery import mae, mse
from src.pooling.complete import complete_pooling
from src.pooling.no_pooling import no_pooling
from src.pooling.partial import PartialPoolingFit, fit_partial_pooling
from src.synthetic.generate import Dataset


@dataclass
class ArenaResult:
    """Per-store estimates for each strategy, the scoreboard, and the partial-pool fit."""

    estimates: pd.DataFrame  # columns: truth, n, complete, no_pooling, partial
    metrics: pd.DataFrame  # index: strategy; columns: mse, mae, spearman
    partial: PartialPoolingFit

    @property
    def strategies(self) -> list[str]:
        return ["complete", "no_pooling", "partial"]


def run_arena(dataset: Dataset, value: str = "sales") -> ArenaResult:
    """Fit complete / no / partial pooling on the baseline visits and score them."""
    baseline = dataset.baseline()
    truth = dataset.truth.set_index("store")["alpha"]
    sizes = dataset.truth.set_index("store")["n"]

    complete = complete_pooling(baseline, value=value)
    raw = no_pooling(baseline, value=value)
    partial = fit_partial_pooling(baseline, value=value)

    estimates = pd.DataFrame(
        {
            "truth": truth,
            "n": sizes,
            "complete": complete.reindex(truth.index),
            "no_pooling": raw.reindex(truth.index),
            "partial": partial.estimates["estimate"].reindex(truth.index),
        }
    )

    rows = []
    for name in ["complete", "no_pooling", "partial"]:
        rows.append(
            {
                "strategy": name,
                "mse": mse(estimates[name], truth),
                "mae": mae(estimates[name], truth),
                "spearman": spearman(estimates[name], truth),
            }
        )
    metrics = pd.DataFrame(rows).set_index("strategy")
    return ArenaResult(estimates=estimates, metrics=metrics, partial=partial)
