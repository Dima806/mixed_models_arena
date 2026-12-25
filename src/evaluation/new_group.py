"""Prediction for brand-new stores: global mean + shrinkage, with honest intervals."""

from __future__ import annotations

import pandas as pd

from src.pooling.partial import PartialPoolingFit


def predict_new_stores(
    fit: PartialPoolingFit,
    new_visits: pd.DataFrame,
    value: str = "sales",
    group: str = "store",
) -> pd.DataFrame:
    """Predict each new store from the hierarchy as ``global + shrinkage``.

    Works even for a store with a single observation (or none): the estimate is the
    global mean adjusted by whatever little data exists, with an honest standard error.
    """
    records = []
    for store_id, sub in new_visits.groupby(group):
        estimate, se = fit.predict_new(sub[value].to_numpy())
        records.append({group: store_id, "n": int(len(sub)), "estimate": estimate, "se": se})
    return pd.DataFrame(records).set_index(group).sort_index()


def naive_new_stores(
    new_visits: pd.DataFrame, value: str = "sales", group: str = "store"
) -> pd.Series:
    """The no-pooling attempt for new stores: their own tiny-sample average."""
    means = new_visits.groupby(group)[value].mean()
    means.name = "estimate"
    return means
