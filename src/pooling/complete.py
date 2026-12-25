"""Complete pooling: one global model that ignores the store labels.

The tidy chain-wide answer that quietly erases every real between-store difference.
Every store gets the same estimate: the grand mean.
"""

from __future__ import annotations

import pandas as pd


def complete_pooling(
    visits: pd.DataFrame, value: str = "sales", group: str = "store"
) -> pd.Series:
    """Estimate every store as the single grand mean of ``value``."""
    grand = float(visits[value].mean())
    stores = pd.Index(sorted(visits[group].unique()), name=group)
    return pd.Series(grand, index=stores, name="estimate")
