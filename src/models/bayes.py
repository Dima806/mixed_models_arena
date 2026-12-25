"""Optional Bayesian cross-check (bambi / PyMC) with full posterior uncertainty.

Not part of the core path or the test suite: it requires the ``bayes`` extra
(``uv sync --extra bayes``) and is imported lazily so the project runs without it.
Keep models small to stay CPU-friendly.
"""

from __future__ import annotations

from typing import Any

import pandas as pd


def fit_bayes_random_intercept(
    visits: pd.DataFrame,
    value: str = "sales",
    group: str = "store",
    draws: int = 500,
    tune: int = 500,
    chains: int = 2,
    seed: int = 0,
) -> tuple[Any, Any]:
    """Fit ``value ~ 1 + (1|group)`` with bambi and return ``(model, idata)``.

    Raises a clear error if the optional ``bayes`` extra is not installed.
    """
    try:
        import bambi as bmb
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "The Bayesian cross-check needs the 'bayes' extra. Run: uv sync --extra bayes"
        ) from exc

    data = visits.copy()
    data[group] = data[group].astype(str)
    model = bmb.Model(f"{value} ~ 1 + (1|{group})", data)
    idata = model.fit(draws=draws, tune=tune, chains=chains, random_seed=seed, progressbar=False)
    return model, idata
