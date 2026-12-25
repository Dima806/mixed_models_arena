"""statsmodels MixedLM matches the from-scratch random-intercept fit."""

from __future__ import annotations

import numpy as np

from src.models.mixedlm import fit_random_intercept
from src.pooling.partial import fit_partial_pooling
from src.synthetic.generate import Dataset


def test_mixedlm_matches_from_scratch(dataset: Dataset) -> None:
    baseline = dataset.baseline()
    scratch = fit_partial_pooling(baseline)
    mixed = fit_random_intercept(baseline)

    a = scratch.estimates["estimate"]
    b = mixed.estimates["estimate"].reindex(a.index)

    # per-store estimates are essentially identical
    assert np.corrcoef(a.to_numpy(), b.to_numpy())[0, 1] > 0.999
    assert float((a - b).abs().max()) < 1.5

    # and so are the variance components
    assert abs(scratch.sigma2 - mixed.sigma2) / mixed.sigma2 < 0.1
    assert abs(scratch.tau2 - mixed.tau2) / mixed.tau2 < 0.3
