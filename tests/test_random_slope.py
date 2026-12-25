"""Planted store-specific promotion slopes are recovered, and pooling beats per-store OLS."""

from __future__ import annotations

import numpy as np

from src.evaluation.recovery import mse
from src.models.mixedlm import fit_random_slope
from src.pooling.no_pooling import no_pooling_slopes
from src.synthetic.generate import Dataset


def test_random_slopes_recovered(dataset: Dataset, settings) -> None:
    fit = fit_random_slope(dataset.promo_visits)
    truth = dataset.truth.set_index("store")["slope"]

    # the average lift is recovered
    assert abs(fit.mean_slope - settings.promo_mean_lift) < 2.0
    # the between-store slope variance is recovered within a loose factor
    assert 0.4 * settings.slope_var < fit.omega2 < 1.8 * settings.slope_var

    pooled = fit.estimates["slope"].reindex(truth.index)
    assert np.corrcoef(pooled.to_numpy(), truth.to_numpy())[0, 1] > 0.5


def test_pooled_slopes_beat_per_store_ols(dataset: Dataset) -> None:
    truth = dataset.truth.set_index("store")["slope"]
    fit = fit_random_slope(dataset.promo_visits)
    pooled = fit.estimates["slope"]

    ols = no_pooling_slopes(dataset.promo_visits)
    ols = ols.fillna(ols.mean())  # stores with too little promo variation fall back to the mean

    assert mse(pooled, truth) < mse(ols, truth)
