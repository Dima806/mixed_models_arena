"""A brand-new store is predicted as global + shrinkage, and beats any per-store attempt."""

from __future__ import annotations

import numpy as np

from src.evaluation.new_group import naive_new_stores, predict_new_stores
from src.evaluation.recovery import mse
from src.pooling.partial import fit_partial_pooling
from src.synthetic.generate import Dataset


def test_new_store_prediction_beats_no_pooling(dataset: Dataset) -> None:
    fit = fit_partial_pooling(dataset.baseline())
    new = dataset.new_stores()
    truth = new.truth.set_index("store")["alpha"]

    pooled = predict_new_stores(fit, new.baseline())["estimate"]
    naive = naive_new_stores(new.baseline())

    # shrinking tiny-sample new stores toward the chain mean lowers error (James-Stein)
    assert mse(pooled, truth) < mse(naive, truth)


def test_no_data_falls_back_to_global(dataset: Dataset) -> None:
    fit = fit_partial_pooling(dataset.baseline())
    estimate, se = fit.predict_new(None)
    assert estimate == fit.grand_mean
    assert np.isclose(se, np.sqrt(fit.tau2))


def test_more_data_moves_toward_the_store(dataset: Dataset) -> None:
    fit = fit_partial_pooling(dataset.baseline())
    # a genuinely high store: more observations => estimate climbs away from the mean
    high = [fit.grand_mean + 40.0]
    est_one, se_one = fit.predict_new(high)
    est_many, se_many = fit.predict_new(high * 50)
    assert fit.grand_mean < est_one < est_many
    assert se_many < se_one  # and the interval tightens
