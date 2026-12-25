"""The hierarchy links up and the planted variance components are recoverable."""

from __future__ import annotations

from src.config import Settings
from src.pooling.partial import fit_partial_pooling
from src.synthetic.generate import Dataset


def test_stores_nest_in_regions(dataset: Dataset) -> None:
    # every store belongs to exactly one region (clean nesting)
    per_store_regions = dataset.visits.groupby("store")["region"].nunique()
    assert (per_store_regions == 1).all()
    # the truth table agrees with the visit rows
    truth_region = dataset.truth.set_index("store")["region"]
    visit_region = dataset.visits.groupby("store")["region"].first()
    assert truth_region.equals(visit_region.reindex(truth_region.index))


def test_sample_sizes_are_heavily_unequal(dataset: Dataset, settings: Settings) -> None:
    sizes = dataset.truth["n"]
    assert sizes.min() <= 20  # genuinely small stores exist
    assert sizes.max() >= 300  # alongside flagships
    assert sizes.max() / sizes.min() > 10  # heavy imbalance drives the raw-average trap
    assert len(dataset.visits) == int(sizes.sum())


def test_variance_components_recoverable(dataset: Dataset, settings: Settings) -> None:
    fit = fit_partial_pooling(dataset.baseline())

    # within-store noise variance recovered from the residuals
    assert abs(fit.sigma2 - settings.noise_var) / settings.noise_var < 0.25

    # the empirical between-store variance of the planted baselines matches the plan
    empirical_between = float(dataset.truth["alpha"].var(ddof=0))
    assert 0.5 * settings.between_store_var < empirical_between < 1.8 * settings.between_store_var

    # and the estimator recovers that between-store variance
    assert 0.5 * empirical_between < fit.tau2 < 1.7 * empirical_between


def test_regions_carry_signal(dataset: Dataset, settings: Settings) -> None:
    # region baselines genuinely differ (nested structure is not inert)
    region_means = dataset.truth.groupby("region")["alpha"].mean()
    assert region_means.var(ddof=0) > 0.1 * settings.region_var
