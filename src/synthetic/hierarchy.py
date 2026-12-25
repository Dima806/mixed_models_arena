"""Plant the two-level hierarchy: stores nested in regions, with known truth.

Every piece is drawn from a known distribution, so the true store baseline, the
true per-store promotion lift and the true variance components are all known by
construction. The generator also assigns deliberately *unequal* sample sizes so
the raw-average trap is real.

Generative model for store ``g`` in region ``r(g)``::

    region effect     u_r     ~ N(0, region_sd^2)
    store intercept   b_g     ~ N(0, store_sd^2)
    true baseline     alpha_g = grand_mean + u_{r(g)} + b_g
    true promo lift   s_g     ~ N(promo_mean_lift, slope_sd^2)
    visit outcome     y_gi    = alpha_g + s_g * promo_gi + eps_gi,  eps ~ N(0, noise_sd^2)
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import Settings


@dataclass
class PlantedTruth:
    """The known truth: a store-level table plus the region effects that made it."""

    stores: pd.DataFrame  # columns: store, region, alpha, slope, n
    region_effects: np.ndarray
    settings: Settings

    @property
    def grand_mean(self) -> float:
        return self.settings.grand_mean


def plant_hierarchy(settings: Settings, rng: np.random.Generator | None = None) -> PlantedTruth:
    """Draw region effects, store baselines, store slopes and unequal sample sizes."""
    if rng is None:
        rng = np.random.default_rng(settings.seed)

    region_effects = rng.normal(0.0, settings.region_sd, settings.n_regions)
    store_region = rng.integers(0, settings.n_regions, settings.n_stores)
    store_intercept = rng.normal(0.0, settings.store_sd, settings.n_stores)
    alpha = settings.grand_mean + region_effects[store_region] + store_intercept
    slope = settings.promo_mean_lift + rng.normal(0.0, settings.slope_sd, settings.n_stores)

    raw_sizes = np.exp(rng.normal(settings.size_log_mean, settings.size_log_sd, settings.n_stores))
    sizes = np.clip(np.round(raw_sizes), settings.size_min, settings.size_max).astype(int)

    stores = pd.DataFrame(
        {
            "store": np.arange(settings.n_stores),
            "region": store_region,
            "alpha": alpha,
            "slope": slope,
            "n": sizes,
        }
    )
    return PlantedTruth(stores=stores, region_effects=region_effects, settings=settings)
