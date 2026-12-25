"""Emit visit-level observations with known truth and unequal sample sizes.

Two experiments are drawn from the same planted stores:

* ``visits`` is the core KPI used for the store-performance story (notebooks
  01-03, 05-06): one row per visit, ``sales = alpha + noise``, with no
  promotion involved, so a store's own average estimates its planted ``alpha``
  and the number of rows a store has is exactly the sample size behind that
  average.
* ``promo_visits`` is a separate promotion experiment used only for the random
  slope story (notebook 04): ``sales = alpha + slope * promo + noise``.

Running this module as a script writes both to ``data/`` (CSV + a JSON of the
planted scalars); notebooks and tests usually call :func:`build_dataset` to get
the same data in memory, seeded and instant.
"""

from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import DATA_DIR, Settings, load_settings
from src.synthetic.hierarchy import PlantedTruth, plant_hierarchy


def generate_visits(truth: PlantedTruth, rng: np.random.Generator) -> pd.DataFrame:
    """Core KPI, promotion-free: one row per visit, ``store, region, sales``.

    ``sales = alpha + noise``, so a store's mean sales estimates its planted
    baseline ``alpha`` and the row count is the sample size behind that mean.
    """
    settings = truth.settings
    store_ids = truth.stores["store"].to_numpy()
    regions = truth.stores["region"].to_numpy()
    alphas = truth.stores["alpha"].to_numpy()
    sizes = truth.stores["n"].to_numpy()

    frames: list[pd.DataFrame] = []
    for i in range(len(store_ids)):
        n = int(sizes[i])
        sales = alphas[i] + rng.normal(0.0, settings.noise_sd, n)
        frames.append(
            pd.DataFrame(
                {
                    "store": np.full(n, store_ids[i], dtype=int),
                    "region": np.full(n, regions[i], dtype=int),
                    "sales": sales,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def generate_promo_visits(truth: PlantedTruth, rng: np.random.Generator) -> pd.DataFrame:
    """Promotion experiment: ``store, region, promo, sales`` for the slope story.

    ``sales = alpha + slope * promo + noise``; each store gets the same number of
    visits as in the core KPI, roughly half of them under an active promotion.
    """
    settings = truth.settings
    store_ids = truth.stores["store"].to_numpy()
    regions = truth.stores["region"].to_numpy()
    alphas = truth.stores["alpha"].to_numpy()
    slopes = truth.stores["slope"].to_numpy()
    sizes = truth.stores["n"].to_numpy()

    frames: list[pd.DataFrame] = []
    for i in range(len(store_ids)):
        n = int(sizes[i])
        promo = (rng.random(n) < settings.promo_rate).astype(int)
        sales = alphas[i] + slopes[i] * promo + rng.normal(0.0, settings.noise_sd, n)
        frames.append(
            pd.DataFrame(
                {
                    "store": np.full(n, store_ids[i], dtype=int),
                    "region": np.full(n, regions[i], dtype=int),
                    "promo": promo,
                    "sales": sales,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


@dataclass
class Dataset:
    """A generated chain: core visits, the promo experiment, truth, and settings."""

    visits: pd.DataFrame  # store, region, sales (promotion-free core KPI)
    promo_visits: pd.DataFrame  # store, region, promo, sales (the promotion experiment)
    truth: pd.DataFrame  # store, region, alpha, slope, n
    settings: Settings

    @property
    def grand_mean(self) -> float:
        return float(self.visits["sales"].mean())

    def new_stores(self) -> Dataset:
        """A separate, held-out set of brand-new stores drawn from the same population."""
        return build_new_stores(self.settings)


def build_dataset(settings: Settings | None = None) -> Dataset:
    """Plant the hierarchy and generate both experiments with one seeded RNG."""
    if settings is None:
        settings = load_settings()
    rng = np.random.default_rng(settings.seed)
    truth = plant_hierarchy(settings, rng)
    visits = generate_visits(truth, rng)
    promo_visits = generate_promo_visits(truth, rng)
    return Dataset(visits=visits, promo_visits=promo_visits, truth=truth.stores, settings=settings)


def build_new_stores(settings: Settings) -> Dataset:
    """Generate brand-new stores (small ``n``) from the same population, for NB05."""
    rng = np.random.default_rng(settings.seed + 1)
    region = rng.integers(0, settings.n_regions, settings.n_new_stores)
    region_effects = rng.normal(0.0, settings.region_sd, settings.n_regions)
    alpha = (
        settings.grand_mean
        + region_effects[region]
        + rng.normal(0.0, settings.store_sd, settings.n_new_stores)
    )
    slope = settings.promo_mean_lift + rng.normal(0.0, settings.slope_sd, settings.n_new_stores)
    ids = np.arange(settings.n_stores, settings.n_stores + settings.n_new_stores)
    sizes = np.full(settings.n_new_stores, settings.new_store_size, dtype=int)
    stores = pd.DataFrame(
        {"store": ids, "region": region, "alpha": alpha, "slope": slope, "n": sizes}
    )
    truth = PlantedTruth(stores=stores, region_effects=region_effects, settings=settings)
    visits = generate_visits(truth, rng)
    promo_visits = generate_promo_visits(truth, rng)
    return Dataset(visits=visits, promo_visits=promo_visits, truth=stores, settings=settings)


def main() -> None:
    """Generate the chain and write it to ``data/`` (run by ``make generate``)."""
    settings = load_settings()
    dataset = build_dataset(settings)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    dataset.visits.to_csv(DATA_DIR / "visits.csv", index=False)
    dataset.promo_visits.to_csv(DATA_DIR / "promo_visits.csv", index=False)
    dataset.truth.to_csv(DATA_DIR / "stores_truth.csv", index=False)

    meta = {
        "seed": settings.seed,
        "n_regions": settings.n_regions,
        "n_stores": settings.n_stores,
        "n_visits": int(len(dataset.visits)),
        "n_promo_visits": int(len(dataset.promo_visits)),
        "grand_mean": settings.grand_mean,
        "promo_mean_lift": settings.promo_mean_lift,
        "region_sd": settings.region_sd,
        "store_sd": settings.store_sd,
        "slope_sd": settings.slope_sd,
        "noise_sd": settings.noise_sd,
        "size_min": int(dataset.truth["n"].min()),
        "size_median": int(dataset.truth["n"].median()),
        "size_max": int(dataset.truth["n"].max()),
    }
    (DATA_DIR / "meta.json").write_text(json.dumps(meta, indent=2))

    print(
        f"Generated {meta['n_visits']:,} core visits (+{meta['n_promo_visits']:,} promo) "
        f"across {settings.n_stores} stores in {settings.n_regions} regions.\n"
        f"  store sizes: min {meta['size_min']}, median {meta['size_median']}, "
        f"max {meta['size_max']}\n"
        f"  written to {DATA_DIR}/ (visits.csv, promo_visits.csv, stores_truth.csv, meta.json)"
    )


if __name__ == "__main__":
    main()
