"""Typed configuration for the arena, loaded from ``config/settings.yaml``.

A single :class:`Settings` object drives the synthetic generator, the estimators,
the notebooks and the Streamlit app, so one file controls the whole experiment.
Any field can be overridden from the environment with the ``MMA_`` prefix.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic_settings import BaseSettings, SettingsConfigDict

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG_PATH = REPO_ROOT / "config" / "settings.yaml"
DATA_DIR = REPO_ROOT / "data"


class Settings(BaseSettings):
    """All parameters of the planted hierarchy and the generated observations."""

    model_config = SettingsConfigDict(env_prefix="MMA_", extra="ignore")

    seed: int = 42

    # hierarchy size
    n_regions: int = 5
    n_stores: int = 200

    # fixed effects
    grand_mean: float = 100.0
    promo_mean_lift: float = 15.0
    promo_rate: float = 0.5

    # variance components, as standard deviations
    region_sd: float = 6.0
    store_sd: float = 11.0
    slope_sd: float = 8.0
    noise_sd: float = 24.0

    # per-store sample sizes (log-normal, clipped) -> heavy imbalance
    size_log_mean: float = 3.912
    size_log_sd: float = 1.15
    size_min: int = 10
    size_max: int = 3000

    # brand-new stores held out for the new-group payoff
    n_new_stores: int = 20
    new_store_size: int = 6

    # --- variances, derived from the standard deviations ---
    @property
    def region_var(self) -> float:
        return self.region_sd**2

    @property
    def store_var(self) -> float:
        return self.store_sd**2

    @property
    def slope_var(self) -> float:
        return self.slope_sd**2

    @property
    def noise_var(self) -> float:
        return self.noise_sd**2

    @property
    def between_store_var(self) -> float:
        """Total planted variance of a store's true baseline (region + store)."""
        return self.region_var + self.store_var


def load_settings(path: Path | str | None = None) -> Settings:
    """Read settings from a YAML file (defaults to ``config/settings.yaml``).

    Fields present in the file are validated; the environment (``MMA_*``) still
    wins, so a notebook can shrink the chain with ``MMA_N_STORES=40`` for a demo.
    """
    config_path = Path(path) if path is not None else DEFAULT_CONFIG_PATH
    data: dict = {}
    if config_path.exists():
        data = yaml.safe_load(config_path.read_text()) or {}
    return Settings(**data)
