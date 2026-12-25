"""Shared fixtures: one seeded chain, built once and reused across the suite."""

from __future__ import annotations

import pytest

from src.config import Settings
from src.synthetic.generate import Dataset, build_dataset


@pytest.fixture(scope="session")
def settings() -> Settings:
    """The default arena (same values as config/settings.yaml), independent of the file."""
    return Settings()


@pytest.fixture(scope="session")
def dataset(settings: Settings) -> Dataset:
    return build_dataset(settings)
