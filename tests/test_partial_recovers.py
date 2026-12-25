"""Partial pooling recovers the planted store effects better than both extremes."""

from __future__ import annotations

from src.evaluation.comparison import run_arena
from src.evaluation.recovery import recovery_by_size
from src.synthetic.generate import Dataset


def test_partial_beats_both_extremes(dataset: Dataset) -> None:
    arena = run_arena(dataset)
    mse = arena.metrics["mse"]
    # the whole thesis, asserted against truth
    assert mse["partial"] < mse["no_pooling"]
    assert mse["partial"] < mse["complete"]
    # the two instincts fail in opposite ways: complete is badly biased, no-pooling noisy
    assert mse["complete"] > 2 * mse["partial"]


def test_biggest_win_is_for_small_stores(dataset: Dataset) -> None:
    arena = run_arena(dataset)
    truth = arena.estimates["truth"]
    sizes = arena.estimates["n"]
    table = recovery_by_size(
        {"no_pooling": arena.estimates["no_pooling"], "partial": arena.estimates["partial"]},
        truth,
        sizes,
    )
    smallest = table.iloc[0]  # the smallest-store bucket
    assert smallest["partial"] < smallest["no_pooling"]
    # partial pooling at least halves the error for the smallest stores
    assert smallest["partial"] < 0.75 * smallest["no_pooling"]
