"""The three options: complete pooling, no pooling, and partial pooling (from scratch)."""

from src.pooling.complete import complete_pooling
from src.pooling.no_pooling import no_pooling, no_pooling_slopes
from src.pooling.partial import PartialPoolingFit, fit_partial_pooling
from src.pooling.shrinkage import james_stein_estimate, shrinkage_weight

__all__ = [
    "PartialPoolingFit",
    "complete_pooling",
    "fit_partial_pooling",
    "james_stein_estimate",
    "no_pooling",
    "no_pooling_slopes",
    "shrinkage_weight",
]
