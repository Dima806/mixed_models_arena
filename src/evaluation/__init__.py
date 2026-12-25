"""Score every strategy against the planted truth: recovery, ranking, new groups."""

from src.evaluation.comparison import ArenaResult, run_arena
from src.evaluation.new_group import naive_new_stores, predict_new_stores
from src.evaluation.ranking import false_top_k, rank_comparison, spearman, top_k_overlap
from src.evaluation.recovery import mae, mse, recovery_by_size

__all__ = [
    "ArenaResult",
    "false_top_k",
    "mae",
    "mse",
    "naive_new_stores",
    "predict_new_stores",
    "rank_comparison",
    "recovery_by_size",
    "run_arena",
    "spearman",
    "top_k_overlap",
]
