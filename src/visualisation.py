"""Plotting and output helpers: readable, colourblind-safe figures saved as PNG,
plus a JSON saver so every number a notebook shows is also written to disk.

All figures use the Okabe-Ito palette, large fonts and 150 dpi so they stay legible
when dropped straight into an article. Call :func:`set_plot_style` once per notebook.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from src.config import REPO_ROOT

FIGURE_DIR = REPO_ROOT / "outputs" / "figures"
DATA_OUT_DIR = REPO_ROOT / "outputs" / "data"

# Okabe-Ito colourblind-safe palette, mapped to the arena's recurring roles.
PALETTE = {
    "truth": "#000000",
    "complete": "#56B4E9",  # sky blue
    "no_pooling": "#E69F00",  # orange
    "partial": "#0072B2",  # deep blue
    "highlight": "#D55E00",  # vermillion (small-store flukes)
    "accent": "#009E73",  # green
    "muted": "#999999",
}


def set_plot_style() -> None:
    """Apply a clean, high-contrast, legible matplotlib style."""
    plt.rcParams.update(
        {
            "figure.figsize": (8.5, 5.2),
            "figure.dpi": 120,
            "savefig.dpi": 150,
            "savefig.bbox": "tight",
            "font.size": 13,
            "axes.titlesize": 15,
            "axes.titleweight": "bold",
            "axes.labelsize": 13,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 11,
            "legend.frameon": False,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.alpha": 0.25,
            "axes.axisbelow": True,
        }
    )


def save_figure(fig: Figure, name: str) -> Path:
    """Save ``fig`` as ``outputs/figures/{name}.png`` and return the path."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    path = FIGURE_DIR / f"{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    return path


def _to_jsonable(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _to_jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_jsonable(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return _to_jsonable(obj.reset_index().to_dict(orient="records"))
    if isinstance(obj, pd.Series):
        return _to_jsonable(obj.to_dict())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating,)):
        return float(obj)
    if isinstance(obj, np.ndarray):
        return _to_jsonable(obj.tolist())
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj


def save_json(obj: Any, name: str) -> Path:
    """Save a dict / Series / DataFrame of results as ``outputs/data/{name}.json``."""
    DATA_OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_OUT_DIR / f"{name}.json"
    path.write_text(json.dumps(_to_jsonable(obj), indent=2))
    return path


# --------------------------------------------------------------------------- plots


def plot_mean_vs_size(ybar: pd.Series, sizes: pd.Series, grand_mean: float, title: str) -> Figure:
    """Raw store average vs sample size: a funnel that fans out for small stores."""
    fig, ax = plt.subplots()
    ax.scatter(
        sizes, ybar, s=28, alpha=0.7, color=PALETTE["no_pooling"], edgecolor="white", linewidth=0.5
    )
    ax.axhline(grand_mean, color=PALETTE["muted"], linestyle="--", label="chain average")
    ax.set_xscale("log")
    ax.set_xlabel("store sample size  (log scale)")
    ax.set_ylabel("raw average KPI")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return fig


def plot_leaderboard(
    ybar: pd.Series, sizes: pd.Series, truth: pd.Series, k: int, title: str
) -> Figure:
    """Top-``k`` raw-average leaderboard, each bar coloured and labelled by sample size."""
    top = ybar.sort_values(ascending=False).head(k)
    median_size = float(sizes.median())
    small = sizes.reindex(top.index) < median_size
    colors = [PALETTE["highlight"] if s else PALETTE["partial"] for s in small]
    fig, ax = plt.subplots(figsize=(8.5, 6.5))
    y = np.arange(len(top))[::-1]
    ax.barh(y, top.to_numpy(), color=colors)
    for yi, store in zip(y.tolist(), top.index, strict=False):
        ax.text(
            float(top[store]) + 0.3,
            float(yi),
            f"n={int(sizes[store])}",
            va="center",
            fontsize=9,
            color=PALETTE["highlight"] if sizes[store] < median_size else PALETTE["muted"],
        )
    ax.set_yticks(y)
    ax.set_yticklabels([f"store {s}" for s in top.index], fontsize=9)
    ax.set_ylim(-0.6, len(top) - 0.4)
    ax.set_xlabel("raw average KPI")
    ax.set_title(title)
    ax.set_xlim(right=top.max() + 6)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["highlight"]),
        plt.Rectangle((0, 0), 1, 1, color=PALETTE["partial"]),
    ]
    ax.legend(
        handles,
        ["smaller than median store", "larger than median"],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.08),
        ncol=2,
    )
    return fig


def plot_weight_curve(
    tau2: float, sigma2: float, n_max: int, highlights: dict[int, str] | None = None
) -> Figure:
    """The shrinkage weight ``w(n) = tau^2 / (tau^2 + sigma^2/n)`` as a function of ``n``."""
    n = np.arange(1, n_max + 1)
    w = tau2 / (tau2 + sigma2 / n)
    fig, ax = plt.subplots()
    ax.plot(n, w, color=PALETTE["partial"], linewidth=2.5)
    ax.axhline(1.0, color=PALETTE["muted"], linestyle=":", linewidth=1)
    if highlights:
        for n_val, label in highlights.items():
            w_val = tau2 / (tau2 + sigma2 / n_val)
            ax.scatter([n_val], [w_val], color=PALETTE["highlight"], zorder=5, s=60)
            to_right = n_val < n_max * 0.3
            ax.annotate(
                f"{label}\nn={n_val}, keep {w_val:.0%}",
                (n_val, w_val),
                textcoords="offset points",
                xytext=(12, -8) if to_right else (-12, -28),
                ha="left" if to_right else "right",
                va="top",
                fontsize=10,
            )
    ax.set_xscale("log")
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("store sample size n  (log scale)")
    ax.set_ylabel("weight on the store's own average  w")
    ax.set_title("How much of its own average each store keeps")
    return fig


def plot_shrinkage(
    ybar: pd.Series, estimate: pd.Series, sizes: pd.Series, grand_mean: float, title: str
) -> Figure:
    """Arrows from each raw average to its partially pooled estimate, placed by size."""
    fig, ax = plt.subplots()
    order = sizes.reindex(ybar.index)
    for store in ybar.index:
        ax.annotate(
            "",
            xy=(estimate[store], order[store]),
            xytext=(ybar[store], order[store]),
            arrowprops={"arrowstyle": "->", "color": PALETTE["muted"], "alpha": 0.5, "lw": 0.8},
        )
    ax.scatter(ybar, order, s=22, color=PALETTE["no_pooling"], label="raw average", zorder=3)
    ax.scatter(estimate, order, s=22, color=PALETTE["partial"], label="partially pooled", zorder=3)
    ax.axvline(grand_mean, color=PALETTE["muted"], linestyle="--", label="chain average")
    ax.set_yscale("log")
    ax.set_xlabel("estimated store KPI")
    ax.set_ylabel("store sample size  (log scale)")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return fig


def plot_estimate_vs_truth(
    estimate: pd.Series,
    truth: pd.Series,
    sizes: pd.Series,
    title: str,
    xlabel: str = "true store KPI (planted)",
    ylabel: str = "estimated store KPI",
) -> Figure:
    """Estimate vs planted truth; points on the diagonal are perfectly recovered."""
    aligned = estimate.reindex(truth.index)
    fig, ax = plt.subplots()
    sc = ax.scatter(
        truth,
        aligned,
        c=np.log10(sizes.reindex(truth.index)),
        cmap="viridis",
        s=34,
        alpha=0.85,
        edgecolor="white",
        linewidth=0.4,
    )
    lo = float(min(truth.min(), aligned.min()))
    hi = float(max(truth.max(), aligned.max()))
    ax.plot(
        [lo, hi], [lo, hi], color=PALETTE["highlight"], linestyle="--", label="perfect recovery"
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(loc="upper left")
    cbar = fig.colorbar(sc, ax=ax)
    cbar.set_label("log10(sample size)")
    return fig


def plot_mse_bars(
    values: dict[str, float], title: str, ylabel: str = "MSE vs planted truth"
) -> Figure:
    """A small bar chart comparing error across strategies, with value labels."""
    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    names = list(values)
    heights = [values[k] for k in names]
    colors = [PALETTE.get(k, PALETTE["accent"]) for k in names]
    bars = ax.bar(names, heights, color=colors)
    ax.bar_label(bars, fmt="%.1f", padding=3, fontsize=11)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.margins(y=0.15)
    return fig


def plot_caterpillar(
    estimate: pd.Series, se: pd.Series, truth: pd.Series, title: str, max_points: int = 60
) -> Figure:
    """Caterpillar plot: each store's partially pooled estimate with a +/-2 SE interval,
    ordered by estimate, with the planted truth overlaid."""
    order = estimate.reindex(truth.index).sort_values()
    if len(order) > max_points:
        step = len(order) // max_points
        order = order.iloc[::step]
    ids = order.index
    y = np.arange(len(ids))
    est = estimate.reindex(ids)
    err = 2.0 * se.reindex(ids)
    fig, ax = plt.subplots(figsize=(7.5, 8.5))
    ax.errorbar(
        est.to_numpy(),
        y,
        xerr=err.to_numpy(),
        fmt="o",
        ms=4,
        color=PALETTE["partial"],
        ecolor=PALETTE["muted"],
        elinewidth=1,
        capsize=2,
        label="partial pool  +/-2 SE",
    )
    ax.scatter(
        truth.reindex(ids).to_numpy(),
        y,
        color=PALETTE["highlight"],
        s=18,
        zorder=5,
        label="planted truth",
    )
    ax.set_yticks([])
    ax.set_xlabel("store KPI")
    ax.set_ylabel("stores, ordered by estimate")
    ax.set_title(title)
    ax.legend(loc="lower right")
    return fig


def plot_rank_change(
    raw: pd.Series, partial: pd.Series, truth: pd.Series, k: int, title: str
) -> Figure:
    """Spearman-to-truth and true top-``k`` hits for raw vs partial, as paired bars."""
    from src.evaluation.ranking import spearman, top_k_overlap

    strategies = {"raw average": raw, "partial pool": partial}
    sp = [spearman(s, truth) for s in strategies.values()]
    hits = [top_k_overlap(s, truth, k=k) for s in strategies.values()]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.8))
    b1 = ax1.bar(list(strategies), sp, color=[PALETTE["no_pooling"], PALETTE["partial"]])
    ax1.bar_label(b1, fmt="%.3f", padding=3)
    ax1.set_ylim(0, 1.0)
    ax1.set_title("Rank correlation with truth")
    ax1.set_ylabel("Spearman rho")
    b2 = ax2.bar(list(strategies), hits, color=[PALETTE["no_pooling"], PALETTE["partial"]])
    ax2.bar_label(b2, fmt="%d", padding=3)
    ax2.set_title(f"True top-{k} stores recovered")
    ax2.set_ylabel(f"hits (out of {k})")
    ax2.set_ylim(0, k)
    fig.suptitle(title, fontsize=15, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    return fig


def plot_variance_components(tau2: float, sigma2: float, title: str) -> Figure:
    """Stacked between/within variance with the ICC called out."""
    total = tau2 + sigma2
    icc_val = tau2 / total if total else 0.0
    fig, ax = plt.subplots(figsize=(5.2, 5.4))
    ax.bar(
        ["variation"], [tau2], color=PALETTE["partial"], label=f"between stores  tau^2={tau2:.0f}"
    )
    ax.bar(
        ["variation"],
        [sigma2],
        bottom=[tau2],
        color=PALETTE["no_pooling"],
        label=f"within stores  sigma^2={sigma2:.0f}",
    )
    ax.annotate(
        f"ICC = {icc_val:.2f}\n({icc_val:.0%} of variation\nis between stores)",
        xy=(0, tau2 / 2),
        xytext=(0.6, total * 0.55),
        fontsize=12,
        arrowprops={"arrowstyle": "->", "color": PALETTE["truth"]},
    )
    ax.set_ylabel("variance")
    ax.set_title(title)
    ax.set_xlim(-0.8, 1.6)
    ax.set_ylim(0, total * 1.2)  # headroom so the legend clears the bar
    ax.legend(loc="upper right")
    return fig


def plot_slope_shrinkage(
    ols: pd.Series, pooled: pd.Series, sizes: pd.Series, mean_lift: float, title: str
) -> Figure:
    """Per-store OLS promo slopes (noisy, small-n extreme) vs partially pooled slopes."""
    order = sizes.reindex(pooled.index)
    fig, ax = plt.subplots()
    ax.scatter(
        order,
        ols.reindex(pooled.index),
        s=26,
        color=PALETTE["no_pooling"],
        alpha=0.6,
        label="per-store OLS slope",
    )
    ax.scatter(
        order, pooled, s=26, color=PALETTE["partial"], alpha=0.8, label="partially pooled slope"
    )
    ax.axhline(
        mean_lift, color=PALETTE["muted"], linestyle="--", label=f"average lift = {mean_lift:.1f}"
    )
    ax.set_xscale("log")
    ax.set_xlabel("store sample size  (log scale)")
    ax.set_ylabel("estimated promo lift")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return fig


def plot_new_store_convergence(
    counts: list[int],
    estimates: list[float],
    ses: list[float],
    truth: float,
    grand_mean: float,
    title: str,
) -> Figure:
    """A new store's estimate and +/-2 SE band as its first observations arrive."""
    counts_arr = np.asarray(counts, dtype=float)
    est = np.asarray(estimates, dtype=float)
    band = 2.0 * np.asarray(ses, dtype=float)
    fig, ax = plt.subplots()
    ax.fill_between(
        counts_arr, est - band, est + band, color=PALETTE["partial"], alpha=0.18, label="+/-2 SE"
    )
    ax.plot(
        counts_arr, est, color=PALETTE["partial"], marker="o", ms=4, label="partial-pool estimate"
    )
    ax.axhline(truth, color=PALETTE["highlight"], linestyle="--", label="true store KPI")
    ax.axhline(
        grand_mean, color=PALETTE["muted"], linestyle=":", label="chain average (n=0 guess)"
    )
    ax.set_xlabel("observations seen from the new store")
    ax.set_ylabel("estimated store KPI")
    ax.set_title(title)
    ax.legend(loc="upper right")
    return fig
