"""Mixed Models Arena - an interactive tour of partial pooling.

Run with ``make run`` (``streamlit run app/streamlit_app.py``). Four pieces:
shrinkage explorer, ranking arena, random slopes, and the new-store predictor.
"""

from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.config import load_settings
from src.evaluation.ranking import spearman, top_k_overlap
from src.models.mixedlm import fit_random_slope
from src.pooling.no_pooling import no_pooling
from src.pooling.partial import fit_partial_pooling
from src.pooling.shrinkage import shrinkage_weight
from src.synthetic.generate import build_dataset

PALETTE = {
    "no_pooling": "#E69F00",
    "partial": "#0072B2",
    "truth": "#000000",
    "highlight": "#D55E00",
}


@st.cache_data(show_spinner=False)
def _load():
    settings = load_settings()
    dataset = build_dataset(settings)
    baseline = dataset.visits
    fit = fit_partial_pooling(baseline)
    raw = no_pooling(baseline)
    truth = dataset.truth.set_index("store")["alpha"]
    sizes = dataset.truth.set_index("store")["n"]
    return dataset, fit, raw, truth, sizes


@st.cache_data(show_spinner=True)
def _slope_fit():
    dataset, *_ = _load()
    fit = fit_random_slope(dataset.promo_visits)
    return fit.mean_slope, fit.omega2, fit.sigma2


def shrinkage_explorer() -> None:
    st.header("1 - Shrinkage explorer")
    st.write(
        "Set a store's sample size and raw average and watch its partially pooled "
        "estimate move toward the chain mean. Small stores are pulled hardest."
    )
    _, fit, _, _, _ = _load()
    col1, col2 = st.columns(2)
    n = col1.slider("store sample size (n)", 1, 2000, 25)
    ybar = col2.slider("store raw average KPI", 60.0, 140.0, 125.0)
    weight = float(shrinkage_weight(fit.tau2, fit.sigma2, n))
    estimate = weight * ybar + (1 - weight) * fit.grand_mean

    m1, m2, m3 = st.columns(3)
    m1.metric("weight on own data (w)", f"{weight:.0%}")
    m2.metric("partially pooled estimate", f"{estimate:.1f}")
    m3.metric("pull toward chain mean", f"{ybar - estimate:+.1f}")

    fig = go.Figure()
    fig.add_vline(
        x=fit.grand_mean, line_dash="dash", line_color="grey", annotation_text="chain mean"
    )
    fig.add_trace(
        go.Scatter(
            x=[ybar],
            y=[1],
            mode="markers+text",
            marker={"size": 16, "color": PALETTE["no_pooling"]},
            text=["raw"],
            textposition="top center",
            name="raw average",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=[estimate],
            y=[1],
            mode="markers+text",
            marker={"size": 16, "color": PALETTE["partial"]},
            text=["pooled"],
            textposition="bottom center",
            name="partially pooled",
        )
    )
    fig.add_annotation(
        x=estimate,
        y=1,
        ax=ybar,
        ay=1,
        xref="x",
        yref="y",
        axref="x",
        ayref="y",
        showarrow=True,
        arrowhead=2,
        arrowcolor=PALETTE["highlight"],
    )
    fig.update_layout(
        yaxis={"visible": False, "range": [0.5, 1.5]},
        height=240,
        xaxis_title="KPI",
        showlegend=True,
    )
    st.plotly_chart(fig, use_container_width=True)


def ranking_arena() -> None:
    st.header("2 - Ranking arena")
    st.write(
        "The raw-average leaderboard is a sample-size lottery. Partial pooling reshuffles it toward the truth."
    )
    _, fit, raw, truth, sizes = _load()
    partial = fit.estimates["estimate"]
    k = st.slider("leaderboard size (k)", 5, 40, 20)

    c1, c2 = st.columns(2)
    c1.metric(
        "raw: true top-k recovered",
        f"{top_k_overlap(raw, truth, k)}/{k}",
        f"Spearman {spearman(raw, truth):.3f}",
    )
    c2.metric(
        "partial: true top-k recovered",
        f"{top_k_overlap(partial, truth, k)}/{k}",
        f"Spearman {spearman(partial, truth):.3f}",
    )

    top_raw = raw.sort_values(ascending=False).head(k)
    median = float(sizes.median())
    colors = [
        PALETTE["highlight"] if sizes[s] < median else PALETTE["partial"] for s in top_raw.index
    ]
    fig = go.Figure(
        go.Bar(
            x=top_raw.to_numpy()[::-1],
            y=[f"store {s}" for s in top_raw.index][::-1],
            orientation="h",
            marker_color=colors[::-1],
            text=[f"n={int(sizes[s])}" for s in top_raw.index][::-1],
        )
    )
    fig.update_layout(
        title=f"Raw-average top {k} (orange = smaller than the median store)",
        height=600,
        xaxis_title="raw average KPI",
    )
    st.plotly_chart(fig, use_container_width=True)


def random_slopes() -> None:
    st.header("3 - Random slopes: the promo lift that varies by store")
    st.write(
        "A store's own promo slope is noisy when it has few promo visits. The hierarchy pools it toward the chain-average lift."
    )
    mean_slope, omega2, sigma2 = _slope_fit()
    c1, c2, c3 = st.columns(3)
    true_lift = c1.slider("this store's true lift", 0.0, 35.0, 25.0)
    n = c2.slider("store promo+baseline visits", 4, 1000, 20)
    noisy = c3.slider("store's noisy observed lift", -10.0, 45.0, float(true_lift))

    weight = float(
        shrinkage_weight(omega2, 2 * sigma2, n)
    )  # slope SE ~ 2*sigma^2/n with balanced promo
    pooled = weight * noisy + (1 - weight) * mean_slope
    m1, m2, m3 = st.columns(3)
    m1.metric("chain-average lift", f"{mean_slope:.1f}")
    m2.metric("weight on own slope", f"{weight:.0%}")
    m3.metric("pooled slope estimate", f"{pooled:.1f}")
    st.caption(
        f"True lift for this store is {true_lift:.1f}; the pooled estimate trades the noisy {noisy:.1f} against the chain average."
    )


def new_store() -> None:
    st.header("4 - The new store")
    st.write(
        "A brand-new store has almost no data. The hierarchy still gives a sensible estimate: the chain mean, nudged by whatever little data exists."
    )
    _, fit, _, truth, _ = _load()
    true_kpi = st.slider("the new store's (unknown) true KPI", 70.0, 130.0, 118.0)
    max_n = st.slider("observations collected so far", 0, 60, 6)

    rng = np.random.default_rng(0)
    obs = true_kpi + rng.normal(0, np.sqrt(fit.sigma2), max(max_n, 1))
    counts = list(range(0, max_n + 1))
    ests, bands = [], []
    for n in counts:
        est, se = fit.predict_new(obs[:n] if n else None)
        ests.append(est)
        bands.append(2 * se)

    est_now, se_now = fit.predict_new(obs[:max_n] if max_n else None)
    c1, c2 = st.columns(2)
    c1.metric("current estimate", f"{est_now:.1f}", f"+/-{2 * se_now:.1f} (2 SE)")
    c2.metric("chain-mean fallback (n=0)", f"{fit.grand_mean:.1f}")

    ests_arr = np.array(ests)
    bands_arr = np.array(bands)
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=counts + counts[::-1],
            y=list(ests_arr + bands_arr) + list((ests_arr - bands_arr)[::-1]),
            fill="toself",
            fillcolor="rgba(0,114,178,0.15)",
            line={"color": "rgba(0,0,0,0)"},
            name="+/-2 SE",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=counts, y=ests, mode="lines+markers", line_color=PALETTE["partial"], name="estimate"
        )
    )
    fig.add_hline(
        y=true_kpi, line_dash="dash", line_color=PALETTE["highlight"], annotation_text="true KPI"
    )
    fig.update_layout(height=420, xaxis_title="observations seen", yaxis_title="estimated KPI")
    st.plotly_chart(fig, use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="Mixed Models Arena", page_icon="🏪", layout="wide")
    st.title("🏪 Mixed Models Arena")
    st.caption(
        "Your best-performing store is probably your smallest one. Partial pooling fixes the leaderboard."
    )
    page = st.sidebar.radio(
        "Explore",
        ["Shrinkage explorer", "Ranking arena", "Random slopes", "New store"],
    )
    if page == "Shrinkage explorer":
        shrinkage_explorer()
    elif page == "Ranking arena":
        ranking_arena()
    elif page == "Random slopes":
        random_slopes()
    else:
        new_store()


if __name__ == "__main__":
    main()
