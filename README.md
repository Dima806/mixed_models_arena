# mixed_models_arena

### Hierarchical Models 101 — *your best-performing store is probably your smallest one*

A hands-on arena, set in a multi-location retail chain (stores nested in regions), that **plants the
truth** — known store effects and a known store-by-store promotion lift — and then proves, measured
against that planted truth, that the two things every analyst does with grouped data are both wrong:

- **Complete pooling** (one global model) erases the real differences between stores.
- **No pooling** (a model per store) hands your noisiest, smallest locations the wildest estimates — so
  ranking stores by their raw average crowns whichever store simply had the fewest customers and the
  luckiest month.

The fix is a **hierarchical mixed model that partially pools**: it shrinks small-sample flukes toward
the chain average, trusts the big stores, and gives a sensible estimate even for a store that opened
last week. It is the same shrinkage behind **James–Stein** estimation and **ridge** regression, built
here from scratch in free, open-source Python that runs on **2 CPUs with no GPU**.

---

## The result, in one picture

Rank 200 stores by their raw average KPI and the leaderboard fills with tiny stores — **14 of the top
20 are smaller than the median store** (median size of the top 20 is just `n=7`, versus `n=17`
chain-wide). Partial pooling pulls those flukes back toward the chain mean and leaves the flagships
alone:

![Partial pooling pulls small stores to the chain mean; big stores stay put](outputs/figures/02_shrinkage_arrows.png)

Scored against the planted truth, partial pooling beats both instincts — and the win is biggest
exactly where the stakes are highest, the smallest stores:

![Partial pooling recovers the planted truth best](outputs/figures/02_recovery_mse.png)

## Headline numbers (all asserted or demonstrated against planted truth)

| Claim | Result |
|---|---|
| Recover true store KPI (MSE vs truth) | complete **175** · no-pooling **50** · **partial 35** |
| Error for the smallest stores (≤20 visits) | partial pooling cuts the no-pooling error by about **a third** (82 → 55) |
| From-scratch estimator vs `statsmodels` MixedLM | per-store correlation **1.000**, max abs diff **0.88** |
| Variance components / ICC | τ²≈**150**, σ²≈**582**, **ICC ≈ 0.21** (recovered) |
| Promotion lift (random slopes) | mean lift **14.9** (planted 15), ω² **57** (planted 64); slope MSE **267 → 42** |
| Brand-new store (6 visits) | hierarchy MSE **45** vs own-average **67** |
| Real data (Efron–Morris 1970) | shrinkage beats raw averages by **3.5×** |

---

## What's inside

```
src/
  config.py            # typed settings (pydantic) from config/settings.yaml
  synthetic/           # plant the hierarchy + generate visits with UNEQUAL sample sizes
  pooling/             # complete · no-pooling · partial (from-scratch EB) · shrinkage weight
  models/              # statsmodels MixedLM (REML) · variance/ICC · optional Bayesian
  evaluation/          # recovery · ranking · new-group · the arena harness
  visualisation.py     # readable figures + figure/JSON savers
notebooks/             # 01 → 06, the full build-up (see below)
app/streamlit_app.py   # interactive: shrinkage explorer · ranking arena · slopes · new store
tests/                 # recovery asserted against the planted truth (17 tests)
outputs/figures/       # 16 PNGs used by the notebooks and the article
outputs/data/          # every number each notebook shows, saved as JSON
```

### The notebooks

| # | Notebook | What it shows |
|---|---|---|
| 01 | The Two Bad Options | the raw-average leaderboard is a sample-size lottery; both instincts fail |
| 02 | Partial Pooling From Scratch ⭐ | build the shrinkage estimator by hand; it recovers the truth and wins on real data |
| 03 | The Mixed Model and Variance | fit it with MixedLM, confirm the match, read off the ICC |
| 04 | When the Effect Varies | random slopes: the promotion lift that differs by store |
| 05 | New Stores and Honest Rankings | a defensible leaderboard with uncertainty, and a real number for a new store |
| 06 | What To Actually Do | when to pool, partially pool, or not — the ICC is the dial |

---

## Quickstart

Built for a **2-CPU / 8 GB GitHub Codespace**. Everything is synthetic — no data downloads, no API
keys, no GPU.

```bash
make setup        # install uv if needed, sync deps, register the Jupyter kernel
make generate     # write the synthetic chain to data/ (optional; notebooks generate in memory)
make test         # 17 tests, all asserting recovery against the planted truth
make notebooks    # execute all six notebooks in place (< 1 min total)
make run          # launch the Streamlit app
make ci           # sync + lint + test (what CI runs)
```

Run `make help` for the full list of targets.

---

## How the shrinkage works

Each store's estimate is a precision-weighted blend of its own noisy average and the chain average:

```
estimate_g = w_g · ȳ_g + (1 − w_g) · μ        w_g = τ² / (τ² + σ²/n_g)
```

`τ²` is the between-store variance, `σ²` the within-store variance. A small store (small `n_g`) has a
noisy average, so `w_g` is small and its estimate is pulled hard toward the mean; a flagship has
`w_g → 1` and keeps its own data. The **intraclass correlation** `ICC = τ²/(τ²+σ²)` says how different
the stores really are, and therefore how much to pool.

---

## Tech stack

Python 3.11+ · numpy · scipy · pandas · statsmodels (MixedLM/REML) · scikit-learn · matplotlib ·
plotly · streamlit · pydantic. Optional `bayes` extra (bambi · PyMC · arviz) for a Bayesian
cross-check. Managed with [`uv`](https://docs.astral.sh/uv/); linted with `ruff` and type-checked with
`ty`.

---

## Related projects

Part of a series of from-scratch, CPU-only "101s" and "arenas" — complementary and cross-linked:

- **[regularization_101](https://github.com/Dima806/regularization_101)** — Ridge, Lasso, ElasticNet and early stopping from a single overfitting polynomial. *Partial pooling is regularization applied to group effects — the same shrinkage.*
- **[expectation_maximization_101](https://github.com/Dima806/expectation_maximization_101)** — EM from scratch (Gaussian mixtures, latent class, HMMs). *EM / REML is how the variance components here are fit.*
- **[causal_inference_101](https://github.com/Dima806/causal_inference_101)** — why the most accurate predictive model still can't answer "what happens if we change this". *Fixed vs random effects, within vs between.*
- **[prediction_intervals_arena](https://github.com/Dima806/prediction_intervals_arena)** — five ways to put an honest uncertainty range on a prediction, scored on whether the 90% interval really holds 90% of the time. *A group estimate is a range, not a point — see the caterpillar plot.*
- **[marketing_mix_101](https://github.com/Dima806/marketing_mix_101)** — marketing mix modeling from scratch. *A natural next step: partially pooled media effects across regions.*

More at [github.com/Dima806](https://github.com/Dima806).

---

## License

[Apache-2.0](LICENSE).
