# CLAUDE.md — mixed_models_arena

Guidance for Claude Code (and humans) working in this repo. Read before editing. Keep it current when structure or invariants change.

---

## 1. What this is

**Hierarchical / mixed / multilevel models arena** on a **planted-truth** synthetic retail chain: **stores nested in regions**. An educational "101" portfolio project — 6 Jupyter notebooks, a `src/` library, and a Streamlit app — all runnable on a **2-CPU / 8 GB GitHub Codespace, no GPU**.

**The thesis (never lose this thread):**
With grouped data you have three choices, and the two instinctive ones are traps:

- **Complete pooling** (one global model, ignore the groups) → erases the real between-store differences the business is asking about.
- **No pooling** (a separate model per store) → overfits small stores; their estimates swing wildly on a handful of rows.
- **Partial pooling** (a mixed model) → the fix. Each store's estimate is a precision-weighted blend of its own average and the chain average; small/uncertain stores are pulled hard toward the center, big well-measured stores barely move.

**The hook:** ranking stores by their **raw average KPI is a sample-size lottery** — because a group mean's variance scales as `σ²/n`, the top and bottom of the leaderboard are dominated by the *smallest* stores, by luck, not quality. "Your best-performing store is probably your smallest one." Partial pooling reshuffles that leaderboard into one that matches the planted truth, and gives a sensible estimate even for a store that opened last week.

**Why synthetic:** the whole project depends on *knowing* each store's true effect and true promotion lift so pooling strategies can be scored against truth — something no real chain's data gives you (you only ever see the noisy sample).

**This is the same shrinkage** behind James–Stein / Efron–Morris estimation and ridge regression. Partial pooling = regularization applied to group effects.

---

## 2. Golden rules (non-negotiable)

1. **Everything synthetic, open-source, CPU-only.** No external data (the one exception: the optional, freely redistributable Efron–Morris baseball example). **No API calls, no keys, no GPU, no network at runtime.**
2. **The truth is planted and everything is scored against it.** When you add a model or estimator, add an assertion that it recovers the planted quantity (effects, variance components, slopes, rankings) within tolerance. Demonstrations that "look right" are not enough where the PRD says *asserted*.
3. **Partial pooling is the showpiece, built from scratch** in `src/pooling/partial.py` — do not replace the hand-built empirical-Bayes estimator with a library call. The library (`statsmodels` MixedLM) exists to *validate* the from-scratch version, not to stand in for it.
4. **Everything is seeded and fast.** Each notebook must run in **< 4 minutes** on 2 cores. Keep the synthetic chain to a few hundred stores and a few thousand rows per experiment (currently 200 stores, ~7k core visits, median ~17 per store).
5. **Keep the build-up order intact** (notebooks 01→06, see §9). The payoff depends on the reader meeting the two bad options *before* the fix.
6. **Don't over-shrink the message.** Shrinkage is set by the *estimated* between-group variance; genuinely different, well-measured groups keep their distinctiveness. The ICC is the signal for how much pooling the data supports.

---

## 3. Stack & environment

- **Python 3.11+**. Package/venv manager: **`uv`**. Dev loop driven by the **Makefile**.
- **Core deps:** `numpy`, `scipy`, `pandas`, `statsmodels` (MixedLM / REML), `scikit-learn`, `matplotlib`, `plotly`, `streamlit`, `pydantic`, `pydantic-settings`, `pyyaml`.
- **Dev deps:** `pytest`, `pytest-cov`, `ruff`, `ty`, `jupyter`, `ipykernel`, `nbconvert`, `nbclient`.
- **Optional `bayes` extra:** `bambi`, `pymc`, `arviz` — Bayesian cross-check + full posteriors. Keep these models small so they stay CPU-friendly. Nothing in the core path may *require* the `bayes` extra; import it lazily and guard it.
- **Linters/type checker:** `ruff` (format + lint) and `ty` (Astral's type checker, run on `src/`). Line length 99; `E501` is ignored (lint doesn't fail on long lines, formatter still targets 99).
- **Resolved versions (the Codespace, Dec 2025):** the `>=` floors resolve high — Python **3.14**, numpy **2.5**, pandas **3.1**, statsmodels **0.15**. Write for **pandas 3.x / numpy 2.x** (no `np.NaN`/`np.product`, no `DataFrame.append`; pass `observed=`/`include_groups=` where pandas now requires it; prefer numpy for scalar reductions where `ty` can't see a pandas `.sum()` is scalar).

Config lives in `config/settings.yaml` and is loaded through `src/config.py` (pydantic-settings): number of stores/regions, effect SDs, the sample-size distribution, the promo-slope SD, and seeds. **Don't hardcode these in modules or notebooks — read them from config** so a single file controls the whole arena.

---

## 4. Repository structure

```
src/
  config.py              # pydantic-settings loader for config/settings.yaml
  synthetic/
    hierarchy.py         # PLANTED: chain mean + region effects + store intercepts ~ N(0, τ²)
                         #          + store promo slopes ~ N(·, ω²) + within-store noise σ²
    generate.py          # Dataset: visits (promo-free core) + promo_visits (slope experiment);
                         #          build_dataset()/new_stores(); writes data/ via `main()`
  pooling/
    complete.py          # one global model (ignores store labels)
    no_pooling.py        # per-store raw mean (no_pooling) + per-store OLS slope (no_pooling_slopes)
    partial.py           # FROM SCRATCH empirical-Bayes random-intercept shrinkage  ← showpiece
    shrinkage.py         # the shrinkage weight; the James-Stein / ridge connection
  models/
    mixedlm.py           # statsmodels MixedLM: random intercept, then random slope (REML)
    variance.py          # variance components + intraclass correlation (ICC)
    bayes.py             # OPTIONAL bambi/PyMC cross-check (guarded import)
  evaluation/
    recovery.py          # estimated vs planted store effects, broken out by sample size
    ranking.py           # honest ranking vs raw-average ranking vs the truth
    new_group.py         # prediction for held-out and brand-new stores
    comparison.py        # arena harness across pooling strategies
  visualisation.py       # plot functions (shrinkage, caterpillar, ranking, ...) + set_plot_style,
                         # save_figure (PNG), save_json; Okabe-Ito palette, 150 dpi, readable fonts

notebooks/   01_the_two_bad_options · 02_partial_pooling_from_scratch · 03_the_mixed_model_and_variance
             · 04_when_the_effect_varies · 05_new_stores_and_honest_rankings · 06_what_to_actually_do
app/streamlit_app.py     # shrinkage explorer · ranking arena · random slopes · new store
config/settings.yaml     # the single source of arena parameters
tests/                   # see §8 — assertions against planted truth (17 tests)
data/                    # generated chain (make generate); gitignored build artifact (reproducible)
outputs/figures/         # exported PNGs  (committed; the README embeds some)
outputs/data/            # every number each notebook shows, saved as JSON (committed)
```

**Dependency direction:** `synthetic → pooling / models → evaluation → visualisation`. Notebooks and the app consume `src/`; `src/` never imports from notebooks or the app. Keep plotting in `visualisation.py` / the notebooks, not inside estimators.

**The two experiments (important):** the store-performance story (NB 01–03, 05–06, and the arena harness) runs on `dataset.visits`, the **promotion-free core KPI** where `sales = alpha + noise`, so a store's mean `sales` estimates its planted `alpha` and its **row count is exactly the sample size behind that mean** (no subsetting — this keeps the shrinkage weight shown in a figure equal to the weight the fit actually uses). The separate `dataset.promo_visits` (`sales = alpha + slope*promo + noise`) is used only for the random-slope story (NB 04); each store has the same number of rows in both. `dataset.new_stores()` is a separate held-out population (seed + 1) for NB 05. There is no `baseline()` method and no promo/no-promo split any more.

> Note: `src` is used as a top-level importable package (`python -m src.synthetic.generate`, `import src...`), **not** an installed distribution — see `[tool.uv] package = false` in `pyproject.toml`. Notebooks run from `notebooks/` (nbconvert sets cwd there), so they must put the repo root on `sys.path` before `import src`.

---

## 5. The core math (quick reference)

- **Three options:** complete pooling (all groups identical) · no pooling (all groups unrelated) · partial pooling (groups drawn from a common distribution).
- **Raw-average trap:** `Var(ȳ_g) ≈ σ²/n_g` → small groups occupy the extremes by luck. The apparent "best store" is the smallest.
- **Shrinkage estimate:**

  ```
  effect_g = w_g · ȳ_g + (1 − w_g) · μ_global
  w_g = τ² / (τ² + σ²/n_g)
  ```

  Small `n_g` → small `w_g` → shrink **hard** toward the global mean. Large `n_g` → `w_g → 1` → stay at own data.
- **Variance components:** `τ²` (between-store), `σ²` (within-store). **ICC = τ² / (τ² + σ²)** = how different the groups really are = the decision signal for how much pooling to do.
- **Random slopes:** the promotion lift varies by store (`~ N(·, ω²)`); pool the slopes too — average lift + store-to-store variation, slopes partially pooled.
- **New group:** `estimate = μ_global + shrinkage`, with an honest interval, available *immediately* (no per-store fit is even possible with ~no data).
- Variances are fit by **REML / EM**. Fixed vs random effects distinction matters (within vs between).

---

## 6. Commands (Makefile)

Use the Makefile; don't invent ad-hoc `uv run` incantations in docs.

| Command | Does |
|---|---|
| `make setup` | First-time: install `uv` if missing, `uv sync --all-extras`, register the Jupyter kernel |
| `make sync` | Re-sync deps (`uv sync --all-extras`) |
| `make generate` | Generate the synthetic chain into `data/` (`python -m src.synthetic.generate`) |
| `make lint` | `format` + `check` + `typecheck` |
| `make format` / `make check` / `make typecheck` | `ruff format` · `ruff check --fix` · `ty check src/` |
| `make test` / `make test-cov` | `pytest` · pytest with coverage over `src` |
| `make notebooks` | Execute all `notebooks/0*.ipynb` **in place** (nbconvert `--inplace`, 240 s each); embeds outputs and (re)writes the PNGs/JSON. Set `MMA_RUN_BAYES=1` to run NB 03's optional Bayesian cell |
| `make run` | Streamlit app on port 8501 |
| `make lab` | JupyterLab |
| `make clean` / `make reset` | Remove caches · also remove `.venv` |
| `make ci` | `sync` + `lint` + `test` (what CI runs) |
| `make dev` | `lint` + `test` (fast local loop) |

**Before declaring work done:** `make lint` and `make test` must both pass with **zero errors**.

---

## 7. Coding conventions

- **Ruff** governs style: line length 99, rules `E,F,W,I,UP,N,B,A,SIM,PTH` (`E501` ignored). Run `make format` then `make check`; don't fight the formatter.
- **`ty`** must pass on `src/`. Add type hints to public functions; prefer explicit `numpy`/`pandas` types where it clarifies shapes.
- Prefer `pathlib` over `os.path` (the `PTH` rule enforces this).
- Keep functions pure and seeded: estimators take data + params and return estimates; no hidden global state, no reading files except through `src/config.py` / `generate.py`.
- Name things in the domain language: `store`, `region`, `tau2`, `sigma2`, `omega2`, `icc`, `shrinkage_weight`, `planted_*` vs `estimated_*`. Keep *planted* vs *estimated* unambiguous everywhere.
- **Figures & numbers from notebooks:** always `viz.save_figure(fig, "<nb>_<name>")` (PNG → `outputs/figures/`) and `viz.save_json({...}, "<nb>_results")` (→ `outputs/data/`). Call `viz.set_plot_style()` once per notebook; every figure needs a title and axis labels and must be legible at 150 dpi — **view the PNG and fix overlaps** (legends, annotations). **Total image budget: ≤ 19 PNGs** (currently 16). Notebook cell pattern: `fig = viz.plot_...(...); _ = viz.save_figure(fig, "...")`.
- **Notebook preamble:** nbconvert runs from `notebooks/`, so each notebook's first cell walks up to the repo root and puts it on `sys.path` before `import src`.
- **No network, no secrets, no PII.** This project never needs them.

---

## 8. Testing philosophy

Tests assert recovery **against the planted truth** — that's the point of the arena. Required coverage (per PRD §4.1 / §8):

- `test_generate.py` — the hierarchy links up (stores nest in regions); planted variance components are recoverable.
- `test_shrinkage.py` — the shrinkage weight matches `τ²/(τ²+σ²/n)` and shrinks small stores more (**asserted**).
- `test_partial_recovers.py` — partial pooling recovers planted store effects **better than both** complete and no pooling (asserted).
- `test_mixedlm.py` — statsmodels MixedLM matches the from-scratch random-intercept fit (asserted, within tolerance).
- `test_random_slope.py` — planted store-specific promo slopes are recovered (asserted).
- `test_new_group.py` — new-store prediction is `global + shrinkage` and beats any no-pooling attempt (asserted).

Keep tolerances tied to the seeded config so tests are deterministic. A new estimator or claim ⇒ a new assertion against truth.

---

## 9. Notebooks (build-up — keep the order)

1. **01 The Two Bad Options** — plant the chain, rank by raw average (leaderboard dominated by small stores, checked vs truth), fit complete pooling (differences erased) and no pooling (small stores wild). Both instincts fail, measured.
2. **02 Partial Pooling From Scratch** *(showpiece)* — build the empirical-Bayes shrinkage estimator, show the weight formula, watch estimates move toward the chain mean by sample size, confirm recovery beats both extremes. Draw the James–Stein / ridge connection.
3. **03 The Mixed Model and Variance** — fit random-intercept MixedLM, validate against the from-scratch estimator, read off variance components + ICC.
4. **04 When the Effect Varies (Random Slopes)** — plant a store-varying promo lift, fit a random-slope model, recover average lift + store-to-store variation with slopes partially pooled.
5. **05 New Stores and Honest Rankings** *(payoff)* — predict a brand-new store (global + shrinkage, honest interval) beating per-store/naive; replace the raw-average leaderboard with a caterpillar-plot ranking carrying uncertainty; quantify the improvement.
6. **06 What To Actually Do** — the honest framework: when to pool / partially pool / not; nested vs crossed; ICC as the decision signal; frequentist vs Bayesian; pitfalls (too few groups, convergence, fixed-when-should-be-random). Cross-links to the sibling projects.

Each notebook: **< 4 min** (all six run in ~1 min total), seeded, and self-contained — they build the chain **in memory** via `build_dataset(load_settings())`, so `make generate` is not a prerequisite. `make notebooks` executes them **in place**, embedding outputs for GitHub rendering and (re)writing `outputs/figures/*.png` + `outputs/data/*.json`. Each notebook saves its figures and a `<nb>_results.json`; keep the total at **≤ 19 PNGs**.

---

## 10. Streamlit app (`app/streamlit_app.py`)

Four interactive pieces, all driven by `src/`: (1) **Shrinkage explorer** — set a store's `n` and raw average, watch the pooled estimate and weight move; (2) **Ranking arena** — raw-average vs partially pooled leaderboard vs truth, small-sample flukes highlighted; (3) **Random slopes** — set a store's true lift and `n`, see the pooled slope + uncertainty; (4) **New store** — estimate expected KPI + interval as you add the first few observations. No secrets, no external calls.

---

## 11. Invariants to preserve (success criteria)

Changes must keep all of these true (asserted where noted, otherwise demonstrated in a notebook):

- Hierarchy integrity: stores nest in regions; planted variance components recoverable. *(asserted)*
- Raw-average trap is real: small stores dominate the raw-average extremes; ranking mismatches truth. *(demonstrated)*
- Shrinkage weight correct and shrinks small stores more. *(asserted)*
- Partial pooling recovers planted effects better than complete and no pooling. *(asserted)*
- MixedLM matches the from-scratch random-intercept fit. *(asserted)*
- Variance components + ICC recovered within tolerance. *(demonstrated)*
- Store-specific promotion slopes recovered. *(asserted)*
- New store predicted as `global + shrinkage`, beating any per-store attempt. *(asserted)*
- Partially pooled ranking closer to truth than raw-average ranking. *(demonstrated)*
- Optional: Bayesian estimates agree with the frequentist fit; shrinkage beats raw averages on Efron–Morris.
- All synthetic / open-source / CPU / no-GPU; every notebook < 4 min; `make lint` and `make test` pass clean.

---

## 12. Sibling projects (cross-link, don't duplicate)

Part of the Dima806 "101" family — complementary, cross-linked, non-overlapping:

- **`regularization_101`** — partial pooling *is* regularization on group effects (the shrinkage).
- **`expectation_maximization_101`** — EM/REML is *how* the variance components are fit.
- **`causal_inference_101`** — fixed vs random effects, within vs between.
- **`prediction_intervals_arena`** — a group estimate is a range, not a point.
- **`marketing_mix_101`** — a future extension: partially pooled media effects across regions.

This project owns: the hierarchy, the shrinkage-for-ranking result, and the mixed-model workflow. The README links all of these (URLs confirmed via `gh api users/Dima806/repos`).

---

## 13. Token / workflow rules

- **Caveman mode: ON.** Terse, code-first replies; minimal prose. (See `.claude/skills/caveman.md` — note `.claude/skills/` is gitignored.)
- `/compact` at notebook boundaries to keep context lean.
- Prefer small, surgical edits; run `make dev` after changes.
