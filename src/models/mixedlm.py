"""statsmodels MixedLM wrappers: the same shrinkage, fit properly by REML.

These exist to *validate* the from-scratch estimator in ``src/pooling/partial.py``
and to extend it to random slopes, not to replace it. The per-store estimate is the
best linear unbiased predictor: the fixed effect plus the group's random effect.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import pandas as pd
import statsmodels.formula.api as smf


@dataclass
class MixedLMFit:
    """Per-store estimates plus the fitted variance components."""

    estimates: pd.DataFrame  # index = store; "estimate" (intercept model) or "intercept"/"slope"
    tau2: float  # between-store variance of the intercept
    sigma2: float  # residual (within-store) variance
    fixed_intercept: float
    result: object  # the raw statsmodels result, for the curious
    omega2: float | None = None  # between-store variance of the slope (slope model only)
    mean_slope: float | None = None  # average promotion lift (slope model only)


def _fit(formula: str, data: pd.DataFrame, group: str, re_formula: str | None):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # convergence chatter is expected on noisy small groups
        model = smf.mixedlm(formula, data, groups=data[group], re_formula=re_formula)
        return model.fit(reml=True)


def fit_random_intercept(
    visits: pd.DataFrame, value: str = "sales", group: str = "store"
) -> MixedLMFit:
    """Fit ``value ~ 1`` with a random intercept per store (random-intercept model)."""
    data = visits.copy()
    data[group] = data[group].astype(str)
    result = _fit(f"{value} ~ 1", data, group, re_formula=None)

    intercept = float(result.fe_params["Intercept"])
    random = result.random_effects
    estimate = {int(k): intercept + float(random[k].iloc[0]) for k in random}
    estimates = pd.DataFrame({"estimate": pd.Series(estimate)}).sort_index()
    estimates.index.name = group
    return MixedLMFit(
        estimates=estimates,
        tau2=float(result.cov_re.iloc[0, 0]),
        sigma2=float(result.scale),
        fixed_intercept=intercept,
        result=result,
    )


def fit_random_slope(
    visits: pd.DataFrame,
    value: str = "sales",
    covariate: str = "promo",
    group: str = "store",
) -> MixedLMFit:
    """Fit ``value ~ covariate`` with a random intercept and random slope per store."""
    data = visits.copy()
    data[group] = data[group].astype(str)
    result = _fit(f"{value} ~ {covariate}", data, group, re_formula=f"~{covariate}")

    fixed_intercept = float(result.fe_params["Intercept"])
    fixed_slope = float(result.fe_params[covariate])
    random = result.random_effects
    intercept = {int(k): fixed_intercept + float(random[k]["Group"]) for k in random}
    slope = {int(k): fixed_slope + float(random[k][covariate]) for k in random}
    estimates = pd.DataFrame(
        {"intercept": pd.Series(intercept), "slope": pd.Series(slope)}
    ).sort_index()
    estimates.index.name = group
    return MixedLMFit(
        estimates=estimates,
        tau2=float(result.cov_re.loc["Group", "Group"]),
        sigma2=float(result.scale),
        fixed_intercept=fixed_intercept,
        result=result,
        omega2=float(result.cov_re.loc[covariate, covariate]),
        mean_slope=fixed_slope,
    )
