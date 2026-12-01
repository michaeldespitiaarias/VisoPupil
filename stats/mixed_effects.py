"""
Linear mixed models for nested designs.

Samples grouped in a higher unit whose variability is absorbed as a
random effect: animals in litters, samples in cages, patients in
hospitals. Model per (variable, stratum):

    value ~ fixed factors (sum-coded, every interaction) + (1 | random_col)

fitted by repeated_mixed.nested_model_rows, the suite's repeated-measures
model with the unit in the subject's place. Each factor and interaction
gets an F test (Wald χ² / df1) with denominator degrees of freedom by
containment: a factor constant within every unit is tested between
units (units - 1 - its parameters), one that varies within the units
against the residual (observations - units - its parameters). Partial η²
is the effect size; pairwise comparisons of estimated marginal means are
Holm-corrected within each family, each with d and its
Bonferroni-adjusted interval. A binary or count outcome is fitted as a
logistic or Poisson GEE with the unit as the cluster (discrete_models).

The optimisers lbfgs, bfgs, Powell and Nelder-Mead are tried in turn and
the first converged fit is used; a measurement without one, or with
fewer than three units, is printed as failed and listed in
not_analysed.csv.

Outputs match the shared schema (results.csv + posthoc.csv).
"""

import os
import sys

import pandas as pd

_HERE = os.path.dirname(__file__)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from preprocessing import (classify_columns as _classify_columns,
                           drop_degenerate_measures as _drop_degenerate_measures)

DEFAULT_CONFIG = {
    "alpha": 0.05,
}


def _sm():
    """Late import of statsmodels, so that the other stats modules still
    load if statsmodels is missing."""
    try:
        import statsmodels.api as sm
        import statsmodels.formula.api as smf
        return sm, smf
    except ImportError as e:
        raise RuntimeError(
            "Mixed-effects models require the `statsmodels` package. "
            "Reinstall the environment with "
            "`pip install -r docs/requirements.txt`."
        ) from e


def process_mixed_effects(preprocessed_path: str, output_folder: str,
                          fixed_cols: list, random_col: str,
                          stratify_cols: list = None,
                          selected_variables: list = None,
                          on_progress=None, config: dict = None) -> None:
    """
    Fit the nested mixed model per measure column and write results.csv
    and posthoc.csv to *output_folder*.

    Parameters
    ----------
    fixed_cols    : list of 1+ metadata columns treated as fixed effects
    random_col    : ONE metadata column treated as the random-effect
                    grouping (litter, cage, cohort, …)
    stratify_cols : optional columns for stratified sub-analyses
    """
    if not fixed_cols:
        raise ValueError("mixed_effects requires at least one fixed_col.")
    if not random_col:
        raise ValueError("mixed_effects requires a random_col.")

    cfg = {**DEFAULT_CONFIG, **(config or {})}
    os.makedirs(output_folder, exist_ok=True)
    _sm()
    from repeated_mixed import nested_model_rows

    df = pd.read_csv(preprocessed_path)
    cols = _classify_columns(df)
    if selected_variables is None:
        selected_variables = cols["measure"]
    selected_variables, _dropped = _drop_degenerate_measures(
        df, selected_variables, max_nan_frac=0.90)
    if _dropped:
        print(f"  [mixed_effects] dropped {len(_dropped)} degenerate "
              f"variable(s) (>90 % NaN or zero variance)")

    for c in list(fixed_cols) + [random_col]:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found in preprocessed data.")

    stratify_cols = [c for c in (stratify_cols or [])
                     if c in df.columns
                     and c not in list(fixed_cols) + [random_col]]

    total = len(selected_variables)
    results, posthoc = [], []
    for current, var in enumerate(selected_variables, start=1):
        if on_progress:
            on_progress(current, total, var)
        if var not in df.columns:
            continue
        long = (df[[var, random_col] + list(fixed_cols) + stratify_cols]
                .rename(columns={var: "value"}))
        long = long.dropna(subset=["value", random_col])
        if long.empty:
            continue
        res, ph = nested_model_rows(
            long, var, list(fixed_cols), random_col,
            stratify_cols=stratify_cols, alpha=float(cfg["alpha"]))
        for row in res:
            row["module"] = ("mixed_effects"
                             if row.get("module") == "repeated_mixed"
                             else row.get("module"))
        results += res
        posthoc += ph

    if results:
        pd.DataFrame(results).to_csv(
            os.path.join(output_folder, "results.csv"), index=False)
    if posthoc:
        pd.DataFrame(posthoc).to_csv(
            os.path.join(output_folder, "posthoc.csv"), index=False)
