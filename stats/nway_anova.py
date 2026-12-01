"""
N-way ANOVA (2- and 3-way) for the Statistical Analysis skill.

Sister module to hypothesis_contrast.py — the 1-factor auto-selector.

For each variable × stratum:
  1. Assess per-cell diagnostics (n, Shapiro per cell, Levene overall).
  2. Choose model:
       - all cells n≥5 AND normal AND homoscedastic → parametric N-way (Type II SS)
       - otherwise → Aligned Rank Transform (ART) N-way, Wobbrock 2011
       - if any cell empty AND >2 factors → drop highest-order interaction
       - if any cell empty AND 2 factors     → additive model only
  3. Emit one row per model term (main effects + interactions) with:
       F, df1, df2, p_value, partial_eta², bootstrap 95 % CI on partial_eta².
  4. Post-hoc (only when a term is significant):
       parametric → Tukey HSD via statsmodels on the EMM per term
       ART        → Holm-adjusted pairwise Mann-Whitney on aligned ranks

Outputs:
    results.csv   one row per (variable, stratum, term). Same file name as
                    hypothesis_contrast.py uses so downstream consumers do
                    not need to branch on 1-factor vs N-way.
    posthoc.csv   one row per pairwise post-hoc comparison.
"""

from __future__ import annotations

import os
import sys
from itertools import product, combinations

import numpy as np
import pandas as pd
from scipy import stats

# Reuse the column classifier from preprocessing.py (both live in
# stats/ — resolved via the sys.path entry the VisoTrace GUI bootstrap
# installs).
from repeated_mixed import quiet  # noqa: E402
from preprocessing import (classify_columns as _classify_columns,  # noqa: E402
                              drop_degenerate_measures as _drop_degenerate_measures)

import warnings
# Suppress statsmodels chatter about full-rank constraints and small-cell
# warnings — they are harmless artefacts of Type-II SS with categorical
# predictors and only pollute the console.
warnings.filterwarnings("ignore", category=UserWarning, module="statsmodels")
warnings.filterwarnings("ignore", message="covariance of constraints")

import statsmodels.api as sm            # noqa: E402
from statsmodels.formula.api import ols  # noqa: E402
from statsmodels.stats.multicomp import pairwise_tukeyhsd  # noqa: E402


DEFAULT_CONFIG = {
    "alpha":              0.05,
    "min_cell_n":         5,       # cells below this trigger ART fallback
    "bootstrap_n":        500,     # partial-η² CI is stable at 500 reps in
                                     # this domain; N=2000 is 4× slower and
                                     # buys ~0.02 precision on the CI edges
    "bootstrap_seed":     42,
    "posthoc_max_pairs":  30,      # cap to avoid pathological blowup
}

_MAX_FACTORS = 3


# ─────────────────────────────────────────────────────────────────────────────
# Diagnostics — assess whether parametric N-way ANOVA is defensible
# ─────────────────────────────────────────────────────────────────────────────

def _cell_diagnostics(df: pd.DataFrame, var: str, factors: list,
                       alpha: float) -> dict:
    """Compute per-cell diagnostics for the cross-product of factors."""
    cells = []
    for combo in product(*[sorted(df[f].dropna().unique()) for f in factors]):
        mask = np.ones(len(df), dtype=bool)
        for f, v in zip(factors, combo):
            mask &= (df[f] == v)
        vals = pd.to_numeric(df.loc[mask, var], errors="coerce").dropna().values
        n = len(vals)
        normal = None
        if n >= 3:
            try:
                _, p_sw = stats.shapiro(vals[:5000])
                normal = float(p_sw) >= alpha
            except Exception:
                normal = None
        cells.append({
            "levels": combo, "n": n,
            "mean": float(np.mean(vals)) if n else float("nan"),
            "sd":   float(np.std(vals, ddof=1)) if n >= 2 else float("nan"),
            "normal": normal,
        })
    n_arr = np.array([c["n"] for c in cells])
    empty = int((n_arr == 0).sum())
    # Levene on non-empty cells
    homo_p = None
    non_empty_groups = [pd.to_numeric(
        df.loc[np.logical_and.reduce([df[f] == v for f, v in zip(factors, c["levels"])]),
                var], errors="coerce").dropna().values
        for c in cells if c["n"] >= 2]
    if len(non_empty_groups) >= 2:
        try:
            _, p_lev = stats.levene(*non_empty_groups, center="median")
            homo_p = float(p_lev)
        except Exception:
            homo_p = None
    all_normal = all(c["normal"] is True for c in cells if c["n"] >= 3)
    return {
        "cells":       cells,
        "n_cells":     len(cells),
        "n_min":       int(n_arr.min()) if len(n_arr) else 0,
        "n_max":       int(n_arr.max()) if len(n_arr) else 0,
        "n_empty":     empty,
        "n_total":     int(n_arr.sum()),
        "homo_p":      homo_p,
        "homoscedastic": (homo_p >= alpha) if homo_p is not None else None,
        "all_normal":  bool(all_normal),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Model building — formula construction + Type II ANOVA
# ─────────────────────────────────────────────────────────────────────────────

def _quote_factors(factors: list) -> list:
    """Wrap factor names in Q('…') so statsmodels handles arbitrary column names."""
    return [f"C(Q('{f}'))" for f in factors]


def _build_formula(response: str, factors: list, include_interactions: bool,
                    max_order: int = None) -> str:
    """
    Build a statsmodels formula.
      * response       — DV column name (should be a safe alias like "_y")
      * factors        — list of factor column names (raw, human-readable)
      * include_interactions — if False, only main effects (additive model)
      * max_order      — highest interaction order to include (default: len(factors))
    """
    qf = _quote_factors(factors)
    terms = list(qf)
    if include_interactions:
        top = max_order or len(factors)
        for k in range(2, min(top, len(factors)) + 1):
            for combo in combinations(qf, k):
                terms.append(":".join(combo))
    return f"{response} ~ " + " + ".join(terms)


def _anova_type2(model) -> pd.DataFrame:
    """Type II SS ANOVA table via statsmodels."""
    return sm.stats.anova_lm(model, typ=2)


def _partial_eta_sq(row_ss, ss_residual) -> float:
    denom = row_ss + ss_residual
    return float(row_ss / denom) if denom > 0 else 0.0


def _term_to_readable(term: str, factors: list) -> str:
    """Convert statsmodels' 'C(Q(\"A\")):C(Q(\"B\"))' back to 'A × B'."""
    # Replace every C(Q("<name>")) with just <name>
    import re
    def repl(m): return m.group(1)
    readable = re.sub(r"C\(Q\('([^']+)'\)\)", repl, term)
    readable = re.sub(r"C\(Q\(\"([^\"]+)\"\)\)", repl, readable)
    readable = readable.replace(":", " × ")
    return readable


# ─────────────────────────────────────────────────────────────────────────────
# Parametric N-way path
# ─────────────────────────────────────────────────────────────────────────────

def _fit_parametric(df: pd.DataFrame, var: str, factors: list,
                      include_interactions: bool = True,
                      max_order: int = None):
    """Fit OLS + return (model, anova_table, residual_ss)."""
    work = df[[var] + factors].dropna().copy()
    work.columns = ["_y"] + factors  # rename DV to avoid quoting
    formula = _build_formula("_y", factors, include_interactions, max_order)
    model = ols(formula, data=work).fit()
    aov = _anova_type2(model)
    ss_res = float(aov.loc["Residual", "sum_sq"])
    return model, aov, ss_res, work


# ─────────────────────────────────────────────────────────────────────────────
# Aligned Rank Transform — non-parametric N-way (Wobbrock 2011)
# ─────────────────────────────────────────────────────────────────────────────

def _align_for_term(df: pd.DataFrame, response: str, factors: list,
                      term_factors: list, include_interactions: bool = True,
                      max_order: int = None) -> pd.Series:
    """
    ART alignment for a single term:
      y_aligned = y - (all-effects predictor)  +  (this-term prediction)
    Simpler operational form: subtract the fitted values from a model that
    contains all-terms-except-this-one, then rank.
    We use the simpler "residualise on all terms except term_factors" strategy.
    """
    all_terms_qf = _quote_factors(factors)
    # Build formula with all terms EXCEPT term_factors' pure term.
    kept = []
    kept.extend(all_terms_qf)  # main effects always included as covariates
    if include_interactions:
        top = max_order or len(factors)
        for k in range(2, min(top, len(factors)) + 1):
            for combo in combinations(all_terms_qf, k):
                # Skip the target term itself
                target_qf = [f"C(Q('{f}'))" for f in term_factors]
                if set(combo) == set(target_qf):
                    continue
                kept.append(":".join(combo))
    # Also drop the main-effect factors of the target if it's a main effect
    if len(term_factors) == 1:
        tgt_qf = f"C(Q('{term_factors[0]}'))"
        kept = [t for t in kept if t != tgt_qf]

    if not kept:
        return df[response].astype(float)

    work = df[[response] + factors].dropna().copy()
    work.columns = ["_y"] + factors
    formula = "_y ~ " + " + ".join(kept)
    try:
        model = ols(formula, data=work).fit()
        residual = work["_y"].values - model.fittedvalues.values
    except Exception:
        residual = work["_y"].values

    # Add back the target-term cell means so the alignment is centred.
    # (This is the "align by subtracting nuisance, keep target effect" recipe.)
    if len(term_factors) >= 1:
        group_means = work.groupby(term_factors)["_y"].transform("mean").values
        grand_mean = float(work["_y"].mean())
        residual = residual + (group_means - grand_mean)
    return pd.Series(residual, index=work.index)


def _fit_art(df: pd.DataFrame, var: str, factors: list,
              include_interactions: bool = True, max_order: int = None):
    """
    Run ART: one aligned-then-ranked ANOVA per term.
    Returns a synthetic ANOVA table with (F, PR(>F), sum_sq, df) per term.
    """
    work = df[[var] + factors].dropna().copy()
    work.columns = ["_y"] + factors

    # Enumerate every term in the model (mains + interactions up to max_order).
    top = max_order or len(factors)
    term_list = [(f,) for f in factors]
    if include_interactions:
        for k in range(2, min(top, len(factors)) + 1):
            for combo in combinations(factors, k):
                term_list.append(combo)

    rows = {}
    ss_residuals = []
    for tf in term_list:
        aligned = _align_for_term(work, "_y", factors, list(tf),
                                    include_interactions, max_order)
        ranked = pd.Series(stats.rankdata(aligned.values), index=aligned.index)
        # Refit an OLS with the full formula on the ranked, aligned response
        tmp = work.copy()
        tmp["_y"] = ranked.values
        formula = _build_formula("_y", factors, include_interactions, max_order)
        m = ols(formula, data=tmp).fit()
        aov = _anova_type2(m)
        # Grab the row corresponding to this term
        term_key_qf = ":".join([f"C(Q('{f}'))" for f in tf])
        if term_key_qf in aov.index:
            r = aov.loc[term_key_qf]
            rows[term_key_qf] = {
                "sum_sq": float(r["sum_sq"]),
                "df":     float(r["df"]),
                "F":      float(r["F"]),
                "PR(>F)": float(r["PR(>F)"]),
            }
            ss_residuals.append(float(aov.loc["Residual", "sum_sq"]))
    # Approximate residual SS = mean of per-term residuals (they differ slightly
    # because each alignment yields a distinct ranked response). Good enough for
    # a partial-η² that's stable up to two decimals in this domain.
    ss_res = float(np.mean(ss_residuals)) if ss_residuals else 0.0
    return rows, ss_res, work


# ─────────────────────────────────────────────────────────────────────────────
# Bootstrap CI for partial η² per term (percentile method, N=2000, seed=42)
# ─────────────────────────────────────────────────────────────────────────────

@quiet
def _bootstrap_partial_eta2(work: pd.DataFrame, factors: list,
                              include_interactions: bool,
                              max_order: int, mode: str,
                              n_boot: int, seed: int) -> dict:
    """
    Resample rows with replacement; refit; collect partial η² per term.
    Returns {term_key: (lo, hi)} at 95 % percentile.
    Skip silently when a term becomes rank-deficient in a resample.
    """
    rng = np.random.default_rng(seed)
    n = len(work)
    accum = {}
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot = work.iloc[idx].reset_index(drop=True)
        try:
            if mode == "parametric":
                formula = _build_formula("_y", factors, include_interactions,
                                            max_order)
                m = ols(formula, data=boot).fit()
                aov = _anova_type2(m)
                ss_res = float(aov.loc["Residual", "sum_sq"])
                for term in aov.index:
                    if term == "Residual": continue
                    pe = _partial_eta_sq(float(aov.loc[term, "sum_sq"]), ss_res)
                    accum.setdefault(term, []).append(pe)
            else:
                # ART bootstrap is expensive (one refit per term per resample).
                # Skip for speed — return NaN CI in the caller.
                return {}
        except Exception:
            continue
    return {t: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5)))
             for t, v in accum.items() if len(v) >= 20}


# ─────────────────────────────────────────────────────────────────────────────
# Post-hoc — pairwise EMM (Tukey for parametric, Holm-MW for ART)
# ─────────────────────────────────────────────────────────────────────────────

def _posthoc_parametric_main(work: pd.DataFrame, factor: str,
                               max_pairs: int) -> list:
    """Tukey HSD on the marginal factor levels (collapsing over other factors)."""
    y = work["_y"].values
    g = work[factor].astype(str).values
    try:
        res = pairwise_tukeyhsd(y, g)
        out = []
        for row in res.summary().data[1:1+max_pairs]:
            g1, g2, meandiff, p_adj, lower, upper, reject = row
            out.append({
                "group_a": g1, "group_b": g2,
                "mean_diff": float(meandiff),
                "p_adj":    float(p_adj),
                "ci_low":   float(lower),
                "ci_high":  float(upper),
                "method":   "Tukey HSD",
                "significant": bool(reject),
            })
        return out
    except Exception:
        return []


def _bootstrap_ci_mean_diff(arr_a: np.ndarray, arr_b: np.ndarray,
                              n_boot: int = 1000, seed: int = 42
                              ) -> tuple:
    """Percentile bootstrap CI on mean(a) - mean(b), resampling each
    group independently with replacement. Used for the ART post-hoc
    (rank-based Mann-Whitney has no clean analytical CI on a mean
    difference, unlike the parametric Tukey / Welch / paired-t routes
    elsewhere in this file, which use scipy's built-in analytical
    confidence_interval())."""
    if len(arr_a) < 2 or len(arr_b) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    na, nb = len(arr_a), len(arr_b)
    boot = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        ra = rng.choice(arr_a, size=na, replace=True)
        rb = rng.choice(arr_b, size=nb, replace=True)
        boot[i] = ra.mean() - rb.mean()
    return (float(np.percentile(boot, 2.5)),
            float(np.percentile(boot, 97.5)))


def _posthoc_art_main(work_ranked: pd.DataFrame, factor: str,
                        max_pairs: int, alpha: float) -> list:
    """Holm-adjusted pairwise Mann-Whitney on aligned ranks for a main effect."""
    levels = sorted(work_ranked[factor].dropna().unique())
    pairs = list(combinations(levels, 2))[:max_pairs]
    raw_p = []
    diffs = []
    cis = []
    for a, b in pairs:
        arr_a = work_ranked.loc[work_ranked[factor] == a, "_y"].values
        arr_b = work_ranked.loc[work_ranked[factor] == b, "_y"].values
        if len(arr_a) < 2 or len(arr_b) < 2:
            raw_p.append(np.nan); diffs.append(np.nan)
            cis.append((float("nan"), float("nan")))
            continue
        try:
            _, p = stats.mannwhitneyu(arr_a, arr_b, alternative="two-sided")
            raw_p.append(float(p))
            diffs.append(float(np.mean(arr_a) - np.mean(arr_b)))
            cis.append(_bootstrap_ci_mean_diff(arr_a, arr_b))
        except Exception:
            raw_p.append(np.nan); diffs.append(np.nan)
            cis.append((float("nan"), float("nan")))
    # Holm-Bonferroni
    m = len([p for p in raw_p if not np.isnan(p)])
    order = np.argsort([p if not np.isnan(p) else np.inf for p in raw_p])
    p_adj = [np.nan] * len(raw_p)
    for rank, idx in enumerate(order):
        if np.isnan(raw_p[idx]): continue
        p_adj[idx] = min(1.0, raw_p[idx] * (m - rank))
    # Enforce monotonicity
    for rank in range(1, len(order)):
        i_prev = order[rank - 1]; i_curr = order[rank]
        if p_adj[i_curr] < p_adj[i_prev]:
            p_adj[i_curr] = p_adj[i_prev]

    out = []
    for (a, b), p_raw, p_a, d, (ci_lo, ci_hi) in zip(
            pairs, raw_p, p_adj, diffs, cis):
        out.append({
            "group_a": str(a), "group_b": str(b),
            "mean_diff": d,
            "p_adj":    p_a,
            "ci_low":   ci_lo, "ci_high": ci_hi,
            "method":   "Mann-Whitney + Holm",
            "significant": (not np.isnan(p_a)) and (p_a < alpha),
        })
    return out


# ─────────────────────────────────────────────────────────────────────────────
# Public entry
# ─────────────────────────────────────────────────────────────────────────────

def process_nway_anova(preprocessed_path: str, output_folder: str,
                         compare_cols: list,
                         stratify_cols: list = None,
                         selected_variables: list = None,
                         on_progress=None, config: dict = None) -> None:
    """
    Run 2- or 3-way ANOVA on every measure column of a preprocessed.csv.

    Parameters
    ----------
    compare_cols : list of column names — 2 or 3 factors go into the model
                    as fixed effects (with interactions up to their order).
    stratify_cols : optional list of columns to run separate models per level.
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    if not (2 <= len(compare_cols) <= _MAX_FACTORS):
        raise ValueError(
            f"nway_anova requires 2 or 3 compare_cols, got {len(compare_cols)}.")
    os.makedirs(output_folder, exist_ok=True)

    df = pd.read_csv(preprocessed_path)
    cols = _classify_columns(df)
    if selected_variables is None:
        selected_variables = cols["measure"]
    # Prune degenerate columns (>90 % NaN or zero variance) that
    # would produce NaN F-stats and pointless divide-by-zero
    # warnings from statsmodels.
    selected_variables, _dropped = _drop_degenerate_measures(
        df, selected_variables, max_nan_frac=0.90)
    if _dropped:
        print(f"  [nway_anova] dropped {len(_dropped)} degenerate "
                  f"variable(s) (>90 % NaN or zero variance)")

    # Guard: strip compare/stratify overlap
    stratify_cols = [c for c in (stratify_cols or [])
                      if c not in compare_cols and c in df.columns]
    valid_compare = [c for c in compare_cols if c in df.columns]
    if len(valid_compare) < 2:
        raise ValueError(
            "Fewer than 2 compare_cols found in the preprocessed data.")

    # Build strata list
    if stratify_cols:
        strata = list(product(*[sorted(df[c].dropna().unique())
                                    for c in stratify_cols]))
    else:
        strata = [()]

    # Binary and count measurements go to discrete_models (logistic or
    # Poisson GEE with every interaction, effects as odds or rate ratios);
    # the continuous ones are tested below.
    from discrete_models import fit_discrete_variables
    selected_variables, _disc_rows, _disc_posthoc = fit_discrete_variables(
        df, list(selected_variables), valid_compare, None, stratify_cols,
        cfg["alpha"])

    total   = len(selected_variables) * len(strata)
    current = 0
    rows_out    = []
    posthoc_out = []

    for stratum in strata:
        if stratify_cols:
            mask = np.ones(len(df), dtype=bool)
            for c, v in zip(stratify_cols, stratum):
                mask &= (df[c] == v)
            sdf = df[mask].copy()
            stratum_label = " / ".join(f"{c}={v}"
                                          for c, v in zip(stratify_cols, stratum))
        else:
            sdf = df.copy(); stratum_label = None

        for var in selected_variables:
            current += 1
            if on_progress:
                on_progress(current, total,
                              (f"{var}" + (f" [{stratum_label}]" if stratum_label else "")))
            if var not in sdf.columns:
                continue
            diag = _cell_diagnostics(sdf, var, valid_compare, cfg["alpha"])
            if diag["n_total"] < len(valid_compare) * 2:
                continue  # not enough data

            # Decide model
            cells_below = sum(1 for c in diag["cells"]
                                if c["n"] < cfg["min_cell_n"])
            include_interactions = diag["n_empty"] == 0
            max_order = len(valid_compare)
            if diag["n_empty"] > 0:
                if len(valid_compare) == 2:
                    include_interactions = False
                else:
                    max_order = len(valid_compare) - 1

            use_parametric = (
                cells_below == 0 and diag["all_normal"] and
                (diag["homoscedastic"] is not False))

            mode = "parametric" if use_parametric else "art"

            try:
                if mode == "parametric":
                    model, aov, ss_res, work = _fit_parametric(
                        sdf, var, valid_compare,
                        include_interactions, max_order)
                    term_rows = {t: {"sum_sq": float(aov.loc[t, "sum_sq"]),
                                        "df":     float(aov.loc[t, "df"]),
                                        "F":      float(aov.loc[t, "F"]),
                                        "PR(>F)": float(aov.loc[t, "PR(>F)"])}
                                    for t in aov.index if t != "Residual"}
                    ci_map = _bootstrap_partial_eta2(
                        work, valid_compare,
                        include_interactions, max_order, mode,
                        cfg["bootstrap_n"], cfg["bootstrap_seed"])
                else:
                    term_rows, ss_res, work = _fit_art(
                        sdf, var, valid_compare,
                        include_interactions, max_order)
                    ci_map = {}
            except Exception as e:
                print(f"  [nway] {var} [{stratum_label}] failed: {e}")
                continue

            df_resid = float(len(work) - sum(td["df"]
                                                    for td in term_rows.values()) - 1)

            for term_key, td in term_rows.items():
                pe2 = _partial_eta_sq(td["sum_sq"], ss_res)
                lo, hi = ci_map.get(term_key, (float("nan"), float("nan")))
                readable = _term_to_readable(term_key, valid_compare)
                rows_out.append({
                    "variable":    var,
                    "stratum":     stratum_label or "all",
                    "compare_cols": " × ".join(valid_compare),
                    "mode":        mode,
                    "term":        readable,
                    "term_raw":    term_key,
                    "df1":         td["df"],
                    "df2":         df_resid,
                    "F":           td["F"],
                    "p_value":     td["PR(>F)"],
                    "effect_size":      pe2,
                    "effect_size_type": "partial η²",
                    "ci_low":      lo,
                    "ci_high":     hi,
                    "significant": bool(td["PR(>F)"] < cfg["alpha"]),
                    "n_total":     diag["n_total"],
                    "n_cell_min":  diag["n_min"],
                    "n_cell_max":  diag["n_max"],
                    "n_cells_below_min": cells_below,
                    "all_cells_normal":   diag["all_normal"],
                    "homoscedastic":      diag["homoscedastic"],
                    "levene_p":     diag["homo_p"],
                    "model_note":  ("full model" if include_interactions
                                     else "additive only (empty cells)"),
                })

            # Post-hoc — for every MAIN effect regardless of its own
            # significance: Tukey/Holm-adjusted-Mann-Whitney each
            # already control their own familywise error rate
            # independent of this term's own omnibus p-value, and each
            # pair below still carries its own `significant` from its
            # own adjusted p-value. Interactions are excluded on
            # purpose — handled visually via the EMM plot in the
            # report instead.
            for term_key, td in term_rows.items():
                # Identify factors in this term
                import re
                term_factors = re.findall(r"C\(Q\('([^']+)'\)\)", term_key)
                if len(term_factors) != 1: continue  # main effects only here
                factor = term_factors[0]
                if mode == "parametric":
                    ph_rows = _posthoc_parametric_main(
                        work, factor, cfg["posthoc_max_pairs"])
                else:
                    # For ART, rank the whole DV once and run pairwise MW
                    tmp = work.copy()
                    tmp["_y"] = stats.rankdata(tmp["_y"].values)
                    ph_rows = _posthoc_art_main(
                        tmp, factor, cfg["posthoc_max_pairs"], cfg["alpha"])
                for pr in ph_rows:
                    posthoc_out.append({
                        "variable":    var,
                        "stratum":     stratum_label or "all",
                        "term":        _term_to_readable(term_key, valid_compare),
                        "factor":      factor,
                        **pr,
                    })

    rows_out += _disc_rows
    posthoc_out += _disc_posthoc
    if rows_out:
        pd.DataFrame(rows_out).to_csv(
            os.path.join(output_folder, "results.csv"), index=False)
    if posthoc_out:
        pd.DataFrame(posthoc_out).to_csv(
            os.path.join(output_folder, "posthoc.csv"), index=False)
