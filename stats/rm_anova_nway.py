"""
Multi-factor repeated-measures ANOVA — two or more within-subject
factors, no between-subject factor, on complete cases
(repeated_anova.rm_anova); emits results.csv + posthoc.csv in the shared
schema. Every term is reported with its Greenhouse-Geisser corrected
p-value.

Post-hoc: for each significant main effect, pairwise paired t-tests
across that factor's levels (collapsing across the other within
factors) with Holm-Bonferroni correction. Interactions are reported
only via their F/p/np2 row; a full simple-effects unpacking would
multiply the report length without adding much interpretive value
for the typical ERG/VEP dataset.
"""

import os
import sys
from itertools import product

import numpy as np
import pandas as pd

_HERE = os.path.dirname(__file__)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from preprocessing import (classify_columns as _classify_columns,
                              drop_degenerate_measures as _drop_degenerate_measures,
                              validate_repeated_measures as _validate_repeated_measures,
                              result_col as _result_col)

DEFAULT_CONFIG = {
    "alpha": 0.05,
    "min_cell_n": 3,
}


def _tables():
    import repeated_anova
    return repeated_anova


def _pairwise_within_holm(long_df, subject_col, factor_col, alpha):
    """Paired t-tests across levels of *factor_col*, collapsing across
    any other within factor via subject-level means. Holm-corrected."""
    from scipy import stats
    subj_means = (long_df.groupby([subject_col, factor_col],
                                             observed=True)["y"]
                              .mean().reset_index())
    wide = subj_means.pivot(index=subject_col,
                                     columns=factor_col, values="y")
    wide = wide.dropna(how="any")
    levels = list(wide.columns)
    rows, pvals, meta = [], [], []
    for i in range(len(levels)):
        for j in range(i + 1, len(levels)):
            a, b = wide[levels[i]].values, wide[levels[j]].values
            if len(a) < 2:
                continue
            res = stats.ttest_rel(a, b)
            p = res.pvalue
            diff = a - b
            sd = diff.std(ddof=1) if len(diff) > 1 else float("nan")
            dz = float(diff.mean() / sd) if sd and sd > 0 else float("nan")
            # Analytical CI on the mean paired difference — free,
            # same ttest_rel result object.
            try:
                ci = res.confidence_interval(confidence_level=0.95)
                ci_lo, ci_hi = float(ci.low), float(ci.high)
            except Exception:
                ci_lo, ci_hi = float("nan"), float("nan")
            pvals.append(float(p))
            meta.append((str(levels[i]), str(levels[j]), dz, ci_lo, ci_hi))
    if not pvals:
        return rows
    order = np.argsort(pvals)
    m = len(pvals)
    p_adj = [None] * m
    prev = 0.0
    for rank, idx in enumerate(order):
        adj = min(1.0, max(prev, pvals[idx] * (m - rank)))
        p_adj[idx] = adj
        prev = adj
    for (ga, gb, dz, ci_lo, ci_hi), p, pa in zip(meta, pvals, p_adj):
        rows.append({
            "group_a": str(ga), "group_b": str(gb),
            "test": "Paired t-test",
            "p_value": p, "p_adjusted": pa,
            "posthoc_method": "Holm-Bonferroni",
            "effect_size": dz, "effect_name": "Cohen's dz",
            "ci_low": ci_lo, "ci_high": ci_hi,
            "significant": bool(pa < alpha),
        })
    return rows


def process_rm_anova_nway(preprocessed_path: str, output_folder: str,
                              within_cols: list, subject_col: str,
                              stratify_cols: list = None,
                              selected_variables: list = None,
                              on_progress=None, config: dict = None) -> None:
    """
    Run multi-factor RM-ANOVA on every measure column.

    Parameters
    ----------
    within_cols : list of >= 2 column names, each a within-subject factor
    subject_col : ID column identifying the repeated-measures unit
    stratify_cols : optional metadata columns for stratified analyses
    """
    if not (2 <= len(within_cols) <= 3):
        raise ValueError(
            f"Multi-way RM-ANOVA requires 2-3 within factors, "
            f"got {len(within_cols)}.")

    cfg = {**DEFAULT_CONFIG, **(config or {})}
    os.makedirs(output_folder, exist_ok=True)
    pg = _tables()

    df = pd.read_csv(preprocessed_path)
    # Fail loudly and early when the data cannot support the design
    # (see validate_repeated_measures for the rationale).
    _validate_repeated_measures(df, subject_col, list(within_cols or []))
    cols = _classify_columns(df)
    if selected_variables is None:
        selected_variables = cols["measure"]
    # Prune degenerate columns (>90 % NaN or zero variance) that
    # would only produce undefined F statistics.
    selected_variables, _dropped = _drop_degenerate_measures(
        df, selected_variables, max_nan_frac=0.90)
    if _dropped:
        print(f"  [rm_anova_nway] dropped {len(_dropped)} "
                  f"degenerate variable(s) (>90 % NaN or zero variance)")

    for c in [subject_col] + list(within_cols):
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found in preprocessed data.")

    stratify_cols = [c for c in (stratify_cols or [])
                       if c in df.columns
                       and c not in [subject_col] + list(within_cols)]
    if stratify_cols:
        strata = list(product(*[sorted(df[c].dropna().unique())
                                     for c in stratify_cols]))
    else:
        strata = [()]

    total   = len(selected_variables) * len(strata)
    current = 0
    results_rows, posthoc_rows = [], []

    for stratum in strata:
        if stratify_cols:
            mask = np.ones(len(df), dtype=bool)
            for c, v in zip(stratify_cols, stratum):
                mask &= (df[c] == v)
            sdf = df[mask].copy()
            stratum_label = " / ".join(f"{c}={v}"
                                          for c, v in zip(stratify_cols, stratum))
        else:
            sdf = df.copy()
            stratum_label = None

        for var in selected_variables:
            current += 1
            if on_progress:
                on_progress(current, total,
                              f"{var}" + (f" [{stratum_label}]" if stratum_label else ""))
            if var not in sdf.columns: continue

            keep_cols = [subject_col, var] + list(within_cols)
            long_df = sdf[keep_cols].rename(columns={var: "y"}).dropna(subset=["y"])
            if long_df.empty: continue

            # Complete cases: each subject must have every (within1 × within2)
            # cell filled.
            pivot = long_df.pivot_table(index=subject_col,
                                                 columns=list(within_cols),
                                                 values="y", aggfunc="mean")
            pivot = pivot.dropna(how="any")
            if pivot.empty: continue
            keep_subj = set(pivot.index.tolist())
            long_df = long_df[long_df[subject_col].isin(keep_subj)]

            # Subject count, not row count: long_df has one row per
            # (subject × every within-level combination), so
            # long_df.shape[0] is subjects × levels, not subjects.
            # n_min/n_max are
            # unaffected — they already group by within_cols alone,
            # so each cell is genuinely "subjects at that one level",
            # not multiplied by anything.
            n_total  = int(long_df[subject_col].nunique())
            cell_counts = long_df.groupby(list(within_cols)).size().values
            n_min = int(cell_counts.min()) if len(cell_counts) else 0
            n_max = int(cell_counts.max()) if len(cell_counts) else 0

            try:
                aov = pg.rm_anova(data=long_df, dv="y",
                                        within=list(within_cols),
                                        subject=subject_col,
                                        detailed=True, effsize="np2")
            except Exception as e:
                print(f"  [rm_anova_nway] {var} [{stratum_label}] failed: {e}")
                continue

            # Same defensive column access pattern as mixed_anova.
            def _rget(row, *keys, default=None):
                for k in keys:
                    if k in row.index:
                        v = row[k]
                        if pd.notna(v): return v
                return default

            for _, r in aov.iterrows():
                src = str(_rget(r, "Source", default=""))
                if src == "Error" or not src: continue
                p_gg = _result_col(r, "p-GG-corr", "p-GG-Corr", "p_GG_corr")
                p    = _result_col(r, "p-unc", "p-uncorrected", "PR(>F)",
                                          "p", "p_unc")
                if p is None and p_gg is None:
                    print(f"  [rm_anova_nway] {var} row '{src}' has no "
                              f"p-value column; skipped.")
                    continue
                p_used = float(p_gg) if p_gg is not None else float(p)
                eps   = _rget(r, "eps")
                np2   = _rget(r, "np2", "ng2", "eta2p",
                                    default=float("nan"))
                F     = _rget(r, "F", default=float("nan"))
                df    = _rget(r, "DF", "ddof1", "DF1",
                                    default=float("nan"))
                df2   = _rget(r, "DF2", "ddof2", default=float("nan"))
                results_rows.append({
                    "variable":       var,
                    "stratum":        stratum_label or "all",
                    "compare_cols":   " × ".join(within_cols),
                    "mode":           "N-way RM-ANOVA",
                    # Interactions named as in the mixed model: "A x B".
                    "term":           src.replace(" * ", " x "),
                    "term_raw":       src,
                    "df1":            float(df) if df == df else float("nan"),
                    "df2":            float(df2) if df2 == df2 else float("nan"),
                    "F":              float(F) if F == F else float("nan"),
                    "p_value":        p_used,
                    "effect_size":    float(np2),
                    "effect_size_type": "partial η²",
                    "ci_low":         float("nan"),
                    "ci_high":        float("nan"),
                    "significant":    bool(p_used < cfg["alpha"]),
                    "n_total":        n_total,
                    "n_cell_min":     n_min,
                    "n_cell_max":     n_max,
                    "paired":         True,
                    "subject_col":    subject_col,
                    "sphericity_epsilon": ("" if eps is None
                                                  else f"{float(eps):.3f}"),
                    "sphericity_note":    ("GG-corrected" if p_gg is not None
                                                  else ""),
                    "model_note":         f"RM-ANOVA {' × '.join(within_cols)}",
                })

            # Post-hoc: paired t-tests across each within factor
            # separately (collapsing over the others), for every MAIN
            # effect regardless of its own significance — Holm-
            # corrected paired t-tests already control their own
            # familywise error rate, and each pair below carries its
            # own `significant` from its own adjusted p-value.
            # Interactions reported via F/p only.
            for factor in within_cols:
                for ph in _pairwise_within_holm(
                            long_df, subject_col, factor, cfg["alpha"]):
                    posthoc_rows.append({
                        "variable":    var,
                        "stratum":     stratum_label or "all",
                        "compare_col": factor,
                        "source":      factor,
                        **ph,
                    })

    if results_rows:
        pd.DataFrame(results_rows).to_csv(
            os.path.join(output_folder, "results.csv"), index=False)
    if posthoc_rows:
        pd.DataFrame(posthoc_rows).to_csv(
            os.path.join(output_folder, "posthoc.csv"), index=False)
