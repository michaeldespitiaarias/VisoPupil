"""
Mixed-design ANOVA — any combination of between-subject and
within-subject factors (1×1, 2×1, 1×2, 2×2).

Two engines, chosen automatically based on the factor structure:

  * **1×1 designs**  → ``repeated_anova.mixed_anova`` (split-plot ANOVA)
    - Cleanest classical output: main-effect and interaction rows
      with F, p, partial η², plus Greenhouse-Geisser sphericity
      correction for the within factor.
    - Post-hoc, both directions of the interaction's own
      decomposition: Tukey/Welch on between-level MARGINAL means
      (``_pairwise_between_marginal``, gated on the between main
      effect alone) + Holm-Bonferroni paired t-tests on the within
      factor per between level (``_pairwise_within_simple`` — "does
      the within factor matter at this between level?") + Holm-
      Bonferroni Welch t-tests on the between factor per within level
      (``_pairwise_between_simple`` — "does the between factor matter
      at this within level?"). The second pair is gated on EITHER its
      own main effect or the interaction being significant, not only
      the interaction, and not only its own main effect — a design
      whose between factor is null on its own marginal average but
      flips sign across within levels (a crossover interaction) can
      produce a highly significant interaction with a null marginal
      main effect, and gating only on the marginal main effect would
      leave that crossover with no between-group post-hoc rows at all.
      This file is vendored identically across every VisoSuite app that
      offers a Mixed design (VisoTrace, VisoStats, VisoRhythm,
      VisoTrack).

  * **Multi-factor designs** (2 between × 1 within, 1 between × 2
    within, 2 between × 2 within, …) → ``statsmodels.MixedLM``
    - Random intercept per subject absorbs the within-subject
      correlation.  Fixed effects include all main effects and
      interactions up to the model's full order.
    - Term-wise Wald tests via ``wald_test_terms`` give a compact
      ANOVA-style table.
    - No GG correction reported — MixedLM's random-intercept
      structure supplants the sphericity assumption entirely.
    - Post-hoc skipped for the MixedLM path: the number of simple-
      effect contrasts explodes combinatorially with the factor
      count and there is no single canonical set that reviewers
      universally expect.  Coefficient CIs from the model itself
      cover most narrative needs.

Every result row carries an ``engine`` column so the reader can
audit which tool produced each test.

The literal ``n_between``/``n_within`` columns are not carried here —
those read misleadingly as sample-size counts when they are actually
always just the FACTOR count on each side — 1 and 1 for every 1×1
row by definition of "1×1", never an animal count.
The same information already exists as readable prose in each row's
own ``model_note`` ("mixed ANOVA (1 between × 1 within)" /
"OLS multi-factor N between × M within"), so nothing was lost by
dropping the numeric duplicate that was actively misleading.

All results share the schema of hypothesis_contrast.py /
nway_anova.py, so run.build_summary reads them unchanged.

Complete cases only: any subject missing a within-level observation
for the current variable is dropped from that variable's model.
"""

import os
import sys

import numpy as np
import pandas as pd

# Allow direct imports of the sibling module `preprocessing` when this
# file is loaded via the GUI's sys.path bootstrap.
_HERE = os.path.dirname(__file__)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from preprocessing import (
    DEFAULT_CONFIG as _PREP_DEFAULT_CONFIG,   # noqa: F401 (name kept)
    classify_columns as _classify_columns,
    drop_degenerate_measures as _drop_degenerate_measures,
    validate_repeated_measures as _validate_repeated_measures,
    result_col as _result_col,
)


DEFAULT_CONFIG = {
    "alpha": 0.05,
    "posthoc_method": "holm",
    "min_cell_n": 3,     # minimum obs per (between × within) cell
}


def _tables():
    import repeated_anova
    return repeated_anova


# ── Post-hoc helpers ───────────────────────────────────────────────
def _pairwise_between_marginal(long_df, subject_col, between_col,
                                    within_col, alpha):
    """Pairwise between-group tests on subject-level within-averaged
    means. Uses Tukey HSD when the design has >2 between levels;
    Welch t-test for 2 levels."""
    marg = (long_df.groupby([subject_col, between_col],
                                    observed=True, dropna=False)["y"]
                          .mean().reset_index())
    groups = sorted(marg[between_col].dropna().unique(), key=str)
    rows = []
    from scipy import stats
    if len(groups) == 2:
        a = marg.loc[marg[between_col] == groups[0], "y"].dropna().values
        b = marg.loc[marg[between_col] == groups[1], "y"].dropna().values
        if len(a) < 2 or len(b) < 2:
            return rows
        res = stats.ttest_ind(a, b, equal_var=False)
        p = res.pvalue
        pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
        d = float((a.mean() - b.mean()) / pooled) if pooled > 0 else float("nan")
        # Analytical CI on the mean difference (Welch-Satterthwaite df),
        # essentially free — scipy's ttest_ind result object exposes it
        # directly, no bootstrap needed.
        try:
            ci = res.confidence_interval(confidence_level=0.95)
            ci_lo, ci_hi = float(ci.low), float(ci.high)
        except Exception:
            ci_lo, ci_hi = float("nan"), float("nan")
        rows.append({
            "group_a": str(groups[0]), "group_b": str(groups[1]),
            "test": "Welch t-test (marginal)",
            "p_value": float(p), "p_adjusted": float(p),
            "posthoc_method": "none (single pair)",
            "effect_size": d, "effect_name": "Cohen's d",
            "ci_low": ci_lo, "ci_high": ci_hi,
            "significant": bool(p < alpha),
        })
    else:
        try:
            res = stats.tukey_hsd(*[marg.loc[marg[between_col] == g, "y"].values
                                              for g in groups])
            # Analytical simultaneous CI on the mean difference — free,
            # same tukey_hsd result object.
            try:
                tukey_ci = res.confidence_interval(confidence_level=0.95)
            except Exception:
                tukey_ci = None
            for i in range(len(groups)):
                for j in range(i + 1, len(groups)):
                    p = float(res.pvalue[i, j])
                    a = marg.loc[marg[between_col] == groups[i], "y"].values
                    b = marg.loc[marg[between_col] == groups[j], "y"].values
                    pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
                    d = float((a.mean() - b.mean()) / pooled) if pooled > 0 \
                            else float("nan")
                    if tukey_ci is not None:
                        ci_lo = float(tukey_ci.low[i, j])
                        ci_hi = float(tukey_ci.high[i, j])
                    else:
                        ci_lo, ci_hi = float("nan"), float("nan")
                    rows.append({
                        "group_a": str(groups[i]),
                        "group_b": str(groups[j]),
                        "test": "Tukey HSD (marginal)",
                        "p_value": p, "p_adjusted": p,
                        "posthoc_method": "Tukey HSD",
                        "effect_size": d, "effect_name": "Cohen's d",
                        "ci_low": ci_lo, "ci_high": ci_hi,
                        "significant": bool(p < alpha),
                    })
        except Exception:
            pass
    return rows


def _pairwise_within_simple(long_df, subject_col, between_col,
                                within_col, alpha):
    """Simple within-subject effects: per between level, pairwise
    paired t-tests across within levels with Holm correction. Answers
    "does the within factor matter at this between level?"."""
    from scipy import stats
    rows = []
    for bval in sorted(long_df[between_col].dropna().unique(), key=str):
        sub = long_df[long_df[between_col] == bval]
        wide = (sub.pivot_table(index=subject_col,
                                        columns=within_col,
                                        values="y", aggfunc="mean")
                        .dropna(how="any"))
        levels = list(wide.columns)
        if len(wide) < 2 or len(levels) < 2:
            continue
        pvals, meta = [], []
        for i in range(len(levels)):
            for j in range(i + 1, len(levels)):
                a, b = wide[levels[i]].values, wide[levels[j]].values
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
                meta.append((str(levels[i]), str(levels[j]), dz, len(a),
                              ci_lo, ci_hi))
        # Holm-Bonferroni step-down
        order = np.argsort(pvals)
        m = len(pvals)
        p_adj = [None] * m
        prev = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, max(prev, pvals[idx] * (m - rank)))
            p_adj[idx] = adj
            prev = adj
        for k, ((ga, gb, dz, n_pair, ci_lo, ci_hi), p, pa) in enumerate(
                    zip(meta, pvals, p_adj)):
            rows.append({
                "group_a": f"{bval} · {ga}",
                "group_b": f"{bval} · {gb}",
                "test": "Paired t-test (simple effect)",
                "p_value": p, "p_adjusted": pa,
                "posthoc_method": "Holm-Bonferroni",
                "effect_size": dz, "effect_name": "Cohen's dz",
                "ci_low": ci_lo, "ci_high": ci_hi,
                "significant": bool(pa < alpha),
            })
    return rows


def _pairwise_between_simple(long_df, subject_col, between_col,
                                  within_col, alpha):
    """Simple between-subject effects: per within level, pairwise
    independent-samples (Welch) tests across between-group levels.
    Answers "does the between factor matter at this within level?" —
    the other half of an interaction's own decomposition.
    _pairwise_within_simple already answers "does the within factor
    matter at this between level?", which is a different question: a
    significant interaction can show up as either direction, or both,
    so both directions need computing to avoid silently hiding
    whichever direction the real effect actually lives in.
    `mixed_anova.py` is vendored identically across every VisoSuite
    app that offers a Mixed design (VisoTrace, VisoStats, VisoRhythm,
    VisoTrack)."""
    from scipy import stats
    rows = []
    for wval in sorted(long_df[within_col].dropna().unique(), key=str):
        sub = long_df[long_df[within_col] == wval]
        # One row per subject at this within level (already true in a
        # complete-cases long_df, but averaged defensively in case a
        # caller passes something less strict).
        means = (sub.groupby([subject_col, between_col],
                                  observed=True, dropna=False)["y"]
                        .mean().reset_index())
        groups = sorted(means[between_col].dropna().unique(), key=str)
        if len(groups) < 2:
            continue
        pvals, meta = [], []
        for i in range(len(groups)):
            for j in range(i + 1, len(groups)):
                a = means.loc[means[between_col] == groups[i],
                                    "y"].dropna().values
                b = means.loc[means[between_col] == groups[j],
                                    "y"].dropna().values
                if len(a) < 2 or len(b) < 2:
                    continue
                res = stats.ttest_ind(a, b, equal_var=False)
                p = res.pvalue
                pooled = np.sqrt((a.var(ddof=1) + b.var(ddof=1)) / 2)
                d = float((a.mean() - b.mean()) / pooled) if pooled > 0 \
                        else float("nan")
                try:
                    ci = res.confidence_interval(confidence_level=0.95)
                    ci_lo, ci_hi = float(ci.low), float(ci.high)
                except Exception:
                    ci_lo, ci_hi = float("nan"), float("nan")
                pvals.append(float(p))
                meta.append((str(groups[i]), str(groups[j]), d,
                              ci_lo, ci_hi))
        if not pvals:
            continue
        # Holm-Bonferroni step-down, same as _pairwise_within_simple's
        # own, scoped to this within level's own family of pairs.
        order = np.argsort(pvals)
        m = len(pvals)
        p_adj = [None] * m
        prev = 0.0
        for rank, idx in enumerate(order):
            adj = min(1.0, max(prev, pvals[idx] * (m - rank)))
            p_adj[idx] = adj
            prev = adj
        for (ga, gb, d, ci_lo, ci_hi), p, pa in zip(meta, pvals, p_adj):
            rows.append({
                "group_a": f"{wval} · {ga}",
                "group_b": f"{wval} · {gb}",
                "test": "Welch t-test (simple effect)",
                "p_value": p, "p_adjusted": pa,
                "posthoc_method": "Holm-Bonferroni",
                "effect_size": d, "effect_name": "Cohen's d",
                "ci_low": ci_lo, "ci_high": ci_hi,
                "significant": bool(pa < alpha),
            })
    return rows


# ── Multi-factor engine (2+ between OR 2+ within) ─────────────────
def _run_mixedlm(long_df, subject_col, between_cols, within_cols,
                     var, stratum_label, cfg):
    """Multi-factor mixed ANOVA via OLS with subject as a fixed
    absorbing factor.

    Within-subject terms and their interactions with between factors
    are tested against the residual of that model (subject-level
    variability is soaked up by the subject dummies). Terms made only
    of between factors are tested on each subject's mean against the
    variation between subjects, the error stratum of a split-plot
    ANOVA. Compared with ``MixedLM +
    wald_test_terms`` this route:

    * uses ``sm.stats.anova_lm`` whose API has been stable across
      statsmodels versions,
    * always returns proper F / df / p (not just Wald χ²),
    * partial η² is directly computable from the sums-of-squares
      column, so effect sizes are available for free.

    Only trade-off: the subject term itself is fitted as a fixed
    effect (not random), so the model degrees of freedom are larger
    than a MixedLM would report. For the F-tests on our factors of
    interest this makes no practical difference.

    Returns
    -------
    tuple  (results_rows, posthoc_rows)
        results_rows carry one entry per main / interaction term.
        posthoc_rows carry pairwise contrasts for every significant
        main effect with 3+ levels: independent-t for between
        factors, paired-t on subject means for within factors, with
        Holm-Bonferroni correction inside each (variable, stratum,
        factor) family. Interactions are omitted (simple-effects
        deferred to a later release).
    """
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    import warnings as _w

    fixed_cols = list(between_cols) + list(within_cols)
    fx_terms = [f"C(Q('{c}'))" for c in fixed_cols]
    subject_term = f"C(Q('{subject_col}'))"
    formula = f"y ~ {subject_term} + {' * '.join(fx_terms)}"

    try:
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            fit = smf.ols(formula, data=long_df).fit()
            aov = sm.stats.anova_lm(fit, typ=2)
    except Exception as e:
        print(f"  [mixed_anova/OLS] {var} [{stratum_label}] "
                  f"model failed: {e}")
        return [], []

    # Subject count, not row count: long_df has one row per (subject ×
    # every within-level combination), so len(long_df) is subjects ×
    # levels, not subjects. n_cell_min/max are unaffected — they
    # already group by fixed_cols (between AND within together), so
    # each cell is genuinely "subjects at that one cell", not
    # multiplied by the within-level count.
    n_total = int(long_df[subject_col].nunique())
    n_cell_min = int(long_df.groupby(fixed_cols).size().min())
    n_cell_max = int(long_df.groupby(fixed_cols).size().max())
    ss_residual = float(aov.loc["Residual", "sum_sq"]) \
                        if "Residual" in aov.index else float("nan")

    def _readable(t):
        # Convert 'C(Q('Genotype')):C(Q('Timepoint'))' → 'Genotype × Timepoint'
        parts = [p.replace("C(Q('", "").replace("'))", "")
                    for p in t.split(":")]
        return " × ".join(parts)

    # A term made only of between factors is constant within a subject,
    # so the subject dummies absorb it entirely: in the model above its
    # F is numerical residue tested against the within-subject residual.
    # Its error term is the variation between subjects, which is the
    # residual of the between factors fitted on each subject's mean
    # (the between-subjects stratum of a split-plot ANOVA).
    between_set = set(between_cols)
    aov_between, df_between = None, float("nan")
    try:
        subj = (long_df.groupby([subject_col] + list(between_cols),
                                observed=True)["y"].mean().reset_index())
        b_terms = [f"C(Q('{c}'))" for c in between_cols]
        with _w.catch_warnings():
            _w.simplefilter("ignore")
            fit_b = smf.ols(f"y ~ {' * '.join(b_terms)}", data=subj).fit()
            aov_between = sm.stats.anova_lm(fit_b, typ=2)
        df_between = float(fit_b.df_resid)
    except Exception as e:
        print(f"  [mixed_anova/OLS] {var} [{stratum_label}] "
                  f"between-subjects stratum failed: {e}")
    ss_resid_between = (float(aov_between.loc["Residual", "sum_sq"])
                        if aov_between is not None
                        and "Residual" in aov_between.index
                        else float("nan"))

    def _is_between(term_raw):
        parts = [p.replace("C(Q('", "").replace("'))", "")
                 for p in term_raw.split(":")]
        return all(p in between_set for p in parts)

    rows = []
    for term_raw, r in aov.iterrows():
        if term_raw in ("Residual", subject_term):
            continue
        df_den, ss_err = float(fit.df_resid), ss_residual
        if _is_between(term_raw):
            if aov_between is None or term_raw not in aov_between.index:
                continue
            r = aov_between.loc[term_raw]
            df_den, ss_err = df_between, ss_resid_between
        ss = float(r.get("sum_sq", float("nan")))
        df_num = float(r.get("df", float("nan")))
        F = float(r.get("F", float("nan")))
        p = float(r.get("PR(>F)", float("nan")))
        # Partial η² = SS_term / (SS_term + SS_error of the term's stratum)
        if ss == ss and ss_err == ss_err and (ss + ss_err) > 0:
            pe2 = ss / (ss + ss_err)
        else:
            pe2 = float("nan")
        rows.append({
            "variable":       var,
            "stratum":        stratum_label or "all",
            "compare_cols":   " × ".join(fixed_cols),
            "mode":           "mixed ANOVA (multi-factor OLS)",
            "engine":         "statsmodels.OLS (subject absorbed)",
            "term":           _readable(term_raw),
            "term_raw":       term_raw,
            "df1":            df_num,
            "df2":            df_den,
            "F":              F,
            "p_value":        p,
            "effect_size":    pe2,
            "effect_size_type": "partial η²",
            "ci_low":         float("nan"),
            "ci_high":        float("nan"),
            "significant":    bool(p < cfg["alpha"]) if p == p else False,
            "n_total":        n_total,
            "n_cell_min":     n_cell_min,
            "n_cell_max":     n_cell_max,
            "paired":         True,
            "subject_col":    subject_col,
            "sphericity_epsilon": "",
            "sphericity_note":    "OLS with subject dummies "
                                            "(no sphericity assumed)",
            "model_note":         (f"OLS multi-factor {len(between_cols)} "
                                            f"between × {len(within_cols)} within"),
        })

    # ── Pairwise post-hoc for significant main effects ────────────
    # Independent-t across between factors, paired-t on subject means
    # across within factors. Interactions are skipped (simple-effects
    # would require a second pass per level of the OTHER factor and
    # inflate the CSV size; deferred to a later release).
    ph_rows = []
    try:
        from itertools import combinations
        from scipy import stats as _stats

        # Post-hoc for every main-effect row with 3+ levels, regardless
        # of its own significance: Holm-adjusted pairwise t-tests
        # already control their own familywise error rate, and each
        # pair below carries its own `significant` from its own
        # adjusted p-value.
        for term_raw, r in aov.iterrows():
            if term_raw in ("Residual", subject_term):
                continue
            if ":" in term_raw:
                continue   # interaction — skip
            factor = _readable(term_raw)
            is_within = factor in within_cols
            levels = sorted(long_df[factor].dropna().unique(),
                              key=str)
            if len(levels) < 3:
                continue   # 2 levels: the F row already IS the test

            raw_pairs = []
            for a, b in combinations(levels, 2):
                if is_within:
                    # Paired on subject means (average across the
                    # other within factor's cells first).
                    ma = (long_df[long_df[factor] == a]
                              .groupby(subject_col)["y"].mean())
                    mb = (long_df[long_df[factor] == b]
                              .groupby(subject_col)["y"].mean())
                    common = ma.index.intersection(mb.index)
                    va = ma.loc[common].to_numpy()
                    vb = mb.loc[common].to_numpy()
                    if len(va) < 2:
                        p_raw, tstat = float("nan"), float("nan")
                    else:
                        tstat, p_raw = _stats.ttest_rel(va, vb,
                                                              nan_policy="omit")
                        p_raw  = float(p_raw)
                        tstat  = float(tstat)
                    est = float(np.nanmean(va - vb))
                else:
                    # Between factor: subject-level means (one per
                    # subject) then Welch independent-t across the
                    # two groups.
                    ma = (long_df[long_df[factor] == a]
                              .groupby(subject_col)["y"].mean())
                    mb = (long_df[long_df[factor] == b]
                              .groupby(subject_col)["y"].mean())
                    if len(ma) < 2 or len(mb) < 2:
                        p_raw, tstat = float("nan"), float("nan")
                    else:
                        tstat, p_raw = _stats.ttest_ind(
                            ma.to_numpy(), mb.to_numpy(),
                            equal_var=False, nan_policy="omit")
                        p_raw = float(p_raw); tstat = float(tstat)
                    est = float(np.nanmean(ma) - np.nanmean(mb))
                # Column names match the 1×1-path posthoc rows
                # above (test/p_value/p_adjusted/posthoc_method/
                # effect_size/effect_name), so posthoc.csv uses one
                # consistent schema regardless of which path produced
                # a row. `factor` names the factor compared;
                # `compare_col` is set alongside it purely for
                # cross-engine consistency, so a reader scanning
                # posthoc.csv for "which factor" never has to remember
                # which column a given engine happened to use.
                raw_pairs.append({
                    "variable":     var,
                    "stratum":      stratum_label or "all",
                    "test":         ("Paired t-test" if is_within
                                        else "Welch t-test"),
                    "posthoc_method": "Holm-Bonferroni",
                    "compare_col":  factor,
                    "factor":       factor,
                    "group_a":      str(a),
                    "group_b":      str(b),
                    "effect_size":  est,
                    "effect_name":  "Mean difference",
                    "statistic":    tstat,
                    "p_value":      p_raw,
                })

            # Holm within this (variable, factor) family.
            if raw_pairs:
                pv = np.array([r["p_value"] for r in raw_pairs],
                                 dtype=float)
                order = np.argsort(pv)
                m = len(pv)
                adj = np.empty(m)
                prev = 0.0
                for i, k in enumerate(order):
                    a = (m - i) * pv[k]
                    prev = max(prev, a)
                    adj[k] = min(1.0, prev if prev == prev else 1.0)
                for r, a in zip(raw_pairs, adj):
                    r["p_adjusted"] = float(a)
                    r["significant"] = bool(a < cfg["alpha"])
                ph_rows.extend(raw_pairs)
    except Exception as e:
        # A failing post-hoc step must not lose the main effects
        # already in results_rows.
        print(f"  [mixed_anova/OLS] {var} [{stratum_label}] "
                  f"posthoc failed: {e}")

    return rows, ph_rows


# ── Core routine ───────────────────────────────────────────────────
def process_mixed_anova(preprocessed_path: str, output_folder: str,
                          between_col=None, within_col=None,
                          subject_col: str = None,
                          between_cols: list = None,
                          within_cols: list = None,
                          stratify_cols: list = None,
                          selected_variables: list = None,
                          on_progress=None, config: dict = None) -> None:
    """
    Mixed-design ANOVA over every measure column.

    Accepts either the legacy singleton kwargs (``between_col``,
    ``within_col``) for backward compatibility, or the new list
    kwargs (``between_cols``, ``within_cols``) that unlock multi-
    factor designs (2×1, 1×2, 2×2). The engine is chosen
    automatically:

        * 1 between × 1 within → repeated_anova.mixed_anova
        * anything else        → statsmodels.MixedLM

    Writes results.csv + posthoc.csv under ``output_folder`` using
    the shared schema, so run.build_summary reads them unchanged.
    """
    # Normalise the between/within specification into lists.
    if between_cols is None:
        between_cols = [between_col] if between_col else []
    if within_cols is None:
        within_cols = [within_col] if within_col else []
    between_cols = [c for c in between_cols if c]
    within_cols  = [c for c in within_cols if c]
    if not between_cols or not within_cols:
        raise ValueError(
            "process_mixed_anova needs at least one between and one "
            "within factor.")
    if subject_col is None:
        raise ValueError("process_mixed_anova needs a subject_col.")

    cfg = {**DEFAULT_CONFIG, **(config or {})}
    os.makedirs(output_folder, exist_ok=True)

    df = pd.read_csv(preprocessed_path)
    # Fail loudly and early when the data cannot support the design.
    # Without this the per-variable fits all fail internally, no
    # results.csv is written, and the run ends with neither a report
    # nor an explanation.
    _within = list(within_cols) if within_cols else (
        [within_col] if within_col else [])
    _validate_repeated_measures(df, subject_col, _within)
    cols = _classify_columns(df)
    if selected_variables is None:
        selected_variables = cols["measure"]
    # Silence the scipy divide-by-zero warning storm by
    # pruning columns that are essentially unusable (>90 % NaN or
    # zero variance). These variables would produce NaN F-stats and
    # NaN p-values anyway, so nothing of substance is lost.
    selected_variables, _dropped = _drop_degenerate_measures(
        df, selected_variables, max_nan_frac=0.90)
    if _dropped:
        print(f"  [mixed_anova] dropped {len(_dropped)} degenerate "
                  f"variable(s) (>90 % NaN or zero variance)")

    all_factor_cols = [subject_col] + between_cols + within_cols
    for c in all_factor_cols:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found in preprocessed data.")

    stratify_cols = [c for c in (stratify_cols or [])
                       if c in df.columns and c not in all_factor_cols]
    if stratify_cols:
        from itertools import product
        strata = list(product(*[sorted(df[c].dropna().unique())
                                     for c in stratify_cols]))
    else:
        strata = [()]

    use_split_plot = (len(between_cols) == 1 and len(within_cols) == 1)
    pg = _tables() if use_split_plot else None

    # Convenience singletons for the 1×1 path.
    b1 = between_cols[0]; w1 = within_cols[0]

    total   = len(selected_variables) * len(strata)
    current = 0
    results_rows = []
    posthoc_rows = []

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
            if var not in sdf.columns:
                continue

            long_df = (sdf[[subject_col] + between_cols + within_cols
                                + [var]]
                            .rename(columns={var: "y"})
                            .dropna(subset=["y"]))
            if long_df.empty:
                continue

            # Complete cases only: keep subjects whose row appears in
            # every (within1 × within2 × …) cell of their between group.
            pivot = long_df.pivot_table(
                index=[subject_col] + between_cols,
                columns=within_cols,
                values="y", aggfunc="mean")
            pivot = pivot.dropna(how="any")
            if pivot.empty:
                continue
            keep_subj = set(pivot.reset_index()[subject_col])
            long_df = long_df[long_df[subject_col].isin(keep_subj)]

            # Subject count, not row count (see _run_mixedlm's comment
            # above). n_cell_min/max need no change: grouping by
            # between_cols + within_cols together already gives
            # per-cell SUBJECT counts, not row counts multiplied by
            # anything.
            n_total = int(long_df[subject_col].nunique())
            cell_counts = long_df.groupby(between_cols + within_cols).size().values
            n_cell_min = int(cell_counts.min()) if len(cell_counts) else 0
            n_cell_max = int(cell_counts.max()) if len(cell_counts) else 0

            # ── Multi-factor path: route to MixedLM engine ─────────
            if not use_split_plot:
                _rr, _pp = _run_mixedlm(
                    long_df, subject_col, between_cols, within_cols,
                    var, stratum_label, cfg)
                results_rows.extend(_rr)
                posthoc_rows.extend(_pp)
                continue

            # ── 1×1 classical path: split-plot ANOVA ───────────────
            try:
                aov = pg.mixed_anova(dv="y", within=w1,
                                            subject=subject_col,
                                            between=b1,
                                            data=long_df)
            except Exception as e:
                print(f"  [mixed_anova] {var} [{stratum_label}] failed: {e}")
                continue

            # aov has rows: [between, within, interaction]; the within
            # and interaction rows carry p-GG-corr when the
            # Greenhouse-Geisser correction applies.
            def _rget(row, *keys, default=None):
                for k in keys:
                    if k in row.index:
                        v = row[k]
                        if pd.notna(v): return v
                return default

            for _, r in aov.iterrows():
                src  = _rget(r, "Source", default="unknown")
                p_gg = _result_col(r, "p-GG-corr", "p-GG-Corr", "p_GG_corr")
                p    = _result_col(r, "p-unc", "p-uncorrected", "PR(>F)",
                                          "p", "p_unc")
                if p is None and p_gg is None:
                    print(f"  [mixed_anova] {var} [{stratum_label}] "
                              f"row '{src}' has no p-value column; skipped.")
                    continue
                p_used = float(p_gg) if p_gg is not None else float(p)
                eps  = _rget(r, "eps")
                np2  = _rget(r, "np2", "n2p", "eta2p", default=float("nan"))
                F    = _rget(r, "F", default=float("nan"))
                df1  = _rget(r, "DF1", "ddof1", "DF", default=float("nan"))
                df2  = _rget(r, "DF2", "ddof2", default=float("nan"))
                results_rows.append({
                    "variable":       var,
                    "stratum":        stratum_label or "all",
                    "compare_cols":   f"{b1} × {w1}",
                    "mode":           "mixed ANOVA",
                    "engine":         "split-plot ANOVA",
                    # The interaction named as in the mixed model.
                    "term":           (f"{b1} x {w1}" if src == "Interaction"
                                       else str(src)),
                    "term_raw":       str(src),
                    "df1":            float(df1) if df1 == df1 else float("nan"),
                    "df2":            float(df2) if df2 == df2 else float("nan"),
                    "F":              float(F) if F == F else float("nan"),
                    "p_value":        p_used,
                    "effect_size":    float(np2),
                    "effect_size_type": "partial η²",
                    "ci_low":         float("nan"),
                    "ci_high":        float("nan"),
                    "significant":    bool(p_used < cfg["alpha"]),
                    "n_total":        n_total,
                    "n_cell_min":     n_cell_min,
                    "n_cell_max":     n_cell_max,
                    "paired":         True,
                    "subject_col":    subject_col,
                    "sphericity_epsilon": ("" if eps is None
                                                  else f"{float(eps):.3f}"),
                    "sphericity_note":    ("GG-corrected" if p_gg is not None
                                                  else ""),
                    "model_note":         "mixed ANOVA (1 between × 1 within)",
                })

            # Post-hoc: all three directions run unconditionally, not
            # gated on the associated main effect / interaction
            # reaching significance: Tukey/Welch/Holm-Bonferroni each
            # already control their own familywise error rate
            # independent of the parent effect's own p-value, and
            # every row below still carries its own `significant` from
            # its own adjusted p-value.

            for ph in _pairwise_between_marginal(
                        long_df, subject_col, b1, w1,
                        cfg["alpha"]):
                posthoc_rows.append({
                    "variable":    var,
                    "stratum":     stratum_label or "all",
                    "compare_col": b1,
                    "source":      b1,
                    **ph,
                })

            for ph in _pairwise_within_simple(
                        long_df, subject_col, b1, w1,
                        cfg["alpha"]):
                posthoc_rows.append({
                    "variable":    var,
                    "stratum":     stratum_label or "all",
                    "compare_col": w1,
                    "source":      f"{w1} | {b1}",
                    **ph,
                })

            # The other half of the interaction's own decomposition —
            # see _pairwise_between_simple's own docstring: does the
            # BETWEEN factor matter at each WITHIN level?
            for ph in _pairwise_between_simple(
                        long_df, subject_col, b1, w1,
                        cfg["alpha"]):
                posthoc_rows.append({
                    "variable":    var,
                    "stratum":     stratum_label or "all",
                    "compare_col": b1,
                    "source":      f"{b1} | {w1}",
                        **ph,
                    })

    if results_rows:
        pd.DataFrame(results_rows).to_csv(
            os.path.join(output_folder, "results.csv"), index=False)
    if posthoc_rows:
        pd.DataFrame(posthoc_rows).to_csv(
            os.path.join(output_folder, "posthoc.csv"), index=False)
