"""
Repeated measures as a mixed model: value ~ factors (sum-coded, every
interaction) + (1 | subject).

The default route for every repeated-measures test in the VisoSuite apps:
the families detected from column names (intensities, phases,
stimulations, conditions, level families) and the Within and Mixed
designs. A repeated-measures ANOVA needs a value in every cell of a
subject and leaves out the whole subject when one is missing (a missing
recording, a removed outlier); this model keeps every value it has, so a
subject missing one cell still counts in the others. The complete-case
ANOVA stays available as the alternative.

Per variable and stratum:
  * results.csv: one F test per term, F = Wald χ² / df1, with the
    denominator degrees of freedom by containment: a term made only of
    between-subject factors is tested against the subjects (subjects - 1
    - its between-subject parameters), a term that includes a
    within-subject factor against the within-subject residual
    (observations - subjects - the within-subject parameters). With no
    value missing this reproduces the repeated-measures and mixed ANOVA
    exactly; the Wald χ² itself is asymptotic and gives p-values that are
    too small with the 10-20 subjects of a typical experiment. Partial η²
    = F·df1 / (F·df1 + df2), as from the ANOVA.
  * posthoc.csv: pairwise differences of estimated marginal means, for
    each factor overall and within each level of every other factor, as
    t tests with the same degrees of freedom (the within-subject residual
    when the factor compared varies within subjects, the subjects'
    otherwise), Holm-corrected within each family, with the difference
    divided by an SD as a standardised effect (d): the SD of one value
    within a subject when the factor varies within subjects, the SD of
    one value across subjects (subject + residual variance) when it
    varies between them, so a between-group d reads like Cohen's d (the
    SD used is the row's sd column); and its
    confidence interval from the t distribution with the same degrees of
    freedom, Bonferroni-adjusted for the comparisons of the family
    (ci_low, ci_high; 95 % familywise).

Two options, off by default:
  * nested_col: a level nested in the subject (recordings of the same
    animal, sessions of the same sample) gets its own random intercept,
    value ~ factors + (1 | subject) + (1 | subject:nested). A within-
    subject factor that is constant within each nested unit (the
    condition of a recording) is tested against the between-unit stratum
    (units - subjects - its parameters), one that varies within the units
    (the stimuli of a recording) against the within-unit residual
    (observations - units - its parameters); d is the difference divided
    by the SD of a single value within a subject, sqrt(unit variance +
    residual variance).
  * a binary (0/1) or count outcome is not fitted here: it goes to
    discrete_models (logistic or Poisson GEE, the subject as the cluster).
  * reference: {factor: level}. That factor's comparisons are each level
    against the reference, and its simple effects form one family across
    every level of the other factors (each treatment against control at
    each stimulus, Holm-corrected together).

REML fit; the optimisers lbfgs, bfgs, Powell and Nelder-Mead are tried in
that order and the first converged fit with finite standard errors is
kept; when none converges, the measurement is reported as not analysed. When the full model
cannot be estimated (empty cells leave interaction parameters with no
data), the highest-order interactions are dropped one order at a time,
down to the main effects, and the model note says so. With fewer than 3
subjects, no factor with two or more levels, or no model that fits, the
variable gets no row: the reason is printed in the form the apps'
not_analysed.csv reads ("[repeated_mixed] <variable> [<stratum>] failed:
<reason>").
"""
from __future__ import annotations

import os
import warnings
from itertools import combinations, product

import numpy as np
import pandas as pd

MODE = "mixed-effects (random intercept per subject)"
TEST = "F (mixed model)"


def _design_info(model):
    """The patsy design of a formula-built statsmodels model (statsmodels
    0.14 keeps it as data.design_info, 0.15 as data.model_spec)."""
    data = model.data
    info = getattr(data, "design_info", None)
    return info if info is not None else getattr(data, "model_spec")


def quiet(func):
    """Run *func* without statsmodels' convergence and numerical warnings
    (and NumPy's runtime warnings): every failure they announce is handled
    explicitly, a model that does not fit or converge being reported as
    not analysed, so on the console they are noise."""
    import functools

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            try:
                from statsmodels.tools.sm_exceptions import (
                    ConvergenceWarning, HessianInversionWarning,
                    ValueWarning)
                for w in (ConvergenceWarning, HessianInversionWarning,
                          ValueWarning):
                    warnings.simplefilter("ignore", w)
            except Exception:                           # noqa: BLE001
                pass
            return func(*args, **kwargs)
    return wrapper


def holm(p):
    """Holm-adjusted p-values; NaN stays NaN and is not counted."""
    p = np.asarray(p, dtype=float)
    out = np.full(len(p), np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    if not len(ok):
        return out
    order = ok[np.argsort(p[ok])]
    m, running = len(order), 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def ordered_levels(values, col=None, level_order=None):
    """The levels of *col* in display order: *level_order(col, values)*
    when it gives one, else numeric when every level is a number, else
    alphabetical."""
    vals = [str(v) for v in pd.unique(pd.Series(values).dropna())]
    if level_order is not None:
        given = level_order(col, vals)
        if given:
            given = [str(v) for v in given if str(v) in vals]
            return given + [v for v in vals if v not in given]
    try:
        return sorted(vals, key=float)
    except ValueError:
        return sorted(vals)


def residual_check(fit, alpha: float = 0.05):
    """(Shapiro-Wilk p of the model's conditional residuals, a verdict).
    The verdict names the remedy when the residuals are not normal: a
    log or Box-Cox transform on the Preprocessing step."""
    from scipy import stats
    try:
        resid = np.asarray(fit.resid, dtype=float)
        resid = resid[np.isfinite(resid)]
    except Exception:                                   # noqa: BLE001
        return np.nan, ""
    if resid.size < 3 or np.ptp(resid) == 0:
        return np.nan, ""
    if resid.size > 5000:
        resid = np.random.default_rng(0).choice(resid, 5000, replace=False)
    p = float(stats.shapiro(resid).pvalue)
    if p >= alpha:
        return p, "residuals normal"
    return p, ("residuals not normal: consider a log or Box-Cox transform "
               "on the Preprocessing step")


@quiet
def subject_model_rows(long_df, var_name, fixed_cols, factors, subject_col,
                       stratify_cols=None, alpha=0.05, level_order=None,
                       subject_word="subject", nested_col=None,
                       reference=None):
    """Fit the model to *long_df* (columns "value", *subject_col*, the
    factors and the strata) and return (results rows, posthoc rows).
    *fixed_cols* vary between subjects, *factors* within them; both enter
    the model the same way, every interaction included. *nested_col* and
    *reference*: see the module docstring. A binary or count outcome is
    handed over to discrete_models.discrete_rows (logistic or Poisson GEE
    with the subject as the cluster), which returns the same schema."""
    import patsy
    import statsmodels.formula.api as smf
    from scipy import stats

    from discrete_models import discrete_rows, outcome_kind
    kind = outcome_kind(long_df["value"]) if "value" in long_df else ""
    if kind in ("binary", "count") and not nested_col:
        return discrete_rows(long_df, var_name, fixed_cols, factors,
                             subject_col, stratify_cols, alpha,
                             level_order=level_order, kind=kind)

    stratify_cols = [c for c in (stratify_cols or []) if c in long_df]
    if stratify_cols:
        groups = list(long_df.groupby(stratify_cols, dropna=True))
    else:
        groups = [((), long_df)]
    results, posthoc = [], []
    for key, sdf in groups:
        key = key if isinstance(key, tuple) else (key,)
        stratum = (" / ".join(f"{c}={v}" for c, v in zip(stratify_cols, key))
                   if stratify_cols else "all")
        terms = [c for c in list(dict.fromkeys(list(fixed_cols)
                                               + list(factors)))
                 if c in sdf]
        nested = nested_col if nested_col and nested_col in sdf else None
        work = sdf.dropna(subset=["value", subject_col] + terms
                          + ([nested] if nested else [])).copy()
        for c in terms + [subject_col]:
            work[c] = work[c].astype(str)
        if nested:
            work["_unit"] = (work[subject_col] + "|"
                             + work[nested].astype(str))
            # A level that never splits a subject (one unit per subject)
            # is the subject itself: its variance cannot be told apart.
            if work["_unit"].nunique() <= work[subject_col].nunique():
                nested = None
        terms = [c for c in terms if work[c].nunique() >= 2]
        n_subjects = int(work[subject_col].nunique())
        if work["value"].nunique() < 2:
            _not_tested(var_name, stratum, "every value is the same")
            continue
        base = {"variable": var_name, "stratum": stratum,
                "compare_cols": " + ".join(terms),
                "mode": MODE.replace("subject", subject_word),
                "module": "repeated_mixed", "engine": "statsmodels MixedLM",
                "subject_col": subject_col, "paired": True,
                "n_total": n_subjects}
        if not terms or n_subjects < 3:
            _not_tested(var_name, stratum,
                        f"too few {subject_word}s (fewer than 3) or no "
                        f"factor that varies")
            continue
        levels = {c: ordered_levels(work[c], c, level_order) for c in terms}
        for c in terms:
            work[c] = pd.Categorical(work[c], categories=levels[c])
        cell = work.groupby(terms, observed=True)[subject_col].nunique()
        base["n_cell_min"] = int(cell.min())
        base["n_cell_max"] = int(cell.max())
        coded = " + ".join(f"C(Q('{c}'), Sum)" for c in terms)
        fit, order, unit_dropped = None, len(terms), False
        unconverged = False
        boundary_note = ""
        var_y = float(np.nanvar(work["value"]))
        while fit is None and order >= 1:
            rhs = f"({coded})**{order}" if len(terms) > 1 else coded
            X_fe = np.asarray(patsy.dmatrix(rhs, work), dtype=float)
            if np.linalg.matrix_rank(X_fe) < X_fe.shape[1]:
                # Empty cells: some parameters have no data of their own.
                order -= 1
                continue
            # With a nested level, a unit variance estimated at zero (its
            # boundary) can leave the fit without standard errors; the model
            # is then the same without that intercept, fitted so, with the
            # between-unit degrees of freedom kept.
            stalled = []
            for with_unit in ((True, False) if nested else (False,)):
                for method in ("lbfgs", "bfgs", "powell", "nm"):
                    try:
                        with warnings.catch_warnings():
                            warnings.simplefilter("ignore")
                            extra = ({"re_formula": "1",
                                      "vc_formula": {"unit": "0 + C(_unit)"}}
                                     if with_unit else {})
                            candidate = smf.mixedlm(
                                f"value ~ {rhs}", data=work,
                                groups=work[subject_col], **extra).fit(
                                reml=True, method=method)
                        # A fit with no residual variation left is
                        # degenerate (cells without variation), even when
                        # its standard errors come out finite.
                        if (np.all(np.isfinite(candidate.bse_fe))
                                and np.isfinite(candidate.scale)
                                and candidate.scale > 1e-12 * max(var_y, 1e-300)):
                            # Only a converged fit is used: an optimiser
                            # that stops early (typically with the
                            # subject variance near zero) leaves p-values
                            # that another optimiser moves.
                            if not candidate.converged:
                                unconverged = True
                                stalled.append((candidate, with_unit))
                                continue
                            fit = candidate
                            unit_dropped = bool(nested and not with_unit)
                            break
                    except Exception:                   # noqa: BLE001
                        continue
                if fit is not None:
                    break
            if fit is None and stalled:
                fit, unit_dropped, boundary_note = _boundary_fit(
                    stalled, var_y, subject_word, nested)
            if fit is None and unconverged:
                break
            if fit is None:
                order -= 1
        if fit is None:
            reason = ("the mixed model did not converge with any optimiser"
                      if unconverged else
                      "the mixed model could not be estimated (empty cells "
                      "or cells without variation)")
            fb_res, fb_ph = complete_case_rows(
                sdf, var_name, [c for c in fixed_cols if c in terms],
                [c for c in factors if c in terms], subject_col, alpha,
                reason, stratum)
            if fb_res:
                results += fb_res
                posthoc += fb_ph
            else:
                _not_tested(var_name, stratum, reason + "; the "
                            "complete-case test could not be computed either")
            continue
        unit_var = (float(np.ravel(fit.vcomp)[0])
                    if nested and not unit_dropped
                    and len(np.ravel(fit.vcomp)) else 0.0)
        resid_sd = (float(np.sqrt(fit.scale + unit_var)) if fit.scale > 0
                    else np.nan)
        # The model assumes normal residuals; Shapiro-Wilk on the
        # conditional residuals says when they are not, and what to do.
        res_p, res_check = residual_check(fit)
        # A comparison between subjects is standardised by the SD of one
        # value across subjects (subject + residual variance), one within
        # subjects by the SD of one value within a subject.
        try:
            subj_var = max(float(np.ravel(fit.cov_re)[0]), 0.0)
        except Exception:                               # noqa: BLE001
            subj_var = np.nan
        total_sd = (float(np.sqrt(fit.scale + unit_var + subj_var))
                    if fit.scale > 0 and np.isfinite(subj_var) else np.nan)
        note = (f"REML fit, random intercept per {subject_word}"
                + (f" and per {nested} within {subject_word}"
                   if nested else "")
                + (f" (the variance between {nested}s was estimated at zero,"
                   f" so it was fitted without that intercept; the "
                   f"between-{nested} degrees of freedom are kept)"
                   if unit_dropped else "")
                + ("" if order == len(terms) else
                   f"; interactions above order {order} dropped (empty "
                   f"cells leave them with nothing to estimate)")
                + boundary_note)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            table = fit.wald_test_terms(skip_single=False,
                                        scalar=True).table
        # Denominator degrees of freedom by containment: a design column
        # that involves a within-subject factor belongs to the within
        # stratum, any other (but the intercept) to the between stratum.
        # With a nested level, a within-subject factor constant inside each
        # unit varies between units (its own stratum, "unit").
        within = [c for c in factors if c in terms]
        unit_level = ([c for c in within
                       if (work.groupby("_unit")[c].nunique() <= 1).all()]
                      if nested else [])
        inner = [c for c in within if c not in unit_level]
        key = lambda c: f"C(Q('{c}'), Sum)"             # noqa: E731
        names = [n for n in fit.model.exog_names if n != "Intercept"]

        def stratum_of(name):
            if any(key(c) in name for c in inner):
                return "within"
            if any(key(c) in name for c in unit_level):
                return "unit"
            return "between"
        count = {k: sum(stratum_of(n) == k for n in names)
                 for k in ("between", "unit", "within")}
        n_units = int(work["_unit"].nunique()) if nested else len(work)
        df_of = {"between": float(n_subjects - 1 - count["between"]),
                 "unit": float(n_units - n_subjects - count["unit"]),
                 "within": float(len(work) - (n_units if nested
                                              else n_subjects)
                                 - count["within"])}
        if not nested:
            df_of["unit"] = df_of["within"]

        def denominator(term):
            df = df_of[stratum_of(term)]
            return df if df >= 1 else np.nan

        for term, row in table.iterrows():
            if term == "Intercept":
                continue
            readable = (str(term).replace("C(Q('", "")
                        .replace("'), Sum)", "").replace(":", " x "))
            df1 = float(row["df_constraint"])
            df2 = denominator(str(term))
            F = float(row["statistic"]) / df1
            p = (float(stats.f.sf(F, df1, df2))
                 if np.isfinite(F) and np.isfinite(df2) else np.nan)
            eta = (F * df1 / (F * df1 + df2)
                   if np.isfinite(F) and np.isfinite(df2) else np.nan)
            results.append({**base, "term": readable, "test": TEST,
                            "statistic": F, "df1": df1, "df2": df2,
                            "p_value": p,
                            "significant": bool(np.isfinite(p)
                                                and p < alpha),
                            "effect_size": eta,
                            "effect_name": "partial η²",
                            "effect_size_type": "partial η²",
                            "converged": bool(fit.converged),
                            "residual_normality_p": res_p,
                            "residual_check": res_check,
                            "model_note": note})

        grid = pd.DataFrame(list(product(*[levels[c] for c in terms])),
                            columns=terms)
        for c in terms:
            grid[c] = pd.Categorical(grid[c], categories=levels[c])
        grid["value"] = 0.0
        design = _design_info(fit.model)
        X = np.asarray(patsy.build_design_matrices(
            [design], grid, return_type="dataframe")[0], dtype=float)

        def emm(mask):
            return X[np.asarray(mask)].mean(axis=0)

        def contrast(L, df):
            try:
                tt = fit.t_test(L.reshape(1, -1))
                est = float(np.ravel(tt.effect)[0])
                se = float(np.ravel(tt.sd)[0])
                t = est / se
                p = (float(2 * stats.t.sf(abs(t), df))
                     if np.isfinite(t) and np.isfinite(df) else np.nan)
                return est, se, t, p
            except Exception:                           # noqa: BLE001
                return (np.nan,) * 4

        ref = {c: str(v) for c, v in (reference or {}).items()
               if c in terms and str(v) in levels[c]}
        families = []
        for a_col in terms:
            if a_col in ref:
                pairs = [(lv, ref[a_col]) for lv in levels[a_col]
                         if lv != ref[a_col]]
            else:
                pairs = list(combinations(levels[a_col], 2))
            # The compared factor's own stratum sets the t test's df.
            df_t = df_of[stratum_of(key(a_col))]
            df_t = df_t if df_t >= 1 else np.nan
            fam = []
            for a, b in pairs:
                est, se, z, p = contrast(emm(grid[a_col] == a)
                                         - emm(grid[a_col] == b), df_t)
                fam.append({"group_a": a, "group_b": b, "at": "",
                            "est": est, "se": se, "z": z, "p": p,
                            "df": df_t})
            families.append((a_col, "", fam))
            for b_col in terms:
                if b_col == a_col:
                    continue
                across = []
                for lvl in levels[b_col]:
                    fam = []
                    for a, b in pairs:
                        m_a = (grid[a_col] == a) & (grid[b_col] == lvl)
                        m_b = (grid[a_col] == b) & (grid[b_col] == lvl)
                        est, se, z, p = contrast(emm(m_a) - emm(m_b), df_t)
                        fam.append({"group_a": f"{lvl} · {a}",
                                    "group_b": f"{lvl} · {b}",
                                    "at": f"{b_col} = {lvl}", "est": est,
                                    "se": se, "z": z, "p": p, "df": df_t})
                    if a_col in ref:
                        across += fam
                    else:
                        families.append((a_col, b_col, fam))
                if a_col in ref:
                    # Against the reference: one family across the levels.
                    families.append((a_col, b_col, across))
        for a_col, b_col, fam in families:
            adj = holm([f["p"] for f in fam])
            m_fam = max(1, int(np.isfinite([f["p"] for f in fam]).sum()))
            sd_used = (total_sd if stratum_of(key(a_col)) == "between"
                       else resid_sd)
            for f, pa in zip(fam, adj):
                q = (float(stats.t.ppf(1 - alpha / (2 * m_fam), f["df"]))
                     if np.isfinite(f["df"]) else np.nan)
                ok_sd = bool(sd_used and np.isfinite(sd_used))
                lo, hi = ((f["est"] - q * f["se"]) / sd_used,
                          (f["est"] + q * f["se"]) / sd_used) if ok_sd \
                    else (np.nan, np.nan)
                posthoc.append({
                    "variable": var_name, "stratum": stratum,
                    "compare_col": a_col, "factor": a_col,
                    "group_a": str(f["group_a"]), "group_b": str(f["group_b"]),
                    "at": f["at"],
                    "test": ("t, simple effect (mixed model)" if b_col
                             else "t, marginal means (mixed model)"),
                    # The SD that standardises d, not the estimate's
                    # standard error: dispersion is reported as SD only.
                    "estimate": f["est"],
                    "sd": sd_used if ok_sd else np.nan,
                    "statistic": f["z"], "p_value": f["p"],
                    "p_adjusted": pa,
                    "significant": bool(np.isfinite(pa) and pa < alpha),
                    "df": f["df"],
                    "effect_size": (f["est"] / sd_used if ok_sd
                                    else np.nan),
                    "effect_name": "standardised difference",
                    "ci_low": float(np.nanmin([lo, hi])) if ok_sd else np.nan,
                    "ci_high": float(np.nanmax([lo, hi])) if ok_sd else np.nan,
                    "ci_level": (f"{100 * (1 - alpha):g} % familywise "
                                 f"(Bonferroni, {m_fam} comparisons)")})
    return results, posthoc


@quiet
def nested_model_rows(long_df, var_name, fixed_cols, unit_col,
                      subject_col=None, within=(), stratify_cols=None,
                      alpha=0.05, level_order=None):
    """Nested design: a random intercept per *unit_col* (litter, cage,
    cohort) and, with *subject_col*, per subject nested in it (repeated
    values of an animal), fitted by subject_model_rows with the unit in
    the subject's place. A fixed factor constant within every unit is
    tested between units (units - 1 - its parameters); one that varies
    within the units, against the subjects when it is constant within
    each subject (subjects - units - its parameters) and against the
    residual otherwise; *within* (an axis measured within each subject)
    against the residual. Returns (results rows, posthoc rows)."""
    data = long_df.dropna(subset=["value"])
    fixed = [c for c in fixed_cols if c in data]
    between = [c for c in fixed
               if (data.groupby(unit_col)[c].nunique() <= 1).all()]
    inner = ([c for c in fixed if c not in between]
             + [c for c in within if c not in fixed and c in data])
    results, posthoc = subject_model_rows(
        long_df, var_name, between, inner, unit_col, stratify_cols, alpha,
        level_order, subject_word=unit_col, nested_col=subject_col)
    mode = (f"mixed-effects (nested: random intercept per {unit_col}"
            + (f" and per {subject_col} within it" if subject_col else "")
            + ")")
    strata = [c for c in (stratify_cols or []) if c in data]

    def n_of(frame):
        """Animals (the nested level) or values, per row reported."""
        return int(frame[subject_col].nunique() if subject_col
                   else len(frame))
    counts = {"all": (n_of(data), int(data[unit_col].nunique()))}
    if strata:
        for key, part in data.groupby(strata):
            key = key if isinstance(key, tuple) else (key,)
            label = " / ".join(f"{c}={v}" for c, v in zip(strata, key))
            counts[label] = (n_of(part), int(part[unit_col].nunique()))
    for row in results:
        if row.get("module") == "repeated_mixed":
            row["mode"] = mode
        n_total, n_units = counts.get(row.get("stratum"), counts["all"])
        row["n_total"] = n_total
        row["random_col"] = unit_col
        row["random_levels"] = n_units
    return results, posthoc


def _boundary_fit(stalled, var_y, subject_word, nested):
    """(fit, unit dropped, note) from fits whose optimiser reported no
    convergence, or (None, False, ""). With the variance between
    subjects estimated at zero, the boundary of its range, optimisers
    commonly stop there without declaring convergence although the
    solution is reached; such a fit is used when that variance is
    negligible and two optimisers agree on every fixed effect."""
    near_zero = []
    for cand, with_unit in stalled:
        try:
            subj = float(np.ravel(cand.cov_re)[0])
        except Exception:                               # noqa: BLE001
            continue
        if subj <= 1e-4 * max(var_y, 1e-300):
            near_zero.append((cand, with_unit))
    for i, (a, wa) in enumerate(near_zero):
        for b, wb in near_zero[i + 1:]:
            if wa != wb:
                continue
            fa = np.asarray(a.fe_params, dtype=float)
            fb = np.asarray(b.fe_params, dtype=float)
            se = np.asarray(a.bse_fe, dtype=float)
            if np.all(np.abs(fa - fb) <= 1e-3 * (np.abs(fa) + se)):
                best = a if a.llf >= b.llf else b
                return best, bool(nested and not wa), (
                    f"; the variance between {subject_word}s is estimated "
                    f"at zero, where the optimisers report no convergence "
                    f"but agree on every estimate")
    return None, False, ""


def complete_case_rows(long_df, var_name, between, within, subject_col,
                       alpha=0.05, reason="", stratum="all",
                       value_col="value"):
    """(results, posthoc) of the complete-case test for the design of
    *long_df*, used when the model of a measurement cannot be fitted:
    mixed ANOVA (between and within factors), repeated-measures ANOVA
    (two or more within factors), the paired tests (one within factor),
    or the independent-groups tests (between factors only). Each row
    names the fallback and *reason* in `caution` and `model_detail`. A
    subject with several values in one cell enters with their mean.
    Returns ([], []) when that test cannot be computed either."""
    import shutil
    import tempfile
    cols = [c for c in dict.fromkeys([subject_col] + list(between)
                                     + list(within)) if c in long_df]
    data = long_df.dropna(subset=[value_col] + cols)
    if data.empty:
        return [], []
    data = (data.groupby(cols, observed=True, dropna=True)[value_col]
            .mean().reset_index().rename(columns={value_col: "value"}))
    # Every subject with the same value in each cell leaves no error
    # variance: no test is defined, whichever one the design would use.
    factors = [c for c in list(between) + list(within) if c in data]
    if factors and not (data.groupby(factors, observed=True)["value"]
                        .std(ddof=0).fillna(0) > 0).any():
        return [], []
    tmp = tempfile.mkdtemp(prefix="complete_case_")
    try:
        src = os.path.join(tmp, "long.csv")
        data.to_csv(src, index=False)
        cfg = {"alpha": alpha}
        common = dict(preprocessed_path=src, output_folder=tmp,
                      selected_variables=["value"], on_progress=None,
                      config=cfg)
        if between and within:
            from mixed_anova import process_mixed_anova
            process_mixed_anova(between_cols=list(between),
                                within_cols=list(within),
                                subject_col=subject_col, **common)
            how = "mixed ANOVA"
        elif len(within) >= 2:
            from rm_anova_nway import process_rm_anova_nway
            process_rm_anova_nway(within_cols=list(within),
                                  subject_col=subject_col, **common)
            how = "repeated-measures ANOVA"
        elif within:
            from hypothesis_contrast import process_hypothesis_contrast
            process_hypothesis_contrast(compare_col=within[0], paired=True,
                                        subject_col=subject_col,
                                        parallel=False, **common)
            how = "paired test"
        elif len(between) >= 2:
            from nway_anova import process_nway_anova
            process_nway_anova(compare_cols=list(between), **common)
            how = "N-way ANOVA"
        elif between:
            from hypothesis_contrast import process_hypothesis_contrast
            process_hypothesis_contrast(compare_col=between[0],
                                        parallel=False, **common)
            how = "independent-groups test"
        else:
            return [], []
        res_path = os.path.join(tmp, "results.csv")
        ph_path = os.path.join(tmp, "posthoc.csv")
        res = pd.read_csv(res_path) if os.path.isfile(res_path) else None
        ph = pd.read_csv(ph_path) if os.path.isfile(ph_path) else None
    except Exception:                                   # noqa: BLE001
        return [], []
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    if res is None or res.empty or "p_value" not in res:
        return [], []
    # A statistic that is infinite (no variation within the cells leaves
    # no error to test against) is no result either.
    stat = pd.to_numeric(res.get("statistic", res.get("F")),
                         errors="coerce") if ("statistic" in res
                                              or "F" in res) else None
    if stat is not None:
        res = res[~np.isinf(stat)]
    if res.empty or pd.to_numeric(res["p_value"],
                                  errors="coerce").isna().all():
        return [], []
    note = (f"fallback to the complete-case {how}: {reason}" if reason
            else f"complete-case {how}")
    results = []
    for row in res.to_dict("records"):
        row["variable"] = var_name
        row["stratum"] = stratum
        row["caution"] = note
        row["model_detail"] = (note + "; " + str(row.get("model_note")
                                                 or row.get("model_detail")
                                                 or "")).strip("; ")
        row.pop("model_note", None)
        results.append(row)
    posthoc = []
    if ph is not None and not ph.empty:
        for row in ph.to_dict("records"):
            row["variable"] = var_name
            row["stratum"] = stratum
            posthoc.append(row)
    return results, posthoc


def _not_tested(var_name, stratum, reason):
    """Say why *var_name* has no result, in the form not_analysed.csv
    reads."""
    print(f"  [repeated_mixed] {var_name} [{stratum}] failed: {reason}")


def write_rows(output_folder, results, posthoc):
    """results.csv and posthoc.csv in *output_folder*, each written only
    when it has rows."""
    if results:
        pd.DataFrame(results).to_csv(
            os.path.join(output_folder, "results.csv"), index=False)
    if posthoc:
        pd.DataFrame(posthoc).to_csv(
            os.path.join(output_folder, "posthoc.csv"), index=False)


def fit_subject_model(long_df, output_folder, var_name, fixed_cols, factors,
                      subject_col, stratify_cols=None, alpha=0.05,
                      level_order=None, subject_word="subject",
                      nested_col=None, reference=None):
    """subject_model_rows for one variable, written to *output_folder*."""
    results, posthoc = subject_model_rows(
        long_df, var_name, fixed_cols, factors, subject_col, stratify_cols,
        alpha, level_order, subject_word, nested_col, reference)
    write_rows(output_folder, results, posthoc)


def process_repeated_mixed(preprocessed_path: str, output_folder: str,
                           between_cols: list = None,
                           within_cols: list = None,
                           subject_col: str = None,
                           stratify_cols: list = None,
                           selected_variables: list = None,
                           on_progress=None, config: dict = None) -> None:
    """A Within or Mixed design through the model: the table has one row
    per subject and level of the within factor(s); every selected
    variable is fitted on its own. Writes results.csv / posthoc.csv like
    the other engines, and fails loudly when the data cannot support the
    design (no subject repeats a within level)."""
    from preprocessing import validate_repeated_measures

    between_cols = [c for c in (between_cols or []) if c]
    within_cols = [c for c in (within_cols or []) if c]
    if not within_cols:
        raise ValueError("A repeated-measures design needs at least one "
                         "within factor.")
    if not subject_col:
        raise ValueError("A repeated-measures design needs a subject "
                         "column.")
    cfg = config or {}
    os.makedirs(output_folder, exist_ok=True)
    df = pd.read_csv(preprocessed_path)
    validate_repeated_measures(df, subject_col, within_cols)
    for c in [subject_col] + between_cols + within_cols:
        if c not in df.columns:
            raise ValueError(f"Column '{c}' not found in preprocessed data.")
    stratify_cols = [c for c in (stratify_cols or [])
                     if c in df.columns
                     and c not in [subject_col] + between_cols + within_cols]
    if selected_variables is None:
        from preprocessing import classify_columns
        selected_variables = classify_columns(df)["measure"]
    keep = [subject_col] + between_cols + within_cols + stratify_cols
    total = len(selected_variables)
    results, posthoc = [], []
    for i, var in enumerate(selected_variables, start=1):
        if on_progress:
            on_progress(i, total, var)
        if var not in df.columns:
            continue
        long = df[keep + [var]].rename(columns={var: "value"})
        long["value"] = pd.to_numeric(long["value"], errors="coerce")
        if long["value"].dropna().nunique() < 2:
            print(f"  [repeated_mixed] skipped '{var}': its values do not "
                  f"vary.")
            continue
        try:
            res, ph = subject_model_rows(
                long, var, between_cols, within_cols, subject_col,
                stratify_cols, cfg.get("alpha", 0.05))
        except Exception as exc:                        # noqa: BLE001
            print(f"  [repeated_mixed] skipped '{var}': {exc}")
            continue
        results += res
        posthoc += ph
    write_rows(output_folder, results, posthoc)
