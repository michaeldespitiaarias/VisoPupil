"""
Models for measurements that are not continuous, so that a test assumes
the kind of data it is given:

  * binary (every value 0 or 1, both present): logistic model, effects as
    odds ratios;
  * count (non-negative integers, three or more distinct values): Poisson
    model with robust (sandwich) standard errors, which stay valid when
    the counts are overdispersed, effects as rate ratios;
  * a latency with a trial maximum (cox_rows): Cox proportional-hazards
    model, a trial without the event censored at the trial's end, effects
    as hazard ratios (above 1: the event comes sooner).

A binary outcome with complete separation (a cell where every value is 0,
or every value is 1, as when every animal of a group finds the platform)
has no finite maximum-likelihood odds ratio; it is fitted with Firth's
penalised likelihood (Heinze and Schemper 2002) and the same cluster-robust
covariance instead.

Every model is a GEE with the subject as the cluster (exchangeable working
correlation when a subject has several values, so repeated measures stay
repeated), with the bias-reduced covariance of Mancl and DeRouen (2001)
for the 10-20 subjects of a typical experiment. Each factor and
interaction is tested with a Wald test, reported as F = χ² / df1 with
(df1, subjects - 1) degrees of freedom, which is less anti-conservative
than χ² with few subjects. Pairwise comparisons are contrasts of the
estimated marginal means on the link scale, Holm-corrected within each
family, with intervals Bonferroni-adjusted for the family, then
exponentiated into ratios.

discrete_rows has the signature and the output schema of
repeated_mixed.subject_model_rows, which hands binary and count outcomes
over to it. Byte-identical in every VisoSuite app.
"""
from __future__ import annotations

import warnings
from itertools import combinations, product

import numpy as np
import pandas as pd

KIND_NAMES = {"binary": ("logistic GEE", "odds ratio"),
              "count": ("Poisson GEE", "rate ratio")}


from repeated_mixed import quiet


def _design_info(model):
    """The patsy design of a formula-built statsmodels model (statsmodels
    0.14 keeps it as data.design_info, 0.15 as data.model_spec)."""
    data = model.data
    info = getattr(data, "design_info", None)
    return info if info is not None else getattr(data, "model_spec")

def outcome_kind(values) -> str:
    """"binary", "count" or "continuous"."""
    v = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if v.size < 4:
        return "continuous"
    uniq = set(np.unique(v))
    if uniq == {0.0, 1.0}:
        return "binary"
    if (v >= 0).all() and np.allclose(v, np.round(v)) and len(uniq) >= 3:
        return "count"
    return "continuous"


def _firth_logit(X, y, groups, max_iter=200, tol=1e-8):
    """Firth-penalised logistic regression: (params, cluster-robust
    covariance). The score is modified by the hat diagonal so estimates
    stay finite under separation; the covariance is the sandwich over
    *groups* with the G / (G - 1) small-sample factor."""
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        w = p * (1 - p)
        info = X.T @ (X * w[:, None])
        inv = np.linalg.pinv(info)
        sw = X * np.sqrt(w)[:, None]
        h = np.einsum("ij,jk,ik->i", sw, inv, sw)
        step = inv @ (X.T @ (y - p + h * (0.5 - p)))
        if np.max(np.abs(step)) > 5:
            step *= 5 / np.max(np.abs(step))
        beta = beta + step
        if np.max(np.abs(step)) < tol:
            break
    p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
    w = p * (1 - p)
    inv = np.linalg.pinv(X.T @ (X * w[:, None]))
    sw = X * np.sqrt(w)[:, None]
    h = np.einsum("ij,jk,ik->i", sw, inv, sw)
    score = X * (y - p + h * (0.5 - p))[:, None]
    g = pd.Series(np.asarray(groups)).astype(str).to_numpy()
    meat = np.zeros((X.shape[1], X.shape[1]))
    labels = np.unique(g)
    for lab in labels:
        s_g = score[g == lab].sum(axis=0)
        meat += np.outer(s_g, s_g)
    n_g = len(labels)
    cov = inv @ meat @ inv * (n_g / (n_g - 1) if n_g > 1 else 1.0)
    return beta, cov


def _separated(work, terms, value_col):
    """True when some cell of the factors has every value 0 or every 1."""
    cells = work.groupby(terms, observed=True)[value_col].agg(["min", "max"])
    return bool((cells["min"] == cells["max"]).any())


def _holm(pvals):
    p = np.asarray(pvals, dtype=float)
    out = np.full(p.size, np.nan)
    ok = np.flatnonzero(np.isfinite(p))
    order = ok[np.argsort(p[ok])]
    running = 0.0
    m = order.size
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (m - rank) * p[i]))
        out[i] = running
    return out


def _strata(df, stratify_cols):
    cols = [c for c in (stratify_cols or []) if c in df.columns]
    if not cols:
        yield "all", df
        return
    for key, sub in df.groupby(cols, dropna=False):
        key = key if isinstance(key, tuple) else (key,)
        yield " / ".join(f"{c}={v}" for c, v in zip(cols, key)), sub


OVERDISPERSION = 1.5      # Pearson dispersion above which counts are NB
FEW_CLUSTERS = 10         # fewer clusters: the robust covariance is biased


def few_clusters_note(n_clusters):
    """The caution written on a row fitted with a cluster-robust
    covariance on fewer than FEW_CLUSTERS clusters, else ""."""
    if n_clusters >= FEW_CLUSTERS:
        return ""
    return (f"{n_clusters} clusters: with fewer than {FEW_CLUSTERS} the "
            f"robust standard errors can understate the uncertainty; "
            f"read the p-values with caution")


def _not_tested(var_name, stratum, reason):
    print(f"  [discrete_models] {var_name} [{stratum}] failed: {reason}")


@quiet
def discrete_rows(long_df, var_name, fixed_cols, factors, subject_col,
                  stratify_cols=None, alpha=0.05, level_order=None,
                  kind=None, value_col="value", **_ignored):
    """(results, posthoc) for a binary or count outcome, in the schema of
    repeated_mixed.subject_model_rows."""
    import patsy
    import statsmodels.api as sm
    import statsmodels.formula.api as smf
    from scipy import stats

    kind = kind or outcome_kind(long_df[value_col])
    if kind not in KIND_NAMES:
        return [], []
    model_word, ratio_word = KIND_NAMES[kind]
    family = (sm.families.Binomial() if kind == "binary"
              else sm.families.Poisson())
    results, posthoc = [], []
    terms_all = [c for c in dict.fromkeys(list(fixed_cols or [])
                                          + list(factors or []))
                 if c in long_df.columns]
    for stratum, sub in _strata(long_df, stratify_cols):
        model_word, ratio_word = KIND_NAMES[kind]
        cols = [c for c in [subject_col] + terms_all if c] + [value_col]
        work = sub[[c for c in dict.fromkeys(cols)]].dropna().copy()
        work[value_col] = pd.to_numeric(work[value_col], errors="coerce")
        work = work.dropna()
        terms = [c for c in terms_all if work[c].astype(str).nunique() >= 2]
        if not terms:
            _not_tested(var_name, stratum, "no factor with two levels")
            continue
        levels = {}
        for c in terms:
            work[c] = work[c].astype(str)
            found = sorted(work[c].unique(), key=str)
            order = level_order(c, found) if level_order else None
            levels[c] = ([str(v) for v in order if str(v) in found]
                         if order else found)
            work[c] = pd.Categorical(work[c], categories=levels[c])
        if subject_col and subject_col in work.columns:
            groups = work[subject_col].astype(str)
        else:
            groups = pd.Series(np.arange(len(work)).astype(str),
                               index=work.index)
        n_clusters = int(groups.nunique())
        repeated = n_clusters < len(work)
        if n_clusters < 4:
            _not_tested(var_name, stratum, "fewer than 4 subjects")
            continue
        if work[value_col].nunique() < 2:
            _not_tested(var_name, stratum, "every value is the same")
            continue
        rhs = " * ".join(f"C(Q('{c}'), Sum)" for c in terms)
        formula = f"Q('{value_col}') ~ {rhs}"
        firth = kind == "binary" and _separated(work, terms, value_col)
        params = cov = design_info = None
        if firth:
            try:
                y, Xd = patsy.dmatrices(formula, work,
                                        return_type="dataframe")
                params, cov = _firth_logit(np.asarray(Xd, dtype=float),
                                           np.asarray(y, dtype=float).ravel(),
                                           groups.loc[Xd.index])
                design_info = Xd.design_info
            except Exception as exc:                    # noqa: BLE001
                fb = _fallback(work, var_name, value_col, terms, subject_col,
                               stratum, alpha,
                               "the Firth logistic model did not fit")
                if fb[0]:
                    results += fb[0]
                    posthoc += fb[1]
                else:
                    _not_tested(var_name, stratum,
                                f"the Firth logistic model did not fit: {exc}")
                continue
            how = ("Firth-penalised logistic model (complete separation), "
                   "cluster-robust covariance")
        else:
            cov_struct = (sm.cov_struct.Exchangeable() if repeated
                          else sm.cov_struct.Independence())
            fit = None
            for cov_type in ("bias_reduced", "robust"):
                try:
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore")
                        fit = smf.gee(formula, groups=groups, data=work,
                                      family=family,
                                      cov_struct=cov_struct).fit(
                                          cov_type=cov_type)
                    if np.all(np.isfinite(np.asarray(fit.bse))):
                        break
                except Exception:                       # noqa: BLE001
                    fit = None
            if fit is None:
                fb = _fallback(work, var_name, value_col, terms, subject_col,
                               stratum, alpha, f"the {model_word} did not fit")
                if fb[0]:
                    results += fb[0]
                    posthoc += fb[1]
                else:
                    _not_tested(var_name, stratum,
                                f"the {model_word} did not fit")
                continue
            dispersion_note = ""
            if kind == "count":
                # Counts more variable than a Poisson allows (Pearson
                # dispersion above 1.5) are refitted as a negative
                # binomial, alpha by the method of moments: the robust
                # covariance keeps the tests valid either way, the
                # negative binomial weights the observations correctly.
                y = np.asarray(fit.model.endog, dtype=float)
                mu = np.asarray(fit.fittedvalues, dtype=float)
                n_par = len(np.asarray(fit.params))
                phi = (float(np.sum((y - mu) ** 2 / np.maximum(mu, 1e-12))
                             / max(len(y) - n_par, 1)))
                if phi > OVERDISPERSION:
                    nb_alpha = max(float(np.sum((y - mu) ** 2 - mu)
                                         / max(np.sum(mu ** 2), 1e-12)),
                                   1e-6)
                    nb_fit = None
                    for cov_type in ("bias_reduced", "robust"):
                        try:
                            with warnings.catch_warnings():
                                warnings.simplefilter("ignore")
                                nb_fit = smf.gee(
                                    formula, groups=groups, data=work,
                                    family=sm.families.NegativeBinomial(
                                        alpha=nb_alpha),
                                    cov_struct=cov_struct).fit(
                                        cov_type=cov_type)
                            if np.all(np.isfinite(np.asarray(nb_fit.bse))):
                                break
                        except Exception:               # noqa: BLE001
                            nb_fit = None
                    if nb_fit is not None:
                        fit = nb_fit
                        model_word = "negative binomial GEE"
                        dispersion_note = (
                            f"; overdispersed counts (Pearson dispersion "
                            f"{phi:.2f}): negative binomial, alpha "
                            f"{nb_alpha:.3g}")
            params = np.asarray(fit.params, dtype=float)
            cov = np.asarray(fit.cov_params(), dtype=float)
            design_info = _design_info(fit.model)
            how = ("GEE, " + ("exchangeable" if repeated else "independent")
                   + " working correlation, bias-reduced covariance "
                   "(Mancl-DeRouen)" + dispersion_note)
        df2 = float(n_clusters - 1)
        base = {"variable": var_name, "stratum": stratum,
                "compare_cols": " + ".join(terms),
                "mode": f"{model_word} (subject as cluster)",
                "model_detail": how,
                "module": "discrete_models",
                "engine": "Firth logistic" if firth else "statsmodels GEE",
                "n_total": n_clusters,
                "caution": few_clusters_note(n_clusters),
                "n_cell_min": int(work.groupby(terms, observed=True)
                                  .size().min()),
                "n_cell_max": int(work.groupby(terms, observed=True)
                                  .size().max()),
                "subject_col": subject_col or ""}
        for term, sl in design_info.term_name_slices.items():
            if term == "Intercept":
                continue
            readable = (str(term).replace("C(Q('", "")
                        .replace("'), Sum)", "").replace(":", " x "))
            b = params[sl]
            V = cov[sl, sl]
            try:
                chi2 = float(b @ np.linalg.solve(V, b))
            except np.linalg.LinAlgError:
                chi2 = np.nan
            df1 = float(len(b))
            F = chi2 / df1
            p = float(stats.f.sf(F, df1, df2)) if np.isfinite(F) else np.nan
            results.append({**base, "term": readable,
                            "test": f"F (Wald, {model_word})",
                            "statistic": F, "df1": df1, "df2": df2,
                            "p_value": p,
                            "significant": bool(np.isfinite(p) and p < alpha),
                            "effect_size": np.nan, "effect_name": ratio_word,
                            "effect_size_type": ratio_word})

        # Pairwise ratios from the estimated marginal means.
        grid = pd.DataFrame(list(product(*[levels[c] for c in terms])),
                            columns=terms)
        for c in terms:
            grid[c] = pd.Categorical(grid[c], categories=levels[c])
        grid[value_col] = 0.0
        X = np.asarray(patsy.build_design_matrices(
            [design_info], grid, return_type="dataframe")[0], dtype=float)

        def emm(mask):
            return X[np.asarray(mask)].mean(axis=0)

        def contrast(L):
            est = float(L @ params)
            se = float(np.sqrt(max(L @ cov @ L, 0.0)))
            z = est / se if se > 0 else np.nan
            p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) else np.nan
            return est, se, z, p

        families = []
        for a_col in terms:
            pairs = list(combinations(levels[a_col], 2))
            fam = []
            for a, b in pairs:
                est, se, z, p = contrast(emm(grid[a_col] == a)
                                         - emm(grid[a_col] == b))
                fam.append({"group_a": a, "group_b": b, "at": "", "est": est,
                            "se": se, "z": z, "p": p})
            families.append((a_col, "", fam))
            for b_col in terms:
                if b_col == a_col:
                    continue
                for lvl in levels[b_col]:
                    fam = []
                    for a, b in pairs:
                        m_a = (grid[a_col] == a) & (grid[b_col] == lvl)
                        m_b = (grid[a_col] == b) & (grid[b_col] == lvl)
                        est, se, z, p = contrast(emm(m_a) - emm(m_b))
                        fam.append({"group_a": f"{lvl} · {a}",
                                    "group_b": f"{lvl} · {b}",
                                    "at": f"{b_col} = {lvl}", "est": est,
                                    "se": se, "z": z, "p": p})
                    families.append((a_col, b_col, fam))
        main_effect = {}
        for a_col, b_col, fam in families:
            adj = _holm([f["p"] for f in fam])
            m_fam = max(1, int(np.isfinite([f["p"] for f in fam]).sum()))
            q = float(stats.norm.ppf(1 - alpha / (2 * m_fam)))
            for f, pa in zip(fam, adj):
                ok = np.isfinite(f["est"]) and np.isfinite(f["se"])
                ratio = float(np.exp(f["est"])) if ok else np.nan
                posthoc.append({
                    "variable": var_name, "stratum": stratum,
                    "compare_col": a_col, "factor": a_col,
                    "group_a": str(f["group_a"]), "group_b": str(f["group_b"]),
                    "at": f["at"],
                    "test": f"z, marginal means ({model_word})",
                    "estimate": f["est"], "statistic": f["z"],
                    "p_value": f["p"], "p_adjusted": pa,
                    "significant": bool(np.isfinite(pa) and pa < alpha),
                    "df": np.nan, "effect_size": ratio,
                    "effect_name": ratio_word,
                    "ci_low": (float(np.exp(f["est"] - q * f["se"]))
                               if ok else np.nan),
                    "ci_high": (float(np.exp(f["est"] + q * f["se"]))
                                if ok else np.nan),
                    "ci_level": (f"{100 * (1 - alpha):g} % familywise "
                                 f"(Bonferroni, {m_fam} comparisons)")})
                if not b_col and len(fam) == 1:
                    main_effect[a_col] = (ratio, posthoc[-1]["ci_low"],
                                          posthoc[-1]["ci_high"])
        # A two-level factor's main row carries its ratio.
        for r in results:
            if r["variable"] == var_name and r["stratum"] == stratum \
                    and r["term"] in main_effect:
                r["effect_size"], r["ci_low"], r["ci_high"] = \
                    main_effect[r["term"]]
    return results, posthoc


@quiet
def cox_rows(trials, var_name, time_col, event_col, factors, cluster_col,
             stratify_cols=None, alpha=0.05, level_order=None):
    """(results, posthoc) for a latency with a trial maximum: Cox
    proportional hazards on *time_col* with *event_col* (1 = the event
    happened, 0 = censored at the trial's end), robust covariance by
    *cluster_col* (the animal), each factor and interaction tested as
    F = Wald χ² / df1 with (df1, animals - 1) degrees of freedom, pairwise
    hazard ratios with Bonferroni-adjusted intervals."""
    import patsy
    from scipy import stats
    from statsmodels.duration.hazard_regression import PHReg

    results, posthoc = [], []
    factors = [c for c in factors if c in trials.columns]
    for stratum, sub in _strata(trials, stratify_cols):
        work = sub[[cluster_col] + factors + [time_col, event_col]].dropna()
        work = work.copy()
        terms = [c for c in factors if work[c].astype(str).nunique() >= 2]
        n_clusters = int(work[cluster_col].nunique())
        if not terms or n_clusters < 4 or work[event_col].sum() < 3:
            _not_tested(var_name, stratum,
                        "too few animals or events for a Cox model")
            continue
        if work[time_col].nunique() < 2:
            _not_tested(var_name, stratum, "every value is the same")
            continue
        levels = {}
        for c in terms:
            work[c] = work[c].astype(str)
            found = sorted(work[c].unique(), key=str)
            order = level_order(c, found) if level_order else None
            levels[c] = ([str(v) for v in order if str(v) in found]
                         if order else found)
            work[c] = pd.Categorical(work[c], categories=levels[c])
        rhs = " * ".join(f"C(Q('{c}'))" for c in terms)
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                # Efron's handling of tied times: days and frames tie
                # often, and Breslow's approximation is biased then.
                model = PHReg.from_formula(f"Q('{time_col}') ~ {rhs}", work,
                                           status=work[event_col].astype(int),
                                           ties="efron")
                fit = model.fit(groups=work[cluster_col].astype(str))
        except Exception as exc:                        # noqa: BLE001
            fb = _fallback(work, var_name, time_col, terms, cluster_col,
                           stratum, alpha, "the Cox model did not fit "
                           "(times without censoring treated as values)")
            if fb[0]:
                results += fb[0]
                posthoc += fb[1]
            else:
                _not_tested(var_name, stratum,
                            f"the Cox model did not fit: {exc}")
            continue
        names = list(model.exog_names)
        params = np.asarray(fit.params, dtype=float)
        cov = np.asarray(fit.cov_params(), dtype=float)
        if not (np.all(np.isfinite(params)) and np.all(np.isfinite(cov))):
            fb = _fallback(work, var_name, time_col, terms, cluster_col,
                           stratum, alpha, "the Cox model had no finite "
                           "estimates (each animal's mean time tested, "
                           "censored times at the trial end)")
            if fb[0]:
                results += fb[0]
                posthoc += fb[1]
            else:
                _not_tested(var_name, stratum, "the Cox model did not fit "
                            "(no finite estimates)")
            continue
        df2 = float(n_clusters - 1)
        ph_p, ph_check = _proportional_hazards(fit, work[time_col],
                                               work[event_col])
        base = {"variable": var_name, "stratum": stratum,
                "compare_cols": " + ".join(terms),
                "mode": "Cox proportional hazards (censored at trial end)",
                "caution": few_clusters_note(n_clusters),
                "ph_test_p": ph_p, "ph_check": ph_check,
                "model_detail": (f"robust covariance by {cluster_col}; "
                                 f"{int(work[event_col].sum())} events in "
                                 f"{len(work)} trials"),
                "module": "discrete_models", "engine": "statsmodels PHReg",
                "n_total": n_clusters, "subject_col": cluster_col}
        # One Wald test per term: the columns of the term itself.
        for term_cols in _term_columns(names, terms):
            label, idx = term_cols
            R = np.zeros((len(idx), len(names)))
            for k, i in enumerate(idx):
                R[k, i] = 1.0
            b = R @ params
            V = R @ cov @ R.T
            try:
                chi2 = float(b @ np.linalg.solve(V, b))
            except np.linalg.LinAlgError:
                chi2 = np.nan
            df1 = float(len(idx))
            F = chi2 / df1
            p = float(stats.f.sf(F, df1, df2)) if np.isfinite(F) else np.nan
            results.append({**base, "term": label,
                            "test": "F (Wald, Cox model)", "statistic": F,
                            "df1": df1, "df2": df2, "p_value": p,
                            "significant": bool(np.isfinite(p) and p < alpha),
                            "effect_size": np.nan,
                            "effect_name": "hazard ratio",
                            "effect_size_type": "hazard ratio"})
        grid = pd.DataFrame(list(product(*[levels[c] for c in terms])),
                            columns=terms)
        for c in terms:
            grid[c] = pd.Categorical(grid[c], categories=levels[c])
        grid[time_col] = 1.0
        X = np.asarray(patsy.build_design_matrices(
            [_design_info(model)], grid, return_type="dataframe")[0],
            dtype=float)
        main_effect = {}
        for a_col in terms:
            pairs = list(combinations(levels[a_col], 2))
            ests = []
            for a, b in pairs:
                L = (X[np.asarray(grid[a_col] == a)].mean(axis=0)
                     - X[np.asarray(grid[a_col] == b)].mean(axis=0))
                est = float(L @ params)
                se = float(np.sqrt(max(L @ cov @ L, 0.0)))
                z = est / se if se > 0 else np.nan
                p = float(2 * stats.norm.sf(abs(z))) if np.isfinite(z) \
                    else np.nan
                ests.append((a, b, est, se, z, p))
            adj = _holm([e[5] for e in ests])
            m_fam = max(1, len(ests))
            q = float(stats.norm.ppf(1 - alpha / (2 * m_fam)))
            for (a, b, est, se, z, p), pa in zip(ests, adj):
                hr = float(np.exp(est))
                row = {"variable": var_name, "stratum": stratum,
                       "compare_col": a_col, "factor": a_col,
                       "group_a": a, "group_b": b, "at": "",
                       "test": "z, hazard ratio (Cox model)",
                       "estimate": est, "statistic": z, "p_value": p,
                       "p_adjusted": pa,
                       "significant": bool(np.isfinite(pa) and pa < alpha),
                       "df": np.nan, "effect_size": hr,
                       "effect_name": "hazard ratio",
                       "ci_low": float(np.exp(est - q * se)),
                       "ci_high": float(np.exp(est + q * se)),
                       "ci_level": (f"{100 * (1 - alpha):g} % familywise "
                                    f"(Bonferroni, {m_fam} comparisons)")}
                posthoc.append(row)
                if len(ests) == 1:
                    main_effect[a_col] = (hr, row["ci_low"], row["ci_high"])
        for r in results:
            if r["stratum"] == stratum and r["term"] in main_effect:
                r["effect_size"], r["ci_low"], r["ci_high"] = \
                    main_effect[r["term"]]
    return results, posthoc


def _proportional_hazards(fit, time, event, alpha=0.05):
    """(p, verdict): the proportional-hazards check of a Cox fit, the
    correlation of each covariate's Schoenfeld residuals with the rank of
    the event time (Grambsch and Therneau), Holm-adjusted across
    covariates, the smallest adjusted p reported."""
    from scipy import stats
    try:
        res = np.asarray(fit.schoenfeld_residuals, dtype=float)
        t = np.asarray(time, dtype=float)
        ev = np.asarray(event, dtype=float) > 0
        if res.ndim == 1:
            res = res[:, None]
        ps = []
        for j in range(res.shape[1]):
            r = res[:, j]
            ok = ev & np.isfinite(r)
            if ok.sum() < 4 or np.nanstd(r[ok]) == 0:
                continue
            ps.append(float(stats.spearmanr(stats.rankdata(t[ok]),
                                            r[ok]).pvalue))
        if not ps:
            return np.nan, ""
        p = float(np.nanmin(_holm(ps)))
    except Exception:                                   # noqa: BLE001
        return np.nan, ""
    if p < alpha:
        return p, ("hazards may not be proportional (Schoenfeld residuals "
                   "change with time): the hazard ratio is an average over "
                   "the trial")
    return p, "proportional hazards plausible"


def _fallback(work, var_name, value_col, factors, cluster_col, stratum,
              alpha, reason):
    """The complete-case test on each cluster's mean per cell, when the
    GEE or Cox model cannot be fitted (repeated_mixed.complete_case_rows).
    A factor constant within every cluster is between-subject."""
    from repeated_mixed import complete_case_rows
    if not cluster_col or cluster_col not in work:
        return [], []
    between = [c for c in factors if c in work and
               (work.groupby(cluster_col)[c].nunique() <= 1).all()]
    within = [c for c in factors if c in work and c not in between]
    data = work.rename(columns={value_col: "value"})
    for c in between + within:
        data[c] = data[c].astype(str)
    return complete_case_rows(data, var_name, between, within, cluster_col,
                              alpha, reason, stratum)


def _term_columns(names, terms):
    """[(readable term, [column indices])] for the main effects and every
    interaction of *terms* in a treatment-coded design."""
    out = []
    for order in range(1, len(terms) + 1):
        for combo in combinations(terms, order):
            keys = [f"C(Q('{c}'))" for c in combo]
            idx = [i for i, n in enumerate(names)
                   if all(k in n for k in keys)
                   and n.count("C(Q(") == len(combo)]
            if idx:
                out.append((" x ".join(combo), idx))
    return out


def fit_discrete_variables(df, variables, factors, subject_col=None,
                           stratify_cols=None, alpha=0.05):
    """Split *variables* of a wide table into the continuous ones and the
    binary or count ones, fit the latter here. Returns (continuous
    variables, results rows, posthoc rows), for an engine to test the
    continuous ones its own way and append these rows to its output."""
    continuous, results, posthoc = [], [], []
    factors = [c for c in factors if c in df.columns]
    strata = [c for c in (stratify_cols or []) if c in df.columns]
    for var in variables:
        if var not in df.columns or not factors:
            continuous.append(var)
            continue
        kind = outcome_kind(df[var])
        if kind not in KIND_NAMES:
            continuous.append(var)
            continue
        keep = [c for c in dict.fromkeys(
            ([subject_col] if subject_col and subject_col in df.columns
             else []) + factors + strata)]
        long = df[keep + [var]].rename(columns={var: "value"})
        res, ph = discrete_rows(long, var, factors, [],
                                subject_col if subject_col in keep else None,
                                strata, alpha, kind=kind)
        results += res
        posthoc += ph
    return continuous, results, posthoc
