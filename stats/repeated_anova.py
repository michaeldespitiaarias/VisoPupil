"""
Repeated-measures and split-plot ANOVA tables, Mauchly's test, the
Greenhouse-Geisser epsilon and the Games-Howell comparisons.

These are the complete-case analyses offered as the alternative to the
mixed model (Design step, Repeated measures: ANOVA) and the post hoc test
that follows Welch's ANOVA. The tables have the layout of pingouin 0.5
(the same column names and Source labels), so that each engine reads them
the same way. Sums of squares, F, degrees of freedom, uncorrected
p-values and effect sizes are identical to pingouin's for the one-way and
two-way repeated-measures ANOVA and the 1 x 1 mixed ANOVA, and so are
Mauchly's test and the Games-Howell comparisons
(tests/test_repeated_anova.py, against values computed with pingouin
0.5.5).

Every function works on complete cases: a subject missing any cell of the
within-subject design is left out, as in pingouin, JASP and SPSS.

Greenhouse-Geisser epsilon of a within-subject term is computed on the
orthonormal contrasts that span that term (Greenhouse and Geisser 1959):
for a main effect this equals the epsilon of the subjects' marginal means;
for an interaction it is the epsilon of the interaction contrasts, as in R
(car::Anova, afex) and SPSS. In the mixed ANOVA the epsilon and Mauchly's
test use the covariance of the within levels pooled within the groups,
and the corrected degrees of freedom apply to the F of the within factor
and of the interaction, as in SPSS.

The module is identical in every VisoSuite application.
"""
from __future__ import annotations

import itertools
from collections import namedtuple

import numpy as np
import pandas as pd
from scipy import stats

SpherResults = namedtuple("SpherResults", ["spher", "W", "chi2", "dof", "pval"])


# ─── Helpers ──────────────────────────────────────────────────────────────

def _wide(data, dv, within, subject):
    """Subjects x cells, complete cases only; columns ordered by the
    within factors' levels as they first appear in *data*."""
    within = [within] if isinstance(within, str) else list(within)
    piv = data.pivot_table(index=subject, columns=within, values=dv,
                           observed=True, aggfunc="mean")
    return piv.dropna(), within


def _helmert(k):
    """k x (k-1) orthonormal contrasts (columns orthogonal to the mean)."""
    if k < 2:
        return np.zeros((k, 0))
    h = np.zeros((k, k - 1))
    for j in range(1, k):
        h[:j, j - 1] = 1.0
        h[j, j - 1] = -float(j)
        h[:, j - 1] /= np.sqrt(j * (j + 1))
    return h


def _term_contrasts(levels, term):
    """Contrast matrix (cells x df) of a within-subject term: Kronecker
    product over the factors of orthonormal contrasts for the factors in
    *term* and the normalised mean vector for the others."""
    mats = []
    for i, k in enumerate(levels):
        mats.append(_helmert(k) if i in term
                    else np.ones((k, 1)) / np.sqrt(k))
    out = mats[0]
    for m in mats[1:]:
        out = np.kron(out, m)
    return out


def _gg_epsilon_from_cov(s):
    """Greenhouse-Geisser epsilon of a covariance matrix of orthonormal
    contrasts, capped at 1."""
    q = s.shape[0]
    if q <= 1:
        return 1.0
    tr = np.trace(s)
    tr2 = np.trace(s @ s)
    if tr2 <= 0:
        return 1.0
    return float(min(tr * tr / (q * tr2), 1.0))


def epsilon(data, dv=None, within=None, subject=None, correction="gg"):
    """Greenhouse-Geisser epsilon of a one-way design (wide data, one column
    per level, or long data with *dv*, *within*, *subject*)."""
    if dv is not None:
        data, _w = _wide(data, dv, within, subject)
    data = data.dropna()
    x = data.to_numpy(dtype=float)
    k = x.shape[1]
    if k <= 2:
        return 1.0
    c = _helmert(k)
    s = np.cov(x @ c, rowvar=False, ddof=1)
    return _gg_epsilon_from_cov(np.atleast_2d(s))


def _mauchly(s, dof_cov, alpha=0.05):
    """Mauchly's test from a k x k covariance matrix estimated with
    *dof_cov* degrees of freedom (n - 1 for one sample)."""
    k = s.shape[0]
    d = k - 1
    if k <= 2:
        return SpherResults(True, np.nan, np.nan, 1, 1.0)
    ddof = (d * (d + 1)) / 2 - 1
    ddof = 1 if ddof == 0 else ddof
    s_pop = s - s.mean(0)[:, None] - s.mean(1)[None, :] + s.mean()
    eig = np.linalg.eigvalsh(s_pop)[1:]
    eig = eig[eig > 0.001]
    w = float(np.prod(eig) / (eig.sum() / d) ** d)
    logw = np.log(w)
    f = 1 - (2 * d ** 2 + d + 2) / (6 * d * dof_cov)
    w2 = ((d + 2) * (d - 1) * (d - 2) * (2 * d ** 3 + 6 * d ** 2 + 3 * k + 2)
          / (288 * (dof_cov * d * f) ** 2))
    chi_sq = -dof_cov * f * logw
    p1 = stats.chi2.sf(chi_sq, ddof)
    p2 = stats.chi2.sf(chi_sq, ddof + 4)
    pval = float(p1 + w2 * (p2 - p1))
    return SpherResults(bool(pval > alpha), w, float(chi_sq), ddof, pval)


def sphericity(data, dv=None, within=None, subject=None, alpha=0.05):
    """Mauchly's test of sphericity for a one-way design. Returns
    (spher, W, chi2, dof, pval) with the chi-square approximation and the
    second-order correction used by R's ez package."""
    if dv is not None:
        data, _w = _wide(data, dv, within, subject)
    data = data.dropna()
    n, k = data.shape
    if k <= 2:
        return SpherResults(True, np.nan, np.nan, 1, 1.0)
    s = np.cov(data.to_numpy(dtype=float), rowvar=False, ddof=1)
    return _mauchly(s, n - 1, alpha)


def _pooled_cov(x, groups):
    """Within-group covariance of the columns of *x*, pooled over the
    levels of *groups*, and its degrees of freedom."""
    groups = np.asarray(groups)
    k = x.shape[1]
    acc = np.zeros((k, k))
    dof = 0
    for g in pd.unique(groups):
        xg = x[groups == g]
        if len(xg) < 2:
            continue
        dev = xg - xg.mean(0)
        acc += dev.T @ dev
        dof += len(xg) - 1
    return (acc / dof if dof else acc), dof


# ─── Repeated-measures ANOVA ──────────────────────────────────────────────

def rm_anova(data, dv, within, subject, correction="auto", detailed=False,
             effsize="ng2"):
    """Repeated-measures ANOVA with one, two or three within-subject
    factors, on complete cases.

    One factor: the table of pingouin.rm_anova (Source, SS, DF, MS, F,
    p-unc, [p-GG-corr, W-spher, p-spher, sphericity], effect size, eps,
    with an Error row when *detailed*); the Greenhouse-Geisser correction
    is applied when *correction* is True, or when it is "auto" and Mauchly's
    test rejects sphericity.

    Two or three factors: one row per term (Source "A", "B", "A * B", ...)
    with SS, ddof1, ddof2, MS, F, p-unc, p-GG-corr, the effect size and eps;
    each term is tested against its own subject interaction, and every
    term carries its Greenhouse-Geisser corrected p-value.

    *effsize* is "np2" (partial eta squared) or "ng2" (generalised eta
    squared, Bakeman 2005)."""
    wide, within = _wide(data, dv, within, subject)
    if len(within) == 1:
        return _rm_anova_one(wide, within[0], correction, detailed, effsize)
    return _rm_anova_n(wide, within, effsize)


def _rm_anova_one(wide, name, correction, detailed, effsize):
    x = wide.to_numpy(dtype=float)
    n, k = x.shape
    grand = x.mean()
    ss_with = n * np.sum((x.mean(0) - grand) ** 2)
    ss_resall = np.sum((x - x.mean(0)) ** 2)
    ss_resbetw = k * np.sum((x.mean(1) - grand) ** 2)
    ss_reswith = ss_resall - ss_resbetw
    ddof1 = k - 1
    ddof2 = ddof1 * (n - 1)
    ms_with = ss_with / ddof1
    ms_reswith = ss_reswith / ddof2
    fval = ms_with / ms_reswith
    p_unc = stats.f(ddof1, ddof2).sf(fval)
    ef = (ss_with / (ss_with + ss_reswith) if effsize == "np2"
          else ss_with / (ss_with + ss_resall))
    spher = w_spher = p_spher = None
    if correction == "auto" or (correction is True and k >= 3):
        spher, w_spher, _c, _d, p_spher = sphericity(wide)
        if correction == "auto":
            correction = not spher
    else:
        correction = False
    eps = epsilon(wide)
    p_corr = None
    if correction:
        c1, c2 = (max(d * eps, 1.0) for d in (ddof1, ddof2))
        p_corr = stats.f(c1, c2).sf(fval)
    if detailed:
        out = pd.DataFrame({"Source": [name, "Error"],
                            "SS": [ss_with, ss_reswith],
                            "DF": [ddof1, ddof2],
                            "MS": [ms_with, ms_reswith],
                            "F": [fval, np.nan],
                            "p-unc": [p_unc, np.nan]})
        if correction:
            out["p-GG-corr"] = [p_corr, np.nan]
        out[effsize] = [ef, np.nan]
        out["eps"] = [eps, np.nan]
        if correction:
            out["sphericity"] = [spher, np.nan]
            out["W-spher"] = [w_spher, np.nan]
            out["p-spher"] = [p_spher, np.nan]
    else:
        out = pd.DataFrame({"Source": [name], "ddof1": [ddof1],
                            "ddof2": [ddof2], "F": [fval], "p-unc": [p_unc]})
        if correction:
            out["p-GG-corr"] = [p_corr]
        out[effsize] = [ef]
        out["eps"] = [eps]
        if correction:
            out["sphericity"] = [spher]
            out["W-spher"] = [w_spher]
            out["p-spher"] = [p_spher]
    return out.dropna(how="all", axis=1)


def _rm_anova_n(wide, within, effsize):
    """N-way within-subject ANOVA by orthonormal contrasts: for each term,
    the subjects' scores on the term's contrasts give its sum of squares
    (n times the squared norm of their mean) and its error (their
    deviations from that mean)."""
    cols = wide.columns
    levels = [list(lv) for lv in cols.levels]
    # Keep only the levels present, in order, and a full grid of cells.
    present = [[lv for lv in levels[i] if lv in set(cols.get_level_values(i))]
               for i in range(len(within))]
    grid = list(itertools.product(*present))
    wide = wide.reindex(columns=pd.MultiIndex.from_tuples(grid)).dropna()
    x = wide.to_numpy(dtype=float)
    n = x.shape[0]
    ks = [len(p) for p in present]
    grand = x.mean()
    ss_subj = x.shape[1] * np.sum((x.mean(1) - grand) ** 2)
    rows, errors = [], {}
    terms = [t for r in range(1, len(within) + 1)
             for t in itertools.combinations(range(len(within)), r)]
    for term in terms:
        c = _term_contrasts(ks, term)
        y = x @ c
        mean = y.mean(0)
        ss = n * float(mean @ mean)
        ss_err = float(np.sum((y - mean) ** 2))
        df1 = c.shape[1]
        df2 = df1 * (n - 1)
        errors[term] = ss_err
        ms, ms_err = ss / df1, ss_err / df2
        fval = ms / ms_err if ms_err > 0 else np.nan
        p_unc = stats.f(df1, df2).sf(fval)
        s = np.atleast_2d(np.cov(y, rowvar=False, ddof=1)) if df1 > 1 \
            else np.array([[1.0]])
        eps = _gg_epsilon_from_cov(s) if df1 > 1 else 1.0
        p_corr = stats.f(max(df1 * eps, 1.0), max(df2 * eps, 1.0)).sf(fval)
        rows.append({"Source": " * ".join(within[i] for i in term),
                     "SS": ss, "ddof1": df1, "ddof2": df2, "MS": ms,
                     "F": fval, "p-unc": p_unc, "p-GG-corr": p_corr,
                     "_ss_err": ss_err, "eps": eps})
    sum_err = sum(errors.values())
    out = pd.DataFrame(rows)
    if effsize == "np2":
        out[effsize] = out["SS"] / (out["SS"] + out["_ss_err"])
    else:
        # Generalised eta squared with every factor manipulated
        # (Bakeman 2005): the effect over itself plus the subjects and
        # every subject-by-term error.
        out[effsize] = out["SS"] / (out["SS"] + ss_subj + sum_err)
    cols_out = ["Source", "SS", "ddof1", "ddof2", "MS", "F", "p-unc",
                "p-GG-corr", effsize, "eps"]
    return out[cols_out]


# ─── Mixed (split-plot) ANOVA, one between and one within factor ──────────

def mixed_anova(data, dv, within, subject, between, correction="auto",
                effsize="np2"):
    """Split-plot ANOVA with one between-subject and one within-subject
    factor, on complete cases. Rows: the between factor, the within factor
    and "Interaction", with SS, DF1, DF2, MS, F, p-unc, the effect size and
    eps. The within and interaction rows carry p-GG-corr when the
    correction applies (*correction* True, or "auto" and Mauchly's test,
    on the pooled within-group covariance, rejects sphericity)."""
    piv = data.pivot_table(index=[subject, between], columns=within,
                           values=dv, observed=True).dropna()
    long = piv.melt(ignore_index=False, value_name=dv).reset_index()
    if not (long.groupby([subject, within], observed=True)[between]
            .nunique() == 1).all():
        raise ValueError(f"Subject IDs cannot overlap between groups of "
                         f"'{between}'.")
    y = long[dv].to_numpy(dtype=float)
    grand = y.mean()
    ss_total = np.sum((y - grand) ** 2)
    wide = piv.droplevel(between)
    aov_with = _rm_anova_one(wide, within, False, True, "np2")
    ss_with = float(aov_with.at[0, "SS"])
    df_with = int(aov_with.at[0, "DF"])
    g = long.groupby(between, observed=True)[dv]
    ss_betw = float((g.count() * (g.mean() - grand) ** 2).sum())
    df_betw = g.ngroups - 1
    cell = long.groupby([between, within], observed=True)[dv]
    ss_resall = float(((long[dv] - cell.transform("mean")) ** 2).sum())
    ss_inter = ss_total - (ss_resall + ss_with + ss_betw)
    ss_reswith = float(aov_with.at[1, "SS"]) - ss_inter
    ss_resbetw = ss_total - (ss_with + ss_betw + ss_reswith + ss_inter)
    n_subj = wide.shape[0]
    df_resbetw = n_subj - g.ngroups
    df_reswith = df_with * df_resbetw
    df_inter = df_with * df_betw
    ms_betw = ss_betw / df_betw
    ms_with = ss_with / df_with
    ms_inter = ss_inter / df_inter
    ms_resbetw = ss_resbetw / df_resbetw
    ms_reswith = ss_reswith / df_reswith
    f_betw, f_with, f_inter = (ms_betw / ms_resbetw, ms_with / ms_reswith,
                               ms_inter / ms_reswith)
    p_betw = stats.f(df_betw, df_resbetw).sf(f_betw)
    p_with = stats.f(df_with, df_reswith).sf(f_with)
    p_inter = stats.f(df_inter, df_reswith).sf(f_inter)
    if effsize == "ng2":
        ef = [ss_betw / (ss_betw + ss_resall), ss_with / (ss_with + ss_resall),
              ss_inter / (ss_inter + ss_resall)]
    else:
        ef = [ss_betw / (ss_betw + ss_resbetw),
              ss_with / (ss_with + ss_reswith),
              ss_inter / (ss_inter + ss_reswith)]
    out = pd.DataFrame({
        "Source": [between, within, "Interaction"],
        "SS": [ss_betw, ss_with, ss_inter],
        "DF1": [df_betw, df_with, df_inter],
        "DF2": [df_resbetw, df_reswith, df_reswith],
        "MS": [ms_betw, ms_with, ms_inter],
        "F": [f_betw, f_with, f_inter],
        "p-unc": [p_betw, p_with, p_inter],
    })
    # Sphericity of the within factor and its interaction is judged on the
    # covariance of the within levels pooled within the between groups
    # (the error term of both), as in SPSS; the Greenhouse-Geisser
    # correction applies to both rows.
    x = wide.to_numpy(dtype=float)
    grp = piv.index.get_level_values(between)
    s_pool, dof_pool = _pooled_cov(x, grp)
    k = x.shape[1]
    c = _helmert(k)
    eps = _gg_epsilon_from_cov(c.T @ s_pool @ c) if k > 2 else 1.0
    spher = _mauchly(s_pool, dof_pool) if k > 2 else None
    if correction == "auto":
        correction = spher is not None and not spher.spher
    elif correction is True:
        correction = k > 2
    if correction:
        c2 = max(df_reswith * eps, 1.0)
        out["p-GG-corr"] = [
            np.nan,
            stats.f(max(df_with * eps, 1.0), c2).sf(f_with),
            stats.f(max(df_inter * eps, 1.0), c2).sf(f_inter)]
    out[effsize] = ef
    out["eps"] = [np.nan, eps, eps]
    if spher is not None:
        out["sphericity"] = [np.nan, spher.spher, np.nan]
        out["W-spher"] = [np.nan, spher.W, np.nan]
        out["p-spher"] = [np.nan, spher.pval, np.nan]
    return out


# ─── Games-Howell ─────────────────────────────────────────────────────────

def pairwise_gameshowell(data, dv, between):
    """Games-Howell comparisons of every pair of groups: Welch's t with
    Welch-Satterthwaite degrees of freedom, the p-value from the studentized
    range distribution (Games and Howell 1976). Columns A, B, mean(A),
    mean(B), diff, se, T, df, pval, hedges (Hedges' g)."""
    d = data[[dv, between]].dropna()
    groups = list(pd.unique(d[between]))
    groups = sorted(groups, key=str)
    k = len(groups)
    rows = []
    for a, b in itertools.combinations(groups, 2):
        xa = d.loc[d[between] == a, dv].to_numpy(dtype=float)
        xb = d.loc[d[between] == b, dv].to_numpy(dtype=float)
        na, nb = len(xa), len(xb)
        va, vb = xa.var(ddof=1), xb.var(ddof=1)
        ma, mb = xa.mean(), xb.mean()
        se = np.sqrt(va / na + vb / nb)
        t = (ma - mb) / se
        dfree = (va / na + vb / nb) ** 2 / (
            (va / na) ** 2 / (na - 1) + (vb / nb) ** 2 / (nb - 1))
        p = float(stats.studentized_range.sf(np.sqrt(2) * abs(t), k, dfree))
        pooled = np.sqrt(((na - 1) * va + (nb - 1) * vb) / (na + nb - 2))
        g = (ma - mb) / pooled * (1 - 3 / (4 * (na + nb) - 9))
        rows.append({"A": a, "B": b, "mean(A)": ma, "mean(B)": mb,
                     "diff": ma - mb, "se": se, "T": t, "df": dfree,
                     "pval": min(max(p, 0.0), 1.0), "hedges": g})
    return pd.DataFrame(rows)
