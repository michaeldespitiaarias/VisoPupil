"""
repeated_mixed: repeated measures as a mixed model with a random intercept
per subject, the default route for every repeated-measures test. The point
of it: a subject missing one value keeps the others, where the
complete-case repeated-measures ANOVA leaves the whole subject out.
"""
import numpy as np
import pandas as pd
import pytest

import repeated_mixed as rm


def _within_table(tmp_path, n=8, missing=True, seed=42):
    """n subjects x 3 levels of T, a real effect of T, one value removed
    from one subject (an outlier taken out)."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n):
        offset = rng.normal(0, 2)
        for k, t in enumerate(("t1", "t2", "t3")):
            rows.append({"Subject": f"S{s}", "Group": "A" if s % 2 else "B",
                         "T": t,
                         "amp": 10 + 3 * k + offset + rng.normal(0, 0.5)})
    df = pd.DataFrame(rows)
    if missing:
        df.loc[(df["Subject"] == "S0") & (df["T"] == "t2"), "amp"] = np.nan
    path = tmp_path / "pre.csv"
    df.to_csv(path, index=False)
    return path


def test_a_subject_missing_one_value_is_kept(tmp_path):
    path = _within_table(tmp_path)
    out = tmp_path / "mixed"
    rm.process_repeated_mixed(str(path), str(out), within_cols=["T"],
                              subject_col="Subject",
                              selected_variables=["amp"])
    res = pd.read_csv(out / "results.csv")
    row = res[res["term"] == "T"].iloc[0]
    assert row["n_total"] == 8
    assert row["p_value"] < 0.001
    assert row["test"] == rm.TEST


def test_the_complete_case_test_drops_that_subject(tmp_path):
    from hypothesis_contrast import process_hypothesis_contrast
    path = _within_table(tmp_path)
    out = tmp_path / "anova"
    process_hypothesis_contrast(str(path), str(out), compare_col="T",
                                paired=True, subject_col="Subject",
                                selected_variables=["amp"])
    res = pd.read_csv(out / "results.csv")
    assert res["n_total"].max() == 7


def test_a_mixed_design_tests_both_sides_and_their_interaction(tmp_path):
    path = _within_table(tmp_path, missing=False)
    out = tmp_path / "mixed"
    rm.process_repeated_mixed(str(path), str(out), between_cols=["Group"],
                              within_cols=["T"], subject_col="Subject",
                              selected_variables=["amp"])
    res = pd.read_csv(out / "results.csv")
    assert {"Group", "T", "Group x T"} <= set(res["term"])
    ph = pd.read_csv(out / "posthoc.csv")
    assert {"T", "Group"} <= set(ph["factor"])
    assert ph["p_adjusted"].between(0, 1).all()


def test_levels_keep_the_order_given(tmp_path):
    long = pd.read_csv(_within_table(tmp_path, missing=False)).rename(
        columns={"amp": "value"})
    _res, ph = rm.subject_model_rows(
        long, "amp", [], ["T"], "Subject",
        level_order=lambda col, _v: ["t3", "t1", "t2"] if col == "T"
        else None)
    first = [r for r in ph if r["at"] == ""][0]
    assert (first["group_a"], first["group_b"]) == ("t3", "t1")


def test_too_few_subjects_gives_a_reason_not_a_row(tmp_path, capsys):
    long = pd.read_csv(_within_table(tmp_path, n=2, missing=False)).rename(
        columns={"amp": "value"})
    res, ph = rm.subject_model_rows(long, "amp", [], ["T"], "Subject")
    assert not res and not ph
    assert "[repeated_mixed] amp [all] failed: too few" in \
        capsys.readouterr().out


def test_a_cell_without_variation_gives_a_reason_not_a_row(tmp_path,
                                                          capsys):
    long = pd.read_csv(_within_table(tmp_path, missing=False)).rename(
        columns={"amp": "value"})
    # Constant within every cell, and not 0/1 (a binary outcome would go
    # to discrete_models instead).
    long["value"] = np.where(long["T"] == "t3", 5.0, 2.0)
    res, _ph = rm.subject_model_rows(long, "escape", [], ["T"], "Subject")
    assert not res
    assert "escape [all] failed: the mixed model could not be estimated" \
        in capsys.readouterr().out


def test_a_fit_with_no_residual_variation_is_rejected(tmp_path, capsys,
                                                      monkeypatch):
    """A fit of cells without variation can come out with a residual
    scale of ~1e-33 and finite standard errors. Such a fit is degenerate:
    it is not reported, and the complete-case test is used instead."""
    from statsmodels.regression.mixed_linear_model import MixedLM
    real_fit = MixedLM.fit

    def fit(self, *args, **kwargs):
        result = real_fit(self, *args, **kwargs)
        result.scale = 8.8e-34
        return result

    monkeypatch.setattr(MixedLM, "fit", fit)
    long = pd.read_csv(_within_table(tmp_path, missing=False)).rename(
        columns={"amp": "value"})
    res, _ph = rm.subject_model_rows(long, "amp", [], ["T"], "Subject")
    assert res and all(r["caution"].startswith(
        "fallback to the complete-case paired test") for r in res)


def test_holm():
    adj = rm.holm([0.01, 0.04, np.nan, 0.03])
    assert adj[0] == pytest.approx(0.03)
    assert adj[3] == pytest.approx(0.06)
    assert adj[1] == pytest.approx(0.06)
    assert np.isnan(adj[2])


def test_with_complete_data_the_f_tests_match_the_mixed_anova():
    """Containment degrees of freedom: with no value missing the model's
    F tests are the classical mixed ANOVA's, term by term."""
    import repeated_anova as pg
    rng = np.random.default_rng(3)
    rows = []
    for s in range(12):
        g = "A" if s < 6 else "B"
        offset = rng.normal(0, 1.0)
        for k, ph in enumerate(("p1", "p2", "p3")):
            rows.append({"S": f"s{s}", "G": g, "P": ph,
                         "value": 10 + offset + 0.8 * k
                         + (1.0 * k if g == "B" else 0)
                         + rng.normal(0, 0.7)})
    d = pd.DataFrame(rows)
    aov = pg.mixed_anova(data=d, dv="value", within="P", between="G",
                         subject="S", correction=False).set_index("Source")
    res, ph = rm.subject_model_rows(d, "v", ["G"], ["P"], "S")
    got = {r["term"]: r for r in res}
    for source, term in (("G", "G"), ("P", "P"), ("Interaction", "G x P")):
        assert got[term]["statistic"] == pytest.approx(aov.loc[source, "F"],
                                                       rel=1e-3)
        assert got[term]["df2"] == aov.loc[source, "DF2"]
        assert got[term]["p_value"] == pytest.approx(
            aov.loc[source, "p-unc"], rel=1e-3)
    assert all(r["test"].startswith("t,") for r in ph)


def test_empty_cells_drop_the_interactions_they_leave_unestimable(tmp_path):
    """A between x within cell with no data: the full model cannot be
    estimated, so the highest-order interaction is dropped and the main
    effects are still tested."""
    long = pd.read_csv(_within_table(tmp_path, missing=False)).rename(
        columns={"amp": "value"})
    empty = (long["Group"] == "A") & (long["T"] == "t3")
    long.loc[empty, "value"] = np.nan
    long.loc[(long["Group"] == "B") & (long["T"] == "t1"), "value"] = np.nan
    res, _ph = rm.subject_model_rows(long, "amp", ["Group"], ["T"],
                                     "Subject")
    terms = {r["term"] for r in res}
    assert {"Group", "T"} <= terms
    assert "interactions above order" in res[0]["model_note"] or \
        "Group x T" in terms


def _long(n=8, seed=42):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n):
        u = rng.normal(0, 1.5)
        for k, t in enumerate(("t1", "t2", "t3")):
            rows.append({"Subject": f"S{s}", "T": t,
                         "value": 10 + k + u + rng.normal(0, 0.7)})
    return pd.DataFrame(rows)


def test_d_carries_a_bonferroni_adjusted_ci():
    """d = difference / residual SD; its interval is the t interval with the
    test's df, Bonferroni-adjusted for the comparisons of the family."""
    from scipy import stats
    _res, ph = rm.subject_model_rows(_long(), "v", [], ["T"], "Subject")
    ph = pd.DataFrame(ph)
    overall = ph[ph["at"] == ""]
    assert len(overall) == 3
    # Dispersion is printed as SD only: the row carries the SD behind d,
    # never the estimate's standard error (recovered here from t).
    assert "std_error" not in ph.columns
    sd = overall["estimate"] / overall["effect_size"]
    assert np.allclose(overall["sd"], sd)
    se = overall["estimate"] / overall["statistic"]
    q = stats.t.ppf(1 - 0.05 / (2 * 3), overall["df"])
    lo = (overall["estimate"] - q * se) / sd
    hi = (overall["estimate"] + q * se) / sd
    assert np.allclose(overall["ci_low"], np.minimum(lo, hi))
    assert np.allclose(overall["ci_high"], np.maximum(lo, hi))
    assert ((overall["ci_low"] <= overall["effect_size"])
            & (overall["effect_size"] <= overall["ci_high"])).all()
    assert overall["ci_level"].str.contains("3 comparisons").all()


def _recordings(n_mice=8, seed=7):
    """Mice x 3 conditions (one recording each) x 3 stimuli per recording,
    a recording-level random effect and a condition effect."""
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(n_mice):
        u = rng.normal(0, 1)
        for c, cond in enumerate(("control", "drugA", "drugB")):
            r = rng.normal(0, 0.8)
            for k in (1, 2, 3):
                if rng.random() < 0.1:
                    continue
                rows.append({"mouse": f"M{s}", "cond": cond, "stim": str(k),
                             "rec": f"M{s}_{cond}",
                             "value": u + r + (c == 1) * 1.2 + 0.3 * k
                             + rng.normal(0, 0.5)})
    return pd.DataFrame(rows)


def test_a_nested_level_gets_its_own_random_intercept_and_stratum():
    """(1 | mouse) + (1 | recording): the condition, constant within each
    recording, is tested against the between-recording stratum, the stimulus
    against the within-recording residual; F as the Wald test of the fit."""
    import statsmodels.formula.api as smf
    d = _recordings()
    res, ph = rm.subject_model_rows(d, "v", [], ["cond", "stim"], "mouse",
                                    nested_col="rec")
    res = pd.DataFrame(res).set_index("term")
    n_obs, n_rec, n_m = len(d), d["rec"].nunique(), d["mouse"].nunique()
    assert res.loc["cond", "df2"] == n_rec - n_m - 2
    assert res.loc["stim", "df2"] == n_obs - n_rec - 2 - 4
    assert res.loc["cond x stim", "df2"] == n_obs - n_rec - 2 - 4
    fit = smf.mixedlm("value ~ C(cond, Sum) * C(stim, Sum)", d, groups="mouse",
                      re_formula="1", vc_formula={"r": "0 + C(rec)"}).fit(reml=True, method="lbfgs")
    names = [n for n in fit.fe_params.index if n.startswith("C(cond") and ":" not in n]
    b = fit.fe_params[names].values; V = fit.cov_params().loc[names, names].values
    F = float(b @ np.linalg.solve(V, b)) / len(names)
    assert res.loc["cond", "statistic"] == pytest.approx(F, rel=1e-4)
    # d over the SD of one value within a mouse: recording + residual variance
    ph = pd.DataFrame(ph); row = ph[(ph["at"] == "") & (ph["compare_col"] == "cond")].iloc[0]
    sd = np.sqrt(float(np.ravel(fit.vcomp)[0]) + fit.scale)
    assert row["effect_size"] == pytest.approx(row["estimate"] / sd, rel=1e-3)
    assert "per rec within" in res["model_note"].iloc[0]


def test_against_a_reference_the_simple_effects_form_one_family():
    """reference={'cond': 'control'}: each condition against control, and the
    simple effects at every stimulus Holm-corrected together."""
    d = _recordings()
    _res, ph = rm.subject_model_rows(d, "v", [], ["cond", "stim"], "mouse",
                                     nested_col="rec",
                                     reference={"cond": "control"})
    ph = pd.DataFrame(ph)
    cond = ph[ph["compare_col"] == "cond"]
    assert set(cond["group_b"].str.split(" · ").str[-1]) == {"control"}
    simple = cond[cond["at"] != ""]
    assert len(simple) == 2 * 3
    assert np.allclose(simple["p_adjusted"], rm.holm(simple["p_value"].values))
    assert simple["ci_level"].str.contains("6 comparisons").all()
    # Without a reference: every pair, one family per stimulus.
    _r, ph2 = rm.subject_model_rows(d, "v", [], ["cond", "stim"], "mouse", nested_col="rec")
    ph2 = pd.DataFrame(ph2)
    assert len(ph2[(ph2["compare_col"] == "cond") & (ph2["at"] != "")]) == 3 * 3


def test_a_nested_level_that_never_splits_a_subject_is_ignored():
    """One recording per mouse: the recording is the mouse, so the model
    falls back to the random intercept per subject (the same rows)."""
    d = _recordings()
    one = d[d["cond"] == "control"].copy()
    a, pa = rm.subject_model_rows(one, "v", [], ["stim"], "mouse", nested_col="rec")
    b, pb = rm.subject_model_rows(one, "v", [], ["stim"], "mouse")
    assert pd.DataFrame(a)["statistic"].tolist() == pd.DataFrame(b)["statistic"].tolist()
    assert "within mouse" not in pd.DataFrame(a)["model_note"].iloc[0]


def test_a_nested_fit_that_fails_at_its_boundary_keeps_the_strata(monkeypatch):
    """A recording variance estimated at zero can leave the nested fit with
    no standard errors; the model is then fitted without that intercept, the
    condition still tested against the between-recording stratum."""
    import statsmodels.formula.api as smf
    real = smf.mixedlm

    def no_vc(*args, **kwargs):
        if "vc_formula" in kwargs:
            raise np.linalg.LinAlgError("Singular matrix")
        return real(*args, **kwargs)

    monkeypatch.setattr(smf, "mixedlm", no_vc)
    d = _recordings()
    res, ph = rm.subject_model_rows(d, "v", [], ["cond", "stim"], "mouse",
                                    nested_col="rec")
    res = pd.DataFrame(res).set_index("term")
    n_rec, n_m = d["rec"].nunique(), d["mouse"].nunique()
    assert res.loc["cond", "df2"] == n_rec - n_m - 2
    assert "estimated at zero" in res["model_note"].iloc[0]
    assert len(ph)


def test_every_row_reports_whether_the_residuals_are_normal():
    """Normal data pass the residual check; strongly skewed data fail it
    and the row names the remedy."""
    res, _ph = rm.subject_model_rows(_long(n=12), "v", [], ["T"], "Subject")
    assert all(r["residual_check"] == "residuals normal" for r in res)
    skewed = _long(n=12, seed=3)
    rng = np.random.default_rng(3)
    skewed["value"] = np.exp(rng.normal(0, 1.2, len(skewed))) * 10
    res, _ph = rm.subject_model_rows(skewed, "v", [], ["T"], "Subject")
    assert all(r["residual_normality_p"] < 0.05 for r in res)
    assert all("log or Box-Cox" in r["residual_check"] for r in res)


def test_a_between_group_d_uses_the_sd_across_subjects():
    """Between subjects, d = difference / sqrt(subject + residual
    variance), like Cohen's d; within subjects, / the residual SD."""
    rng = np.random.default_rng(5)
    rows = []
    for s in range(16):
        g = "A" if s < 8 else "B"
        u = rng.normal(0, 3)
        for k, t in enumerate(("t1", "t2")):
            rows.append({"Subject": f"S{s}", "G": g, "T": t,
                         "value": 10 + 2 * (g == "B") + k + u
                         + rng.normal(0, 0.5)})
    _res, ph = rm.subject_model_rows(pd.DataFrame(rows), "v", ["G"],
                                     ["T"], "Subject")
    ph = pd.DataFrame(ph)
    g_rows = ph[(ph["factor"] == "G") & (ph["at"] == "")]
    t_rows = ph[(ph["factor"] == "T") & (ph["at"] == "")]
    assert np.allclose(ph["effect_size"], ph["estimate"] / ph["sd"])
    assert float(g_rows["sd"].iloc[0]) > 4 * float(t_rows["sd"].iloc[0])


def test_a_boundary_fit_on_which_the_optimisers_agree_is_used(monkeypatch):
    """No variance between subjects: optimisers may stop at the boundary
    without declaring convergence; the agreed solution is reported."""
    from statsmodels.regression.mixed_linear_model import MixedLM
    from repeated_mixed import subject_model_rows
    rng = np.random.default_rng(3)
    rows = [{"subject": f"S{s}", "Group": "A" if s < 6 else "B",
             "Level": lvl, "value": rng.normal(0, 1) + (lvl == "c")}
            for s in range(12) for lvl in ("a", "b", "c")]
    real_fit = MixedLM.fit

    def stalls(self, *args, **kwargs):
        result = real_fit(self, *args, **kwargs)
        result.converged = False
        return result
    monkeypatch.setattr(MixedLM, "fit", stalls)
    long = pd.DataFrame(rows)
    # Remove every between-subject difference so the subject variance is 0.
    long["value"] = long["value"] - long.groupby("subject")["value"] \
        .transform("mean") + long["Level"].map({"a": 0, "b": 0, "c": 1})
    res, _ = subject_model_rows(long, "v", ["Group"], ["Level"], "subject")
    assert res, "the agreed boundary fit is reported"
    assert all("estimated at zero" in r["model_note"] for r in res)


def test_a_model_that_cannot_be_fitted_falls_back_to_the_anova(
        monkeypatch):
    from statsmodels.regression.mixed_linear_model import MixedLM
    from repeated_mixed import subject_model_rows
    rng = np.random.default_rng(5)
    rows = [{"subject": f"S{s}", "Group": "A" if s < 6 else "B",
             "Level": lvl, "value": rng.normal(0, 1) + 2 * (lvl == "c")
             + s * 0.3}
            for s in range(12) for lvl in ("a", "b", "c")]

    def fails(self, *args, **kwargs):
        raise np.linalg.LinAlgError("Singular matrix")
    monkeypatch.setattr(MixedLM, "fit", fails)
    res, _ = subject_model_rows(pd.DataFrame(rows), "v", ["Group"],
                                ["Level"], "subject")
    assert res
    assert all(r["caution"].startswith(
        "fallback to the complete-case mixed ANOVA") for r in res)
    level = [r for r in res if r["term"] == "Level"]
    assert level and level[0]["p_value"] < 0.05
