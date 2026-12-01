"""
Tests for analysis orchestration (stats/run.py): the routing rule, which
of the analysis modules handles a given design, checked directly; and the
BH-FDR correction, checked against a worked example and against
statsmodels. Identical in every application; the measurement columns of
each application are tested in its tests/test_run_app.py.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(_ROOT, "stats"))
sys.path.insert(0, os.path.join(_ROOT, "helpers"))

from run import (  # noqa: E402
    NOT_ANALYSED, DesignError, bh_fdr, build_summary, choose_module,
    clear_previous_results, record_not_analysed, run_analysis,
)


class TestRouting:
    @pytest.mark.parametrize("design,between,within,random,expected", [
        ("between", ["G"],        [],          None, "hypothesis_contrast"),
        ("between", ["G", "S"],   [],          None, "nway_anova"),
        ("between", ["G", "S", "T"], [],       None, "nway_anova"),
        ("within",  [],           ["T"],       None, "repeated_mixed"),
        ("within",  [],           ["T", "U"],  None, "repeated_mixed"),
        ("mixed",   ["G"],        ["T"],       None, "repeated_mixed"),
        ("nested",  ["G"],        [],          "Litter", "mixed_effects"),
    ])
    def test_each_design_routes_to_its_module(self, design, between, within,
                                              random, expected):
        assert choose_module(design, between, within, random) == expected

    @pytest.mark.parametrize("design,between,within,expected", [
        ("within", [],    ["T"],      "hypothesis_contrast"),
        ("within", [],    ["T", "U"], "rm_anova_nway"),
        ("mixed",  ["G"], ["T"],      "mixed_anova"),
        ("between", ["G"], [],        "hypothesis_contrast"),
    ])
    def test_the_complete_case_tests_remain_the_alternative(
            self, design, between, within, expected):
        assert choose_module(design, between, within, None,
                             model="anova") == expected

    def test_no_factor_is_refused(self):
        with pytest.raises(DesignError, match="nothing to compare"):
            choose_module("between", [], [])

    def test_more_than_three_factors_is_refused(self):
        with pytest.raises(DesignError, match="3-way"):
            choose_module("between", ["A", "B", "C", "D"], [])

    def test_mixed_needs_both_sides(self):
        with pytest.raises(DesignError, match="between samples"):
            choose_module("mixed", ["G"], [])

    def test_mixed_refuses_a_column_on_both_sides(self):
        with pytest.raises(DesignError, match="both sides"):
            choose_module("mixed", ["G"], ["G"])

    def test_nested_needs_a_random_effect(self):
        with pytest.raises(DesignError, match="random-effect"):
            choose_module("nested", ["G"], [], None)

    def test_nested_refuses_the_random_effect_as_a_factor(self):
        """The random effect models variability between groups; it cannot
        also be one of the groups being compared."""
        with pytest.raises(DesignError, match="both the random effect"):
            choose_module("nested", ["Litter"], [], "Litter")

    def test_unknown_design_is_refused(self):
        with pytest.raises(DesignError, match="Unknown design"):
            choose_module("sideways", ["G"], [])


class TestBHFDR:
    def test_matches_a_worked_example(self):
        """Benjamini-Hochberg on p = .01 .02 .03 .04 .05 with n=5:
        each p * n / rank, then enforced monotone from the top."""
        got = bh_fdr([0.01, 0.02, 0.03, 0.04, 0.05])
        assert np.allclose(got, [0.05, 0.05, 0.05, 0.05, 0.05])

    def test_matches_statsmodels(self):
        sm = pytest.importorskip("statsmodels.stats.multitest")
        rng = np.random.default_rng(0)
        p = rng.uniform(0, 1, 40)
        expected = sm.multipletests(p, method="fdr_bh")[1]
        assert np.allclose(bh_fdr(p), expected)

    def test_preserves_input_order(self):
        p = [0.9, 0.001, 0.5]
        got = bh_fdr(p)
        assert got[1] < got[2] < got[0]

    def test_q_values_are_never_below_their_p_values(self):
        rng = np.random.default_rng(1)
        p = rng.uniform(0, 1, 50)
        assert np.all(bh_fdr(p) >= p - 1e-12)

    def test_nan_is_carried_through_not_counted(self):
        """A variable whose test could not run has no p-value to correct.
        Treating it as a real one would inflate the comparison count and
        make every other variable's q-value too conservative."""
        with_nan = bh_fdr([0.01, np.nan, 0.02])
        without = bh_fdr([0.01, 0.02])
        assert np.isnan(with_nan[1])
        assert np.allclose([with_nan[0], with_nan[2]], without)

    def test_all_nan_returns_all_nan(self):
        assert np.all(np.isnan(bh_fdr([np.nan, np.nan])))


@pytest.fixture
def prepared(tmp_path):
    """A small between-subjects table, preprocessed the way a run would,
    with arbitrary column names."""
    rng = np.random.default_rng(3)
    n = 8
    rows = []
    for grp, shift in (("A", 0.0), ("B", 3.0)):
        for i in range(n):
            rows.append({"Sample": f"{grp}{i}", "Group": grp,
                         "m1_amp": rng.normal(10 + shift, 1.5),
                         "m2_amp": rng.normal(5, 1.0)})
    p = tmp_path / "preprocessed.csv"
    pd.DataFrame(rows).to_csv(p, index=False)
    return str(p), tmp_path


class TestEndToEnd:
    def test_without_selected_variables_the_vendored_fallback_finds_nothing(
            self, prepared):
        """Documents why selected_variables is passed everywhere rather than
        left to default. On a table whose column names match no known
        measurement suffix, the fallback finds no measurements, so the
        run reports "no variable was tested"."""
        path, tmp = prepared
        out = tmp / "fallback"
        out.mkdir()
        run_analysis(path, str(out), design="between", compare_cols=["Group"])
        with pytest.raises(RuntimeError, match="no variable was tested"):
            build_summary(str(out))

    def test_between_one_factor_runs_and_summarises(self, prepared):
        path, tmp = prepared
        out = tmp / "out"
        out.mkdir()
        module = run_analysis(path, str(out), design="between",
                              compare_cols=["Group"],
                              selected_variables=["m1_amp", "m2_amp"])
        assert module == "hypothesis_contrast"

        summary = build_summary(str(out), module=module)
        df = pd.read_csv(summary)
        assert set(df["variable"]) == {"m1_amp", "m2_amp"}
        assert "p_value_fdr_bh" in df.columns
        assert (df["module"] == "hypothesis_contrast").all()
        # results.csv is folded into the summary and removed.
        assert not os.path.exists(os.path.join(str(out), "results.csv"))

    def test_summary_no_longer_repeats_preprocessing_config_per_row(
            self, prepared):
        """Preprocessing configuration is one run-wide
        setting, the same value on every row by construction, so it
        gets no `pre_*` column of its own here — it lives once in the
        report's own Configuration section (`meta["preprocessing"]`,
        built from this same `config` dict by the caller). `config` is
        still an accepted parameter; it just doesn't
        round-trip into stats_summary.csv."""
        path, tmp = prepared
        out = tmp / "out2"
        out.mkdir()
        run_analysis(path, str(out), design="between", compare_cols=["Group"],
                     selected_variables=["m1_amp", "m2_amp"])
        summary = build_summary(str(out),
                                config={"missing_numeric": "median",
                                        "mv_drop_pct": 30,
                                        "transform": "none"})
        df = pd.read_csv(summary)
        assert not [c for c in df.columns if c.startswith("pre_")]

    def test_summary_records_the_design(self, prepared):
        """Records the Design step's own choice per row — decoding
        `module` alone doesn't say how many factors or which side
        they're on (e.g. "nway_anova" covers both a 2- and a 3-factor
        BETWEEN design)."""
        path, tmp = prepared
        out = tmp / "out3"
        out.mkdir()
        run_analysis(path, str(out), design="between", compare_cols=["Group"],
                     selected_variables=["m1_amp", "m2_amp"])
        summary = build_summary(str(out), design="between")
        df = pd.read_csv(summary)
        assert (df["design"] == "between").all()

    def test_summary_records_preprocessing_outcomes_when_traces_passed(
            self, prepared):
        """Passing preprocessing_traces=... writes
        n_missing_filled/n_outliers_flagged per variable — the
        per-variable OUTCOME of preprocessing, distinct from the
        run-wide configuration. A variable absent from the traces
        (nothing was ever wrong with it) reads back as 0, not NaN or a
        missing column."""
        path, tmp = prepared
        out = tmp / "out4"
        out.mkdir()
        run_analysis(path, str(out), design="between", compare_cols=["Group"],
                     selected_variables=["m1_amp", "m2_amp"])
        traces = {
            "n_missing_filled": {"m1_amp": 3},
            "n_outliers_flagged": {"m1_amp": {"n": 2, "pct": 25.0}},
        }
        summary = build_summary(str(out), preprocessing_traces=traces)
        df = pd.read_csv(summary).set_index("variable")
        assert df.loc["m1_amp", "n_missing_filled"] == 3
        assert df.loc["m1_amp", "n_outliers_flagged"] == 2
        assert df.loc["m2_amp", "n_missing_filled"] == 0
        assert df.loc["m2_amp", "n_outliers_flagged"] == 0

    def test_summary_has_no_outcome_columns_when_traces_omitted(
            self, prepared):
        """The default (no caller passing preprocessing_traces yet)
        leaves both columns absent rather than filled with 0 — a
        column of all-zero would misleadingly claim preprocessing ran
        clean, when really no measurement was ever taken."""
        path, tmp = prepared
        out = tmp / "out5"
        out.mkdir()
        run_analysis(path, str(out), design="between", compare_cols=["Group"],
                     selected_variables=["m1_amp", "m2_amp"])
        summary = build_summary(str(out))
        df = pd.read_csv(summary)
        assert "n_missing_filled" not in df.columns
        assert "n_outliers_flagged" not in df.columns

    def test_summary_carries_no_posthoc_bookkeeping(self, prepared):
        """A 1-factor Between run goes through hypothesis_contrast.py,
        which writes its own n_posthoc/posthoc_method into
        results.csv. posthoc.csv is the source of the pairwise
        comparisons, so the summary drops both."""
        path, tmp = prepared
        out = tmp / "out6"
        out.mkdir()
        run_analysis(path, str(out), design="between", compare_cols=["Group"],
                     selected_variables=["m1_amp", "m2_amp"])
        summary = build_summary(str(out))
        df = pd.read_csv(summary)
        assert "n_posthoc" not in df.columns
        assert "posthoc_method" not in df.columns

    def test_correction_is_per_stratum_not_across_the_whole_file(self,
                                                                tmp_path):
        """Splitting runs separate analyses, so correcting across strata
        would penalise a variable for comparisons made in a different
        subset entirely."""
        out = tmp_path / "o"
        out.mkdir()
        pd.DataFrame({
            "variable": ["v1", "v2", "v1", "v2"],
            "stratum": ["S=1", "S=1", "S=2", "S=2"],
            "term": ["Group"] * 4,
            "p_value": [0.01, 0.02, 0.01, 0.02],
        }).to_csv(out / "results.csv", index=False)

        df = pd.read_csv(build_summary(str(out)))
        # Two families of two, so each q = p * 2 / rank, monotone: .02, .02
        for stratum in ("S=1", "S=2"):
            block = df[df["stratum"] == stratum]
            assert np.allclose(sorted(block["p_value_fdr_bh"]), [0.02, 0.02])

    def test_missing_results_raises_something_actionable(self, tmp_path):
        out = tmp_path / "empty"
        out.mkdir()
        with pytest.raises(RuntimeError, match="no variable was tested"):
            build_summary(str(out))


class TestNotAnalysed:
    """A requested measurement with no result is listed with its reason,
    never dropped silently."""

    def _table(self, tmp_path, **extra):
        rng = np.random.default_rng(5)
        rows = []
        for grp, shift in (("A", 0.0), ("B", 3.0)):
            for i in range(8):
                row = {"Sample": f"{grp}{i}", "Group": grp,
                       "m1_amp": rng.normal(10 + shift, 1.5)}
                row.update({k: f(grp, i) for k, f in extra.items()})
                rows.append(row)
        p = tmp_path / "preprocessed.csv"
        pd.DataFrame(rows).to_csv(p, index=False)
        return str(p)

    def test_a_clean_run_writes_no_file(self, prepared):
        path, tmp = prepared
        out = tmp / "clean"
        out.mkdir()
        run_analysis(path, str(out), design="between", compare_cols=["Group"],
                     selected_variables=["m1_amp", "m2_amp"])
        assert not os.path.exists(os.path.join(str(out), NOT_ANALYSED))

    def test_a_constant_variable_is_listed_with_its_reason(self, tmp_path):
        path = self._table(tmp_path, flat=lambda g, i: 4.0)
        out = tmp_path / "out"
        out.mkdir()
        run_analysis(path, str(out), design="between", compare_cols=["Group"],
                     selected_variables=["m1_amp", "flat"])
        rows = pd.read_csv(os.path.join(str(out), NOT_ANALYSED))
        assert list(rows["variable"]) == ["flat"]
        assert rows["reason"].iloc[0].startswith("Every value is")

    def test_a_mostly_empty_variable_is_listed(self, tmp_path):
        path = self._table(tmp_path,
                           sparse=lambda g, i: (1.0 if (g, i) == ("A", 0)
                                                else np.nan))
        out = tmp_path / "out"
        out.mkdir()
        run_analysis(path, str(out), design="between", compare_cols=["Group"],
                     selected_variables=["m1_amp", "sparse"])
        rows = pd.read_csv(os.path.join(str(out), NOT_ANALYSED))
        assert "missing" in rows.set_index("variable").loc["sparse", "reason"]

    def test_a_stale_file_is_removed(self, prepared):
        path, tmp = prepared
        out = tmp / "stale"
        out.mkdir()
        (out / NOT_ANALYSED).write_text("variable,stratum,reason\nx,,old\n")
        run_analysis(path, str(out), design="between", compare_cols=["Group"],
                     selected_variables=["m1_amp", "m2_amp"])
        assert not os.path.exists(os.path.join(str(out), NOT_ANALYSED))


class TestMagnitude:
    """Cohen's small/medium/large bucket, ported from VisoTrace's own
    classification. The threshold set has to match the effect size's own
    type — an eta-squared of 0.1 is a large effect, but a Cohen's d of 0.1
    is negligible, and using one threshold set for both would misclassify
    whichever type didn't get calibrated for."""

    def test_thresholds_differ_by_effect_type(self, tmp_path):
        out = tmp_path / "o"
        out.mkdir()
        pd.DataFrame({
            "variable": ["a", "b", "c"], "stratum": ["all"] * 3,
            "term": ["G"] * 3, "p_value": [0.5] * 3,
            "effect_size": [0.1, 0.1, 0.1],
            "effect_name": ["eta squared", "r", "Cohen's d"],
        }).to_csv(out / "results.csv", index=False)
        df = pd.read_csv(build_summary(str(out)))
        got = dict(zip(df["effect_name"], df["magnitude"]))
        # 0.1 eta-squared clears the eta 0.06 "medium" cut.
        assert got["eta squared"] == "Medium"
        # 0.1 r sits exactly on the r "small" cut (0.1), so it clears it.
        assert got["r"] == "Small"
        # 0.1 Cohen's d is below the d "small" cut (0.2): negligible.
        assert got["Cohen's d"] == "Negligible"

    def test_missing_effect_size_gets_no_magnitude(self, tmp_path):
        out = tmp_path / "o"
        out.mkdir()
        pd.DataFrame({"variable": ["a"], "stratum": ["all"], "term": ["G"],
                     "p_value": [0.5], "effect_size": [np.nan],
                     "effect_name": ["d"]}).to_csv(out / "results.csv",
                                                    index=False)
        df = pd.read_csv(build_summary(str(out)))
        assert df["magnitude"].iloc[0] == "" or pd.isna(df["magnitude"].iloc[0])


def test_single_factor_rows_name_their_factor_in_term(prepared):
    """The single-factor engine writes its factor as compare_col, which the
    summary does not keep; term carries it instead, so every row says what
    it tests and the report's effect matrix has a column to lay out by."""
    path, tmp = prepared
    out = tmp / "term"
    out.mkdir()
    run_analysis(path, str(out), design="between", compare_cols=["Group"],
                 selected_variables=["m1_amp", "m2_amp"])
    df = pd.read_csv(build_summary(str(out)))
    assert (df["term"] == "Group").all()
    assert "compare_col" not in df.columns


def test_one_factor_is_one_correction_family_across_engines(tmp_path):
    """A factor's effect forms one correction family whichever engine
    tested each variable: the single-factor engine (factor in
    compare_col) and a model engine (factor in term) answer the same
    question. An interaction stays in its own family."""
    pd.DataFrame([
        {"variable": "a", "stratum": "all", "compare_col": "Group",
         "p_value": 0.02},
        {"variable": "b", "stratum": "all", "term": "Group",
         "p_value": 0.01},
        {"variable": "c", "stratum": "all", "term": "Group",
         "p_value": 0.04},
        {"variable": "c", "stratum": "all", "term": "Interaction",
         "p_value": 0.03},
    ]).to_csv(tmp_path / "results.csv", index=False)
    df = pd.read_csv(build_summary(str(tmp_path)))
    group = df[df["term"] == "Group"].set_index("variable")
    # One family of three: q = p * 3 / rank, then monotone.
    assert np.isclose(group.loc["a", "p_value_fdr_bh"], 0.03)
    assert np.isclose(group.loc["b", "p_value_fdr_bh"], 0.03)
    assert np.isclose(group.loc["c", "p_value_fdr_bh"], 0.04)
    inter = df[df["term"] == "Interaction"]
    assert np.isclose(inter["p_value_fdr_bh"].iloc[0], 0.03)


class TestNotAnalysedFamilies:
    """Family tests (one repeated-measures model per group of columns)
    report their untested members too, under the family's name."""

    def _write(self, tmp_path, frame):
        pre = tmp_path / "preprocessed.csv"
        frame.to_csv(pre, index=False)
        return str(pre)

    def test_a_constant_family_is_listed_with_its_reason(self, tmp_path):
        frame = pd.DataFrame({"ID": ["a", "b", "c", "d"],
                              "Group": ["x", "x", "y", "y"],
                              "pre_duration_s": [5.0] * 4,
                              "post_duration_s": [5.0] * 4})
        pre = self._write(tmp_path, frame)
        rows = record_not_analysed(
            pre, str(tmp_path), [], families=[
                {"name": "duration_s",
                 "columns": ["pre_duration_s", "post_duration_s"]}])
        assert rows == [{"variable": "duration_s", "stratum": "",
                         "reason": "Every value is 5, in every group and level, so "
                                   "there is no difference to test."}]
        assert (tmp_path / NOT_ANALYSED).exists()

    def test_a_family_flat_within_every_sample_says_so(self, tmp_path):
        """Values differ between samples but not across the series, so a
        repeated-measures model has nothing to compare."""
        frame = pd.DataFrame({"ID": ["a", "b", "c"],
                              "pre_lat_ms": [15.0, 15.5, 16.0],
                              "post_lat_ms": [15.0, 15.5, 16.0]})
        pre = self._write(tmp_path, frame)
        rows = record_not_analysed(
            pre, str(tmp_path), [], families=[
                {"name": "lat_ms",
                 "columns": ["pre_lat_ms", "post_lat_ms"]}])
        assert rows[0]["reason"].startswith("Every sample has the same")

    def test_a_tested_family_is_not_listed(self, tmp_path):
        frame = pd.DataFrame({"ID": ["a", "b"], "pre_x": [1.0, 2.0],
                              "post_x": [2.0, 3.0]})
        pre = self._write(tmp_path, frame)
        pd.DataFrame({"variable": ["x"], "stratum": ["all"]}).to_csv(
            tmp_path / "results.csv", index=False)
        rows = record_not_analysed(
            pre, str(tmp_path), [], families=[
                {"name": "x", "vars": ["pre_x", "post_x"]}])
        assert rows == []
        assert not (tmp_path / NOT_ANALYSED).exists()

    def test_untested_plain_measurements_carry_the_given_reason(
            self, tmp_path):
        frame = pd.DataFrame({"ID": ["a", "b"], "only_x": [1.0, 2.0]})
        pre = self._write(tmp_path, frame)
        rows = record_not_analysed(pre, str(tmp_path), ["only_x"],
                                   untested_reason="No factor.")
        assert rows[0]["reason"] == "No factor."

    def test_capture_output_keeps_what_is_printed(self, capsys):
        from run import capture_output
        with capture_output() as log:
            print("[mod] x [all] failed: boom")
        assert "failed: boom" in log.getvalue()
        assert "failed: boom" in capsys.readouterr().out

    def test_a_failed_family_names_its_own_failure(self, tmp_path):
        """A family engine names the variable only as "value"; the marker
        printed after each family ties each failure to its family."""
        from run import FAMILY_DONE
        frame = pd.DataFrame({"ID": ["a", "b"], "pre_x": [1.0, 2.0],
                              "post_x": [3.0, 5.0], "pre_y": [1.0, 4.0],
                              "post_y": [2.0, 3.0]})
        pre = self._write(tmp_path, frame)
        log = ("  [mixed_anova] value [None] failed: first reason\n"
               f"{FAMILY_DONE}'x'\n"
               "  [mixed_anova] value [None] failed: second reason\n"
               f"{FAMILY_DONE}'y'\n")
        rows = record_not_analysed(
            pre, str(tmp_path), [], log_text=log, families=[
                {"name": "x", "columns": ["pre_x", "post_x"]},
                {"name": "y", "columns": ["pre_y", "post_y"]}])
        reasons = {r["variable"]: r["reason"] for r in rows}
        assert reasons == {"x": "The test failed: first reason",
                           "y": "The test failed: second reason"}


def test_clear_previous_results_removes_only_what_runs_append_to(tmp_path):
    for name in ("results.csv", "posthoc.csv", NOT_ANALYSED,
                 "preprocessed.csv"):
        (tmp_path / name).write_text("x\n")
    clear_previous_results(str(tmp_path))
    assert sorted(p.name for p in tmp_path.iterdir()) == ["preprocessed.csv"]


def test_rows_without_term_or_stratum_are_one_family(tmp_path):
    """No term and no stratum column: every row still shares one family
    (the first row must not be corrected on its own)."""
    pd.DataFrame({"variable": ["a", "b", "c"],
                  "p_value": [0.01, 0.02, 0.04]}).to_csv(
        tmp_path / "results.csv", index=False)
    df = pd.read_csv(build_summary(str(tmp_path))).set_index("variable")
    assert np.allclose(df.loc[["a", "b", "c"], "p_value_fdr_bh"],
                       [0.03, 0.03, 0.04])


def test_single_factor_rows_are_one_family(tmp_path):
    """The single-factor engine writes no term column; all its rows are
    one family, the first one included."""
    pd.DataFrame({"variable": ["a", "b", "c"], "stratum": "all",
                  "compare_col": "Group",
                  "p_value": [0.01, 0.02, 0.04]}).to_csv(
        tmp_path / "results.csv", index=False)
    df = pd.read_csv(build_summary(str(tmp_path))).set_index("variable")
    assert np.allclose(df.loc[["a", "b", "c"], "p_value_fdr_bh"],
                       [0.03, 0.03, 0.04])


def test_primary_measures_are_corrected_apart(tmp_path):
    """Declared primary measures form their own Benjamini-Hochberg
    family: exploratory measures do not dilute their correction."""
    import pandas as pd
    from run import build_summary
    rows = [{"variable": f"m{i}", "term": "Group", "stratum": "all",
             "p_value": p, "test": "t"} for i, p in
            enumerate([0.01, 0.02, 0.03, 0.04, 0.5, 0.6, 0.7, 0.8])]
    pd.DataFrame(rows).to_csv(tmp_path / "results.csv", index=False)
    path = build_summary(str(tmp_path), primary=["m0"])
    out = pd.read_csv(path).set_index("variable")
    assert out.loc["m0", "role"] == "primary"
    assert out.loc["m1", "role"] == "exploratory"
    # Alone in its family, m0 keeps its p-value as q.
    assert abs(out.loc["m0", "p_value_fdr_bh"] - 0.01) < 1e-12


def test_one_factor_is_one_family_across_engines(tmp_path):
    """The single-factor engine names its factor in compare_col, the family
    models in term; both test the same factor and share one
    Benjamini-Hochberg family. Interactions form their own."""
    pd.DataFrame([
        {"variable": "plain", "stratum": "all", "compare_col": "Genotype",
         "p_value": 0.02},
        {"variable": "fam_a", "stratum": "all", "term": "Genotype",
         "p_value": 0.01},
        {"variable": "fam_b", "stratum": "all", "term": "Genotype",
         "p_value": 0.04},
        {"variable": "fam_b", "stratum": "all", "term": "Genotype x Level",
         "p_value": 0.03},
    ]).to_csv(tmp_path / "results.csv", index=False)
    df = pd.read_csv(build_summary(str(tmp_path)))
    group = df[df["term"] == "Genotype"].set_index("variable")
    assert len(group) == 3
    assert np.isclose(group.loc["plain", "p_value_fdr_bh"], 0.03)
    assert np.isclose(group.loc["fam_a", "p_value_fdr_bh"], 0.03)
    assert np.isclose(group.loc["fam_b", "p_value_fdr_bh"], 0.04)
    inter = df[df["term"] == "Genotype x Level"]
    assert np.isclose(inter["p_value_fdr_bh"].iloc[0], 0.03)
