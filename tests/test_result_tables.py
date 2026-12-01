"""stats/result_tables.py: the methods paragraph, the descriptives (mean ±
SD), the sensitivity columns and Statistics.xlsx. Identical in every app."""
import math

import numpy as np
import pandas as pd
import pytest

from result_tables import (add_sensitivity, descriptives, detectable_f,
                           effect_to_f, methods_text, results_table_html,
                           write_workbook)


def _summary():
    return pd.DataFrame([
        {"variable": "amp", "term": "Group", "test": "F (mixed model)",
         "mode": "random intercept per subject", "statistic": 9.0,
         "df1": 1, "df2": 18, "p_value": 0.008, "p_value_fdr_bh": 0.016,
         "effect_size": 0.33, "effect_name": "partial η²", "n_total": 20},
        {"variable": "escape", "term": "Group",
         "test": "F (Wald, logistic GEE)", "mode": "logistic GEE",
         "statistic": 1.0, "df1": 1, "df2": 19, "p_value": 0.33,
         "p_value_fdr_bh": 0.33, "effect_size": 2.0,
         "effect_name": "odds ratio", "n_total": 20},
        {"variable": "latency", "term": "Group", "test": "F (Wald, Cox model)",
         "mode": "Cox", "statistic": 4.0, "df1": 1, "df2": 19,
         "p_value": 0.06, "p_value_fdr_bh": 0.09, "effect_size": 0.5,
         "effect_name": "hazard ratio", "n_total": 20},
        {"variable": "speed", "term": "Group", "test": "Welch's t-test",
         "mode": "", "statistic": 2.2, "df1": np.nan, "df2": np.nan,
         "p_value": 0.04, "p_value_fdr_bh": 0.06, "effect_size": 0.8,
         "effect_name": "Cohen's d", "n_total": 20},
    ])


class TestEffectAsF:
    def test_conversions(self):
        assert effect_to_f(0.2, "partial η²") == pytest.approx(0.5)
        assert effect_to_f(0.8, "Cohen's d") == pytest.approx(0.4)
        assert effect_to_f(-0.8, "standardised difference") == \
            pytest.approx(0.4)
        assert effect_to_f(0.6, "r") == pytest.approx(0.75)

    def test_odds_ratio_through_the_logistic_conversion(self):
        f = math.log(4) * math.sqrt(3) / math.pi / 2
        assert effect_to_f(4, "odds ratio") == pytest.approx(f)
        # 4 and 1/4 are the same effect in opposite directions.
        assert effect_to_f(0.25, "odds ratio") == pytest.approx(f)

    def test_rate_and_hazard_ratios_stay_blank(self):
        assert np.isnan(effect_to_f(2, "hazard ratio"))
        assert np.isnan(effect_to_f(2, "rate ratio"))
        assert np.isnan(effect_to_f(np.nan, "d"))


class TestDetectableEffect:
    def test_matches_the_noncentral_f_power(self):
        from scipy import stats
        f = detectable_f(1, 38)
        lam = f * f * 40
        crit = stats.f.ppf(0.95, 1, 38)
        assert stats.ncf.sf(crit, 1, 38, lam) == pytest.approx(0.80, abs=1e-6)
        # Two groups of 20: d ≈ 0.91, f ≈ 0.45 (Cohen's tables).
        assert f == pytest.approx(0.45, abs=0.01)

    def test_smaller_with_more_subjects(self):
        assert detectable_f(1, 98) < detectable_f(1, 18)

    def test_blank_without_degrees_of_freedom(self):
        assert np.isnan(detectable_f(np.nan, 10))
        assert np.isnan(detectable_f(1, 0))

    def test_columns_added(self):
        out = add_sensitivity(_summary())
        assert {"effect_f", "detectable_f_80"} <= set(out.columns)
        assert out.loc[0, "effect_f"] == pytest.approx(
            math.sqrt(0.33 / 0.67), abs=1e-3)
        assert np.isfinite(out.loc[1, "effect_f"])
        assert np.isnan(out.loc[2, "effect_f"])


class TestMethodsText:
    def test_names_every_model_used(self):
        text = methods_text(_summary(), "animal")
        assert "linear mixed model" in text and "per animal" in text
        assert "logistic" in text and "generalised estimating" in text
        assert "Cox proportional-hazards" in text
        assert "Welch's t-test (1)" in text
        assert "Dispersion is reported as SD" in text
        # The discrete and survival models are not described as tests
        # chosen from normality.
        single = text.split("Single-factor comparisons used")[1]
        assert "GEE" not in single and "Cox" not in single

    def test_empty(self):
        assert methods_text(pd.DataFrame()) == ""


class TestDescriptives:
    def test_mean_and_sample_sd_per_group(self):
        pre = pd.DataFrame({"Group": ["A"] * 3 + ["B"] * 3,
                            "speed": [1.0, 2.0, 3.0, 4.0, 6.0, np.nan]})
        d = descriptives(_summary().iloc[[3]], pre, ["Group"])
        a = d[d["level"] == "A"].iloc[0]
        b = d[d["level"] == "B"].iloc[0]
        assert (a["n"], a["mean"], a["sd"]) == (3, 2.0, pytest.approx(1.0))
        assert (b["n"], b["mean"]) == (2, 5.0)
        assert b["sd"] == pytest.approx(np.std([4.0, 6.0], ddof=1))

    def test_a_family_is_each_subjects_mean_over_its_levels(self):
        pre = pd.DataFrame({"Group": ["A", "A"],
                            "low_amp": [1.0, 3.0], "high_amp": [3.0, 5.0]})
        d = descriptives(_summary().iloc[[0]], pre, ["Group"])
        assert d.iloc[0]["mean"] == pytest.approx(3.0)


class TestResultsTable:
    def test_html_lists_every_test(self, tmp_path):
        html = results_table_html(_summary())
        for var in ("amp", "escape", "latency", "speed"):
            assert var in html
        assert "res-table" in html


@pytest.mark.requires_openpyxl
class TestWorkbook:
    def test_sheets_and_no_standard_error(self, tmp_path):
        pytest.importorskip("openpyxl")
        pre = pd.DataFrame({"Group": ["A", "A", "B", "B"],
                            "amp": [1.0, 2.0, 3.0, 5.0]})
        pre_path = tmp_path / "preprocessed.csv"
        pre.to_csv(pre_path, index=False)
        ph = pd.DataFrame({"variable": ["amp"], "group_a": ["A"],
                           "group_b": ["B"], "estimate": [-2.5],
                           "std_error": [0.7], "se": [0.7], "sd": [1.1],
                           "p_adjusted": [0.03]})
        path = write_workbook(tmp_path / "Statistics.xlsx", _summary(), ph,
                              pre_path, None, {"alpha": 0.05}, "animal")
        book = pd.read_excel(path, sheet_name=None)
        assert {"Results", "Descriptives", "Pairwise", "Methods"} <= set(book)
        assert not {"std_error", "se"} & set(book["Pairwise"].columns)
        assert "sd" in book["Pairwise"].columns
        assert "Detectable f (80 % power)" in book["Results"].columns
        desc = book["Descriptives"]
        b = desc[(desc["variable"] == "amp") & (desc["level"] == "B")]
        assert b["sd"].iloc[0] == pytest.approx(np.std([3, 5], ddof=1),
                                                abs=1e-4)
        assert "linear mixed model" in book["Methods"]["Value"].iloc[0]


class TestPrimaryMeasures:
    def test_primary_rows_come_first_and_the_methods_say_so(self):
        from result_tables import results_rows
        summary = _summary()
        summary["role"] = ["exploratory", "primary", "exploratory",
                           "exploratory"]
        table = results_rows(summary)
        assert table.iloc[0]["Measurement"] == "escape"
        assert table.iloc[0]["Role"] == "primary"
        text = methods_text(summary, "animal")
        assert "1 measure was declared primary" in text


def test_a_constant_measurement_names_its_value():
    from result_tables import constant_reason
    df = pd.DataFrame({"t1_freezing_bouts_count": [0, 0, 0],
                       "t2_freezing_bouts_count": [0, 0, 0],
                       "speed": [1.0, 2.0, 3.0]})
    assert constant_reason(df, "freezing_bouts_count").startswith(
        "Every value is 0")
    assert constant_reason(df, "speed") == ""
