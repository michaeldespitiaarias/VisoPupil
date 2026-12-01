"""Tests for stats/preprocessing.py helpers.

Ported from VisoTrace's own tests/test_preprocessing.py — the module
is nearly byte-identical between the two apps (the only real
difference is _MEASURE_PATTERNS, extended here with Water Maze
suffixes instead of ERG/VEP ones), so the same coverage applies with
fixtures renamed from ERG/Water Maze columns to Water Maze ones. The full
preprocessing pipeline is exercised indirectly by the stats-engine
tests (they consume a preprocessed frame). This file covers the two
pure helpers that are re-used everywhere: `classify_columns` and
`drop_degenerate_measures`, plus the missing-value and outlier skip
gates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from preprocessing import (classify_columns, drop_degenerate_measures,
                              _handle_missing, _replace_outliers_iqr,
                              DEFAULT_CONFIG)
from synthetic_tables import synth_water_maze_report, write_csv  # noqa: F401,E501


# ── classify_columns ────────────────────────────────────────────

class TestClassifyColumns:
    def test_id_columns_detected(self, synth_water_maze_report):
        cls = classify_columns(synth_water_maze_report)
        assert "Mouse_ID" in cls["id"]

    def test_measure_columns_detected(self, synth_water_maze_report):
        cls = classify_columns(synth_water_maze_report)
        # Every column whose name matches the Water Maze-report
        # convention should land in "measure".
        assert "training1_escape" in cls["measure"]
        assert "training2_escape" in cls["measure"]
        assert "training1_mean_speed_cm_per_s" in cls["measure"]

    def test_metadata_columns_detected(self, synth_water_maze_report):
        cls = classify_columns(synth_water_maze_report)
        assert "Group" in cls["meta_cat"]
        assert "Gender" in cls["meta_cat"]

    def test_detected_and_quality_columns_excluded(self):
        df = pd.DataFrame({
            "Mouse ID": ["A"],
            "training1_escape": [0.6],
            "training1_escape_detected": [1],       # -> meta_num
            "training1_escape_quality_pct": [92.5], # -> meta_num
        })
        cls = classify_columns(df)
        # The measure suffixes _detected / _quality_pct never count
        # as measurements — they're detection-QA metadata.
        assert "training1_escape_detected" in cls["meta_num"]
        assert "training1_escape_quality_pct" in cls["meta_num"]
        assert "training1_escape" in cls["measure"]


# ── drop_degenerate_measures ────────────────────────────────────

class TestDropDegenerateMeasures:
    def test_healthy_columns_kept(self):
        df = pd.DataFrame({
            "good": [1.0, 2.0, 3.0, 4.0, 5.0],
        })
        kept, reasons = drop_degenerate_measures(df, ["good"])
        assert kept == ["good"]
        assert reasons == {}

    def test_constant_columns_dropped(self):
        df = pd.DataFrame({"flat": [7.0] * 5})
        kept, reasons = drop_degenerate_measures(df, ["flat"])
        assert kept == []
        assert "zero variance" in reasons["flat"]

    def test_all_nan_dropped(self):
        df = pd.DataFrame({"nan_col": [np.nan] * 5})
        kept, reasons = drop_degenerate_measures(df, ["nan_col"])
        assert kept == []
        assert "NaN fraction 100%" in reasons["nan_col"]

    def test_high_nan_dropped_when_over_threshold(self):
        # 9 of 10 are NaN → 90 % → NOT dropped at default 0.90 threshold
        # (threshold is strictly >, not >=)
        # so this row exercises the boundary.
        df = pd.DataFrame({"col": [1.0] + [np.nan] * 9})
        kept, reasons = drop_degenerate_measures(
            df, ["col"], max_nan_frac=0.90)
        # 90 % NaN, only 1 non-null → fails the "< 2 non-null" check
        assert kept == []
        assert "non-null" in reasons["col"]

    def test_lower_threshold_drops_more(self):
        df = pd.DataFrame({
            "half_nan": [1.0, 2.0, np.nan, np.nan],   # 50 % NaN
            "quarter_nan": [1.0, 2.0, 3.0, np.nan],   # 25 % NaN
        })
        kept, reasons = drop_degenerate_measures(
            df, ["half_nan", "quarter_nan"], max_nan_frac=0.30)
        # half_nan is over 0.30 → dropped
        # quarter_nan is at 0.25 → kept
        assert "half_nan" not in kept
        assert "quarter_nan" in kept

    def test_single_non_null_dropped(self):
        df = pd.DataFrame({"lonely": [42.0, np.nan, np.nan, np.nan]})
        kept, reasons = drop_degenerate_measures(df, ["lonely"],
                                                          max_nan_frac=0.99)
        assert kept == []
        assert "non-null" in reasons["lonely"]

    def test_missing_column_skipped_silently(self):
        df = pd.DataFrame({"real": [1.0, 2.0, 3.0]})
        kept, reasons = drop_degenerate_measures(
            df, ["real", "does_not_exist"])
        assert kept == ["real"]
        assert "does_not_exist" not in reasons

    def test_empty_dataframe_returns_input_unchanged(self):
        df = pd.DataFrame()
        kept, reasons = drop_degenerate_measures(df, ["a", "b"])
        assert kept == ["a", "b"]
        assert reasons == {}

    def test_permissive_threshold_keeps_high_nan(self):
        df = pd.DataFrame({"col": [1.0, 2.0, 3.0, np.nan, np.nan]})
        # 40 % NaN, 3 non-null → kept even with max_nan_frac=1.0
        kept, _ = drop_degenerate_measures(df, ["col"], max_nan_frac=1.0)
        assert kept == ["col"]


# ── _handle_missing: per-column skip gate ────────────────────────

class TestMissingValueSkipGate:
    def _frame(self):
        # IS: 10 % missing (safely under the gate)
        # IV: 80 % missing (well over the default 50 % gate)
        return pd.DataFrame({
            "Mouse ID": [f"M{i}" for i in range(10)],
            "Group":    ["A"] * 5 + ["B"] * 5,
            "training1_escape": [0.5, 0.6, np.nan, 0.7, 0.6,
                               0.5, 0.6, 0.7, 0.6, 0.5],
            "training1_total_distance_cm": [0.6, np.nan, np.nan, np.nan, np.nan,
                               0.7, np.nan, np.nan, np.nan, np.nan],
        })

    def test_column_under_threshold_is_imputed(self):
        df = self._frame()
        cols = classify_columns(df)
        cfg = {**DEFAULT_CONFIG, "missing_numeric": "median"}
        out = _handle_missing(df, cols, cfg, group_cols=["Group"])
        assert out["training1_escape"].isna().sum() == 0

    def test_column_over_threshold_is_left_unimputed(self):
        df = self._frame()
        cols = classify_columns(df)
        cfg = {**DEFAULT_CONFIG, "missing_numeric": "median"}
        out = _handle_missing(df, cols, cfg, group_cols=["Group"])
        # 80 % missing > 50 % default gate → NaNs untouched, nothing
        # dropped (still 10 rows, column still present).
        assert out["training1_total_distance_cm"].isna().sum() == 8
        assert len(out) == 10
        assert "training1_total_distance_cm" in out.columns

    def test_gate_applies_regardless_of_method(self):
        """The gate is universal — not just for the explicit drop_cols
        method — so interpolate/mean must respect it too."""
        df = self._frame()
        cols = classify_columns(df)
        for method in ("mean", "interpolate"):
            cfg = {**DEFAULT_CONFIG, "missing_numeric": method}
            out = _handle_missing(df.copy(), cols, cfg, group_cols=["Group"])
            assert out["training1_total_distance_cm"].isna().sum() == 8, method

    def test_custom_threshold_changes_the_gate(self):
        # Group A: 1/5 missing (valid_frac 0.8 — always passes the
        # separate per-GROUP 50 % valid-fraction check). Group B:
        # 5/5 missing (valid_frac 0 — always fails that check,
        # regardless of the column-level gate). Column overall: 6/10
        # = 60 % missing.
        df = pd.DataFrame({
            "Mouse ID": [f"M{i}" for i in range(10)],
            "Group":    ["A"] * 5 + ["B"] * 5,
            "training1_total_distance_cm": [0.5, 0.6, 0.7, 0.6, np.nan,
                               np.nan, np.nan, np.nan, np.nan, np.nan],
        })
        cols = classify_columns(df)
        # At the 50 % default, 60 % missing skips the column entirely
        # — group A's lone NaN stays unfilled even though group A
        # itself is well-observed.
        cfg_default = {**DEFAULT_CONFIG, "missing_numeric": "median"}
        out_default = _handle_missing(df.copy(), cols, cfg_default,
                                        group_cols=["Group"])
        a_default = out_default[out_default["Group"] == "A"]
        assert a_default["training1_total_distance_cm"].isna().sum() == 1

        # Raise the gate to 70 % — 60 % now clears it, so group A
        # (which individually has enough valid data) gets filled.
        # Group B stays NaN regardless — it fails the separate
        # per-group valid-fraction check either way.
        cfg_raised = {**DEFAULT_CONFIG, "missing_numeric": "median",
                       "mv_drop_pct": 70}
        out_raised = _handle_missing(df.copy(), cols, cfg_raised,
                                       group_cols=["Group"])
        a_raised = out_raised[out_raised["Group"] == "A"]
        b_raised = out_raised[out_raised["Group"] == "B"]
        assert a_raised["training1_total_distance_cm"].isna().sum() == 0
        assert b_raised["training1_total_distance_cm"].isna().sum() == 5

    def test_drop_cols_method_unaffected(self):
        """drop_cols keeps its own distinct, harder behaviour: the
        column is removed outright, not just skipped."""
        df = self._frame()
        cols = classify_columns(df)
        cfg = {**DEFAULT_CONFIG, "missing_numeric": "drop_cols",
                "mv_drop_pct": 50}
        out = _handle_missing(df, cols, cfg, group_cols=["Group"])
        assert "training1_total_distance_cm" not in out.columns
        assert "training1_escape" in out.columns


# ── _replace_outliers_iqr: replacement-skip gate ─────────────────

class TestOutlierSkipGate:
    def _frame(self):
        # Group A: 1 of 5 flagged under z-score (20 %, at the gate,
        # not over it) → replaced.
        # Group B: 2 of 6 flagged (33 %, over the 20 % gate) →
        # left alone, diagnostic column added instead.
        return pd.DataFrame({
            "Mouse ID": [f"M{i}" for i in range(11)],
            "Group":    ["A"] * 5 + ["B"] * 6,
            "training1_escape": [10, 11, 12, 13, 100,
                               1, 2, 3, 4, 90, 95],
        })

    def test_at_gate_group_is_replaced(self):
        df = self._frame()
        cols = classify_columns(df)
        cfg = {**DEFAULT_CONFIG, "outlier_detect": "zscore",
                "zscore_threshold": 1.0, "outlier_replacement": "median",
                "outlier_pct_skip": 20}
        out, summary = _replace_outliers_iqr(df, cols, 1.5, ["Group"], cfg=cfg)
        group_a = out[out["Group"] == "A"]["training1_escape"]
        assert 100 not in group_a.values
        assert summary["training1_escape"]["n"] == 3

    def test_over_gate_group_is_left_unreplaced_and_flagged(self):
        df = self._frame()
        cols = classify_columns(df)
        cfg = {**DEFAULT_CONFIG, "outlier_detect": "zscore",
                "zscore_threshold": 1.0, "outlier_replacement": "median",
                "outlier_pct_skip": 20}
        out, _ = _replace_outliers_iqr(df, cols, 1.5, ["Group"], cfg=cfg)
        group_b = out[out["Group"] == "B"]["training1_escape"]
        # Original 90 / 95 survive untouched.
        assert 90 in group_b.values and 95 in group_b.values
        flag_col = "training1_escape_outlier"
        assert flag_col in out.columns
        assert out.loc[out["Group"] == "B", flag_col].sum() == 2

    def test_flag_strategy_bypasses_the_gate_entirely(self):
        """strategy == 'flag' is already non-destructive for
        everything, so the gate should not need to run at all —
        every flagged cell (both groups) gets the diagnostic column."""
        df = self._frame()
        cols = classify_columns(df)
        cfg = {**DEFAULT_CONFIG, "outlier_detect": "zscore",
                "zscore_threshold": 1.0, "outlier_replacement": "flag",
                "outlier_pct_skip": 20}
        out, _ = _replace_outliers_iqr(df, cols, 1.5, ["Group"], cfg=cfg)
        flag_col = "training1_escape_outlier"
        assert out[flag_col].sum() == 3   # 1 in A + 2 in B

    def test_zscore_threshold_is_configurable(self):
        """A looser z-score threshold flags nothing at all — confirms
        the value actually comes from cfg, not a hardcoded 3."""
        df = self._frame()
        cols = classify_columns(df)
        cfg = {**DEFAULT_CONFIG, "outlier_detect": "zscore",
                "zscore_threshold": 10.0, "outlier_replacement": "median"}
        _, summary = _replace_outliers_iqr(df, cols, 1.5, ["Group"], cfg=cfg)
        assert summary == {}


class TestFamilyTransforms:
    """A repeated-measures family (one column per level of one axis) is
    transformed as one unit, so the differences between its levels, the
    very thing a family is tested for, survive the transform."""

    FAMILY = [["low_amp_uV", "high_amp_uV"]]

    @staticmethod
    def _table():
        rng = np.random.default_rng(3)
        low = rng.normal(10, 1, 12)
        return pd.DataFrame({"Group": ["A", "B"] * 6,
                             "low_amp_uV": low,
                             "high_amp_uV": low + 5 + rng.normal(0, 0.5, 12)})

    @staticmethod
    def _run(df, method, scope="all", groups=None):
        from preprocessing import _apply_transform
        return _apply_transform(
            df, {"measure": ["low_amp_uV", "high_amp_uV"]},
            {"transform": method, "transform_scope": scope}, 0.05, ["Group"],
            column_groups=groups)

    def test_zscore_per_column_erases_the_level_gap(self):
        out = self._run(self._table(), "zscore")
        gap = out["high_amp_uV"].mean() - out["low_amp_uV"].mean()
        assert abs(gap) < 1e-9

    @pytest.mark.parametrize("method", ["zscore", "minmax"])
    def test_a_family_keeps_its_level_gap(self, method):
        out = self._run(self._table(), method, groups=self.FAMILY)
        assert (out["high_amp_uV"] > out["low_amp_uV"]).all()
        gap = out["high_amp_uV"].mean() - out["low_amp_uV"].mean()
        assert gap > (1.0 if method == "zscore" else 0.3)

    def test_one_failing_level_transforms_the_whole_family(self):
        df = self._table()
        df.loc[0, "high_amp_uV"] = 500.0
        out = self._run(df, "log", scope="non_normal", groups=self.FAMILY)
        assert np.allclose(out["low_amp_uV"], np.log1p(df["low_amp_uV"]))
        assert np.allclose(out["high_amp_uV"], np.log1p(df["high_amp_uV"]))

    def test_box_cox_uses_one_lambda_for_the_family(self):
        from scipy import stats
        df = self._table()
        out = self._run(df, "boxcox", groups=self.FAMILY)
        _t, lmbda = stats.boxcox(df[["low_amp_uV", "high_amp_uV"]]
                                 .stack().values)
        assert np.allclose(out["low_amp_uV"],
                           stats.boxcox(df["low_amp_uV"].values, lmbda=lmbda))


class TestRemoveOutliers:
    """The default handling removes an outlier: the cell is left empty,
    never filled back in, and the rest of the row stays. A group with more
    than 15 % of its values flagged keeps them, only marked."""

    @staticmethod
    def _run(values, cfg=None):
        from preprocessing import _replace_outliers_iqr
        df = pd.DataFrame({"Group": ["A"] * len(values),
                           "b_amp_uV": values,
                           "a_amp_uV": np.arange(len(values), dtype=float)})
        cols = {"measure": ["b_amp_uV", "a_amp_uV"]}
        return _replace_outliers_iqr(df, cols, 1.5, ["Group"], cfg or {})[0]

    def test_the_outlier_is_left_empty_and_the_row_stays(self):
        vals = [10.0, 11, 9, 10, 12, 11, 10, 9, 11, 10, 12, 10, 11, 9, 80]
        out = self._run(vals)
        assert len(out) == len(vals)
        assert np.isnan(out["b_amp_uV"].iloc[-1])
        assert out["b_amp_uV"].iloc[:-1].tolist() == vals[:-1]
        assert out["a_amp_uV"].iloc[-1] == len(vals) - 1

    def test_more_than_15_percent_flagged_keeps_the_values(self):
        vals = [10.0, 11, 9, 10, 80]          # 1 of 5 = 20 % flagged
        out = self._run(vals)
        assert out["b_amp_uV"].tolist() == vals
        assert out["b_amp_uV_outlier"].tolist() == [False] * 4 + [True]

    def test_replacing_stays_available(self):
        vals = [10.0, 11, 9, 10, 12, 11, 10, 9, 11, 10, 12, 10, 11, 9, 80]
        out = self._run(vals, {"outlier_replacement": "median"})
        assert out["b_amp_uV"].iloc[-1] == pytest.approx(
            float(np.median(vals)))


def test_none_leaves_every_missing_value_missing():
    """The default: nothing is filled in, numeric or categorical."""
    import numpy as np
    import pandas as pd
    from preprocessing import DEFAULT_CONFIG, _handle_missing
    df = pd.DataFrame({"Group": ["A", "A", None, "B"],
                       "x_amp_uV": [1.0, np.nan, 3.0, np.nan]})
    cols = {"measure": ["x_amp_uV"], "meta_cat": ["Group"], "meta_num": []}
    assert DEFAULT_CONFIG["missing_numeric"] == "none"
    out = _handle_missing(df, cols, dict(DEFAULT_CONFIG), ["Group"])
    assert out["x_amp_uV"].isna().sum() == 2
    assert out["Group"].isna().sum() == 1
