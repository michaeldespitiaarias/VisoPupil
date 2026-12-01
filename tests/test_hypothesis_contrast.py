"""Tests for stats/hypothesis_contrast.py.

Ported from VisoTrace's own tests/test_hypothesis_contrast.py — the
module is byte-identical between the two apps, so the same coverage
applies with fixtures renamed from circadian columns to Water Maze ones.
Exercises the 1-factor entry point on both between-subject and
within-subject designs with 2, 3 and 4 levels so the parametric and
non-parametric branches are both taken. Also probes the NaN-filter
integration and the effect-size / p-value columns downstream
consumers rely on.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from hypothesis_contrast import process_hypothesis_contrast
from synthetic_tables import synth_water_maze_report, write_csv  # noqa: F401,E501


# ── helpers ─────────────────────────────────────────────────────

def _read_results(output_folder):
    return pd.read_csv(os.path.join(output_folder, "results.csv"))


def _read_posthoc(output_folder):
    p = os.path.join(output_folder, "posthoc.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


# ── between designs: 2 vs 3 vs 4 groups ─────────────────────────

class TestBetweenTwoGroups:
    def test_significant_two_group_test_flags_correctly(
            self, synth_water_maze_report, write_csv, tmp_path):
        p = write_csv(synth_water_maze_report)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False)
        res = _read_results(out)
        # The synth fixture has a strong Control vs Treated effect on
        # the altered_photoperiod columns — expect p < 0.01 for those.
        for var in ["training2_escape", "training2_total_distance_cm"]:
            row = res[res["variable"] == var].iloc[0]
            assert float(row["p_value"]) < 0.01, \
                f"expected significant p for {var}, got {row['p_value']}"

    def test_test_column_names_a_2_group_test(
            self, synth_water_maze_report, write_csv, tmp_path):
        p = write_csv(synth_water_maze_report)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False)
        res = _read_results(out)
        tests = set(res["test"].dropna().unique())
        # Any of t-test / Welch's / Mann-Whitney is acceptable
        # depending on the normality + homoscedasticity flags.
        assert any("t-test" in t.lower() or "mann" in t.lower()
                     or "welch" in t.lower() for t in tests)


class TestBetweenThreeGroups:
    @pytest.fixture
    def three_groups_frame(self, rng):
        n_per = 8
        rows = []
        for g, mean in [("A", 200), ("B", 150), ("C", 80)]:
            for i in range(n_per):
                rows.append({
                    "Mouse ID": f"{g}{i:02d}",
                    "Group":    g,
                    "entrainment_amplitude":
                        rng.normal(mean, 15),
                })
        return pd.DataFrame(rows)

    def test_omnibus_significant_and_posthoc_emitted(
            self, three_groups_frame, write_csv, tmp_path):
        p = write_csv(three_groups_frame)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False)
        res = _read_results(out)
        assert len(res) >= 1
        assert float(res.iloc[0]["p_value"]) < 0.001

        # 3-group design MUST produce posthoc rows
        ph = _read_posthoc(out)
        assert len(ph) >= 3   # C(3, 2) = 3 pairs

    def test_posthoc_labels_carry_group_names(
            self, three_groups_frame, write_csv, tmp_path):
        p = write_csv(three_groups_frame)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False)
        ph = _read_posthoc(out)
        assert not ph.empty
        pairs = set(zip(ph["group_a"], ph["group_b"]))
        expected = {("A", "B"), ("A", "C"), ("B", "C")}
        # Order within a pair may flip — normalise to a set of
        # frozensets.
        got = {frozenset(p) for p in pairs}
        want = {frozenset(p) for p in expected}
        assert got == want


# ── within designs: paired path ─────────────────────────────────

class TestWithinPaired:
    @pytest.fixture
    def repeated_frame(self, rng):
        """3 timepoints per subject, a strong monotonic decline
        (20 %/step). hypothesis_contrast.py is fully domain-agnostic
        — this shape (one row per subject per level, long format) is
        what a genuine Within design needs, the shape no ordinary
        circadian_report.csv column ever provides (see
        phase_families.py's own module docstring); tested here
        directly against the engine rather than through the app,
        which structurally cannot reach this path on real data."""
        subjects = [f"S{i:02d}" for i in range(8)]
        rows = []
        for s in subjects:
            base = rng.normal(200, 15)
            for i, tp in enumerate(["Baseline", "Week4", "Week12"]):
                rows.append({
                    "Mouse ID": f"{s}{tp}",
                    "Subject": s,
                    "Timepoint": tp,
                    "entrainment_amplitude": base * (1 - 0.2 * i)
                                            + rng.normal(0, 8),
                })
        return pd.DataFrame(rows)

    def test_paired_test_selected_when_flag_on(
            self, repeated_frame, write_csv, tmp_path):
        p = write_csv(repeated_frame)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Timepoint",
                                        paired=True,
                                        subject_col="Subject")
        res = _read_results(out)
        assert len(res) >= 1
        # Test name should indicate a paired / RM variant
        tests = " ".join(res["test"].dropna().astype(str).unique()).lower()
        assert ("paired" in tests or "rm" in tests
                  or "repeated-measures" in tests
                  or "friedman" in tests or "wilcoxon" in tests)

    def test_paired_detects_time_effect(
            self, repeated_frame, write_csv, tmp_path):
        p = write_csv(repeated_frame)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Timepoint",
                                        paired=True,
                                        subject_col="Subject")
        res = _read_results(out)
        # The fixture bakes a strong monotonic time effect
        # (Baseline → Week4 → Week12 is 20 % / step lower). Expect
        # highly significant.
        for _, r in res.iterrows():
            assert float(r["p_value"]) < 0.01


# ── NaN filter integration ──────────────────────────────────────

class TestNaNFilter:
    def test_all_nan_column_dropped_silently(
            self, synth_water_maze_report, write_csv, tmp_path):
        df = synth_water_maze_report.copy()
        df["dead_column"] = np.nan
        p = write_csv(df)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False)
        res = _read_results(out)
        # dead_column must NOT appear in the results
        assert "dead_column" not in set(res["variable"])
        # Real columns still analysed
        assert "training2_escape" in set(res["variable"])

    def test_constant_column_dropped(
            self, synth_water_maze_report, write_csv, tmp_path):
        df = synth_water_maze_report.copy()
        df["flat_column"] = 42.0
        p = write_csv(df)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False)
        res = _read_results(out)
        assert "flat_column" not in set(res["variable"])


# ── output schema contract ─────────────────────────────────────

class TestOutputSchema:
    def test_results_csv_carries_required_columns(
            self, synth_water_maze_report, write_csv, tmp_path):
        p = write_csv(synth_water_maze_report)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False)
        res = _read_results(out)
        # Contract with run.py's own build_summary: every row exposes
        # variable + p_value + effect_size at minimum.
        for col in ("variable", "p_value", "effect_size"):
            assert col in res.columns, f"missing {col}"


# ── post-hoc routing: Games-Howell / Dunnett ────────────────────

class TestPostHocRouting:
    @pytest.fixture
    def heteroscedastic_frame(self, rng):
        """Different means AND sharply different spreads (SD 1 / 3 / 6)
        — the mean shift keeps the omnibus significant, the spread
        shift makes it heteroscedastic, so Welch's ANOVA should fire
        (normal, not homoscedastic). That is the case Games-Howell
        covers."""
        n_per = 15
        rows = []
        for g, mean, sd in [("Control", 0.0, 1.0), ("Low", 15.0, 3.0),
                              ("High", 30.0, 6.0)]:
            for i in range(n_per):
                rows.append({
                    "Mouse ID": f"{g}{i:02d}",
                    "Group":    g,
                    "entrainment_amplitude":
                        rng.normal(mean, sd),
                })
        return pd.DataFrame(rows)

    def test_welch_omnibus_routes_to_games_howell(
            self, heteroscedastic_frame, write_csv, tmp_path):
        p = write_csv(heteroscedastic_frame)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False)
        res = _read_results(out)
        row = res[res["variable"] == "entrainment_amplitude"].iloc[0]
        if row["test"] == "Welch's ANOVA":
            ph = _read_posthoc(out)
            assert set(ph["posthoc_method"].unique()) == {"Games-Howell"}
            # Games-Howell's own p is used directly as p_adjusted —
            # no further correction stacked on top.
            assert (ph["p_value"] == ph["p_adjusted"]).all()

    @pytest.fixture
    def reference_group_frame(self, rng):
        n_per = 12
        rows = []
        for g, mean in [("Control", 100), ("Drug_low", 105),
                          ("Drug_high", 160)]:
            for i in range(n_per):
                rows.append({
                    "Mouse ID": f"{g}{i:02d}",
                    "Group":    g,
                    "entrainment_amplitude":
                        rng.normal(mean, 10),
                })
        return pd.DataFrame(rows)

    def test_reference_group_routes_to_dunnett(
            self, reference_group_frame, write_csv, tmp_path):
        p = write_csv(reference_group_frame)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False,
                                        reference_group="Control")
        ph = _read_posthoc(out)
        assert not ph.empty
        # Only the 2 non-control groups compared against Control —
        # never Drug_low vs Drug_high (that pair belongs to all-pairs
        # mode, not Dunnett).
        assert len(ph) == 2
        assert set(ph["posthoc_method"].unique()) == {"Dunnett"}
        assert set(ph["group_b"]) == {"Control"}
        assert set(ph["group_a"]) == {"Drug_low", "Drug_high"}

    def test_no_reference_group_keeps_all_pairs(
            self, reference_group_frame, write_csv, tmp_path):
        """Same data, no reference_group → falls back to the existing
        all-pairs dispatch (Tukey, since these groups are
        homoscedastic) — confirms the new parameter is opt-in, not a
        silent behaviour change for every existing caller."""
        p = write_csv(reference_group_frame)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False)
        ph = _read_posthoc(out)
        assert len(ph) == 3   # C(3, 2) — every pair, not just vs. control
        assert "Dunnett" not in set(ph["posthoc_method"])

    def test_unknown_reference_group_falls_back_gracefully(
            self, reference_group_frame, write_csv, tmp_path):
        """A stale reference (renamed/removed group) must not crash
        the run — it degrades to all-pairs, same as no reference."""
        p = write_csv(reference_group_frame)
        out = tmp_path / "out"; out.mkdir()
        process_hypothesis_contrast(str(p), str(out),
                                        compare_col="Group",
                                        paired=False,
                                        reference_group="Does_Not_Exist")
        ph = _read_posthoc(out)
        assert len(ph) == 3
        assert "Dunnett" not in set(ph["posthoc_method"])
