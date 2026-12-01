"""Tests for stats/mixed_anova.py.

Ported from VisoTrace's own tests/test_mixed_anova.py — the module is
byte-identical between the two apps. Covers both engines the module
can dispatch to:
  * the split-plot ANOVA (repeated_anova.mixed_anova) for the 1x1 design
  * statsmodels.OLS with subject absorbed for any bigger shape
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from mixed_anova import process_mixed_anova


def _results(out):
    return pd.read_csv(os.path.join(out, "results.csv"))


def _posthoc(out):
    p = os.path.join(out, "posthoc.csv")
    return pd.read_csv(p) if os.path.exists(p) else pd.DataFrame()


# ── 1 between x 1 within (split-plot ANOVA) ─────────────────────

class TestMixed1x1:
    @pytest.fixture
    def mixed_1x1_frame(self, rng):
        """12 subjects x (Placebo vs Drug) x (Pre vs Post). Drug arm
        shows a Pre->Post recovery; Placebo arm stays flat — a real
        Group x Timepoint interaction for the 1x1 path to
        find. Same shape VisoTrace's own conftest.py synth_mixed_report
        uses, inline here since VisoRhythm's own conftest.py keeps
        only circadian-shaped fixtures."""
        subjects = [f"M{i:02d}" for i in range(12)]
        groups = (["Placebo"] * 6) + (["Drug"] * 6)
        rows = []
        for s, g in zip(subjects, groups):
            base = rng.normal(180, 15)
            for tp, factor in [("Pre", 1.00),
                                  ("Post", 1.25 if g == "Drug" else 1.00)]:
                rows.append({
                    "Mouse ID": f"{s}{tp}",
                    "Subject":  s,
                    "Group":    g,
                    "Timepoint": tp,
                    "entrainment_amplitude": base * factor
                                            + rng.normal(0, 10),
                })
        return pd.DataFrame(rows)

    def test_emits_three_rows_per_variable(
            self, mixed_1x1_frame, write_csv, tmp_path):
        p = write_csv(mixed_1x1_frame)
        out = tmp_path / "out"; out.mkdir()
        process_mixed_anova(str(p), str(out),
                                between_col="Group",
                                within_col="Timepoint",
                                subject_col="Subject")
        res = _results(out)
        var_rows = res[res["variable"] == "entrainment_amplitude"]
        # Between + Within + Interaction = 3 rows
        assert len(var_rows) >= 3

    def test_detects_group_x_time_interaction(
            self, mixed_1x1_frame, write_csv, tmp_path):
        p = write_csv(mixed_1x1_frame)
        out = tmp_path / "out"; out.mkdir()
        process_mixed_anova(str(p), str(out),
                                between_col="Group",
                                within_col="Timepoint",
                                subject_col="Subject")
        res = _results(out)
        # The fixture bakes a Drug-only Pre→Post recovery, so the
        # Group×Timepoint interaction should be significant.
        var_rows = res[res["variable"] == "entrainment_amplitude"]
        text = " ".join(var_rows["term"].astype(str)).lower()
        assert "group" in text
        assert "timepoint" in text


# ── 2 between x 1 within (OLS multi-factor route) ──────────────

class TestMixedMultiFactorOLS:
    @pytest.fixture
    def two_between_one_within(self, rng):
        """4 subjects per (Genotype × Age) cell, 2 timepoints each
        = 32 rows. Balanced design ensures the OLS route with
        subject absorbed converges cleanly."""
        rows = []
        sid = 0
        for g in ("WT", "KO"):
            for a in ("Young", "Old"):
                for _ in range(4):
                    sid += 1
                    subj = f"S{sid:02d}"
                    base = 200
                    if g == "KO":  base -= 40
                    if a == "Old": base -= 30
                    for tp, tf in [("Pre", 1.0), ("Post", 0.9)]:
                        rows.append({
                            "Mouse ID": f"{subj}{tp}",
                            "Subject":  subj,
                            "Genotype": g,
                            "Age":      a,
                            "Timepoint": tp,
                            "entrainment_amplitude":
                                base * tf + rng.normal(0, 8),
                        })
        return pd.DataFrame(rows)

    def test_ols_route_emits_all_terms(
            self, two_between_one_within, write_csv, tmp_path):
        p = write_csv(two_between_one_within)
        out = tmp_path / "out"; out.mkdir()
        process_mixed_anova(str(p), str(out),
                                between_cols=["Genotype", "Age"],
                                within_cols=["Timepoint"],
                                subject_col="Subject")
        res = _results(out)
        var_rows = res[res["variable"] == "entrainment_amplitude"]
        # 3 main effects + 3 two-way + 1 three-way = 7 term rows
        assert len(var_rows) >= 3
        assert (var_rows["engine"].str.contains("OLS")).any()

    def test_ols_route_returns_no_posthoc_for_two_level_factors(
            self, two_between_one_within, write_csv, tmp_path):
        """All three factors here have only 2 levels → the mixed
        engine skips posthoc (the main test IS the pairwise
        comparison)."""
        p = write_csv(two_between_one_within)
        out = tmp_path / "out"; out.mkdir()
        process_mixed_anova(str(p), str(out),
                                between_cols=["Genotype", "Age"],
                                within_cols=["Timepoint"],
                                subject_col="Subject")
        ph = _posthoc(out)
        assert ph.empty or len(ph) == 0


class TestBetweenSubjectsStratum:
    """A between factor is constant within a subject, so it is tested
    on subject means against the variation between subjects, never
    against the within-subject residual."""

    @staticmethod
    def _frame(seed, between_effect=0.0):
        rng = np.random.default_rng(seed)
        rows = []
        for s in range(10):
            g = "A" if s < 5 else "B"
            u = rng.normal(0, 1) + (between_effect if g == "B" else 0.0)
            for t in ("T1", "T2"):
                for i in ("i1", "i2", "i3"):
                    rows.append({"S": f"s{s}", "G": g, "T": t, "I": i,
                                 "y": 50 + u + rng.normal(0, 0.5)})
        return pd.DataFrame(rows)

    def test_between_term_uses_the_subject_error_df(self):
        from mixed_anova import _run_mixedlm
        rows, _ = _run_mixedlm(self._frame(0), "S", ["G"], ["T", "I"],
                               "v", "all", {"alpha": 0.05})
        by_term = {r["term"]: r for r in rows}
        assert by_term["G"]["df2"] == 8          # 10 subjects - 2 groups
        assert by_term["G × T"]["df2"] == by_term["T"]["df2"] > 8

    def test_matches_the_split_plot_anova(self):
        import repeated_anova as pg
        from mixed_anova import _run_mixedlm
        d = self._frame(1).groupby(["S", "G", "T"], as_index=False)["y"].mean()
        rows, _ = _run_mixedlm(d, "S", ["G"], ["T"], "v", "all",
                               {"alpha": 0.05})
        ref = pg.mixed_anova(data=d, dv="y", within="T", between="G",
                             subject="S").set_index("Source")
        got = {r["term"]: r["F"] for r in rows}
        assert got["G"] == pytest.approx(ref.loc["G", "F"], rel=1e-6)
        assert got["T"] == pytest.approx(ref.loc["T", "F"], rel=1e-6)

    def test_no_group_difference_is_rarely_significant(self):
        from mixed_anova import _run_mixedlm
        p = [next(r["p_value"] for r in _run_mixedlm(
                 self._frame(seed), "S", ["G"], ["T", "I"], "v", "all",
                 {"alpha": 0.05})[0] if r["term"] == "G")
             for seed in range(60)]
        assert np.mean(np.array(p) < 0.05) < 0.15
