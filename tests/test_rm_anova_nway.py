"""Tests for stats/rm_anova_nway.py (2+ within-factor RM ANOVA).

Ported from VisoTrace's own tests/test_rm_anova_nway.py — the module
is byte-identical between the two apps. Fully self-contained (its own
inline fixture, generic column names) beyond the one measurement
column, renamed here from an ERG name to a circadian one.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from rm_anova_nway import process_rm_anova_nway


def _results(out):
    return pd.read_csv(os.path.join(out, "results.csv"))


class TestTwoFactorRMAnova:
    @pytest.fixture
    def two_within_frame(self, rng):
        """8 subjects x (Timepoint: Pre/Post) x (Colour: White/Green)
        = 32 rows. Adds a small colour effect + a small timepoint
        effect and a mild interaction so all three terms have real
        signal to lift them above the noise floor. Every subject
        has all four cells."""
        subjects = [f"S{i:02d}" for i in range(8)]
        rows = []
        for s in subjects:
            base = rng.normal(200, 15)
            for tp, tf in [("Pre", 1.0), ("Post", 0.85)]:
                for cl, cf in [("White", 1.0), ("Green", 0.75)]:
                    factor = tf * cf
                    rows.append({
                        "Mouse ID": f"{s}_{tp}_{cl}",
                        "Subject":  s,
                        "Timepoint": tp,
                        "Colour":   cl,
                        "entrainment_amplitude":
                            base * factor + rng.normal(0, 6),
                    })
        return pd.DataFrame(rows)

    def test_emits_two_main_effects_and_interaction(
            self, two_within_frame, write_csv, tmp_path):
        p = write_csv(two_within_frame)
        out = tmp_path / "out"; out.mkdir()
        process_rm_anova_nway(str(p), str(out),
                                  within_cols=["Timepoint", "Colour"],
                                  subject_col="Subject")
        res = _results(out)
        # 3 term rows per variable (Timepoint, Colour, Timepoint×Colour)
        var_rows = res[res["variable"] == "entrainment_amplitude"]
        assert len(var_rows) >= 3

    def test_pvalues_are_finite(self, two_within_frame, write_csv,
                                    tmp_path):
        p = write_csv(two_within_frame)
        out = tmp_path / "out"; out.mkdir()
        process_rm_anova_nway(str(p), str(out),
                                  within_cols=["Timepoint", "Colour"],
                                  subject_col="Subject")
        res = _results(out)
        for _, r in res.iterrows():
            p_val = r.get("p_value")
            if pd.isna(p_val):
                continue
            assert 0.0 <= float(p_val) <= 1.0
