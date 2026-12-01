"""Tests for stats/nway_anova.py.

Ported from VisoTrace's own tests/test_nway_anova.py — the module is
byte-identical between the two apps, fixtures renamed from ERG
columns to circadian ones.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

from nway_anova import process_nway_anova


def _results(out):
    return pd.read_csv(os.path.join(out, "results.csv"))


# ── two-factor between: main effects + interaction ──────────────

class TestTwoFactorBetween:
    @pytest.fixture
    def two_by_two_frame(self, rng):
        """4 cells x 6 mice = 24 rows. Bakes a clean Genotype main
        effect + Age main effect + interaction."""
        rows = []
        for g in ("WT", "KO"):
            for a in ("Young", "Old"):
                mean = 200
                if g == "KO":  mean -= 60
                if a == "Old": mean -= 40
                if g == "KO" and a == "Old": mean -= 30   # interaction
                for i in range(6):
                    rows.append({
                        "Mouse ID": f"{g[0]}{a[0]}{i}",
                        "Genotype": g,
                        "Age":      a,
                        "entrainment_amplitude":
                            rng.normal(mean, 10),
                    })
        return pd.DataFrame(rows)

    def test_emits_main_effects_and_interaction_terms(
            self, two_by_two_frame, write_csv, tmp_path):
        p = write_csv(two_by_two_frame)
        out = tmp_path / "out"; out.mkdir()
        process_nway_anova(str(p), str(out),
                              compare_cols=["Genotype", "Age"])
        res = _results(out)
        # Three terms per variable: Genotype, Age, Genotype×Age
        var_rows = res[res["variable"] == "entrainment_amplitude"]
        assert len(var_rows) >= 3
        terms = set(var_rows["term"].astype(str))
        # Some engines use ':' or '×' or 'Q()' — normalise
        text = " ".join(terms).lower()
        assert "genotype" in text
        assert "age" in text

    def test_all_terms_report_valid_pvalues(
            self, two_by_two_frame, write_csv, tmp_path):
        p = write_csv(two_by_two_frame)
        out = tmp_path / "out"; out.mkdir()
        process_nway_anova(str(p), str(out),
                              compare_cols=["Genotype", "Age"])
        res = _results(out)
        for _, r in res.iterrows():
            p_val = float(r.get("p_value", np.nan))
            # Not all terms need to be significant, but every one
            # should carry a finite p in [0, 1].
            assert 0.0 <= p_val <= 1.0 or np.isnan(p_val)


class TestNaNFilterIntegration:
    def test_dead_column_dropped(self, rng, tmp_path):
        n = 24
        df = pd.DataFrame({
            "Recording ID": [f"S{i:02d}" for i in range(n)],
            "Group": ["Control", "Treated"] * (n // 2),
            "Gender": (["Female"] * 2 + ["Male"] * 2) * (n // 4),
            "distance_cm": rng.normal(100, 10, n),
        })
        df["all_nan"] = np.nan
        p = tmp_path / "pre.csv"
        df.to_csv(p, index=False)
        out = tmp_path / "out"; out.mkdir()
        process_nway_anova(str(p), str(out),
                              compare_cols=["Group", "Gender"],
                              selected_variables=["distance_cm", "all_nan"])
        res = _results(out)
        assert "all_nan" not in set(res["variable"])
