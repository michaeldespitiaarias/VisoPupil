"""Nested designs (stats/mixed_effects.py and
repeated_mixed.nested_model_rows): F tests with denominator degrees of
freedom by containment, pairwise comparisons, discrete outcomes and the
rule that only a converged fit is reported. Identical in every app."""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("statsmodels")

from mixed_effects import process_mixed_effects
from repeated_mixed import nested_model_rows


def _litters(rng, n_litters=8, pups=4, genotype_by="litter", effect=40.0,
             levels=("WT", "KO")):
    """One row per pup: a litter offset plus a Genotype effect, Genotype
    constant within each litter (*genotype_by* = "litter") or alternating
    within it ("pup")."""
    rows = []
    for li in range(n_litters):
        offset = rng.normal(0, 10)
        for p in range(pups):
            g = (levels[li % len(levels)] if genotype_by == "litter"
                 else levels[p % len(levels)])
            rows.append({"Recording ID": f"L{li}P{p}", "Litter": f"L{li}",
                         "Genotype": g,
                         "Volume": 200 + offset
                         - effect * levels.index(g) + rng.normal(0, 8)})
    return pd.DataFrame(rows)


def _run(df, tmp_path, fixed=("Genotype",), var="Volume"):
    src = tmp_path / "pre.csv"
    df.to_csv(src, index=False)
    out = tmp_path / "out"
    process_mixed_effects(str(src), str(out), list(fixed), "Litter",
                          selected_variables=[var])
    res = (pd.read_csv(out / "results.csv")
           if (out / "results.csv").exists() else pd.DataFrame())
    ph = (pd.read_csv(out / "posthoc.csv")
          if (out / "posthoc.csv").exists() else pd.DataFrame())
    return res, ph


class TestContainment:
    def test_litter_level_factor_is_tested_between_litters(self, rng,
                                                           tmp_path):
        res, _ = _run(_litters(rng), tmp_path)
        row = res[res["term"] == "Genotype"].iloc[0]
        assert row["test"] == "F (mixed model)"
        # 8 litters - 1 - one Genotype parameter.
        assert row["df2"] == 6
        assert row["p_value"] < 0.05
        assert 0 < row["effect_size"] < 1
        assert row["effect_name"] == "partial η²"
        assert row["module"] == "mixed_effects"
        assert "nested" in row["mode"] and row["random_col"] == "Litter"

    def test_factor_varying_within_litters_is_tested_on_the_residual(
            self, rng, tmp_path):
        df = _litters(rng, genotype_by="pup")
        res, _ = _run(df, tmp_path)
        row = res[res["term"] == "Genotype"].iloc[0]
        # 32 pups - 8 litters - one Genotype parameter.
        assert row["df2"] == len(df) - 8 - 1
        assert row["p_value"] < 0.001


class TestPairwise:
    def test_three_levels_give_three_holm_comparisons_with_d(self, rng,
                                                             tmp_path):
        df = _litters(rng, n_litters=9, levels=("A", "B", "C"))
        _, ph = _run(df, tmp_path)
        overall = ph[ph["at"].isna()] if "at" in ph else ph
        assert len(overall) == 3
        pairs = {frozenset((a, b)) for a, b in
                 zip(overall["group_a"], overall["group_b"])}
        assert pairs == {frozenset({"A", "B"}), frozenset({"A", "C"}),
                         frozenset({"B", "C"})}
        assert "std_error" not in ph.columns
        assert np.allclose(overall["effect_size"],
                           overall["estimate"] / overall["sd"])
        assert ((overall["ci_low"] <= overall["effect_size"])
                & (overall["effect_size"] <= overall["ci_high"])).all()


class TestNestedFamily:
    def test_subject_level_factor_is_tested_between_subjects(self, rng):
        """Animals in litters, each measured at three levels of an axis;
        Genotype varies within litters and is constant per animal."""
        rows = []
        for li in range(6):
            for a in range(4):
                g = "WT" if a % 2 == 0 else "KO"
                animal = rng.normal(0, 5)
                for lvl, step in (("low", 0), ("mid", 10), ("high", 20)):
                    rows.append({"Litter": f"L{li}", "Mouse": f"L{li}M{a}",
                                 "Genotype": g, "Axis": lvl,
                                 "value": 100 + animal + step
                                 - (15 if g == "KO" else 0)
                                 + rng.normal(0, 3)})
        long = pd.DataFrame(rows)
        res, _ = nested_model_rows(long, "amp", ["Genotype"], "Litter",
                                   subject_col="Mouse", within=["Axis"])
        df2 = {r["term"]: r["df2"] for r in res}
        # 24 animals - 6 litters - one Genotype parameter.
        assert df2["Genotype"] == 24 - 6 - 1
        # 72 values - 24 animals - (2 Axis + 2 interaction parameters).
        assert df2["Axis"] == 72 - 24 - 4
        assert all(r["p_value"] < 0.05 for r in res
                   if r["term"] in ("Genotype", "Axis"))


class TestDiscreteAndFailures:
    def test_binary_outcome_goes_to_a_gee_clustered_by_litter(self, rng,
                                                              tmp_path):
        df = _litters(rng)
        df["Escape"] = (rng.random(len(df))
                        < np.where(df["Genotype"] == "WT", 0.8, 0.3)
                        ).astype(int)
        res, _ = _run(df, tmp_path, var="Escape")
        assert res["test"].str.contains("logistic GEE").all()
        assert (res["df2"] == 8 - 1).all()

    def test_too_few_units_is_reported_not_fitted(self, rng, tmp_path,
                                                  capsys):
        res, _ = _run(_litters(rng, n_litters=2), tmp_path)
        assert res.empty
        assert "Volume [all] failed" in capsys.readouterr().out

    def test_without_a_converged_fit_the_complete_case_test_is_used(
            self, rng, tmp_path, monkeypatch):
        """No optimiser converges: the measurement is tested on the
        litter means with the independent-groups test, and says so."""
        from statsmodels.regression.mixed_linear_model import MixedLM
        real_fit = MixedLM.fit

        def never_converges(self, *args, **kwargs):
            result = real_fit(self, *args, **kwargs)
            result.converged = False
            return result
        monkeypatch.setattr(MixedLM, "fit", never_converges)
        res, _ = _run(_litters(rng), tmp_path)
        assert not res.empty
        assert res["caution"].str.startswith(
            "fallback to the complete-case independent-groups test").all()
        assert res["p_value"].notna().all()

    def test_an_optimiser_that_stops_early_is_replaced(self, rng, tmp_path,
                                                       monkeypatch):
        from statsmodels.regression.mixed_linear_model import MixedLM
        real_fit = MixedLM.fit

        def lbfgs_stops_early(self, *args, **kwargs):
            result = real_fit(self, *args, **kwargs)
            if kwargs.get("method") == "lbfgs":
                result.converged = False
            return result
        monkeypatch.setattr(MixedLM, "fit", lbfgs_stops_early)
        res, _ = _run(_litters(rng), tmp_path)
        assert not res.empty
        assert res["p_value"].notna().all()
