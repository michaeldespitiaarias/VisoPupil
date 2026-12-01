"""
Condition families: detection from the per-animal table's column names,
Trial as a factor, and the two models a family is tested with (the mixed
model with a random intercept per animal, and the complete-case
repeated-measures ANOVA).
"""
import numpy as np
import pandas as pd
import pytest

import condition_families as cf

METRIC = "constriction_ratio"
TREATMENTS = ("control", "drug")


def _table(rng, n=10, missing=(), effect=0.25, trial1_extra=0.20):
    """A per-animal table: two treatments under white light, three trials
    each. The drug lowers constriction, more on the first light (an
    interaction). *missing* names (animal index, treatment) cells left
    empty, as a missing recording leaves them."""
    rows = []
    for i in range(n):
        level = rng.normal(0.6, 0.05)
        row = {"Mouse_ID": f"M{i:02d}", "Group": "A" if i % 2 else "B"}
        for t in TREATMENTS:
            vals = []
            for k in (1, 2, 3):
                v = level + rng.normal(0, 0.02)
                if t == "drug":
                    v -= effect + (trial1_extra if k == 1 else 0.0)
                if (i, t) in missing:
                    v = np.nan
                row[f"{t}_white_trial{k}_{METRIC}"] = v
                vals.append(v)
            row[f"{t}_white_{METRIC}"] = (np.nan if (i, t) in missing
                                          else float(np.mean(vals)))
        rows.append(row)
    return pd.DataFrame(rows)


def _run(tmp_path, df, **kw):
    pre = tmp_path / "pre.csv"
    df.to_csv(pre, index=False)
    out = tmp_path / "out"
    out.mkdir()
    cf.process_condition_families(str(pre), str(out), subject_col="Mouse_ID",
                                  **kw)
    res = pd.read_csv(out / "results.csv")
    ph = (pd.read_csv(out / "posthoc.csv", keep_default_na=False)
          if (out / "posthoc.csv").exists() else pd.DataFrame())
    return res, ph


class TestDetection:
    def test_per_trial_columns_are_never_a_metric_of_their_own(self, rng):
        cols = list(_table(rng).columns)
        assert cf.metric_columns(cols) == [f"control_white_{METRIC}",
                                           f"drug_white_{METRIC}"]

    def test_without_trials_a_family_spans_the_conditions(self, rng):
        fams = cf.detect_condition_families(list(_table(rng).columns))
        assert fams[0]["levels"] == ["control_white", "drug_white"]
        assert cf.varying_factors(fams) == ["Treatment"]

    def test_with_trials_a_family_spans_conditions_and_trials(self, rng):
        fams = cf.detect_condition_families(list(_table(rng).columns),
                                            by_trial=True)
        assert len(fams[0]["levels"]) == 6
        assert fams[0]["trials"] == [1, 2, 3, 1, 2, 3]
        assert cf.varying_factors(fams) == ["Treatment", "Trial"]

    def test_the_hippus_amplitude_is_tested_like_every_metric(self):
        cols = ["control_white_hippus_amplitude_pct",
                "popper_white_hippus_amplitude_pct",
                "control_white_AUC_stim", "popper_white_AUC_stim"]
        assert cf.metric_columns(cols) == cols
        names = {f["name"] for f in cf.detect_condition_families(cols)}
        assert names == {"hippus_amplitude_pct", "AUC_stim"}

    def test_split_trial(self):
        assert cf.split_trial("drug_white_trial2") == ("drug_white", 2)
        assert cf.split_trial("drug_white") == ("drug_white", None)

    def test_complete_case_losses_count_incomplete_animals(self, rng):
        df = _table(rng, missing={(0, "drug"), (3, "control")})
        fams = cf.detect_condition_families(list(df.columns))
        assert cf.complete_case_losses(df, fams, "Mouse_ID") == {METRIC: 2}


class TestMixedModel:
    def test_the_drug_and_its_first_light_effect_are_found(self, tmp_path,
                                                           rng):
        res, ph = _run(tmp_path, _table(rng), by_trial=True)
        terms = res.set_index("term")["p_value"]
        assert terms["Treatment"] < 0.001
        assert terms["Treatment x Trial"] < 0.01
        first = ph[(ph["at"] == "Trial = 1") & (ph["factor"] == "Treatment")]
        third = ph[(ph["at"] == "Trial = 3") & (ph["factor"] == "Treatment")]
        assert first["estimate"].abs().iloc[0] == pytest.approx(0.45,
                                                                abs=0.05)
        assert third["estimate"].abs().iloc[0] == pytest.approx(0.25,
                                                                abs=0.05)

    def test_incomplete_animals_stay_in(self, tmp_path, rng):
        df = _table(rng, missing={(0, "drug"), (3, "control"), (5, "drug")})
        res, _ph = _run(tmp_path, df, by_trial=True)
        assert set(res["n_total"]) == {10}

    def test_rows_carry_a_test_an_effect_size_and_their_engine(
            self, tmp_path, rng):
        res, ph = _run(tmp_path, _table(rng))
        row = res.iloc[0]
        assert row["test"] == "F (mixed model)"
        assert 0 < row["effect_size"] < 1
        assert row["module"] == "repeated_mixed"
        assert {"p_value", "p_adjusted", "significant"} <= set(ph.columns)

    def test_holm_is_applied_within_each_family(self, tmp_path, rng):
        df = _table(rng)
        df["light_col_unused"] = 0
        _res, ph = _run(tmp_path, df, by_trial=True)
        fam = ph[(ph["factor"] == "Trial") & (ph["at"] == "")]
        p = fam["p_value"].astype(float).to_numpy()
        adj = fam["p_adjusted"].astype(float).to_numpy()
        assert (adj >= p - 1e-12).all()
        assert len(fam) == 3

    def test_a_between_factor_enters_with_its_interactions(self, tmp_path,
                                                           rng):
        res, _ph = _run(tmp_path, _table(rng), compare_cols=["Group"])
        assert {"Group", "Treatment", "Group x Treatment"} <= set(res["term"])


class TestRepeatedMeasuresAnova:
    def test_the_classical_route_drops_incomplete_animals(self, tmp_path,
                                                          rng):
        df = _table(rng, missing={(0, "drug"), (3, "control")})
        res, _ph = _run(tmp_path, df, model="anova")
        assert int(res["n_total"].max()) == 8

    def test_the_classical_route_finds_the_drug(self, tmp_path, rng):
        res, _ph = _run(tmp_path, _table(rng), model="anova")
        assert float(res["p_value"].min()) < 0.001
