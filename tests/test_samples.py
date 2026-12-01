"""
The bundled demo projects carry real output (samples/_fabricate_samples.py
bakes them through the GUI), and each was designed with known effects.
These tests read that output, so a change that stops the analysis from
finding a designed effect, or finds one that is not there, fails here.
"""
import os

import pandas as pd
import pytest

_OUT = os.path.join(os.path.dirname(__file__), "..", "samples", "output")


def _read(project, *parts, **kw):
    path = os.path.join(_OUT, project, *parts)
    if not os.path.isfile(path):
        pytest.skip(f"{path} not baked")
    return pd.read_csv(path, **kw)


def _terms(project):
    s = _read(project, "(2) Statistical analysis", "stats_summary.csv")
    return s[s["variable"] == "constriction_ratio"].set_index("term")


class TestLightColours:
    P = "Demo Light Colours"

    def test_lights_and_genotypes_differ(self):
        t = _terms(self.P)
        assert t.loc["Light", "p_value_fdr_bh"] < 0.001
        # Genotype varies between the 8 animals: its F test has 6
        # denominator degrees of freedom.
        assert t.loc["Genotype", "p_value_fdr_bh"] < 0.01

    def test_the_clahe_output_is_chosen_where_it_detects_more(self):
        e = _read(self.P, "(1) Pupil analysis", "(1) preprocessing",
                  "enhancement_choice.csv")
        row = e.set_index("video").loc["L06_photomotor_uv"]
        assert row["chosen"] == "clahe"
        assert row["delta_pts"] > 20

    def test_a_trial_without_detection_is_excluded_alone(self):
        pt = _read(self.P, "(1) Pupil analysis", "(2) response",
                   "per_trial_all.csv")
        excluded = pt[pt["excluded"].astype(bool)]
        assert list(zip(excluded["video"], excluded["trial"])) == [
            ("L03_photomotor_green", 2)]

    def test_the_stations_times_were_used(self):
        q = _read(self.P, "(1) Pupil analysis", "(1) preprocessing",
                  "pupil_qc.csv")
        uv = q["light"] == "uv"
        assert q.loc[~uv, "timing"].eq("detected 6").all()
        assert q.loc[uv, "timing"].eq("nominal 6").all()


class TestDrugCombination:
    P = "Demo Drug Combination"

    def test_the_drugs_and_their_first_light_effect_are_found(self):
        t = _terms(self.P)
        assert t.loc["Treatment", "p_value_fdr_bh"] < 0.001
        assert t.loc["Treatment x Trial", "p_value_fdr_bh"] < 0.001

    def test_popper_acts_mostly_on_the_first_light(self):
        ph = _read(self.P, "(2) Statistical analysis", "posthoc.csv",
                   keep_default_na=False)
        ph = ph[(ph["variable"] == "constriction_ratio")
                & (ph["factor"] == "Treatment")]

        def diff(trial):
            row = ph[(ph["at"] == f"Trial = {trial}")
                     & (ph["group_a"] == f"{trial} · control")
                     & (ph["group_b"] == f"{trial} · popper")]
            return float(row["estimate"].iloc[0])
        assert diff(1) == pytest.approx(0.36, abs=0.08)
        assert abs(diff(3)) < 0.12

    def test_animals_missing_a_recording_stay_in_the_model(self):
        s = _read(self.P, "(2) Statistical analysis", "stats_summary.csv")
        assert set(s["n_total"]) == {8}


class TestPilot:
    P = "Demo Pilot"

    def test_an_excluded_recording_is_listed_not_analysed(self):
        q = _read(self.P, "(1) Pupil analysis", "(1) preprocessing",
                  "pupil_qc.csv")
        row = q.set_index("video").loc["P04_popper_photomotor_white"]
        assert not bool(row["included"])
        assert row["reason"].startswith("protocol: ")
        pt = _read(self.P, "(1) Pupil analysis", "(2) response",
                   "per_trial_all.csv")
        assert "P04_popper_photomotor_white" not in set(pt["video"])

    def test_an_excluded_trial_keeps_its_row_with_the_reason(self):
        pt = _read(self.P, "(1) Pupil analysis", "(2) response",
                   "per_trial_all.csv")
        ex = pt[pt["excluded"].astype(bool)]
        assert list(zip(ex["video"], ex["trial"])) == [
            ("P02_control_photomotor_white", 2)]
        assert ex["exclusion_reason"].iloc[0].startswith("protocol: ")

    def test_a_post_window_past_the_recording_leaves_post_metrics_empty(
            self):
        pt = _read(self.P, "(1) Pupil analysis", "(2) response",
                   "per_trial_all.csv")
        t3 = pt[pt["trial"] == 3]
        assert t3["recovery_pct"].isna().all()
        assert t3["constriction_ratio"].notna().all()
