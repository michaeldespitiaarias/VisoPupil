"""
The pupil engines, one rule at a time: recording names, the protocol and
the stimulus times, cleaning, the per-trial metrics, exclusions, outliers,
the per-animal table and the group curves.

Recordings are synthetic MEYE frames with a known response
(samples/_synthetic_meye.py), so every metric has a true value to check.
"""
import os
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "samples"))

import group_curves  # noqa: E402
import plr_metrics  # noqa: E402
import pupil_preprocessing as pp  # noqa: E402
import stim_timing  # noqa: E402
import video_name  # noqa: E402
from _synthetic_meye import make_recording  # noqa: E402

THESIS = stim_timing.PRESETS["thesis-plr"]
PILOT = stim_timing.PRESETS["pilot-plr"]
STIMS = [tuple(t) for t in THESIS["trials"]]


# ── Recording names ──────────────────────────────────────────────────────────
class TestRecordingNames:
    def test_treatment_and_light_are_read(self):
        info = video_name.parse_recording_name(
            "M01_drugA_photomotor_green.csv")
        assert (info["mouse_id"], info["treatment"], info["light"]) == \
            ("M01", "drugA", "green")

    def test_no_treatment_is_allowed(self):
        info = video_name.parse_recording_name("M01_photomotor_uv.csv")
        assert info["treatment"] == ""
        assert info["light"] == "uv"

    def test_a_misspelt_anchor_is_accepted_and_the_name_kept(self):
        info = video_name.parse_recording_name(
            "26A058_sildenafil_photmotor_white.csv")
        assert info["anchor_corrected"]
        # The recording keeps its own spelling: stimulus_timing.csv lists
        # it under that name.
        assert info["video"] == "26A058_sildenafil_photmotor_white"

    @pytest.mark.parametrize("name", ["M01_white.csv",
                                      "M01_photomotor.csv",
                                      "M01_photomotor_purpleish.csv"])
    def test_a_name_off_the_convention_is_refused_with_a_reason(self, name):
        with pytest.raises(ValueError):
            video_name.parse_recording_name(name)

    def test_conditions_order_control_first_and_lights_by_wavelength(self):
        labels = ["drug_white", "control_uv", "control_white", "drug_uv"]
        assert video_name.order_conditions(labels) == [
            "control_uv", "drug_uv", "control_white", "drug_white"]


# ── Protocol and stimulus times ──────────────────────────────────────────────
def _table(rows):
    return pd.DataFrame(rows, columns=["video", "trial", "onset", "offset",
                                       "onset_source", "offset_source"])


class TestProtocol:
    def test_the_presets_are_valid(self):
        for proto in stim_timing.PRESETS.values():
            assert not stim_timing.protocol_problem(proto)

    def test_a_protocol_must_leave_a_baseline_minute(self):
        assert stim_timing.protocol_problem({"trials": [[30.0, 90.0]]})

    def test_onsets_must_increase(self):
        assert stim_timing.protocol_problem(
            {"trials": [[300.0, 360.0], [350.0, 400.0]]})

    def test_a_folder_without_protocol_json_is_thesis_plr(self, tmp_path):
        proto, excl, note = stim_timing.load_protocol(str(tmp_path))
        assert proto["trials"] == THESIS["trials"]
        assert excl == [] and "1.0.0" in note

    def test_protocol_json_and_its_exclusions_are_read(self, tmp_path):
        (tmp_path / "protocol.json").write_text(
            '{"schema": "visopupil-protocol/1", "protocol": {"name": "p", '
            '"trials": [[300, 360], [600, 660]], "min_duration_s": 700}, '
            '"exclusions": [{"video": "V", "trial": null, "reason": "a"}, '
            '{"video": "W", "trial": 2, "reason": "b"}]}')
        proto, excl, note = stim_timing.load_protocol(str(tmp_path))
        assert proto["trials"] == [[300.0, 360.0], [600.0, 660.0]]
        assert excl == [{"video": "V", "trial": None, "reason": "a"},
                        {"video": "W", "trial": 2, "reason": "b"}]
        assert note == ""

    def test_the_stations_times_replace_the_nominal_ones(self):
        t = _table([("V", k, on + 2, off + 2, "detected", "paired")
                    for k, (on, off) in enumerate(STIMS, start=1)])
        timing = stim_timing.recording_timing(t, "V", THESIS)
        assert timing[0]["onset"] == 302.0
        assert timing[0]["offset_source"] == "paired"
        assert timing[0]["nominal_onset"] == 300.0

    def test_an_incomplete_listing_falls_back_to_nominal(self):
        t = _table([("V", 1, 302.0, 362.0, "detected", "detected")])
        timing = stim_timing.recording_timing(t, "V", THESIS)
        assert [r["onset_source"] for r in timing] == ["nominal"] * 3

    def test_nominal_only_ignores_the_station(self):
        t = _table([("V", k, on + 2, off + 2, "detected", "detected")
                    for k, (on, off) in enumerate(STIMS, start=1)])
        timing = stim_timing.recording_timing(t, "V", THESIS,
                                              use_detected=False)
        assert timing[0]["onset"] == 300.0

    def test_alignment_pins_every_edge_to_its_nominal_time(self):
        t = _table([("V", k, on + 2, off + 2, "detected", "detected")
                    for k, (on, off) in enumerate(STIMS, start=1)])
        timing = stim_timing.recording_timing(t, "V", THESIS)
        out = stim_timing.align_time([302.0, 332.0, 362.0, 800.0], timing)
        assert np.allclose(out, [300.0, 330.0, 360.0, 798.0])

    def test_an_excluded_trial_gives_no_knots(self):
        t = _table([("V", 1, 302.0, 362.0, "detected", "detected"),
                    ("V", 2, 490.0, 550.0, "detected", "detected"),
                    ("V", 3, 662.0, 722.0, "detected", "detected")])
        timing = stim_timing.recording_timing(t, "V", THESIS)
        with_t2 = stim_timing.align_time([490.0], timing)
        without = stim_timing.align_time([490.0], timing, skip_trials=(2,))
        assert with_t2[0] == pytest.approx(480.0)
        assert without[0] != pytest.approx(480.0)

    @pytest.mark.parametrize("proto, adaptation, stimulus, last", [
        (THESIS, (0.0, 300.0), (240.0, 780.0), 780.0),
        (PILOT, (0.0, 300.0), (240.0, 900.0), 900.0),
        ({"trials": [[200.0, 230.0], [400.0, 430.0]]}, (0.0, 200.0),
         (140.0, 490.0), 490.0)])
    def test_windows_and_grid_come_from_the_protocol(self, proto, adaptation,
                                                     stimulus, last):
        w = stim_timing.windows(proto)
        assert w["adaptation"] == adaptation
        assert w["stimulus"] == stimulus
        assert group_curves.time_grid(proto)[-1] == last


# ── Cleaning ─────────────────────────────────────────────────────────────────
def _clean(settings=None, **kw):
    raw = make_recording(duration=780, fps=30.0, seed=3, **kw)
    return pp.preprocess_recording(raw, 30.0, 300.0, settings)


class TestCleaning:
    def test_a_clean_recording_is_almost_fully_detected(self):
        _frames, qc = _clean(blinks_per_min=0)
        assert qc["coverage_pct"] > 95

    def test_a_dropout_is_interpolated_and_flagged(self):
        frames, qc = _clean(dropouts=((100.0, 140.0),))
        gap = (frames["time_s"] >= 105) & (frames["time_s"] < 135)
        assert (frames.loc[gap, pp.FLAG] == 1).all()
        assert frames.loc[gap, pp.AREA].notna().all()
        assert qc["coverage_pct"] < 96

    def test_coverage_never_counts_an_interpolated_frame(self):
        frames, qc = _clean(dropouts=((100.0, 160.0),))
        assert qc["coverage_pct"] == pytest.approx(
            100.0 * (frames[pp.FLAG] == 0).mean(), abs=0.01)

    def test_the_station_filters_give_the_flagged_share(self):
        raw = make_recording(duration=780, fps=30.0, seed=10,
                             dropouts=((100.0, 130.0),))
        cov = pp.coverage_filters(raw, 30.0, 300.0)[3]
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        assert cov == pytest.approx(100 * (frames[pp.FLAG] == 0).mean(),
                                    abs=0.01)

    def test_the_baseline_rule_moves_the_area_floor(self):
        raw = make_recording(duration=780, fps=30.0, seed=11,
                             blinks_per_min=0)
        # Frames 240-300 s hold a large pupil, the minute before a late
        # first onset a normal one: the floor follows the chosen minute.
        t = raw["frame"] / 30.0
        raw.loc[(t >= 240) & (t < 300), "pupil.area_px2"] *= 20
        fixed = pp.coverage_filters(raw, 30.0, 360.0,
                                    {"baseline_rule": "fixed"})[3]
        onset = pp.coverage_filters(raw, 30.0, 360.0,
                                    {"baseline_rule": "onset"})[3]
        assert fixed < onset

    def test_large_area_removal_is_off_unless_asked_for(self):
        raw = make_recording(duration=780, fps=30.0, seed=4,
                             blinks_per_min=0)
        # A sustained dilation after the first light, far above the dark.
        t = raw["frame"] / 30.0
        late = (t > 380) & (t < 470)
        raw.loc[late, "pupil.major_px"] *= 1.8
        raw.loc[late, "pupil.minor_px"] *= 1.8
        raw.loc[late, "pupil.area_px2"] *= 3.24
        off, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        on, _ = pp.preprocess_recording(raw, 30.0, 300.0,
                                        {"d0_enabled": True})
        window = (off["time_s"] > 390) & (off["time_s"] < 460)
        assert (off.loc[window, pp.FLAG] == 0).mean() > 0.95
        # When it runs, the frames it removes count as undetected.
        assert (on.loc[window, pp.FLAG] == 1).mean() > 0.95

    def test_the_larger_axis_is_the_major_axis(self):
        # The station stores the two ellipse axes unsorted (cv2.fitEllipse),
        # so its "major" column is often the smaller one.
        raw = make_recording(duration=120, fps=30.0, seed=21, blinks_per_min=0)
        raw[["pupil.major_px", "pupil.minor_px"]] = raw[["pupil.minor_px", "pupil.major_px"]].values
        raw["pupil.angle_deg"] = 10.0
        frames, qc = pp.preprocess_recording(raw, 30.0, 60.0)
        ok = frames[["pupil.major_px", "pupil.minor_px"]].dropna()
        assert (ok["pupil.major_px"] >= ok["pupil.minor_px"]).all()
        assert qc["axes_swapped_pct"] > 95
        assert frames["pupil.angle_deg"].median() == pytest.approx(100.0, abs=1e-6)

    def test_the_spike_filter_reads_the_larger_axis(self, monkeypatch):
        """Sorted before the coverage filters: their Hampel stage removes spikes of the diameter that is
        measured. Off, the filters see the columns as the station wrote them (the station's own result)."""
        raw = make_recording(duration=120, fps=30.0, seed=22, blinks_per_min=0)
        raw[["pupil.major_px", "pupil.minor_px"]] = raw[["pupil.minor_px", "pupil.major_px"]].values   # as the station stores them
        seen, real = [], pp.coverage_filters
        def spy(r, *a, **k):
            seen.append(r[["pupil.major_px", "pupil.minor_px"]].copy()); return real(r, *a, **k)
        monkeypatch.setattr(pp, "coverage_filters", spy)
        a, qa = pp.preprocess_recording(raw, 30.0, 60.0)
        b, qb = pp.preprocess_recording(raw, 30.0, 60.0, {"sort_axes": False})
        assert (seen[0]["pupil.major_px"] >= seen[0]["pupil.minor_px"]).all()
        assert seen[1].equals(raw[["pupil.major_px", "pupil.minor_px"]])
        assert qb["coverage_filters_pct"] == real(raw, 30.0, 60.0)[3]
        # Off, the columns are kept as the station wrote them.
        assert qb["axes_swapped_pct"] == 0.0
        whole = make_recording(duration=120, fps=30.0, seed=23, blinks_per_min=0)
        whole[["pupil.major_px", "pupil.minor_px"]] = whole[["pupil.minor_px", "pupil.major_px"]].values
        kept, _ = pp.preprocess_recording(whole, 30.0, 60.0, {"sort_axes": False})
        assert (kept["pupil.major_px"] < kept["pupil.minor_px"]).mean() > 0.95

    def test_time_comes_from_the_frame_and_the_manifest_fps(self):
        raw = make_recording(duration=60, fps=25.33, seed=12)
        frames, _ = pp.preprocess_recording(raw, 25.33, 30.0)
        assert frames["time_s"].iloc[100] == pytest.approx(100 / 25.33)


# ── Per-trial metrics ────────────────────────────────────────────────────────
class TestTrialMetrics:
    @pytest.mark.parametrize("depth", [0.3, 0.6])
    def test_the_constriction_ratio_is_recovered(self, depth):
        raw = make_recording(duration=780, fps=30.0, seed=6, noise=0.004,
                             blinks_per_min=0, constriction=depth,
                             tau_on=2.0, tau_off=20.0)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        m = plr_metrics.trial_metrics(frames, 1, 300.0, 360.0, 30.0)
        assert not m["excluded"]
        assert m["constriction_ratio"] == pytest.approx(depth, abs=0.05)
        assert m["response_flag"] == "ok"
        assert 0 < m["t50_s"] < m["t90_s"] < 60

    @pytest.mark.parametrize("depth", [0.3, 0.6])
    def test_on_the_diameter_the_ratio_is_that_of_the_axis(self, depth):
        raw = make_recording(duration=780, fps=30.0, seed=6, noise=0.004,
                             blinks_per_min=0, constriction=depth,
                             tau_on=2.0, tau_off=20.0)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        m = plr_metrics.trial_metrics(frames, 1, 300.0, 360.0, 30.0,
                                      {"reflex_signal": "diameter"})
        # The synthetic pupil keeps its shape: the axis scales as √area.
        assert m["constriction_ratio"] == pytest.approx(1 - (1 - depth) ** .5, abs=0.04)
        assert 0 < m["t50_s"] < m["t90_s"] < 60

    def test_the_threshold_is_converted_for_the_diameter(self):
        assert plr_metrics.response_threshold({"response_threshold": .10}) == .10
        thr = plr_metrics.response_threshold({"response_threshold": .10, "reflex_signal": "diameter"})
        assert thr == pytest.approx(1 - .9 ** .5)
        # A 7 % area constriction (3.6 % in diameter) is below both.
        raw = make_recording(duration=780, fps=30.0, seed=8, noise=0.002,
                             blinks_per_min=0, constriction=0.07)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        a = plr_metrics.trial_metrics(frames, 1, 300.0, 360.0, 30.0)
        d = plr_metrics.trial_metrics(frames, 1, 300.0, 360.0, 30.0, {"reflex_signal": "diameter"})
        assert a["response_flag"] == d["response_flag"] == "below_threshold"

    def test_the_window_means_of_a_stable_pupil(self):
        # No light response at all: the last 10 s before the light and the
        # whole stimulus both sit at the baseline.
        raw = make_recording(duration=780, fps=30.0, seed=16, noise=0.002,
                             hippus=0.0, blinks_per_min=0, constriction=0.0)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        m = plr_metrics.trial_metrics(frames, 1, 300.0, 360.0, 30.0)
        assert m["prelight_change_pct"] == pytest.approx(100, abs=3)
        assert m["stimulus_mean_pct"] == pytest.approx(100, abs=5)

    def test_the_whole_stimulus_mean_follows_the_constriction(self):
        raw = make_recording(duration=780, fps=30.0, seed=6, noise=0.003,
                             blinks_per_min=0, constriction=0.5,
                             tau_on=1.0, tau_off=5.0)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        m = plr_metrics.trial_metrics(frames, 1, 300.0, 360.0, 30.0)
        # Half of the window is a ~50 % constriction, half a fast recovery.
        assert 60 < m["stimulus_mean_pct"] < 95
        assert "prelight_change_pct" in plr_metrics.TRIAL_METRICS
        assert "stimulus_mean_pct" in plr_metrics.TRIAL_METRICS

    def test_a_fragmented_pupil_at_light_onset_is_flagged(self):
        # The segmentation of the station's low-resolution videos cut the
        # dilated pupil to a fragment for ~1.6 s after the light came on.
        raw = make_recording(duration=780, fps=30.0, seed=6, noise=0.003,
                             blinks_per_min=0, constriction=0.3)
        t = raw["frame"] / 30.0
        frag = (t >= 300.1) & (t < 301.7)
        # Large enough to pass the station's smallest plausible area (10 %).
        raw.loc[frag, ["pupil.major_px", "pupil.minor_px"]] *= 0.45
        raw.loc[frag, "pupil.area_px2"] *= 0.45 ** 2
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        m = plr_metrics.trial_metrics(frames, 1, 300.0, 360.0, 30.0)
        assert m["segmentation_flag"] == "abrupt_drop"
        clean, _ = pp.preprocess_recording(make_recording(duration=780, fps=30.0, seed=6, noise=0.003,
                                                          blinks_per_min=0, constriction=0.3), 30.0, 300.0)
        assert plr_metrics.trial_metrics(clean, 1, 300.0, 360.0, 30.0)["segmentation_flag"] == ""

    def test_a_half_constriction_in_under_200_ms_is_flagged(self):
        frames, _ = pp.preprocess_recording(make_recording(duration=400, fps=30.0, seed=3, blinks_per_min=0), 30.0, 300.0)
        cfg = plr_metrics.DEFAULTS
        assert plr_metrics.segmentation_flag(frames, 300.0, 0.1, cfg) == "fast_t50"
        assert plr_metrics.segmentation_flag(frames, 300.0, 1.5, cfg) == ""

    def test_the_two_segmentations_agree_or_not(self):
        a = make_recording(duration=60, fps=30.0, seed=31, blinks_per_min=0)
        assert pp.versions_agreement(a, a.copy()) == 100.0
        b = a.copy(); b[["pupil.major_px", "pupil.minor_px"]] *= 0.5
        assert pp.versions_agreement(a, b) == 0.0
        # Unsorted axes in one version do not count as a disagreement.
        c = a.copy(); c[["pupil.major_px", "pupil.minor_px"]] = c[["pupil.minor_px", "pupil.major_px"]].values
        assert pp.versions_agreement(a, c) == 100.0

    def test_the_two_segmentations_are_matched_by_frame_number(self):
        a = make_recording(duration=60, fps=30.0, seed=31, blinks_per_min=0)
        # One version misses its first frame: by position every later frame would be compared
        # with its neighbour; by frame number they still agree.
        b = a.iloc[1:].copy()
        assert pp.versions_agreement(a, b) == 100.0
        b.loc[b.index[:100], ["pupil.major_px", "pupil.minor_px"]] *= 0.5
        assert pp.versions_agreement(a, b) == round(100 * (len(b) - 100) / len(b), 2)

    def test_a_trial_without_detection_is_excluded(self):
        raw = make_recording(duration=780, fps=30.0, seed=7,
                             dropouts=((230.0, 370.0),))
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        m = plr_metrics.trial_metrics(frames, 1, 300.0, 360.0, 30.0)
        assert m["excluded"]
        assert m["exclusion_reason"] == "pre-window coverage"
        assert "constriction_ratio" not in m

    def test_no_timing_below_the_smallest_response(self):
        raw = make_recording(duration=780, fps=30.0, seed=8, noise=0.003,
                             blinks_per_min=0, constriction=0.04)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        m = plr_metrics.trial_metrics(frames, 1, 300.0, 360.0, 30.0)
        assert m["response_flag"] == "below_threshold"
        assert np.isnan(m["t50_s"]) and np.isnan(m["constriction_velocity"])

    def test_a_dilation_during_the_light_is_flagged_negative(self):
        raw = make_recording(duration=780, fps=30.0, seed=13, noise=0.003,
                             blinks_per_min=0, constriction=-0.2)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        m = plr_metrics.trial_metrics(frames, 1, 300.0, 360.0, 30.0)
        assert m["response_flag"] == "negative"

    def test_a_post_window_cut_short_counts_as_missing(self):
        # The pilot protocol's last post window (840-900 s) runs past a
        # recording that ends at 845 s.
        raw = make_recording(duration=845, fps=25.0, seed=14,
                             stims=[tuple(t) for t in PILOT["trials"]])
        frames, _ = pp.preprocess_recording(raw, 25.0, 300.0)
        nominal = plr_metrics.trial_metrics(frames, 3, 780.0, 840.0, 25.0)
        present = plr_metrics.trial_metrics(frames, 3, 780.0, 840.0, 25.0,
                                            {"coverage_rule": "present"})
        assert np.isnan(nominal["recovery_pct"])
        assert np.isfinite(present["recovery_pct"])
        assert np.isfinite(nominal["constriction_ratio"])

    def test_an_excluded_trial_keeps_its_row_and_reason(self):
        row = plr_metrics.excluded_trial(2, 480.0, 540.0, "light failed")
        assert row["excluded"]
        assert row["exclusion_reason"] == "protocol: light failed"

    def test_dark_adaptation_is_also_in_percent_of_the_baseline(self):
        raw = make_recording(duration=780, fps=30.0, seed=15, noise=0.003,
                             blinks_per_min=0)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        m = plr_metrics.recording_metrics(frames, 300.0)
        # The synthetic pupil dilates by ~12 % during the dark phase.
        assert m["dark_change_pct"] > 0
        assert m["adapt_slope"] > 0


# ── Outliers and the per-animal table ────────────────────────────────────────
def _per_trial(values, light="white", treatment="control"):
    rows = []
    for i, v in enumerate(values):
        rows.append({"video": f"M{i}_{treatment}_{light}",
                     "mouse_id": f"M{i}", "light": light,
                     "treatment": treatment,
                     "condition": f"{treatment}_{light}", "trial": 1,
                     "excluded": False,
                     **{m: v for m in plr_metrics.TRIAL_METRICS}})
    return pd.DataFrame(rows)


_NO_VIDEO = pd.DataFrame(columns=["video", "mouse_id", "light", "treatment"])


class TestOutliersAndTable:
    def test_an_outlier_is_removed_never_replaced(self):
        pt = _per_trial([0.50, 0.52, 0.49, 0.51, 0.50, 0.53, 0.48, 0.51,
                         0.95])
        clean, _pv, log = plr_metrics.remove_outliers(pt, _NO_VIDEO)
        assert np.isnan(clean.loc[8, "constriction_ratio"])
        assert clean.loc[:7, "constriction_ratio"].tolist() == \
            pt.loc[:7, "constriction_ratio"].tolist()
        assert set(log["action"]) == {"removed (NaN, not imputed)"}

    def test_more_than_15_percent_flagged_keeps_the_cell(self):
        # 1 of 6 values is 17 %: the cell is kept whole, the value listed.
        pt = _per_trial([0.50, 0.52, 0.49, 0.51, 0.50, 0.95])
        clean, _pv, log = plr_metrics.remove_outliers(pt, _NO_VIDEO)
        assert clean["constriction_ratio"].notna().all()
        assert set(log["action"]) == {"kept (too many flagged in the cell)"}

    def test_more_than_two_flagged_in_a_small_cell_keeps_it(self):
        vals = [0.50 + 0.001 * i for i in range(17)] + [0.95, 0.96, 0.97]
        pt = _per_trial(vals)                 # 3 of 20 = 15 %, but 3 > 2
        clean, _pv, log = plr_metrics.remove_outliers(pt, _NO_VIDEO)
        assert clean["constriction_ratio"].notna().all()
        assert len(log) and log["action"].str.startswith("kept").all()

    def test_a_cell_too_small_is_not_screened(self):
        pt = _per_trial([0.50, 0.51, 0.95])
        clean, _pv, _log = plr_metrics.remove_outliers(pt, _NO_VIDEO)
        assert clean["constriction_ratio"].notna().all()

    def test_cells_are_per_trial(self):
        # Trial 1 differs from trial 2 for every animal: a real
        # trial-specific effect, not an outlier.
        pt = pd.concat([_per_trial([0.3, 0.31, 0.29, 0.30, 0.32]),
                        _per_trial([0.6, 0.61, 0.59, 0.60, 0.62])
                        .assign(trial=2)], ignore_index=True)
        _clean, _pv, log = plr_metrics.remove_outliers(pt, _NO_VIDEO)
        assert log.empty

    def test_the_table_keeps_each_trial_beside_the_mean(self):
        pt = pd.DataFrame([
            {"video": "M1_c", "mouse_id": "M1", "condition": "c",
             "trial": k, "excluded": False,
             **{m: float(k) for m in plr_metrics.TRIAL_METRICS}}
            for k in (1, 2, 3)])
        pv = pd.DataFrame([{"mouse_id": "M1", "condition": "c",
                            **{m: 1.0 for m in plr_metrics.VIDEO_METRICS}}])
        wide, _flags = plr_metrics.per_animal_table(pt, pv, ["c"])
        row = wide.iloc[0]
        assert row["c_constriction_ratio"] == pytest.approx(2.0)
        assert [row[f"c_trial{k}_constriction_ratio"] for k in (1, 2, 3)] \
            == [1.0, 2.0, 3.0]

    def test_too_few_valid_trials_leave_the_cell_empty(self):
        pt = pd.DataFrame([
            {"video": "M1_c", "mouse_id": "M1", "condition": "c",
             "trial": 1, "excluded": False,
             **{m: 1.0 for m in plr_metrics.TRIAL_METRICS}},
            {"video": "M1_c", "mouse_id": "M1", "condition": "c",
             "trial": 2, "excluded": True,
             **{m: np.nan for m in plr_metrics.TRIAL_METRICS}}])
        pv = pd.DataFrame(columns=["mouse_id", "condition"])
        wide, flags = plr_metrics.per_animal_table(pt, pv, ["c"])
        assert np.isnan(wide.loc[0, "c_constriction_ratio"])
        assert set(flags["summary_flag"]) == {"insufficient_trials"}


# ── Group curves ─────────────────────────────────────────────────────────────
class TestGroupCurves:
    def test_with_every_animal_present_the_adjusted_mean_is_the_mean(self):
        rng = np.random.default_rng(1)
        Y = rng.normal(100, 10, size=(6, 50))
        res = group_curves.adjusted_mean(Y, fade=0.0)
        assert np.allclose(res["mu"], Y.mean(axis=0))

    def test_an_animal_entering_does_not_make_the_mean_jump(self):
        base = np.full((4, 60), 100.0)
        base[3] += 50.0                      # one animal sits higher
        base[3, :30] = np.nan                # and only enters halfway
        plain = np.nanmean(base, axis=0)
        adjusted = group_curves.adjusted_mean(base, fade=0.0,
                                              min_n_eff=1.0)["mu"]
        assert plain[30] - plain[29] > 10
        assert abs(adjusted[30] - adjusted[29]) < 1e-6

    def test_the_spread_is_an_sd_between_animals_not_an_sem(self):
        rng = np.random.default_rng(2)
        offsets = rng.normal(0, 10, size=(8, 1))
        Y = 100 + offsets + rng.normal(0, 1, size=(8, 40))
        res = group_curves.adjusted_mean(Y, fade=0.0)
        sd = np.nanstd(Y, axis=0, ddof=1)
        assert np.nanmedian(res["sd"] / sd) == pytest.approx(1.0, abs=0.15)

    def test_a_recording_curve_is_100_percent_at_baseline(self):
        raw = make_recording(duration=780, fps=30.0, seed=16, noise=0.003,
                             blinks_per_min=0)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        timing = stim_timing.recording_timing(None, "V", THESIS)
        cv, why = group_curves.recording_curves(frames, timing, THESIS, 30.0)
        assert why == ""
        assert cv.loc[250:299, "response"].median() == \
            pytest.approx(100.0, abs=2.0)
        assert cv.loc[340:359, "response"].mean() < 70

    def test_an_excluded_trial_is_masked_from_pre_to_post(self):
        raw = make_recording(duration=780, fps=30.0, seed=17,
                             blinks_per_min=0)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        timing = stim_timing.recording_timing(None, "V", THESIS)
        cv, _ = group_curves.recording_curves(frames, timing, THESIS, 30.0,
                                              skip_trials=(2,))
        assert cv.loc[420:599, "response"].isna().all()
        assert cv.loc[360:419, "response"].notna().all()


class TestCurveFigures:
    def test_with_one_group_the_colour_marks_the_treatment(self):
        styles = group_curves.series_styles(
            [("control", "WT"), ("popper", "WT")], {"WT": "#000000"})
        assert styles[("control", "WT")][0] != styles[("popper", "WT")][0]
        assert {ls for _c, ls in styles.values()} == {"-"}

    def test_one_group_one_treatment_takes_the_group_colour(self):
        styles = group_curves.series_styles([("", "WT")], {"WT": "#D97000"})
        assert styles[("", "WT")][0] == "#D97000"

    def test_with_two_groups_the_colour_marks_the_group(self):
        keys = [("control", "WT"), ("popper", "WT"), ("control", "KO")]
        styles = group_curves.series_styles(keys)
        assert styles[keys[0]][0] == styles[keys[1]][0]
        assert styles[keys[0]][1] != styles[keys[1]][1]
        assert styles[keys[0]][0] != styles[keys[2]][0]

    def test_lights_are_marked_not_shaded_and_each_curve_has_a_heatmap(
            self, tmp_path, monkeypatch):
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.axes
        spans = []
        monkeypatch.setattr(matplotlib.axes.Axes, "axvspan",
                            lambda self, *a, **k: spans.append(a))
        raw = make_recording(duration=780, fps=30.0, seed=18,
                             blinks_per_min=0)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        timing = stim_timing.recording_timing(None, "V", THESIS)
        parts = []
        for i, trt in enumerate(("control", "popper")):
            for m in range(3):
                cv, _ = group_curves.recording_curves(frames, timing, THESIS,
                                                      30.0)
                cv = cv.reset_index().rename(columns={"index": "time_s"}) \
                    if "time_s" not in cv.columns else cv
                parts.append(cv.assign(mouse_id=f"M{m}", light="white",
                                       treatment=trt))
        written, _ = group_curves.render_curve_figures(
            pd.concat(parts, ignore_index=True), THESIS, str(tmp_path))
        assert not spans
        for family in ("response", "diameter", "velocity", "hippus"):
            heat = [p for p in written if f"{family}_heatmap" in p]
            assert {os.path.basename(os.path.dirname(p)) for p in heat} == \
                {"adaptation", "stimulus"}
            assert all(os.path.isfile(p) for p in heat)


class TestDiameterCurve:
    def test_diameter_is_a_percentage_of_its_own_baseline(self):
        raw = make_recording(duration=780, fps=30.0, seed=21,
                             blinks_per_min=0)
        frames, _ = pp.preprocess_recording(raw, 30.0, 300.0)
        timing = stim_timing.recording_timing(None, "V", THESIS)
        cv, reason = group_curves.recording_curves(frames, timing, THESIS,
                                                   30.0)
        assert reason == ""
        base = cv.loc[245:295, "diameter"]
        assert abs(base.median() - 100) < 5
        # The masks of area and diameter coincide.
        assert (cv["diameter"].isna() == cv["response"].isna()).all()
        # A pupil keeping its shape scales its area with the diameter
        # squared, so diameter % follows the square root of area %.
        both = cv[["response", "diameter"]].dropna()
        expected = 100 * np.sqrt(both["response"] / 100)
        assert np.median(np.abs(both["diameter"] - expected)) < 5


class TestAxesAndLabels:
    @pytest.mark.parametrize("lo, hi, ticks", [
        (0, 1780, [0, 1000, 2000]),
        (0, 43, [0, 25, 50]),
        (5, 9.3, [0, 5, 10]),
        (-0.1, 0.72, [-0.5, 0, 0.5, 1]),
        (-350, 120, [-400, -200, 0, 200]),
        (-3, -1, [-4, -2, 0]),
    ])
    def test_ticks_are_equally_spaced_round_and_include_zero(
            self, lo, hi, ticks):
        ylim, got = group_curves.nice_axis(lo, hi)
        assert got == pytest.approx(ticks)
        assert ylim == (got[0], got[-1])
        assert len(set(np.round(np.diff(got), 9))) == 1

    def test_the_heatmap_scale_is_symmetric_around_baseline(self):
        assert group_curves.heatmap_ratio([40, 100, 760]) == 10.0
        assert group_curves.heatmap_ratio([60, 140]) == 2.0

    def test_velocity_heatmap_centres_on_zero_and_hippus_starts_at_it(self):
        _v, lo, hi, _c, ticks, _l = group_curves._heatmap_scale(
            "velocity", [-30.0, 5.0, 12.0])
        assert lo == -hi and hi >= 25 and ticks[1] == 0
        # a brief peak does not set the scale
        values = np.r_[np.linspace(-10, 10, 200), 400.0]
        _v, lo, hi, *_ = group_curves._heatmap_scale("velocity", values)
        assert hi <= 20
        _v, lo, hi, _c, ticks, _l = group_curves._heatmap_scale(
            "hippus", [0.4, 3.1, 7.8])
        assert lo == 0 and hi >= 7.8 and ticks == [0, hi / 2, hi]

    def test_condition_labels_drop_the_shared_light_and_join_treatments(
            self):
        names = group_curves.condition_labels(
            ["control_white", "popper_white", "sildenafil_white",
             "sildenafilandpopper_white"])
        assert names["control_white"] == "control"
        assert names["sildenafilandpopper_white"].replace("\n", " ") == \
            "sildenafil + popper"
        lights = group_curves.condition_labels(["uv", "green", "white"])
        assert list(lights.values()) == ["uv", "green", "white"]
        mixed = group_curves.condition_labels(["control_uv",
                                               "control_white"])
        assert list(mixed.values()) == ["uv", "white"]
        trials = group_curves.condition_labels(["white_trial1",
                                                "white_trial2"])
        assert list(trials.values()) == ["Trial 1", "Trial 2"]
