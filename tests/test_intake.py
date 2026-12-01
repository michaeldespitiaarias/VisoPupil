"""
Intake of a VisoPupil Station folder: the contract checks catch what the
station's output gets wrong, and every check blocks or names what it left
out. Built on a copy of the bundled Demo Pilot folder.
"""
import json
import os
import shutil

import pandas as pd
import pytest

import contract

_PILOT = os.path.join(os.path.dirname(__file__), "..", "samples", "data",
                      "Demo Pilot")


@pytest.fixture
def station(tmp_path):
    if not os.path.isdir(_PILOT):
        pytest.skip("samples not baked")
    dst = tmp_path / "Demo Pilot"
    shutil.copytree(_PILOT, dst)
    return dst


def _messages(result):
    return [(i["level"], i["video"], i["message"]) for i in result["issues"]]


class TestIntake:
    def test_the_pilot_reads_cleanly(self, station):
        r = contract.intake(str(station))
        assert not r["blocked"]
        assert not [i for i in r["issues"] if i["level"] == "block"]
        assert len(r["recordings"]) == 12
        assert r["protocol"]["name"] == "pilot-plr"
        assert r["metadata_path"].endswith("metadata.csv")

    def test_exclusions_reach_the_recordings(self, station):
        r = contract.intake(str(station))
        by = {x["video"]: x for x in r["recordings"]}
        assert by["P04_popper_photomotor_white"]["excluded_video"]
        assert list(by["P02_control_photomotor_white"]["excluded_trials"]) \
            == [2]

    def test_fps_batch_and_version_come_from_the_manifest(self, station):
        m = pd.read_csv(station / "videos_manifest.csv")
        m.loc[0, "fps"] = 24.97
        m.to_csv(station / "videos_manifest.csv", index=False)
        r = contract.intake(str(station))
        rec = next(x for x in r["recordings"] if x["video"] == m.loc[0,
                                                                     "video"])
        assert rec["fps"] == 24.97

    def test_a_missing_manifest_row_leaves_the_recording_out(self, station):
        m = pd.read_csv(station / "videos_manifest.csv")
        gone = m.loc[0, "video"]
        m.drop(index=0).to_csv(station / "videos_manifest.csv", index=False)
        r = contract.intake(str(station))
        assert gone not in {x["video"] for x in r["recordings"]}
        assert any(v == gone and "no row in videos_manifest" in msg
                   for _l, v, msg in _messages(r))

    def test_a_frame_count_mismatch_is_caught(self, station):
        m = pd.read_csv(station / "videos_manifest.csv")
        m.loc[1, "n_frames_raw"] += 5
        m.to_csv(station / "videos_manifest.csv", index=False)
        r = contract.intake(str(station))
        assert any(v == m.loc[1, "video"] and "n_frames_raw" in msg
                   for _l, v, msg in _messages(r))

    def test_a_filter_version_mismatch_warns(self, station):
        p = station / "enhancement" / "enhancement_choice.csv"
        e = pd.read_csv(p)
        e["filter_version"] = "coverage-2026-09-29"
        e.to_csv(p, index=False)
        r = contract.intake(str(station))
        assert any("coverage-2026-09-29" in msg
                   for _l, _v, msg in _messages(r))

    def test_bad_exclusions_warn_and_are_ignored(self, station):
        p = station / "protocol.json"
        data = json.loads(p.read_text())
        data["exclusions"] += [
            {"video": "nope", "trial": 1, "reason": "x"},
            {"video": "P01_control_photomotor_white", "trial": 9,
             "reason": "y"}]
        p.write_text(json.dumps(data))
        r = contract.intake(str(station))
        msgs = [msg for _l, _v, msg in _messages(r)]
        assert any("not in this folder" in m for m in msgs)
        assert any("outside 1–3" in m for m in msgs)

    def test_without_protocol_json_the_thesis_protocol_is_assumed(
            self, station):
        os.remove(station / "protocol.json")
        r = contract.intake(str(station))
        assert r["protocol"]["name"] == "thesis-plr"
        assert any("1.0.0" in msg for _l, _v, msg in _messages(r))

    def test_folders_with_different_protocols_cannot_be_combined(
            self, station, tmp_path):
        parent = tmp_path / "both"
        parent.mkdir()
        shutil.move(str(station), parent / "pilot")
        shutil.copytree(parent / "pilot", parent / "thesis")
        os.remove(parent / "thesis" / "protocol.json")
        r = contract.intake(str(parent))
        assert r["blocked"]
        assert any("different protocols" in msg
                   for _l, _v, msg in _messages(r))

    def test_a_folder_of_station_folders_is_combined(self, station,
                                                     tmp_path):
        parent = tmp_path / "batches"
        parent.mkdir()
        shutil.copytree(station, parent / "batch1")
        shutil.copytree(station, parent / "batch2")
        r = contract.intake(str(parent))
        assert not r["blocked"]
        assert len(r["stations"]) == 2
        assert len(r["recordings"]) == 24

    def test_no_station_folder_blocks(self, tmp_path):
        r = contract.intake(str(tmp_path))
        assert r["blocked"]


class TestTimingSources:
    def test_video_edges_count_as_detected(self, station):
        """A timing file corrected outside the station marks its edges "video"; they are read as they are
        and counted as detected, not as derived."""
        p = station / "stimulus_timing.csv"; t = pd.read_csv(p)
        t["onset"] = t["onset"] + 0.5; t["onset_source"] = "video"; t.to_csv(p, index=False)
        res = contract.intake(str(station))
        rec = res["recordings"][0]
        row = t[t.video == rec["video"]].sort_values("trial").iloc[0]
        assert rec["timing"][0]["onset"] == pytest.approx(row.onset)
        src = contract.timing_sources(res["recordings"])
        assert src["derived"].sum() == 0 and src["detected"].sum() >= len(t)

    def test_the_report_counts_video_as_detected(self):
        import generate_report
        assert generate_report._source_kind("video") == "detected"
        assert generate_report._source_kind("offset-60") == "derived"
