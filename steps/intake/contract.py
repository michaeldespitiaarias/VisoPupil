"""
Intake of the folders VisoPupil Station produces, and the contract checks.

A station folder holds:

  raw/{video}_raw.csv             the chosen MEYE output per video (the input;
                                  gzip-compressed as _raw.csv.gz is read too)
  protocol.json                   protocol and exclusions (Station >= 1.1.0)
  videos_manifest.csv             per video: fps, n_frames_raw, batch,
                                  version, coverage_pct, first_onset_s,
                                  meye_provenance, ...
  stimulus_timing.csv             real onset/offset per trial and source
  stimulus_timing_checks.csv      light pulses the protocol does not explain
  enhancement/enhancement_choice.csv, enhancement/meye_provenance.csv
  run_settings.json               every parameter of the station's run
  metadata.csv                    Mouse ID + covariates (copied by the lab)

The Data folder is one station folder, or a folder whose subfolders are
station folders (for example one per batch); they are combined when they
share one protocol.

Every check either blocks the analysis or warns, and every warning names
what it is about: nothing is dropped silently. A video that cannot be
analysed is listed with the reason and left out; the rest go on.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

from pupil_preprocessing import FILTER_VERSION, frame_count
from stim_timing import (load_protocol, load_timing_table, protocol_problem,
                         recording_timing, same_protocol)
from video_name import parse_recording_name

RAW_DIR = "raw"
RAW_SUFFIXES = ("_raw.csv", "_raw.csv.gz")
MANIFEST = "videos_manifest.csv"
TIMING = "stimulus_timing.csv"
TIMING_CHECKS = "stimulus_timing_checks.csv"
ENHANCEMENT = os.path.join("enhancement", "enhancement_choice.csv")
PROVENANCE = os.path.join("enhancement", "meye_provenance.csv")
RUN_SETTINGS = "run_settings.json"
METADATA_NAMES = ("metadata.csv", "_metadata.csv", "metadata.xlsx",
                  "_metadata.xlsx")


def is_station_folder(path: str) -> bool:
    return (os.path.isdir(os.path.join(path, RAW_DIR))
            and os.path.isfile(os.path.join(path, MANIFEST)))


def find_station_folders(data_folder: str) -> list:
    """The station folders under *data_folder*: the folder itself, or its
    immediate subfolders that are station folders."""
    if not data_folder or not os.path.isdir(data_folder):
        return []
    if is_station_folder(data_folder):
        return [data_folder]
    try:
        subs = sorted(d for d in os.listdir(data_folder)
                      if not d.startswith("."))
    except OSError:
        return []
    return [os.path.join(data_folder, d) for d in subs
            if is_station_folder(os.path.join(data_folder, d))]


def find_metadata(folders: list, data_folder: str = None):
    for folder in list(folders) + ([data_folder] if data_folder else []):
        for name in METADATA_NAMES:
            path = os.path.join(folder, name)
            if os.path.isfile(path):
                return path
    return None


def _read_csv(path, **kw):
    return pd.read_csv(path, **kw) if os.path.isfile(path) else None


def load_station(folder: str) -> dict:
    """Everything a station folder holds, read but not checked."""
    protocol, exclusions, note = load_protocol(folder)
    manifest = pd.read_csv(os.path.join(folder, MANIFEST),
                           dtype={"video": str})
    timing_path = os.path.join(folder, TIMING)
    timing = (load_timing_table(timing_path) if os.path.isfile(timing_path)
              else None)
    raw_dir = os.path.join(folder, RAW_DIR)
    raws = {}
    for f in sorted(os.listdir(raw_dir)):
        for suffix in RAW_SUFFIXES:
            if f.lower().endswith(suffix):
                raws.setdefault(f[:-len(suffix)], os.path.join(raw_dir, f))
    run_settings = None
    rs_path = os.path.join(folder, RUN_SETTINGS)
    if os.path.isfile(rs_path):
        try:
            with open(rs_path, encoding="utf-8") as fh:
                run_settings = json.load(fh)
        except (OSError, ValueError):
            run_settings = None
    return {
        "folder": folder, "name": os.path.basename(os.path.normpath(folder)),
        "protocol": protocol, "exclusions": exclusions,
        "protocol_note": note, "manifest": manifest, "timing": timing,
        "timing_checks": _read_csv(os.path.join(folder, TIMING_CHECKS),
                                   dtype={"video": str}),
        "enhancement": _read_csv(os.path.join(folder, ENHANCEMENT),
                                 dtype={"video": str}),
        "provenance": _read_csv(os.path.join(folder, PROVENANCE),
                                dtype={"video": str}),
        "run_settings": run_settings,
        "raw_videos": sorted(raws), "raw_paths": raws,
    }


def _issue(level, folder, video, message):
    return {"level": level, "folder": os.path.basename(
        os.path.normpath(folder)) if folder else "", "video": video or "",
            "message": message}


def intake(data_folder: str, use_detected: bool = True,
           count_frames: bool = True) -> dict:
    """Read and check every station folder under *data_folder*.

    Returns {"stations", "protocol", "recordings", "issues", "blocked",
    "metadata_path"}. *recordings* holds one dict per video that can be
    analysed; *issues* lists every check that failed ("block" or "warn");
    *blocked* is True when the analysis cannot run at all."""
    folders = find_station_folders(data_folder)
    issues, recordings, stations = [], [], []
    if not folders:
        issues.append(_issue(
            "block", data_folder, "",
            "No VisoPupil Station folder found: Data folder, or one of its "
            "subfolders, must hold raw/ and videos_manifest.csv."))
        return {"stations": [], "protocol": None, "recordings": [],
                "issues": issues, "blocked": True, "metadata_path": None}

    for folder in folders:
        try:
            stations.append(load_station(folder))
        except Exception as exc:                        # noqa: BLE001
            issues.append(_issue("block", folder, "",
                                 f"Cannot read the folder: {exc}"))
    if not stations:
        return {"stations": [], "protocol": None, "recordings": [],
                "issues": issues, "blocked": True, "metadata_path": None}

    protocol = stations[0]["protocol"]
    problem = protocol_problem(protocol)
    if problem:
        issues.append(_issue("block", stations[0]["folder"], "",
                             f"protocol.json: {problem}"))
    differing = [s["name"] for s in stations[1:]
                 if not same_protocol(s["protocol"], protocol)]
    if differing:
        issues.append(_issue(
            "block", "", "",
            "The folders use different protocols and cannot be combined "
            f"(aligned time, windows and trial numbers would mean different "
            f"things): {stations[0]['name']} differs from "
            f"{', '.join(differing)}."))
    blocked = any(i["level"] == "block" for i in issues)
    n_trials = len(protocol["trials"]) if not problem else 0

    for st in stations:
        folder = st["folder"]
        if st["protocol_note"]:
            issues.append(_issue("warn", folder, "", st["protocol_note"]))
        if st["timing"] is None:
            issues.append(_issue("warn", folder, "",
                                 "No stimulus_timing.csv: every recording "
                                 "uses the protocol's nominal times."))
        man = st["manifest"].set_index("video", drop=False)
        raw_set = set(st["raw_videos"])
        for v in sorted(set(man.index) - raw_set):
            issues.append(_issue("warn", folder, v,
                                 "listed in videos_manifest.csv but its raw "
                                 "CSV is missing"))
        enh = st["enhancement"]
        if enh is not None and "filter_version" in enh.columns:
            versions = sorted(set(enh["filter_version"].dropna().astype(str)))
            if versions and versions != [FILTER_VERSION]:
                issues.append(_issue(
                    "warn", folder, "",
                    f"The station chose between original and CLAHE with "
                    f"filters {', '.join(versions)}; VisoPupil applies "
                    f"{FILTER_VERSION}."))
        excl_video, excl_trial = {}, {}
        for ex in st["exclusions"]:
            v = ex["video"]
            if v not in raw_set and v not in man.index:
                issues.append(_issue("warn", folder, v,
                                     "named in the protocol's exclusions "
                                     "but not in this folder"))
                continue
            if ex["trial"] is None:
                excl_video[v] = ex["reason"]
            elif n_trials and not 1 <= ex["trial"] <= n_trials:
                issues.append(_issue(
                    "warn", folder, v,
                    f"excluded trial {ex['trial']} is outside 1–{n_trials}; "
                    f"the exclusion is ignored"))
            else:
                excl_trial.setdefault(v, {})[ex["trial"]] = ex["reason"]

        for v in st["raw_videos"]:
            path = st["raw_paths"][v]
            if v not in man.index:
                issues.append(_issue("warn", folder, v,
                                     "has a raw CSV but no row in "
                                     "videos_manifest.csv; left out"))
                continue
            row = man.loc[v]
            try:
                name = parse_recording_name(v + ".csv")
            except ValueError as exc:
                issues.append(_issue("warn", folder, v,
                                     f"name not recognised ({exc}); left "
                                     f"out"))
                continue
            fps = pd.to_numeric(row.get("fps"), errors="coerce")
            if not fps > 0:
                issues.append(_issue("warn", folder, v,
                                     "no frame rate in videos_manifest.csv; "
                                     "left out"))
                continue
            n_manifest = pd.to_numeric(row.get("n_frames_raw"),
                                       errors="coerce")
            if count_frames:
                n_csv = frame_count(path)
                if np.isfinite(n_manifest) and int(n_manifest) != n_csv:
                    issues.append(_issue(
                        "warn", folder, v,
                        f"n_frames_raw is {int(n_manifest)} in the manifest "
                        f"but the raw CSV has {n_csv} rows; left out"))
                    continue
            timing_rows = (st["timing"][st["timing"]["video"] == v]
                           if st["timing"] is not None else pd.DataFrame())
            if st["timing"] is not None and len(timing_rows) != n_trials:
                issues.append(_issue(
                    "warn", folder, v,
                    f"stimulus_timing.csv has {len(timing_rows)} rows for "
                    f"it instead of {n_trials}; nominal times are used"))
            timing = recording_timing(st["timing"], v, protocol,
                                      use_detected)
            recordings.append({
                "video": v, "path": path, "folder": folder,
                "station": st["name"],
                "mouse_id": name["mouse_id"],
                "treatment": name["treatment"], "light": name["light"],
                "anchor_corrected": name["anchor_corrected"],
                "fps": float(fps),
                "n_frames": int(n_manifest) if np.isfinite(n_manifest)
                else None,
                "batch": str(row.get("batch", "") or ""),
                "version": str(row.get("version", "") or ""),
                "coverage_pct": pd.to_numeric(row.get("coverage_pct"),
                                              errors="coerce"),
                "first_onset_s": pd.to_numeric(row.get("first_onset_s"),
                                               errors="coerce"),
                "meye_provenance": str(row.get("meye_provenance", "")
                                       or ""),
                "timing": timing,
                "excluded_video": excl_video.get(v, ""),
                "excluded_trials": excl_trial.get(v, {}),
            })
    if not recordings and not blocked:
        issues.append(_issue("block", data_folder, "",
                             "No recording can be analysed."))
        blocked = True
    return {"stations": stations, "protocol": protocol,
            "recordings": recordings, "issues": issues, "blocked": blocked,
            "metadata_path": find_metadata(folders, data_folder)}


def timing_sources(recordings: list) -> pd.DataFrame:
    """Per light: how many onset and offset events are detected, paired,
    derived from the other edge, or nominal."""
    rows = []
    for r in recordings:
        for t in r["timing"]:
            for edge in ("onset", "offset"):
                src = str(t[f"{edge}_source"])
                kind = ("nominal" if src.startswith("nominal") else
                        "detected" if src in ("detected", "video") else
                        "paired" if src == "paired" else "derived")
                rows.append({"light": r["light"], "edge": edge,
                             "source": kind})
    if not rows:
        return pd.DataFrame(columns=["light", "detected", "paired",
                                     "derived", "nominal"])
    df = pd.DataFrame(rows)
    out = df.groupby(["light", "source"]).size().unstack(fill_value=0)
    for c in ("detected", "paired", "derived", "nominal"):
        if c not in out.columns:
            out[c] = 0
    return out[["detected", "paired", "derived", "nominal"]].reset_index()


def unbalanced_animals(recordings: list) -> list:
    """Animals missing at least one of the conditions recorded."""
    conds = {(r["treatment"], r["light"]) for r in recordings
             if not r["excluded_video"]}
    have = {}
    for r in recordings:
        if not r["excluded_video"]:
            have.setdefault(r["mouse_id"], set()).add((r["treatment"],
                                                       r["light"]))
    if len(conds) < 2:
        return []
    return sorted(m for m, s in have.items() if len(s) < len(conds))

