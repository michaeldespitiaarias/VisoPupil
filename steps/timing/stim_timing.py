"""
Protocol, stimulus times and time alignment.

The protocol comes from the inference station's ``protocol.json``
(schema visopupil-protocol/1): the nominal light (onset, offset) of every
trial in seconds of video time, the protocol's minimum recording length and
the experimenter's exclusions. Nothing about it is hard-coded here; the two
known presets only serve a Station 1.0.0 folder, which has no protocol.json
and was always recorded with the thesis PLR protocol.

The real onset and offset of every trial come from the station's
``stimulus_timing.csv``, which says for each edge how it was obtained
(detected, paired, nominal, or derived from the other edge).

Curves use aligned time: a piecewise-linear map pinning every real onset and
offset (and time 0) to its nominal value, with a pure shift after the last
event. An excluded trial's events give no knots. When the knots are not
strictly increasing, the time axis is left as it is.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

PROTOCOL_FILE = "protocol.json"

PRESETS = {
    "thesis-plr": {"name": "thesis-plr", "label": "Thesis PLR",
                   "trials": [[300.0, 360.0], [480.0, 540.0],
                              [660.0, 720.0]],
                   "min_duration_s": 700.0},
    "pilot-plr": {"name": "pilot-plr",
                  "label": "Pilot PLR (Photomotor and popper)",
                  "trials": [[300.0, 360.0], [600.0, 660.0],
                             [780.0, 840.0]],
                  "min_duration_s": 800.0},
}
DEFAULT_PRESET = "thesis-plr"


def trials_of(protocol: dict) -> list:
    """[(onset, offset)] of the protocol, in seconds."""
    return [(float(a), float(b)) for a, b in protocol["trials"]]


def protocol_problem(protocol: dict) -> str:
    """Why *protocol* cannot be used, or "" when it can."""
    try:
        trials = trials_of(protocol)
    except (KeyError, TypeError, ValueError):
        return "The protocol needs a list of trials, each an onset and an " \
               "offset in seconds."
    if not trials:
        return "The protocol has no trial."
    edges = [e for pair in trials for e in pair]
    if any(b <= a for a, b in zip(edges, edges[1:])):
        return "The protocol's onsets and offsets must be strictly " \
               "increasing."
    if trials[0][0] < 60.0:
        return "The protocol's first onset must come at least 60 s into " \
               "the recording, to leave a baseline minute."
    return ""


def load_protocol(folder: str) -> tuple:
    """(protocol, exclusions, note) of a station folder. A folder without
    protocol.json (VisoPupil Station 1.0.0) gets the thesis PLR preset, and
    *note* says so."""
    path = os.path.join(folder, PROTOCOL_FILE)
    if not os.path.isfile(path):
        return (dict(PRESETS[DEFAULT_PRESET]), [],
                "no protocol.json (VisoPupil Station 1.0.0): the thesis PLR "
                "protocol is assumed")
    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)
    proto = dict(data.get("protocol") or {})
    proto.setdefault("name", data.get("source", ""))
    proto.setdefault("label", proto.get("name", ""))
    proto["trials"] = [[float(a), float(b)] for a, b in proto["trials"]]
    if proto.get("min_duration_s") is not None:
        proto["min_duration_s"] = float(proto["min_duration_s"])
    exclusions = []
    for ex in data.get("exclusions") or []:
        trial = ex.get("trial")
        exclusions.append({"video": str(ex.get("video", "")).strip(),
                           "trial": None if trial in (None, "") else
                           int(trial),
                           "reason": str(ex.get("reason", "")).strip()})
    return proto, exclusions, ""


def same_protocol(a: dict, b: dict) -> bool:
    return np.allclose(np.asarray(trials_of(a)), np.asarray(trials_of(b))) \
        if len(a["trials"]) == len(b["trials"]) else False


def load_timing_table(path: str) -> pd.DataFrame:
    """The station's stimulus times. Raises ValueError when the file lacks
    the needed columns."""
    df = pd.read_csv(path, dtype={"video": str})
    df.columns = [str(c).strip().lower() for c in df.columns]
    need = {"video", "trial", "onset", "offset"}
    if not need.issubset(df.columns):
        raise ValueError(f"{path} needs the columns video, trial, onset and "
                         f"offset (seconds).")
    df["trial"] = pd.to_numeric(df["trial"], errors="coerce")
    df = df.dropna(subset=["trial"])
    df["trial"] = df["trial"].astype(int)
    for c in ("onset_source", "offset_source"):
        if c not in df.columns:
            df[c] = "detected"
    return df


def recording_timing(table: pd.DataFrame, video: str, protocol: dict,
                     use_detected: bool = True) -> list:
    """One dict per trial for *video*: trial, onset, offset, their sources
    and the nominal times. The station's times when it lists every trial of
    the protocol for the video, else (or with *use_detected* False) the
    nominal ones."""
    nominal = trials_of(protocol)
    rows = None
    if use_detected and table is not None and len(table):
        rows = table[table["video"] == video].sort_values("trial")
        if len(rows) != len(nominal):
            rows = None
    out = []
    for k, (on, off) in enumerate(nominal, start=1):
        rec = {"trial": k, "nominal_onset": on, "nominal_offset": off,
               "onset": on, "offset": off, "onset_source": "nominal",
               "offset_source": "nominal"}
        if rows is not None:
            r = rows.iloc[k - 1]
            rec.update({"onset": float(r["onset"]),
                        "offset": float(r["offset"]),
                        "onset_source": str(r["onset_source"]),
                        "offset_source": str(r["offset_source"])})
        out.append(rec)
    return out


def align_time(times, timing: list, skip_trials=()) -> np.ndarray:
    """Map real times onto the protocol's nominal axis. *timing* is a
    recording_timing list; trials in *skip_trials* give no knots."""
    t = np.asarray(times, dtype=float)
    used = [r for r in timing if r["trial"] not in set(skip_trials)]
    if not used:
        return t.copy()
    real = [0.0] + [x for r in used for x in (r["onset"], r["offset"])]
    nom = [0.0] + [x for r in used for x in (r["nominal_onset"],
                                             r["nominal_offset"])]
    if np.any(np.diff(real) <= 0) or np.any(np.diff(nom) <= 0):
        return t.copy()
    out = np.interp(t, real, nom)
    beyond = t > real[-1]
    out[beyond] = t[beyond] - real[-1] + nom[-1]
    return out


def windows(protocol: dict, post_s: float = 60.0) -> dict:
    """The two curve windows in aligned seconds, both ends included:
    adaptation from 0 to the first onset, stimulus from a minute before the
    first onset to the last offset plus the post window."""
    trials = trials_of(protocol)
    on1, off_n = trials[0][0], trials[-1][1]
    return {"adaptation": (0.0, on1),
            "stimulus": (on1 - 60.0, off_n + post_s)}


def segment_edges(timing: list) -> list:
    """Real-time edges of the protocol segments (dark adaptation, every
    light and every recovery), for smoothing that never crosses a light
    edge."""
    return [0.0] + [x for r in timing for x in (r["onset"], r["offset"])] \
        + [np.inf]
