"""
Pupil Analysis: from an inference-station folder to per-trial metrics, the
per-animal table and the group curves.

    run_pupil_analysis(recordings, out_root, protocol, ...)

*recordings* come from contract.intake: one dict per video with its raw CSV,
the manifest's frame rate, batch and version, its stimulus times and the
protocol's exclusions. For every recording, in parallel (one process per
recording): clean the trace, compute the per-trial and per-recording
metrics and the per-second curves. Then, in order: remove outliers, build
the per-animal table, the group curves and their figures.

A video the protocol excludes is not analysed at all and is listed with its
reason; an excluded trial keeps its row with excluded = True and its reason,
and is masked in the curves.

Output under *out_root* ("(1) Pupil analysis"):

    (1) preprocessing/  {video}_preprocessed.csv.gz, pupil_qc.csv,
                        contract_check.csv, stimulus_timing.csv,
                        failed_recordings.csv, and copies of what the
                        station wrote: exclusions.csv,
                        enhancement_choice.csv, meye_provenance.csv,
                        stimulus_timing_checks.csv, run_settings.json
    (2) response/       per_trial.csv, per_trial_all.csv, outliers.csv,
                        recording_metrics.csv, pupil_metrics_report.csv,
                        summary_flags.csv, timeseries_adaptation.csv,
                        timeseries_stimulus.csv, group_curves.csv,
                        figures/{mean_response,mean_diameter,mean_velocity,
                        mean_hippus,mean_score,response_heatmap,
                        diameter_heatmap,velocity_heatmap,
                        hippus_heatmap}/{adaptation,stimulus}/{light}.pdf
"""
from __future__ import annotations

import json
import os
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

from group_curves import (DEFAULTS as CURVE_DEFAULTS, recording_curves,
                          render_curve_figures)
from plr_metrics import (DEFAULTS as METRIC_DEFAULTS, excluded_trial,
                         per_animal_table, recording_metrics,
                         remove_outliers, trial_metrics)
from pupil_preprocessing import (DEFAULTS as PRE_DEFAULTS, FILTER_VERSION,
                                 preprocess_recording, read_meye_csv,
                                 versions_agreement)
from stim_timing import windows
from group_key import group_key
from video_name import condition_label, order_conditions

PRE_DIR = "(1) preprocessing"
RESP_DIR = "(2) response"
REPORT_NAME = "pupil_metrics_report.csv"
CURVES_FILE = "curves_per_animal.csv.gz"
PROTOCOL_FILE = "protocol.json"

DEFAULT_SETTINGS = {**PRE_DEFAULTS, **METRIC_DEFAULTS, **CURVE_DEFAULTS}


class Cancelled(Exception):
    pass


def _versions_agreement(job: dict, cfg: dict) -> float:
    """Agreement between the station's original and CLAHE segmentations of
    this video, when the station folder holds both (enhancement/<version>/raw)."""
    folder = job.get("folder") or ""
    found = []
    for ver in ("original", "clahe"):
        base = os.path.join(folder, "enhancement", ver, "raw", job["video"] + "_raw.csv")
        path = next((p for p in (base, base + ".gz") if os.path.isfile(p)), None)
        if path is None:
            return np.nan
        found.append(read_meye_csv(path))
    return versions_agreement(found[0], found[1], cfg)


def _process_recording(job: dict) -> dict:
    """Worker: everything that depends on one recording only. Never raises;
    a failure comes back as {"error": ...}."""
    out = {"video": job["video"], "error": ""}
    try:
        cfg = job["settings"]
        fps = float(job["fps"])
        timing = job["timing"]
        excluded = job["excluded_trials"]
        first_onset = timing[0]["onset"]
        raw = read_meye_csv(job["path"])
        frames, qc = preprocess_recording(raw, fps, first_onset, cfg)
        qc["versions_agree_pct"] = _versions_agreement(job, cfg)
        frames.to_csv(job["frames_path"], index=False, compression="gzip")
        trials = []
        for t in timing:
            k = t["trial"]
            if k in excluded:
                row = excluded_trial(k, t["onset"], t["offset"], excluded[k])
            else:
                row = trial_metrics(frames, k, t["onset"], t["offset"], fps,
                                    cfg)
            row.update({"onset_source": t["onset_source"],
                        "offset_source": t["offset_source"]})
            trials.append(row)
        if 1 in excluded:
            video_metrics = {}
        else:
            video_metrics = recording_metrics(frames, first_onset, cfg)
        curves, drop_reason = recording_curves(
            frames, timing, job["protocol"], fps, cfg,
            skip_trials=tuple(excluded))
        out.update({"qc": qc, "trials": trials,
                    "video_metrics": video_metrics, "curves": curves,
                    "curve_drop": drop_reason})
    except Exception as exc:                            # noqa: BLE001
        out["error"] = f"{type(exc).__name__}: {exc}"
        out["trace"] = traceback.format_exc()
    return out


def _metadata_frame(metadata: dict) -> pd.DataFrame:
    if not metadata:
        return pd.DataFrame(columns=["mouse_id"])
    rows = [{"mouse_id": k, **v} for k, v in metadata.items()]
    return pd.DataFrame(rows)


def _timing_label(timing: list) -> str:
    kinds = {}
    for t in timing:
        for edge in ("onset", "offset"):
            src = str(t[f"{edge}_source"])
            key = ("nominal" if src.startswith("nominal") else
                   "detected" if src == "video" else
                   src if src in ("detected", "paired") else "derived")
            kinds[key] = kinds.get(key, 0) + 1
    order = ("detected", "paired", "derived", "nominal")
    return ", ".join(f"{k} {kinds[k]}" for k in order if kinds.get(k))


def _copy_station_files(stations, recordings, pre_dir, write):
    """What the station wrote and the report shows, one file per kind for
    every station folder together."""
    for name in ("exclusions.csv", "enhancement_choice.csv",
                 "meye_provenance.csv", "stimulus_timing_checks.csv",
                 "run_settings.json"):
        path = os.path.join(pre_dir, name)
        if os.path.isfile(path):
            os.remove(path)
    excl = []
    for r in recordings:
        if r.get("excluded_video"):
            excl.append({"video": r["video"], "trial": "",
                         "reason": r["excluded_video"]})
        for k, why in sorted(r.get("excluded_trials", {}).items()):
            excl.append({"video": r["video"], "trial": k, "reason": why})
    if excl:
        write(pd.DataFrame(excl), pre_dir, "exclusions.csv")
    for key, name in (("enhancement", "enhancement_choice.csv"),
                      ("provenance", "meye_provenance.csv"),
                      ("timing_checks", "stimulus_timing_checks.csv")):
        parts = [st[key].assign(station=st["name"]) for st in stations
                 if st.get(key) is not None and len(st[key])]
        if parts:
            write(pd.concat(parts, ignore_index=True), pre_dir, name)
    settings = {st["name"]: st["run_settings"] for st in stations
                if st.get("run_settings")}
    if settings:
        with open(os.path.join(pre_dir, "run_settings.json"), "w",
                  encoding="utf-8") as fh:
            json.dump(settings, fh, indent=2)


def _safe_folder(name) -> str:
    """A Split-by level as a folder name."""
    text = str(name).strip() or "Unknown"
    for ch in '/\\:*?"<>|':
        text = text.replace(ch, "_")
    return text


def run_pupil_analysis(recordings, out_root: str, protocol: dict,
                       settings: dict = None, metadata: dict = None,
                       group_col: str = None, group_colors: dict = None,
                       on_progress=None, cancel=None, n_workers: int = 1,
                       id_normaliser=None, issues=None,
                       stations=None, group_cols: list = None,
                       stratify_col: str = None,
                       group_colors_by_stratum: dict = None) -> dict:
    """Run Pupil Analysis end to end. *recordings* come from
    contract.intake; *metadata* is {mouse id: {column: value}} and
    *id_normaliser* maps a recording's Mouse ID onto its keys; *issues* are
    the contract checks, written to contract_check.csv; *stations* are the
    station folders read (contract.load_station), whose own files are
    copied for the report. *group_cols* (up to three metadata columns,
    an animal's group being its values joined with " · "; it takes the
    place of *group_col*) colour the group curves; with *stratify_col*
    the curves are drawn once per level of that column, under
    figures/{level}/, coloured from *group_colors_by_stratum* when given.
    Returns a summary dict with the paths written and the counts the GUI
    reports."""
    cfg = {**DEFAULT_SETTINGS, **(settings or {})}
    norm = id_normaliser or (lambda v: str(v).strip())
    metadata = metadata or {}
    pre_dir = os.path.join(out_root, PRE_DIR)
    resp_dir = os.path.join(out_root, RESP_DIR)
    for d in (pre_dir, resp_dir):
        os.makedirs(d, exist_ok=True)
    for name in os.listdir(pre_dir):
        if name.endswith("_preprocessed.csv.gz") or name in (
                "failed_recordings.csv", "contract_check.csv"):
            os.remove(os.path.join(pre_dir, name))

    def progress(pct, label):
        if on_progress:
            on_progress(pct, label)

    def check_cancel():
        if cancel is not None and cancel.is_set():
            raise Cancelled("Cancelled.")

    paths = {}

    def write(df, folder, name):
        path = os.path.join(folder, name)
        df.to_csv(path, index=False)
        paths[name] = path
        return path

    if issues:
        write(pd.DataFrame(issues), pre_dir, "contract_check.csv")
    _copy_station_files(stations or [], recordings, pre_dir, write)

    jobs, skipped = [], []
    for rec in recordings:
        if rec.get("excluded_video"):
            skipped.append(rec)
            continue
        jobs.append({**rec, "settings": cfg, "protocol": protocol,
                     "frames_path": os.path.join(
                         pre_dir, f"{rec['video']}_preprocessed.csv.gz")})

    results = [None] * len(jobs)
    total = max(1, len(jobs))
    done = 0
    progress(2, "Cleaning the recordings…")
    if n_workers > 1 and len(jobs) > 1:
        with ProcessPoolExecutor(max_workers=n_workers) as ex:
            futures = {ex.submit(_process_recording, job): i
                       for i, job in enumerate(jobs)}
            try:
                for fut in as_completed(futures):
                    results[futures[fut]] = fut.result()
                    done += 1
                    progress(2 + 78 * done / total,
                             f"Recording {done} of {total}")
                    check_cancel()
            except Cancelled:
                for f in futures:
                    f.cancel()
                raise
    else:
        for i, job in enumerate(jobs):
            check_cancel()
            results[i] = _process_recording(job)
            done += 1
            progress(2 + 78 * done / total, f"Recording {done} of {total}")

    check_cancel()
    progress(82, "Collecting the metrics…")
    meta_by_id = {norm(k): v for k, v in metadata.items()}
    qc_rows, timing_rows, failures = [], [], []
    trial_rows, video_rows, curve_frames = [], [], []

    def base_of(rec):
        return {"video": rec["video"], "mouse_id": rec["mouse_id"],
                "treatment": rec["treatment"], "light": rec["light"],
                "condition": condition_label(rec["treatment"], rec["light"]),
                "batch": rec["batch"], "version": rec["version"],
                "station": rec.get("station", "")}

    for rec in skipped:
        qc_rows.append({**base_of(rec), "fps": rec["fps"],
                        "coverage_station_pct": rec.get("coverage_pct"),
                        "meye_provenance": rec.get("meye_provenance", ""),
                        "timing": _timing_label(rec["timing"]),
                        "included": False,
                        "reason": f"protocol: {rec['excluded_video']}"})
        for t in rec["timing"]:
            timing_rows.append({"video": rec["video"], **t})
    for job, res in zip(jobs, results):
        base = base_of(job)
        for t in job["timing"]:
            timing_rows.append({"video": job["video"], **t})
        if res is None or res["error"]:
            err = res["error"] if res else "not processed"
            failures.append({"video": job["video"],
                             "file": os.path.basename(job["path"]),
                             "error": err})
            qc_rows.append({**base, "fps": job["fps"], "included": False,
                            "reason": err})
            continue
        vm = res["video_metrics"]
        n_valid = sum(not t["excluded"] for t in res["trials"])
        reasons = []
        if res["curve_drop"]:
            reasons.append(f"curves: {res['curve_drop']}")
        if n_valid == 0:
            reasons.insert(0, "no trial passed the coverage threshold")
        excl = [f"trial {k}: {v}" for k, v in
                sorted(job["excluded_trials"].items())]
        if excl:
            reasons.append("protocol excludes " + "; ".join(excl))
        qc_rows.append({
            **base, **res["qc"],
            "coverage_station_pct": job.get("coverage_pct"),
            "meye_provenance": job.get("meye_provenance", ""),
            "timing": _timing_label(job["timing"]),
            "valid_trials": n_valid,
            "included": n_valid > 0, "reason": "; ".join(reasons)})
        for t in res["trials"]:
            trial_rows.append({**base, **t})
        video_rows.append({**base, **vm})
        if res["curves"] is not None:
            cv = res["curves"].reset_index()
            for k, v in base.items():
                cv[k] = v
            curve_frames.append(cv)

    qc_df = pd.DataFrame(qc_rows)
    write(qc_df, pre_dir, "pupil_qc.csv")
    write(pd.DataFrame(timing_rows), pre_dir, "stimulus_timing.csv")
    if failures:
        write(pd.DataFrame(failures), pre_dir, "failed_recordings.csv")

    per_trial_all = pd.DataFrame(trial_rows)
    per_video = pd.DataFrame(video_rows)
    if per_trial_all.empty:
        raise RuntimeError("No recording could be analysed: see "
                           "failed_recordings.csv and pupil_qc.csv.")
    if per_video.empty:
        per_video = per_trial_all[["video", "mouse_id", "light",
                                   "treatment", "condition", "batch",
                                   "version"]].drop_duplicates("video")

    meta_df = _metadata_frame(metadata)
    meta_cols = [c for c in meta_df.columns if c != "mouse_id"]

    def with_meta(df):
        if not meta_cols or df.empty:
            return df
        extra = df["mouse_id"].map(lambda m: meta_by_id.get(norm(m), {}))
        for c in meta_cols:
            if c not in df.columns:
                df[c] = extra.map(lambda d, c=c: d.get(c))
        return df

    per_trial, per_video_clean, outliers = remove_outliers(
        per_trial_all, per_video, cfg)
    outliers.insert(4, "condition", [
        condition_label(t if isinstance(t, str) else "", lt)
        for t, lt in zip(outliers["treatment"], outliers["light"])])
    write(with_meta(per_trial_all.copy()), resp_dir, "per_trial_all.csv")
    write(with_meta(per_trial.copy()), resp_dir, "per_trial.csv")
    write(outliers, resp_dir, "outliers.csv")
    write(with_meta(per_video_clean.copy()), resp_dir,
          "recording_metrics.csv")

    conditions = order_conditions(per_trial["condition"].unique())
    wide, flags = per_animal_table(per_trial, per_video_clean, conditions,
                                   cfg)
    if meta_cols:
        for c in meta_cols:
            wide.insert(1 + meta_cols.index(c), c, wide["Mouse_ID"].map(
                lambda m, c=c: meta_by_id.get(norm(m), {}).get(c)))
    write(wide, resp_dir, REPORT_NAME)
    write(flags, resp_dir, "summary_flags.csv")

    check_cancel()
    progress(86, "Building the group curves…")
    figures = []
    if curve_frames:
        curves = pd.concat(curve_frames, ignore_index=True)
        curves.to_csv(os.path.join(resp_dir, CURVES_FILE), index=False,
                      compression="gzip")
        paths[CURVES_FILE] = os.path.join(resp_dir, CURVES_FILE)
        cols = [c for c in (group_cols if group_cols is not None
                            else [group_col] if group_col else [])
                if c in meta_cols][:3]
        group_of = None
        if cols:
            def group_of(m):
                row = meta_by_id.get(norm(m), {})
                parts = [group_key(row.get(c, "")) for c in cols]
                return " · ".join(parts) if all(parts) else ""
        for name, (lo, hi) in windows(protocol, cfg["post_s"]).items():
            part = curves[(curves["time_s"] >= lo) & (curves["time_s"] <= hi)
                          & curves["response"].notna()]
            ts = part[["mouse_id", "light", "treatment", "video",
                       "time_s"]].copy()
            ts["norm_area_pct"] = part["response"].round(2)
            ts["norm_diameter_pct"] = part["diameter"].round(2)
            write(ts, resp_dir, f"timeseries_{name}.csv")
        fig_dir = os.path.join(resp_dir, "figures")
        if stratify_col and stratify_col in meta_cols:
            def stratum_of(m):
                value = meta_by_id.get(norm(m), {}).get(stratify_col, "")
                return group_key(value) or "Unknown"
            levels = curves["mouse_id"].map(stratum_of)
            parts = []
            for level in sorted(levels.unique()):
                colours = (group_colors_by_stratum or {}).get(level) \
                    or group_colors
                written, part = render_curve_figures(
                    curves[levels == level], protocol,
                    os.path.join(fig_dir, _safe_folder(level)), group_of,
                    colours, cfg)
                figures += written
                if len(part):
                    parts.append(part.assign(**{stratify_col: level}))
            summary = (pd.concat(parts, ignore_index=True) if parts
                       else pd.DataFrame())
        else:
            figures, summary = render_curve_figures(
                curves, protocol, fig_dir, group_of, group_colors, cfg)
        if len(summary):
            write(summary, resp_dir, "group_curves.csv")
    with open(os.path.join(resp_dir, PROTOCOL_FILE), "w",
              encoding="utf-8") as fh:
        json.dump({"protocol": protocol, "filter_version": FILTER_VERSION,
                   "settings": {k: v for k, v in cfg.items()
                                if not isinstance(v, tuple)}}, fh, indent=2)

    progress(98, "Done.")
    counts = {
        "recordings": len(recordings),
        "analysed": int(qc_df.get("included", pd.Series(dtype=bool))
                        .fillna(False).astype(bool).sum()),
        "failed": len(failures),
        "excluded_videos": len(skipped),
        "animals": int(wide["Mouse_ID"].nunique()),
        "valid_trials": int((~per_trial_all["excluded"].astype(bool)).sum()),
        "trials": int(len(per_trial_all)),
        "outliers": int(outliers["action"].str.startswith("removed")
                        .sum()) if len(outliers) else 0,
        "figures": len(figures),
    }
    return {"paths": paths, "counts": counts, "figures": figures,
            "conditions": conditions}
