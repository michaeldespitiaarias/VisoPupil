#!/usr/bin/env python3
"""
Generates VisoPupil's three demo projects, each shaped like a VisoPupil
Station folder (raw/, protocol.json, videos_manifest.csv,
stimulus_timing.csv, enhancement/, run_settings.json, metadata.csv) holding
synthetic MEYE output with a known, designed pupil response, and drives the
real GUI, headless, through all three modes to bake a full run of each:
synthetic input, real output.

Idempotent: wipes and rewrites samples/data/ and samples/output/.

    python samples/_fabricate_samples.py

Demo Light Colours: 8 animals, WT and KO, each
recorded under uv, green and white light with no treatment, thesis PLR
protocol. Constriction is smaller under uv and in KO animals. Two recording
batches (25 and 30 fps), balanced across genotypes. The real light edges
drift a few seconds from the protocol; uv edges are invisible to the camera
and nominal. The station chose the CLAHE version of one recording, whose
original output lost the eye for long stretches; another recording loses
the eye during a light, so that trial is excluded.

Demo Drug Combination: 8 WT animals under
white light, each recorded under control, sildenafil, popper and
sildenafilandpopper, with three recordings missing (an unbalanced 2 × 2
design). Popper weakens the first light's constriction far more than the
later ones, sildenafil a little throughout, and together less than the sum
of both would predict (an interaction). Its statistics compare the
treatments and the trials together (Trial as a within-animal factor), which
is where the first-light effect shows.

Demo Pilot (a pilot protocol): 6 animals under white light, control and
popper, recorded with the pilot PLR protocol (lights at 300, 600 and
780 s) in videos that end at 845 s, so trial 3's post window is cut short
and its post metrics come out empty. The experimenter excluded one whole
recording and one trial of another; both are applied and reported.

The per-recording preprocessed traces are not kept in samples/output (they
are large and are rewritten by any run); everything else is.
"""
import importlib.util
import json
import os
import shutil
import sys

# One BLAS thread per process, as the app sets it, before NumPy loads.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_APP = os.path.join(_ROOT, "app")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(_ROOT, "steps", "preprocessing"))
from _synthetic_meye import make_recording  # noqa: E402
from pupil_preprocessing import (FILTER_VERSION,  # noqa: E402
                                 coverage_filters)

DATA = os.path.join(_ROOT, "samples", "data")
OUTPUT = os.path.join(_ROOT, "samples", "output")
THESIS = {"name": "thesis-plr", "label": "Thesis PLR",
          "trials": [[300.0, 360.0], [480.0, 540.0], [660.0, 720.0]],
          "min_duration_s": 700.0}
PILOT = {"name": "pilot-plr", "label": "Pilot PLR (Photomotor and popper)",
         "trials": [[300.0, 360.0], [600.0, 660.0], [780.0, 840.0]],
         "min_duration_s": 800.0}


def _rounded(df):
    df = df.copy()
    for c in df.columns:
        if c.endswith("score"):
            df[c] = df[c].round(3)
        elif c != "frame":
            df[c] = df[c].round(2)
    return df


def _coverage(df, fps, first_onset):
    return coverage_filters(df, fps, first_onset)[3]


def write_station(folder, protocol, recordings, metadata, exclusions=()):
    """Write *recordings* as a VisoPupil Station folder. Each recording is a
    dict: video, frames (the chosen MEYE output), fps, batch, version,
    timing [(onset, offset, onset_source, offset_source)], and optionally
    other (the version the station did not choose)."""
    raw_dir = os.path.join(folder, "raw")
    enh_dir = os.path.join(folder, "enhancement")
    os.makedirs(raw_dir)
    os.makedirs(enh_dir)
    manifest, timing, choice, provenance = [], [], [], []
    for rec in recordings:
        v, fps = rec["video"], rec["fps"]
        frames = _rounded(rec["frames"])
        frames.to_csv(os.path.join(raw_dir, f"{v}_raw.csv.gz"), index=False,
                      compression="gzip")
        first = rec["timing"][0][0]
        cov = _coverage(frames, fps, first)
        n = len(frames)
        manifest.append({
            "video": v, "file": f"{v}.mp4", "fps": fps, "width": 720,
            "height": 576, "n_frames_container": n, "n_frames_raw": n,
            "duration_s": round(n / fps, 2), "batch": rec["batch"],
            "version": rec["version"], "coverage_pct": cov,
            "first_onset_s": first, "meye_provenance": "synthetic"})
        for k, (on, off, son, soff) in enumerate(rec["timing"], start=1):
            timing.append({"video": v, "trial": k, "onset": on,
                           "offset": off, "onset_source": son,
                           "offset_source": soff, "onset_step": np.nan,
                           "offset_step": np.nan})
        other = rec.get("other")
        covs = {rec["version"]: cov}
        if other is not None:
            alt = "original" if rec["version"] == "clahe" else "clahe"
            covs[alt] = _coverage(_rounded(other), fps, first)
        c_o, c_c = covs.get("original", cov), covs.get("clahe", np.nan)
        delta = round(c_c - c_o, 2) if c_c == c_c else np.nan
        choice.append({"video": v, "coverage_original": c_o,
                       "coverage_clahe": c_c, "delta_pts": delta,
                       "chosen": rec["version"],
                       "reason": (f"+{delta:.1f} pts" if rec["version"]
                                  == "clahe" else "original only"),
                       "filter_version": FILTER_VERSION})
        for version in covs:
            provenance.append({"video": v, "version": version,
                               "runtime": "synthetic", "device": "none",
                               "app": "_fabricate_samples.py",
                               "created": "2026-10-02"})
    pd.DataFrame(manifest).to_csv(os.path.join(folder,
                                               "videos_manifest.csv"),
                                  index=False)
    pd.DataFrame(timing).to_csv(os.path.join(folder, "stimulus_timing.csv"),
                                index=False)
    pd.DataFrame(columns=["video", "onset_s", "offset_s", "onset_step",
                          "offset_step"]).to_csv(
        os.path.join(folder, "stimulus_timing_checks.csv"), index=False)
    pd.DataFrame(choice).to_csv(os.path.join(enh_dir,
                                             "enhancement_choice.csv"),
                                index=False)
    pd.DataFrame(provenance).to_csv(os.path.join(enh_dir,
                                                 "meye_provenance.csv"),
                                    index=False)
    with open(os.path.join(folder, "protocol.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"schema": "visopupil-protocol/1", "protocol": protocol,
                   "source": protocol["name"],
                   "exclusions": list(exclusions),
                   "notes": "synthetic demo project"}, fh, indent=2)
    with open(os.path.join(folder, "run_settings.json"), "w",
              encoding="utf-8") as fh:
        json.dump({"app": "synthetic demo (samples/_fabricate_samples.py)",
                   "protocol": protocol,
                   "coverage_filters": {"version": FILTER_VERSION},
                   "exclusions": list(exclusions)}, fh, indent=2)
    pd.DataFrame(metadata).to_csv(os.path.join(folder, "metadata.csv"),
                                  index=False)


def _edges(protocol, shift, visible=True):
    if not visible:
        return [(on, off, "nominal", "nominal")
                for on, off in protocol["trials"]]
    return [(round(on + shift, 3), round(off + shift, 3), "detected",
             "detected") for on, off in protocol["trials"]]


def make_light_colours(folder, rng):
    animals = [f"L0{i}" for i in range(1, 9)]
    genotype = {a: ("WT" if i < 4 else "KO") for i, a in enumerate(animals)}
    fps = {a: (25.0 if i in (0, 1, 4, 5) else 30.0)
           for i, a in enumerate(animals)}
    depth = {"uv": 0.40, "green": 0.58, "white": 0.64}
    stims = [tuple(t) for t in THESIS["trials"]]
    recs = []
    for a in animals:
        base = rng.uniform(850, 1100)
        a_eff = rng.normal(0, 0.03)
        for light in ("uv", "green", "white"):
            cr = depth[light] * (0.78 if genotype[a] == "KO" else 1.0) \
                + a_eff + rng.normal(0, 0.02)
            shift = 0.0 if light == "uv" else float(rng.uniform(-4, 5))
            kw = dict(duration=780, fps=fps[a], stims=stims, shift=shift,
                      seed=int(rng.integers(1e6)), baseline=base,
                      constriction=cr, tau_on=rng.uniform(2.0, 3.2),
                      tau_off=rng.uniform(16, 26),
                      trial_scale=(1.04, 1.0, 0.98))
            video = f"{a}_photomotor_{light}"
            if a == "L03" and light == "green":
                kw["dropouts"] = ((485 + shift, 530 + shift),)
            rec = {"video": video, "fps": fps[a],
                   "batch": f"720x576@{fps[a]:g}fps", "version": "original",
                   "timing": _edges(THESIS, shift, visible=light != "uv")}
            if a == "L06" and light == "uv":
                rec["frames"] = make_recording(**kw)
                rec["version"] = "clahe"
                kw["dropouts"] = ((120, 250), (560, 640))
                rec["other"] = make_recording(**kw)
            else:
                rec["frames"] = make_recording(**kw)
            recs.append(rec)
    meta = {"Mouse ID": animals, "Genotype": [genotype[a] for a in animals],
            "Sex": ["Female", "Male"] * 4}
    write_station(folder, THESIS, recs, meta)


def make_drug_combination(folder, rng):
    animals = [f"D0{i}" for i in range(1, 9)]
    missing = {("D02", "popper"), ("D05", "sildenafilandpopper"),
               ("D07", "sildenafil")}
    # Constriction per treatment and trial: popper acts mostly on the
    # first light; together the drugs do less than the sum of both.
    depth = {"control": (0.62, 0.62, 0.62),
             "sildenafil": (0.55, 0.55, 0.55),
             "popper": (0.26, 0.52, 0.56),
             "sildenafilandpopper": (0.40, 0.57, 0.59)}
    stims = [tuple(t) for t in THESIS["trials"]]
    recs = []
    for a in animals:
        base = rng.uniform(900, 1100)
        a_eff = rng.normal(0, 0.03)
        for treatment, trials in depth.items():
            if (a, treatment) in missing:
                continue
            ref = trials[1]
            scale = tuple((t + a_eff + rng.normal(0, 0.02)) / ref
                          for t in trials)
            frames = make_recording(duration=780, fps=30.0, stims=stims,
                                    seed=int(rng.integers(1e6)),
                                    baseline=base, constriction=ref,
                                    tau_on=rng.uniform(2.0, 3.2),
                                    tau_off=rng.uniform(16, 26),
                                    trial_scale=scale)
            recs.append({"video": f"{a}_{treatment}_photomotor_white",
                         "frames": frames, "fps": 30.0,
                         "batch": "720x576@30fps", "version": "original",
                         "timing": _edges(THESIS, 0.0, visible=False)})
    meta = {"Mouse ID": animals, "Genotype": ["WT"] * len(animals),
            "Sex": ["Female", "Male"] * (len(animals) // 2)}
    write_station(folder, THESIS, recs, meta)


def make_pilot(folder, rng):
    animals = [f"P0{i}" for i in range(1, 7)]
    stims = [tuple(t) for t in PILOT["trials"]]
    depth = {"control": (0.60, 0.60, 0.60), "popper": (0.30, 0.52, 0.55)}
    recs = []
    for a in animals:
        base = rng.uniform(900, 1100)
        a_eff = rng.normal(0, 0.03)
        for treatment, trials in depth.items():
            ref = trials[1]
            scale = tuple((t + a_eff + rng.normal(0, 0.02)) / ref
                          for t in trials)
            shift = float(rng.uniform(-3, 3))
            frames = make_recording(duration=845, fps=25.0, stims=stims,
                                    shift=shift,
                                    seed=int(rng.integers(1e6)),
                                    baseline=base, constriction=ref,
                                    tau_on=rng.uniform(2.0, 3.2),
                                    tau_off=rng.uniform(16, 26),
                                    trial_scale=scale)
            recs.append({"video": f"{a}_{treatment}_photomotor_white",
                         "frames": frames, "fps": 25.0,
                         "batch": "720x576@25fps", "version": "original",
                         "timing": _edges(PILOT, shift)})
    exclusions = [
        {"video": "P04_popper_photomotor_white", "trial": None,
         "reason": "the camera lost focus during the recording"},
        {"video": "P02_control_photomotor_white", "trial": 2,
         "reason": "the light failed during trial 2"},
    ]
    meta = {"Mouse ID": animals, "Genotype": ["WT"] * len(animals),
            "Sex": ["Female", "Male"] * (len(animals) // 2)}
    write_station(folder, PILOT, recs, meta, exclusions)


def _gui():
    spec = importlib.util.spec_from_file_location(
        "visopupil_gui", os.path.join(_APP, "VisoPupil GUI.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _check(out_project, failures, stage):
    log = os.path.join(out_project, "error.log")
    if failures or os.path.isfile(log):
        detail = open(log, encoding="utf-8").read()[-2000:] \
            if os.path.isfile(log) else ""
        raise RuntimeError(f"{stage} failed: {failures} {detail}")


def bake(gui, name, compare, animal_factor, by_trial=False):
    app = gui.VisoPupilApp()
    failures = []
    app._run_failed = failures.append
    app.root.withdraw()
    out_project = os.path.join(OUTPUT, name)
    try:
        app.data_var.set(os.path.join(DATA, name))
        app.output_var.set(OUTPUT)
        app.project_var.set(name)
        app._enter_mode("pupil")
        for i in range(len(app._flow)):
            app.step_index = i
            app._show_step()
        app.pupil_compare_cols = [compare] if compare else []
        app._show_step()
        app._do_run_pupil()
        _check(out_project, failures, "Pupil analysis")
        print(f"  {name}: pupil analysis {app._last_counts}")

        app._enter_mode("stats")
        app.by_trial_var.set(by_trial)
        app.step_index = app._flow.index("factors")
        app._show_step()
        if animal_factor:
            for side, i, var, _c in app._stats_factor_combos:
                if side == "between" and i == 0:
                    var.set(animal_factor)
            app._sync_factor_controls()
        app.step_index = app._flow.index("report")
        app._show_step()
        app._do_run_stats()
        _check(out_project, failures, "statistics")
        print(f"  {name}: statistics done")

        app._enter_mode("viz")
        app.step_index = app._flow.index("figures")
        app._show_step()
        for i, var, _c in app._viz_compare_combos:
            if i == 0:
                var.set(compare)
        app._sync_viz_controls()
        app._do_run_viz()
        _check(out_project, failures, "Plots")
        print(f"  {name}: plots done")
    finally:
        app.root.destroy()
    pre = os.path.join(out_project, "(1) Pupil analysis",
                       "(1) preprocessing")
    for name in os.listdir(pre):
        if name.endswith("_preprocessed.csv.gz"):
            os.remove(os.path.join(pre, name))
    for stray in ("VisoPupil analysis.visopupil.json",):
        path = os.path.join(out_project, stray)
        if os.path.isfile(path):
            os.remove(path)


BAKES = {
    "Demo Light Colours": dict(compare="Genotype", animal_factor="Genotype"),
    "Demo Drug Combination": dict(compare="Sex", animal_factor=None, by_trial=True),
    "Demo Pilot": dict(compare="Sex", animal_factor=None, by_trial=True),
}


def main(names=None):
    """Rewrite the data of every project (one random sequence runs through
    the three, so they are always generated together and identically),
    then bake every project, or only *names* given on the command line,
    deleting only the output that is rebuilt."""
    names = [n for n in (names or []) if n in BAKES] or list(BAKES)
    os.environ.setdefault("VISOSUITE_SETTINGS_DIR",
                          os.path.join(OUTPUT, ".settings"))
    shutil.rmtree(DATA, ignore_errors=True)
    os.makedirs(DATA)
    os.makedirs(OUTPUT, exist_ok=True)
    for name in names:
        shutil.rmtree(os.path.join(OUTPUT, name), ignore_errors=True)
    rng = np.random.default_rng(20260929)
    make_light_colours(os.path.join(DATA, "Demo Light Colours"), rng)
    make_drug_combination(os.path.join(DATA, "Demo Drug Combination"), rng)
    make_pilot(os.path.join(DATA, "Demo Pilot"), rng)
    gui = _gui()
    for name in names:
        spec = BAKES[name]
        bake(gui, name, spec["compare"], spec["animal_factor"],
             by_trial=spec.get("by_trial", False))
    shutil.rmtree(os.path.join(OUTPUT, ".settings"), ignore_errors=True)
    print("Done.")


if __name__ == "__main__":
    main(sys.argv[1:])
