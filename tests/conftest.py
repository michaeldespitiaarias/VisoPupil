"""
Global pytest fixtures + sys.path setup.

Every VisoPupil module lives under a domain sub-folder (stats/, viz/,
report/, helpers/, steps/timing/, steps/preprocessing/,
steps/intake/, steps/response/). None of them ship an
`__init__.py`, so tests prepend each domain to sys.path before
importing, here, once.
"""
from __future__ import annotations

import os
import sys
sys.dont_write_bytecode = True   # no __pycache__ from a test run; set
                                  # before the imports below create it.
# One BLAS thread per process, as the app sets it: must happen before
# NumPy loads (a mixed-model fit takes 17 s with three threads and 0.2 s
# with one on this kind of machine).
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")
os.environ.setdefault("MPLBACKEND", "Agg")

from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import pytest  # noqa: E402


VISO_ROOT = Path(__file__).resolve().parents[1]

# Domain folders to expose on sys.path — mirrors what the GUI does in
# its own bootstrap (`sys.path.insert` for each domain).
_DOMAINS = [
    "app",
    "helpers",
    "stats",
    "viz",
    "report",
    "steps/timing",
    "steps/preprocessing",
    "steps/intake",
    "steps/response",
]
for _d in _DOMAINS:
    _p = str(VISO_ROOT / _d)
    if _p not in sys.path:
        sys.path.insert(0, _p)


# ─────────────────────────────────────────────────────────────
#  Shared fixtures
# ─────────────────────────────────────────────────────────────

@pytest.fixture(autouse=True)
def _isolated_settings(tmp_path_factory, monkeypatch):
    """Keep the GUI's per-user settings (language, recent analyses) out
    of the real user folder, so a test run never changes them and a
    user's own language choice never changes what a test sees."""
    monkeypatch.setenv("VISOSUITE_SETTINGS_DIR",
                       str(tmp_path_factory.mktemp("settings")))


@pytest.fixture
def viso_root():
    """Absolute path to the VisoPupil repo root."""
    return VISO_ROOT


@pytest.fixture
def sample_data_dir(viso_root):
    """Path to samples/data/ shipped with the repo."""
    return viso_root / "samples" / "data"


@pytest.fixture
def sample_output_dir(viso_root):
    """Path to samples/output/ shipped with the repo (pre-baked)."""
    return viso_root / "samples" / "output"


@pytest.fixture
def rng():
    """Deterministic numpy random generator so every test that
    fabricates synthetic data is reproducible."""
    return np.random.default_rng(seed=42)


# Every Water Maze metric column — the exact literal names
# water_maze.py's own process_water_maze writes (see stage_families.py's
# own _STAGE_METRICS for the authoritative list, shared with
# Light Avoidance's own 7 locomotion metrics below).
_WM_METRICS = (
    "total_distance_cm", "mean_speed_cm_per_s", "p95_speed_cm_per_s",
    "speed_variability_cm_per_s", "freezing_duration_s",
    "freezing_bouts_count", "angular_velocity_deg_per_s",
    "thigmotaxis_duration_s", "center_duration_s", "quadrant_entropy",
    "roi1_latency_s", "roi1_revisits_count", "roi1_path_efficiency",
    "roi1_heading_error_deg", "mean_distance_to_roi1_cm",
    "roi2_latency_s", "roi2_revisits_count", "roi2_path_efficiency",
    "roi2_heading_error_deg", "mean_distance_to_roi2_cm", "escape",
)

# Light Avoidance's own metric set (7 shared locomotion metrics +
# 10 zone-specific ones).
_LA_METRICS = (
    "total_distance_cm", "mean_speed_cm_per_s", "p95_speed_cm_per_s",
    "speed_variability_cm_per_s", "freezing_duration_s",
    "freezing_bouts_count", "angular_velocity_deg_per_s",
    "time_in_dark_zone_s", "dark_zone_latency_s",
    "dark_zone_revisits_count", "mean_bout_duration_dark_zone_s",
    "time_in_light_zone_s", "light_zone_latency_s",
    "light_zone_revisits_count", "mean_bout_duration_light_zone_s",
    "transitions_count", "avoidance_index",
)


def _wm_stage_metrics(stage, rng, base_distance=100.0, base_escape=0.5):
    """One Stimulation stage's worth of the 21 Water Maze metric
    columns for one animal, internally plausible (bounded metrics
    clipped to their own real range) rather than independently random
    numbers that would never occur together in a real report."""
    return {
        f"{stage}_total_distance_cm": max(0.0, base_distance + rng.normal(0, 15)),
        f"{stage}_mean_speed_cm_per_s": max(0.0, 8.0 + rng.normal(0, 1.5)),
        f"{stage}_p95_speed_cm_per_s": max(0.0, 18.0 + rng.normal(0, 3)),
        f"{stage}_speed_variability_cm_per_s": max(0.0, 4.0 + rng.normal(0, 1)),
        f"{stage}_freezing_duration_s": max(0.0, 3.0 + rng.normal(0, 1)),
        f"{stage}_freezing_bouts_count": float(max(0, rng.integers(0, 4))),
        f"{stage}_angular_velocity_deg_per_s": max(0.0, 90.0 + rng.normal(0, 20)),
        f"{stage}_thigmotaxis_duration_s": max(0.0, 10.0 + rng.normal(0, 3)),
        f"{stage}_center_duration_s": max(0.0, 2.0 + rng.normal(0, 1)),
        f"{stage}_quadrant_entropy": float(np.clip(rng.normal(0.7, 0.1), 0, 1)),
        f"{stage}_roi1_latency_s": max(0.0, 5.0 + rng.normal(0, 2)),
        f"{stage}_roi1_revisits_count": float(max(0, rng.integers(0, 6))),
        f"{stage}_roi1_path_efficiency": float(np.clip(rng.normal(0.6, 0.15), 0, 1.5)),
        f"{stage}_roi1_heading_error_deg": max(0.0, 45.0 + rng.normal(0, 15)),
        f"{stage}_mean_distance_to_roi1_cm": max(0.0, 20.0 + rng.normal(0, 5)),
        f"{stage}_roi2_latency_s": max(0.0, 8.0 + rng.normal(0, 3)),
        f"{stage}_roi2_revisits_count": float(max(0, rng.integers(0, 4))),
        f"{stage}_roi2_path_efficiency": float(np.clip(rng.normal(0.5, 0.15), 0, 1.5)),
        f"{stage}_roi2_heading_error_deg": max(0.0, 50.0 + rng.normal(0, 15)),
        f"{stage}_mean_distance_to_roi2_cm": max(0.0, 25.0 + rng.normal(0, 6)),
        f"{stage}_escape": float(np.clip(base_escape + rng.normal(0, 0.15), 0, 1)),
    }


def _la_stage_metrics(stage, rng, avoidance=0.5):
    """One Stimulation stage's worth of the 17 Light Avoidance metric
    columns for one animal."""
    return {
        f"{stage}_total_distance_cm": max(0.0, 90.0 + rng.normal(0, 15)),
        f"{stage}_mean_speed_cm_per_s": max(0.0, 7.0 + rng.normal(0, 1.5)),
        f"{stage}_p95_speed_cm_per_s": max(0.0, 16.0 + rng.normal(0, 3)),
        f"{stage}_speed_variability_cm_per_s": max(0.0, 3.5 + rng.normal(0, 1)),
        f"{stage}_freezing_duration_s": max(0.0, 4.0 + rng.normal(0, 1.5)),
        f"{stage}_freezing_bouts_count": float(max(0, rng.integers(0, 5))),
        f"{stage}_angular_velocity_deg_per_s": max(0.0, 85.0 + rng.normal(0, 20)),
        f"{stage}_time_in_dark_zone_s": max(
            0.0, 60.0 * np.clip(avoidance + rng.normal(0, 0.1), 0, 1)),
        f"{stage}_dark_zone_latency_s": max(0.0, 4.0 + rng.normal(0, 2)),
        f"{stage}_dark_zone_revisits_count": float(max(0, rng.integers(0, 5))),
        f"{stage}_mean_bout_duration_dark_zone_s": max(0.0, 6.0 + rng.normal(0, 2)),
        f"{stage}_time_in_light_zone_s": max(
            0.0, 60.0 * np.clip(1 - avoidance + rng.normal(0, 0.1), 0, 1)),
        f"{stage}_light_zone_latency_s": max(0.0, 3.0 + rng.normal(0, 1.5)),
        f"{stage}_light_zone_revisits_count": float(max(0, rng.integers(0, 5))),
        f"{stage}_mean_bout_duration_light_zone_s": max(0.0, 5.0 + rng.normal(0, 2)),
        f"{stage}_transitions_count": float(max(0, rng.integers(2, 15))),
        f"{stage}_avoidance_index": float(np.clip(avoidance + rng.normal(0, 0.08), 0, 1)),
    }


@pytest.fixture
def synth_metrics_report(rng):
    """A wide, one-row-per-animal report whose column names the vendored
    engines' measure patterns recognise (they are VisoTrack's, kept
    byte-for-byte), for the engine tests: 12 animals, Group = Control/Treated (n=6), two Stimulation
    stages (training1, training2). Treated's own escape rate and
    total_distance drop from training1 to training2 (learning), while
    Control stays flat — a real Group x Stimulation interaction, the
    same shape a genuine repeated-measures Stimulation-family test
    should detect."""
    rows = []
    for i in range(12):
        group = "Control" if i < 6 else "Treated"
        gender = "Female" if i % 2 == 0 else "Male"
        rec = {"Mouse_ID": f"M{i:02d}", "Genotype": "WT",
              "Gender": gender, "Group": group}
        rec.update(_wm_stage_metrics(
            "training1", rng, base_distance=140.0, base_escape=0.3))
        if group == "Control":
            rec.update(_wm_stage_metrics(
                "training2", rng, base_distance=135.0, base_escape=0.35))
        else:
            rec.update(_wm_stage_metrics(
                "training2", rng, base_distance=70.0, base_escape=0.85))
        rows.append(rec)
    return pd.DataFrame(rows)


@pytest.fixture
def synth_light_avoidance_report(rng):
    """12 animals, Group = Control/Treated (n=6), two Stimulation
    stages (baseline, posttreatment). Treated's own avoidance_index
    rises from baseline to posttreatment; Control stays flat."""
    rows = []
    for i in range(12):
        group = "Control" if i < 6 else "Treated"
        gender = "Female" if i % 2 == 0 else "Male"
        rec = {"Mouse_ID": f"M{i:02d}", "Genotype": "WT",
              "Gender": gender, "Group": group}
        rec.update(_la_stage_metrics("baseline", rng, avoidance=0.45))
        if group == "Control":
            rec.update(_la_stage_metrics("posttreatment", rng, avoidance=0.48))
        else:
            rec.update(_la_stage_metrics("posttreatment", rng, avoidance=0.85))
        rows.append(rec)
    return pd.DataFrame(rows)


@pytest.fixture
def synth_water_maze_nested_report(rng):
    """12 animals, 4 litters x 3 pups, Genotype fixed at the litter
    level (litters 0-1 WT, litters 2-3 KO), two Stimulation stages
    (training1, training2) so stage_families.py's own family detection
    has a genuine repeated-measures ladder to find (a single-stage
    report has no family at all — nothing to test repeated measures
    over). Suits mixed_effects.py's own nested route (which only needs
    ONE stage's own columns, ordinary metadata-style) and
    stage_families.py's own _fit_nested_stage_model (which needs 2+)."""
    rows = []
    i = 0
    for litter in range(4):
        genotype = "WT" if litter < 2 else "KO"
        litter_offset = rng.normal(0, 8)
        for _pup in range(3):
            rec = {"Mouse_ID": f"L{litter}P{i}", "Litter": f"Litter_{litter}",
                  "Genotype": genotype, "Group": genotype}
            base = 100.0 if genotype == "WT" else 130.0
            rec.update(_wm_stage_metrics(
                "training1", rng,
                base_distance=base + litter_offset, base_escape=0.5))
            rec.update(_wm_stage_metrics(
                "training2", rng,
                base_distance=base + litter_offset + 10, base_escape=0.55))
            rows.append(rec)
            i += 1
    return pd.DataFrame(rows)


@pytest.fixture
def write_csv(tmp_path):
    """Return a helper that dumps a DataFrame to a temp CSV and
    returns the path. Reduces boilerplate in per-test setups."""
    def _dump(df, name="data.csv"):
        p = tmp_path / name
        df.to_csv(p, index=False)
        return p
    return _dump
