"""Synthetic tables shared by the tests of the modules every VisoSuite
application carries (preprocessing, the analysis engines, run.py and the
report): a wide table with one row per subject and {level}_{metric}
measurement columns, and a helper that writes a table to a CSV file.
Identical in every application; imported by those test files so that
they do not depend on an application's conftest.py."""
import numpy as np
import pandas as pd
import pytest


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


@pytest.fixture
def synth_water_maze_report(rng):
    """A wide, one-row-per-animal water_maze_metrics_report.csv-shaped
    frame: 12 animals, Group = Control/Treated (n=6), two Stimulation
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
def write_csv(tmp_path):
    """Return a helper that dumps a DataFrame to a temp CSV and
    returns the path. Reduces boilerplate in per-test setups."""
    def _dump(df, name="data.csv"):
        p = tmp_path / name
        df.to_csv(p, index=False)
        return p
    return _dump
