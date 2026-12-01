"""Packaging checks specific to VisoPupil."""
import ast
import os
import re

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_GUI = os.path.join(_ROOT, "app", "VisoPupil GUI.py")
_SPEC = os.path.join(_ROOT, "packaging", "build.spec")


def _gui_constant(name):
    with open(_GUI, encoding="utf-8") as fh:
        tree = ast.parse(fh.read())
    return next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign)
                and getattr(n.targets[0], "id", "") == name)


def test_gui_detection_defaults_match_the_engines():
    """Every default on the Detection step is the engine's own default,
    in the engine's units (a % field is a fraction there, a size-jump
    factor its inverse)."""
    import plr_metrics
    import pupil_preprocessing
    engine = {**pupil_preprocessing.DEFAULTS, **plr_metrics.DEFAULTS}
    for key, _label, default, kind, _sec, _unit in _gui_constant(
            "_DETECTION_FIELDS"):
        value = (default / 100.0 if kind == "pct" else
                 1.0 / default if kind == "inv" else default)
        assert key in engine, key
        assert abs(float(engine[key]) - float(value)) < 1e-9, key


def test_the_station_filters_are_the_engines_coverage_filters():
    """The fields locked on the Detection step are exactly the ones the
    inference station's coverage filters use."""
    filters = _gui_constant("_STATION_FILTERS")
    assert set(filters) == {"eye_score_min", "pupil_score_min",
                            "blink_score_max", "area_floor_frac",
                            "area_jump_thr", "centroid_jump_px",
                            "hampel_k", "hampel_window_s"}
