"""
VisoPupil — desktop front end.

The same anatomy as every VisoSuite application, so the suite reads as one
product: a start screen, then a sidebar that carries the app's identity,
Home, the three workflows with the steps of the open one, Open/Save
analysis, Help and the interface language; the page on the right, with
Back and Next in a footer under it. The class holds all state and its
bound `_do_run_*` methods, so tests and the sample-baking script can drive
it headlessly with no Tk event loop behind it.

Three modes, each a tone of VisoPupil amber (see theme.py):

    Pupil Analysis          Data, Protocol, Detection, Compare, then Run
    Statistical Analysis    Metadata, Design, Factors, Preprocessing, Report
    Plots                   Data, Figures

Pupil Analysis reads MEYE CSVs (per-frame pupil segmentation run
elsewhere; VisoPupil does everything after it):
  1. Data — the metadata table and the recordings found in the data folder,
     with each one's frame rate and batch (editable); names that do not
     follow the convention are listed, never skipped silently.
  2. Protocol — the timed segments (dark, light, recovery) with a live
     timeline, the analysis windows and whether measured stimulus times are
     used.
  3. Detection — every threshold of the cleaning and the metrics.
  4. Compare — Compare by and group colours, then Run: cleaning, per-trial
     metrics, outlier removal, the per-animal table, the group curves and
     the Pupil analysis report.

Statistical Analysis is the suite's five-step wizard on
pupil_metrics_report.csv (one row per animal), with Condition comparison:
every metric tested across the conditions each animal was recorded under,
and optionally across its trials, as repeated measures.
"""
from __future__ import annotations

import importlib
import json
import os
import re
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox

# Figures are only ever written to files; a GUI backend would try to open
# windows of its own (and cannot run off the main thread on macOS).
os.environ.setdefault("MPLBACKEND", "Agg")
# One BLAS thread per process. The work is parallel across processes
# already, and the mixed models solve many tiny systems where BLAS threads
# cost far more than they save (a fit measured 17 s with three threads and
# 0.2 s with one). Must be set before NumPy loads; worker processes inherit
# it.
for _var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):
    os.environ.setdefault(_var, "1")

_APP_DIR = os.path.dirname(os.path.abspath(__file__))
_ROOT_DIR = os.path.dirname(_APP_DIR)
if getattr(sys, "frozen", False):
    # Packaged build (PyInstaller): sibling source folders are bundled
    # into the executable, so every path resolves against its extraction
    # root instead of this file's location.
    _ROOT_DIR = sys._MEIPASS
    _APP_DIR = _ROOT_DIR
_SAMPLES_DATA_DIR = os.path.join(_ROOT_DIR, "samples", "data")
for _p in (_APP_DIR,
           os.path.join(_ROOT_DIR, "helpers"),
           os.path.join(_ROOT_DIR, "stats"),
           os.path.join(_ROOT_DIR, "viz"),
           os.path.join(_ROOT_DIR, "steps", "timing"),
           os.path.join(_ROOT_DIR, "steps", "preprocessing"),
           os.path.join(_ROOT_DIR, "steps", "intake"),
           os.path.join(_ROOT_DIR, "steps", "response"),
           os.path.join(_ROOT_DIR, "report")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from theme import (  # noqa: E402
    C_BORDER, C_DIVIDER, C_TEXT, WIN_H, WIN_H_MIN, WIN_W, _MODE_THEMES,
)
from design import (  # noqa: E402
    C_DANGER, C_APP_BG, C_BORDER_STRONG, C_SIDEBAR, C_SIDEBAR_HOVER, C_SUCCESS,
    C_SURFACE, C_SURFACE_ALT, C_TEXT_2, C_TEXT_3, C_WARN,
    CARD_PAD, CONTENT_MAX, CONTROL_H, F_BODY, F_BODY_B, F_CAPTION,
    F_DISPLAY, F_PAGE, F_SECTION, F_SMALL, F_SMALL_B, LABEL_W,
    SIDEBAR_W, SP_1, SP_2, SP_3, SP_4, SP_6, SP_8, WIN_MIN_W, mix,
)
from help_modal import show_help  # noqa: E402
from i18n import plural, set_language, tr, trf  # noqa: E402
from runtime_support import (  # noqa: E402
    provenance,
    apply_platform_scaling, bundled_examples, fit_to_screen,
    install_example, install_tk_error_handler, load_settings, open_path,
    recent_analyses, remember_recent, save_settings, set_window_icon,
    start_logging,
)
from widgets import (GradientProgressBar,  # noqa: E402
                     CheckBox, RadioButton, RoundedButton, RoundedCombobox,
                     RoundedEntry, ScrollFrame, SegmentedControl,
                     brand_mark, glyph, icon, set_accent, text_width)

from design import set_appearance  # noqa: E402
from widgets import (adapt_image, apply_window_appearance,  # noqa: E402
                     show_settings_dialog, watch_system_appearance)
from group_key import group_key  # noqa: E402

try:
    from PIL import Image, ImageDraw, ImageTk
    _PIL = True
except Exception:                                   # pragma: no cover
    _PIL = False


# ── Heavy libraries load on first use ────────────────────────────────────────
# pandas, SciPy, statsmodels and matplotlib take seconds to import. The
# window is shown first and these load in the background (see
# _warm_up_engines), so nothing waits for them unless a step needs them
# before the warm-up has finished.
class _LazyModule:
    def __init__(self, name):
        self._lazy_name = name

    def __getattr__(self, attr):
        return getattr(importlib.import_module(self._lazy_name), attr)


np = _LazyModule("numpy")
pd = _LazyModule("pandas")


def _lazy(module, attr):
    def call(*args, **kwargs):
        return getattr(importlib.import_module(module), attr)(*args, **kwargs)
    call.__name__ = attr
    call.__qualname__ = attr
    return call


find_metadata_path = _lazy("metadata_io", "find_metadata_path")
read_metadata_any = _lazy("metadata_io", "read_metadata_any")
normalize_id = _lazy("recording_id", "normalize_id")
intake = _lazy("contract", "intake")
timing_sources = _lazy("contract", "timing_sources")
unbalanced_animals = _lazy("contract", "unbalanced_animals")
find_station_folders = _lazy("contract", "find_station_folders")
recording_timing = _lazy("stim_timing", "recording_timing")
run_pupil_analysis = _lazy("pupil_pipeline", "run_pupil_analysis")
generate_report = _lazy("generate_report", "generate_report")
classify_columns = _lazy("preprocessing", "classify_columns")
process_preprocessing = _lazy("preprocessing", "process_preprocessing")
build_summary = _lazy("run", "build_summary")
run_analysis = _lazy("run", "run_analysis")
capture_output = _lazy("run", "capture_output")
record_not_analysed = _lazy("run", "record_not_analysed")
clear_previous_results = _lazy("run", "clear_previous_results")
family_progress_marker = _lazy("run", "family_progress_marker")
build_reports = _lazy("stats_report", "build_reports")
detect_condition_families = _lazy("condition_families",
                                  "detect_condition_families")
write_stats_workbook = _lazy("result_tables", "write_stats_workbook")
metric_columns = _lazy("condition_families", "metric_columns")
parse_condition_col = _lazy("condition_families", "parse_condition_col")
split_trial = _lazy("condition_families", "split_trial")
order_treatments = _lazy("video_name", "order_treatments")
complete_case_losses = _lazy("condition_families", "complete_case_losses")
family_columns = _lazy("condition_families", "family_columns")
varying_factors = _lazy("condition_families", "varying_factors")
process_condition_families = _lazy("condition_families",
                                   "process_condition_families")
process_plots_pupil = _lazy("plots_pupil", "process_plots_pupil")
safe_folder_name = _lazy("plots_pupil", "safe_folder_name")
treatment_long = _lazy("plots_pupil", "treatment_long")
table_treatments = _lazy("plots_pupil", "table_treatments")
treatment_names = _lazy("plots_pupil", "treatment_names")
# Treatment is named in the recordings' file names, not in the metadata,
# and varies within an animal: Compare by offers it as its own choice
# (condition_families.TREATMENT_COL).
_TREATMENT = "Treatment"

_WARM_MODULES = ("numpy", "pandas", "metadata_io", "recording_id",
                 "video_name", "stim_timing", "pupil_preprocessing",
                 "pupil_pipeline", "generate_report", "preprocessing", "run",
                 "stats_report", "condition_families", "plots_pupil")


def _warm_up_engines():
    for name in _WARM_MODULES:
        try:
            importlib.import_module(name)
        except Exception:                           # noqa: BLE001
            pass


def _design_error():
    return importlib.import_module("run").DesignError


def _autohide(bar, side, fill, before=None):
    """A scrollcommand that shows *bar* only while there is something to
    scroll. *before* is the scrolled widget, so the bar claims its edge
    ahead of it in the packing order."""
    def command(lo, hi):
        bar.set(lo, hi)
        need = not (float(lo) <= 0.0 and float(hi) >= 1.0)
        try:
            if need and not bar.winfo_ismapped():
                opts = {"before": before} if before is not None else {}
                bar.pack(side=side, fill=fill, **opts)
            elif not need and bar.winfo_ismapped():
                bar.pack_forget()
        except tk.TclError:
            pass
    return command


_icon_img = icon     # the name "icon" is also a parameter of _side_item


def _show_value(value):
    """How a column-picker value is shown: column names as they are, the
    "(none)" and "(auto-detect)" markers translated."""
    return tr(value) if value in ("(none)", "(auto-detect)") else value


APP_NAME = "VisoPupil"
APP_VERSION = "1.0.0"
TAGLINE = "Pupillary light reflex  ·  Reproducible reporting"
ANALYSIS_EXT = ".visopupil.json"

# The sidebar mark: a pupil response, dark baseline, constriction during
# the light, recovery.
_TRACK = [(0.12, 0.32), (0.34, 0.32), (0.42, 0.74), (0.58, 0.76),
          (0.66, 0.44), (0.88, 0.36)]
# Wrap margin for text indented under a form's label column: page and card
# padding on both sides, the label column, and the scrollbar.
_INDENTED = 2 * SP_8 + 2 * CARD_PAD + LABEL_W + 40
# Mode illustration on the Home cards: an icon tile, not a picture.
GLYPH_H = 44
GLYPH_W = 44
C_DISABLED_ICON = "#B5BCC6"

_MODE_TITLES = {"pupil": "Pupil analysis",
                "stats": "Statistical analysis",
                "viz": "Results visualization"}
_MODE_SUBTITLES = {
    "pupil": ("Clean MEYE pupil traces and measure every light response, "
              "per trial and per animal, with the group curves."),
    "stats": ("Compare conditions, trials and groups with the suite's "
              "designs, and report every decision."),
    "viz": ("Condition comparisons, heatmaps and group curves, as "
            "publication-ready figures."),
}
_MODE_FLOWS = {
    "pupil": ["recordings", "protocol", "detection", "compare"],
    "stats": ["metadata", "design", "factors", "preprocessing", "report"],
    "viz": ["data", "figures"],
}
# "recordings" (Pupil Analysis's own Data step) is deliberately not named
# "data": that key is Plots mode's first step, and step texts are looked up
# by step key alone.
_WIZARD_LABELS = {
    "recordings": "Data", "protocol": "Protocol", "detection": "Detection",
    "compare": "Compare",
    "metadata": "Metadata", "design": "Design", "factors": "Factors",
    "preprocessing": "Preprocessing", "report": "Report",
    "data": "Data", "figures": "Plots",
}
_STEP_INTRO = {
    "recordings": ("The VisoPupil Station folder(s) in Data folder: every "
                   "recording with its frame rate, batch and version from "
                   "the station's manifest, and the checks of what the "
                   "station wrote. Then the metadata naming each animal's "
                   "group."),
    "protocol": ("The protocol the station recorded in protocol.json, and "
                 "the exclusions with their reasons. The trial windows are "
                 "cut from it."),
    "detection": ("Every threshold used to clean the pupil trace and to "
                  "measure each response. The detection filters are the "
                  "station's own and stay locked unless you unlock them."),
    "compare": ("Pick the metadata columns that group and colour the "
                "animals in the curves and the report, optionally split the "
                "figures by another column, choose each group's colour, "
                "then run."),
    "metadata": ("This project's per-animal table, produced by Pupil "
                 "Analysis, loads automatically. Review the grouping "
                 "columns below and edit them if needed."),
    "design": ("Declare the experimental design. Everything downstream "
               "follows from what is chosen here."),
    "factors": ("Pick what defines the groups being compared, optionally "
                "split the analysis by another column, and set the baseline "
                "level."),
    "preprocessing": ("How the per-animal values are checked before the "
                      "tests."),
    "report": ("Choose which sections to include and the reference group "
               "for fold change. Nothing here changes the statistics."),
    "figures": ("Pick the columns that colour and group your figures, "
                "optionally split them by another column, then assign a "
                "colour to each group and run."),
    "data": ("This project's per-animal table, produced by Pupil Analysis, "
             "loads automatically. It is the same table Statistical "
             "Analysis's Metadata step uses."),
}
_AUTO = "(auto-detect)"
_NONE = "(none)"

# The Detection step: (setting, label, default, kind, section, unit). A
# "pct" value is shown in % and passed to the engine as a fraction.
_DETECTION_FIELDS = [
    ("eye_score_min", "Minimum eye score", 0.80, "float",
     "Detection confidence", ""),
    ("pupil_score_min", "Minimum pupil score", 0.50, "float",
     "Detection confidence", ""),
    ("blink_score_max", "Maximum blink score", 0.60, "float",
     "Detection confidence", ""),
    ("area_floor_frac", "Smallest plausible area", 10, "pct",
     "Corrections", "% of baseline"),
    ("area_jump_thr", "Largest size jump", 4, "inv",
     "Corrections", "× or ÷ the 11-frame median"),
    ("centroid_jump_px", "Largest centre jump", 8, "float", "Corrections",
     "px"),
    ("hampel_k", "Temporal filter threshold", 3.5, "float",
     "Temporal filter", "× MAD"),
    ("hampel_window_s", "Temporal filter window", 2, "float",
     "Temporal filter", "s"),
    ("interp_short_frames", "Short gap", 30, "int", "Gaps and signal",
     "frames"),
    ("d0_factor", "Largest plausible area", 1.3, "float", "Gaps and signal",
     "× dark 99th percentile"),
    ("kinetic_window_s", "Kinetic filter window", 1.0, "float",
     "Gaps and signal", "s"),
    ("min_coverage", "Minimum coverage", 80, "pct",
     "Trials", "% of frames detected, per window"),
    ("response_threshold", "Smallest response", 0.10, "float", "Trials",
     "constriction ratio"),
    ("min_valid_trials", "Minimum valid trials", 2,
     "int", "Trials", "per animal and condition"),
]
# The station's coverage filters: changing them breaks the agreement with
# the version the station chose between original and CLAHE with.
_STATION_FILTERS = ("eye_score_min", "pupil_score_min", "blink_score_max",
                    "area_floor_frac", "area_jump_thr", "centroid_jump_px",
                    "hampel_k", "hampel_window_s")
_OUTLIER_RULES = {"Tukey's fences (IQR × 1.5)": "iqr",
                  "Modified Z-score > 3.5": "modified_z",
                  "None": "none"}
_OUTLIER_RULES_DEFAULT = "Tukey's fences (IQR × 1.5)"
# What every reflex metric reads (plr_metrics.signal_column).
_REFLEX_SIGNALS = {"Pupil area": "area", "Pupil diameter": "diameter"}
_REFLEX_SIGNAL_DEFAULT = "Pupil area"

# How Condition comparison tests a metric across the conditions (and
# trials): (value, title, description).
_ALL_PAIRS = "Every pair"
_FAMILY_MODELS = [
    ("mixed", "Mixed model, random intercept per animal (recommended)",
     "Every animal enters with the values it has, so one that misses a "
     "recording, a valid trial or an outlier is not dropped. One test per "
     "factor and interaction, then pairwise comparisons, Holm-corrected. "
     "When the trials are compared, each recording also gets its own "
     "random intercept, so the treatment is tested between recordings and "
     "the trial within them."),
    ("anova", "Repeated-measures ANOVA, complete animals only",
     "The classical test (repeated-measures ANOVA). An animal without a "
     "value in every condition is left out of that metric's test."),
]
_DETECTION_HELP = {
    "Detection confidence": (
        "Frames MEYE is not confident about are not detections: the eye "
        "score says whether an eye is in view, the pupil score whether the "
        "pupil was found, the blink score whether the eye was closing."),
    "Corrections": (
        "Detections that cannot be a pupil are removed as well: too small "
        "against this recording's own baseline, a sudden jump in size "
        "against the neighbouring frames, or a sudden jump of the centre."),
    "Temporal filter": (
        "A Hampel filter on the major axis and the area removes isolated "
        "spikes: values further from the local median than this many "
        "robust standard deviations."),
    "Gaps and signal": (
        "Removed frames are interpolated linearly, short gaps first. "
        "Optionally, areas far above anything seen in the dark can be "
        "removed as well; this is off by default, because a sustained "
        "dilation after a light (a drug's effect) is real data. The kinetic "
        "filter smooths the area just enough for the response metrics, "
        "which all read it."),
    "Trials": (
        "A trial is analysed only when its pre and stimulus windows each "
        "hold at least this share of genuinely detected frames. Below the "
        "smallest response there is no constriction to time. The per-animal "
        "table needs this many valid trials per animal and condition. The "
        "reflex is measured on the pupil area or on its diameter (the major "
        "axis); on the diameter the smallest response is converted to its "
        "diameter equivalent, so that a 10 % constriction of the area is a "
        "5.1 % constriction of the diameter."),
}
# Okabe-Ito hues in the order that keeps every prefix most separable for
# deutan, protan and tritan vision (the same order as
# group_curves.GROUP_PALETTE): the default colours of new groups.
_GROUP_COLORS = ["#E69F00", "#882255", "#56B4E9", "#0072B2", "#D55E00",
                 "#009E73", "#CC79A7"]
# Full named-colour catalogue for the group-colour picker dialog.
_PALETTE_CATALOG = [
    ("Blue", "#0072B2"), ("Orange", "#E69F00"), ("Bluish green", "#009E73"),
    ("Reddish purple", "#CC79A7"), ("Vermilion", "#D55E00"),
    ("Sky blue", "#56B4E9"), ("Wine", "#882255"),
    ("Navy", "#000080"), ("Midnight blue", "#191970"),
    ("Royal blue", "#4169E1"), ("Dodger blue", "#1E90FF"),
    ("Steel blue", "#4682B4"), ("Cornflower blue", "#6495ED"),
    ("Deep sky blue", "#00BFFF"), ("Light sky blue", "#87CEFA"),
    ("Powder blue", "#B0E0E6"), ("Slate blue", "#6A5ACD"),
    ("Dark red", "#8B0000"), ("Firebrick", "#B22222"),
    ("Crimson", "#DC143C"), ("Red", "#E41A1C"),
    ("Tomato", "#FF6347"), ("Indian red", "#CD5C5C"),
    ("Light coral", "#F08080"), ("Light salmon", "#FFA07A"),
    ("Hot pink", "#FF69B4"), ("Deep pink", "#FF1493"),
    ("Magenta", "#FF00FF"), ("Dark green", "#006400"),
    ("Forest green", "#228B22"), ("Sea green", "#2E8B57"),
    ("Medium sea green", "#3CB371"), ("Lime green", "#32CD32"),
    ("Spring green", "#00FA9A"), ("Light green", "#90EE90"),
    ("Yellow-green", "#9ACD32"), ("Dark olive green", "#556B2F"),
    ("Olive drab", "#6B8E23"), ("Indigo", "#4B0082"),
    ("Purple", "#800080"), ("Blue-violet", "#8A2BE2"),
    ("Medium purple", "#9370DB"), ("Dark orchid", "#9932CC"),
    ("Orchid", "#DA70D6"), ("Plum", "#DDA0DD"),
    ("Thistle", "#D8BFD8"), ("Lavender-blush", "#C8A2C8"),
    ("Dark orange", "#FF8C00"), ("Orange", "#FFA500"),
    ("Coral", "#FF7F50"), ("Goldenrod", "#DAA520"),
    ("Gold", "#FFD700"), ("Khaki", "#F0E68C"),
    ("Sandy brown", "#F4A460"), ("Peru", "#CD853F"),
    ("Chocolate", "#D2691E"), ("Sienna", "#A0522D"),
    ("Saddle brown", "#8B4513"), ("Teal", "#008080"),
    ("Dark cyan", "#008B8B"), ("Light sea green", "#20B2AA"),
    ("Cadet blue", "#5F9EA0"), ("Medium turquoise", "#48D1CC"),
    ("Aquamarine", "#7FFFD4"), ("Pale turquoise", "#AFEEEE"),
]
_DESIGN_NAMES = {"between": "Between subjects", "within": "Within subjects",
                 "mixed": "Mixed", "nested": "Nested (random effect)"}
# Preprocessing settings, saved and restored as one block.
_PREP_VARS = ("missing_method", "mv_drop_pct", "outlier_detect",
              "outlier_handling", "outlier_pct_skip", "outlier_max_n",
              "transform", "zscore_threshold", "normality",
              "homoscedasticity", "alpha", "prep_mode")

# ── Statistical Analysis mode — constants ported from VisoStats' own GUI
# with wording adapted to VisoRhythm's own domain. Three is where the
# engine's own N-way modules stop.
_MAX_FACTORS = 3

_POSTHOC_ALL = "All pairwise comparisons"
_POSTHOC_REF = "Against a reference group (Dunnett)"

# (value, title, what it means in the user's own terms). Wording follows
# VisoTrace's/VisoStats' own, since a researcher moving between Viso apps
# should not have to re-learn the same four designs.
_DESIGN_OPTIONS = [
    ("between", "Between subjects",
     "Each animal belongs to one group only. Example: comparing WT "
     "against KO."),
    ("within", "Within subjects",
     "The same animal is measured across the compared conditions. "
     "Example: comparing a baseline session against a post-treatment "
     "session."),
    ("mixed", "Mixed",
     "Combines both. One factor varies between animals, another within. "
     "Example: WT vs KO (between) × baseline vs post-treatment "
     "(within)."),
    ("nested", "Nested (random effect)",
     "Animals share a higher grouping level whose variability is "
     "modelled as a random effect. Example: grouped into several "
     "litters, cages or cohorts."),
]

_MISSING = {
    "Leave missing": "none",
    "Group median / mode": "median",
    "Mean": "mean",
    "Interpolate": "interpolate",
    "Drop rows": "drop_rows",
}
_MISSING_DEFAULT = "Leave missing"

_OUTLIER_DETECT = {
    "IQR × 1.5":   ("iqr", 1.5),
    "IQR × 3.0":   ("iqr", 3.0),
    "Z-score":     ("zscore", None),
    "Modified Z":  ("modified_z", None),
    "None":        ("none", None),
}
_OUTLIER_HANDLING = {
    "Remove the value":          "remove",
    "Replace with group median": "median",
    "Interpolate":               "interpolate",
    "Drop row":                  "drop_row",
    "Keep and flag":             "flag",
}
_NORMALITY_TESTS = {"Auto (Shapiro / D'Agostino by n)": "auto", "None": "none"}
_HOMOSCEDASTICITY = {"Levene (median)": "levene", "None": "none"}
_TRANSFORMS = {
    "None": "none", "log(x + 1)": "log", "Square-root": "sqrt",
    "Box-Cox": "boxcox", "Yeo-Johnson": "yeojohnson",
    "Z-score standardize": "zscore", "Min-max normalize": "minmax",
}

# Help text under the FACTORS heading, one per design. The per-animal table
# is one row per animal, so no metadata column repeats per subject; the
# conditions each animal was recorded under are reached through Condition
# comparison instead.
_FACTORS_HELP = {
    "between": ("Each Compare by column is a between-subject grouping "
                "(e.g. Genotype, Group). Add up to two more for an N-way "
                "ANOVA with interactions."),
    "within":  ("A Within factor would need to repeat on the same animal, "
                "and no metadata column in the per-animal table does. Use "
                "Condition comparison below instead: it tests the "
                "treatments and lights each animal was recorded under."),
    "mixed":   ("The within side runs into the same wall as a Within "
                "design: no metadata column repeats per animal. Pick "
                "Between subjects and enable Condition comparison below to "
                "test a group factor together with the conditions in one "
                "model."),
    "nested":  ("Compare by columns define the fixed effects (up to "
                "three). The Random effect column (e.g. Litter, Cage, "
                "Cohort), picked on the Design step, is modelled as a "
                "random intercept."),
}

_BASELINE_WORDS = ("control", "wt", "wild type", "wild-type", "baseline",
                   "pre", "sham", "vehicle", "untreated", "naive", "day 0",
                   "d0", "t0")


def _guess_reference(levels):
    """The level that reads like a baseline, or the first one. Matching a
    whole level name rather than a substring: "Control" is a baseline,
    "Controlled release" is not."""
    for lvl in levels:
        if str(lvl).strip().lower() in _BASELINE_WORDS:
            return lvl
    for lvl in levels:
        low = str(lvl).strip().lower()
        if any(low.startswith(w) for w in _BASELINE_WORDS):
            return lvl
    return levels[0] if levels else ""


_REPORT_SECTIONS = [
    ("effect_matrix", "Effect matrix",
     "One cell per variable × term, shaded by |effect size|. The "
     "bird's-eye view of the whole study, showing where the signal "
     "is concentrated, and the one place interactions stay visible "
     "in a per-factor report."),
    ("significance_landscape", "Significance landscape",
     "Two volcano plots side by side: biological magnitude (log₂ "
     "fold change) and standardised effect size, both against the "
     "FDR-corrected q-value. Separates 'large' from 'reliable'."),
    ("effect_distribution", "Effect distribution",
     "Variables ranked by |effect| next to the distribution of all "
     "effects, split significant vs not. Answers whether this is a "
     "few-big-findings study or a many-small one."),
    ("effect_vs_n", "Sensitivity",
     "Each test's effect against the smallest effect it could "
     "detect with 80 % power, both as Cohen's f: says which "
     "non-significant results could not have seen a moderate effect."),
    ("family_coherence", "Family coherence",
     "For each measurement recorded across a series of levels, the "
     "fold change between two groups at every level: whether the "
     "effect keeps one direction across the series."),
    ("robustness", "Robustness of the significant hits",
     "P-curve plus the cumulative discovery curve. Whether the "
     "significant results look like genuine effects or like what "
     "noise alone would produce."),
    ("pairwise_effects", "Pairwise effects",
     "A forest plot of every pairwise comparison of a measurement: the "
     "effect size and its confidence interval (for the mixed models, d "
     "with the interval adjusted for the comparisons of its family)."),
]

# Rendered as plain text rather than a checkbox: a report without them
# would not document what it did.
_REPORT_ALWAYS = [
    ("Overview", "Sample sizes, how many measurements were tested and "
                 "how many moved, before and after correction."),
    ("Configuration", "Every setting that shaped the numbers, so the "
                      "analysis can be repeated exactly, collapsed by "
                      "default."),
]

# What Statistical Analysis does with the values before testing, and why.
# Pupil metrics arrive already screened per trial, so nothing is imputed or
# replaced here: replacing values with a group median shrinks the variance
# and inflates significance.
_AUTO_INTRO = ("The per-animal values arrive already cleaned by Pupil "
               "Analysis, so they are only checked before the tests. "
               "Switch to Advanced to change the checks.")
_AUTO_ROWS = [
    ("Outliers",
     "Already removed, per trial.",
     "Pupil Analysis removed outlying values within each condition × trial "
     "cell (Tukey's fences), leaving them empty rather than replacing them. "
     "Nothing is screened again here."),
    ("Missing values",
     "Left missing.",
     "A cell with fewer valid trials than the minimum stays empty, and that "
     "animal is left out of that comparison only. Nothing is imputed: an "
     "invented value would shrink the variance and inflate significance."),
    ("Normality test",
     "Auto: Shapiro-Wilk for n < 50, D'Agostino K² for n ≥ 50.",
     "Decides between the parametric test and its rank-based alternative "
     "for each measurement."),
    ("Homoscedasticity test",
     "Levene centred on the median.",
     "The most reliable equal-variance check on skewed data; unequal "
     "variances route to Welch's tests."),
    ("Transformation",
     "None.",
     "Values are tested on their own scale. A single-factor "
     "comparison switches to a non-parametric test (Mann-Whitney, "
     "Kruskal-Wallis) when a group fails normality; the mixed "
     "models check their residuals instead, and the report and "
     "stats_summary.csv say when a log or Box-Cox transform would "
     "suit a measurement better."),
]


def _hex_to_rgb(h):
    h = h.lstrip("#")
    return tuple(int(h[i:i + 2], 16) for i in (0, 2, 4))


def launch_gui():
    VisoPupilApp().run()


class VisoPupilApp:
    def __init__(self):
        self.root = tk.Tk()
        apply_platform_scaling(self.root)
        self.root.title(APP_NAME)
        fit_to_screen(self.root, WIN_W, WIN_H, WIN_MIN_W, WIN_H_MIN)
        set_window_icon(self.root, os.path.join(_ROOT_DIR, "assets"))
        install_tk_error_handler(self.root, APP_NAME)
        self._settings = load_settings(APP_NAME)
        set_appearance(self._settings.get("appearance", "system"))
        self.root.configure(bg=C_APP_BG)
        apply_window_appearance(self.root)
        watch_system_appearance(self.root, self._rebuild_ui)
        set_language(self._settings.get("language", "en"))
        self._view = "welcome"
        self._welcome = None
        self._analysis_path = None

        self.mode = None
        self.step_index = 0
        self.data_var = tk.StringVar()
        self.output_var = tk.StringVar()
        self.project_var = tk.StringVar()

        # ── Pupil Analysis state ──────────────────────────────────────
        self._data_status_var = tk.StringVar()
        # The Data folder the metadata path was found or chosen for: a
        # path from another Data folder belongs to another project.
        self._metadata_folder = None
        self._intake = None           # contract.intake of Data folder
        self._intake_key = None       # Data folder that intake read
        self._recordings: list[dict] = []   # recordings the intake accepted
        self.pre_s_var = tk.StringVar(value="60")
        self.post_s_var = tk.StringVar(value="60")
        self.use_timing_var = tk.BooleanVar(value=True)
        self.unlock_filters_var = tk.BooleanVar(value=False)
        self.detect_vars = {key: tk.StringVar(value=str(default))
                            for key, _l, default, _k, _sec, _suf
                            in _DETECTION_FIELDS}
        self.outlier_rule_var = tk.StringVar(value=_OUTLIER_RULES_DEFAULT)
        self.reflex_signal_var = tk.StringVar(value=_REFLEX_SIGNAL_DEFAULT)
        # Off by default: a sustained dilation after a light (a drug's
        # effect) can exceed anything seen in the dark and is real data.
        self.d0_enabled_var = tk.BooleanVar(value=False)
        # The grouping of the figures: up to three Compare-by columns,
        # an optional Split by, and the colours, {"_all": {group: hex}}
        # for one palette or {stratum: {group: hex}} for one per stratum.
        self.pupil_compare_cols: list[str] = []
        self.pupil_stratify_var = tk.StringVar(value=_NONE)
        self.pupil_share_palette_var = tk.BooleanVar(value=True)
        self.pupil_group_colors: dict = {}
        # Statistical Analysis and Plots start from the grouping chosen
        # earlier, once; after that they keep their own choices.
        self._stats_seeded = False
        self._viz_seeded = False
        self._metadata_cols: list[str] = []
        self._pupil_meta = None    # last-loaded metadata DataFrame

        # Metadata file — same editable-grid anatomy as VisoRhythm's own
        # Data step (Browse row + Add column/Remove last table), shown
        # on the Data step so Compare's own Compare-by/Split-by
        # dropdowns have something real to offer. Auto-detected the
        # first time the step is shown, unless the user already picked
        # a path.
        self.pupil_metadata_path_var = tk.StringVar()
        self._pupil_metadata_grid_cols: list[str] = []
        self._pupil_metadata_grid_rows: list[dict] = []
        self.pupil_metadata_path_var.trace_add(
            "write", lambda *_a: self._on_pupil_metadata_path_change())

        # ── Statistical Analysis state ────────────────────────────────
        # No file picker: _mode_blocker keeps this mode closed until the
        # per-animal table exists at its fixed path (_find_stats_source).
        self._stats_df = None                 # pd.DataFrame, working table
        self._stats_classification = {}       # classify_columns() output
        self._stats_source_path = None
        self._stats_meta_grid_cols: list[str] = []
        self._stats_meta_grid_rows: list[dict] = []
        self.design_type = tk.StringVar(value="between")
        self.posthoc_mode = tk.StringVar(value=_POSTHOC_ALL)
        self.random_col = tk.StringVar(value=_NONE)
        self.average_trials = tk.BooleanVar(value=False)
        self._stats_factor_combos = []        # [(side, i, var, combo), ...]
        self.compare_cols: list[str] = []
        self.within_cols: list[str] = []
        # Condition families detected from the per-animal table's
        # {condition}_{metric} column names (condition_families.py).
        self._condition_families: list = []
        self.test_conditions_var = tk.BooleanVar(value=True)
        # Treatment picked as a factor on the Factors step: an alias for
        # Condition comparison (it varies within an animal, so it is
        # tested across the conditions, never as a between-animal column).
        self.treatment_factor = False
        # Trial (1, 2, 3, ...) as a further within-animal factor, from the
        # per-trial columns of the per-animal table.
        self.by_trial_var = tk.BooleanVar(value=False)
        # How the conditions are tested: a mixed model with a random
        # intercept per animal (keeps animals that miss a condition or a
        # trial) or the complete-case repeated-measures ANOVA.
        self.family_model_var = tk.StringVar(value="mixed")
        self.primary_measures = []
        # The treatments' pairwise comparisons under the mixed model: every
        # pair, or each treatment against one (one family across lights and
        # trials).
        self.family_reference_var = tk.StringVar(value=_ALL_PAIRS)
        self.stats_stratify_var = tk.StringVar(value=_NONE)
        self.reference_group = tk.StringVar()
        self.prep_mode = tk.StringVar(value="auto")
        self.missing_method = tk.StringVar(value=_MISSING_DEFAULT)
        self.mv_drop_pct = tk.StringVar(value="30")
        self.outlier_detect = tk.StringVar(value="IQR × 1.5")
        self.zscore_threshold = tk.StringVar(value="3.0")
        self.outlier_handling = tk.StringVar(value="Remove the value")
        self.outlier_pct_skip = tk.StringVar(value="15")
        self.outlier_max_n = tk.StringVar(value="2")
        self.normality = tk.StringVar(value="Auto (Shapiro / D'Agostino by n)")
        self.homoscedasticity = tk.StringVar(value="Levene (median)")
        self.alpha = tk.StringVar(value="0.05")
        self.transform = tk.StringVar(value="None")
        self.report_reference = tk.StringVar()
        self.section_vars = {key: tk.BooleanVar(value=True)
                             for key, _t, _d in _REPORT_SECTIONS}

        # ── Results Visualization (Plots) state ─────────────────────────
        # Reads the same self._stats_df/_stats_classification/
        # _stats_source_path Statistical Analysis's own Metadata step
        # loads (see _page_viz_data's own docstring for why that is
        # deliberate, not an oversight) — nothing new to load here.
        self._viz_compare_combos = []          # [(i, var, combo), ...]
        self.viz_compare_cols: list[str] = []  # collected from the cascade
        self.viz_stratify_var = tk.StringVar(value=_NONE)
        # Model A (True, or no Split by column set) = one shared palette,
        # one dispatch call. Model B (False, with a Split by column) =
        # one independent palette per stratum level, one call each.
        self.viz_share_palette_var = tk.BooleanVar(value=True)
        self.viz_group_colors: dict = {}       # Model A: {"_all": {...}}
                                                # Model B: {stratum: {...}}
        # One checkbox per plot type, all on by default — a metric
        # family only ever produces the type(s) that actually apply to
        # its own shape regardless (see plots_pupil.py's own
        # process_plots_pupil docstring), so leaving all three on
        # is always safe, never redundant.
        self.viz_plot_types = {
            "lineplots": tk.BooleanVar(value=True),
            "barplots": tk.BooleanVar(value=True),
            "heatmaps": tk.BooleanVar(value=True),
            "curves": tk.BooleanVar(value=True),
            "dumbbells": tk.BooleanVar(value=False),
        }
        # Pairs of metrics a dumbbell joins (start -> end), per group and
        # condition or trial: plots_pupil.DEFAULT_DUMBBELL_PAIRS.
        self.viz_dumbbell_pairs = [["t50_s", "t90_s"],
                                   ["PIPR_early", "PIPR_sustained"]]

        self._running = False
        self._cancel_event = threading.Event()
        self._last_counts = {}
        self._pending_stats_table = None
        self._glyph_refs = {}
        self._start_btns = []
        self._mode_notes = {}
        self._fluid = []          # (widget, margin) for width-adaptive text
        self.report_path = None
        self.report_paths = []

        # A real user edit to Project must never be clobbered by a later
        # suggestion (e.g. Output folder being set after Project was
        # already typed by hand) — see _labeled_entry's own binding.
        self._project_name_edited = False

        for _v in (self.data_var, self.output_var, self.project_var):
            _v.trace_add("write", lambda *_a: self._sync_start_buttons())
        # Project suggestion needs BOTH folders (VisoStats' own
        # "{folder} results" convention) — fires reactively off either
        # one, not just Data folder.
        self.data_var.trace_add(
            "write", lambda *_a: self._suggest_project_name())
        self.output_var.trace_add(
            "write", lambda *_a: self._suggest_project_name())

        self._build_chrome()
        self.root.bind("<Configure>", self._on_resize)
        self.project_var.trace_add(
            "write", lambda *_a: self._refresh_sidebar_if_home())
        self._show_welcome()
        # The engines load while the user reads the start screen.
        threading.Thread(target=_warm_up_engines, daemon=True).start()

    # ── Persistent chrome ─────────────────────────────────────────────
    def _build_chrome(self):
        """Sidebar on the left (identity, workflows, steps, help and
        language), the page on the right, and a footer under the page with
        Back and Next. The footer is packed before the page body whenever
        it is shown, so it always owns its strip: a bottom-packed sibling
        added later can end up unmapped under macOS Tk."""
        self.sidebar = tk.Frame(self.root, bg=C_SIDEBAR, width=SIDEBAR_W)
        self.sidebar.pack(side="left", fill="y")
        self.sidebar.pack_propagate(False)
        tk.Frame(self.root, bg=C_BORDER, width=1).pack(side="left", fill="y")

        self.main = tk.Frame(self.root, bg=C_APP_BG)
        self.main.pack(side="left", fill="both", expand=True)

        self.nav_wrap = tk.Frame(self.main, bg=C_SURFACE)
        tk.Frame(self.nav_wrap, height=1, bg=C_BORDER).pack(fill="x")
        nav_row = tk.Frame(self.nav_wrap, bg=C_SURFACE)
        nav_row.pack(fill="x", padx=SP_8, pady=SP_3)
        self.next_btn = RoundedButton(nav_row, text=tr("Next"),
                                      command=self._next, variant="primary",
                                      min_width=120)
        self.next_btn.pack(side="right")
        self.back_btn = RoundedButton(nav_row, text=tr("Back"),
                                      command=self._back,
                                      variant="secondary", min_width=96)
        self.back_btn.pack(side="right", padx=(0, SP_2))
        self.cancel_btn = RoundedButton(nav_row, text=tr("Cancel"),
                                        command=self._cancel_run,
                                        variant="secondary", min_width=96)
        # Home lives in the sidebar; this button is kept for callers that
        # still reach for it but is never shown in the footer.
        self.home_btn = RoundedButton(nav_row, text=tr("Home"),
                                      command=self._show_home,
                                      variant="ghost")
        self._nav_msg = tk.Label(nav_row, text="", font=F_SMALL,
                                 fg=C_TEXT_3, bg=C_SURFACE, anchor="w",
                                 justify="left", width=1)
        self._nav_msg.pack(side="left", fill="x", expand=True,
                           padx=(0, SP_4))

        self.body = tk.Frame(self.main, bg=C_APP_BG)
        self.body.pack(fill="both", expand=True)

    def _theme(self):
        return _MODE_THEMES.get(self.mode or "home", _MODE_THEMES["home"])

    def _clear_body(self):
        self._fluid.clear()
        for w in self.body.winfo_children():
            w.destroy()

    def _content_width(self):
        w = self.main.winfo_width()
        if w <= 1:
            w = self.root.winfo_width() - SIDEBAR_W
        return max(400, w)

    def _fluid_label(self, parent, text, margin=140, **kw):
        """A label whose wrap length follows the page width, capped at a
        readable measure so a long paragraph never runs edge to edge.
        *margin* is everything beside the label on its row: page and card
        padding, plus the label column when it is indented under a form."""
        lbl = tk.Label(parent, text=text, justify="left", anchor="w", **kw)
        return self._make_fluid(lbl, margin)

    def _make_fluid(self, lbl, margin):
        self._fluid.append((lbl, margin))
        lbl.configure(wraplength=min(CONTENT_MAX,
                                     max(300, self._content_width() - margin)))
        return lbl

    def _on_resize(self, evt=None):
        if evt is not None and evt.widget is not self.root:
            return
        width = self._content_width()
        for lbl, margin in list(self._fluid):
            try:
                lbl.configure(wraplength=min(CONTENT_MAX,
                                             max(300, width - margin)))
            except tk.TclError:
                self._fluid.remove((lbl, margin))

    def _apply_nav_theme(self):
        """Point every accent-coloured control at the active mode's tone."""
        th = self._theme()
        set_accent(th)
        for btn in (self.next_btn, self.back_btn, self.cancel_btn,
                    self.home_btn):
            btn.configure(accent=th, bg=None, hover_bg=None, fg=None)

    # ── Header strip with the "?" control ─────────────────────────────
    def _page_header(self, parent, help_key=None, title=None):
        """Page title with the help button on its right, and the step's
        one-paragraph introduction under it."""
        top = tk.Frame(parent, bg=C_APP_BG)
        top.pack(fill="x", pady=(0, SP_1))
        label = title or _WIZARD_LABELS.get(help_key or "", "")
        tk.Label(top, text=tr(label), font=F_PAGE, fg=C_TEXT, bg=C_APP_BG,
                 anchor="w").pack(side="left")
        RoundedButton(top, text="?", variant="secondary", width=30,
                      min_width=30, padding=0,
                      command=lambda: self._show_help(help_key)).pack(
            side="right")
        intro = _STEP_INTRO.get(help_key, "")
        if intro:
            self._fluid_label(parent, tr(intro), margin=2 * SP_8 + 40,
                              font=F_BODY, bg=C_APP_BG,
                              fg=C_TEXT_2).pack(fill="x", anchor="w",
                                                pady=(0, SP_4))
        else:
            tk.Frame(parent, bg=C_APP_BG, height=SP_3).pack(fill="x")
        return top

    def _show_help(self, key):
        show_help(self.root, key or "home", self.mode)

    # ── Sidebar ───────────────────────────────────────────────────────
    def _render_sidebar(self):
        sb = self.sidebar
        for w in sb.winfo_children():
            w.destroy()
        th = self._theme()

        brand = tk.Frame(sb, bg=C_SIDEBAR)
        brand.pack(fill="x", padx=SP_4, pady=(SP_6, SP_2))
        mark = brand_mark(30, _MODE_THEMES["home"]["primary"], _TRACK)
        row = tk.Frame(brand, bg=C_SIDEBAR)
        row.pack(fill="x")
        if mark is not None:
            lbl = tk.Label(row, image=mark, bg=C_SIDEBAR, bd=0)
            lbl._img = mark
            lbl.pack(side="left", padx=(0, SP_2))
        tk.Label(row, text=APP_NAME, font=(F_BODY[0], 16, "bold"),
                 fg=C_TEXT, bg=C_SIDEBAR, anchor="w").pack(side="left")
        project = self.project_var.get().strip()
        tk.Label(brand, text=project or tr("No project yet"),
                 font=F_SMALL, fg=C_TEXT_2 if project else C_TEXT_3,
                 bg=C_SIDEBAR, anchor="w", justify="left",
                 wraplength=SIDEBAR_W - 2 * SP_4).pack(fill="x",
                                                      pady=(SP_2, 0))

        tk.Frame(sb, bg=C_BORDER, height=1).pack(fill="x", padx=SP_4,
                                                 pady=(SP_3, SP_3))

        nav = tk.Frame(sb, bg=C_SIDEBAR)
        nav.pack(fill="x", padx=SP_2)
        self._side_item(nav, tr("Home"), active=(self._view == "home"),
                        command=self._show_home, icon="home")
        tk.Label(nav, text=tr("WORKFLOWS"), font=F_CAPTION, fg=C_TEXT_3,
                 bg=C_SIDEBAR, anchor="w").pack(fill="x", padx=SP_3,
                                                pady=(SP_4, SP_1))
        for mode in _MODE_FLOWS:
            blocked = self._mode_blocker(mode)
            current = self.mode == mode and self._view in ("step", "run")
            self._side_item(
                nav, tr(_MODE_TITLES[mode]), active=current,
                command=(None if blocked else
                         (lambda m=mode: self._enter_mode(m))),
                enabled=not blocked, dot=_MODE_THEMES[mode]["primary"])
            if current:
                for i, step in enumerate(_MODE_FLOWS[mode]):
                    if self._view == "run" or i < self.step_index:
                        state = "done"
                    elif i == self.step_index:
                        state = "current"
                    else:
                        state = "todo"
                    cmd = None
                    if state == "done" and self._view == "step":
                        cmd = (lambda i=i: self._go_to_step(i))
                    self._side_step(nav, tr(_WIZARD_LABELS.get(step, step)),
                                    state, cmd, th)

        tk.Frame(sb, bg=C_SIDEBAR).pack(fill="both", expand=True)

        foot = tk.Frame(sb, bg=C_SIDEBAR)
        foot.pack(fill="x", padx=SP_2, pady=(0, SP_4))
        # Neither while a run is in progress: opening would swap the
        # settings under it, and saving would record a half-finished state.
        idle = not getattr(self, "_running", False)
        self._side_item(foot, tr("Open analysis…"),
                        command=self._open_analysis_dialog, icon="open",
                        enabled=idle)
        self._side_item(foot, tr("Save analysis…"),
                        command=self._save_analysis_dialog, icon="save",
                        enabled=idle and self._view in ("home", "step",
                                                        "run"))
        help_key = self._step if self._view == "step" else "home"
        self._side_item(foot, tr("Help"),
                        command=lambda k=help_key: self._show_help(k),
                        icon="help")
        self._side_item(foot, tr("Settings"), command=self._show_settings,
                        icon="settings")
        tk.Label(foot, text=f"v{APP_VERSION}", font=F_SMALL, fg=C_TEXT_3,
                 bg=C_SIDEBAR, anchor="w").pack(fill="x", padx=SP_3,
                                                pady=(SP_2, 0))

    def _side_item(self, parent, text, active=False, command=None,
                   enabled=True, icon=None, dot=None):
        th = self._theme()
        bg = th["subtle"] if active else C_SIDEBAR
        # No fixed height: a long name (a translation, a bold active item)
        # wraps onto a second line instead of being clipped.
        row = tk.Frame(parent, bg=bg, cursor="")
        row.pack(fill="x", pady=1)
        bar = tk.Frame(row, bg=th["accent"] if active else bg, width=3)
        bar.pack(side="left", fill="y")
        mark = None
        if icon or dot:
            colour = (C_DISABLED_ICON if not enabled else
                      (th["accent"] if active else C_TEXT_2))
            img = (glyph("dot", 18, dot if enabled else C_DISABLED_ICON)
                   if dot else _icon_img(icon, 18, colour))
            mark = tk.Label(row, image=img, bg=bg, bd=0)
            mark._img = img
            mark.pack(side="left", padx=(SP_2, 0))
        fg = C_TEXT if enabled else C_TEXT_3
        pad_l = SP_2 if mark else SP_3
        lbl = tk.Label(row, text=text, font=F_BODY_B if active else F_BODY,
                       fg=fg, bg=bg, anchor="w", justify="left",
                       wraplength=(SIDEBAR_W - 2 * SP_2 - 3 - pad_l - SP_2
                                   - (18 + SP_2 if mark else 0)))
        lbl.pack(side="left", fill="x", expand=True, padx=(pad_l, SP_2),
                 pady=6)
        widgets = [row, lbl, bar] + ([mark] if mark else [])
        if command and enabled:
            def enter(_e):
                if not active:
                    for w in widgets:
                        try:
                            w.configure(bg=C_SIDEBAR_HOVER)
                        except tk.TclError:
                            pass

            def leave(_e):
                if not active:
                    for w in widgets:
                        try:
                            w.configure(bg=bg)
                        except tk.TclError:
                            pass
            for w in widgets:
                w.bind("<Button-1>", lambda _e, c=command: c())
                w.bind("<Enter>", enter)
                w.bind("<Leave>", leave)
        return row

    def _side_step(self, parent, text, state, command, th):
        row = tk.Frame(parent, bg=C_SIDEBAR, height=28)
        row.pack(fill="x")
        row.pack_propagate(False)
        colour = C_BORDER_STRONG if state == "todo" else th["accent"]
        img = glyph({"done": "done", "current": "current"}.get(state, "todo"),
                    16, colour)
        mark = tk.Label(row, image=img, bg=C_SIDEBAR, bd=0)
        mark._img = img
        mark.pack(side="left", padx=(30, 0))
        fg = {"current": C_TEXT, "done": C_TEXT_2}.get(state, C_TEXT_3)
        font = F_BODY_B if state == "current" else F_BODY
        lbl = tk.Label(row, text=text, font=font, fg=fg, bg=C_SIDEBAR,
                       anchor="w")
        lbl.pack(side="left", padx=(SP_2, 0))
        if command:
            for w in (row, mark, lbl):
                w.bind("<Button-1>", lambda _e: command())
            lbl.bind("<Enter>", lambda _e: lbl.configure(fg=th["accent"]))
            lbl.bind("<Leave>", lambda _e: lbl.configure(fg=fg))

    def _go_to_step(self, index):
        """Sidebar navigation: backwards only, since a forward jump would
        skip the validation each step's Next performs."""
        if index < self.step_index:
            self.step_index = index
            self._show_step()

    def _show_settings(self):
        show_settings_dialog(self.root, self._set_language,
                             self._set_appearance,
                             reopen=self._show_settings)

    def _set_language(self, code):
        code = set_language(code)
        self._settings["language"] = code
        save_settings(APP_NAME, self._settings)
        self._rebuild_ui()

    def _set_appearance(self, mode):
        mode = set_appearance(mode)
        self._settings["appearance"] = mode
        save_settings(APP_NAME, self._settings)
        self._rebuild_ui()

    def _rebuild_ui(self):
        """Redraw the window in the language and appearance in force,
        on the page the user was on. Every page is built from the app's
        state, so nothing typed or chosen is lost and a run in progress
        keeps reporting to the redrawn page."""
        view = self._view
        for w in self.root.winfo_children():
            w.destroy()
        self._welcome = None
        self._fluid.clear()
        self.root.configure(bg=C_APP_BG)
        apply_window_appearance(self.root)
        self._build_chrome()
        if view == "home":
            self._show_home()
        elif view == "step" and self.mode:
            self._show_step()
        elif view == "run" and self.mode:
            set_accent(self._theme())
            self._apply_nav_theme()
            self._show_running()
            end = getattr(self, "_run_end", None)
            if not self._running and end:
                if end[0] == "done":
                    self._run_finished(end[1])
                else:
                    self._run_failed(end[1], notify=False)
        else:
            self._show_welcome()

    def _refresh_sidebar_if_home(self):
        if self._view == "home":
            self._render_sidebar()

    def _card(self, parent, bg=C_SURFACE):
        return tk.Frame(parent, bg=bg, highlightthickness=1,
                        highlightbackground=C_BORDER,
                        highlightcolor=C_BORDER)

    def _recent_row(self, parent, entry, bg):
        row = tk.Frame(parent, bg=bg)
        row.pack(fill="x", pady=1)
        name = tk.Label(row, text=entry.get("label") or
                        os.path.basename(entry["path"]),
                        font=F_BODY_B, fg=C_TEXT, bg=bg, anchor="w")
        name.pack(side="left")
        when = (entry.get("when") or "").replace("T", "  ")
        meta = tk.Label(row, text=when, font=F_SMALL, fg=C_TEXT_3, bg=bg,
                        anchor="w")
        meta.pack(side="left", padx=(SP_3, 0))
        th = self._theme()
        for w in (row, name, meta):
            w.bind("<Button-1>",
                   lambda _e, p=entry["path"]: self._open_analysis(p))
        name.bind("<Enter>", lambda _e: name.configure(fg=th["accent"]))
        name.bind("<Leave>", lambda _e: name.configure(fg=C_TEXT))
        return row

    # ── Welcome ───────────────────────────────────────────────────────
    def _show_welcome(self):
        """Start screen: the mark, one sentence, and the two ways in (a
        new project or a saved analysis), with recent analyses listed
        underneath when there are any."""
        self.mode = None
        self._view = "welcome"
        self._clear_body()
        self.nav_wrap.pack_forget()
        old = getattr(self, "_welcome", None)
        if old is not None:
            try:
                old.destroy()
            except tk.TclError:
                pass
        set_accent(_MODE_THEMES["home"])

        welcome = tk.Frame(self.root, bg=C_SURFACE)
        welcome.place(x=0, y=0, relwidth=1, relheight=1)
        welcome.lift()
        self._welcome = welcome

        corner = tk.Frame(welcome, bg=C_SURFACE)
        corner.place(relx=1.0, x=-SP_6, y=SP_6, anchor="ne")
        RoundedButton(corner, text=tr("Settings"), variant="secondary",
                      height=28, command=self._show_settings).pack(
            side="left", padx=(0, SP_2))
        RoundedButton(corner, text="?", variant="secondary", width=30,
                      min_width=30, padding=0, height=28,
                      command=lambda: self._show_help("welcome")).pack(
            side="left")

        inner = tk.Frame(welcome, bg=C_SURFACE)
        inner.place(relx=0.5, rely=0.46, anchor="center")

        logo_path = os.path.join(_ROOT_DIR, "assets", "VisoPupil_logo.png")
        placed = False
        if _PIL:
            try:
                pil = Image.open(logo_path).convert("RGBA")
                logo_w = 520
                pil = pil.resize((logo_w, int(logo_w * pil.height
                                              / max(1, pil.width))),
                                 Image.LANCZOS)
                photo = ImageTk.PhotoImage(adapt_image(pil))
                lbl = tk.Label(inner, image=photo, bg=C_SURFACE, bd=0)
                lbl._welcome_photo = photo
                lbl.pack(pady=(0, SP_2))
                placed = True
            except (FileNotFoundError, OSError):
                pass
        if not placed:
            tk.Label(inner, text=APP_NAME, font=F_DISPLAY, fg=C_TEXT,
                     bg=C_SURFACE).pack(pady=(0, SP_2))
        tk.Label(inner, text=tr(TAGLINE), font=F_BODY, fg=C_TEXT_2,
                 bg=C_SURFACE).pack()

        btns = tk.Frame(inner, bg=C_SURFACE)
        btns.pack(pady=(SP_6, 0))
        RoundedButton(btns, text=tr("Get started"), command=self._show_home,
                      variant="primary", min_width=150,
                      height=34).pack(side="left", padx=(0, SP_2))
        RoundedButton(btns, text=tr("Open analysis…"),
                      command=self._open_analysis_dialog,
                      variant="secondary", min_width=150,
                      height=34).pack(side="left")

        recents = recent_analyses(APP_NAME)[:4]
        if recents:
            box = tk.Frame(inner, bg=C_SURFACE)
            box.pack(fill="x", pady=(SP_8, 0))
            tk.Label(box, text=tr("RECENT ANALYSES"), font=F_CAPTION,
                     fg=C_TEXT_3, bg=C_SURFACE, anchor="w").pack(
                fill="x", pady=(0, SP_1))
            for r in recents:
                self._recent_row(box, r, C_SURFACE)

        tk.Label(welcome, text=f"{APP_NAME} {APP_VERSION}", font=F_SMALL,
                 fg=C_TEXT_3, bg=C_SURFACE).place(relx=0.5, rely=1.0,
                                                  y=-SP_4, anchor="s")

    # ── Home ──────────────────────────────────────────────────────────
    def _show_home(self):
        self.mode = None
        self._view = "home"
        old = getattr(self, "_welcome", None)
        if old is not None:
            try:
                old.destroy()
            except tk.TclError:
                pass
            self._welcome = None
        self._apply_nav_theme()
        self._clear_body()
        self.nav_wrap.pack_forget()
        self._render_sidebar()

        page = ScrollFrame(self.body, bg=C_APP_BG)
        page.pack(fill="both", expand=True)
        outer = tk.Frame(page.inner, bg=C_APP_BG)
        outer.pack(fill="both", expand=True, padx=SP_8, pady=(SP_6, SP_6))
        self._page_header(outer, help_key="home", title="Project")

        form = self._card(outer)
        form.pack(fill="x")
        inputs = tk.Frame(form, bg=C_SURFACE)
        inputs.pack(fill="x", padx=CARD_PAD, pady=(CARD_PAD, SP_2))
        self._labeled_entry(inputs, "Data folder", self.data_var, browse=True)
        self._labeled_entry(inputs, "Output folder", self.output_var,
                            browse=True)
        self._labeled_entry(inputs, "Project name", self.project_var)
        foot = tk.Frame(form, bg=C_SURFACE)
        foot.pack(fill="x", padx=CARD_PAD, pady=(0, CARD_PAD - SP_2))
        self._example_link(foot)

        tk.Label(outer, text=tr("Workflows"), font=F_SECTION, fg=C_TEXT,
                 bg=C_APP_BG, anchor="w").pack(fill="x", pady=(SP_6, SP_2))
        cards = tk.Frame(outer, bg=C_APP_BG)
        cards.pack(fill="x")
        self._start_btns = []
        self._mode_notes = {}
        for col, mode in enumerate(_MODE_FLOWS):
            cards.grid_columnconfigure(col, weight=1, uniform="modes")
            self._mode_card(cards, mode, col)
        # Catches the case where data_var was already set (e.g. by a
        # caller driving the app headlessly) before Home is first shown —
        # the trace on data_var only fires on a WRITE after this point.
        self._suggest_project_name()
        self._sync_start_buttons()

        recents = recent_analyses(APP_NAME)[:5]
        if recents:
            tk.Label(outer, text=tr("Recent analyses"), font=F_SECTION,
                     fg=C_TEXT, bg=C_APP_BG, anchor="w").pack(
                fill="x", pady=(SP_6, SP_2))
            box = self._card(outer)
            box.pack(fill="x")
            inner = tk.Frame(box, bg=C_SURFACE)
            inner.pack(fill="x", padx=CARD_PAD, pady=SP_3)
            for r in recents:
                self._recent_row(inner, r, C_SURFACE)

    def _suggest_project_name(self):
        """VisoStats' own convention: waits for BOTH Data
        folder and Output folder, then proposes "{data folder's own
        basename} results" — same wording VisoStats' own
        _suggest_folder_name uses. Project does not have to literally
        match a real data subfolder (circadian.py's own run() takes
        the already-loaded metadata directly instead of re-deriving
        data/{project}/ from this name — see run()'s own docstring), so
        there is nothing left tying the suggestion to a real folder on
        the data side. Never overwrites a value the user has actually
        typed (self._project_name_edited, set by _labeled_entry's own
        binding) or a previous suggestion still sitting there
        unmodified."""
        if self._project_name_edited:
            return
        if self.project_var.get().strip():
            return
        if not self.output_var.get().strip():
            return
        data_folder = self.data_var.get().strip()
        if not data_folder or not os.path.isdir(data_folder):
            return
        name = os.path.basename(data_folder.rstrip(os.sep))
        if name:
            self.project_var.set(f"{name} results")

    def _find_data_project_root(self):
        """The folder the project's files hang from: Data folder itself,
        a VisoPupil Station folder or a folder of them."""
        data_folder = self.data_var.get().strip()
        return data_folder if data_folder and os.path.isdir(data_folder) \
            else None

    def _folders_ready(self):
        return bool(self.data_var.get().strip()
                    and self.output_var.get().strip()
                    and self.project_var.get().strip())

    def _has_metrics_report(self):
        """Whether this project already has Pupil Analysis output: the gate
        for Statistical Analysis and Plots."""
        if not self._folders_ready():
            return False
        return os.path.isfile(os.path.join(self._response_dir(),
                                           "pupil_metrics_report.csv"))

    def _mode_blocker(self, mode):
        """Why *mode* cannot be started, or "" when it can. Shown under the
        card, so the card itself answers the question the disabled button
        raises."""
        if not self._folders_ready():
            return tr("Fill in the fields above to enable.")
        if mode == "pupil" and not find_station_folders(
                self.data_var.get().strip()):
            return tr("Data folder holds no VisoPupil Station folder "
                      "(raw/ and videos_manifest.csv).")
        if mode in ("stats", "viz") and not self._has_metrics_report():
            return tr("Run Pupil analysis first to produce data for "
                      "this mode.")
        return ""

    def _sync_start_buttons(self):
        for mode, btn in list(self._start_btns):
            blocked = self._mode_blocker(mode)
            try:
                btn.configure(state="disabled" if blocked else "normal")
            except tk.TclError:
                self._start_btns.remove((mode, btn))
            label = self._mode_notes.get(mode)
            if label is not None:
                try:
                    label.config(text=blocked or tr(_MODE_SUBTITLES[mode]),
                                 fg=C_TEXT_3 if blocked else C_TEXT_2)
                except tk.TclError:
                    pass
        if self._view == "home" and self.sidebar.winfo_children():
            # the sidebar lists the workflows too; keep their state in step
            self.root.after_idle(self._refresh_sidebar_if_home)

    def _labeled_entry(self, parent, label, var, browse=False):
        row = tk.Frame(parent, bg=C_SURFACE)
        row.pack(fill="x", pady=(0, SP_3))
        lab = tk.Frame(row, bg=C_SURFACE, width=150, height=CONTROL_H)
        lab.pack(side="left")
        lab.pack_propagate(False)
        tk.Label(lab, text=tr(label), font=F_BODY, bg=C_SURFACE, fg=C_TEXT,
                 anchor="w").pack(side="left", fill="y")
        if browse:
            RoundedButton(row, text=tr("Browse…"),
                          command=lambda v=var: self._browse(v),
                          variant="secondary").pack(side="right",
                                                    padx=(SP_2, 0))
        entry = RoundedEntry(row, textvariable=var,
                             show_end=var is not self.project_var)
        entry.pack(side="left", fill="x", expand=True)
        if var is self.project_var:
            def _mark_edited(_e=None):
                self._project_name_edited = True
            entry.entry.bind("<Key>", _mark_edited, add="+")

    def _browse(self, var):
        # Starts wherever *var* already points, then Data folder, then the
        # last folder picked in any session, so Browse never opens inside
        # an unrelated directory the OS happened to remember.
        start = var.get().strip()
        if not (start and os.path.isdir(start)):
            start = self.data_var.get().strip()
        if not (start and os.path.isdir(start)):
            start = self._settings.get("last_folder", "")
        folder = filedialog.askdirectory(
            title=tr("Choose a folder"),
            initialdir=start if start and os.path.isdir(start) else None)
        if folder:
            var.set(folder)
            self._settings["last_folder"] = os.path.dirname(folder)
            save_settings(APP_NAME, self._settings)

    # ── Mode cards ────────────────────────────────────────────────────
    def _mode_card(self, parent, mode, col):
        th = _MODE_THEMES[mode]
        card = self._card(parent)
        card.grid(row=0, column=col, sticky="nsew",
                  padx=(0 if col == 0 else SP_2, 0))
        inner = tk.Frame(card, bg=C_SURFACE)
        inner.pack(fill="both", expand=True, padx=CARD_PAD, pady=CARD_PAD)

        head = tk.Frame(inner, bg=C_SURFACE)
        head.pack(fill="x")
        tile = tk.Canvas(head, bg=C_SURFACE, bd=0, highlightthickness=0,
                         width=GLYPH_W, height=GLYPH_H)
        tile.pack(side="left", anchor="n")
        self._draw_mode_glyph(tile, mode, th["primary"])
        title = tk.Label(head, text=tr(_MODE_TITLES[mode]), font=F_SECTION,
                         bg=C_SURFACE, fg=C_TEXT, anchor="w",
                         justify="left")
        title.pack(side="left", fill="x", expand=True, padx=(SP_3, 0))
        title.bind("<Configure>",
                   lambda e, t=title: t.configure(
                       wraplength=max(80, e.width - 2)))

        sub = tk.Label(inner, text=tr(_MODE_SUBTITLES[mode]), font=F_SMALL,
                       bg=C_SURFACE, fg=C_TEXT_2, anchor="nw",
                       justify="left", height=5)
        sub.pack(fill="x", pady=(SP_3, SP_3))
        sub.bind("<Configure>",
                 lambda e, s=sub: s.configure(wraplength=max(120,
                                                             e.width - 4)))
        self._mode_notes[mode] = sub

        start = RoundedButton(inner, text=tr("Open"),
                              command=lambda m=mode: self._enter_mode(m),
                              variant="primary", min_width=96)
        start.configure(accent=th)
        start.pack(anchor="w")
        self._start_btns.append((mode, start))

    def _draw_mode_glyph(self, canvas, mode, colour):
        """Icon tile for a workflow: a rounded square in a light tint of the
        mode's tone with a simple line drawing in the tone itself, drawn at
        4x and downsampled so the edges stay smooth."""
        W, H = GLYPH_W, GLYPH_H
        if not _PIL:
            canvas.create_rectangle(0, 0, W, H, fill=mix(colour, "#FFFFFF",
                                                          0.88), outline="")
            return
        s = 4
        Ws, Hs = W * s, H * s
        bg = _hex_to_rgb(C_SURFACE)
        tint = _hex_to_rgb(mix(colour, "#FFFFFF", 0.88))
        ink = _hex_to_rgb(colour)
        img = Image.new("RGBA", (Ws, Hs), bg + (255,))
        d = ImageDraw.Draw(img)
        d.rounded_rectangle([0, 0, Ws - 1, Hs - 1], radius=10 * s,
                            fill=tint + (255,))
        lw = int(2.2 * s)
        if mode == "stats":
            base = int(0.74 * Hs)
            for x, top in ((0.30, 0.46), (0.50, 0.28), (0.70, 0.56)):
                cx = int(x * Ws)
                d.rounded_rectangle([cx - 3 * s, int(top * Hs), cx + 3 * s,
                                     base], radius=2 * s, fill=ink + (255,))
            d.line([(int(0.20 * Ws), base + 2 * s),
                    (int(0.80 * Ws), base + 2 * s)], fill=ink + (140,),
                   width=int(1.4 * s))
        elif mode == "viz":
            pts = [(0.22, 0.66), (0.40, 0.46), (0.58, 0.54), (0.78, 0.30)]
            xy = [(int(x * Ws), int(y * Hs)) for x, y in pts]
            d.line(xy, fill=ink + (255,), width=lw, joint="curve")
            r = 3 * s
            for x, y in xy:
                d.ellipse([x - r, y - r, x + r, y + r], fill=ink + (255,))
        else:
            # An eye: the iris and the pupil, with a light ray.
            cx, cy = int(0.54 * Ws), int(0.54 * Hs)
            r_iris, r_pupil = int(0.26 * Ws), int(0.12 * Ws)
            d.ellipse([cx - r_iris, cy - r_iris, cx + r_iris, cy + r_iris],
                      outline=ink + (255,), width=int(2.0 * s))
            d.ellipse([cx - r_pupil, cy - r_pupil, cx + r_pupil,
                       cy + r_pupil], fill=ink + (255,))
        img = img.resize((W, H), Image.LANCZOS)
        photo = ImageTk.PhotoImage(adapt_image(img))
        self._glyph_refs[id(canvas)] = photo
        canvas.create_image(0, 0, anchor="nw", image=photo)

    # ── Stepper ───────────────────────────────────────────────────────
    # ── Wizard ────────────────────────────────────────────────────────
    def _enter_mode(self, mode):
        blocked = self._mode_blocker(mode)
        if blocked:
            messagebox.showwarning(APP_NAME, tr(blocked))
            return
        self.mode = mode
        self.step_index = 0
        self._show_step()

    @property
    def _flow(self):
        return _MODE_FLOWS.get(self.mode, [])

    @property
    def _step(self):
        flow = self._flow
        return flow[self.step_index] if flow else None

    def _show_step(self):
        self._view = "step"
        old = getattr(self, "_welcome", None)
        if old is not None:
            try:
                old.destroy()
            except tk.TclError:
                pass
            self._welcome = None
        self._clear_body()
        self.nav_wrap.pack(fill="x", side="bottom", before=self.body)
        self._apply_nav_theme()
        self._render_sidebar()

        # Restore the footer after a run stripped it down.
        for b in (self.back_btn, self.next_btn, self.cancel_btn):
            b.pack_forget()
        self.next_btn.pack(side="right")
        self.back_btn.pack(side="right", padx=(0, SP_2))
        self.back_btn.configure(command=self._back, state="normal",
                                text=tr("Back"))

        outer = tk.Frame(self.body, bg=C_APP_BG)
        outer.pack(fill="both", expand=True, padx=SP_8, pady=(SP_6, 0))
        self._page_header(outer, help_key=self._step)

        builder = {"recordings": self._page_recordings,
                   "protocol": self._page_protocol,
                   "detection": self._page_detection,
                   "compare": self._page_compare,
                   "metadata": self._page_stats_metadata,
                   "design": self._page_stats_design,
                   "factors": self._page_stats_factors,
                   "preprocessing": self._page_stats_preprocessing,
                   "report": self._page_stats_report,
                   "data": self._page_viz_data,
                   "figures": self._page_viz_figures}.get(self._step)
        (builder or self._page_placeholder)(outer)
        self._refresh_next()
        self._on_resize()

    def _page_placeholder(self, parent):
        box = self._card(parent)
        box.pack(fill="both", expand=True, pady=(0, SP_2))
        inner = tk.Frame(box, bg=C_SURFACE)
        inner.place(relx=0.5, rely=0.5, anchor="center")
        tk.Label(inner, text=tr("Not built yet"), font=F_SECTION,
                 bg=C_SURFACE, fg=C_TEXT).pack()
        tk.Label(inner,
                 text=trf("The {step} step is still under construction.",
                          step=tr(_WIZARD_LABELS.get(self._step, ""))),
                 font=F_BODY, bg=C_SURFACE, fg=C_TEXT_2,
                 justify="center").pack(pady=(SP_2, 0))

    def _refresh_next(self):
        """Next is grey and inert until the current step is satisfied, so
        the wizard never accepts a click it is going to reject. On the
        terminal step it becomes the run trigger rather than vanishing, so
        the forward control is always in the same place."""
        ok, why = self._validate_step()
        last = self.step_index == len(self._flow) - 1
        run_label = {"pupil": "Run analysis",
                     "stats": "Run analysis",
                     "viz": "Generate plots"}.get(self.mode, "Run")
        try:
            self.next_btn.configure(
                text=tr(run_label if last else "Next"),
                state="normal" if ok else "disabled")
            # Say why the forward button is unavailable, next to it.
            self._nav_msg.configure(
                text=tr(why) if not ok else "",
                wraplength=max(200, self._content_width() - 360))
        except tk.TclError:
            pass

    def _back(self):
        if self.step_index > 0:
            self.step_index -= 1
            self._show_step()
        else:
            self._show_home()

    def _next(self):
        ok, why = self._validate_step()
        if not ok:
            messagebox.showwarning(APP_NAME, tr(why))
            return
        if self.step_index < len(self._flow) - 1:
            self.step_index += 1
            self._show_step()
        else:
            self._start_run()

    def _cancel_run(self):
        """While Pupil Analysis runs, stop it: the recordings still in the
        queue are dropped and nothing further is written. Otherwise (a
        finished run, or a statistics or plots run, which write files that
        must not be left half-written) return to the steps."""
        if self._running and self.mode == "pupil":
            self._cancel_event.set()
            try:
                self.status_lbl.config(text=tr("Cancelling…"))
                self.cancel_btn.configure(state="disabled")
            except (AttributeError, tk.TclError):
                pass
            return
        self._show_step()

    def _validate_step(self):
        step = self._step
        if step == "recordings":
            return self._validate_recordings()
        if step == "protocol":
            return self._validate_protocol()
        if step == "detection":
            return self._validate_detection()
        if step == "compare":
            return True, ""
        if step == "metadata":
            return self._validate_stats_metadata()
        if step == "design":
            return self._validate_design()
        if step == "factors":
            return self._validate_factors()
        if step == "preprocessing":
            return self._validate_preprocessing()
        if step == "figures":
            return self._validate_viz_figures()
        return True, ""

    # ── Pupil Analysis · Data ─────────────────────────────────────────
    def _refresh_recordings(self, force=False):
        """Read the station folder(s) under Data folder, once per folder
        (or again with *force*), and run the contract checks."""
        data_folder = self.data_var.get().strip()
        key = (data_folder, bool(self.use_timing_var.get()))
        if not force and self._intake is not None and \
                self._intake_key == key:
            return
        self._intake_key = key
        self._intake = None
        self._recordings = []
        if not data_folder or not os.path.isdir(data_folder):
            self._data_status_var.set(
                tr("Set Data folder on the Home page first."))
            return
        try:
            self._intake = intake(data_folder,
                                  use_detected=bool(self.use_timing_var
                                                    .get()))
        except Exception as exc:                        # noqa: BLE001
            self._data_status_var.set(trf("The folder could not be read: "
                                          "{error}", error=exc))
            return
        self._recordings = list(self._intake["recordings"])
        recs = self._recordings
        if not recs:
            self._data_status_var.set(tr(
                "No VisoPupil Station folder found: Data folder, or one of "
                "its subfolders, must hold raw/ and videos_manifest.csv."))
            return
        n_animals = len({r["mouse_id"] for r in recs})
        stations = self._intake["stations"]
        status = (plural(len(recs), "{n} recording", "{n} recordings")
                  + "  ·  " + plural(n_animals, "{n} animal", "{n} animals")
                  + "  ·  " + plural(len(stations), "{n} station folder",
                                     "{n} station folders"))
        n_excl = sum(bool(r["excluded_video"]) for r in recs)
        if n_excl:
            status += "  ·  " + plural(n_excl, "{n} excluded by the protocol",
                                       "{n} excluded by the protocol")
        self._data_status_var.set(status)

    def _page_recordings(self, parent):
        card = self._card_page(parent)
        if not self._folders_ready():
            self._fluid_label(
                card, tr("Set Data folder, Output folder and Project name "
                         "on the Home page first."),
                margin=2 * SP_8 + 2 * CARD_PAD + 40, font=F_SMALL,
                fg=C_WARN, bg=C_SURFACE).pack(fill="x", anchor="w",
                                              padx=CARD_PAD, pady=(SP_3, 0))
        self._refresh_recordings()
        self._section(card, "RECORDINGS",
                      "One raw MEYE CSV per recording, from the station's "
                      "raw/ folder. The frame rate, batch and version come "
                      "from its videos_manifest.csv, never from an "
                      "assumption; coverage is the share of genuinely "
                      "detected frames; timing says how the light edges "
                      "were found.")
        tk.Label(card, textvariable=self._data_status_var, font=F_BODY_B,
                 bg=C_SURFACE, fg=C_TEXT, anchor="w", justify="left",
                 wraplength=640).pack(fill="x", anchor="w", padx=CARD_PAD,
                                      pady=(0, SP_2))
        table = tk.Frame(card, bg=C_SURFACE)
        table.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))
        self._render_recordings_table(table)

        issues = (self._intake or {}).get("issues", [])
        self._section(card, "CHECKS",
                      "What VisoPupil checked in the station's output. A "
                      "red line stops the analysis; an amber one names a "
                      "recording left out or a setting to be aware of.")
        notes = self._recording_warnings()
        if not issues and not notes:
            tk.Label(card, text=tr("Every check passed."), font=F_SMALL,
                     fg=C_SUCCESS, bg=C_SURFACE, anchor="w").pack(
                fill="x", padx=CARD_PAD, pady=(0, SP_2))
        for issue in issues:
            where = " · ".join(p for p in (issue["folder"], issue["video"])
                               if p)
            text = (f"{where}: " if where else "") + tr(issue["message"])
            self._fluid_label(card, text,
                              margin=2 * SP_8 + 2 * CARD_PAD + 40,
                              font=F_SMALL,
                              fg=C_DANGER if issue["level"] == "block"
                              else C_WARN, bg=C_SURFACE).pack(
                fill="x", anchor="w", padx=CARD_PAD, pady=(0, 2))
        if notes:
            self._fluid_label(card, "\n".join(notes),
                              margin=2 * SP_8 + 2 * CARD_PAD + 40,
                              font=F_SMALL, fg=C_WARN, bg=C_SURFACE).pack(
                fill="x", anchor="w", padx=CARD_PAD, pady=(SP_1, 0))

        self._refresh_pupil_metadata_autodetect()
        self._section(card, "METADATA",
                      "The table naming each animal's group, with a Mouse "
                      "ID column matching the recording names. Compare by "
                      "offers its columns later on.")
        meta_row = tk.Frame(card, bg=C_SURFACE)
        meta_row.pack(fill="x", padx=CARD_PAD, pady=(0, SP_3))
        RoundedButton(meta_row, text=tr("Browse…"),
                      command=self._browse_pupil_metadata,
                      variant="secondary").pack(side="right", padx=(SP_2, 0))
        RoundedEntry(meta_row, textvariable=self.pupil_metadata_path_var,
                     show_end=True).pack(side="left", fill="x", expand=True)
        self._pupil_metadata_grid_wrap = tk.Frame(card, bg=C_SURFACE)
        self._pupil_metadata_grid_wrap.pack(fill="both", expand=True,
                                            padx=CARD_PAD,
                                            pady=(0, CARD_PAD))
        self._render_pupil_metadata_table(self._pupil_metadata_grid_wrap)

    def _render_recordings_table(self, parent):
        """The recordings as the station describes them, read-only."""
        for w in parent.winfo_children():
            w.destroy()
        if not self._recordings:
            return
        outer = tk.Frame(parent, bg=C_SURFACE, highlightthickness=1,
                         highlightbackground=C_BORDER)
        outer.pack(fill="x")
        area = tk.Frame(outer, bg=C_SURFACE,
                        height=min(260, 52 + 26 * len(self._recordings)))
        area.pack(fill="both", expand=True)
        area.pack_propagate(False)
        vbar = tk.Scrollbar(area, orient="vertical")
        hbar = tk.Scrollbar(area, orient="horizontal")
        canvas = tk.Canvas(area, bg=C_SURFACE, bd=0, highlightthickness=0)
        canvas.configure(yscrollcommand=_autohide(vbar, "right", "y",
                                                  before=canvas),
                         xscrollcommand=_autohide(hbar, "bottom", "x",
                                                  before=canvas))
        vbar.configure(command=canvas.yview)
        hbar.configure(command=canvas.xview)
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=C_SURFACE)
        canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>",
                   lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))

        def _wheel(event):
            try:
                step = -1 if event.delta > 0 else 1
                if abs(event.delta) >= 20:
                    step = int(-event.delta / 120)
                if event.state & 0x1:
                    canvas.xview_scroll(step, "units")
                else:
                    canvas.yview_scroll(step, "units")
            except tk.TclError:
                pass
        canvas.bind("<Enter>",
                    lambda _e: canvas.bind_all("<MouseWheel>", _wheel))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))
        heads = ("Recording", "Mouse ID", "Treatment", "Light", "fps",
                 "Batch", "Version", "Coverage", "Timing", "Excluded")
        for j, h in enumerate(heads):
            tk.Label(inner, text=tr(h), font=F_SMALL_B, fg=C_TEXT_2,
                     bg=C_SURFACE_ALT, anchor="w", padx=6, pady=4).grid(
                row=0, column=j, sticky="nsew")
        for i, rec in enumerate(self._recordings, start=1):
            srcs = {}
            for t in rec["timing"]:
                for edge in ("onset", "offset"):
                    src = str(t[f"{edge}_source"])
                    k = ("nominal" if src.startswith("nominal") else
                         "detected" if src == "video" else
                         src if src in ("detected", "paired") else
                         "derived")
                    srcs[k] = srcs.get(k, 0) + 1
            timing = ", ".join(f"{tr(k)} {v}" for k, v in srcs.items())
            # The reasons are on the Protocol step; the table says what.
            excl = tr("all") if rec["excluded_video"] else ", ".join(
                f"T{k}" for k in sorted(rec["excluded_trials"]))
            cov = rec.get("coverage_pct")
            cells = (rec["video"], rec["mouse_id"], rec["treatment"] or "—",
                     rec["light"], f"{rec['fps']:.2f}", rec["batch"] or "—",
                     rec["version"] or "—",
                     f"{cov:.1f} %" if cov == cov and cov is not None
                     else "—", timing, excl or "")
            for j, text in enumerate(cells):
                tk.Label(inner, text=text, font=F_SMALL,
                         fg=C_WARN if (j == 9 and text) else C_TEXT,
                         bg=C_SURFACE, anchor="w", padx=6).grid(
                    row=i, column=j, sticky="w")

    def _recording_warnings(self):
        """Animals missing a condition, and groups recorded unevenly across
        batches."""
        notes = []
        if not self._recordings:
            return notes
        missing = unbalanced_animals(self._recordings)
        if missing:
            notes.append(trf(
                "{n} animal(s) miss at least one condition ({animals}). "
                "The mixed model keeps them; a complete-case test leaves "
                "them out.", n=len(missing),
                animals=", ".join(missing[:8])))
        lookup = self._pupil_metadata_lookup()
        if lookup:
            unlisted = sorted({r["mouse_id"] for r in self._recordings
                               if normalize_id(r["mouse_id"]) not in lookup})
            if unlisted:
                notes.append(trf(
                    "{n} animal(s) have recordings but no row in the "
                    "metadata ({animals}). They are analysed, but have no "
                    "group, so every comparison between groups leaves "
                    "them out.", n=len(unlisted),
                    animals=", ".join(unlisted[:8])))
        cols = [c for c in self._resolved_pupil_compare_cols()
                if c != _TREATMENT] if self._pupil_meta is not None else []
        col = " · ".join(cols)
        if col and lookup:
            by_group = {}
            for r in self._recordings:
                g = self._pupil_group_of(
                    lookup.get(normalize_id(r["mouse_id"]), {}))
                if g:
                    by_group.setdefault(g, set()).add(r["batch"])
            batches = set().union(*by_group.values()) if by_group else set()
            uneven = sorted(g for g, b in by_group.items() if b != batches)
            if len(batches) > 1 and uneven:
                notes.append(trf(
                    "Batches are uneven across {col}: {groups} lack a batch "
                    "the others have. Batch is confounded with recording "
                    "date and resolution.", col=col,
                    groups=", ".join(uneven)))
        return notes

    def _validate_recordings(self):
        self._sync_pupil_metadata_grid_to_df()
        if self._intake is None:
            return False, "Set Data folder on the Home page first."
        block = next((i for i in self._intake["issues"]
                      if i["level"] == "block"), None)
        if block:
            return False, block["message"]
        if not any(not r["excluded_video"] for r in self._recordings):
            return False, "No recording can be analysed."
        return True, ""

    # ── Pupil Analysis · Protocol ─────────────────────────────────────
    _TIMELINE_H = 64

    def _protocol(self):
        return (self._intake or {}).get("protocol")

    def _page_protocol(self, parent):
        card = self._card_page(parent)
        self._refresh_recordings()
        proto = self._protocol()
        if not proto:
            tk.Label(card, text=tr("No protocol: check the Data step."),
                     font=F_BODY, fg=C_TEXT_2, bg=C_SURFACE).pack(
                anchor="w", padx=CARD_PAD, pady=CARD_PAD)
            return
        self._section(card, "PROTOCOL",
                      "Recorded by the station in protocol.json, and read "
                      "only: every number that depends on the protocol "
                      "(trial windows, alignment, figure axes) comes from "
                      "it.")
        label = proto.get("label") or proto.get("name") or ""
        tk.Label(card, text=f"{label}  ·  " + plural(
            len(proto["trials"]), "{n} trial", "{n} trials"),
                 font=F_BODY_B, fg=C_TEXT, bg=C_SURFACE, anchor="w").pack(
            fill="x", padx=CARD_PAD, pady=(0, SP_2))
        self._timeline = tk.Canvas(card, height=self._TIMELINE_H,
                                   bg=C_SURFACE, highlightthickness=0)
        self._timeline.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))
        self._timeline.bind("<Configure>", lambda _e: self._draw_timeline())
        grid = tk.Frame(card, bg=C_SURFACE)
        grid.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))
        for j, h in enumerate(("Trial", "Onset (s)", "Offset (s)",
                               "Light (s)")):
            tk.Label(grid, text=tr(h), font=F_SMALL_B, fg=C_TEXT_2,
                     bg=C_SURFACE, anchor="w", padx=6).grid(row=0, column=j,
                                                            sticky="w")
        for k, (on, off) in enumerate(proto["trials"], start=1):
            for j, text in enumerate((str(k), f"{on:g}", f"{off:g}",
                                      f"{off - on:g}")):
                tk.Label(grid, text=text, font=F_SMALL, fg=C_TEXT,
                         bg=C_SURFACE, anchor="w", padx=6).grid(
                    row=k, column=j, sticky="w")

        self._section(card, "EXCLUSIONS",
                      "Written by the experimenter before any analysis and "
                      "passed on by the station. An excluded video is not "
                      "analysed; an excluded trial keeps its row, marked, "
                      "and is masked in the curves. An exclusion is never "
                      "undone because the data look good.")
        excl = [(r["video"], None, r["excluded_video"])
                for r in self._recordings if r["excluded_video"]]
        excl += [(r["video"], k, why) for r in self._recordings
                 for k, why in sorted(r["excluded_trials"].items())]
        if not excl:
            tk.Label(card, text=tr("None."), font=F_SMALL, fg=C_TEXT_2,
                     bg=C_SURFACE, anchor="w").pack(fill="x", padx=CARD_PAD)
        for video, trial, why in excl:
            what = (trf("{video}, trial {k}", video=video, k=trial)
                    if trial else trf("{video}, whole recording",
                                      video=video))
            self._fluid_label(card, f"{what}: {why}",
                              margin=2 * SP_8 + 2 * CARD_PAD + 40,
                              font=F_SMALL, fg=C_TEXT, bg=C_SURFACE).pack(
                fill="x", anchor="w", padx=CARD_PAD)

        self._section(card, "WINDOWS",
                      "The pre window gives each trial's baseline; the post "
                      "window its recovery. Coverage is counted over each "
                      "window's full length, so a window cut short by the "
                      "end of a recording does not look complete.")
        self._entry_row(card, "Pre-stimulus window", self.pre_s_var, "s",
                        on_change=self._sync_protocol)
        self._entry_row(card, "Post-stimulus window", self.post_s_var, "s",
                        on_change=self._sync_protocol)

        self._section(card, "STIMULUS TIMES",
                      "The station measured each light's real onset and "
                      "offset from the video's brightness where it could; "
                      "the rest are the protocol's nominal times. The real "
                      "times drift by up to several seconds between "
                      "recordings.")
        CheckBox(card, text=tr("Use the station's measured times "
                               "(otherwise the nominal times only)"),
                 variable=self.use_timing_var,
                 command=lambda: (self._refresh_recordings(force=True),
                                  self._sync_protocol())).pack(
            anchor="w", padx=CARD_PAD, pady=(0, SP_1))
        self._protocol_warning = self._warning_label(card)
        self._protocol_warning.pack(fill="x", anchor="w", padx=CARD_PAD,
                                    pady=(SP_2, CARD_PAD))
        self._sync_protocol()

    def _draw_timeline(self):
        c = getattr(self, "_timeline", None)
        proto = self._protocol()
        if c is None or not proto:
            return
        try:
            c.delete("all")
            w = max(200, c.winfo_width())
        except tk.TclError:
            return
        try:
            post = float(self.post_s_var.get())
        except ValueError:
            post = 60.0
        trials = proto["trials"]
        total = max(trials[-1][1] + post,
                    float(proto.get("min_duration_s") or 0)) or 1.0
        left, right = 8, 34               # room for "0" and for "min"
        span = w - left - right
        top, bar = 8, 26

        def x_of(t):
            return left + t / total * span
        c.create_rectangle(x_of(0), top, x_of(total), top + bar,
                           fill="#3A3F4A", outline=C_SURFACE)
        for on, off in trials:
            c.create_rectangle(x_of(on), top, max(x_of(on) + 1, x_of(off)),
                               top + bar, fill="#F2C200", outline=C_SURFACE)
        step = 60.0 if total <= 1200 else 300.0
        label_every = 2 if total > 900 else 1
        t, i = 0.0, 0
        while t <= total + 1e-6:
            x = x_of(t)
            c.create_line(x, top + bar, x, top + bar + 4, fill=C_TEXT_3)
            if i % label_every == 0:
                c.create_text(x, top + bar + 14, text=f"{t / 60:g}",
                              font=F_SMALL, fill=C_TEXT_3)
            t += step
            i += 1
        c.create_text(w - 2, top + bar + 14, text=tr("min"), anchor="e",
                      font=F_SMALL, fill=C_TEXT_3)

    def _protocol_notes(self):
        """Warnings about the windows that do not stop the run."""
        proto = self._protocol()
        notes = []
        if not proto:
            return notes
        try:
            post = float(self.post_s_var.get())
        except ValueError:
            return notes
        trials = proto["trials"]
        for k, ((_on, off), nxt) in enumerate(
                zip(trials, trials[1:] + [None]), start=1):
            if nxt is not None and off + post > nxt[0] + 1e-6:
                notes.append(trf("Trial {k}'s post window reaches trial "
                                 "{n}'s onset.", k=k, n=k + 1))
        end = proto.get("min_duration_s")
        if end and trials[-1][1] + post > float(end) + 1e-6:
            notes.append(trf(
                "Trial {k}'s post window ends after the protocol's minimum "
                "duration ({end:g} s): its post metrics will be empty in "
                "most recordings.", k=len(trials), end=float(end)))
        return notes

    def _sync_protocol(self):
        self._draw_timeline()
        warn = getattr(self, "_protocol_warning", None)
        if warn is not None:
            ok, why = self._validate_protocol()
            text = tr(why) if not ok else "\n".join(self._protocol_notes())
            try:
                warn.config(text=text)
            except tk.TclError:
                pass
        self._refresh_next()

    def _validate_protocol(self):
        proto = self._protocol()
        if not proto:
            return False, "No protocol: check the Data step."
        try:
            pre = float(self.pre_s_var.get())
            post = float(self.post_s_var.get())
        except ValueError:
            return False, "The windows must be numbers of seconds."
        if pre <= 0 or post <= 0:
            return False, "The windows must be longer than 0 s."
        first = proto["trials"][0][0]
        if pre > first:
            return False, trf("The pre window ({pre:g} s) is longer than "
                              "the dark period before the first light "
                              "({dark:g} s).", pre=pre, dark=first)
        return True, ""

    # ── Pupil Analysis · Detection ────────────────────────────────────
    def _page_detection(self, parent):
        card = self._card_page(parent)
        self._section(card, "STATION FILTERS",
                      "Detection confidence, corrections and the temporal "
                      "filter are the inference station's own coverage "
                      "filters, the ones it chose between each video's "
                      "original and CLAHE versions with. They stay locked "
                      "so that both apply the same rules.")
        CheckBox(card, text=tr("Unlock the station filters"),
                 variable=self.unlock_filters_var,
                 command=lambda: self._show_step()).pack(
            anchor="w", padx=CARD_PAD, pady=(0, SP_1))
        if self.unlock_filters_var.get():
            self._fluid_label(
                card, tr("Unlocked: changed values no longer match the "
                         "filters the station chose each video's version "
                         "with, and the report says so."),
                margin=2 * SP_8 + 2 * CARD_PAD + 40, font=F_SMALL,
                fg=C_WARN, bg=C_SURFACE).pack(fill="x", anchor="w",
                                              padx=CARD_PAD)
        section = None
        locked = not self.unlock_filters_var.get()
        for key, label, _d, kind, sec, unit in _DETECTION_FIELDS:
            if sec != section:
                section = sec
                self._section(card, sec, _DETECTION_HELP.get(sec, ""))
            if key == "response_threshold":
                self._combo_row(card, "Reflex measured on",
                                self.reflex_signal_var, list(_REFLEX_SIGNALS),
                                translate=True)
            if key == "d0_factor":
                CheckBox(card, text=tr("Remove areas far above the dark "
                                       "phase"),
                         variable=self.d0_enabled_var).pack(
                    anchor="w", padx=CARD_PAD, pady=(SP_1, SP_1))
            if locked and key in _STATION_FILTERS:
                row = tk.Frame(card, bg=C_SURFACE)
                row.pack(fill="x", padx=CARD_PAD, pady=SP_1)
                self._form_label(row, label)
                tk.Label(row, text=f"{self.detect_vars[key].get()} "
                         f"{tr(unit)}".strip(), font=F_BODY, fg=C_TEXT_2,
                         bg=C_SURFACE).pack(side="left")
            else:
                self._entry_row(card, label, self.detect_vars[key],
                                tr(unit), on_change=self._sync_detection)
            if key == "min_valid_trials":
                self._section(card, "Outliers",
                              "Removed, never replaced: within each "
                              "light × treatment × trial cell holding at "
                              "least 5 values, a value outside the rule's "
                              "limits is left empty for that metric of "
                              "that trial only. When more than 15 % of a "
                              "cell is flagged, or more than 2 values in "
                              "a cell of 20 or fewer, nothing is removed "
                              "from it and the values are only listed.")
                self._combo_row(card, "Rule", self.outlier_rule_var,
                                list(_OUTLIER_RULES), translate=True)
        foot = tk.Frame(card, bg=C_SURFACE)
        foot.pack(fill="x", padx=CARD_PAD, pady=(SP_3, 0))
        RoundedButton(foot, text=tr("Restore defaults"),
                      command=self._restore_detection,
                      variant="ghost").pack(side="left")
        self._detection_warning = self._warning_label(card)
        self._detection_warning.pack(fill="x", anchor="w", padx=CARD_PAD,
                                     pady=(SP_2, CARD_PAD))
        self._sync_detection()

    def _restore_detection(self):
        for key, _l, default, _k, _s, _u in _DETECTION_FIELDS:
            self.detect_vars[key].set(str(default))
        self.outlier_rule_var.set(_OUTLIER_RULES_DEFAULT)
        self.reflex_signal_var.set(_REFLEX_SIGNAL_DEFAULT)
        self.d0_enabled_var.set(False)
        self.unlock_filters_var.set(False)
        if self._view == "step":
            self._show_step()

    def _sync_detection(self):
        warn = getattr(self, "_detection_warning", None)
        if warn is not None:
            ok, why = self._validate_detection()
            try:
                warn.config(text="" if ok else tr(why))
            except tk.TclError:
                pass
        self._refresh_next()

    def _validate_detection(self):
        for key, label, _d, kind, _s, _u in _DETECTION_FIELDS:
            raw = self.detect_vars[key].get().strip()
            try:
                val = int(raw) if kind == "int" else float(raw)
            except ValueError:
                return False, trf("{field} must be a number.",
                                  field=tr(label))
            if val < 0 or (kind == "pct" and val > 100) or \
                    (kind == "inv" and val <= 1):
                return False, trf("{field} is out of range.",
                                  field=tr(label))
        return True, ""

    def _filters_changed(self):
        """The station filters whose value differs from the default."""
        out = []
        for key, label, default, kind, _s, _u in _DETECTION_FIELDS:
            if key not in _STATION_FILTERS:
                continue
            try:
                val = float(self.detect_vars[key].get())
            except ValueError:
                continue
            if abs(val - float(default)) > 1e-12:
                out.append(label)
        return out

    def _pupil_settings(self):
        """Every threshold, in the engine's own units."""
        out = {}
        for key, _l, _d, kind, _s, _u in _DETECTION_FIELDS:
            raw = self.detect_vars[key].get().strip()
            val = int(raw) if kind == "int" else float(raw)
            out[key] = (val / 100.0 if kind == "pct" else
                        1.0 / val if kind == "inv" else val)
        out["outlier_rule"] = _OUTLIER_RULES.get(self.outlier_rule_var.get(),
                                                 "iqr")
        out["d0_enabled"] = bool(self.d0_enabled_var.get())
        out["reflex_signal"] = _REFLEX_SIGNALS.get(
            self.reflex_signal_var.get(), "area")
        out["pre_s"] = float(self.pre_s_var.get())
        out["post_s"] = float(self.post_s_var.get())
        return out

    # ── Step 3: Compare — grouping + colours, then Run ────────────────
    @staticmethod
    def _df_to_grid(df):
        """A DataFrame flattened to VisoStats'/VisoRhythm's own
        editable-table model: a plain list of column names and a list
        of {col: str} row dicts — see _render_pupil_metadata_table
        for why this is edited instead of the DataFrame itself."""
        cols = [str(c) for c in df.columns]
        rows = [{str(k): ("" if pd.isna(v) else str(v)) for k, v in rec.items()}
                for rec in df.to_dict("records")]
        return cols, rows

    def _browse_start_dir(self):
        """Where a Recordings-step file-picker dialog should open: the
        real project folder under Data folder if one can be found, else
        Data folder itself, else nothing (OS default). Without this,
        Browse inherits whatever directory the OS last remembered
        across the whole app, which usually reads as "Browse opens the
        wrong folder"."""
        root = self._find_data_project_root()
        if root:
            return root
        data_folder = self.data_var.get().strip()
        return data_folder if os.path.isdir(data_folder) else None

    def _browse_pupil_metadata(self):
        kw = {"title": tr("Choose the metadata file"),
              "filetypes": [(tr("Tables (CSV / Excel / TSV)"),
                             "*.csv *.xlsx *.xls *.txt"),
                            (tr("All files"), "*.*")]}
        start = self._browse_start_dir()
        if start:
            kw["initialdir"] = start
        path = filedialog.askopenfilename(**kw)
        if path:
            self._metadata_folder = self.data_var.get().strip()
            self.pupil_metadata_path_var.set(path)

    def _refresh_pupil_metadata_autodetect(self):
        """Use the metadata file the station folder or Data folder holds,
        unless one was already picked for this Data folder. A path found
        or picked for another Data folder is replaced: it describes
        another project's animals."""
        data_folder = self.data_var.get().strip()
        if self.pupil_metadata_path_var.get().strip() and \
                self._metadata_folder == data_folder:
            return
        self._metadata_folder = data_folder
        found = (self._intake or {}).get("metadata_path")
        if not found:
            data_folder = self.data_var.get().strip()
            try:
                found = find_metadata_path(data_folder) \
                    if data_folder else None
            except Exception:                         # noqa: BLE001
                found = None
        self.pupil_metadata_path_var.set(found or "")  # fires the trace

    def _load_pupil_metadata_path(self, path):
        """Load *path* as the metadata table and rebuild the editable
        grid from it. Clears everything on a missing/unreadable path
        rather than leaving a stale table from a previous project or
        file on screen."""
        self._pupil_meta = None
        self._metadata_cols = []
        self._pupil_metadata_grid_cols = []
        self._pupil_metadata_grid_rows = []
        if not path or not os.path.isfile(path):
            return
        try:
            meta = read_metadata_any(path)
        except Exception:
            return
        self._pupil_meta = meta
        id_col = next(
            (c for c in meta.columns
             if c.strip().lower() in ("mouse_id", "mouse id")), None)
        self._metadata_cols = [c for c in meta.columns if c != id_col]
        cols, rows = self._df_to_grid(meta)
        # Pin the sample identifier to column 0: _pupil_metadata_lookup
        # finds it by name, and the grid keeps column 0's header fixed so
        # it cannot be renamed by accident.
        if id_col and cols and cols[0] != id_col:
            cols.remove(id_col)
            cols.insert(0, id_col)
        self._pupil_metadata_grid_cols = cols
        self._pupil_metadata_grid_rows = rows

    def _on_pupil_metadata_path_change(self):
        """Bound once in __init__ — see the comment there — rather than
        re-bound every visit to the Recordings step."""
        self._load_pupil_metadata_path(
            self.pupil_metadata_path_var.get().strip())
        wrap = getattr(self, "_pupil_metadata_grid_wrap", None)
        if wrap is not None:
            try:
                if wrap.winfo_exists():
                    self._render_pupil_metadata_table(wrap)
            except tk.TclError:
                pass
        self._refresh_next()

    def _sync_pupil_metadata_grid_to_df(self):
        """Fold the editable grid's current state back into
        self._pupil_meta / self._metadata_cols — called before
        leaving the Recordings step (_validate_recordings) so the
        Compare step's Compare-by/Split-by dropdowns see any edits
        made here. A VisoPupil metadata file is ALL covariates, no
        measurement columns to set aside and rejoin, same as
        VisoRhythm's own _sync_metadata_grid_to_df."""
        if not self._pupil_metadata_grid_cols:
            self._pupil_meta = None
            self._metadata_cols = []
            return
        meta_df = pd.DataFrame(self._pupil_metadata_grid_rows,
                               columns=self._pupil_metadata_grid_cols)
        meta_df = meta_df.where(meta_df != "", None)
        self._pupil_meta = meta_df
        id_col = next(
            (c for c in meta_df.columns
             if c.strip().lower() in ("mouse_id", "mouse id")), None)
        self._metadata_cols = [c for c in meta_df.columns if c != id_col]

    def _render_pupil_metadata_table(self, parent):
        """The metadata table as an editable grid. Column 0 (the sample
        identifier) keeps its header fixed, since the engines look it up
        by that literal name."""
        self._render_grid(
            parent, self._pupil_metadata_grid_cols,
            self._pupil_metadata_grid_rows,
            self._pupil_metadata_grid_add_column,
            self._pupil_metadata_grid_remove_last_column,
            "Point VisoPupil at a metadata file above.")

    def _pupil_metadata_grid_add_column(self):
        if not self._pupil_metadata_grid_cols:
            return
        new_col = f"Var{len(self._pupil_metadata_grid_cols)}"
        self._pupil_metadata_grid_cols.append(new_col)
        for row in self._pupil_metadata_grid_rows:
            row[new_col] = ""
        self._render_pupil_metadata_table(self._pupil_metadata_grid_wrap)

    def _pupil_metadata_grid_remove_last_column(self):
        if len(self._pupil_metadata_grid_cols) <= 1:
            return
        last = self._pupil_metadata_grid_cols.pop()
        for row in self._pupil_metadata_grid_rows:
            row.pop(last, None)
        self._render_pupil_metadata_table(self._pupil_metadata_grid_wrap)

    def _pupil_metadata_lookup(self):
        """{mouse id: {column: value}} from the metadata table as edited on
        the Data step, keyed by normalize_id so an identifier differing
        from the recording name only by case, spaces or a float round
        trip still matches. Passed to run_pupil_analysis."""
        if self._pupil_meta is None:
            return {}
        meta = self._pupil_meta.copy()
        meta.columns = [str(c).strip() for c in meta.columns]
        if not len(meta.columns):
            return {}
        id_col = next(
            (c for c in meta.columns
             if c.strip().lower() in ("mouse_id", "mouse id")),
            meta.columns[0])
        rest = [c for c in meta.columns if c != id_col]
        ids = [normalize_id(v) for v in meta[id_col].tolist()]
        records = meta[rest].to_dict(orient="records")
        return dict(zip(ids, records))

    def _recording_treatments(self):
        """The treatments the recordings' file names give, in order."""
        return list(dict.fromkeys(r["treatment"] for r in self._recordings
                                  if r.get("treatment")))

    def _treatment_choice_offered(self):
        """Treatment is offered as Compare by when the recordings name two
        or more treatments and the metadata has no Treatment column of its
        own (which would then be the between-animal one)."""
        meta = [c.strip().lower() for c in self._metadata_cols]
        return len(self._recording_treatments()) >= 2 and \
            _TREATMENT.lower() not in meta

    # ── Scrollable single-tile + titled-subsection anatomy, ported from
    # VisoRhythm's own _card_page/_section verbatim (the same shape its
    # Design/Factors/Preprocessing pages already use) ──────────────────
    def _card_page(self, parent):
        """A scrolling page holding one white card; sections go inside the
        card, separated by hairlines."""
        page = ScrollFrame(parent, bg=C_APP_BG)
        page.pack(fill="both", expand=True)
        card = self._card(page.inner)
        card.pack(fill="x", pady=(0, SP_6))
        card._is_card = True
        card._page_wrap = page
        tk.Frame(card, bg=C_SURFACE, height=SP_1).pack(fill="x")
        return card

    def _section(self, card, title, help_text=""):
        """A section heading, with its explanation under it. Sections after
        the first in the same card are separated by a hairline."""
        bg = card.cget("bg")
        followed = getattr(card, "_has_section", False) or \
            not getattr(card, "_is_card", False)
        card._has_section = True
        if followed:
            tk.Frame(card, bg=C_DIVIDER, height=1).pack(
                fill="x", padx=CARD_PAD, pady=(SP_4, 0))
        heading = self._heading_case(title)
        page_title = _WIZARD_LABELS.get(self._step or "", "")
        if followed or heading != page_title:
            tk.Label(card, text=tr(heading), font=F_SECTION,
                     fg=C_TEXT, bg=bg, anchor="w").pack(
                anchor="w", padx=CARD_PAD, pady=(SP_4, SP_1))
        else:
            tk.Frame(card, bg=bg, height=SP_3).pack(fill="x")
        lbl = None
        if help_text:
            lbl = self._fluid_label(card, tr(help_text),
                                    margin=2 * SP_8 + 2 * CARD_PAD + 40,
                                    font=F_SMALL, fg=C_TEXT_2, bg=bg)
            lbl.pack(anchor="w", fill="x", padx=CARD_PAD, pady=(0, SP_3))
        else:
            tk.Frame(card, bg=bg, height=SP_1).pack(fill="x")
        return lbl

    @staticmethod
    def _heading_case(title):
        """Section titles were written in capitals; show them in sentence
        case, which reads as a heading rather than as a shout."""
        if title.isupper():
            return title[0] + title[1:].lower()
        return title

    def _form_label(self, row, text, width=LABEL_W):
        box = tk.Frame(row, bg=row.cget("bg"), width=width, height=CONTROL_H)
        box.pack(side="left", anchor="n")
        box.pack_propagate(False)
        tk.Label(box, text=tr(text), font=F_BODY, fg=C_TEXT,
                 bg=row.cget("bg"), anchor="w").pack(side="left", fill="y")
        return box

    def _warning_label(self, parent, margin=160):
        """Why the step cannot continue yet, in the warning colour."""
        return self._fluid_label(parent, "", margin=margin, font=F_SMALL,
                                 bg=parent.cget("bg"), fg=C_WARN)

    def _dialog(self, title, width, height, min_size=None, heading=None):
        """A modal dialog centred on the window: heading, a body frame to
        fill, and a footer whose buttons sit on the right. Returns
        (dialog, body, footer)."""
        dlg = tk.Toplevel(self.root)
        dlg.title(tr(title))
        dlg.configure(bg=C_SURFACE)
        dlg.transient(self.root)
        try:
            self.root.update_idletasks()
            x = self.root.winfo_rootx() + (self.root.winfo_width() - width) // 2
            y = max(20, self.root.winfo_rooty()
                    + (self.root.winfo_height() - height) // 3)
            dlg.geometry(f"{width}x{height}+{x}+{y}")
            if min_size:
                dlg.minsize(*min_size)
        except tk.TclError:
            dlg.geometry(f"{width}x{height}")
        dlg.grab_set()
        tk.Label(dlg, text=tr(heading or title), font=F_SECTION, fg=C_TEXT,
                 bg=C_SURFACE, anchor="w").pack(fill="x", padx=SP_6,
                                                pady=(SP_6, SP_2))
        footer = tk.Frame(dlg, bg=C_SURFACE)
        footer.pack(side="bottom", fill="x", padx=SP_6, pady=(SP_3, SP_4))
        tk.Frame(dlg, bg=C_DIVIDER, height=1).pack(side="bottom", fill="x")
        body = tk.Frame(dlg, bg=C_SURFACE)
        body.pack(fill="both", expand=True, padx=SP_6)
        dlg.bind("<Escape>", lambda _e: dlg.destroy())
        return dlg, body, footer

    def _dialog_buttons(self, footer, primary_text, primary_cmd,
                        cancel_cmd, cancel_text="Cancel"):
        RoundedButton(footer, text=tr(primary_text), command=primary_cmd,
                      variant="primary", min_width=96).pack(side="right")
        RoundedButton(footer, text=tr(cancel_text), command=cancel_cmd,
                      variant="secondary", min_width=96).pack(
            side="right", padx=(0, SP_2))

    def _render_grid(self, parent, cols, rows, on_add, on_remove,
                     empty_text, height=220):
        """An editable spreadsheet: a toolbar (Add column / Remove last and
        the table's size), a header row whose names can be edited except
        the first (the identifier the engines look up by name), and one
        cell per value. Edits write straight into *cols* and *rows*."""
        for w in parent.winfo_children():
            w.destroy()
        bg = parent.cget("bg")
        if not cols:
            tk.Label(parent, text=tr(empty_text), font=F_SMALL, bg=bg,
                     fg=C_TEXT_2, justify="left", anchor="w").pack(
                fill="x", anchor="w")
            return
        th = self._theme()
        outer = tk.Frame(parent, bg=C_SURFACE, highlightthickness=1,
                         highlightbackground=C_BORDER)
        outer.pack(fill="both", expand=True)

        tbar = tk.Frame(outer, bg=C_SURFACE_ALT)
        tbar.pack(fill="x")
        RoundedButton(tbar, text=tr("Add column"), command=on_add,
                      variant="secondary", height=26).pack(
            side="left", padx=(SP_2, SP_1), pady=SP_2)
        RoundedButton(tbar, text=tr("Remove last"), command=on_remove,
                      variant="ghost", height=26).pack(side="left",
                                                       pady=SP_2)
        tk.Label(tbar, text=trf("{rows} rows  ·  {cols} columns",
                                rows=len(rows), cols=len(cols)),
                 font=F_SMALL, fg=C_TEXT_3, bg=C_SURFACE_ALT).pack(
            side="right", padx=SP_3)
        tk.Frame(outer, bg=C_DIVIDER, height=1).pack(fill="x")

        area = tk.Frame(outer, bg=C_SURFACE, height=height)
        area.pack(fill="both", expand=True)
        area.pack_propagate(False)
        vbar = tk.Scrollbar(area, orient="vertical")
        hbar = tk.Scrollbar(area, orient="horizontal")
        canvas = tk.Canvas(area, bg=C_SURFACE, bd=0, highlightthickness=0)
        canvas.configure(yscrollcommand=_autohide(vbar, "right", "y",
                                                  before=canvas),
                         xscrollcommand=_autohide(hbar, "bottom", "x",
                                                  before=canvas))
        vbar.configure(command=canvas.yview)
        hbar.configure(command=canvas.xview)
        canvas.pack(side="left", fill="both", expand=True)
        inner = tk.Frame(canvas, bg=C_SURFACE)
        canvas.create_window((0, 0), window=inner, anchor="nw")
        inner.bind("<Configure>",
                   lambda _e: canvas.configure(scrollregion=canvas.bbox("all")))

        def _wheel(event):
            # A sideways swipe (or Shift with the wheel) arrives as a
            # wheel event with Shift held: it scrolls the columns.
            try:
                step = -1 if event.delta > 0 else 1
                if abs(event.delta) >= 20:
                    step = int(-event.delta / 120)
                if event.state & 0x1:
                    canvas.xview_scroll(step, "units")
                else:
                    canvas.yview_scroll(step, "units")
            except tk.TclError:
                pass
        canvas.bind("<Enter>",
                    lambda _e: canvas.bind_all("<MouseWheel>", _wheel))
        canvas.bind("<Leave>", lambda _e: canvas.unbind_all("<MouseWheel>"))

        cell_kw = dict(font=F_BODY, bd=0, relief="flat", width=14,
                       highlightthickness=1, highlightbackground=C_DIVIDER,
                       highlightcolor=th["accent"], fg=C_TEXT,
                       insertbackground=C_TEXT)
        for j, col_name in enumerate(cols):
            if j == 0:
                tk.Label(inner, text=col_name, font=F_BODY_B, fg=C_TEXT,
                         bg=C_SURFACE_ALT, anchor="w", padx=1, pady=4,
                         highlightthickness=1,
                         highlightbackground=C_DIVIDER).grid(
                    row=0, column=j, sticky="nsew")
                continue
            col_var = tk.StringVar(value=col_name)

            def _rename(*_a, idx=j, cv=col_var):
                cols[idx] = cv.get().strip() or f"Var{idx}"
            col_var.trace_add("write", _rename)
            tk.Entry(inner, textvariable=col_var, bg=C_SURFACE_ALT,
                     **dict(cell_kw, font=F_BODY_B)).grid(
                row=0, column=j, sticky="nsew", ipady=4)
        for i, row_data in enumerate(rows):
            for j, col_name in enumerate(cols):
                var = tk.StringVar(value=str(row_data.get(col_name, "")))

                def _store(*_a, ri=i, cn=col_name, vv=var):
                    rows[ri][cn] = vv.get()
                var.trace_add("write", _store)
                tk.Entry(inner, textvariable=var, bg=C_SURFACE,
                         **cell_kw).grid(row=i + 1, column=j, sticky="nsew",
                                         ipady=3)

    def _pupil_candidates(self):
        """Metadata columns with two or more values: the ones that can
        group the animals."""
        meta = self._pupil_meta
        if meta is None:
            return []
        out = []
        for col in self._metadata_cols:
            try:
                if col in meta.columns and \
                        meta[col].dropna().map(group_key).nunique() >= 2:
                    out.append(col)
            except Exception:
                continue
        return out

    def _resolved_pupil_compare_cols(self):
        """The Compare-by columns, or Group (else Treatment when the file
        names give two or more, else the first column that varies) when
        none has been picked. Treatment is compared alone."""
        cands = self._pupil_candidates()
        treatment = self._treatment_choice_offered()
        if self.pupil_compare_cols[:1] == [_TREATMENT] and treatment:
            return [_TREATMENT]
        cols = [c for c in self.pupil_compare_cols if c in cands]
        if cols:
            return cols[:3]
        if "Group" in cands:
            return ["Group"]
        if treatment:
            return [_TREATMENT]
        return cands[:1]

    def _pupil_group_of(self, row):
        """An animal's group from its metadata row: its values in the
        Compare-by columns joined with " · ", or "" (Treatment is not a
        metadata column)."""
        cols = [c for c in self._resolved_pupil_compare_cols()
                if c != _TREATMENT]
        if not cols or not row:
            return ""
        values = [row.get(c) for c in cols]
        if any(v is None or str(v) == "" for v in values):
            return ""
        return " · ".join(group_key(v) for v in values)

    def _resolved_pupil_split(self):
        val = self.pupil_stratify_var.get()
        if val in ("", _NONE) or val not in self._pupil_candidates() \
                or val in self._resolved_pupil_compare_cols():
            return None
        return val

    def _pupil_group_values(self):
        """The groups the figures will draw: the combinations of the
        Compare-by columns' values that occur, joined with " · " the way
        the analysis names them."""
        cols = self._resolved_pupil_compare_cols()
        if cols == [_TREATMENT]:
            return self._recording_treatments()
        meta = self._pupil_meta
        if not cols or meta is None:
            return []
        rows = meta[cols].dropna()
        return sorted({" · ".join(group_key(v) for v in r)
                       for r in rows.itertuples(index=False)})

    def _pupil_strata(self):
        split = self._resolved_pupil_split()
        if not split:
            return []
        return sorted({group_key(v) for v in
                       self._pupil_meta[split].dropna().unique()})

    def _pupil_palette(self, key):
        """The colours of one palette ("_all" or a stratum), every group
        filled in."""
        block = self.pupil_group_colors.setdefault(key, {})
        for i, val in enumerate(self._pupil_group_values()):
            block.setdefault(val, _GROUP_COLORS[i % len(_GROUP_COLORS)])
        return dict(block)

    def _pre_analysis_grouping(self):
        """The grouping chosen for Pupil Analysis, as Statistical
        Analysis and Plots start from it: (columns, split, colours)."""
        if self._pupil_meta is None:
            split = self.pupil_stratify_var.get()
            return (list(self.pupil_compare_cols),
                    None if split in ("", _NONE) else split,
                    self.pupil_group_colors)
        split = self._resolved_pupil_split()
        share = self.pupil_share_palette_var.get() or not split
        colours = ({"_all": self._pupil_palette("_all")} if share
                   else {s: self._pupil_palette(s)
                         for s in self._pupil_strata()})
        return self._resolved_pupil_compare_cols(), split, colours

    def _sync_pupil_grouping(self, *_a):
        combos = getattr(self, "_pupil_compare_combos", [])
        if combos:
            picked = []
            for _i, var, _combo in combos:
                val = (var.get() or "").strip()
                if val and val != _NONE and val not in picked:
                    picked.append(val)
            self.pupil_compare_cols = picked
            upstream_ok = True
            for i, var, combo in sorted(combos, key=lambda t: t[0]):
                if i:
                    try:
                        combo.configure(state="normal" if upstream_ok
                                        else "disabled")
                    except tk.TclError:
                        pass
                    if not upstream_ok and var.get() != _NONE:
                        var.set(_NONE)
                upstream_ok = upstream_ok and \
                    (var.get() or "").strip() not in ("", _NONE, _TREATMENT)
        split_combo = getattr(self, "_pupil_split_combo", None)
        if split_combo is not None:
            values = [_NONE] + [c for c in self._pupil_candidates()
                                if c not in self.pupil_compare_cols]
            try:
                split_combo.configure(values=values)
            except tk.TclError:
                pass
            if self.pupil_stratify_var.get() not in values:
                self.pupil_stratify_var.set(_NONE)
        share_box = getattr(self, "_pupil_share_box", None)
        if share_box is not None:
            try:
                share_box.configure(
                    state="normal" if self._resolved_pupil_split()
                    else "disabled")
            except tk.TclError:
                pass
        wrap = getattr(self, "_pupil_colors_container", None)
        if wrap is not None:
            try:
                self._refresh_pupil_colors(wrap)
            except tk.TclError:
                pass
        batch = getattr(self, "_batch_wrap", None)
        if batch is not None:
            try:
                self._render_batch_table(batch)
            except tk.TclError:
                pass

    def _refresh_pupil_colors(self, parent):
        for w in parent.winfo_children():
            w.destroy()
        bg = parent.cget("bg")
        if self._pupil_meta is None and \
                self._resolved_pupil_compare_cols() != [_TREATMENT]:
            tk.Label(parent, text=tr("Load a project with metadata to assign "
                                     "group colours."),
                     font=F_SMALL, bg=bg, fg=C_TEXT_2).pack(anchor="w")
            return
        values = self._pupil_group_values()
        if not values:
            tk.Label(parent, text=tr("No metadata column varies, so every "
                                     "animal is drawn as one group."),
                     font=F_SMALL, bg=bg, fg=C_TEXT_2).pack(anchor="w")
            return
        split = self._resolved_pupil_split()
        if self.pupil_share_palette_var.get() or not split:
            self._pupil_color_block(parent, "_all", values)
            return
        for stratum in self._pupil_strata():
            tk.Label(parent, text=stratum, font=F_BODY_B, fg=C_TEXT, bg=bg,
                     anchor="w").pack(anchor="w", pady=(SP_2, 0))
            self._pupil_color_block(parent, stratum, values)

    def _pupil_color_block(self, parent, key, values):
        bg = parent.cget("bg")
        palette = self._pupil_palette(key)
        block = self.pupil_group_colors[key]
        shown = (treatment_names(values)
                 if self._resolved_pupil_compare_cols() == [_TREATMENT]
                 else {})
        row = tk.Frame(parent, bg=bg)
        row.pack(fill="x")
        for val in values:
            cell = tk.Frame(row, bg=bg)
            cell.pack(side="left", padx=(0, SP_4), pady=SP_1)
            swatch = tk.Frame(cell, bg=palette[val], width=22, height=22,
                              highlightthickness=1,
                              highlightbackground=C_BORDER)
            swatch.pack(side="left", padx=(0, 6))

            def _pick(_e, v=val, sw=swatch, k=key):
                def _set(hx):
                    block[v] = hx
                    try:
                        sw.configure(bg=hx)
                    except tk.TclError:
                        pass
                self._pick_colour(v, block.get(v, ""), _set,
                                  subtitle="" if k == "_all" else k)
            swatch.bind("<Button-1>", _pick)
            tk.Label(cell, text=shown.get(val, val), font=F_BODY, bg=bg,
                     fg=C_TEXT).pack(side="left")

    def _pick_colour(self, group_val, current, on_pick, subtitle=""):
        """Colour picker: the full catalogue as a grid, plus a custom hex.
        *on_pick(hex)* receives the choice."""
        heading = trf("Colour for {group}", group=group_val) + (
            f"  ·  {subtitle}" if subtitle else "")
        dlg, body, footer = self._dialog("Colour", 420, 380, heading=heading)
        tooltip_var = tk.StringVar(value="")
        grid = tk.Frame(body, bg=C_SURFACE)
        grid.pack(pady=(SP_2, SP_1), anchor="w")

        def _set(hx):
            on_pick(hx)
            dlg.destroy()

        n_cols = 12
        for i, (name, hx) in enumerate(_PALETTE_CATALOG):
            b = tk.Frame(grid, bg=hx, width=24, height=24,
                         highlightthickness=1, highlightbackground=C_BORDER)
            b.grid(row=i // n_cols, column=i % n_cols, padx=2, pady=2)
            b.bind("<Button-1>", lambda _e, h=hx: _set(h))
            b.bind("<Enter>", lambda _e, n=name, h=hx:
                   tooltip_var.set(f"{tr(n)}  ·  {h}"))
            b.bind("<Leave>", lambda _e: tooltip_var.set(""))
        tk.Label(body, textvariable=tooltip_var, font=F_SMALL,
                 fg=C_TEXT_3, bg=C_SURFACE, anchor="w").pack(fill="x")

        hex_row = tk.Frame(body, bg=C_SURFACE)
        hex_row.pack(fill="x", pady=(SP_3, 0))
        self._form_label(hex_row, "Custom hex", width=110)
        hex_var = tk.StringVar(value=current or "")
        RoundedEntry(hex_row, textvariable=hex_var, fixed_width=110,
                     mono=True).pack(side="left")

        def _apply_hex():
            v = hex_var.get().strip()
            if re.fullmatch(r"#([0-9A-Fa-f]{3}|[0-9A-Fa-f]{6})", v):
                _set(v)
            else:
                tooltip_var.set(tr("Use a colour like #1F77B4."))
        self._dialog_buttons(footer, "Apply", _apply_hex, dlg.destroy)

    def _page_compare(self, parent):
        # Metadata is already loaded (and possibly edited) on the Data
        # step, synced into self._pupil_meta by _validate_recordings.
        card = self._card_page(parent)
        cands = self._pupil_candidates()
        first = ([_TREATMENT] if self._treatment_choice_offered() else []) \
            + cands
        self._section(card, "GROUPING",
                      "Up to three metadata columns combine into one "
                      "grouping (e.g. \"WT · Female\") that colours the "
                      "animals in the group curves and the report; "
                      "Treatment, from the file names, is compared alone. "
                      "Statistical Analysis and Plots start from the same "
                      "choice, and every metadata column is carried into "
                      "the per-animal table for them.")
        self._pupil_compare_combos = []
        self._pupil_split_combo = None
        self._pupil_share_box = None
        if first:
            previous = self._resolved_pupil_compare_cols()
            for i, label in enumerate(["Compare by", "Compare by (2nd)",
                                       "Compare by (3rd)"]):
                start = previous[i] if i < len(previous) else _NONE
                var = tk.StringVar(value=start)
                _row, combo = self._combo_row(
                    card, label, var, ([_NONE] + cands) if i else first,
                    on_change=self._sync_pupil_grouping)
                var.trace_add("write",
                              lambda *_a: self._sync_pupil_grouping())
                self._pupil_compare_combos.append((i, var, combo))
        if cands:
            tk.Frame(card, bg=C_DIVIDER, height=1).pack(
                fill="x", padx=CARD_PAD, pady=(SP_3, SP_2))
            _row, self._pupil_split_combo = self._combo_row(
                card, "Split by", self.pupil_stratify_var,
                [_NONE] + cands, on_change=self._sync_pupil_grouping)
            self._fluid_label(
                card, tr("Draws the group curves and their heatmaps "
                         "separately for each level of this column, one "
                         "subfolder per level."),
                margin=_INDENTED, font=F_SMALL, fg=C_TEXT_2,
                bg=C_SURFACE).pack(
                anchor="w", fill="x", padx=(CARD_PAD + LABEL_W, CARD_PAD),
                pady=(0, SP_1))
            self._pupil_share_box = CheckBox(
                card, text=tr("Use the same palette across strata"),
                variable=self.pupil_share_palette_var,
                command=self._sync_pupil_grouping)
            self._pupil_share_box.pack(
                anchor="w", padx=(CARD_PAD + LABEL_W, CARD_PAD),
                pady=(SP_1, SP_2))

        self._section(card, "GROUP COLOURS",
                      "One swatch per group. Click a swatch to open the "
                      "colour picker.")
        self._pupil_colors_container = tk.Frame(card, bg=C_SURFACE)
        self._pupil_colors_container.pack(fill="x", padx=CARD_PAD,
                                          pady=(0, SP_2))

        self._section(card, "BATCH AND GROUP",
                      "Recordings per batch and group. Batch is confounded "
                      "with recording date and resolution, so a group "
                      "recorded mostly in one batch cannot be told apart "
                      "from that batch.")
        self._batch_wrap = tk.Frame(card, bg=C_SURFACE)
        self._batch_wrap.pack(fill="x", padx=CARD_PAD, pady=(0, CARD_PAD))
        self._sync_pupil_grouping()

    def _render_batch_table(self, parent):
        for w in parent.winfo_children():
            w.destroy()
        if not self._recordings:
            return
        lookup = self._pupil_metadata_lookup()
        counts = {}
        seen = set()
        for rec in self._recordings:
            if rec["video"] in seen:
                continue
            seen.add(rec["video"])
            meta = lookup.get(normalize_id(rec["mouse_id"]), {})
            group = self._pupil_group_of(meta) or "—"
            key = (rec["batch"] or "—", group)
            counts[key] = counts.get(key, 0) + 1
        batches = sorted({b for b, _g in counts})
        groups = sorted({g for _b, g in counts})
        tk.Label(parent, text="", bg=C_SURFACE).grid(row=0, column=0)
        for j, g in enumerate(groups, start=1):
            tk.Label(parent, text=g, font=F_SMALL_B, fg=C_TEXT_2,
                     bg=C_SURFACE, padx=10).grid(row=0, column=j)
        for i, b in enumerate(batches, start=1):
            tk.Label(parent, text=b, font=F_SMALL_B, fg=C_TEXT_2,
                     bg=C_SURFACE, anchor="w").grid(row=i, column=0,
                                                   sticky="w")
            for j, g in enumerate(groups, start=1):
                n = counts.get((b, g), 0)
                tk.Label(parent, text=str(n), font=F_SMALL,
                         fg=C_TEXT if n else C_TEXT_3, bg=C_SURFACE,
                         padx=10).grid(row=i, column=j)

    # ── Statistical Analysis pages ───────────────────────────────────────
    # The suite's wizard, with Condition comparison in place of VisoTrack's
    # Stimulation comparison. The per-animal table is one row per animal,
    # so the sample
    # identifier is Mouse_ID with nothing to pick.

    def _combo_row(self, card, label, var, values, on_change=None,
                   translate=False, display=None):
        row = tk.Frame(card, bg=card.cget("bg"))
        row.pack(fill="x", padx=CARD_PAD, pady=SP_1)
        self._form_label(row, label)
        combo = RoundedCombobox(row, values=list(values), textvariable=var,
                                display=display or (tr if translate
                                                    else _show_value),
                                on_select=lambda _v=None: (on_change or
                                                           (lambda: None))())
        combo.pack(side="left", fill="x", expand=True)
        return row, combo

    def _entry_row(self, card, label, var, suffix="", on_change=None):
        if on_change is not None:
            var.trace_add("write", lambda *_a: on_change())
        row = tk.Frame(card, bg=card.cget("bg"))
        row.pack(fill="x", padx=CARD_PAD, pady=SP_1)
        self._form_label(row, label)
        RoundedEntry(row, textvariable=var, fixed_width=80).pack(side="left")
        if suffix:
            tk.Label(row, text=suffix, font=F_BODY, fg=C_TEXT_2,
                     bg=card.cget("bg")).pack(side="left", padx=(SP_2, 0))
        return row

    # ── Step: Metadata ───────────────────────────────────────────────
    # _df_to_grid is defined once, above, alongside the Recordings
    # step's own metadata grid — reused here as-is.
    def _find_stats_source(self):
        """This project's per-animal table, written by Pupil Analysis.
        Nothing to browse for: _mode_blocker keeps this mode closed until it
        exists."""
        path = os.path.join(self._response_dir(), "pupil_metrics_report.csv")
        return path if os.path.isfile(path) else None

    def _classify(self, df):
        """Column roles of the per-animal table. The pupil metrics are
        named by condition_families' fixed list, not guessed from a
        pattern; the per-condition trial counts are QC, neither a
        measurement nor a grouping column."""
        c = classify_columns(df)
        measures = metric_columns(list(df.columns), include_hippus=True)
        per_trial = [col for col in df.columns
                     if (parse_condition_col(str(col)) or (None,))[0]
                     is not None and split_trial(
                         parse_condition_col(str(col))[0])[1] is not None]
        qc = [col for col in df.columns
              if str(col).endswith("_n_valid_trials")]
        drop = set(measures) | set(qc) | set(per_trial)
        for key in ("meta_num", "meta_cat", "trial", "measure"):
            c[key] = [x for x in c.get(key, []) if x not in drop]
        c["measure"] = measures
        c["per_trial"] = per_trial
        c["qc"] = qc
        return c

    def _detect_families(self):
        """The condition families of the loaded table: across conditions,
        or across conditions and trials when Trial is a factor."""
        c = self._stats_classification or {}
        return detect_condition_families(
            list(c.get("measure", [])) + list(c.get("per_trial", [])),
            by_trial=bool(self.by_trial_var.get()))

    def _transform_groups(self):
        """Every condition family's columns, per-animal means and
        per-trial values alike, so a transform keeps each family's levels
        on one scale."""
        c = self._stats_classification or {}
        cols = list(c.get("measure", [])) + list(c.get("per_trial", []))
        return [f["columns"]
                for by_trial in (False, True)
                for f in detect_condition_families(cols, by_trial=by_trial)]

    def _family_reference(self):
        """The reference treatment for Condition comparison, or None for
        every pair."""
        ref = self.family_reference_var.get()
        return (ref if self.family_model_var.get() == "mixed"
                and ref in self._family_treatments() else None)

    def _family_treatments(self):
        """The treatments the condition families span, in display order."""
        seen = []
        for fam in self._condition_families:
            for t in fam.get("treatments", []):
                t = str(t) if t else "none"
                if t not in seen:
                    seen.append(t)
        return order_treatments(seen)

    def _family_conditions(self):
        """The conditions the families span, without the trial split."""
        seen = []
        for level in (self._condition_families[0]["levels"]
                      if self._condition_families else []):
            base = split_trial(str(level))[0]
            if base not in seen:
                seen.append(base)
        return seen

    def _tested_measures(self):
        """The measurements the per-animal route tests: every pupil
        metric, the hippus amplitude included."""
        cols = (self._stats_classification or {}).get("measure", [])
        return metric_columns(cols)

    def _load_stats_source(self, path):
        """Load *path*, classify its columns and rebuild the editable grid
        from the grouping columns only."""
        self._stats_df = None
        self._stats_classification = {}
        self._stats_source_path = None
        self._stats_meta_grid_cols = []
        self._stats_meta_grid_rows = []
        self._condition_families = []
        if not path or not os.path.isfile(path):
            return
        try:
            df = pd.read_csv(path, dtype={"Mouse_ID": str})
        except Exception:
            return
        self._stats_df = df
        self._stats_source_path = path
        self._stats_classification = self._classify(df)
        self._condition_families = self._detect_families()
        c = self._stats_classification
        meta_cols = list(c["id"]) + list(c["meta_cat"]) + list(c["meta_num"])
        meta_df = df[meta_cols] if meta_cols else df.iloc[:, 0:0]
        cols, rows = self._df_to_grid(meta_df)
        if c["id"] and cols and cols[0] != c["id"][0]:
            cols.remove(c["id"][0])
            cols.insert(0, c["id"][0])
        self._stats_meta_grid_cols, self._stats_meta_grid_rows = cols, rows
        pending = getattr(self, "_pending_stats_table", None)
        if pending and pending[0] == path and pending[1].get("columns") and \
                len(pending[1].get("rows", [])) == len(rows):
            self._stats_meta_grid_cols = list(pending[1]["columns"])
            self._stats_meta_grid_rows = [dict(r) for r in pending[1]["rows"]]
            self._sync_stats_metadata_grid_to_df()
        self._pending_stats_table = None

    def _resolved_sample_col(self):
        """The sample identifier, auto-resolved: the per-animal table is
        one row per animal, so the animal identifier is the sample."""
        ids = (self._stats_classification or {}).get("id") or []
        return ids[0] if ids else None

    def _resolved_random_col(self):
        """self.random_col's own combo (Design step, Nested design only)
        never offers "(none)" as one of its values — but the StringVar
        itself is seeded with _NONE ("(none)") in __init__ and never
        gets touched at all while any other design is selected, so
        `.get()` still returns that literal string forever in that
        case. `.strip() or None` alone does not catch it (a non-empty
        string is always truthy), and the families module would then
        read it as "the user chose Nested" for every other design and
        route through the nested model. Use this everywhere
        `random_col` is read for anything other than populating the
        combo itself."""
        val = self.random_col.get().strip()
        return val if val and val != _NONE else None

    def _grouping_columns(self):
        """Columns that can identify a sample or a grouping level.
        Measures are excluded: a measurement cannot be the thing being
        grouped by."""
        if not self._stats_classification:
            return []
        c = self._stats_classification
        return list(c["id"]) + list(c["meta_cat"]) + list(c["meta_num"])

    def _render_stats_metadata_table(self, parent):
        """The grouping columns only, as an editable grid; column 0 (the
        sample identifier) keeps its header fixed."""
        self._render_grid(
            parent, self._stats_meta_grid_cols, self._stats_meta_grid_rows,
            self._stats_metadata_grid_add_column,
            self._stats_metadata_grid_remove_last_column,
            "No grouping columns were found in this project's metrics "
            "report.", height=200)

    def _stats_metadata_grid_add_column(self):
        if not self._stats_meta_grid_cols:
            return
        new_col = f"Var{len(self._stats_meta_grid_cols)}"
        self._stats_meta_grid_cols.append(new_col)
        for row in self._stats_meta_grid_rows:
            row[new_col] = ""
        self._render_stats_metadata_table(self._stats_meta_grid_wrap)

    def _stats_metadata_grid_remove_last_column(self):
        if len(self._stats_meta_grid_cols) <= 1:
            return
        last = self._stats_meta_grid_cols.pop()
        for row in self._stats_meta_grid_rows:
            row.pop(last, None)
        self._render_stats_metadata_table(self._stats_meta_grid_wrap)

    def _sync_stats_metadata_grid_to_df(self):
        """Fold the grouping-column grid back into self._stats_df and
        classify again: a rename can change what a column is."""
        if self._stats_df is None or not self._stats_meta_grid_cols:
            return
        meta_df = pd.DataFrame(self._stats_meta_grid_rows,
                               columns=self._stats_meta_grid_cols)
        c = self._stats_classification
        keep = (c.get("measure", []) + c.get("per_trial", [])
                + c.get("qc", []) + c.get("trial", []))
        other = self._stats_df[[k for k in keep
                                if k in self._stats_df.columns]]
        self._stats_df = pd.concat([meta_df, other.reset_index(drop=True)],
                                   axis=1)
        self._stats_classification = self._classify(self._stats_df)
        self._condition_families = self._detect_families()

    def _page_stats_metadata(self, parent):
        """This project's per-animal table loads automatically."""
        self._page_report_table(
            parent,
            "Review and edit the columns that define your groups. Add a "
            "new one, rename an existing one, or fix a typo. Measurement "
            "columns are not shown here and cannot be edited.",
            "{n} columns found, not editable here.")

    def _page_report_table(self, parent, grouping_help, measure_help):
        """Shared by Statistical Analysis's Metadata step and Plots' Data
        step: where the metrics report was found, its grouping columns as
        an editable grid, and its measurement columns for reference."""
        card = self._card_page(parent)
        source = self._find_stats_source()
        if source and source != self._stats_source_path:
            self._load_stats_source(source)

        self._section(card, "SOURCE")
        tk.Label(card, text=(self._stats_source_path
                             or tr("Not found. Run Pupil analysis first "
                                   "to produce the per-animal table.")),
                 font=F_BODY, bg=C_SURFACE, fg=C_TEXT, anchor="w",
                 justify="left", wraplength=700).pack(fill="x", anchor="w",
                                                      padx=CARD_PAD,
                                                      pady=(0, SP_1))
        if self._stats_df is not None:
            c = self._stats_classification
            n_meta = len(c["id"]) + len(c["meta_cat"]) + len(c["meta_num"])
            tk.Label(card,
                     text=trf("{animals} animals  ·  {m} measurement columns"
                              "  ·  {g} grouping columns found",
                              animals=len(self._stats_df),
                              m=len(c["measure"]), g=n_meta),
                     font=F_SMALL, bg=C_SURFACE, fg=C_TEXT_2,
                     anchor="w").pack(fill="x", anchor="w", padx=CARD_PAD,
                                      pady=(0, SP_2))

        self._section(card, "GROUPING COLUMNS", grouping_help)
        self._stats_meta_grid_wrap = tk.Frame(card, bg=C_SURFACE)
        self._stats_meta_grid_wrap.pack(fill="both", expand=True,
                                        padx=CARD_PAD, pady=(0, SP_2))
        self._render_stats_metadata_table(self._stats_meta_grid_wrap)

        if self._stats_df is not None:
            measure = self._stats_classification.get("measure", [])
            self._section(card, "MEASUREMENT COLUMNS",
                          trf(measure_help, n=len(measure)))
            mlist_wrap = tk.Frame(card, bg=C_SURFACE, highlightthickness=1,
                                  highlightbackground=C_BORDER, height=110)
            mlist_wrap.pack(fill="x", padx=CARD_PAD, pady=(0, CARD_PAD))
            mlist_wrap.pack_propagate(False)
            sb = tk.Scrollbar(mlist_wrap)
            mlist = tk.Listbox(mlist_wrap, font=F_BODY, bg=C_SURFACE,
                               fg=C_TEXT_2, bd=0, highlightthickness=0,
                               activestyle="none",
                               selectbackground=self._theme()["subtle"],
                               selectforeground=C_TEXT)
            mlist.configure(yscrollcommand=_autohide(sb, "right", "y",
                                                     before=mlist))
            for m in measure:
                mlist.insert("end", m)
            mlist.pack(fill="both", expand=True, padx=SP_2, pady=SP_1)
            sb.config(command=mlist.yview)

    def _validate_stats_metadata(self):
        self._sync_stats_metadata_grid_to_df()
        if self._stats_df is None:
            return False, ("No per-animal table was found for this project. "
                           "Run Pupil analysis first.")
        if not self._stats_classification.get("measure"):
            return False, "The per-animal table holds no pupil metric."
        return True, ""

    # ── Step: Design ─────────────────────────────────────────────────
    def _page_stats_design(self, parent):
        if self._stats_df is None:
            tk.Label(parent, text=tr("Run Pupil analysis first."),
                     font=F_BODY, bg=C_APP_BG, fg=C_TEXT_2).pack(anchor="w")
            return
        card = self._card_page(parent)
        cols = self._grouping_columns()

        block = card
        self._section(block, "DESIGN",
                      "Declare the experimental design first. The factor "
                      "pickers on the next step adapt to it.")
        dwrap = tk.Frame(block, bg=C_SURFACE)
        dwrap.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))
        for val, title, desc in _DESIGN_OPTIONS:
            opt = tk.Frame(dwrap, bg=C_SURFACE)
            opt.pack(fill="x", pady=(SP_1, SP_1))
            RadioButton(opt, text=tr(title), variable=self.design_type,
                        value=val, font=F_BODY_B,
                        command=self._sync_design_controls).pack(anchor="w")
            self._fluid_label(opt, tr(desc), margin=260, font=F_SMALL,
                              fg=C_TEXT_2, bg=C_SURFACE).pack(
                anchor="w", fill="x", padx=(26, 0))
        self._section(block, "COMPARISONS",
                      "How the pairwise comparisons are resolved once the "
                      "omnibus test has run. Independent groups only: a "
                      "Within design always compares all pairs.")
        self._combo_row(block, "Post-hoc comparisons", self.posthoc_mode,
                        [_POSTHOC_ALL, _POSTHOC_REF],
                        on_change=self._sync_design_controls, translate=True)
        rslot = tk.Frame(block, bg=C_SURFACE)
        rslot.pack(fill="x")
        self._random_block = tk.Frame(rslot, bg=C_SURFACE)
        self._fluid_label(
            self._random_block,
            tr("The higher grouping unit (Litter, Cage, Cohort...) modelled "
               "as a random intercept, so its variability does not inflate "
               "the fixed-effect tests."),
            margin=260, font=F_SMALL, fg=C_TEXT_2, bg=C_SURFACE).pack(
            anchor="w", fill="x", padx=CARD_PAD, pady=(SP_2, 0))
        self._random_row, _ = self._combo_row(
            self._random_block, "Random effect column", self.random_col,
            cols, on_change=self._sync_design_controls)

        self._build_primary_section(card)

        self._design_warning = self._warning_label(card)
        self._design_warning.pack(fill="x", anchor="w", padx=CARD_PAD,
                                  pady=(SP_2, CARD_PAD))
        self._sync_design_controls()


    def _primary_candidates(self):
        """Each measure once, without its level (Design step list)."""
        from app_profile import measure_base
        try:
            cols = list(self._tested_measures())
        except Exception:                               # noqa: BLE001
            cols = []
        return sorted(dict.fromkeys(measure_base(c) for c in cols),
                      key=str.lower)

    def _build_primary_section(self, card):
        """Optional list of primary measures, corrected for multiple
        testing apart from the exploratory ones."""
        self._section(card, "PRIMARY MEASURES",
                      "Optional. The measures that answer the hypothesis, "
                      "declared before looking at the results: they are "
                      "corrected for multiple testing separately from the "
                      "exploratory ones.")
        names = self._primary_candidates()
        if len(names) > 12:
            holder = ScrollFrame(card, bg=C_SURFACE, height=220)
            holder.pack_propagate(False)
            holder.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))
            box = holder.inner
        else:
            box = tk.Frame(card, bg=C_SURFACE)
            box.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))
        if not names:
            tk.Label(box, text=tr("The measures appear once a table is "
                                  "loaded."), font=F_SMALL, fg=C_TEXT_2,
                     bg=C_SURFACE).pack(anchor="w")
            return
        chosen = set(self.primary_measures)

        def toggle(name, var):
            if var.get():
                chosen.add(name)
            else:
                chosen.discard(name)
            self.primary_measures = [n for n in names if n in chosen]
        for i, name in enumerate(names):
            var = tk.BooleanVar(value=name in chosen)
            CheckBox(box, text=name, variable=var,
                     command=lambda n=name, v=var: toggle(n, v)).grid(
                row=i // 2, column=i % 2, sticky="w", padx=(0, SP_3))

    def _sync_design_controls(self):
        """The random-effect picker only for a Nested design."""
        block = getattr(self, "_random_block", None)
        if block is not None:
            try:
                if self.design_type.get() == "nested":
                    block.pack(fill="x")
                else:
                    block.pack_forget()
            except tk.TclError:
                pass
        warn = getattr(self, "_design_warning", None)
        if warn is not None:
            ok, why = self._validate_design()
            try:
                warn.config(text="" if ok else tr(why))
            except tk.TclError:
                pass
        self._refresh_next()

    def _validate_design(self):
        design = self.design_type.get()
        if design in ("within", "mixed", "nested") and \
                not self._resolved_sample_col():
            return False, trf(
                "A {design} design needs a column identifying which animal "
                "each row belongs to, and none was found. Check that the "
                "per-animal table still carries its Mouse_ID column.",
                design=tr(_DESIGN_NAMES[design]).lower())
        if design == "nested" and not self._resolved_random_col():
            return False, ("A nested design needs the column holding the "
                           "grouping level to model as a random effect, "
                           "such as litter, cage or cohort.")
        return True, ""

    # ── Step: Factors ─────────────────────────────────────────────────
    def _factor_candidates(self):
        """Grouping columns that could serve as a factor. A column with a
        single level is excluded: there is nothing to compare it
        against."""
        out = []
        for col in self._grouping_columns():
            if col in (self._stats_classification.get("id") or []):
                continue
            try:
                if self._stats_df[col].dropna().nunique() >= 2:
                    out.append(col)
            except Exception:
                continue
        return out

    def _stats_treatment_offered(self):
        """Treatment is offered among the factors when the conditions name
        two or more treatments and no metadata column is called
        Treatment."""
        if not self._condition_families or self._stats_df is None:
            return False
        if any(str(c).strip().lower() == _TREATMENT.lower()
               for c in self._stats_df.columns):
            return False
        return _TREATMENT in varying_factors(self._condition_families)

    def _page_stats_factors(self, parent):
        if self._stats_df is None:
            tk.Label(parent, text=tr("Run Pupil analysis first."),
                     font=F_BODY, bg=C_APP_BG, fg=C_TEXT_2).pack(anchor="w")
            return
        cands = self._factor_candidates()
        offer_treatment = self._stats_treatment_offered()
        if not cands and not self._condition_families:
            self._fluid_label(
                parent,
                tr("No grouping column has two or more levels, and every "
                   "animal was recorded under one condition only, so there "
                   "is nothing to compare. Go back to Metadata and check "
                   "your grouping columns."),
                font=F_BODY, bg=C_APP_BG, fg=C_WARN).pack(fill="x",
                                                          anchor="w")
            return

        card = self._card_page(parent)
        design = self.design_type.get()
        self._seed_stats_factors(cands)

        # Each factor is its own dropdown, and the second and third stay
        # disabled until the one above holds a real column. The dropdowns
        # start from the factors chosen on an earlier visit, so going back
        # to this step keeps them.
        self._stats_factor_combos = []
        chosen = {"between": list(self.compare_cols),
                  "within": list(self.within_cols)}
        if cands or (offer_treatment and design != "mixed"):
            self._section(card, "FACTORS", _FACTORS_HELP[design])

            def cascade(side, labels, extra=()):
                options = list(extra) + cands
                previous = list(extra) if extra and self.treatment_factor \
                    else []
                previous += [c for c in chosen[side] if c in cands]
                for i, label in enumerate(labels):
                    start = previous[i] if i < len(previous) else \
                        (_NONE if i else "")
                    var = tk.StringVar(value=start or _NONE)
                    _row, combo = self._combo_row(
                        card, label, var,
                        ([_NONE] + options) if i else options,
                        on_change=self._sync_factor_controls)
                    var.trace_add(
                        "write", lambda *_a: self._sync_factor_controls())
                    self._stats_factor_combos.append((side, i, var, combo))

            if design == "mixed":
                cascade("between", ["Between subject factor",
                                    "Between subject factor (2nd)"])
                cascade("within", ["Within subject factor",
                                   "Within subject factor (2nd)"])
            else:
                side = "within" if design == "within" else "between"
                cascade(side, ["Compare by", "Compare by (2nd)",
                               "Compare by (3rd)"],
                        extra=[_TREATMENT] if offer_treatment else ())
                if offer_treatment:
                    self._fluid_label(
                        card,
                        tr("Treatment varies within each animal, so it is "
                           "tested across the conditions as repeated "
                           "measures (Condition comparison below), never "
                           "as a between-animal factor."),
                        margin=_INDENTED, font=F_SMALL, fg=C_TEXT_2,
                        bg=C_SURFACE).pack(
                        anchor="w", fill="x",
                        padx=(CARD_PAD + LABEL_W, CARD_PAD), pady=(0, SP_1))

            # Split by sits below a divider: it is not a factor, it splits
            # the analysis into separate runs.
            tk.Frame(card, bg=C_DIVIDER, height=1).pack(
                fill="x", padx=CARD_PAD, pady=(SP_3, SP_2))
            self._combo_row(card, "Split by", self.stats_stratify_var,
                            [_NONE] + cands,
                            on_change=self._sync_factor_controls)
            self._fluid_label(
                card,
                tr("Splitting runs the whole analysis separately for each "
                   "level of that column, producing one report per level, "
                   "instead of including it as a factor."),
                margin=_INDENTED, font=F_SMALL, fg=C_TEXT_2,
                bg=C_SURFACE).pack(
                anchor="w", fill="x", padx=(CARD_PAD + LABEL_W, CARD_PAD),
                pady=(0, SP_1))
        else:
            self._section(card, "FACTORS",
                          "No grouping column varies in this project, so "
                          "there is nothing to pick as a factor here. "
                          "Condition comparison below is still "
                          "available.")

        # ─── CONDITION COMPARISON ───────────────────────────────────
        # Shown when the per-animal table carries a metric under two or
        # more conditions. Not another item in the factor cascade: no
        # metadata column in a one-row-per-animal table repeats per animal,
        # so the conditions get their own control.
        # One condition recorded with several lights has no family across
        # conditions, only across trials: the section is offered for the
        # trials alone.
        trial_families = (detect_condition_families(
            list(self._stats_classification.get("measure", []))
            + list(self._stats_classification.get("per_trial", [])),
            by_trial=True)
            if self._stats_classification.get("per_trial") else [])
        if self._condition_families or trial_families:
            conds = self._family_conditions()
            if len(conds) >= 2:
                text = trf("{n} measurements can be compared across the "
                           "conditions each animal was recorded under "
                           "({conds}), as repeated measures. Works with or "
                           "without a factor picked above.",
                           n=len(self._condition_families),
                           conds=", ".join(conds))
            else:
                text = trf("{n} measurements were recorded at each light of "
                           "one condition; Trial compares them across the "
                           "lights, as repeated measures. Works with or "
                           "without a factor picked above.",
                           n=len(trial_families))
            self._section(card, "CONDITION COMPARISON", text)
            if len(conds) >= 2:
                CheckBox(card, text=tr("Test each measurement across the "
                                       "conditions as well"),
                         variable=self.test_conditions_var,
                         command=self._sync_factor_controls).pack(
                    anchor="w", padx=CARD_PAD, pady=(0, SP_1))
            if self._stats_classification.get("per_trial"):
                CheckBox(card, text=tr("Compare the trials too (Trial as a "
                                       "within-animal factor)"),
                         variable=self.by_trial_var,
                         command=self._on_by_trial).pack(
                    anchor="w", padx=CARD_PAD, pady=(0, SP_1))
                self._fluid_label(
                    card, tr("Each light of a recording becomes a level of "
                             "Trial, so a response that changes from the "
                             "first light to the later ones is tested "
                             "instead of averaged. Every animal then needs "
                             "a value in every condition and trial."),
                    margin=_INDENTED, font=F_SMALL, fg=C_TEXT_2,
                    bg=C_SURFACE).pack(anchor="w", fill="x",
                                       padx=(CARD_PAD + 26, CARD_PAD),
                                       pady=(0, SP_1))
            self._fluid_label(
                card, tr("Model for the conditions"), margin=_INDENTED,
                font=F_BODY_B, fg=C_TEXT, bg=C_SURFACE).pack(
                anchor="w", fill="x", padx=CARD_PAD, pady=(SP_2, SP_1))
            for val, title, desc in _FAMILY_MODELS:
                opt = tk.Frame(card, bg=C_SURFACE)
                opt.pack(fill="x", padx=CARD_PAD, pady=(0, SP_1))
                RadioButton(opt, text=tr(title),
                            variable=self.family_model_var, value=val,
                            command=self._show_step).pack(anchor="w")
                self._fluid_label(opt, tr(desc), margin=_INDENTED,
                                  font=F_SMALL, fg=C_TEXT_2,
                                  bg=C_SURFACE).pack(anchor="w", fill="x",
                                                     padx=(26, 0))
            treats = self._family_treatments()
            if self.family_model_var.get() == "mixed" and len(treats) >= 3:
                if self.family_reference_var.get() not in [_ALL_PAIRS] + treats:
                    self.family_reference_var.set(_ALL_PAIRS)
                self._combo_row(card, "Compare treatments",
                                self.family_reference_var,
                                [_ALL_PAIRS] + treats,
                                display=lambda v: (tr(v) if v == _ALL_PAIRS
                                                   else trf("Each against {t}", t=v)))
                self._fluid_label(
                    card, tr("Every pair of treatments, or each one against a "
                             "reference (such as control), Holm-corrected "
                             "together across the lights and trials. The "
                             "confidence interval of d is adjusted for the "
                             "same comparisons."),
                    margin=_INDENTED, font=F_SMALL, fg=C_TEXT_2,
                    bg=C_SURFACE).pack(anchor="w", fill="x",
                                       padx=(CARD_PAD + 26, CARD_PAD),
                                       pady=(0, SP_1))
            losses = complete_case_losses(
                self._stats_df, self._condition_families,
                self._resolved_sample_col())
            worst = max(losses.values()) if losses else 0
            if worst and self.family_model_var.get() == "anova":
                self._fluid_label(
                    card, trf("Up to {k} animal(s) have no value in one of "
                              "the conditions for some measurements (a "
                              "missing recording, too few valid trials or a "
                              "removed outlier) and would be left out of "
                              "those repeated-measures tests.", k=worst),
                    margin=_INDENTED, font=F_SMALL, fg=C_WARN,
                    bg=C_SURFACE).pack(anchor="w", fill="x",
                                       padx=(CARD_PAD + 26, CARD_PAD),
                                       pady=(0, SP_2))

        # Heading and row live in ONE container. Packed separately, a
        # re-shown widget lands at the end of the parent rather than back
        # in its place.
        self._ref_block = tk.Frame(card, bg=C_SURFACE)
        self._section(self._ref_block, "REFERENCE GROUP",
                      "Baseline level for the single Between-subjects "
                      "Compare by factor (Dunnett needs exactly one, "
                      "with no other factor active): every other level "
                      "is tested against it. Autodetected by name "
                      "(Control, WT, Baseline, Vehicle...); override "
                      "manually if the default is wrong. It also seeds the "
                      "fold change baseline offered on the Report step, "
                      "which can be changed there without affecting the "
                      "statistics.")
        _row, self._ref_combo = self._combo_row(
            self._ref_block, "Reference group", self.reference_group, [])

        # Shown instead of the block above when Dunnett IS the picked
        # post-hoc mode but the design cannot honour it: Dunnett exists
        # only in hypothesis_contrast.py's single-factor, independent-
        # groups path, so any other design would silently run all pairs.
        self._ref_unsupported_lbl = self._fluid_label(
            card,
            tr("Dunnett needs exactly one Between-subjects factor with no "
               "other factors active. This design will run its own "
               "all-pairs post-hoc instead. Pick \"All pairwise "
               "comparisons\" on the Design step to match what will "
               "actually run, or reduce to a single Between factor to use "
               "Dunnett."),
            margin=260, font=F_SMALL, fg=C_WARN, bg=C_SURFACE)

        self._factor_warning = self._warning_label(card)
        self._factor_warning.pack(fill="x", anchor="w", padx=CARD_PAD,
                                  pady=(SP_2, CARD_PAD))
        self._sync_factor_controls()

    def _on_by_trial(self):
        """Trial switched on or off: the families change, and with them the
        animals a complete-case model would leave out. With one condition
        the trials are the only repeated measures, so the comparison
        follows the Trial switch."""
        self._condition_families = self._detect_families()
        if len(self._family_conditions()) < 2:
            self.test_conditions_var.set(bool(self.by_trial_var.get()))
        self._show_step()

    def _seed_stats_factors(self, cands):
        """The first time Factors opens with nothing picked, start from the
        grouping chosen for Pupil Analysis."""
        if self._stats_seeded:
            return
        self._stats_seeded = True
        if self.compare_cols or self.within_cols:
            return
        cols, split, _colours = self._pre_analysis_grouping()
        if cols == [_TREATMENT]:
            if self._stats_treatment_offered():
                self.treatment_factor = True
                self.test_conditions_var.set(True)
            cols = []
        elif not cols and "Group" in cands:
            cols = ["Group"]
        self.compare_cols = [c for c in cols if c in cands][:3]
        if self.stats_stratify_var.get() == _NONE and split in cands \
                and split not in self.compare_cols:
            self.stats_stratify_var.set(split)

    def _seed_viz_choices(self, cands):
        """The first time Plots opens with nothing picked, start from the
        factors of Statistical Analysis, or else from the grouping chosen
        for Pupil Analysis, with its colours."""
        if self._viz_seeded:
            return
        self._viz_seeded = True
        if self.viz_compare_cols:
            return
        pre_cols, pre_split, pre_colours = self._pre_analysis_grouping()
        stats_cols = list(self.compare_cols) + list(self.within_cols)
        if stats_cols:
            split = self.stats_stratify_var.get()
            cols, split = stats_cols, (None if split == _NONE else split)
        else:
            cols, split = pre_cols, pre_split
        if not cols and "Group" in cands:
            cols = ["Group"]
        self.viz_compare_cols = [c for c in cols if c in cands][:3]
        if self.viz_stratify_var.get() == _NONE and split in cands \
                and split not in self.viz_compare_cols:
            self.viz_stratify_var.set(split)
        # The same groups keep the colours they were given before.
        if self.viz_compare_cols == pre_cols and pre_colours:
            for key, palette in pre_colours.items():
                self.viz_group_colors.setdefault(key, {}).update(palette)
            self.viz_share_palette_var.set("_all" in pre_colours)

    def _collect_factors(self):
        picked = {"between": [], "within": []}
        treatment = False
        for side, _i, var, _combo in getattr(self, "_stats_factor_combos",
                                             []):
            val = (var.get() or "").strip()
            if val == _TREATMENT and self._stats_treatment_offered():
                treatment = True
                continue
            if val and val != _NONE and val not in picked[side]:
                picked[side].append(val)
        self.compare_cols = picked["between"]
        self.within_cols = picked["within"]
        if treatment and not self.treatment_factor:
            # Picking Treatment turns Condition comparison on.
            self.test_conditions_var.set(True)
        self.treatment_factor = treatment

    def _gate_factor_cascade(self):
        """A dropdown is enabled only when the one above it on its own
        side holds a real column, and clearing an upstream resets
        everything below it."""
        by_side = {}
        for side, i, var, combo in getattr(self, "_stats_factor_combos",
                                           []):
            by_side.setdefault(side, []).append((i, var, combo))
        for _side, items in by_side.items():
            items.sort()
            upstream_ok = True
            for i, var, combo in items:
                if i == 0:
                    upstream_ok = (var.get() or "").strip() not in (
                        "", _NONE)
                    continue
                try:
                    combo.configure(state="normal" if upstream_ok
                                    else "disabled")
                except tk.TclError:
                    pass
                if not upstream_ok and var.get() != _NONE:
                    var.set(_NONE)
                upstream_ok = upstream_ok and \
                    (var.get() or "").strip() not in ("", _NONE)

    def _sync_factor_controls(self):
        self._collect_factors()
        self._gate_factor_cascade()
        block = getattr(self, "_ref_block", None)
        if block is not None:
            try:
                first = self._first_factor()
                picked_dunnett = self.posthoc_mode.get() == _POSTHOC_REF
                dunnett_eligible = (self.design_type.get() == "between"
                                    and len(self.compare_cols) == 1)
                unsupported_lbl = getattr(self, "_ref_unsupported_lbl", None)
                if picked_dunnett and dunnett_eligible and first:
                    levels = sorted(str(v) for v in
                                    self._stats_df[first].dropna().unique())
                    self._ref_combo.configure(values=levels)
                    if self.reference_group.get() not in levels:
                        self.reference_group.set(_guess_reference(levels))
                    block.pack(fill="x", before=self._factor_warning)
                    if unsupported_lbl is not None:
                        unsupported_lbl.pack_forget()
                else:
                    block.pack_forget()
                    if unsupported_lbl is not None:
                        if picked_dunnett and not dunnett_eligible:
                            unsupported_lbl.pack(
                                fill="x", anchor="w", padx=CARD_PAD,
                                before=self._factor_warning)
                        else:
                            unsupported_lbl.pack_forget()
            except tk.TclError:
                pass
        warn = getattr(self, "_factor_warning", None)
        if warn is not None:
            ok, why = self._validate_factors()
            try:
                warn.config(text="" if ok else tr(why))
            except tk.TclError:
                pass
        self._refresh_next()

    def _first_factor(self):
        picked = self.compare_cols or self.within_cols
        return picked[0] if picked else None

    def _first_non_repeating_within_factor(self):
        """The first within-side factor pick that does not actually
        repeat per animal — picking one would run to completion but
        silently produce no results.csv. No ordinary metadata column in
        a one-row-per-animal
        metrics report can ever have the same animal appearing at
        2+ levels of it. Returns the column name, or None if every
        within-side pick (if any) is fine."""
        subject_col = self._resolved_sample_col()
        if not subject_col or self._stats_df is None:
            return None
        design = self.design_type.get()
        factors = self.within_cols if design in ("within", "mixed") else []
        for col in factors:
            if col not in self._stats_df.columns:
                continue
            counts = self._stats_df.groupby(subject_col)[col].nunique()
            if len(counts) == 0 or counts.max() < 2:
                return col
        return None

    def _validate_factors(self):
        if not getattr(self, "_stats_factor_combos", None) and \
                not self._condition_families:
            return True, ""
        design = self.design_type.get()
        between, within = self.compare_cols, self.within_cols
        n = len(between) + len(within)
        cond_on = bool(self.test_conditions_var.get() and self._condition_families)
        if self.treatment_factor and not cond_on:
            return False, ("Treatment is tested through Condition "
                           "comparison: turn it on below, or pick another "
                           "factor.")

        if design == "mixed":
            if not between or not within:
                return False, (
                    "A mixed design needs at least one factor on each side: "
                    "one that varies between animals and one that varies "
                    "within them. To compare a factor across the "
                    "conditions instead, use a Between subjects design "
                    "with Condition comparison enabled below."
                    if cond_on else
                    "A mixed design needs at least one factor on each side: "
                    "one that varies between animals and one that varies "
                    "within them.")
            clash = set(between) & set(within)
            if clash:
                return False, trf(
                    "'{column}' is picked on both sides. A column either "
                    "varies between animals or within them, not both.",
                    column=sorted(clash)[0])
        elif n == 0 and not cond_on:
            return False, ("Choose at least one factor to compare, or "
                           "enable Condition comparison below.")

        if n > _MAX_FACTORS:
            return False, trf("At most {n} factors can be compared at once; "
                              "the analysis modules do not go beyond "
                              "three-way designs.", n=_MAX_FACTORS)

        bad = self._first_non_repeating_within_factor()
        if bad:
            conds = ([str(s) for s in self._condition_families[0]["levels"]]
                     if self._condition_families else [])
            message = trf(
                "'{column}' does not repeat per animal in this table (each "
                "{sample} has exactly one value of it), so it cannot be "
                "tested as a Within factor.", column=bad,
                sample=self._resolved_sample_col())
            if conds:
                message += " " + trf(
                    "To compare the conditions ({conds}) instead, enable "
                    "Condition comparison below. It does not need a Within "
                    "or Mixed design at all.", conds=", ".join(conds))
            return False, message

        split = self.stats_stratify_var.get()
        if split != _NONE and split in set(between) | set(within):
            return False, trf(
                "'{column}' is both a factor and the column to split by. "
                "Splitting analyses each of its levels separately, so it "
                "cannot also be compared as a factor within them.",
                column=split)
        return True, ""

    # ── Step: Preprocessing ───────────────────────────────────────────
    def _page_stats_preprocessing(self, parent):
        if self._stats_df is None:
            tk.Label(parent, text=tr("Run Pupil analysis first."),
                     font=F_BODY, bg=C_APP_BG, fg=C_TEXT_2).pack(anchor="w")
            return
        switch = tk.Frame(parent, bg=C_APP_BG)
        switch.pack(fill="x", pady=(0, SP_3))
        SegmentedControl(switch, [("auto", tr("Recommended defaults")),
                                  ("advanced", tr("Advanced"))],
                         self.prep_mode,
                         command=lambda _v: self._toggle_prep_mode()).pack(
            side="left")
        holder = tk.Frame(parent, bg=C_APP_BG)
        holder.pack(fill="both", expand=True)
        self._prep_holder = holder
        self._build_prep_auto(holder)
        self._build_prep_advanced(holder)
        self._toggle_prep_mode()

    def _build_prep_auto(self, holder):
        """Each default as "Name  choice" with its reasoning under it."""
        card = self._card_page(holder)
        self._prep_auto = card._page_wrap
        self._fluid_label(card, tr(_AUTO_INTRO),
                          margin=2 * SP_8 + 2 * CARD_PAD + 40, font=F_BODY,
                          fg=C_TEXT, bg=C_SURFACE).pack(
            anchor="w", padx=CARD_PAD, pady=(CARD_PAD - SP_1, SP_3), fill="x")
        for name, choice, why in _AUTO_ROWS:
            row = tk.Frame(card, bg=C_SURFACE)
            row.pack(fill="x", padx=CARD_PAD, pady=(SP_2, 0))
            tk.Label(row, text=tr(name), font=F_BODY, fg=C_TEXT_2,
                     bg=C_SURFACE, anchor="w").pack(side="left", anchor="n")
            tk.Label(row, text=tr(choice), font=F_BODY_B, fg=C_TEXT,
                     bg=C_SURFACE, anchor="w").pack(side="left", anchor="n",
                                                    padx=(SP_2, 0))
            self._fluid_label(card, tr(why),
                              margin=2 * SP_8 + 2 * CARD_PAD + 40,
                              font=F_SMALL, fg=C_TEXT_2, bg=C_SURFACE).pack(
                anchor="w", padx=CARD_PAD, pady=(SP_1, SP_1), fill="x")
        tk.Frame(card, bg=C_SURFACE, height=CARD_PAD).pack(fill="x")

    def _prep_section(self, holder, title):
        """One card per group of settings, with a two-column grid inside."""
        card = self._card(holder)
        card.pack(fill="x", pady=(0, SP_3))
        tk.Label(card, text=tr(title), font=F_SECTION, fg=C_TEXT,
                 bg=C_SURFACE, anchor="w").pack(anchor="w", padx=CARD_PAD,
                                                pady=(SP_4, SP_2))
        inner = tk.Frame(card, bg=C_SURFACE)
        inner.pack(fill="x", padx=CARD_PAD, pady=(0, SP_4))
        inner.grid_columnconfigure(1, weight=1)
        # One label column for every section, so the controls line up
        # from card to card.
        inner.grid_columnconfigure(0, minsize=getattr(self, "_prep_label_w", 0))
        return inner

    def _grid_combo(self, parent, row, label, var, values, on_change=None):
        tk.Label(parent, text=tr(label), font=F_BODY, fg=C_TEXT,
                 bg=C_SURFACE, anchor="w").grid(row=row, column=0, sticky="w",
                                                padx=(0, SP_4), pady=SP_1)
        RoundedCombobox(parent, values=list(values), textvariable=var,
                        display=tr,
                        on_select=lambda _v=None: (on_change or
                                                   (lambda: None))()
                        ).grid(row=row, column=1, sticky="ew", pady=SP_1)

    def _grid_entry(self, parent, row, label, var, suffix="",
                    on_change=None):
        if on_change is not None:
            var.trace_add("write", lambda *_a: on_change())
        lbl = tk.Label(parent, text=tr(label), font=F_BODY, fg=C_TEXT,
                       bg=C_SURFACE, anchor="w")
        lbl.grid(row=row, column=0, sticky="w", padx=(0, SP_4), pady=SP_1)
        cell = tk.Frame(parent, bg=C_SURFACE)
        cell.grid(row=row, column=1, sticky="w", pady=SP_1)
        RoundedEntry(cell, textvariable=var, fixed_width=80).pack(side="left")
        if suffix:
            tk.Label(cell, text=suffix, font=F_BODY, fg=C_TEXT_2,
                     bg=C_SURFACE).pack(side="left", padx=(SP_2, 0))
        return lbl, cell

    def _build_prep_advanced(self, holder):
        page = ScrollFrame(holder, bg=C_APP_BG)
        inner = page.inner
        self._prep_adv = page
        self._prep_label_w = SP_4 + 8 + max(text_width(tr(t), F_BODY) for t in (
            "Significance threshold α"))
        c = self._prep_section(inner, "Distribution checks")
        # The tests choose between parametric and rank-based (or Welch)
        # versions with their own normality and equal-variance checks,
        # which are fixed, so only the threshold they use is offered.
        self._grid_entry(c, 0, "Significance threshold α", self.alpha,
                         on_change=self._sync_preprocessing)
        self._fluid_label(
            inner, tr("Outliers, missing values and transformations are not "
                      "offered here: Pupil Analysis already removed outliers "
                      "per trial, and nothing is imputed or transformed."),
            margin=2 * SP_8 + 40, font=F_SMALL, fg=C_TEXT_2,
            bg=C_APP_BG).pack(anchor="w", fill="x", pady=(0, SP_2))
        self._pre_warning = self._warning_label(inner)
        self._pre_warning.pack(fill="x", anchor="w", pady=(SP_1, SP_4))

    def _toggle_prep_mode(self):
        auto = getattr(self, "_prep_auto", None)
        adv = getattr(self, "_prep_adv", None)
        if auto is None or adv is None:
            return
        try:
            if self.prep_mode.get() == "advanced":
                auto.pack_forget()
                adv.pack(fill="both", expand=True)
            else:
                adv.pack_forget()
                auto.pack(fill="both", expand=True)
        except tk.TclError:
            pass
        self._sync_preprocessing()



    def _sync_preprocessing(self):
        warn = getattr(self, "_pre_warning", None)
        if warn is not None:
            ok, why = self._validate_preprocessing()
            try:
                warn.config(text="" if ok else tr(why))
            except tk.TclError:
                pass
        self._refresh_next()

    def _validate_preprocessing(self):
        raw = self.alpha.get().strip()
        try:
            val = float(raw)
        except ValueError:
            return False, trf("The significance threshold must be a number, "
                              "not '{value}'.", value=raw)
        if not 0 < val < 1:
            return False, "The significance threshold has to be between 0 and 1."
        return True, ""

    def build_preprocessing_config(self):
        """The engine configuration of the per-animal route: the checks
        chosen here, and nothing that would change a value. "none" for
        missing values matters: the vendored preprocessing otherwise fills
        numeric metadata columns, which is what the pupil metrics are to
        it, with the group median, and would invent the cells left empty
        for having too few valid trials."""
        return {
            "missing_numeric": "none", "missing_categorical": "none",
            "mv_drop_pct": 0.0, "outlier_detect": "none",
            "outlier_scope": "group", "outlier_replacement": "flag",
            "normality": "auto",
            "homoscedasticity": "levene",
            "transform": "none", "transform_scope": "non_normal",
            "alpha": float(self.alpha.get()),
        }

    # ── Step: Report ─────────────────────────────────────────────────
    def _page_stats_report(self, parent):
        if self._stats_df is None:
            tk.Label(parent, text=tr("Run Pupil analysis first."),
                     font=F_BODY, bg=C_APP_BG, fg=C_TEXT_2).pack(anchor="w")
            return
        card = self._card_page(parent)
        self._section(
            card, "FOLD CHANGE",
            "The baseline the report's log₂ fold change is measured "
            "against, for the first Compare by factor. Changing it only "
            "changes the report.")
        first = self._first_factor()
        levels = (sorted(str(v) for v in
                         self._stats_df[first].dropna().unique())
                  if first else [])
        if self.report_reference.get() not in levels:
            self.report_reference.set(
                self.reference_group.get() if
                self.reference_group.get() in levels
                else _guess_reference(levels))
        self._combo_row(card, "Reference group", self.report_reference,
                        levels)
        self._section(card, "SECTIONS",
                      "Unchecking a section skips its figures and the "
                      "computation behind them.")
        for title, desc in _REPORT_ALWAYS:
            row = tk.Frame(card, bg=C_SURFACE)
            row.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))
            head = tk.Frame(row, bg=C_SURFACE)
            head.pack(fill="x")
            box = CheckBox(head, text=tr(title),
                           variable=tk.BooleanVar(value=True),
                           font=F_BODY_B)
            box.pack(side="left")
            box.configure(state="disabled")
            tk.Label(head, text=tr("always included"), font=F_SMALL,
                     fg=C_TEXT_3, bg=C_SURFACE).pack(side="left",
                                                     padx=(SP_2, 0))
            self._fluid_label(row, tr(desc), margin=300, font=F_SMALL,
                              fg=C_TEXT_2, bg=C_SURFACE).pack(
                anchor="w", padx=(26, 0), fill="x")
        for key, title, desc in _REPORT_SECTIONS:
            row = tk.Frame(card, bg=C_SURFACE)
            row.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))
            CheckBox(row, text=tr(title), variable=self.section_vars[key],
                     font=F_BODY_B).pack(anchor="w")
            self._fluid_label(row, tr(desc), margin=300, font=F_SMALL,
                              fg=C_TEXT_2, bg=C_SURFACE).pack(
                anchor="w", padx=(26, 0), fill="x")
        tk.Frame(card, bg=C_DIVIDER, height=1).pack(fill="x", padx=CARD_PAD,
                                                    pady=(SP_3, 0))
        self._summary_lbl = self._fluid_label(
            card, self._run_summary(), margin=260, font=F_SMALL,
            bg=C_SURFACE, fg=C_TEXT_2)
        self._summary_lbl.pack(fill="x", anchor="w", padx=CARD_PAD,
                               pady=(SP_3, CARD_PAD))

    def _run_summary(self):
        design = tr(_DESIGN_NAMES.get(self.design_type.get(),
                                      self.design_type.get()))
        factors = ", ".join(self.compare_cols + self.within_cols)
        cond_on = bool(self.test_conditions_var.get()
                       and self._condition_families)
        if factors:
            parts = [trf("{design} design on {factors}", design=design,
                         factors=factors)]
        elif cond_on:
            parts = [trf("Condition comparison across {conds}",
                         conds=", ".join(self._family_conditions()))]
        else:
            parts = [trf("{design} design on {factors}", design=design,
                         factors=tr("(none)"))]
        if cond_on and factors:
            parts.append(tr("plus Condition comparison"))
        if cond_on and self.by_trial_var.get():
            parts.append(tr("with Trial as a factor"))
        split = self.stats_stratify_var.get()
        if split and split != _NONE:
            parts.append(trf("split by {column}", column=split))
        parts.append(trf("{n} measurements", n=len(self._tested_measures())))
        return "  ·  ".join(parts)

    def _do_run_stats(self):
        try:
            self._do_run_animal_route()
        except Exception as exc:                       # noqa: BLE001
            if isinstance(exc, _design_error()):
                self.root.after(0, self._run_failed, str(exc))
                return
            import traceback
            try:
                with open(os.path.join(self._out_dir(), "error.log"), "w",
                          encoding="utf-8") as fh:
                    fh.write(traceback.format_exc())
            except OSError:
                pass
            self.root.after(0, self._run_failed, str(exc))

    def _do_run_animal_route(self):
        """The suite's route on the per-animal table: the five engines, and
        every metric across its conditions (Condition comparison)."""
        stats_dir = self._stats_dir()
        reports_dir = self._reports_dir()
        os.makedirs(stats_dir, exist_ok=True)
        os.makedirs(reports_dir, exist_ok=True)
        cfg = self.build_preprocessing_config()
        split = self.stats_stratify_var.get()
        group_cols = [c for c in (self.compare_cols + self.within_cols
                                  + ([split] if split != _NONE else []))
                      if c]
        self._post(5, "Preparing the table…")
        fd, analysis_input = tempfile.mkstemp(suffix=".csv")
        os.close(fd)
        try:
            self._stats_df.to_csv(analysis_input, index=False)
            preprocessing_traces = process_preprocessing(
                analysis_input, stats_dir, group_cols=group_cols,
                average_trials=False, config=cfg,
                subject_col=self._resolved_sample_col(),
                column_groups=self._transform_groups())
        finally:
            try:
                os.remove(analysis_input)
            except OSError:
                pass
        pre_csv = os.path.join(stats_dir, "preprocessed.csv")
        # "Drop rows" / "Drop row" remove every row holding a missing value or
        # an outlier in ANY measurement, which on a wide table can leave
        # nothing to test; say so instead of failing further down.
        n_kept = len(pd.read_csv(pre_csv, usecols=[0]))
        if n_kept < 3 <= len(self._stats_df):
            raise RuntimeError(trf(
                "Preprocessing kept {k} of {n} rows: the Drop rows / Drop "
                "row options remove every row with a missing value or an "
                "outlier in any measurement. Choose another option on the "
                "Preprocessing step.", k=n_kept, n=len(self._stats_df)))
        self._post(35, "Running the analysis…")

        def progress(current, total, label):
            self._post(35 + int(current / max(total, 1) * 35),
                       f"Analysing · {label}")

        cond_on = bool(self.test_conditions_var.get()
                       and self._condition_families)
        fam_cols = (family_columns(self._condition_families) if cond_on
                    else set())
        if cond_on and self.by_trial_var.get():
            # A metric tested trial by trial is not untested because its
            # trial-averaged columns were left out of the model.
            by_trial_metrics = {f["name"] for f in self._condition_families
                                if any(t is not None
                                       for t in f.get("trials", []))}
            fam_cols |= {c for c in self._tested_measures()
                         if (parse_condition_col(c) or (None, None))[1]
                         in by_trial_metrics}
        selected = [c for c in self._tested_measures() if c not in fam_cols]
        n_factors = len(self.compare_cols) + len(self.within_cols)
        strat = [split] if split != _NONE else None
        clear_previous_results(stats_dir)
        with capture_output() as test_log:
            module = None
            if n_factors > 0 and selected:
                module = run_analysis(
                    pre_csv, stats_dir, design=self.design_type.get(),
                    compare_cols=self.compare_cols,
                    within_cols=self.within_cols,
                    stratify_col=None if split == _NONE else split,
                    subject_col=self._resolved_sample_col(),
                    random_col=self._resolved_random_col(),
                    reference_group=(self.reference_group.get()
                                     if self.posthoc_mode.get() ==
                                     _POSTHOC_REF else None),
                    config=cfg, selected_variables=selected,
                    on_progress=progress)
            if cond_on:
                self._post(75, "Testing across conditions…")
                by_trial = bool(self.by_trial_var.get())
                process_condition_families(
                    pre_csv, stats_dir, compare_cols=self.compare_cols,
                    within_cols=self.within_cols,
                    random_col=self._resolved_random_col(),
                    subject_col=self._resolved_sample_col(),
                    stratify_cols=strat,
                    selected_variables=(
                        self._tested_measures()
                        + (self._stats_classification.get("per_trial", [])
                           if by_trial else [])),
                    on_progress=family_progress_marker, config=cfg,
                    by_trial=by_trial, model=self.family_model_var.get(),
                    reference_treatment=self._family_reference())
        record_not_analysed(
            pre_csv, stats_dir, selected, strat[0] if strat else None,
            test_log.getvalue(),
            families=self._condition_families if cond_on else None,
            untested_reason=(None if module else (
                "Recorded under one condition only, and no factor was "
                "chosen to compare it by.")))
        self._post(88, "Correcting across measurements…")
        summary_csv = build_summary(
            stats_dir, alpha=cfg["alpha"], config=cfg,
            module=module or "condition_families",
            design=self.design_type.get(),
            preprocessing_traces=preprocessing_traces,
            primary=self.primary_measures)
        # Statistics.xlsx beside the summary: results, descriptives
        # (mean ± SD), pairwise comparisons, methods and settings.
        try:
            write_stats_workbook(
                stats_dir, {"design": self.design_type.get(),
                            "module": module, "preprocessing": cfg,
                            "provenance": provenance(
                                APP_NAME, APP_VERSION, data_folder=self.data_var.get(),
                                files=[os.path.join(stats_dir, "preprocessed.csv")])},
                subject_word="animal")
        except Exception as exc:                   # noqa: BLE001
            print(f"  [workbook] not written: {exc}")
        self._post(90, "Writing the report…")
        meta = {
            "title": "Statistical analysis report",
            "project": self.project_var.get().strip() or APP_NAME,
            "source": os.path.basename(self._stats_source_path or ""),
            "design": self.design_type.get(),
            "module": module or "condition_families",
            "compare_cols": self.compare_cols,
            "within_cols": self.within_cols,
            "stratify_col": None if split == _NONE else split,
            "subject_col": self._resolved_sample_col(),
            "posthoc_mode": self.posthoc_mode.get(),
            "reference_group": self.report_reference.get(),
            "alpha": cfg["alpha"], "n_samples": int(len(self._stats_df)),
            "preprocessing": cfg,
            "not_analysed": self._not_analysed_rows(),
        }
        reports = build_reports(
            summary_csv, reports_dir, meta=meta,
            posthoc_csv=os.path.join(stats_dir, "posthoc.csv"),
            preprocessed_path=pre_csv,
            sections=[k for k, v in self.section_vars.items() if v.get()])
        self.report_paths = reports
        self.report_path = reports[0] if reports else None
        self.root.after(0, self._run_finished, stats_dir)

    def _saved_protocol(self):
        path = os.path.join(self._response_dir(), "protocol.json")
        try:
            with open(path, encoding="utf-8") as fh:
                return json.load(fh).get("protocol") or []
        except (OSError, ValueError):
            return self._protocol()

    # ── Output paths ──────────────────────────────────────────────────
    def _out_dir(self):
        return os.path.join(self.output_var.get().strip(),
                            self.project_var.get().strip())

    def _pupil_dir(self):
        return os.path.join(self._out_dir(), "(1) Pupil analysis")

    def _response_dir(self):
        return os.path.join(self._pupil_dir(), "(2) response")

    # ── Results Visualization (Plots) mode ──────────────────────────────
    # The suite's Plots mode with the conditions as the x-axis, plus the
    # group curves redrawn with this mode's own groups and colours. It
    # reuses Statistical Analysis's loaded table rather than a second copy.
    def _page_viz_data(self, parent):
        """The same table and grid as Statistical Analysis's Metadata step,
        already loaded (and possibly edited) there."""
        self._page_report_table(
            parent,
            "Review and edit the columns available to group and colour "
            "your figures by. Add a new one, rename an existing one, or fix "
            "a typo.",
            "{n} metric columns found; each metric becomes its own figure "
            "on the next step, across its conditions.")

    def _collect_viz_compare(self):
        picked = []
        for _i, var, _combo in getattr(self, "_viz_compare_combos", []):
            val = (var.get() or "").strip()
            if val and val != _NONE and val not in picked:
                picked.append(val)
        self.viz_compare_cols = picked

    def _gate_viz_cascade(self):
        """Same cascade-gating rule as Statistical Analysis's own
        Factors step (_gate_factor_cascade) — a dropdown is enabled
        only once the one above it holds a real column."""
        items = sorted(getattr(self, "_viz_compare_combos", []),
                       key=lambda t: t[0])
        upstream_ok = True
        for i, var, combo in items:
            if i == 0:
                # Treatment varies within an animal: it is compared on
                # its own (a metadata column can still split the figures).
                upstream_ok = (var.get() or "").strip() not in \
                    ("", _NONE, _TREATMENT)
                continue
            try:
                combo.configure(state="normal" if upstream_ok
                                else "disabled")
            except tk.TclError:
                pass
            if not upstream_ok and var.get() != _NONE:
                var.set(_NONE)
            upstream_ok = upstream_ok and \
                (var.get() or "").strip() not in ("", _NONE)

    def _viz_candidates(self):
        """Compare by choices in Plots: Treatment first when the table's
        conditions name two or more treatments (and the metadata has no
        Treatment column of its own), then the grouping columns."""
        cands = self._factor_candidates()
        if self._stats_df is not None and _TREATMENT not in cands and \
                len(table_treatments(list(self._stats_df.columns))) >= 2:
            return [_TREATMENT] + cands
        return cands

    def _viz_group_values(self):
        """The group keys 'GROUPS TO PLOT' offers a swatch for: the raw
        values of the one Compare-by column for a single factor, or the
        ' · '-joined cartesian product of every factor's own values for
        2-3 — matching the _viz_group virtual column _do_run_viz
        synthesizes at run time exactly (see _prepare_source there), so
        a colour picked here targets the same key the actual run will
        group by."""
        cols = self.viz_compare_cols
        if not cols or self._stats_df is None:
            return []
        df = self._stats_df
        if cols == [_TREATMENT] and _TREATMENT not in df.columns:
            return table_treatments(list(df.columns))
        if len(cols) == 1:
            return sorted({group_key(v) for v in
                          df[cols[0]].dropna().unique()})
        import itertools
        per_col = [sorted({group_key(v) for v in df[c].dropna().unique()})
                  for c in cols]
        return [" · ".join(parts) for parts in itertools.product(*per_col)]

    def _pick_viz_colour(self, model_key, group_val, swatch):
        """The shared colour picker, writing into
        self.viz_group_colors[model_key]."""
        block = self.viz_group_colors.setdefault(model_key, {})

        def _set(hx):
            block[group_val] = hx
            try:
                swatch.configure(bg=hx)
            except tk.TclError:
                pass
        self._pick_colour(group_val, block.get(group_val, ""), _set,
                          subtitle="" if model_key == "_all" else model_key)

    def _render_viz_group_block(self, parent, model_key, values):
        block = self.viz_group_colors.setdefault(model_key, {})
        row = tk.Frame(parent, bg=C_SURFACE)
        row.pack(fill="x")
        for i, val in enumerate(values):
            if val not in block:
                block[val] = _GROUP_COLORS[i % len(_GROUP_COLORS)]
            cell = tk.Frame(row, bg=C_SURFACE)
            cell.pack(side="left", padx=(0, SP_4), pady=SP_1)
            swatch = tk.Frame(cell, bg=block[val], width=22, height=22,
                              highlightthickness=1,
                              highlightbackground=C_BORDER)
            swatch.pack(side="left", padx=(0, 6))
            swatch.bind("<Button-1>",
                        lambda _e, mk=model_key, v=val, sw=swatch:
                            self._pick_viz_colour(mk, v, sw))
            tk.Label(cell, text=val, font=F_BODY, bg=C_SURFACE,
                     fg=C_TEXT).pack(side="left")

    def _render_viz_groups(self, parent):
        for w in parent.winfo_children():
            w.destroy()
        if self._stats_df is None or not self.viz_compare_cols:
            tk.Label(parent, text=tr("Pick at least one Compare by column "
                                     "above."),
                     font=F_SMALL, bg=C_SURFACE, fg=C_TEXT_2).pack(anchor="w")
            return
        values = self._viz_group_values()
        if not values:
            tk.Label(parent, text=tr("No group values found."),
                     font=F_SMALL, bg=C_SURFACE, fg=C_TEXT_2).pack(anchor="w")
            return
        strat = self.viz_stratify_var.get()
        share = self.viz_share_palette_var.get() or strat == _NONE
        if share:
            self._render_viz_group_block(parent, "_all", values)
        else:
            strata = sorted({group_key(v) for v in
                             self._stats_df[strat].dropna().unique()})
            for s in strata:
                tk.Label(parent, text=s, font=F_BODY_B, fg=C_TEXT,
                         bg=C_SURFACE, anchor="w").pack(anchor="w",
                                                        pady=(SP_2, 0))
                self._render_viz_group_block(parent, s, values)

    def _sync_viz_controls(self):
        self._collect_viz_compare()
        self._gate_viz_cascade()
        combo = getattr(self, "_viz_split_combo", None)
        if combo is not None:
            try:
                cands = self._factor_candidates()
                split_values = [_NONE] + [c for c in cands
                                          if c not in self.viz_compare_cols]
                combo.configure(values=split_values)
                if self.viz_stratify_var.get() not in split_values:
                    self.viz_stratify_var.set(_NONE)
            except tk.TclError:
                pass
        share = getattr(self, "_viz_share_box", None)
        if share is not None:
            try:
                share.configure(state="normal"
                                if self.viz_stratify_var.get() != _NONE
                                else "disabled")
            except tk.TclError:
                pass
        groups_wrap = getattr(self, "_viz_groups_wrap", None)
        if groups_wrap is not None:
            try:
                self._render_viz_groups(groups_wrap)
            except tk.TclError:
                pass
        warn = getattr(self, "_viz_warning", None)
        if warn is not None:
            ok, why = self._validate_viz_figures()
            try:
                warn.config(text="" if ok else tr(why))
            except tk.TclError:
                pass
        self._refresh_next()

    def _page_viz_figures(self, parent):
        if self._stats_df is None:
            tk.Label(parent, text=tr("Run Pupil analysis first."),
                     font=F_BODY, bg=C_APP_BG, fg=C_TEXT_2).pack(anchor="w")
            return
        cands = self._factor_candidates()
        if not self._viz_candidates():
            self._fluid_label(
                parent,
                tr("No grouping column has two or more levels, so there is "
                   "nothing to plot by. Go back to Data and check your "
                   "grouping columns."),
                font=F_BODY, bg=C_APP_BG, fg=C_WARN).pack(fill="x",
                                                          anchor="w")
            return

        card = self._card_page(parent)
        self._section(card, "DATA DESIGN",
                      "Up to three columns combine into one grouping (e.g. "
                      "\"Female · WT\"), used to colour and split every "
                      "figure.")
        # Start from the columns picked on an earlier visit, or the first
        # time from Statistical Analysis's factors.
        compare_cands = self._viz_candidates()
        self._seed_viz_choices(compare_cands)
        previous = [c for c in self.viz_compare_cols if c in compare_cands]
        self._viz_compare_combos = []
        labels = ["Compare by", "Compare by (2nd)", "Compare by (3rd)"]
        for i, label in enumerate(labels):
            start = previous[i] if i < len(previous) else _NONE
            var = tk.StringVar(value=start)
            _row, combo = self._combo_row(
                card, label, var, ([_NONE] + cands) if i else compare_cands,
                on_change=self._sync_viz_controls)
            var.trace_add("write",
                          lambda *_a: self._sync_viz_controls())
            self._viz_compare_combos.append((i, var, combo))

        tk.Frame(card, bg=C_DIVIDER, height=1).pack(
            fill="x", padx=CARD_PAD, pady=(SP_3, SP_2))
        _row, self._viz_split_combo = self._combo_row(
            card, "Split by", self.viz_stratify_var,
            [_NONE] + cands, on_change=self._sync_viz_controls)
        self._fluid_label(
            card, tr("Runs the figures separately for each level of this "
                     "column, one subfolder per level."),
            margin=_INDENTED, font=F_SMALL, fg=C_TEXT_2, bg=C_SURFACE).pack(
            anchor="w", fill="x", padx=(CARD_PAD + LABEL_W, CARD_PAD),
            pady=(0, SP_1))
        self._viz_share_box = CheckBox(
            card, text=tr("Use the same palette across strata"),
            variable=self.viz_share_palette_var,
            command=self._sync_viz_controls)
        self._viz_share_box.pack(anchor="w",
                                 padx=(CARD_PAD + LABEL_W, CARD_PAD),
                                 pady=(SP_1, SP_2))

        self._section(card, "GROUPS TO PLOT",
                      "One colour per group. Click a swatch to open the "
                      "colour picker.")
        self._viz_groups_wrap = tk.Frame(card, bg=C_SURFACE)
        self._viz_groups_wrap.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))

        self._section(card, "PLOT TYPES")
        types_row = tk.Frame(card, bg=C_SURFACE)
        types_row.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))
        for key, label in (("lineplots", "Lineplots"),
                           ("barplots", "Barplots"),
                           ("heatmaps", "Heatmaps"),
                           ("curves", "Group curves"),
                           ("dumbbells", "Dumbbells")):
            CheckBox(types_row, text=tr(label),
                     variable=self.viz_plot_types[key], font=F_BODY_B,
                     command=self._show_step).pack(
                side="left", padx=(0, SP_6))
        if self.viz_plot_types["dumbbells"].get():
            self._dumbbell_editor(card)

        self._viz_warning = self._warning_label(card)
        self._viz_warning.pack(fill="x", anchor="w", padx=CARD_PAD,
                               pady=(SP_1, CARD_PAD))
        self._sync_viz_controls()

    def _dumbbell_editor(self, card):
        """The metric pairs a dumbbell joins: start (open circle) to end
        (filled circle), one figure per pair."""
        from plr_metrics import METRIC_LABELS, TRIAL_METRICS
        self._section(card, "DUMBBELL PAIRS",
                      "Each pair draws the median of the first metric (open "
                      "circle) joined to the median of the second (filled "
                      "circle), per group and condition, or per trial when "
                      "compared by treatment.")
        names = list(TRIAL_METRICS)
        show = lambda m: tr(METRIC_LABELS.get(m, m))       # noqa: E731
        wrap = tk.Frame(card, bg=C_SURFACE)
        wrap.pack(fill="x", padx=CARD_PAD, pady=(0, SP_2))
        for i, pair in enumerate(self.viz_dumbbell_pairs):
            row = tk.Frame(wrap, bg=C_SURFACE)
            row.pack(fill="x", pady=(0, SP_1))
            for j in (0, 1):
                var = tk.StringVar(value=pair[j])

                def _set(_v=None, i=i, j=j, var=var):
                    self.viz_dumbbell_pairs[i][j] = var.get()
                RoundedCombobox(row, values=names, textvariable=var,
                                display=show, on_select=_set).pack(
                    side="left", fill="x", expand=True,
                    padx=(0, SP_1) if j == 0 else (SP_1, SP_2))

            def _drop(i=i):
                del self.viz_dumbbell_pairs[i]
                self._show_step()
            RoundedButton(row, text=tr("Remove"), command=_drop,
                          variant="ghost", height=26).pack(side="left")

        def _add():
            self.viz_dumbbell_pairs.append(["t50_s", "t90_s"])
            self._show_step()
        RoundedButton(wrap, text=tr("Add pair"), command=_add,
                      variant="secondary", height=26).pack(anchor="w",
                                                           pady=(SP_1, 0))

    def _validate_viz_figures(self):
        if not self.viz_compare_cols:
            return False, "Choose at least one Compare by column."
        if not any(v.get() for v in self.viz_plot_types.values()):
            return False, "Check at least one plot type."
        if self.viz_plot_types["dumbbells"].get() and not any(
                a and b and a != b for a, b in self.viz_dumbbell_pairs):
            return False, "Add a dumbbell pair of two different metrics."
        return True, ""

    def _do_run_viz(self):
        try:
            viz_dir = self._viz_dir()
            os.makedirs(viz_dir, exist_ok=True)

            n_factors = len(self.viz_compare_cols)
            effective_compare = ("_viz_group" if n_factors >= 2
                                 else self.viz_compare_cols[0])
            strat = (None if self.viz_stratify_var.get() == _NONE
                    else self.viz_stratify_var.get())
            share = self.viz_share_palette_var.get() or not strat

            fd, analysis_input = tempfile.mkstemp(suffix=".csv")
            os.close(fd)

            def _prepare_source(filter_col=None, filter_val=None):
                """Read the just-written source, optionally keep only
                one stratum's rows, canonicalize every Compare-by
                column's own values, and (for 2-3 factors) synthesize
                the _viz_group virtual column exactly the way
                _viz_group_values above computes its own colour-picker
                keys — a group comparison downstream is an exact
                string match against the palette's own keys, and
                re-loading a CSV re-infers dtype (14 comes back an
                int, never equal to the string key it was matched
                to)."""
                d = pd.read_csv(analysis_input)
                if self.viz_compare_cols == [_TREATMENT] and \
                        _TREATMENT not in d.columns:
                    # One row per animal and treatment.
                    d = treatment_long(d)
                if filter_col is not None:
                    d = d[d[filter_col].map(group_key) ==
                         group_key(filter_val)]
                if d.empty:
                    return None
                for c in self.viz_compare_cols:
                    d[c] = d[c].map(group_key)
                if n_factors >= 2:
                    d["_viz_group"] = d[self.viz_compare_cols].astype(
                        str).agg(" · ".join, axis=1)
                fd2, tmp = tempfile.mkstemp(suffix=".csv")
                os.close(fd2)
                d.to_csv(tmp, index=False)
                return tmp

            def progress(current, total, label):
                pct = 5 + int((current / max(total, 1)) * 90)
                self._post(pct, f"Plotting · {label}")

            plot_types = {k for k, v in self.viz_plot_types.items()
                         if v.get()}
            curves_path = os.path.join(self._response_dir(),
                                       "curves_per_animal.csv.gz")
            protocol = self._saved_protocol()

            try:
                self._stats_df.to_csv(analysis_input, index=False)
                self._post(5, "Generating figures…")

                if share:
                    # Model A: one shared palette, one dispatch call —
                    # process_plots_pupil's own stratify_cols does
                    # the per-stratum folder split internally, all
                    # sharing this one palette.
                    src = _prepare_source()
                    if src:
                        try:
                            process_plots_pupil(
                                src, viz_dir, effective_compare,
                                self.viz_group_colors.get("_all", {}),
                                on_progress=progress,
                                stratify_cols=[strat] if strat else None,
                                plot_types=plot_types,
                                curves_path=curves_path, protocol=protocol,
                                dumbbell_pairs=[tuple(p) for p in
                                                self.viz_dumbbell_pairs
                                                if p[0] and p[1] and p[0] != p[1]])
                        finally:
                            try:
                                os.remove(src)
                            except OSError:
                                pass
                else:
                    # Model B: one independent palette per stratum
                    # level, one call each, into its own subfolder.
                    # Each call's own on_progress reports LOCAL
                    # current/total (that stratum's own plot count),
                    # so passing the plain `progress` closure straight
                    # through made the bar restart near 0% at the start
                    # of every stratum instead of climbing once across
                    # the whole run. `_stratum_progress`
                    # instead maps each stratum's own local fraction onto
                    # that stratum's own SLICE of the overall 5-95% span
                    # (matching VisoTrace's own global step-counter
                    # approach for its Plots-mode Model B loop), so the
                    # bar only ever climbs.
                    strata = sorted({group_key(v) for v in
                                    self._stats_df[strat].dropna()
                                    .unique()})
                    n_strata = max(len(strata), 1)

                    def _stratum_progress(idx):
                        def _p(current, total, label):
                            local = current / max(total, 1)
                            pct = 5 + int(((idx + local) / n_strata) * 90)
                            self._post(pct, f"Plotting · {label}")
                        return _p

                    for idx, s in enumerate(strata):
                        src = _prepare_source(strat, s)
                        if not src:
                            continue
                        try:
                            process_plots_pupil(
                                src, os.path.join(viz_dir, safe_folder_name(s)),
                                effective_compare,
                                self.viz_group_colors.get(s, {}),
                                on_progress=_stratum_progress(idx),
                                stratify_cols=None,
                                plot_types=plot_types,
                                curves_path=curves_path, protocol=protocol,
                                dumbbell_pairs=[tuple(p) for p in
                                                self.viz_dumbbell_pairs
                                                if p[0] and p[1] and p[0] != p[1]])
                        finally:
                            try:
                                os.remove(src)
                            except OSError:
                                pass
            finally:
                try:
                    os.remove(analysis_input)
                except OSError:
                    pass

            self._post(100, "Done.")
            self.root.after(0, self._run_finished, viz_dir)
        except Exception as exc:                       # noqa: BLE001
            import traceback
            try:
                with open(os.path.join(self._out_dir(), "error.log"), "w",
                        encoding="utf-8") as fh:
                    fh.write(traceback.format_exc())
            except OSError:
                pass
            self.root.after(0, self._run_failed, str(exc))

    # ── Output paths ──────────────────────────────────────────────────
    def _stats_dir(self):
        return os.path.join(self._out_dir(), "(2) Statistical analysis")

    def _reports_dir(self):
        return os.path.join(self._out_dir(), "(4) VisoPupil reports")

    def _viz_dir(self):
        return os.path.join(self._out_dir(), "(3) Results visualization")

    # ── Run ───────────────────────────────────────────────────────────
    def _start_run(self):
        if self._running:
            return
        # Every run leaves the exact settings that produced it next to its
        # results, and lists them under Recent analyses.
        try:
            os.makedirs(self._out_dir(), exist_ok=True)
            self._write_analysis(os.path.join(
                self._out_dir(), f"{APP_NAME} analysis{ANALYSIS_EXT}"))
        except OSError:
            pass
        self._running = True
        self._run_end = None
        self._cancel_event = threading.Event()
        self._run_started = time.time()
        self._show_running()
        target = {"pupil": self._do_run_pupil,
                  "stats": self._do_run_stats,
                  "viz": self._do_run_viz}.get(
            self.mode, self._do_run_pupil)
        threading.Thread(target=target, daemon=True).start()

    def _post(self, pct, message):
        """Progress from the worker thread. Tk is not thread-safe, so every
        widget touch is marshalled back onto the main loop."""
        def apply():
            try:
                self.progress.set(pct)
                self._pct_lbl.config(text=f"{int(pct)} %")
                self.status_lbl.config(text=tr(message))
            except (AttributeError, tk.TclError):
                pass
        self.root.after(0, apply)

    def _do_run_pupil(self):
        """Cleaning, per-trial metrics, outliers, the per-animal table, the
        group curves, then the Pupil analysis report."""
        try:
            out_root = self._pupil_dir()
            os.makedirs(out_root, exist_ok=True)
            self._refresh_recordings()
            recordings = [dict(r) for r in self._recordings]
            issues = list(self._intake["issues"])
            changed = self._filters_changed()
            if changed:
                issues.append({"level": "warn", "folder": "", "video": "",
                               "message": "Station filters changed in "
                               "VisoPupil: " + ", ".join(changed)})
            cols = self._resolved_pupil_compare_cols()
            by_treatment = cols == [_TREATMENT]
            split = self._resolved_pupil_split()
            group_colors = self._pupil_palette("_all")
            per_stratum = bool(split) and \
                not self.pupil_share_palette_var.get()
            grouping = dict(
                group_col=_TREATMENT if by_treatment else None,
                group_cols=[] if by_treatment else cols,
                group_colors=group_colors, stratify_col=split,
                group_colors_by_stratum=(
                    {st: self._pupil_palette(st)
                     for st in self._pupil_strata()}
                    if per_stratum else None))

            def progress(pct, label):
                self._post(min(97, pct), label)
            self._post(1, "Starting…")
            result = run_pupil_analysis(
                recordings, out_root, self._protocol(),
                settings=self._pupil_settings(),
                metadata=self._pupil_metadata_lookup(),
                **grouping,
                on_progress=progress, issues=issues,
                stations=self._intake["stations"],
                cancel=self._cancel_event,
                n_workers=max(1, (os.cpu_count() or 2) - 1),
                id_normaliser=normalize_id)
            self._last_counts = result["counts"]
            self._post(98, "Writing the report…")
            path = generate_report(
                self.project_var.get().strip(), out_root,
                group_col=_TREATMENT if by_treatment else None,
                group_cols=None if by_treatment else cols,
                group_colors=None if per_stratum else group_colors)
            self.report_paths = [path]
            self.report_path = path
            self.root.after(0, self._run_finished, out_root)
        except Exception as exc:                       # noqa: BLE001
            if type(exc).__name__ == "Cancelled":
                self.root.after(0, self._run_failed, tr("Cancelled."))
                return
            import traceback
            try:
                with open(os.path.join(self._out_dir(), "error.log"), "w",
                          encoding="utf-8") as fh:
                    fh.write(traceback.format_exc())
            except OSError:
                pass
            self.root.after(0, self._run_failed, str(exc))

    def _run_finished(self, out_dir):
        self._running = False
        self._run_end = ("done", out_dir)
        # Guarded: a run can finish after the user has navigated away, and
        # a completed analysis must not be lost to a destroyed widget.
        done_title = {"pupil": "Pupil analysis complete",
                      "stats": "Analysis complete",
                      "viz": "Figures ready"}.get(self.mode, "Done")
        for action in (lambda: self.progress.set(100),
                       lambda: self._pct_lbl.config(text="100 %"),
                       lambda: self._run_title.config(text=tr(done_title),
                                                      fg=C_SUCCESS),
                       lambda: self.status_lbl.config(
                           text=self._run_outcome()),
                       lambda: self.cancel_btn.configure(text=tr("Back"),
                                                         state="normal"),
                       self._render_sidebar,
                       self._show_run_links):
            try:
                action()
            except (AttributeError, tk.TclError):
                pass

    def _run_failed(self, message, notify=True):
        self._running = False
        self._run_end = ("failed", message)
        for action in (lambda: self.progress.set(0),
                       lambda: self._pct_lbl.config(text=""),
                       lambda: self._run_title.config(
                           text=tr("The analysis stopped"), fg=C_DANGER),
                       lambda: self.cancel_btn.configure(text=tr("Back"),
                                                         state="normal"),
                       lambda: self.status_lbl.config(text=message),
                       self._render_sidebar):
            try:
                action()
            except (AttributeError, tk.TclError):
                pass
        if notify:
            messagebox.showerror(
                f"{APP_NAME}: " + tr("the analysis stopped"), message)

    def _open_report(self):
        if self.report_path and os.path.isfile(self.report_path):
            open_path(os.path.abspath(self.report_path))

    def _open_folder(self):
        path = self._out_dir()
        if os.path.isdir(path):
            open_path(os.path.abspath(path))

    # ── Running page ──────────────────────────────────────────────────
    def _show_running(self):
        """A page of its own while the analysis runs: nothing to fill in,
        so no form; a card with the progress, then the result and the
        buttons that open it."""
        self._view = "run"
        self._clear_body()
        self.nav_wrap.pack(fill="x", side="bottom", before=self.body)
        self._render_sidebar()
        th = self._theme()

        # Only Cancel while running: Back and Next would leave the page
        # mid-analysis with no way to see it finish.
        for btn in (self.home_btn, self.back_btn, self.next_btn):
            btn.pack_forget()
        self.cancel_btn.configure(text=tr("Cancel"), state="normal")
        self.cancel_btn.pack(side="right")
        self._nav_msg.configure(text="")

        holder = tk.Frame(self.body, bg=C_APP_BG)
        holder.pack(fill="both", expand=True)
        card = self._card(holder)
        card.place(relx=0.5, rely=0.42, anchor="center", width=600)
        inner = tk.Frame(card, bg=C_SURFACE)
        inner.pack(fill="both", expand=True, padx=SP_8, pady=SP_8)

        title = {"pupil": "Running the pupil analysis",
                 "stats": "Running the analysis",
                 "viz": "Generating the figures"}.get(self.mode, "Running")
        self._run_title = tk.Label(inner, text=tr(title), font=F_SECTION,
                                   fg=C_TEXT, bg=C_SURFACE, anchor="w")
        self._run_title.pack(fill="x")
        self.status_lbl = tk.Label(inner, text=tr("Starting…"),
                                   font=F_SMALL, fg=C_TEXT_2, bg=C_SURFACE,
                                   wraplength=520, justify="left",
                                   anchor="w")
        self.status_lbl.pack(fill="x", pady=(SP_1, SP_4))
        bar_row = tk.Frame(inner, bg=C_SURFACE)
        bar_row.pack(fill="x")
        self.progress = GradientProgressBar(bar_row, width=472, height=6,
                                            bg=C_SURFACE)
        self.progress.set_theme(th["primary_dark"], th["primary"])
        self.progress.pack(side="left")
        self._pct_lbl = tk.Label(bar_row, text="0 %", font=F_SMALL_B,
                                 fg=C_TEXT_2, bg=C_SURFACE, width=6,
                                 anchor="e")
        self._pct_lbl.pack(side="right")

        self._run_links = tk.Frame(inner, bg=C_SURFACE)
        self._open_report_btn = RoundedButton(
            self._run_links, text=tr("Open report"),
            command=self._open_report, variant="primary")
        self._open_folder_btn = RoundedButton(
            self._run_links, text=tr("Open folder"),
            command=self._open_folder, variant="secondary")

    def _show_run_links(self):
        """Revealed only on success, and a button whose path does not exist
        is hidden rather than shown dead."""
        for btn in (self._open_report_btn, self._open_folder_btn):
            try:
                btn.pack_forget()
            except tk.TclError:
                pass
        shown = False
        if self.report_path and os.path.isfile(self.report_path) and \
                self.mode != "viz":
            self._open_report_btn.pack(side="left", padx=(0, SP_2))
            shown = True
        if os.path.isdir(self._out_dir()):
            self._open_folder_btn.pack(side="left")
            shown = True
        if shown:
            self._run_links.pack(fill="x", pady=(SP_6, 0))

    def _not_analysed_rows(self):
        """The measurements the last statistical run could not test."""
        path = os.path.join(self._stats_dir(), "not_analysed.csv")
        try:
            return pd.read_csv(path, keep_default_na=False).to_dict("records")
        except (OSError, ValueError):
            return []

    def _run_outcome(self):
        """One line saying what the run produced, read from its output."""
        try:
            if self.mode == "viz":
                started = getattr(self, "_run_started", 0)
                n = sum(1 for base, _d, files in os.walk(self._viz_dir())
                        for f in files if f.endswith(".pdf")
                        and os.path.getmtime(os.path.join(base, f))
                        >= started - 1)
                if not n:
                    return tr("No figure was written: none of the checked "
                              "plot types applies to this table's "
                              "metrics.")
                return plural(n, "{n} figure written.",
                              "{n} figures written.")
            if self.mode == "pupil":
                c = getattr(self, "_last_counts", {}) or {}
                line = (plural(c.get("animals", 0), "{n} animal",
                               "{n} animals") + "  ·  "
                        + trf("{a} of {n} recordings analysed",
                              a=c.get("analysed", 0),
                              n=c.get("recordings", 0)) + "  ·  "
                        + trf("{v} of {t} trials valid",
                              v=c.get("valid_trials", 0),
                              t=c.get("trials", 0)))
                if c.get("failed"):
                    line += "  ·  " + trf("{n} failed (see the report)",
                                          n=c["failed"])
                return line
            summary = pd.read_csv(os.path.join(self._stats_dir(),
                                               "stats_summary.csv"))
            n = summary["variable"].nunique()
            k = (summary.loc[summary["significant_fdr"].astype(bool),
                             "variable"].nunique()
                 if "significant_fdr" in summary else 0)
            line = (plural(n, "{n} measurement tested",
                           "{n} measurements tested") + "  ·  "
                    + trf("{k} significant after FDR correction", k=k))
            skipped = len({r["variable"] for r in self._not_analysed_rows()})
            if skipped:
                line += "  ·  " + trf("{n} not analysed (see the report)",
                                      n=skipped)
            return line
        except Exception:                               # noqa: BLE001
            return tr("Done.")

    # ── Saved analyses ────────────────────────────────────────────────
    def _analysis_state(self):
        """Everything needed to reproduce the current analysis, including
        the edits made to the metadata tables."""
        prep = {name: getattr(self, name).get() for name in _PREP_VARS}
        return {
            "app": APP_NAME, "version": APP_VERSION,
            "provenance": provenance(APP_NAME, APP_VERSION,
                                     data_folder=self.data_var.get()),
            "project": {"data": self.data_var.get(),
                        "output": self.output_var.get(),
                        "name": self.project_var.get()},
            "pupil": {
                "pre_s": self.pre_s_var.get(),
                "post_s": self.post_s_var.get(),
                "use_timing": bool(self.use_timing_var.get()),
                "detection": {k: v.get() for k, v in
                              self.detect_vars.items()},
                "unlock_filters": bool(self.unlock_filters_var.get()),
                "outlier_rule": self.outlier_rule_var.get(),
                "remove_large_areas": bool(self.d0_enabled_var.get()),
                "reflex_signal": self.reflex_signal_var.get(),
                "metadata": self.pupil_metadata_path_var.get(),
                "metadata_table": {
                    "columns": list(self._pupil_metadata_grid_cols),
                    "rows": list(self._pupil_metadata_grid_rows)},
                "compare_cols": list(self.pupil_compare_cols),
                "stratify": self.pupil_stratify_var.get(),
                "share_palette": bool(self.pupil_share_palette_var.get()),
                "colours": self.pupil_group_colors,
            },
            "stats": {
                "source": self._stats_source_path,
                "grouping_table": {
                    "columns": list(self._stats_meta_grid_cols),
                    "rows": list(self._stats_meta_grid_rows)},
                "design": self.design_type.get(),
                "posthoc_mode": self.posthoc_mode.get(),
                "random_col": self.random_col.get(),
                "average_trials": bool(self.average_trials.get()),
                "compare_cols": list(self.compare_cols),
                "within_cols": list(self.within_cols),
                "stratify": self.stats_stratify_var.get(),
                "reference_group": self.reference_group.get(),
                "test_conditions": bool(self.test_conditions_var.get()),
                "treatment_factor": bool(self.treatment_factor),
                "by_trial": bool(self.by_trial_var.get()),
                "family_model": self.family_model_var.get(),
                "primary_measures": list(self.primary_measures),
                "family_reference": self.family_reference_var.get(),
                "preprocessing": prep,
                "report_reference": self.report_reference.get(),
                "sections": {k: bool(v.get())
                             for k, v in self.section_vars.items()},
            },
            "plots": {
                "compare_cols": list(self.viz_compare_cols),
                "stratify": self.viz_stratify_var.get(),
                "share_palette": bool(self.viz_share_palette_var.get()),
                "colours": self.viz_group_colors,
                "plot_types": {k: bool(v.get())
                               for k, v in self.viz_plot_types.items()},
                "dumbbell_pairs": [list(p) for p in self.viz_dumbbell_pairs],
            },
        }

    def _write_analysis(self, path):
        with open(path, "w", encoding="utf-8") as fh:
            json.dump(self._analysis_state(), fh, indent=2,
                      ensure_ascii=False, default=str)
        self._analysis_path = path
        remember_recent(APP_NAME, path,
                        self.project_var.get().strip() or
                        os.path.basename(path))

    def _save_analysis_dialog(self):
        start = self._out_dir() if os.path.isdir(self._out_dir()) else \
            (self.output_var.get().strip() or None)
        path = filedialog.asksaveasfilename(
            title=tr("Save analysis"), initialdir=start,
            initialfile=f"{self.project_var.get().strip() or APP_NAME} "
                        f"analysis{ANALYSIS_EXT}",
            defaultextension=".json",
            filetypes=[(trf("{app} analysis", app=APP_NAME), "*.json")])
        if not path:
            return
        try:
            self._write_analysis(path)
        except OSError as exc:
            messagebox.showerror(APP_NAME, tr("Could not save the analysis:")
                                 + f"\n{exc}")

    def _open_analysis_dialog(self):
        path = filedialog.askopenfilename(
            title=tr("Open analysis"),
            filetypes=[(trf("{app} analysis", app=APP_NAME), "*.json"),
                       (tr("All files"), "*.*")])
        if path:
            self._open_analysis(path)

    def _open_analysis(self, path):
        """Restore a saved analysis and land on Home, ready to open any
        workflow with every choice as it was."""
        try:
            with open(path, encoding="utf-8") as fh:
                state = json.load(fh)
            if state.get("app") != APP_NAME:
                raise ValueError(trf("This file was not saved by {app}.",
                                     app=APP_NAME))
        except (OSError, ValueError) as exc:
            messagebox.showerror(APP_NAME, tr("Could not open the analysis:")
                                 + f"\n{exc}")
            return
        proj = state.get("project", {})
        self._project_name_edited = True
        self.data_var.set(proj.get("data", ""))
        self.output_var.set(proj.get("output", ""))
        self.project_var.set(proj.get("name", ""))

        be = state.get("pupil", {})
        missing = [p for p in (be.get("metadata"),)
                   if p and not os.path.isfile(p)]
        self._intake = None
        for key, var in (("pre_s", self.pre_s_var),
                         ("post_s", self.post_s_var),
                         ("outlier_rule", self.outlier_rule_var)):
            if be.get(key) not in (None, ""):
                var.set(str(be[key]))
        self.use_timing_var.set(bool(be.get("use_timing", True)))
        self.unlock_filters_var.set(bool(be.get("unlock_filters", False)))
        self.d0_enabled_var.set(bool(be.get("remove_large_areas", False)))
        self.reflex_signal_var.set(be.get("reflex_signal") if be.get("reflex_signal")
                                   in _REFLEX_SIGNALS else _REFLEX_SIGNAL_DEFAULT)
        for key, value in (be.get("detection") or {}).items():
            if key in self.detect_vars:
                self.detect_vars[key].set(str(value))
        self.pupil_metadata_path_var.set(be.get("metadata", ""))
        self._metadata_folder = self.data_var.get().strip()
        table = be.get("metadata_table") or {}
        if table.get("columns"):
            self._pupil_metadata_grid_cols = list(table["columns"])
            self._pupil_metadata_grid_rows = [dict(r) for r in table["rows"]]
            self._sync_pupil_metadata_grid_to_df()
        cols = be.get("compare_cols")
        if cols is None:            # saved with a single Compare by
            one = be.get("compare")
            cols = [one] if one and one not in (_AUTO, _NONE) else []
        self.pupil_compare_cols = list(cols)
        self.pupil_stratify_var.set(be.get("stratify") or _NONE)
        self.pupil_share_palette_var.set(bool(be.get("share_palette", True)))
        colours = be.get("colours") or {}
        if colours and not all(isinstance(v, dict)
                               for v in colours.values()):
            colours = {"_all": colours}     # one flat palette, saved earlier
        self.pupil_group_colors = {k: dict(v) for k, v in colours.items()}
        self._stats_seeded = self._viz_seeded = True

        st = state.get("stats", {})
        self.primary_measures = list(st.get("primary_measures") or [])
        self._pending_stats_table = (st.get("source"),
                                     st.get("grouping_table") or {})
        for key, var in (("design", self.design_type),
                         ("posthoc_mode", self.posthoc_mode),
                         ("random_col", self.random_col),
                         ("stratify", self.stats_stratify_var),
                         ("reference_group", self.reference_group),
                         ("report_reference", self.report_reference)):
            if key in st:
                var.set(st[key])
        self.average_trials.set(bool(st.get("average_trials", False)))
        self.test_conditions_var.set(bool(st.get("test_conditions", True)))
        self.treatment_factor = bool(st.get("treatment_factor", False))
        self.by_trial_var.set(bool(st.get("by_trial", False)))
        self.family_model_var.set(st.get("family_model", "mixed")
                                  if st.get("family_model") in
                                  ("mixed", "anova") else "mixed")
        self.family_reference_var.set(st.get("family_reference") or _ALL_PAIRS)
        self.compare_cols = list(st.get("compare_cols", []))
        self.within_cols = list(st.get("within_cols", []))
        for name, value in (st.get("preprocessing") or {}).items():
            if name in _PREP_VARS:
                getattr(self, name).set(value)
        for key, value in (st.get("sections") or {}).items():
            if key in self.section_vars:
                self.section_vars[key].set(bool(value))

        pl = state.get("plots", {})
        self.viz_compare_cols = list(pl.get("compare_cols", []))
        self.viz_stratify_var.set(pl.get("stratify") or _NONE)
        self.viz_share_palette_var.set(bool(pl.get("share_palette", True)))
        self.viz_group_colors = dict(pl.get("colours") or {})
        for key, value in (pl.get("plot_types") or {}).items():
            if key in self.viz_plot_types:
                self.viz_plot_types[key].set(bool(value))
        pairs = pl.get("dumbbell_pairs")
        if isinstance(pairs, list) and all(isinstance(p, list) and len(p) == 2
                                           for p in pairs):
            self.viz_dumbbell_pairs = [list(map(str, p)) for p in pairs]

        self._stats_source_path = None      # reloaded on the next visit
        self._analysis_path = path
        remember_recent(APP_NAME, path, proj.get("name") or
                        os.path.basename(path))
        self._show_home()
        if missing:
            messagebox.showwarning(
                APP_NAME, tr("The analysis was opened, but these files were "
                             "not found:") + "\n\n" + "\n".join(missing))

    # ── Bundled example ───────────────────────────────────────────────
    def _example_link(self, parent):
        """"Try it with an example project": fills Data folder, Output
        folder and the project name from a demo project shipped with the
        app, copied to a writable folder first (see
        runtime_support.install_example). Hidden when no example is
        bundled."""
        names = bundled_examples(_SAMPLES_DATA_DIR)
        if not names:
            return
        th = _MODE_THEMES["home"]
        bg = parent.cget("bg")
        link = tk.Label(parent, text=tr("No data at hand? Load an example "
                                        "project") + "  ▸",
                        font=F_SMALL_B, bg=bg, fg=th["accent"])
        link.pack(anchor="w", pady=(SP_1, 0))
        link.bind("<Enter>", lambda _e: link.configure(fg=th["accent_hover"]))
        link.bind("<Leave>", lambda _e: link.configure(fg=th["accent"]))

        def _choose(name):
            try:
                info = install_example(APP_NAME, _SAMPLES_DATA_DIR, name)
            except Exception as exc:
                messagebox.showerror(APP_NAME,
                                     tr("Could not prepare the example:")
                                     + f"\n{exc}")
                return
            self.project_var.set("")
            self.data_var.set(info["data"])
            self.output_var.set(info["output"])
            self.project_var.set(info["project"])
            self._on_example_loaded(name)

        def _open(event):
            if len(names) == 1:
                _choose(names[0])
                return
            menu = tk.Menu(self.root, tearoff=0)
            for name in names:
                menu.add_command(label=name,
                                 command=lambda n=name: _choose(n))
            menu.tk_popup(event.x_root, event.y_root)

        link.bind("<Button-1>", _open)

    def _on_example_loaded(self, name):
        """A freshly loaded example is read again from its own folder."""
        self._intake = None

    def run(self):
        self.root.mainloop()


if __name__ == "__main__":
    # Must come first: in a packaged build every worker process of a
    # ProcessPoolExecutor re-runs this file, and freeze_support() is
    # what turns that re-run into the worker instead of a second GUI.
    import multiprocessing
    multiprocessing.freeze_support()
    start_logging(APP_NAME, APP_VERSION)
    if "--selftest" in sys.argv:
        import selftest
        sys.exit(selftest.main())
    launch_gui()
