"""
Shared visual style of the signal figures (waveform markers, quality
curves): base matplotlib style, stimulus colours and trace colours.
Identical in every VisoSuite application; imported through the
application's own helpers folder on sys.path:

    from plot_style import apply_base_style, stim_color, SIGNAL_ORIG, SIGNAL_SMOOTH
"""

import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator

# ── Figure ────────────────────────────────────────────────────────────────────
FIG_SIZE  = (12, 4)
DPI       = 600

# ── Axes labels ───────────────────────────────────────────────────────────────
LABEL_FONTSIZE   = 16
LABEL_FONTWEIGHT = "bold"
TICK_LABELSIZE   = 14
TICK_WIDTH       = 1.5
TICK_FONTWEIGHT  = "bold"

# ── Legend ────────────────────────────────────────────────────────────────────
LEGEND_FONTSIZE    = 13
LEGEND_LOC         = "upper center"
LEGEND_BBOX        = (0.5, 1.15)
LEGEND_NCOL        = 2
LEGEND_FRAMEON     = False

# ── Signal lines ──────────────────────────────────────────────────────────────
SIGNAL_ORIG   = {"linestyle": "--", "color": "gray",  "linewidth": 1.5}
SIGNAL_SMOOTH = {"linestyle": "-",  "color": "black", "linewidth": 1.2}
NOISE_FILL    = {"color": "black", "alpha": 0.5, "linewidth": 0}

# ── Noise figure specific ─────────────────────────────────────────────────────
THRESHOLD_LINE = {"linestyle": "--", "color": "black", "linewidth": 1.2}
STIMULUS_LINE  = {"linestyle": ":",  "color": "black", "linewidth": 1.2}

# ── Stimulus shading ──────────────────────────────────────────────────────────
STIM_HALF_WIDTH_S = 0.005   # ±5 ms window around stimulus onset
STIM_ALPHA_ERG    = 0.30
STIM_ALPHA_VEP    = 0.15

# ── Baseline window shading (noise detection figures) ─────────────────────────
BASELINE_SPAN = {"color": "darkgray", "alpha": 0.12, "linewidth": 0}


def stim_color(filename: str) -> str:
    """Return stimulus shading color based on filename keyword."""
    fl = filename.lower()
    if "white" in fl:  return "yellow"
    if "green" in fl:  return "green"
    if "blue"  in fl:  return "deepskyblue"
    if "red"   in fl:  return "red"
    if "uv"    in fl:  return "slateblue"
    return "yellow"


def apply_base_style(ax):
    """Remove top/right spines and apply tick formatting."""
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(axis="both", labelsize=TICK_LABELSIZE, width=TICK_WIDTH)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight(TICK_FONTWEIGHT)


def yticks_rounded(series):
    """
    Return (ticks, ylim) where ticks are [lo, hi] or [lo, 0, hi] (rounded to
    nearest 100). 0 is included only when the signal spans both polarities.
    ylim matches (lo, hi) so all ticks are guaranteed visible.
    Returns None if the series is empty or flat.
    """
    valid = series.dropna()
    if valid.empty or valid.max() == valid.min():
        return None, None
    lo = math.floor(valid.min() / 100) * 100
    hi = math.ceil(valid.max()  / 100) * 100
    if lo == hi:
        return None, None
    ticks = [lo, 0, hi] if lo < 0 < hi else [lo, hi]
    return ticks, (lo, hi)


def yticks_noise():
    """Y-ticks for noise quality figures: every 20 units from 0 to 100."""
    return list(range(0, 101, 20))
