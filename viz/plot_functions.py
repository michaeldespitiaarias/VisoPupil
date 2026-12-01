"""
Shared plot functions of the VisoSuite applications, identical in every
application: lineplots with a shaded SD (plot_line_shaded), barplots
with individual values (plot_bar_jitter), grouped barplots
(plot_grouped_bar), horizontal dot plots (plot_dot_rows), heatmaps with
one shared colour scale (plot_heatmap_rows), forest plots (plot_forest)
and dumbbell plots (plot_dumbbell), with the axis rounding and legend
placement they share.
"""

import math
import os

import matplotlib
import matplotlib.colors as mcolors
from matplotlib.colors import to_rgb
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


# ── Sample-size annotation ────────────────────────────────────────────────────

def _fit_ncol(labels, ax, font_size):
    """
    Return the maximum number of legend columns such that the widest
    label still fits into the axis width. Falls back to 1 when the
    widest label alone already exceeds the axis. Called by every
    plot_* helper so the legend never overflows the figure.

    Uses a slightly conservative per-label width estimate — the goal
    is to KEEP THE FIGURE WIDTH FIXED even when labels are long or
    many groups are shown. Legends that exceed one row wrap to the
    next row automatically (mode="expand" on the legend call forces
    the row-set to span exactly the axes width).
    """
    if not labels:
        return 1
    fig = ax.figure
    fig.canvas.draw_idle()   # ensure axes position is up-to-date
    ax_w_in = ax.get_position().width * fig.get_size_inches()[0]
    ax_w_pt = max(50.0, ax_w_in * 72.0)
    # Per-character width — bump to 0.65 × pt (from 0.60) for a
    # margin of safety against tight-layout expansion. Also raise
    # the per-item padding from 24 → 32 pt to account for the
    # marker glyph + spacing between adjacent legend entries.
    char_pt = font_size * 0.65
    widest_pt = max(len(str(l)) for l in labels) * char_pt + 32
    max_cols_by_width = max(1, int(ax_w_pt // widest_pt))
    return min(len(labels), max_cols_by_width)


def _n_per_group(df, group_col, group_order, variables):
    """Return {group: n} where n = rows in that group with at least
    one non-NaN value across *variables*."""
    result = {g: 0 for g in group_order}
    if df is None or group_col is None or group_col not in df.columns:
        return result
    cols = variables if isinstance(variables, (list, tuple)) else [variables]
    cols = [c for c in cols if c in df.columns]
    if not cols:
        return result
    for g in group_order:
        sub = df[df[group_col] == g]
        result[g] = int(sub[cols].notna().any(axis=1).sum()) if len(sub) else 0
    return result


def _augment_labels_with_n(ax, ns):
    """Rename the axes' existing legend labels to include '(n=K)'.
    Called immediately after each plot_* helper builds its lines /
    bars, so labels stay in sync with the artists matplotlib already
    tracks (no need to re-create the legend from handles)."""
    for line in ax.get_lines():
        lbl = line.get_label()
        if lbl and not lbl.startswith("_") and lbl in ns:
            line.set_label(f"{lbl} (n={ns[lbl]})")
    for cont in ax.containers:
        lbl = cont.get_label() if hasattr(cont, "get_label") else None
        if lbl and not lbl.startswith("_") and lbl in ns:
            cont.set_label(f"{lbl} (n={ns[lbl]})")


# ── Y-tick helper ─────────────────────────────────────────────────────────────

def _round_up_nice(value: float, round_to: int = None) -> float:
    """
    Round *value* up to a clean number.

    If *round_to* is given, ceil to the nearest multiple of that value
    (e.g. round_to=100 → hundreds, round_to=10 → tens).
    Otherwise use a generic nice-number heuristic.

    The multiple is a shared quantum, chosen so plots of the same
    measure stay comparable between projects. That only holds while the
    quantum is commensurate with the data: a rig recording orders of
    magnitude below the usual scale would get an axis whose first step
    is already far above every point, leaving the whole series flat
    against the baseline. When the stepped ceiling would be more than
    ten times the data, comparability has bought nothing and a readable
    axis is worth more, so the generic heuristic takes over.
    """
    if value <= 0:
        return float(round_to or 10)
    if round_to:
        stepped = float(int(math.ceil(value / round_to) * round_to))
        if stepped <= 10 * value:
            return stepped
    magnitude = 10 ** math.floor(math.log10(value))
    for factor in [1, 2, 2.5, 5, 10]:
        c = math.ceil(value / (magnitude * factor)) * magnitude * factor
        if c >= value:
            return float(round(c, 10))
    return float(int(math.ceil(value / 100) * 100))


def _make_ticks(top: float, n_parts: int = 2) -> list:
    """
    Divide [0, top] into *n_parts* equal steps.
    Returns integers if the step is a whole number, otherwise one decimal place.

    The step is rounded first so that every interval is identical; the axis
    ceiling may extend slightly beyond *top* when rounding is applied.

    Default *n_parts=2* yields exactly 3 ticks — bottom, middle, top — the
    suite-wide axis convention: a bounded
    handful of clean, rounded reference points reads faster than a denser
    5-point axis, and matches the 3-tick scheme every Plots-mode heatmap
    colourbar and this app's own trajectory dwell-time heatmaps already use.
    """
    raw_step = top / n_parts
    if raw_step <= 0:
        return [0.0 for _ in range(n_parts + 1)]
    if raw_step == int(raw_step):
        step = int(raw_step)
        return [step * i for i in range(n_parts + 1)]
    # Round the step to two significant digits rather than to a fixed
    # decimal place. A fixed place assumes the axis is on the order of
    # one: on a recording three orders of magnitude smaller, every step
    # rounds to zero, the ticks collapse onto a single point and the
    # figure comes out blank.
    decimals = max(1, -int(math.floor(math.log10(raw_step))) + 1)
    step = round(raw_step, decimals)
    if step <= 0:
        step = raw_step
    return [round(step * i, decimals) for i in range(n_parts + 1)]


def _fmt(v) -> str:
    """Format a tick value: integer if whole, else enough decimals to
    keep two significant digits. Three fixed places round a tick on a
    small-scale axis to the same text as its neighbour."""
    if v == int(v):
        return str(int(v))
    magnitude = abs(v)
    if magnitude >= 1:
        return f"{v:.3f}".rstrip("0").rstrip(".")
    decimals = -int(math.floor(math.log10(magnitude))) + 1
    return f"{v:.{decimals}f}".rstrip("0").rstrip(".")


# ── Style helper ──────────────────────────────────────────────────────────────

def get_plot_style(palette: dict) -> dict:
    """
    Return a unified style dictionary for all plot types.

    Parameters
    ----------
    palette : dict
        Mapping of group name → colour string.

    Returns
    -------
    dict
        Style parameters consumed by plot_line_shaded and plot_bar_jitter.
    """
    return {
        "palette":          palette,
        "line_width":       2.5,
        "line_marker":      "o",
        "line_markersize":  6,
        "shade_alpha":      0.2,
        "bar_alpha":        1.0,
        "bar_width":        0.6,
        "jitter_alpha":     0.4,
        "jitter_size":      80,
        "jitter_marker":    "o",
        "jitter_edgecolor": "white",
        "jitter_linewidth": 1.5,
        "jitter_range":     0.1,
        "font_size_axis":   13,
        "font_weight_axis": "bold",
        "font_size_ticks":  11,
        "legend_fontsize":  11,
        # Anchor the legend's LOWER edge just above the plot so it
        # always extends UPWARD (away from the axes) even when several
        # rows are needed. Avoids overlap into the plot when the group
        # count forces the legend to wrap.
        "legend_loc":       "lower center",
        "legend_bbox":      (0.5, 1.02),
        "legend_frameon":   False,
    }


# ── Lineplot ──────────────────────────────────────────────────────────────────

def plot_line_shaded(
    df,
    variables: list,
    x_labels: list,
    group_col: str,
    group_order: list,
    palette: dict,
    folder: str,
    filename: str,
    ylabel: str,
    xlabel: str = "Stimulus intensity (V)",
    y_round_to: int = None,
    ylim: tuple = None,
    yticks: list = None,
    show_n: bool = True,
    on_progress_step=None,
    config: dict = None,
) -> None:
    """
    Generate and save one lineplot PDF with shaded ±SD error bands.

    Parameters
    ----------
    df : pd.DataFrame
        Wide-format data frame; must contain *group_col* and all *variables*.
    variables : list of str
        Column names to plot along the x-axis (one point per column).
    x_labels : list of str
        Tick labels for the x-axis (same length as *variables*).
    group_col : str
        Column used for line grouping and legend.
    group_order : list of str
        Order in which groups are drawn and listed in the legend.
    palette : dict
        Mapping of group name → colour string.
    folder : str
        Destination directory (created if absent).
    filename : str
        Output filename (should end in .pdf).
    ylabel : str
        Y-axis label.
    xlabel : str
        X-axis label.
    ylim, yticks : optional
        Explicit y-axis override (mirrors plot_bar_jitter's own
        mechanism). When *yticks* is given it is used verbatim; else
        when *ylim* is given, ticks are the same equal-part scheme as
        the adaptive path but pinned to that fixed range. Either one
        bypasses _round_up_nice/_make_ticks' own data-driven ceiling
        entirely — for a metric with a natural fixed scale (a bounded
        percentage), the axis should reflect that scale regardless of
        what one particular run's own data happens to span.
    on_progress_step : callable, optional
        Called once after the PDF is saved.
    config : dict, optional
        Reserved for future configuration keys.
    """
    os.makedirs(folder, exist_ok=True)
    style = get_plot_style(palette)

    fig, ax = plt.subplots(figsize=(7.5, 4))

    x = np.arange(len(variables))

    for group in group_order:
        subset = df[df[group_col] == group]
        means = np.array([subset[v].mean() for v in variables])
        sds   = np.array([subset[v].std()  for v in variables])
        color = palette.get(group, "black")

        ax.plot(
            x, means,
            label=group,
            color=color,
            linewidth=style["line_width"],
            marker=style["line_marker"],
            markersize=style["line_markersize"],
            linestyle="-",
        )
        # Luminance-adaptive fill: a light colour on white with fixed
        # alpha 0.2 is imperceptible (e.g. #A0D0FF at α=0.2 blends
        # into the background), so scale alpha from 0.25 (dark) to
        # 0.65 (very light) using relative luminance (WCAG sRGB
        # weights). A thin edge line in the same colour outlines the
        # band contour so it stays legible even when overlapping with
        # a darker group's band.
        _rgb = mcolors.to_rgb(color)
        _lum = 0.2126*_rgb[0] + 0.7152*_rgb[1] + 0.0722*_rgb[2]
        _alpha = 0.25 + _lum * 0.40
        ax.fill_between(
            x, means - sds, means + sds,
            color=color, alpha=_alpha,
            edgecolor=color, linewidth=0.8,
        )

    # X-axis
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=style["font_size_ticks"],
                       fontweight="bold")
    ax.set_xlabel(xlabel,
                  fontsize=style["font_size_axis"],
                  fontweight=style["font_weight_axis"])

    # Y-axis — 3 ticks (2 equal parts): bottom, middle, top; or an explicit override
    if yticks is not None:
        ticks = yticks
        y_min, y_max = ticks[0], ticks[-1]
    elif ylim is not None:
        y_min, y_max = ylim
        ticks = _make_ticks(y_max - y_min)
        ticks = [round(y_min + t, 10) for t in ticks]
    else:
        # Base ceiling on individual values; extend to cover mean+SD
        # bands so the shaded region is never clipped.
        all_vals = df[variables].values.ravel()
        valid    = [v for v in all_vals if v == v]   # remove NaN
        max_val  = max(valid) if valid else 0.0
        for group in group_order:
            subset = df[df[group_col] == group]
            for v in variables:
                col_vals = subset[v].dropna()
                if len(col_vals) > 1:
                    upper = col_vals.mean() + col_vals.std()
                    if not np.isnan(upper):
                        max_val = max(max_val, upper)
        top   = _round_up_nice(max_val, round_to=y_round_to) if max_val > 0 else float(y_round_to or 20)
        ticks = _make_ticks(top)
        y_min, y_max = 0, ticks[-1]

    ax.set_yticks(ticks)
    ax.set_yticklabels([_fmt(t) for t in ticks], fontsize=style["font_size_ticks"],
                       fontweight="bold")
    ax.set_ylim(y_min, y_max)
    ax.set_ylabel(ylabel, fontsize=style["font_size_axis"],
                  fontweight=style["font_weight_axis"])

    # Spines
    sns.despine(ax=ax, top=True, right=True)

    # Inline the n-per-group into each artist's label BEFORE building
    # the legend, so there's no separate n-annotation that could
    # overlap the plot area when the group count wraps.
    if show_n:
        _augment_labels_with_n(
            ax, _n_per_group(df, group_col, group_order, variables))

    # Finalise axes position BEFORE computing the legend so _fit_ncol
    # sees the real axis width (not the pre-tight_layout default).
    plt.tight_layout()

    # Legend labels come from the (possibly augmented) artist labels;
    # ncol is recomputed against them so "(n=12)" widening still fits.
    # mode="expand" forces the legend row-set to span exactly the axes
    # width, so wrapping to more rows keeps the figure width fixed.
    _lbl_iter = [ln.get_label() for ln in ax.get_lines()
                    if ln.get_label() and not ln.get_label().startswith("_")]
    ax.legend(
        loc="lower left",                         # anchor at left, mode expand
        bbox_to_anchor=(0.0, 1.02, 1.0, 0.15),    # x0, y0, w, h in axes coords
        mode="expand",
        ncol=_fit_ncol(_lbl_iter or group_order, ax,
                          style["legend_fontsize"]),
        frameon=style["legend_frameon"],
        fontsize=style["legend_fontsize"],
        prop={"weight": "bold", "size": style["legend_fontsize"]},
        borderaxespad=0.0,
    )

    plt.savefig(os.path.join(folder, filename),
                dpi=600, format="pdf", bbox_inches="tight")
    plt.close(fig)

    if on_progress_step is not None:
        on_progress_step()


# ── Barplot ───────────────────────────────────────────────────────────────────

def plot_bar_jitter(
    df,
    variable: str,
    group_col: str,
    group_order: list,
    palette: dict,
    folder: str,
    filename: str,
    ylabel: str,
    y_round_to: int = None,
    ylim: tuple = None,
    yticks: list = None,
    show_n: bool = True,
    on_progress_step=None,
    config: dict = None,
) -> None:
    """
    Generate and save one barplot PDF with mean bars, SD error bars, and
    jittered individual data points.

    Parameters
    ----------
    df : pd.DataFrame
        Wide-format data frame; must contain *group_col* and *variable*.
    variable : str
        Column to plot on the y-axis.
    group_col : str
        Column used for bar grouping and legend.
    group_order : list of str
        Order of groups along the x-axis.
    palette : dict
        Mapping of group name → colour string.
    folder : str
        Destination directory (created if absent).
    filename : str
        Output filename (should end in .pdf).
    ylabel : str
        Y-axis label.
    on_progress_step : callable, optional
        Called once after the PDF is saved.
    config : dict, optional
        Reserved for future configuration keys.
    """
    os.makedirs(folder, exist_ok=True)
    style = get_plot_style(palette)

    # Width scales with number of groups; height matches lineplot. Wide
    # enough, too, for the longest legend entry ("group (n=K)") beside
    # the y-axis, which a single narrow bar would otherwise cut off.
    widest = max((len(f"{g} (n=00)") for g in group_order), default=0)
    legend_in = (widest * style["legend_fontsize"] * 0.65 + 32) / 72
    fig_width = max(2.0, len(group_order) * 1.2 + 0.8, legend_in + 1.0)
    fig, ax = plt.subplots(figsize=(fig_width, 4))

    x_positions = np.arange(len(group_order))

    for i, group in enumerate(group_order):
        subset = df[df[group_col] == group][variable].dropna()
        mean   = subset.mean()
        sd     = subset.std()
        color  = palette.get(group, "black")

        # Bar (mean height, no edgecolor)
        ax.bar(i, mean, color=color, edgecolor="none", width=style["bar_width"])

        # SD error bar
        ax.errorbar(
            i, mean,
            yerr=sd,
            fmt="none",
            ecolor="black",
            elinewidth=1.5,
            capsize=4,
        )

        # Jittered individual points
        rng = np.random.default_rng(seed=42 + i)
        jitter = rng.uniform(-style["jitter_range"], style["jitter_range"], size=len(subset))
        ax.scatter(
            np.full(len(subset), i) + jitter,
            subset.values,
            s=style["jitter_size"],
            marker=style["jitter_marker"],
            color=color,
            edgecolors=style["jitter_edgecolor"],
            linewidths=style["jitter_linewidth"],
            alpha=style["jitter_alpha"],
            zorder=3,
        )

    # X-axis — no tick labels, just centered bars
    ax.set_xticks(x_positions)
    ax.set_xticklabels([""] * len(group_order))

    # Y-axis — 3 ticks (2 equal parts): bottom, middle, top
    if yticks is not None:
        ticks  = yticks
        y_min, y_max = ticks[0], ticks[-1]
    elif ylim is not None:
        y_min, y_max = ylim
        ticks = _make_ticks(y_max - y_min)
        ticks = [round(y_min + t, 10) for t in ticks]
    else:
        all_vals = df[variable].dropna().values
        max_val  = float(np.nanmax(all_vals)) if len(all_vals) else 0.0
        for group in group_order:
            col_vals = df[df[group_col] == group][variable].dropna()
            if len(col_vals) > 1:
                upper = col_vals.mean() + col_vals.std()
                if not np.isnan(upper):
                    max_val = max(max_val, upper)
        top      = _round_up_nice(max_val, round_to=y_round_to) if max_val > 0 else float(y_round_to or 20)
        ticks    = _make_ticks(top)
        y_min, y_max = 0, ticks[-1]

    ax.set_yticks(ticks)
    ax.set_yticklabels([_fmt(t) for t in ticks], fontsize=style["font_size_ticks"],
                       fontweight="bold")
    ax.set_ylim(y_min, y_max)
    ax.set_ylabel(ylabel, fontsize=style["font_size_axis"],
                  fontweight=style["font_weight_axis"])

    # Spines and legend
    sns.despine(ax=ax, top=True, right=True)

    # Build the label list — inline (n=K) when requested so we never
    # need a separate annotation above the legend.
    if show_n:
        ns = _n_per_group(df, group_col, group_order, variable)
        labels = [f"{g} (n={ns.get(g, 0)})" for g in group_order]
    else:
        labels = list(group_order)
    # Finalise axes position BEFORE the legend so _fit_ncol reads the
    # real axis width; mode="expand" then wraps within axes bounds.
    plt.tight_layout()
    ax.legend(
        handles=[
            plt.Rectangle((0, 0), 1, 1, color=palette.get(g, "black"),
                            label=lbl)
            for g, lbl in zip(group_order, labels)
        ],
        loc="lower left",
        bbox_to_anchor=(0.0, 1.02, 1.0, 0.15),
        mode="expand",
        ncol=_fit_ncol(labels, ax, style["legend_fontsize"]),
        frameon=style["legend_frameon"],
        fontsize=style["legend_fontsize"],
        prop={"weight": "bold", "size": style["legend_fontsize"]},
        borderaxespad=0.0,
    )

    plt.savefig(os.path.join(folder, filename),
                dpi=600, format="pdf", bbox_inches="tight")
    plt.close(fig)

    if on_progress_step is not None:
        on_progress_step()


# ── Dumbbell (range) plot ─────────────────────────────────────────────────────

def plot_dumbbell(
    df,
    start_vars: list,
    end_vars: list,
    level_labels: list,
    group_col: str,
    group_order: list,
    palette: dict,
    folder: str,
    filename: str,
    xlabel: str,
    start_label: str,
    end_label: str,
    level_title: str = None,
    show_n: bool = True,
) -> bool:
    """
    One dumbbell per group and level: the median of the start measure (open
    circle) joined to the median of the end measure (filled circle), in the
    group's colour, the levels stacked top to bottom (t50 to t90 per
    stimulus, a- to b-wave latency per intensity, ...).

    *start_vars* / *end_vars* hold one column per level (the same length as
    *level_labels*). Returns False, writing nothing, when no group has both
    values at any level.
    """
    os.makedirs(folder, exist_ok=True)
    style = get_plot_style(palette)
    rows = []
    for lvl, a_col, b_col in zip(level_labels, start_vars, end_vars):
        for g in group_order:
            sub = df[df[group_col] == g]
            a = sub[a_col].dropna() if a_col in sub else pd.Series(dtype=float)
            b = sub[b_col].dropna() if b_col in sub else pd.Series(dtype=float)
            if len(a) or len(b):
                rows.append(dict(level=str(lvl), group=g,
                                 start=float(a.median()) if len(a) else np.nan,
                                 end=float(b.median()) if len(b) else np.nan,
                                 n=int(sub[[c for c in (a_col, b_col) if c in sub]]
                                       .notna().any(axis=1).sum())))
    if not rows or all(np.isnan(r["start"]) and np.isnan(r["end"]) for r in rows):
        return False
    levels = list(dict.fromkeys(r["level"] for r in rows))
    gap = 0.8
    y, ypos, level_mid = 0.0, [], {}
    for lvl in levels:
        block = [r for r in rows if r["level"] == lvl]
        first = y
        for r in block:
            ypos.append(y); y -= 1.0
        level_mid[lvl] = (first + y + 1.0) / 2
        y -= gap
    fig_h = max(2.2, 0.32 * len(rows) + 0.36 * len(levels) + 1.1)
    fig, ax = plt.subplots(figsize=(5.2, fig_h))
    for r, yy in zip(rows, ypos):
        c = palette.get(r["group"], "black")
        if np.isfinite(r["start"]) and np.isfinite(r["end"]):
            ax.plot([r["start"], r["end"]], [yy, yy], color=c,
                    lw=style["line_width"], solid_capstyle="round", zorder=2)
        if np.isfinite(r["start"]):
            ax.scatter(r["start"], yy, s=58, facecolor="white", edgecolor=c,
                       linewidths=2, zorder=3)
        if np.isfinite(r["end"]):
            ax.scatter(r["end"], yy, s=58, color=c, edgecolor=c, zorder=3)
    vals = [v for r in rows for v in (r["start"], r["end"]) if np.isfinite(v)]
    lo, hi = min(min(vals), 0.0), max(vals)
    top = _round_up_nice(hi) if hi > 0 else 1.0
    ticks = _make_ticks(top - lo)
    ticks = [round(lo + t, 10) for t in ticks]
    ax.set_xlim(ticks[0], ticks[-1])
    ax.set_xticks(ticks)
    ax.set_xticklabels([_fmt(t) for t in ticks], fontsize=style["font_size_ticks"],
                       fontweight="bold")
    ax.set_yticks([level_mid[lvl] for lvl in levels])
    ax.set_yticklabels(levels, fontsize=style["font_size_ticks"], fontweight="bold")
    ax.tick_params(axis="y", length=0)
    ax.set_ylim(y + gap - 0.4, 0.6)
    ax.set_xlabel(xlabel, fontsize=style["font_size_axis"],
                  fontweight=style["font_weight_axis"])
    if level_title:
        ax.set_ylabel(level_title, fontsize=style["font_size_axis"],
                      fontweight=style["font_weight_axis"])
    sns.despine(ax=ax, top=True, right=True, left=True)
    ns = {}
    for r in rows:
        ns[r["group"]] = max(ns.get(r["group"], 0), r["n"])
    present = [g for g in group_order if g in ns]
    labels = [f"{g} (n={ns[g]})" if show_n else str(g) for g in present]
    handles = [plt.Line2D([], [], color=palette.get(g, "black"), lw=style["line_width"])
               for g in present]
    handles += [plt.Line2D([], [], ls="", marker="o", markersize=7, markerfacecolor="white",
                           markeredgecolor="black", markeredgewidth=1.8),
                plt.Line2D([], [], ls="", marker="o", markersize=7, color="black")]
    labels += [start_label, end_label]
    plt.tight_layout()
    ax.legend(handles=handles, labels=labels, loc="lower left",
              bbox_to_anchor=(0.0, 1.02, 1.0, 0.15), mode="expand",
              ncol=_fit_ncol(labels, ax, style["legend_fontsize"]),
              frameon=style["legend_frameon"],
              prop={"weight": "bold", "size": style["legend_fontsize"]},
              borderaxespad=0.0)
    plt.savefig(os.path.join(folder, filename), dpi=600, format="pdf",
                bbox_inches="tight")
    plt.close(fig)
    return True


def _darken(color, t=0.35):
    """Blend *color* toward black by fraction *t* — mix(color, black, t),
    the same blend theme.py's own primary_dark uses. Used for a mark's
    own edge colour so it reads as a deepened tone of that mark's group
    colour instead of an unrelated flat black."""
    r, g, b = to_rgb(color)
    return (r * (1 - t), g * (1 - t), b * (1 - t))


def plot_grouped_bar(
    df,
    variables: list,
    x_labels: list,
    group_col: str,
    group_order: list,
    palette: dict,
    folder: str,
    filename: str,
    ylabel: str,
    xlabel: str = "",
    y_round_to: int = None,
    show_n: bool = True,
    on_progress_step=None,
    config: dict = None,
) -> None:
    """
    Grouped vertical bar chart: one bar cluster per condition (x-axis), one bar
    per group within each cluster.  ±SD error bars and jittered individual points.

    Parameters
    ----------
    df : pd.DataFrame
        Wide-format data frame; must contain *group_col* and all *variables*.
    variables : list of str
        Column names, one per x-axis condition.
    x_labels : list of str
        Tick labels for the x-axis (same length as *variables*).
    group_col : str
        Column used for grouping and legend.
    group_order : list of str
        Order in which groups appear within each cluster.
    palette : dict
        Mapping of group name → colour string.
    folder : str
        Destination directory (created if absent).
    filename : str
        Output filename (should end in .pdf).
    ylabel : str
        Y-axis label.
    xlabel : str
        X-axis label.
    y_round_to : int, optional
        Passed to `_round_up_nice` for y-axis ceiling.
    on_progress_step : callable, optional
        Called once after the PDF is saved.
    config : dict, optional
        Reserved for future configuration keys.
    """
    os.makedirs(folder, exist_ok=True)
    style = get_plot_style(palette)

    n_conds = len(variables)
    n_grps  = len(group_order)
    bar_w   = min(0.7 / max(n_grps, 1), 0.35)

    fig_w = max(4.0, n_conds * (n_grps * bar_w + 0.5) + 1.2)
    fig, ax = plt.subplots(figsize=(fig_w, 4))

    x = np.arange(n_conds, dtype=float)

    for i, group in enumerate(group_order):
        subset = df[df[group_col] == group]
        color  = palette.get(group, "black")
        offset = (i - (n_grps - 1) / 2.0) * bar_w

        means = np.array([subset[v].mean() for v in variables])
        sds   = np.array([subset[v].std()  for v in variables])

        ax.bar(
            x + offset, means,
            width=bar_w * 0.85,
            color=color, edgecolor="none", alpha=1.0, label=group,
        )
        ax.errorbar(
            x + offset, means, yerr=sds,
            fmt="none", ecolor="black", elinewidth=1.5,
            capsize=3, capthick=1.0, zorder=4,
        )

        rng = np.random.default_rng(seed=42 + i)
        for j, v in enumerate(variables):
            vals   = subset[v].dropna().values
            jitter = rng.uniform(-bar_w * 0.25, bar_w * 0.25, size=len(vals))
            ax.scatter(
                np.full(len(vals), x[j] + offset) + jitter,
                vals,
                s=style["jitter_size"] * 0.5,
                color=color, alpha=style["jitter_alpha"],
                edgecolors=style["jitter_edgecolor"],
                linewidths=style["jitter_linewidth"],
                zorder=5,
            )

    long_labels = any(len(str(lbl)) > 8 for lbl in x_labels)
    ax.set_xticks(x)
    ax.set_xticklabels(x_labels, fontsize=style["font_size_ticks"],
                       fontweight="bold",
                       rotation=30 if long_labels else 0,
                       ha="right" if long_labels else "center")
    ax.set_xlabel(xlabel, fontsize=style["font_size_axis"],
                  fontweight=style["font_weight_axis"])

    all_vals = df[variables].values.ravel()
    valid    = [v for v in all_vals if v == v]
    max_val  = max(valid) if valid else 0.0
    for group in group_order:
        subset = df[df[group_col] == group]
        for v in variables:
            col_vals = subset[v].dropna()
            if len(col_vals) > 1:
                upper = col_vals.mean() + col_vals.std()
                if not np.isnan(upper):
                    max_val = max(max_val, upper)
    top      = _round_up_nice(max_val, round_to=y_round_to) if max_val > 0 else float(y_round_to or 20)
    ticks    = _make_ticks(top)

    ax.set_yticks(ticks)
    ax.set_yticklabels([_fmt(t) for t in ticks], fontsize=style["font_size_ticks"],
                       fontweight="bold")
    ax.set_ylim(0, ticks[-1])
    ax.set_ylabel(ylabel, fontsize=style["font_size_axis"],
                  fontweight=style["font_weight_axis"])

    sns.despine(ax=ax, top=True, right=True)

    # Inline n-per-group into artist labels before building legend.
    if show_n:
        _augment_labels_with_n(
            ax, _n_per_group(df, group_col, group_order, variables))
    _lbl_iter = [c.get_label() for c in ax.containers
                    if hasattr(c, "get_label")
                    and c.get_label() and not c.get_label().startswith("_")]
    ax.legend(
        loc=style["legend_loc"],
        bbox_to_anchor=style["legend_bbox"],
        ncol=_fit_ncol(_lbl_iter or group_order, ax,
                          style["legend_fontsize"]),
        frameon=style["legend_frameon"],
        fontsize=style["legend_fontsize"],
        prop={"weight": "bold", "size": style["legend_fontsize"]},
    )

    plt.tight_layout()
    plt.savefig(os.path.join(folder, filename),
                dpi=600, format="pdf", bbox_inches="tight")
    plt.close(fig)

    if on_progress_step is not None:
        on_progress_step()


def plot_forest(
    rows: list,
    folder: str,
    filename: str,
    xlabel: str = "Effect size",
    ref_x: float = 0.0,
    threshold_bands: list = None,
    on_progress_step=None,
) -> None:
    """
    Generate and save one forest plot PDF with effect-size points and 95% CIs.

    Parameters
    ----------
    rows : list of dict
        One dict per pairwise comparison. Expected keys:
            label    : str          y-axis label (e.g. "WT vs KO")
            effect   : float        point estimate
            ci_low   : float        lower CI bound (NaN → omit bar on that side)
            ci_high  : float        upper CI bound
            sig      : bool         whether to mark as significant (filled marker)
            color    : str, opt     marker colour; default black
    folder : str
        Destination directory (created if absent).
    filename : str
        Output filename (should end in .pdf).
    xlabel : str
        X-axis label (e.g. "Cohen's d", "rank-biserial r", "η²").
    ref_x : float
        Vertical reference line x-position (typically 0 for d/r, NaN to omit).
    threshold_bands : list of tuple, optional
        Each tuple is (x_low, x_high, alpha) for a shaded vertical band — used
        to denote effect-size thresholds (e.g. small/medium/large).
    on_progress_step : callable, optional
        Called once after the PDF is saved.
    """
    if not rows:
        return

    os.makedirs(folder, exist_ok=True)

    n = len(rows)
    fig_h = max(2.0, 0.45 * n + 1.2)
    fig, ax = plt.subplots(figsize=(7.5, fig_h))

    y = np.arange(n)[::-1]  # first row on top

    # Shaded threshold bands
    if threshold_bands:
        for band in threshold_bands:
            x_low, x_high, alpha = band
            ax.axvspan(x_low, x_high, color="gray", alpha=alpha, zorder=0)

    # Reference line
    if ref_x == ref_x:  # not NaN
        ax.axvline(ref_x, color="black", linewidth=1.0, linestyle="--",
                   alpha=0.6, zorder=1)

    # Effect-size points and CI bars
    effects = np.array([r.get("effect", np.nan) for r in rows], dtype=float)
    ci_los  = np.array([r.get("ci_low", np.nan) for r in rows], dtype=float)
    ci_his  = np.array([r.get("ci_high", np.nan) for r in rows], dtype=float)

    for i, r in enumerate(rows):
        yi    = y[i]
        eff   = effects[i]
        lo    = ci_los[i]
        hi    = ci_his[i]
        sig   = bool(r.get("sig", False))
        color = r.get("color", "black")

        if np.isfinite(lo) and np.isfinite(hi):
            ax.plot([lo, hi], [yi, yi], color=color, linewidth=2.0, zorder=2)
            for xb in (lo, hi):
                ax.plot([xb, xb], [yi - 0.18, yi + 0.18],
                        color=color, linewidth=1.5, zorder=2)

        if np.isfinite(eff):
            ax.scatter(
                eff, yi,
                s=90,
                marker="o" if sig else "o",
                color=color if sig else "white",
                edgecolors=color,
                linewidths=1.8,
                zorder=4,
            )

    # Y-axis labels
    labels = [r.get("label", "") for r in rows]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=11, fontweight="bold")
    ax.set_ylim(-0.5, n - 0.5)

    # X-axis
    finite_vals = np.concatenate([
        effects[np.isfinite(effects)],
        ci_los[np.isfinite(ci_los)],
        ci_his[np.isfinite(ci_his)],
    ])
    if finite_vals.size:
        x_min, x_max = float(finite_vals.min()), float(finite_vals.max())
    else:
        x_min, x_max = -1.0, 1.0
    if ref_x == ref_x:
        x_min = min(x_min, ref_x)
        x_max = max(x_max, ref_x)
    pad = max(0.1 * (x_max - x_min), 0.05)
    ax.set_xlim(x_min - pad, x_max + pad)
    ax.set_xlabel(xlabel, fontsize=13, fontweight="bold")
    for tl in ax.get_xticklabels():
        tl.set_fontweight("bold")

    sns.despine(ax=ax, top=True, right=True)

    plt.tight_layout()
    plt.savefig(os.path.join(folder, filename),
                dpi=600, format="pdf", bbox_inches="tight")
    plt.close(fig)

    if on_progress_step is not None:
        on_progress_step()


def plot_dot_rows(
    df,
    variables: list,
    group_col: str,
    group_order: list,
    palette: dict,
    folder: str,
    filename: str,
    xlabel: str = "",
    y_round_to: int = None,
    show_n: bool = True,
    on_progress_step=None,
    config: dict = None,
) -> None:
    """
    Generate and save one horizontal-dot-plot PDF: one row per
    (variable, group) pair, every individual value as a jittered dot
    along that row, plus the group's mean +/- SD as a bold marker with
    an error bar. Reads well when several measurements share one figure
    and the comparison is between a handful of groups.

    Parameters
    ----------
    df : pd.DataFrame
        Wide-format data frame; must contain *group_col* and every
        column in *variables*.
    variables : list of str
        Column names, one row-group per variable, in the given order
        (top to bottom).
    group_col : str
        Column used for jitter colour and the legend.
    group_order : list of str
        Order in which groups are drawn within each variable's block.
    palette : dict
        Mapping of group name -> colour string.
    folder : str
        Destination directory (created if absent).
    filename : str
        Output filename (should end in .pdf).
    xlabel : str
        X-axis label (the shared value axis every row is measured on —
        same reasoning as a lineplot's shared y-axis: rows sharing one
        figure need to be in the same units).
    on_progress_step : callable, optional
        Called once after the PDF is saved.
    config : dict, optional
        Reserved for future configuration keys.
    """
    os.makedirs(folder, exist_ok=True)
    style = get_plot_style(palette)

    rows = [(v, g) for v in variables for g in group_order]
    n_rows = len(rows)
    n_groups = len(group_order)

    # Each variable's own block reserves one extra slot above its group
    # rows for the variable name, so that label never shares a y-position
    # with a group's tick label or with plotted dots.
    slots_per_block = n_groups + 1
    total_slots = len(variables) * slots_per_block
    fig_h = max(2.2, 0.55 * total_slots + 1.2)
    fig, ax = plt.subplots(figsize=(7.5, fig_h))

    y = np.empty(n_rows)
    header_y = np.empty(len(variables))
    for vi in range(len(variables)):
        header_slot = vi * slots_per_block
        header_y[vi] = total_slots - 1 - header_slot
        for gi in range(n_groups):
            slot = header_slot + 1 + gi
            y[vi * n_groups + gi] = total_slots - 1 - slot
    ns = {}

    for i, (var, group) in enumerate(rows):
        yi = y[i]
        color = palette.get(group, "black")
        vals = df[df[group_col] == group][var].dropna().values
        ns[(var, group)] = len(vals)
        if not len(vals):
            continue
        rng = np.random.default_rng(seed=42 + i)
        jitter = rng.uniform(-0.16, 0.16, size=len(vals))
        ax.scatter(
            vals, np.full(len(vals), yi) + jitter,
            s=style["jitter_size"] * 0.55,
            color=color, alpha=style["jitter_alpha"],
            edgecolors=style["jitter_edgecolor"],
            linewidths=style["jitter_linewidth"],
            zorder=3,
        )
        mean, sd = vals.mean(), vals.std()
        ax.errorbar(
            mean, yi, xerr=sd, fmt="o", color=color,
            markersize=8, markeredgecolor=_darken(color), markeredgewidth=1.2,
            elinewidth=1.8, capsize=4, zorder=5,
        )

    # One row label per (variable, group); the header slot above each
    # block gets no tick label of its own, only the variable-name text
    # below, so the two label tracks never land on the same row.
    labels = [f"{g} (n={ns[(v, g)]})" if show_n else g
             for v, g in rows]
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=style["font_size_ticks"],
                       fontweight="bold")
    ax.set_ylim(-0.7, total_slots - 0.3)
    for vi in range(1, len(variables)):
        ax.axhline(header_y[vi] + 0.5, color="#DDE3EC", linewidth=1.0,
                  zorder=0)

    # A second label track naming which variable each block belongs to,
    # drawn horizontally in its own reserved row above the block, so it
    # never collapses into a group's tick label or into the plotted dots.
    for vi, var in enumerate(variables):
        ax.text(-0.02, header_y[vi], var, transform=ax.get_yaxis_transform(),
                ha="right", va="center", fontsize=style["font_size_axis"],
                fontweight="bold", clip_on=False)

    all_vals = df[variables].values.ravel()
    valid = [v for v in all_vals if v == v]
    max_val = max(valid) if valid else 0.0
    top = (_round_up_nice(max_val, round_to=y_round_to) if max_val > 0
          else float(y_round_to or 20))
    ticks = _make_ticks(top)
    ax.set_xticks(ticks)
    ax.set_xticklabels([_fmt(t) for t in ticks],
                       fontsize=style["font_size_ticks"], fontweight="bold")
    ax.set_xlim(0, ticks[-1])
    ax.set_xlabel(xlabel, fontsize=style["font_size_axis"],
                 fontweight=style["font_weight_axis"])

    sns.despine(ax=ax, top=True, right=True, left=True)
    ax.tick_params(axis="y", length=0)

    fig.subplots_adjust(left=0.32)
    plt.savefig(os.path.join(folder, filename),
                dpi=600, format="pdf", bbox_inches="tight")
    plt.close(fig)

    if on_progress_step is not None:
        on_progress_step()


def plot_heatmap_rows(
    df,
    variables: list,
    group_col: str,
    group_order: list,
    base_color: str,
    folder: str,
    filename: str,
    value_label: str = "",
    col_labels: list = None,
    on_progress_step=None,
    config: dict = None,
) -> None:
    """
    Generate and save one heatmap PDF: groups against levels — one row
    per group, one column per variable (in the given order), cell =
    that group's mean for that variable. One shared colour scale for
    the whole grid — many shades of *base_color*, light to full — with
    its own colourbar on the right, and square cells (aspect="equal").

    This deliberately does not colour each row in its own group's
    colour: a heatmap's cell colour needs to
    read as one directly comparable VALUE scale across every row, which
    a per-row-independent scale cannot give, and the row's own y-tick
    label already says which group it is — colour does not have to
    repeat that. *base_color* is the caller's choice of which single
    group colour to spend on that shared scale (see _draw_viz_group in
    the GUI for VisoStats' own answer: the first group in Compare by's
    order, so the choice is deterministic without asking for a second,
    heatmap-only "reference group" control). Cells still carry their
    own value as text — no colourbar tick is as precise as the number
    itself, and an arbitrary table's values have no natural round tick
    spacing to hang a clean colourbar on.

    Parameters
    ----------
    df : pd.DataFrame
        Wide-format data frame; must contain *group_col* and every
        column in *variables*.
    variables : list of str
        Column names, one heatmap column per variable, in the given
        order (left to right).
    group_col : str
        Column defining the rows.
    group_order : list of str
        Row order, top to bottom.
    base_color : str
        The one colour the whole grid's scale is built from (light
        tint at 0 up to this colour at the grid's own max).
    folder : str
        Destination directory (created if absent).
    filename : str
        Output filename (should end in .pdf).
    value_label : str
        Colourbar caption naming what the cells measure.
    col_labels : list of str, optional
        Column tick labels; defaults to *variables* themselves.
    on_progress_step : callable, optional
        Called once after the PDF is saved.
    config : dict, optional
        Reserved for future configuration keys.
    """
    import matplotlib.colors as mcolors

    os.makedirs(folder, exist_ok=True)
    col_labels = list(col_labels) if col_labels else list(variables)
    n_rows, n_cols = len(group_order), len(variables)
    data = np.full((n_rows, n_cols), np.nan)
    for i, group in enumerate(group_order):
        sub = df[df[group_col] == group]
        for j, var in enumerate(variables):
            vals = sub[var].dropna()
            if len(vals):
                data[i, j] = float(vals.mean())

    cmap = mcolors.LinearSegmentedColormap.from_list(
        "heat", ["#F3F5F8", base_color])
    cmap = cmap.with_extremes(bad="#E8EAED")
    valid = data[~np.isnan(data)]
    vmax = float(valid.max()) if len(valid) else 1.0
    vmax = vmax if vmax > 0 else 1.0

    cell = 0.9
    fig_w = max(3.2, n_cols * cell + 2.6)
    fig_h = max(2.4, n_rows * cell + 1.4)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h))
    im = ax.imshow(np.ma.masked_invalid(data), cmap=cmap, vmin=0.0,
                   vmax=vmax, aspect="equal")

    for i in range(n_rows):
        for j in range(n_cols):
            val = data[i, j]
            if val != val:  # NaN
                continue
            # A bright cell needs dark text and a dark cell needs light
            # text to stay legible across the whole scale.
            frac = val / vmax if vmax else 0.0
            ax.text(j, i, _fmt(round(val, 3)), ha="center", va="center",
                    fontsize=10, fontweight="bold",
                    color="white" if frac > 0.6 else "black")

    long_cols = any(len(str(c)) > 8 for c in col_labels)
    ax.set_xticks(range(n_cols))
    ax.set_xticklabels(col_labels, fontsize=11, fontweight="bold",
                       rotation=30 if long_cols else 0,
                       ha="right" if long_cols else "center")
    ax.set_yticks(range(n_rows))
    ax.set_yticklabels(group_order, fontsize=11, fontweight="bold")
    ax.tick_params(length=0)
    for spine in ax.spines.values():
        spine.set_visible(False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.06)
    cbar.outline.set_visible(False)
    # 3 ticks — bottom, middle, top — same suite-wide convention as
    # _make_ticks' own default and every other Plots-mode heatmap
    # colourbar (heatmaps_erg_vep.py, plots_behavior.py); matplotlib's
    # own auto-generated ticks would otherwise give this the only
    # colourbar in the app still showing more than three.
    cbar.set_ticks([0, vmax / 2, vmax])
    cbar.set_ticklabels([_fmt(t) for t in (0, vmax / 2, vmax)])
    cbar.ax.tick_params(labelsize=10)
    if value_label:
        cbar.set_label(value_label, fontsize=12, fontweight="bold")

    plt.tight_layout()
    plt.savefig(os.path.join(folder, filename),
                dpi=600, format="pdf", bbox_inches="tight")
    plt.close(fig)

    if on_progress_step is not None:
        on_progress_step()
