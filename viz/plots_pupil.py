"""
Plots mode: figures from the per-animal pupil table and the per-animal
curves.

Reads pupil_metrics_report.csv (one row per animal, {condition}_{metric}
columns) and writes, one metric at a time:

  * Lineplots: mean ± SD across the conditions (x-axis), one line per
    group, for a metric measured in two or more conditions.
  * Barplots: one bar per group, for a metric measured in one condition
    only (a one-point line shows nothing); one file per condition.
  * Heatmaps: rows = groups, columns = conditions, each row on its own
    light-to-full tint of the group's colour, for two or more conditions.
  * Dumbbells: for a pair of metrics (t50 to t90, early to sustained
    PIPR), the median of each per group and condition (or trial), joined
    by a line: one file per pair.
  * Group curves: the animal-adjusted mean ± SD time courses (response,
    velocity, hippus, detection score; adaptation and stimulus windows) and
    the response as a heatmap (one row per series, time across), redrawn
    from curves_per_animal.csv.gz with this mode's own Compare-by groups
    and colours.

Every value axis comes from group_curves.nice_axis: equally spaced ticks
on a round step, 0 always among them, reaching below 0 only as far as the
data need (a recovery slope, a dilation recorded as a negative
constriction). Condition names are shown as group_curves.condition_labels
gives them (the shared light dropped, "A + B" for a combined treatment).

Output: {stratum?}/{lineplots|barplots|heatmaps}/{metric}.pdf,
{stratum?}/dumbbells/{start}__{end}.pdf and
{stratum?}/curves/{family}/{window}/{light}.pdf.
"""
from __future__ import annotations

import os
import re

import numpy as np
import pandas as pd

from condition_families import (TREATMENT_COL, detect_condition_families,
                                 parse_condition_col, split_condition,
                                 split_trial)
from group_curves import condition_labels, nice_axis
from group_key import group_key
from plot_functions import plot_bar_jitter, plot_dumbbell, plot_line_shaded
from plr_metrics import METRIC_LABELS

ALL_PLOT_TYPES = {"lineplots", "barplots", "heatmaps", "curves", "dumbbells"}
# The pairs a dumbbell joins when none are given: the constriction's time
# course and the post-illumination response.
DEFAULT_DUMBBELL_PAIRS = [("t50_s", "t90_s"), ("PIPR_early", "PIPR_sustained")]


def _unit(label: str) -> str:
    """The unit in a metric label's parentheses ("Time to 50 % (s)" -> "s")."""
    m = re.search(r"\(([^()]*)\)\s*$", label)
    return m.group(1) if m else ""


def _dumbbell_families(columns, by_trial: bool):
    """The metric families a dumbbell reads, keyed by metric name: per trial
    when the table has the trials (one row per animal and trial level)."""
    fams = detect_condition_families(list(columns), min_levels=1,
                                     include_hippus=True, by_trial=by_trial)
    return {f["name"]: f for f in fams}

# Constriction ratio and the recovery ratio live on 0–1.
_UNIT_METRICS = {"constriction_ratio", "recovery_ratio"}


def safe_folder_name(value) -> str:
    text = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "_", str(value)).strip()
    return text.rstrip(". ") or "_"


def _slug(value) -> str:
    return re.sub(r"[^A-Za-z0-9.,-]+", "_", str(value)).strip("_")


def _raw_treatments(columns) -> list:
    out = []
    for col in columns:
        parsed = parse_condition_col(str(col))
        if parsed is None:
            continue
        treatment = split_condition(split_trial(parsed[0])[0])[0]
        if treatment and treatment not in out:
            out.append(treatment)
    return out


def treatment_names(raw) -> dict:
    """How each treatment is shown, on one line ("A + B" for a combined
    treatment, as group_curves.condition_labels writes it)."""
    labels = condition_labels(list(raw))
    return {t: labels[t].replace("\n", " ") for t in raw}


def table_treatments(columns) -> list:
    """The treatments the per-animal table's {condition}_{metric} columns
    name, as treatment_names shows them, in order of first appearance."""
    raw = _raw_treatments(columns)
    names = treatment_names(raw)
    return [names[t] for t in raw]


def treatment_long(df: pd.DataFrame) -> pd.DataFrame:
    """The per-animal table with treatment, a within-animal factor named in
    the column names, turned into a column: one row per animal and
    treatment, each {treatment}_{light}[_trial{k}]_{metric} column becoming
    {light}[_trial{k}]_{metric}, the treatment written as treatment_names
    shows it. Every other column is repeated on each of the animal's rows;
    a row with no value at all is dropped."""
    names = treatment_names(_raw_treatments(df.columns))
    meta_cols, moved = [], {}
    for col in df.columns:
        parsed = parse_condition_col(str(col))
        if parsed is None:
            meta_cols.append(col)
            continue
        cond, metric = parsed
        base, trial = split_trial(cond)
        treatment, light = split_condition(base)
        if not treatment:
            meta_cols.append(col)
            continue
        name = f"{light}_trial{trial}_{metric}" if trial is not None \
            else f"{light}_{metric}"
        moved.setdefault(names[treatment], {})[col] = name
    parts = []
    for treatment, mapping in moved.items():
        part = df[meta_cols + list(mapping)].rename(columns=mapping)
        part.insert(len(meta_cols), TREATMENT_COL, treatment)
        values = [c for c in part.columns if c in mapping.values()]
        parts.append(part[part[values].notna().any(axis=1)])
    if not parts:
        return df.copy()
    return pd.concat(parts, ignore_index=True)


def _axis(df, columns, metric, group_col=None, points=True):
    """(ylim, yticks) for *metric*: group_curves.nice_axis over each
    group's mean ± SD, and over every animal's value when the figure draws
    them (*points*; a lineplot draws only the mean ± SD), with equally
    spaced ticks on a round step and 0 always among them, except the 0–1
    ratios, which keep 0, 0.5, 1 while their values stay inside it."""
    vals = pd.concat([pd.to_numeric(df[c], errors="coerce")
                      for c in columns if c in df], ignore_index=True)
    vals = vals.dropna()
    if vals.empty:
        return None, None
    if points:
        lo, hi = float(vals.min()), float(vals.max())
    else:
        lo, hi = float(vals.mean()), float(vals.mean())
    groups = [df] if group_col is None or group_col not in df else \
        [g for _k, g in df.groupby(group_col)]
    for g in groups:
        for c in columns:
            v = pd.to_numeric(g[c], errors="coerce").dropna() \
                if c in g else pd.Series(dtype=float)
            if len(v) > 1:
                m, sd = float(v.mean()), float(v.std(ddof=1))
                lo, hi = min(lo, m - sd), max(hi, m + sd)
    if metric in _UNIT_METRICS and lo >= 0 and hi <= 1:
        return (0, 1), [0, 0.5, 1.0]
    return nice_axis(lo, hi)


def _heatmap(df, fam, group_col, group_order, palette, folder, filename,
             ylabel, xlabel="Condition"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap

    levels = fam["levels"]
    M = np.full((len(group_order), len(levels)), np.nan)
    for gi, g in enumerate(group_order):
        sub = df[df[group_col] == g]
        for li, col in enumerate(fam["columns"]):
            v = pd.to_numeric(sub[col], errors="coerce").dropna()
            if len(v):
                M[gi, li] = float(v.mean())
    if np.isnan(M).all():
        return False
    (vmin, vmax), ticks = nice_axis(float(np.nanmin(M)), float(np.nanmax(M)))
    fig, axes = plt.subplots(len(group_order), 1,
                             figsize=(max(5.5, 1.0 + 1.1 * len(levels)),
                                      max(2.0, 0.55 * len(group_order) + 1.4)),
                             sharex=True, squeeze=False)
    for gi, g in enumerate(group_order):
        ax = axes[gi, 0]
        rgb = tuple(int(palette.get(g, "#4C566A").lstrip("#")[i:i + 2], 16)
                    / 255 for i in (0, 2, 4))
        floor = tuple(c + (1 - c) * 0.88 for c in rgb)
        cmap = LinearSegmentedColormap.from_list(f"hm{gi}", [floor, rgb])
        cmap = cmap.with_extremes(bad="#E8EAED")
        im = ax.imshow(np.ma.masked_invalid(M[gi:gi + 1]), cmap=cmap,
                       aspect="auto", vmin=vmin, vmax=vmax)
        ax.set_yticks([0])
        ax.set_yticklabels([str(g)], fontsize=10, fontweight="bold",
                           color=palette.get(g, "#333"))
        for side in ("top", "right", "bottom", "left"):
            ax.spines[side].set_visible(False)
        cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
        cb.outline.set_visible(False)
        cb.set_ticks(ticks)
        cb.ax.tick_params(labelsize=9)
    axes[-1, 0].set_xticks(range(len(levels)))
    names = condition_labels(levels)
    axes[-1, 0].set_xticklabels([names[lv] for lv in levels], fontsize=10)
    axes[-1, 0].set_xlabel(xlabel, fontsize=11, fontweight="bold")
    fig.suptitle(ylabel, fontsize=11, fontweight="bold")
    fig.tight_layout()
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, filename), dpi=600, bbox_inches="tight")
    plt.close(fig)
    return True


def process_plots_pupil(source_path: str, output_folder: str,
                        compare_col: str, group_colors: dict,
                        on_progress=None, stratify_cols: list = None,
                        plot_types: set = None, curves_path: str = None,
                        protocol=None, id_col: str = "Mouse_ID",
                        dumbbell_pairs: list = None) -> list:
    """Write the requested figures and return their paths."""
    df = pd.read_csv(source_path)
    if compare_col not in df.columns:
        raise ValueError(f"Column '{compare_col}' not found in "
                         f"{source_path}.")
    types = ALL_PLOT_TYPES if plot_types is None else \
        set(plot_types) & ALL_PLOT_TYPES
    df[compare_col] = df[compare_col].map(group_key)
    group_order = list(group_colors)
    families = detect_condition_families(list(df.columns), min_levels=1,
                                         include_hippus=True)
    if compare_col == TREATMENT_COL:
        # Compared by treatment (the table from treatment_long): each
        # metric measured per trial also gets its trials across, one line
        # per treatment.
        for fam in detect_condition_families(list(df.columns), min_levels=2,
                                             include_hippus=True,
                                             by_trial=True):
            if any(t is not None for t in fam["trials"]):
                families.append(dict(fam, suffix="__trials",
                                     xlabel="Trial"))
    strata_cols = [c for c in (stratify_cols or []) if c in df.columns]
    if strata_cols:
        import itertools
        combos = list(itertools.product(*[
            sorted(df[c].dropna().unique().tolist(), key=str)
            for c in strata_cols]))
    else:
        combos = [None]

    curves = None
    if "curves" in types and curves_path and os.path.isfile(curves_path) \
            and protocol:
        curves = pd.read_csv(curves_path)

    def steps_for(fam):
        multi = len(fam["levels"]) > 1
        n = 0
        if multi and "lineplots" in types:
            n += 1
        if not multi and "barplots" in types:
            n += len(fam["columns"])
        if multi and "heatmaps" in types:
            n += 1
        return n
    pairs = [tuple(p) for p in (dumbbell_pairs if dumbbell_pairs is not None
                                 else DEFAULT_DUMBBELL_PAIRS)] \
        if "dumbbells" in types else []
    by_trial = any(split_trial(p[0])[1] is not None
                   for p in map(parse_condition_col, map(str, df.columns)) if p)
    dfams = _dumbbell_families(df.columns, by_trial) if pairs else {}
    total = len(combos) * (sum(steps_for(f) for f in families) + len(pairs)
                           + (1 if curves is not None else 0))
    done = [0]
    written = []

    def tick(label):
        done[0] += 1
        if on_progress:
            on_progress(done[0], max(total, 1), label)

    for combo in combos:
        if combo is None:
            sub, out = df, output_folder
        else:
            mask = pd.Series(True, index=df.index)
            for col, val in zip(strata_cols, combo):
                mask &= df[col] == val
            sub = df[mask]
            out = os.path.join(output_folder, safe_folder_name(
                "_".join(str(v) for v in combo)))
        for fam in families:
            metric = fam["name"]
            label = METRIC_LABELS.get(metric, metric)
            multi = len(fam["levels"]) > 1
            ylim, yticks = _axis(sub, fam["columns"], metric, compare_col,
                                 points=not multi)
            if not multi and "barplots" in types:
                for level, col in zip(fam["levels"], fam["columns"]):
                    name = f"{metric}__{_slug(level)}.pdf"
                    plot_bar_jitter(df=sub, variable=col,
                                    group_col=compare_col,
                                    group_order=group_order,
                                    palette=group_colors,
                                    folder=os.path.join(out, "barplots"),
                                    filename=name, ylabel=label,
                                    ylim=ylim, yticks=yticks)
                    written.append(os.path.join(out, "barplots", name))
                    tick(name)
            if multi and "lineplots" in types:
                name = f"{metric}{fam.get('suffix', '')}.pdf"
                names = condition_labels(fam["levels"])
                plot_line_shaded(df=sub, variables=fam["columns"],
                                 x_labels=[names[lv] for lv in fam["levels"]],
                                 group_col=compare_col,
                                 group_order=group_order,
                                 palette=group_colors,
                                 folder=os.path.join(out, "lineplots"),
                                 filename=name, ylabel=label,
                                 xlabel=fam.get("xlabel", "Condition"),
                                 ylim=ylim, yticks=yticks)
                written.append(os.path.join(out, "lineplots", name))
                tick(name)
            if multi and "heatmaps" in types:
                name = f"{metric}{fam.get('suffix', '')}.pdf"
                if _heatmap(sub, fam, compare_col, group_order, group_colors,
                            os.path.join(out, "heatmaps"), name, label,
                            fam.get("xlabel", "Condition")):
                    written.append(os.path.join(out, "heatmaps", name))
                tick(name)
        for a, b in pairs:
            fa, fb = dfams.get(a), dfams.get(b)
            name = f"{a}__{b}.pdf"
            if fa and fb:
                cb = dict(zip(fb["levels"], fb["columns"]))
                levels = [lv for lv in fa["levels"] if lv in cb]
                ca = dict(zip(fa["levels"], fa["columns"]))
                names = condition_labels(levels)
                la, lb = METRIC_LABELS.get(a, a), METRIC_LABELS.get(b, b)
                unit = _unit(la) if _unit(la) == _unit(lb) else ""
                if levels and plot_dumbbell(
                        df=sub, start_vars=[ca[lv] for lv in levels],
                        end_vars=[cb[lv] for lv in levels],
                        level_labels=[names[lv].replace("\n", " ") for lv in levels],
                        group_col=compare_col, group_order=group_order,
                        palette=group_colors,
                        folder=os.path.join(out, "dumbbells"), filename=name,
                        xlabel=f"Median ({unit})" if unit else "Median",
                        start_label=re.sub(r"\s*\([^()]*\)\s*$", "", la),
                        end_label=re.sub(r"\s*\([^()]*\)\s*$", "", lb)):
                    written.append(os.path.join(out, "dumbbells", name))
            tick(name)
        if curves is not None:
            from group_curves import render_curve_figures
            ids = set(sub[id_col].astype(str)) if id_col in sub else None
            part = curves if ids is None else \
                curves[curves["mouse_id"].astype(str).isin(ids)]
            # By treatment, the curves already separate the treatments and
            # the swatches colour them; otherwise each animal's group.
            groups = None if compare_col == TREATMENT_COL else \
                {str(m): group_key(g) for m, g in
                 zip(sub.get(id_col, []), sub[compare_col])}.get
            colours = group_colors
            if compare_col == TREATMENT_COL:
                # The swatches name treatments as treatment_names shows
                # them; the curves keep the file names' spelling.
                shown = treatment_names(list(dict.fromkeys(
                    part["treatment"].dropna().astype(str))))
                colours = {raw: group_colors[name]
                           for raw, name in shown.items()
                           if name in group_colors}
            if len(part):
                figs, _summary = render_curve_figures(
                    part, protocol, os.path.join(out, "curves"),
                    groups, colours)
                written += figs
            tick("curves")
    return written
