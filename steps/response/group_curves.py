"""
Group curves: the pupil's time course per animal and per group.

Per recording:
  1. The kinetic signal, smoothed for display with a 15 s Savitzky-Golay
     filter inside each protocol segment (dark adaptation, each light, each
     recovery) in the recording's real time, never across a light edge
     (crossing one is what makes a curve anticipate the stimulus).
  2. Divided by the baseline (median of the detected frames in the minute
     before the first onset), as % of baseline. The pupil diameter (the
     fitted ellipse's major axis) goes through the same smoothing, baseline
     and masking, as % of its own baseline.
  3. Interpolated onto a 1 s grid in aligned time (every real onset and
     offset pinned to its nominal time).
  4. Masked in 1 min blocks of aligned time: a block with less than 80 %
     detected frames is left empty. A recording whose baseline minute
     fails is dropped. A trial the protocol excludes is masked from the
     start of its pre window to the end of its post window.

Group curve, "animal-adjusted mean ± SD" (SD, as everywhere in the suite):
the additive model y[i, t] = μ[t] + b[i], fitted on the observed cells by
alternating weighted means, with b centred to mean 0. Each animal fades in
and out over 10 s at the edges of its masked stretches; the spread between
animals is SD[t] = √(var(b) + weighted residual variance[t]), and the curve
is left blank where the effective number of animals (Kish n_eff) is under 3.
Where every animal is present with full weight, μ[t] equals the plain mean
exactly. A plain mean jumps whenever an animal whose level differs from the
others enters or leaves; the offset b[i] removes that jump. The model
assumes animals differ by a constant offset.

Detection scores are summarised as a plain mean ± SD: they describe the
recordings, not a response, and nothing is masked.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

from pupil_preprocessing import DIAM, FLAG, HIPPUS, KIN, smooth_signal
from stim_timing import align_time, segment_edges, trials_of, windows

DEFAULTS = {"display_window_s": 15.0, "block_s": 60.0, "min_coverage": 0.80,
            "fade_s": 10.0, "min_n_eff": 3.0, "baseline_window_s": 60.0,
            "pre_s": 60.0, "post_s": 60.0}

# family: (output folder, y label)
# Response, diameter, velocity and hippus are also drawn as heatmaps, in
# {family}_heatmap/.
FAMILIES = {
    "response": ("mean_response", "Pupil area (% baseline)"),
    "diameter": ("mean_diameter", "Pupil diameter (% baseline)"),
    "velocity": ("mean_velocity", "Velocity (% baseline/s)"),
    "hippus": ("mean_hippus", "Hippus (% diameter)"),
    "score": ("mean_score", "Detection score (%)"),
}
SCORE_THRESHOLDS = {"eye": 80.0, "pupil": 50.0}
SCORE_COLOURS = {"eye": "#3B3B3B", "pupil": "#0072B2"}


def time_grid(protocol: dict, post_s: float = 60.0) -> np.ndarray:
    """Whole seconds of aligned time, 0 to the last offset plus the post
    window, both included."""
    end = trials_of(protocol)[-1][1] + post_s
    return np.arange(0, end + 1, 1.0)


def _baseline(frames, col, timing, window_s):
    t = frames["time_s"].to_numpy(float)
    on1 = timing[0]["onset"]
    win = (t >= on1 - window_s) & (t < on1) & (frames[FLAG].to_numpy() == 0)
    return pd.Series(np.asarray(frames[col])[win]).dropna().median()


def recording_curves(frames: pd.DataFrame, timing: list, protocol: dict,
                     fps: float, settings: dict = None,
                     skip_trials=()) -> tuple:
    """(curves, reason). *curves* is indexed by aligned second and holds
    response, velocity, hippus, eye_score and pupil_score; *reason* is ""
    or why the recording was dropped. *skip_trials* are the trials the
    protocol excludes for this recording."""
    from scipy.interpolate import interp1d
    cfg = {**DEFAULTS, **(settings or {})}
    grid = time_grid(protocol, cfg["post_s"])
    t_real = frames["time_s"].to_numpy(float)
    kin = frames[KIN].to_numpy(float)
    diam = frames[DIAM].to_numpy(float)
    plot = np.full(len(kin), np.nan)
    dplot = np.full(len(kin), np.nan)
    edges = segment_edges(timing)
    for a, b in zip(edges[:-1], edges[1:]):
        seg = (t_real >= a) & (t_real < b)
        if seg.sum() >= 5:
            window = min(cfg["display_window_s"], (seg.sum() - 1) / fps)
            plot[seg] = smooth_signal(kin[seg], fps, window)
            dplot[seg] = smooth_signal(diam[seg], fps, window)
    work = pd.DataFrame({"time_s": t_real, "_plot": plot, "_dplot": dplot,
                         FLAG: frames[FLAG].to_numpy()})
    base = _baseline(work, "_plot", timing, cfg["baseline_window_s"])
    if not base > 0:
        return None, "baseline area is zero or missing"
    on1 = timing[0]["onset"]
    bwin = (t_real >= on1 - cfg["baseline_window_s"]) & (t_real < on1)
    flags = frames[FLAG].to_numpy()
    if len(flags[bwin]) and (1.0 - flags[bwin].mean()) < cfg["min_coverage"]:
        return None, "baseline minute below the coverage threshold"

    ta = align_time(t_real, timing, skip_trials)

    def resample(values):
        return interp1d(ta, values, kind="linear", bounds_error=False,
                        fill_value=np.nan)(grid)
    response = resample(plot / base * 100)
    mask = np.zeros(len(grid), dtype=bool)
    block = cfg["block_s"]
    for b0 in np.arange(0, grid[-1] + 1, block):
        inb = (ta >= b0) & (ta < b0 + block)
        cov = 1.0 - flags[inb].mean() if inb.any() else 0.0
        if cov < cfg["min_coverage"]:
            mask[(grid >= b0) & (grid < b0 + block)] = True
    for r in timing:
        if r["trial"] in set(skip_trials):
            mask[(grid >= r["nominal_onset"] - cfg["pre_s"])
                 & (grid < r["nominal_offset"] + cfg["post_s"])] = True
    response[mask] = np.nan
    d_base = _baseline(work, "_dplot", timing, cfg["baseline_window_s"])
    diameter = (resample(dplot / d_base * 100) if d_base > 0
                else np.full(len(grid), np.nan))
    diameter[np.isnan(response)] = np.nan
    velocity = np.gradient(response, grid)
    hip_base = _baseline(frames, DIAM, timing, cfg["baseline_window_s"])
    hippus = (resample(frames[HIPPUS].to_numpy(float) / hip_base * 100)
              if hip_base > 0 else np.full(len(grid), np.nan))
    hippus[np.isnan(response)] = np.nan
    out = pd.DataFrame({
        "response": response, "diameter": diameter, "velocity": velocity,
        "hippus": hippus,
        "eye_score": resample(frames["eye.score"].to_numpy(float)) * 100,
        "pupil_score": resample(frames["pupil.score"].to_numpy(float)) * 100,
    }, index=pd.Index(grid.astype(int), name="time_s"))
    return out, ""


# ── Animal-adjusted mean ─────────────────────────────────────────────────────
def fade_weights(present: np.ndarray, fade: float) -> np.ndarray:
    """Weight of each present cell: its distance, in samples, to the nearest
    absent cell of the same animal divided by *fade*, capped at 1. The ends
    of the time axis are not absences."""
    n, T = present.shape
    w = np.zeros((n, T))
    for i in range(n):
        dist = np.full(T, np.inf)
        last = -np.inf
        for t in range(T):
            if not present[i, t]:
                last = t
            dist[t] = t - last
        last = np.inf
        for t in range(T - 1, -1, -1):
            if not present[i, t]:
                last = t
            dist[t] = min(dist[t], last - t)
        w[i] = np.where(present[i], np.minimum(1.0, dist / fade), 0.0)
    return w


def adjusted_mean(Y: np.ndarray, fade: float = 10.0, min_n_eff: float = 3.0,
                  tol: float = 1e-12, max_iter: int = 2000) -> dict:
    """Fit y[i, t] = μ[t] + b[i] on the observed cells of *Y* (animals ×
    seconds, NaN where masked). Returns mu, sd (the spread between
    animals), n_eff, n (animals present with any weight), b and the
    weights."""
    Y = np.asarray(Y, dtype=float)
    present = np.isfinite(Y)
    w = fade_weights(present, fade)
    Yz = np.where(present, Y, 0.0)
    wsum_t = w.sum(axis=0)
    wsum_i = w.sum(axis=1)
    active = wsum_i > 0
    b = np.zeros(Y.shape[0])
    mu = np.full(Y.shape[1], np.nan)
    for _ in range(max_iter):
        with np.errstate(invalid="ignore", divide="ignore"):
            mu_new = (w * (Yz - b[:, None])).sum(axis=0) / wsum_t
        mu_fill = np.where(np.isfinite(mu_new), mu_new, 0.0)
        with np.errstate(invalid="ignore", divide="ignore"):
            b_new = (w * (Yz - mu_fill[None, :])).sum(axis=1) / wsum_i
        b_new = np.where(active, b_new, 0.0)
        shift = b_new[active].mean() if active.any() else 0.0
        b_new = np.where(active, b_new - shift, 0.0)
        mu_new = mu_new + shift
        diff = np.abs(np.nan_to_num(mu_new - mu, nan=0.0))
        done = (np.all(np.isfinite(mu) == np.isfinite(mu_new))
                and diff.max(initial=0.0) < tol
                and np.abs(b_new - b).max(initial=0.0) < tol)
        mu, b = mu_new, b_new
        if done:
            break
    mu_fill = np.where(np.isfinite(mu), mu, 0.0)
    resid = np.where(present, Yz - mu_fill[None, :] - b[:, None], 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        rvar = (w * resid ** 2).sum(axis=0) / wsum_t
        n_eff = wsum_t ** 2 / (w ** 2).sum(axis=0)
    var_b = float(np.var(b[active], ddof=1)) if active.sum() > 1 else 0.0
    with np.errstate(invalid="ignore", divide="ignore"):
        sd = np.sqrt(var_b + rvar)
    n_eff = np.nan_to_num(n_eff)
    blank = ~(n_eff >= min_n_eff)
    return {"mu": np.where(blank, np.nan, mu),
            "sd": np.where(blank, np.nan, sd), "n_eff": n_eff,
            "n": (w > 0).sum(axis=0), "b": b, "w": w}


def summarise(long: pd.DataFrame, value: str, seconds, fade: float = 10.0,
              min_n_eff: float = 3.0, plain: bool = False) -> pd.DataFrame:
    """Group curve of *value* for every (light, series) in *long* (columns
    mouse_id, light, series, treatment, group, time_s and *value*). The
    animal-adjusted mean ± SD, or, with *plain*, the plain mean ± SD."""
    rows = []
    seconds = list(seconds)
    for (light, series), sub in long.groupby(["light", "series"],
                                             sort=False):
        piv = sub.pivot_table(index="mouse_id", columns="time_s",
                              values=value, aggfunc="mean")
        Y = piv.reindex(columns=seconds).to_numpy(float)
        if plain:
            n = np.isfinite(Y).sum(axis=0)
            with np.errstate(invalid="ignore", divide="ignore"):
                total = np.nansum(Y, axis=0)
                mu = np.where(n > 0, total / np.maximum(n, 1), np.nan)
                dev = np.where(np.isfinite(Y), (Y - mu[None, :]) ** 2, 0.0)
                sd = np.where(n > 1, np.sqrt(dev.sum(axis=0)
                                             / np.maximum(n - 1, 1)), np.nan)
            res = {"mu": mu, "sd": sd, "n_eff": n.astype(float), "n": n}
        else:
            res = adjusted_mean(Y, fade, min_n_eff)
        first = sub.iloc[0]
        rows.append(pd.DataFrame({
            "light": light, "series": series,
            "treatment": first["treatment"], "group": first["group"],
            "time_s": seconds, "mean": res["mu"], "spread": res["sd"],
            "n_eff": res["n_eff"], "n": res["n"]}))
    return pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()


# ── Figures ──────────────────────────────────────────────────────────────────
_NICE_STEPS = (1.0, 2.0, 2.5, 5.0)


def _nice_steps(start: float):
    """Round steps (1, 2, 2.5, 5 × 10^k) from the one just under *start*."""
    k = int(np.floor(np.log10(start))) - 1 if start > 0 else -3
    while True:
        for m in _NICE_STEPS:
            yield m * 10 ** k
        k += 1


def nice_axis(lo: float, hi: float) -> tuple:
    """(ylim, ticks) for data spanning lo..hi: equally spaced ticks on a
    round step (1, 2, 2.5 or 5 × 10^k), with 0 always one of them. Data on
    one side of 0 get three ticks from 0 (0, step, 2·step); data on both
    sides reach below 0 only as far as they need, in at most four ticks."""
    lo, hi = float(np.nanmin([lo, 0.0])), float(np.nanmax([hi, 0.0]))
    if not np.isfinite(lo) or not np.isfinite(hi) or hi - lo <= 0:
        return (0.0, 1.0), [0.0, 0.5, 1.0]
    eps = 1e-9
    if lo >= 0 or hi <= 0:
        reach = max(abs(lo), abs(hi))
        step = next(st for st in _nice_steps(reach / 2)
                    if 2 * st >= reach * (1 - eps))
        ticks = [0.0, step, 2 * step] if lo >= 0 else \
            [-2 * step, -step, 0.0]
    else:
        for step in _nice_steps((hi - lo) / 3):
            a = np.floor(lo / step + eps)
            b = np.ceil(hi / step - eps)
            if b - a + 1 <= 4:
                break
        ticks = [float(k * step) for k in range(int(a), int(b) + 1)]
    ticks = [round(t, 10) + 0.0 for t in ticks]
    return (ticks[0], ticks[-1]), ticks


def condition_labels(names) -> dict:
    """How each condition or treatment name is shown: a part every name
    shares (the light, usually) dropped, "trialk" as "Trial k", a treatment written as A + "and" + B
    (both themselves conditions) shown as "A + B", underscores as spaces,
    and long names wrapped onto two lines."""
    import re
    import textwrap
    names = [str(n) for n in names]
    parts = [n.split("_") for n in names]
    # A part every name shares (the light, usually) says nothing.
    if len(names) > 1:
        shared = set(parts[0]).intersection(*parts[1:])
        trimmed = [[t for t in p if t not in shared] for p in parts]
        if all(trimmed):
            parts = trimmed
    short = ["_".join(p) for p in parts]
    known = set(short)
    out = {}
    for name, sh in zip(names, short):
        label = sh
        for i in range(1, len(sh)):
            left, rest = sh[:i], sh[i:]
            if rest.startswith("and") and left in known and \
                    rest[3:] in known:
                label = f"{left} + {rest[3:]}"
                break
        label = re.sub(r"(?:^|(?<=_))trial(\d+)$", r"Trial \1",
                       label).replace("_", " ")
        out[name] = "\n".join(textwrap.wrap(label, 14)) or label
    return out


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", labelsize=14, width=1.5)
    for lbl in ax.get_xticklabels() + ax.get_yticklabels():
        lbl.set_fontweight("bold")


_LINESTYLES = ("-", "--", ":", "-.")
# Okabe-Ito hues in the order that keeps every prefix most separable for
# deutan, protan and tritan vision (worst pair: 2 groups ΔE 32.6, 4 groups
# 14.9, 6 groups 8.6; the first six never fall below the ΔE 8 target).
GROUP_PALETTE = ("#E69F00", "#882255", "#56B4E9", "#0072B2", "#D55E00",
                 "#009E73", "#CC79A7")
# The colour of each light, for the stimulus marks on the time axis.
# White light is marked yellow.
STIM_COLOURS = {"white": "#F2C200", "green": "#2CA02C", "blue": "#1F77B4",
                "uv": "#6A5ACD", "violet": "#8A2BE2", "red": "#D62728",
                "amber": "#FFB000", "yellow": "#F2C200", "cyan": "#17BECF",
                "orange": "#FF7F0E"}
STIM_MARK_SIZE = 10           # points


def draw_stim_marks(ax, protocol, lo: float, hi: float, offset: float,
                    light: str, y: float = None, marker: str = "^"):
    """Each light of the protocol marked by a small triangle at its onset,
    in the light's colour, instead of a shaded band. By default the
    triangle sits under the time axis's numbers (call it once the axis is
    styled, so their size is known) and the axis title moves down to make
    room; *y* (axes fraction) and *marker* place it elsewhere, such as on a
    separate track."""
    colour = STIM_COLOURS.get(light, "#F2C200")
    tr = ax.get_xaxis_transform()
    xs = [(on - offset) / 60.0 for on, _off in trials_of(protocol)
          if lo <= on <= hi]
    if not xs:
        return
    if y is None:
        from matplotlib.transforms import ScaledTranslation
        tick = ax.xaxis.get_major_ticks()[0]
        below = (tick.tick1line.get_markersize() + tick.get_pad()
                 + tick.label1.get_fontsize() * 1.15 + 3
                 + STIM_MARK_SIZE / 2)
        tr = tr + ScaledTranslation(0, -below / 72,
                                    ax.figure.dpi_scale_trans)
        y = 0.0
        ax.xaxis.labelpad += STIM_MARK_SIZE + 4
    ax.plot(xs, [y] * len(xs), linestyle="none", marker=marker,
            markersize=STIM_MARK_SIZE, markerfacecolor=colour,
            markeredgewidth=0, transform=tr, clip_on=False, zorder=6)


def display_name(row, one_group: bool, labels: dict = None) -> str:
    """A series' name in a figure: the treatment alone when every animal
    is in one group (the group adds nothing), as condition_labels shows
    it (*labels*)."""
    labels = labels or {}
    trt = str(row["treatment"])
    if one_group and trt:
        return labels.get(trt, trt).replace("\n", " ")
    if trt and str(row["group"]):
        return f"{labels.get(trt, trt)} · {row['group']}".replace("\n", " ")
    return str(row["series"])


def _tick_text(v: float) -> str:
    if abs(v - round(v)) < 1e-6:
        return f"{int(round(v))}"
    return f"{float(f'{v:.3g}'):g}"


def series_styles(series_keys, group_colors=None) -> dict:
    """Colour and line style per (treatment, group) series. With two or
    more groups, the colour is the group's own and the line style marks
    the treatment; with one group or none, the colour marks the treatment
    (its own entry in *group_colors* when compared by treatment)."""
    group_colors = group_colors or {}
    treatments = list(dict.fromkeys(t for t, _g in series_keys))
    groups = list(dict.fromkeys(g for _t, g in series_keys if g))
    out = {}
    for t, g in series_keys:
        if len(groups) > 1:
            # An animal missing from the metadata has no group: grey.
            colour = (group_colors.get(g) or GROUP_PALETTE[
                groups.index(g) % len(GROUP_PALETTE)]) if g \
                else "#9E9E9E"
            ls = _LINESTYLES[treatments.index(t) % len(_LINESTYLES)]
        else:
            # Compared by treatment, the treatment's own swatch; with a
            # single treatment (or none named), the group's own swatch.
            colour = group_colors.get(t) or (
                group_colors.get(g) if len(treatments) == 1 and g else None) \
                or GROUP_PALETTE[treatments.index(t) % len(GROUP_PALETTE)]
            ls = "-"
        out[(t, g)] = (colour, ls)
    return out


def series_label(treatment: str, group: str) -> str:
    parts = [p for p in (treatment, group) if p]
    if group == "" and treatment == "":
        return "all"
    return " · ".join(parts) if parts else "all"


def n_label(n) -> str:
    n = [int(v) for v in n if v > 0]
    if not n:
        return "0"
    return f"{min(n)}–{max(n)}" if min(n) != max(n) else f"{max(n)}"


def plot_family(summary: pd.DataFrame, family: str, window: str,
                span: tuple, protocol, styles: dict, out_dir: str,
                score_summary: dict = None) -> list:
    """One PDF per light for one figure family and window, the y scale
    shared across every light and group of that family and window. For the
    score family, *score_summary* holds {"eye": df, "pupil": df}. Returns
    the written paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder, ylabel = FAMILIES[family]
    lo, hi = span
    offset = lo if window == "stimulus" else 0.0
    written = []

    def clip(df):
        return df[(df["time_s"] >= lo) & (df["time_s"] <= hi)] \
            if df is not None and len(df) else pd.DataFrame()

    if family == "score":
        parts = {k: clip(v) for k, v in (score_summary or {}).items()}
        lights = list(dict.fromkeys(
            l for v in parts.values() if len(v) for l in v["light"]))
    else:
        data = clip(summary)
        if data.empty or not np.isfinite(data["mean"]).any():
            return written
        spread = data["spread"].fillna(0.0)
        y_lo = float(np.nanmin(data["mean"] - spread))
        y_hi = float(np.nanmax(data["mean"] + spread))
        # An area and a hippus amplitude cannot fall below 0: their axis
        # starts there and the SD band is cut at it. Velocity is signed.
        signed = family == "velocity"
        ylim, yticks = nice_axis(y_lo if signed else 0.0, y_hi)
        labels = condition_labels(
            dict.fromkeys(data["treatment"].astype(str)))
        lights = list(dict.fromkeys(data["light"]))

    for light in lights:
        fig, ax = plt.subplots(figsize=(12, 4))
        handles = []
        if family == "score":
            # Detection quality over every recording of this light: one
            # line per score, each with its own acceptance threshold.
            for name in ("eye", "pupil"):
                d = parts.get(name, pd.DataFrame())
                d = d[d["light"] == light] if len(d) else d
                if not len(d):
                    continue
                colour = SCORE_COLOURS[name]
                tm = (d["time_s"].to_numpy(float) - offset) / 60.0
                m = d["mean"].to_numpy(float)
                e = d["spread"].to_numpy(float)
                h, = ax.plot(tm, m, color=colour, lw=1.4,
                             label=f"{name.capitalize()} score "
                                   f"(n = {int(d['n'].max())})")
                ax.fill_between(tm, m - e, m + e, color=colour, alpha=0.15,
                                lw=0)
                ax.axhline(SCORE_THRESHOLDS[name], color=colour, lw=1,
                           ls="--")
                handles.append(h)
            ax.set_ylim(0, 100)
            ax.set_yticks([0, 50, 100])
            title = "Mean ± SD over recordings; dashed: threshold"
        else:
            sub = data[data["light"] == light]
            one_group = sub["group"].astype(str).replace("", np.nan) \
                .nunique() <= 1
            for series, ss in sub.groupby("series", sort=False):
                colour, ls = styles.get(
                    (ss.iloc[0]["treatment"], ss.iloc[0]["group"]),
                    ("#333333", "-"))
                tm = (ss["time_s"].to_numpy(float) - offset) / 60.0
                m = ss["mean"].to_numpy(float)
                e = ss["spread"].to_numpy(float)
                shown = ss.loc[np.isfinite(m), "n"]
                name = display_name(ss.iloc[0], one_group, labels)
                h, = ax.plot(tm, m, color=colour, ls=ls, lw=2,
                             label=f"{name} (n = {n_label(shown)})")
                low = m - e if signed else np.maximum(m - e, 0.0)
                ax.fill_between(tm, low, m + e, color=colour, alpha=0.2,
                                lw=0)
                handles.append(h)
            ax.set_yticks(yticks)
            ax.set_yticklabels([_tick_text(t) for t in yticks])
            if family in ("response", "diameter"):
                # Baseline as a reference line, not a tick.
                ax.axhline(100, color="#888888", lw=1, ls=":")
            elif family == "velocity":
                ax.axhline(0, color="#888888", lw=1, ls=":")
            ax.set_ylim(*ylim)
            title = "Animal-adjusted mean ± SD"
        ax.set_xlim(0, (hi - offset) / 60.0)
        ax.set_xlabel("Time (min)", fontsize=16, fontweight="bold")
        ax.set_ylabel(ylabel, fontsize=16, fontweight="bold")
        _style(ax)
        draw_stim_marks(ax, protocol, lo, hi, offset, light)
        if handles:
            ax.legend(handles=handles, loc="upper center",
                      bbox_to_anchor=(0.5, 1.30),
                      ncol=min(3, len(handles)), frameon=False, fontsize=11,
                      title=title, title_fontsize=12)
        path = os.path.join(out_dir, folder, window, f"{light}.pdf")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=600, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


# Heatmap colour. Pupil area against baseline on a log scale centred on
# 100 %, so halving and doubling sit the same distance from it; velocity
# linear and centred on 0. No change is white, constriction runs to black
# and dilation to red (the ColorBrewer RdBu red end); hippus, an amplitude
# from 0 up, runs from white to the same red. Black against red stays
# apart for colour-blind readers through lightness alone. The rows are
# named, not swatched, so the red is never read as a group. A cell with
# no animal is hatched, not grey, which would read as a mild constriction.
HEATMAP_LOW, HEATMAP_MID, HEATMAP_HIGH = "#000000", "#FFFFFF", "#B2182B"
HEATMAP_LABELS = {"response": "Pupil area\n(% baseline)",
                  "diameter": "Pupil diameter\n(% baseline)",
                  "velocity": "Velocity\n(% baseline/s)",
                  "hippus": "Hippus\n(% diameter)"}
_HEATMAP_RATIOS = (1.25, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 50.0, 100.0)


def heatmap_ratio(values) -> float:
    """The symmetric range of the heatmap scale as a ratio to baseline (2
    means 50 % to 200 %): the smallest of 1.25, 1.5, 2, 3, 5, 10, ... that
    covers every value."""
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v) & (v > 0)]
    if not len(v):
        return 2.0
    reach = float(np.max(np.abs(np.log10(v / 100.0))))
    for r in _HEATMAP_RATIOS:
        if np.log10(r) >= reach - 1e-9:
            return r
    return _HEATMAP_RATIOS[-1]


def _pct(v: float) -> str:
    if v >= 1 and abs(v - round(v)) < 1e-6:
        return f"{int(round(v))} %"
    return f"{float(f'{v:.3g}'):g} %"


def _heatmap_scale(family: str, values):
    """(colour values, vmin, vmax, colourmap colours, colourbar ticks,
    their labels) for one family's heatmap over *values*. Velocity peaks
    for a second or two at each light's onset and offset, so its scale
    covers the 98th percentile of the values, not the peak: on the peak's
    scale the rest of the response would be all near-white. The few
    values beyond it are drawn at full colour, and the colour bar says
    so with an arrow at each end."""
    v = np.asarray(values, dtype=float)
    if family in ("response", "diameter"):
        lim = float(np.log10(heatmap_ratio(v)))
        with np.errstate(divide="ignore", invalid="ignore"):
            shown = np.where(v > 0, np.log10(v / 100.0), np.nan)
        return (shown, -lim, lim, [HEATMAP_LOW, HEATMAP_MID, HEATMAP_HIGH],
                [-lim, 0.0, lim],
                [_pct(100 / 10 ** lim), _pct(100), _pct(100 * 10 ** lim)])
    finite = v[np.isfinite(v)]
    if family == "velocity":
        reach = float(np.percentile(np.abs(finite), 98)) if len(finite) \
            else 1.0
        lim = nice_axis(0.0, reach)[1][-1]
        return (v, -lim, lim, [HEATMAP_LOW, HEATMAP_MID, HEATMAP_HIGH],
                [-lim, 0.0, lim],
                [_tick_text(-lim), "0", _tick_text(lim)])
    top = nice_axis(0.0, float(np.max(finite)) if len(finite) else 1.0)[1][-1]
    return (v, 0.0, top, [HEATMAP_MID, HEATMAP_HIGH],
            [0.0, top / 2, top],
            ["0", _tick_text(top / 2), _tick_text(top)])


def plot_curve_heatmaps(summary: pd.DataFrame, family: str, window: str,
                        span: tuple, protocol, styles: dict,
                        out_dir: str) -> list:
    """One family's group curves (response, velocity or hippus) as a
    heatmap, one PDF per light: one row per series (treatment and/or
    group), time across, the animal-adjusted mean as colour on one scale
    shared by every row and light of the window, so rows compare directly.
    Each light is a triangle at its onset on a track above. Returns the
    written paths."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from matplotlib.patches import Rectangle

    lo, hi = span
    offset = lo if window == "stimulus" else 0.0
    data = summary[(summary["time_s"] >= lo) & (summary["time_s"] <= hi)]
    if data.empty or not np.isfinite(data["mean"]).any():
        return []
    _v, vmin, vmax, colours, ticks, tick_labels = _heatmap_scale(
        family, data["mean"])
    cmap = LinearSegmentedColormap.from_list(f"pupil_{family}", colours)
    cmap = cmap.with_extremes(bad=(0, 0, 0, 0))
    one_group = data["group"].astype(str).replace("", np.nan).nunique() <= 1
    written = []
    for light, sub in data.groupby("light", sort=False):
        series = list(dict.fromkeys(sub["series"]))
        seconds = np.array(sorted(sub["time_s"].unique()), dtype=float)
        grid = np.full((len(series), len(seconds)), np.nan)
        col = {t: j for j, t in enumerate(seconds)}
        firsts = []
        for i, name in enumerate(series):
            ss = sub[sub["series"] == name]
            firsts.append(ss.iloc[0])
            for t, m in zip(ss["time_s"].to_numpy(float),
                            ss["mean"].to_numpy(float)):
                grid[i, col[t]] = m
        shown = _heatmap_scale(family, grid)[0]
        step = float(np.median(np.diff(seconds))) if len(seconds) > 1 \
            else 1.0
        edges = (np.append(seconds, seconds[-1] + step) - step / 2
                 - offset) / 60.0
        fig = plt.figure(figsize=(12, 1.5 + 0.5 * len(series)))
        gs = fig.add_gridspec(2, 2, height_ratios=[0.5, len(series)],
                              width_ratios=[1, 0.015], hspace=0.06,
                              wspace=0.02)
        track = fig.add_subplot(gs[0, 0])
        ax = fig.add_subplot(gs[1, 0], sharex=track)
        cax = fig.add_subplot(gs[1, 1])
        # Drawn as one image, not 1 s cells: vector cells leave visible
        # seams between them in a PDF viewer.
        im = ax.pcolormesh(edges, np.arange(len(series) + 1),
                           np.ma.masked_invalid(shown), cmap=cmap,
                           vmin=vmin, vmax=vmax, shading="flat",
                           edgecolors="none", antialiased=False,
                           rasterized=True)
        # Rows are named, not swatched: the scale's red and blue are the
        # only colours in the figure, so no group colour can be read as a
        # value.
        # Cells with no animal are left transparent over a hatch.
        ax.add_patch(Rectangle((edges[0], 0), edges[-1] - edges[0],
                               len(series), facecolor="white",
                               edgecolor="#B0B4BA", hatch="////", lw=0,
                               zorder=0))
        ax.set_ylim(len(series), 0)
        ax.set_yticks(np.arange(len(series)) + 0.5)
        labels = condition_labels(
            dict.fromkeys(str(f["treatment"]) for f in firsts))
        ax.set_yticklabels([display_name(f, one_group, labels)
                            for f in firsts], fontsize=13,
                           fontweight="bold")
        draw_stim_marks(track, protocol, lo, hi, offset, light, y=0.45,
                        marker="v")
        track.set_ylim(0, 1)
        track.axis("off")
        ax.set_xlim(0, (hi - offset) / 60.0)
        ax.set_xlabel("Time (min)", fontsize=16, fontweight="bold")
        _style(ax)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        beyond = np.nanmax(np.abs(grid)) > vmax if family == "velocity" \
            else False
        cb = fig.colorbar(im, cax=cax, extend="both" if beyond else "neither")
        cb.set_ticks(ticks)
        cb.set_ticklabels(tick_labels)
        cb.ax.tick_params(labelsize=12)
        cb.set_label(HEATMAP_LABELS[family], fontsize=13,
                     fontweight="bold")
        cb.outline.set_visible(False)
        path = os.path.join(out_dir, f"{family}_heatmap", window,
                            f"{light}.pdf")
        os.makedirs(os.path.dirname(path), exist_ok=True)
        fig.savefig(path, dpi=600, bbox_inches="tight")
        plt.close(fig)
        written.append(path)
    return written


def render_curve_figures(curves: pd.DataFrame, protocol, out_dir: str,
                         group_of=None, group_colors=None,
                         settings: dict = None) -> tuple:
    """Every group-curve figure from the per-animal curves (the columns
    recording_curves writes, plus mouse_id, light and treatment). *group_of*
    maps a Mouse ID onto its Compare-by group, or is None. Returns (written
    paths, summary table)."""
    cfg = {**DEFAULTS, **(settings or {})}
    curves = curves.copy()
    curves["treatment"] = curves["treatment"].fillna("").astype(str)
    curves["group"] = (curves["mouse_id"].map(group_of) if group_of
                       else "")
    curves["group"] = curves["group"].fillna("").astype(str)
    curves["series"] = [series_label(t, g) for t, g in
                        zip(curves["treatment"], curves["group"])]
    spans = windows(protocol, cfg["post_s"])
    seconds = sorted(curves["time_s"].unique())
    styles = series_styles(
        list(dict.fromkeys(zip(curves["treatment"], curves["group"]))),
        group_colors)
    written, summaries = [], []
    for family in ("response", "diameter", "velocity", "hippus"):
        s = summarise(curves, family, seconds, cfg["fade_s"],
                      cfg["min_n_eff"])
        if s.empty:
            continue
        s.insert(0, "family", family)
        summaries.append(s)
        for window, span in spans.items():
            written += plot_family(s, family, window, span, protocol, styles,
                                   out_dir)
            written += plot_curve_heatmaps(s, family, window, span,
                                           protocol, styles, out_dir)
    pooled = curves.assign(series="all recordings", treatment="", group="")
    scores = {}
    for name in ("eye", "pupil"):
        s = summarise(pooled, f"{name}_score", seconds, plain=True)
        if not s.empty:
            s.insert(0, "family", f"{name}_score")
            summaries.append(s)
            scores[name] = s
    for window, span in spans.items():
        written += plot_family(None, "score", window, span, protocol, styles,
                               out_dir, score_summary=scores)
    summary = (pd.concat(summaries, ignore_index=True) if summaries
               else pd.DataFrame())
    return written, summary
