"""
Pupillary light reflex metrics: per trial, per recording and per animal.

Windows are per trial and in the recording's real time: pre = [onset − 60,
onset), stim = [onset, offset), post = [offset, offset + 60) (lengths from
the Protocol step). A trial is excluded when the protocol excludes it, or
when its pre or stim window has less than 80 % genuinely detected frames;
post-window metrics are empty when the post window does. Coverage is the
detected frames over fps × the window's nominal length, so a window cut
short by the end of the recording does not look complete.

All metrics read the kinetic signal of the pupil area (pupil.area_ellipse_px2_kin)
by default, or of the pupil diameter (the major axis, pupil.major_kin) with
reflex_signal = "diameter". Relative changes of the area are about twice the
diameter-based ones, so with the diameter the response threshold is converted
to its diameter equivalent, 1 − √(1 − threshold): a 10 % constriction of the
area is a 5.1 % constriction of the diameter.

| Metric                 | Definition                                        |
|------------------------|---------------------------------------------------|
| baseline               | median over the detected frames of pre            |
| peak                   | 5th percentile over the detected frames of stim   |
| constriction_ratio     | (baseline − peak) / baseline                      |
| t50_s, t90_s           | onset to the first crossing of baseline − 0.5·amp |
|                        | and baseline − 0.9·amp                            |
| constriction_velocity  | 0.8·amp / baseline · 100 / (t90 − t10), % / s     |
| AUC_stim               | ∫(baseline − x) dt over stim / (baseline · dur)   |
| recovery_pct           | mean over post / baseline · 100                   |
| recovery_ratio         | (post mean − peak) / amp, only when the           |
|                        | constriction ratio is at least 0.10               |
| recovery_slope         | slope over post, % baseline / s                   |
| PIPR_early / _sustained| mean of the first 10 s / last 15 s of post,       |
|                        | % baseline                                        |
| prelight_change_pct    | mean of the last 10 s of pre, % baseline: how     |
|                        | much the pupil was still changing at light onset  |
| stimulus_mean_pct      | mean from onset to the end of post (the light and |
|                        | the following minute), % baseline                 |

Every analysed trial also carries segmentation_flag: "abrupt_drop" when the
major axis falls by more than 30 % between two consecutive detected frames
from 1 s before to 3 s after light onset, "fast_t50" when the constriction
reaches half its amplitude in less than 0.2 s; empty otherwise. Neither is
physiological. A one-frame drop is the signature of a segmentation that
fragments the pupil at light onset; a t50 that short also appears when the
light came on before the recorded onset, so the pupil was already
constricting. Flagged trials are kept and listed in the report.

t50_s, t90_s and constriction_velocity are empty below a constriction ratio
of 0.10: there is no response to time. Every trial carries response_flag:
"ok", "below_threshold" (constriction ratio under 0.10) or "negative" (the
pupil was larger during the light than before it). Negative trials stay in
the data, since a real pharmacological dilation looks exactly like one, and
the report lists them by condition and trial.

Once per recording: the dark-adaptation fit (a straight line through the
detected frames from 0 to the first onset: slope, r², start and end area,
and the slope and total change in % of the end-of-adaptation baseline) and
the hippus amplitude (mean rolling SD of the band-passed major axis over the
minute before the first onset, as % of the mean major axis there).

Outliers are removed, never replaced: per metric, within each light ×
treatment × trial cell holding at least 5 values, values outside Tukey's
fences (Q1 − 1.5·IQR, Q3 + 1.5·IQR) become empty for that metric of that
trial only. The hippus amplitude is screened per light × treatment.
Screening per trial keeps a real trial-specific effect (a drug acting only
in trial 1) from being removed as an outlier. The same gate as Statistical
Analysis's: when more than 15 % of a cell is flagged, or more than 2 values
in a cell of 20 or fewer, nothing is removed from that cell and the values
are only listed as flagged, since that many points describe a skewed cell
rather than contamination.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from pupil_preprocessing import DIAM, FLAG, HIPPUS, KIN, KIN_DIAM

TRIAL_METRICS = ("constriction_ratio", "t50_s", "t90_s",
                 "constriction_velocity", "AUC_stim", "recovery_pct",
                 "recovery_ratio", "recovery_slope", "PIPR_early",
                 "PIPR_sustained", "prelight_change_pct", "stimulus_mean_pct")
VIDEO_METRICS = ("dark_slope_pct_per_min", "dark_change_pct",
                 "hippus_amplitude_pct")

METRIC_LABELS = {
    "constriction_ratio": "Constriction ratio",
    "t50_s": "Time to 50 % constriction (s)",
    "t90_s": "Time to 90 % constriction (s)",
    "constriction_velocity": "Constriction velocity (% baseline/s)",
    "AUC_stim": "Constriction area under the curve",
    "recovery_pct": "Recovery (% baseline)",
    "recovery_ratio": "Recovery ratio",
    "recovery_slope": "Recovery slope (% baseline/s)",
    "PIPR_early": "Early PIPR (% baseline)",
    "PIPR_sustained": "Sustained PIPR (% baseline)",
    "prelight_change_pct": "Last 10 s before the light (% baseline)",
    "stimulus_mean_pct": "Whole-stimulus mean (% baseline)",
    "dark_slope_pct_per_min": "Dark adaptation slope (%/min)",
    "dark_change_pct": "Dark adaptation change (%)",
    "hippus_amplitude_pct": "Hippus amplitude (% diameter)",
}

_trapezoid = getattr(np, "trapezoid", None) or np.trapz

DEFAULTS = {
    "pre_s": 60.0, "post_s": 60.0, "min_coverage": 0.80,
    "response_threshold": 0.10, "peak_percentile": 5.0,
    "pipr_early_s": 10.0, "pipr_sustained_s": 15.0,
    "coverage_rule": "nominal",
    "hippus_norm_smooth_s": None,
    "outlier_rule": "iqr", "iqr_k": 1.5, "modified_z": 3.5,
    "outlier_min_cell": 5, "min_valid_trials": 2,
    "outlier_pct_skip": 15.0, "outlier_max_n": 2,
    "outlier_max_n_cell_ceiling": 20,
    "reflex_signal": "area", "prelight_tail_s": 10.0,
    "abrupt_drop": 0.30, "fast_t50_s": 0.2,
}


def signal_column(cfg: dict) -> str:
    """The kinetic column every reflex metric reads."""
    return KIN_DIAM if cfg.get("reflex_signal", "area") == "diameter" else KIN


def response_threshold(cfg: dict) -> float:
    """The smallest constriction ratio counted as a response, in the units of
    the signal: the setting is given for the area."""
    thr = cfg["response_threshold"]
    return 1 - (1 - thr) ** 0.5 if cfg.get("reflex_signal", "area") == "diameter" else thr


def _r(v, nd=4):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return np.nan
    return round(float(v), nd)


def _sel(df, t0, t1, detected_only=False):
    m = (df["time_s"] >= t0) & (df["time_s"] < t1)
    if detected_only:
        m &= df[FLAG] == 0
    return m


def _cov(df, t0, t1, fps, rule):
    """Share of genuinely detected frames in [t0, t1): over the frames
    present (rule "present", the reference implementation), or over
    fps × the window's nominal length (rule "nominal")."""
    flags = df.loc[_sel(df, t0, t1), FLAG]
    if rule == "nominal":
        expected = fps * (t1 - t0)
        return float((flags == 0).sum() / expected) if expected > 0 else 0.0
    return 1.0 - flags.mean() if len(flags) else 0.0


def _first_crossing(t, x, level):
    """First time the signal reaches (<=) *level*; NaN if never."""
    idx = np.where(x <= level)[0]
    return float(t[idx[0]]) if len(idx) else np.nan


def trial_metrics(df: pd.DataFrame, trial_id: int, onset: float,
                  offset: float, fps: float, settings: dict = None) -> dict:
    """Metrics of one trial of a preprocessed recording."""
    cfg = {**DEFAULTS, **(settings or {})}
    KIN = signal_column(cfg)
    pre_w = (onset - cfg["pre_s"], onset)
    stim_w = (onset, offset)
    post_w = (offset, offset + cfg["post_s"])
    rule = cfg["coverage_rule"]
    cov_pre = _cov(df, *pre_w, fps, rule)
    cov_stim = _cov(df, *stim_w, fps, rule)
    cov_post = _cov(df, *post_w, fps, rule)
    need = cfg["min_coverage"]
    base = {"trial": trial_id, "stim_onset_s": round(onset, 2),
            "stim_offset_s": round(offset, 2),
            "cov_pre_pct": round(cov_pre * 100, 1),
            "cov_stim_pct": round(cov_stim * 100, 1),
            "cov_post_pct": round(cov_post * 100, 1)}
    pre_det = df.loc[_sel(df, *pre_w, detected_only=True), KIN].dropna()
    stim_det = df.loc[_sel(df, *stim_w, detected_only=True), KIN].dropna()
    if cov_pre < need or cov_stim < need or pre_det.empty or stim_det.empty:
        reason = ("pre-window coverage" if cov_pre < need or pre_det.empty
                  else "stimulus-window coverage")
        return {**base, "excluded": True, "exclusion_reason": reason,
                "response_flag": "excluded"}

    baseline = pre_det.median()
    peak = np.percentile(stim_det, cfg["peak_percentile"])
    amp = baseline - peak
    ratio = amp / baseline if baseline > 0 else np.nan
    thr = response_threshold(cfg)
    stim_df = df.loc[_sel(df, *stim_w), ["time_s", KIN]].dropna()
    t, x = stim_df["time_s"].values, stim_df[KIN].values
    t50 = t90 = velocity = np.nan
    if ratio >= thr and len(t):
        t10 = _first_crossing(t, x, baseline - 0.1 * amp) - onset
        t50 = _first_crossing(t, x, baseline - 0.5 * amp) - onset
        t90 = _first_crossing(t, x, baseline - 0.9 * amp) - onset
        if t90 > t10:
            velocity = (0.8 * amp / baseline * 100) / (t90 - t10)
    auc = (_trapezoid(baseline - x, t) / (baseline * (offset - onset))
           if len(t) >= 2 and baseline > 0 else np.nan)

    rec_pct = rec_ratio = rec_slope = pipr_e = pipr_s = np.nan
    post_df = df.loc[_sel(df, *post_w), ["time_s", KIN]].dropna()
    if cov_post >= need and not post_df.empty and baseline > 0:
        from scipy.stats import linregress
        post_mean = post_df[KIN].mean()
        rec_pct = post_mean / baseline * 100
        if ratio >= thr:
            rec_ratio = (post_mean - peak) / amp
        if len(post_df) >= 2:
            rec_slope = linregress(post_df["time_s"],
                                   post_df[KIN]).slope / baseline * 100
        e = post_df.loc[post_df["time_s"] < post_w[0] + cfg["pipr_early_s"],
                        KIN]
        s = post_df.loc[post_df["time_s"]
                        >= post_w[1] - cfg["pipr_sustained_s"], KIN]
        pipr_e = e.mean() / baseline * 100 if not e.empty else np.nan
        pipr_s = s.mean() / baseline * 100 if not s.empty else np.nan
    tail = df.loc[_sel(df, onset - cfg["prelight_tail_s"], onset,
                       detected_only=True), KIN].dropna()
    prelight = tail.mean() / baseline * 100 if len(tail) and baseline > 0 else np.nan
    whole = np.nan
    if cov_post >= need and baseline > 0:
        both = df.loc[_sel(df, onset, post_w[1], detected_only=True), KIN].dropna()
        whole = both.mean() / baseline * 100 if len(both) else np.nan
    score = df.loc[_sel(df, *stim_w), "pupil.score"].mean()
    seg = segmentation_flag(df, onset, t50, cfg)
    flag = ("negative" if ratio < 0 else "ok" if ratio >= thr else
            "below_threshold")
    return {
        **base, "excluded": False, "exclusion_reason": "",
        "response_flag": flag, "segmentation_flag": seg,
        "constriction_ratio": _r(ratio),
        "t50_s": _r(t50, 2),
        "t90_s": _r(t90, 2),
        "constriction_velocity": _r(velocity),
        "AUC_stim": _r(auc),
        "recovery_pct": _r(rec_pct, 2),
        "recovery_ratio": _r(rec_ratio),
        "recovery_slope": _r(rec_slope),
        "PIPR_early": _r(pipr_e, 2),
        "PIPR_sustained": _r(pipr_s, 2),
        "prelight_change_pct": _r(prelight, 2),
        "stimulus_mean_pct": _r(whole, 2),
        "mean_pupil_score": _r(score),
    }


def segmentation_flag(df: pd.DataFrame, onset: float, t50: float,
                      cfg: dict) -> str:
    """"abrupt_drop", "fast_t50" or "" (see the module docstring)."""
    win = df.loc[_sel(df, onset - 1.0, onset + 3.0, detected_only=True), DIAM]
    rel = (win / win.shift(1)).dropna()
    if len(rel) and (rel < 1 - cfg["abrupt_drop"]).any():
        return "abrupt_drop"
    if np.isfinite(t50) and t50 < cfg["fast_t50_s"]:
        return "fast_t50"
    return ""


def excluded_trial(trial_id: int, onset: float, offset: float,
                   reason: str) -> dict:
    """The row of a trial the protocol excludes: kept, nothing computed."""
    return {"trial": trial_id, "stim_onset_s": round(onset, 2),
            "stim_offset_s": round(offset, 2), "cov_pre_pct": np.nan,
            "cov_stim_pct": np.nan, "cov_post_pct": np.nan,
            "excluded": True, "exclusion_reason": f"protocol: {reason}",
            "response_flag": "excluded"}


def recording_metrics(df: pd.DataFrame, first_onset: float,
                      settings: dict = None) -> dict:
    """Dark adaptation and hippus of one recording."""
    from scipy.stats import linregress
    cfg = {**DEFAULTS, **(settings or {})}
    KIN = signal_column(cfg)
    out = {"adapt_slope": np.nan, "adapt_r2": np.nan,
           "adapt_start_area": np.nan, "adapt_end_area": np.nan,
           "dark_slope_pct_per_min": np.nan, "dark_change_pct": np.nan,
           "hippus_amplitude_pct": np.nan}
    seg = df.loc[_sel(df, 0, first_onset, detected_only=True),
                 ["time_s", KIN]].dropna()
    if len(seg) >= 20:
        fit = linregress(seg["time_s"], seg[KIN])
        out.update({"adapt_slope": round(fit.slope, 4),
                    "adapt_r2": round(fit.rvalue ** 2, 4),
                    "adapt_start_area": round(seg[KIN].iloc[:10].mean(), 2),
                    "adapt_end_area": round(seg[KIN].iloc[-10:].mean(), 2)})
        end_base = df.loc[_sel(df, first_onset - cfg["pre_s"], first_onset,
                               detected_only=True), KIN].dropna().median()
        if end_base > 0:
            out["dark_slope_pct_per_min"] = _r(fit.slope * 60 / end_base
                                               * 100)
            span = seg["time_s"].iloc[-1] - seg["time_s"].iloc[0]
            out["dark_change_pct"] = _r(fit.slope * span / end_base * 100)
    win = _sel(df, first_onset - 60, first_onset)
    diam = df[DIAM]
    if cfg["hippus_norm_smooth_s"]:
        # The reference implementation normalised by the major axis after
        # its 30 s display smoothing; kept only to reproduce it.
        from pupil_preprocessing import smooth_signal
        fps = 1.0 / float(np.median(np.diff(df["time_s"].to_numpy(float))))
        diam = pd.Series(smooth_signal(diam.values, fps,
                                       cfg["hippus_norm_smooth_s"]),
                         index=df.index)
    mean_diam = diam[win].dropna().mean()
    mean_sd = df.loc[win, HIPPUS].dropna().mean()
    if mean_diam > 0 and not np.isnan(mean_sd):
        out["hippus_amplitude_pct"] = round(mean_sd / mean_diam * 100, 4)
    return out


# ── Outliers ─────────────────────────────────────────────────────────────────
def _outlier_mask(s: pd.Series, rule: str, k: float, z: float):
    med = s.median()
    if rule == "iqr":
        q1, q3 = s.quantile(0.25), s.quantile(0.75)
        iqr = q3 - q1
        if not iqr > 0:
            return pd.Series(False, index=s.index), \
                pd.Series(np.nan, index=s.index), med
        lo, hi = q1 - k * iqr, q3 + k * iqr
        return (s < lo) | (s > hi), np.maximum(lo - s, s - hi) / iqr, med
    mad = (s - med).abs().median()
    if not mad > 0:
        return pd.Series(False, index=s.index), \
            pd.Series(np.nan, index=s.index), med
    score = 0.6745 * (s - med).abs() / mad
    return score > z, score, med


def _cell_key(df: pd.DataFrame) -> pd.Series:
    def part(col):
        return df[col].astype(object).where(df[col].notna(), "").astype(str)
    return part("light") + "|" + part("treatment")


LOG_COLUMNS = ["video", "mouse_id", "light", "treatment", "trial", "metric",
               "value", "cell_median", "method", "score", "cell_n",
               "action"]


def remove_outliers(per_trial: pd.DataFrame, per_video: pd.DataFrame,
                    settings: dict = None) -> tuple:
    """(per_trial, per_video, log): copies with outlying values set to NaN,
    and one log row per removed value."""
    cfg = {**DEFAULTS, **(settings or {})}
    rule, k, z = cfg["outlier_rule"], cfg["iqr_k"], cfg["modified_z"]
    min_cell = int(cfg["outlier_min_cell"])
    pt, pv = per_trial.copy(), per_video.copy()
    log = []

    def screen(df, metrics, key, has_trial):
        if rule == "none" or df.empty:
            return
        ok = ~df.get("excluded", pd.Series(False, index=df.index)) \
            .fillna(False).astype(bool)
        for cell, idx in df[ok].groupby(key[ok]).groups.items():
            parts = cell.split("|")
            for col in metrics:
                if col not in df.columns:
                    continue
                s = pd.to_numeric(df.loc[idx, col], errors="coerce").dropna()
                if len(s) < min_cell:
                    continue
                flag, score, med = _outlier_mask(s, rule, k, z)
                n_flag = int(flag.sum())
                gated = n_flag and (
                    n_flag / len(s) > cfg["outlier_pct_skip"] / 100.0
                    or (len(s) <= cfg["outlier_max_n_cell_ceiling"]
                        and n_flag > cfg["outlier_max_n"]))
                for i in s.index[flag]:
                    log.append({
                        "video": df.at[i, "video"],
                        "mouse_id": df.at[i, "mouse_id"],
                        "light": parts[0], "treatment": parts[1] or None,
                        "trial": int(parts[2]) if has_trial else np.nan,
                        "metric": col, "value": s[i],
                        "cell_median": round(float(med), 4), "method": rule,
                        "score": round(float(score[i]), 2),
                        "cell_n": len(s),
                        "action": ("kept (too many flagged in the cell)"
                                   if gated else
                                   "removed (NaN, not imputed)")})
                    if not gated:
                        df.at[i, col] = np.nan

    if len(pt):
        screen(pt, TRIAL_METRICS, _cell_key(pt) + "|" + pt["trial"]
               .astype(str), True)
    if len(pv):
        screen(pv, ["hippus_amplitude_pct"], _cell_key(pv), False)
    return pt, pv, pd.DataFrame(log, columns=LOG_COLUMNS)


# ── Per animal ───────────────────────────────────────────────────────────────
def per_animal_table(per_trial: pd.DataFrame, per_video: pd.DataFrame,
                     conditions: list, settings: dict = None) -> tuple:
    """(wide, flags): one row per animal with {condition}_{metric} columns,
    and one flag row per animal × condition × metric cell.

    A trial metric's cell is the mean over the animal's valid trials in that
    condition, left empty (summary_flag "insufficient_trials") when fewer than
    min_valid_trials trials carry a value. Every trial is also kept on its
    own, as {condition}_trial{k}_{metric} (empty for an excluded trial or a
    removed outlier), so a statistical model can take Trial as a factor.
    Recording metrics are the mean over the animal's recordings in that
    condition (normally one)."""
    cfg = {**DEFAULTS, **(settings or {})}
    need = int(cfg["min_valid_trials"])
    mice = sorted(set(per_trial["mouse_id"]) | set(per_video["mouse_id"]),
                  key=str)
    rows, flags = [], []
    valid = per_trial[~per_trial["excluded"].astype(bool)]
    trial_numbers = sorted({int(t) for t in per_trial["trial"].dropna()}) \
        if "trial" in per_trial else []
    for mouse in mice:
        row = {"Mouse_ID": mouse}
        for cond in conditions:
            sub = valid[(valid["mouse_id"] == mouse)
                        & (valid["condition"] == cond)]
            n_rec = int(((per_trial["mouse_id"] == mouse)
                         & (per_trial["condition"] == cond)).sum())
            row[f"{cond}_n_valid_trials"] = len(sub) if n_rec else np.nan
            for metric in TRIAL_METRICS:
                vals = sub[metric].dropna() if metric in sub else pd.Series()
                if n_rec == 0:
                    flag, value = "no_recording", np.nan
                elif len(vals) < need:
                    flag, value = "insufficient_trials", np.nan
                else:
                    flag, value = "ok", float(vals.mean())
                row[f"{cond}_{metric}"] = value
                flags.append({"mouse_id": mouse, "condition": cond,
                              "metric": metric, "n_trials": int(len(vals)),
                              "summary_flag": flag})
                for k in trial_numbers:
                    one = sub[sub["trial"] == k][metric].dropna() \
                        if metric in sub else pd.Series(dtype=float)
                    row[f"{cond}_trial{k}_{metric}"] = (float(one.iloc[0])
                                                       if len(one) else np.nan)
            vsub = per_video[(per_video["mouse_id"] == mouse)
                             & (per_video["condition"] == cond)]
            for metric in VIDEO_METRICS:
                vals = vsub[metric].dropna() if metric in vsub else pd.Series()
                row[f"{cond}_{metric}"] = (float(vals.mean()) if len(vals)
                                           else np.nan)
        rows.append(row)
    return pd.DataFrame(rows), pd.DataFrame(flags)

