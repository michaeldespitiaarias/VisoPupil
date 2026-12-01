"""
Per-recording cleaning of a MEYE pupil trace.

Input is one raw MEYE CSV from an inference-station folder (one row per
video frame, geometry in MEYE's 128×128 space), the recording's frame rate
from the station's manifest and its first stimulus onset. Output is the same
frames with a gap-free pupil signal and a flag on every frame that was not
genuinely detected.

Stages, in order:

  ellipse  Ellipse area π/4 · major · minor.
  A        Confidence: frames with eye.score < 0.80 or pupil.score < 0.50.
  B        Corrections: blink.score > 0.60; pixel area below 10 % of the
           recording's baseline median; pixel area outside ×4 / ÷4 of an
           11-frame rolling median; centroid more than 8 px (per axis) from
           its 11-frame rolling median.
  B2       Temporal Hampel filter on the major axis and the ellipse area:
           |x − median| > 3.5 · MAD / 0.6745 over 2 s, the MAD floored at
           1 % of the median.
  C        Linear interpolation over the frames removed by A, B and B2: gaps
           of up to 30 frames, then any gap, then the ends are carried.
           Angles are interpolated as (cos 2a, sin 2a).
  D0       Optional, off by default: values above 1.3 × the 99th percentile
           of the dark phase (up to the first onset) become gaps and are
           interpolated again.
  hippus   Rolling SD (10 s) of the major axis band-passed to 0.05–1 Hz.
           MEYE's own frame-to-frame jitter adds to it.
  kin      The kinetic signal, a Savitzky-Golay filter (order 3, 1 s) of the
           ellipse area. Every response metric reads this signal.

Stages A, B and B2 are the coverage filters the inference station uses to
choose between a video's original and CLAHE versions, and they must stay
identical to its own (FILTER_VERSION). VisoPupil applies them after sorting
the ellipse axes (sort_axes), so its Hampel stage reads the larger axis. In the current version the Stage B
area baseline is the minute before the detected first onset
(baseline_rule "onset"); the reference implementation used the fixed
frames 240–300 s ("fixed").

pupil.interpolated is 1 on every frame removed by A, B or B2, and by D0 when
it runs, so coverage (the share of frames genuinely detected) is never
overestimated.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

FILTER_VERSION = "coverage-2026-10-02"

DEFAULTS = {
    "eye_score_min": 0.80,
    "pupil_score_min": 0.50,
    "blink_score_max": 0.60,
    "area_floor_frac": 0.10,
    "area_jump_thr": 0.25,
    "centroid_jump_px": 8.0,
    "hampel_window_s": 2.0,
    "hampel_k": 3.5,
    "interp_short_frames": 30,
    "baseline_rule": "onset",
    "baseline_window_s": 60.0,
    "d0_enabled": False,
    "d0_factor": 1.3,
    "d0_dark_end_s": None,
    "d0_flags": True,
    "kinetic_window_s": 1.0,
    "hippus_window_s": 10.0,
    "hippus_band_hz": (0.05, 1.0),
    # The station writes the two ellipse axes as cv2.fitEllipse returns them,
    # unsorted, so "pupil.major_px" is the smaller axis in most frames. Sorted
    # before the coverage filters, so the Hampel stage removes spikes of the
    # larger axis, the diameter VisoPupil measures (the station applies it to
    # its "major_px" column, the smaller axis): coverage can differ slightly
    # from the station's, which is kept beside it (coverage_station_pct).
    "sort_axes": True,
}

REQUIRED = ("frame", "pupil.x", "pupil.y", "pupil.score", "pupil.major_px",
            "pupil.minor_px", "eye.score", "blink.score")

AREA = "pupil.area_ellipse_px2"
KIN = "pupil.area_ellipse_px2_kin"
KIN_DIAM = "pupil.major_kin"     # the major axis through the same kinetic filter
DIAM = "pupil.major_px"
FLAG = "pupil.interpolated"
HIPPUS = "pupil.hippus_sd"
PIXEL_AREA = "pupil.area_px2"
ANGLE = "pupil.angle_deg"

GEOM_COLS = ["pupil.x", "pupil.y", PIXEL_AREA, "pupil.major_px",
             "pupil.minor_px", AREA]
HAMPEL_COLS = ["pupil.major_px", AREA]


def _norm_name(col: str) -> str:
    return str(col).strip().lower().replace("_", ".").replace("-", ".") \
        .replace(" ", ".")


# MEYE column names as other exports spell them, mapped onto one spelling.
_ALIASES = {"pupil.major.px": "pupil.major_px", "pupil.minor.px":
            "pupil.minor_px", "pupil.angle.deg": "pupil.angle_deg",
            "pupil.area.px2": "pupil.area_px2", "time.s": "time_s"}


def read_meye_csv(path: str) -> pd.DataFrame:
    """Read a MEYE CSV and return it with the canonical column names.
    Raises ValueError naming the columns that are missing."""
    df = pd.read_csv(path)
    rename = {}
    for c in df.columns:
        n = _norm_name(c)
        rename[c] = _ALIASES.get(n, n)
    df = df.rename(columns=rename)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("missing MEYE columns: " + ", ".join(missing))
    for col in (PIXEL_AREA, ANGLE):
        if col not in df.columns:
            df[col] = np.nan
    return df.sort_values("frame").reset_index(drop=True)


def frame_count(path: str) -> int:
    """Number of data rows, counted without parsing the table."""
    import gzip
    opener = gzip.open if path.lower().endswith(".gz") else open
    try:
        with opener(path, "rt", encoding="utf-8", errors="replace") as fh:
            lines = sum(1 for line in fh if line.strip())
        return max(0, lines - 1)
    except OSError:
        return 0


def smooth_signal(values, fps: float, window_s: float) -> np.ndarray:
    """Savitzky-Golay filter (order 3) over *window_s*; gaps are bridged
    linearly for the filter and restored afterwards."""
    from scipy.interpolate import interp1d
    from scipy.signal import savgol_filter
    window = max(int(fps * window_s), 5)
    window = window if window % 2 == 1 else window + 1
    poly = min(3, window - 1)
    v = np.array(values, dtype=float)
    nans = np.isnan(v)
    if nans.all():
        return v
    idx = np.where(~nans)[0]
    if len(idx) < window:
        return v
    fill = interp1d(idx, v[idx], kind="linear", bounds_error=False,
                    fill_value="extrapolate")
    out = savgol_filter(fill(np.arange(len(v))), window, poly)
    out[nans] = np.nan
    return out


def _angle_components(angle_deg):
    rad2 = np.deg2rad(np.asarray(angle_deg, dtype=float)) * 2
    return np.cos(rad2), np.sin(rad2)


def _angle_from(c, s):
    return (np.rad2deg(np.arctan2(s, c)) / 2) % 180


def _interp(s: pd.Series, short: int) -> pd.Series:
    return (s.interpolate(method="linear", limit=short,
                          limit_direction="both")
             .interpolate(method="linear", limit=None,
                          limit_direction="both")
             .ffill().bfill())


def baseline_frames(fps: float, first_onset: float, cfg: dict) -> tuple:
    """(first, last) frame labels of Stage B's area baseline, both
    included: frames 240–300 s under the "fixed" rule, else the minute
    before the first onset."""
    if cfg["baseline_rule"] == "fixed":
        return int(fps * 240), int(fps * 300)
    return (int(fps * (first_onset - cfg["baseline_window_s"])),
            int(fps * first_onset))


def _correction_mask(df: pd.DataFrame, fps: float, first_onset: float,
                     cfg: dict) -> pd.Series:
    """Stage B: frames where MEYE likely took a reflection or a blink for
    the pupil (True = discard)."""
    mask = pd.Series(False, index=df.index)
    valid = df[PIXEL_AREA].notna()
    if cfg["blink_score_max"] < 1.0:
        mask |= valid & (df["blink.score"] > cfg["blink_score_max"])
    if cfg["area_floor_frac"] > 0:
        lo, hi = baseline_frames(fps, first_onset, cfg)
        base = df.loc[lo:hi, PIXEL_AREA].dropna().median()
        if base > 0:
            mask |= valid & (df[PIXEL_AREA] < base * cfg["area_floor_frac"])
    thr = cfg["area_jump_thr"]
    if thr > 0:
        roll = df[PIXEL_AREA].rolling(11, center=True, min_periods=3).median()
        ratio = df[PIXEL_AREA] / roll.clip(lower=1)
        mask |= valid & (ratio < thr)
        mask |= valid & (ratio > 1.0 / thr)
    if cfg["centroid_jump_px"] > 0:
        for col in ("pupil.x", "pupil.y"):
            roll = df[col].rolling(11, center=True, min_periods=3).median()
            mask |= df[col].notna() & ((df[col] - roll).abs()
                                       > cfg["centroid_jump_px"])
    return mask


def _hampel_mask(df: pd.DataFrame, fps: float, cfg: dict) -> pd.Series:
    """Stage B2: temporal Hampel filter (True = discard)."""
    mask = pd.Series(False, index=df.index)
    window_s, k = cfg["hampel_window_s"], cfg["hampel_k"]
    if window_s <= 0 or k <= 0:
        return mask
    window = max(int(round(fps * window_s)) | 1, 5)
    for col in HAMPEL_COLS:
        s = df[col]
        med = s.rolling(window, center=True, min_periods=5).median()
        mad = (s - med).abs().rolling(window, center=True,
                                      min_periods=5).median()
        mad = np.maximum(mad, 0.01 * med.abs())
        with np.errstate(divide="ignore", invalid="ignore"):
            z = 0.6745 * (s - med).abs() / mad
        mask |= s.notna() & (z > k)
    return mask


def hippus_band_amplitude(values, fps: float, window_s: float,
                          band=(0.05, 1.0)) -> np.ndarray:
    """Rolling SD of *values* after a zero-phase band-pass; NaN where the
    filter cannot run."""
    from scipy.signal import butter, filtfilt
    values = np.asarray(values, dtype=float)
    n = len(values)
    nyq = fps / 2.0
    low, high = band[0] / nyq, min(band[1] / nyq, 0.99)
    if n < 30 or low <= 0 or high <= low:
        return np.full(n, np.nan)
    try:
        b, a = butter(2, [low, high], btype="bandpass")
        if n <= 3 * (max(len(a), len(b)) - 1):
            return np.full(n, np.nan)
        filtered = filtfilt(b, a, values)
    except Exception:                                   # noqa: BLE001
        return np.full(n, np.nan)
    window = max(int(round(fps * window_s)), 3)
    return pd.Series(filtered).rolling(window, center=True,
                                       min_periods=3).std().values


def sort_axes(df: pd.DataFrame) -> int:
    """Put the larger ellipse axis in "pupil.major_px" (in place) and turn
    the angle by 90 degrees where the two were swapped, so the angle still
    gives the direction of the major axis. Returns the frames changed."""
    a, b = df["pupil.major_px"], df["pupil.minor_px"]
    swap = (b > a).values
    if swap.any():
        df.loc[swap, ["pupil.major_px", "pupil.minor_px"]] = \
            df.loc[swap, ["pupil.minor_px", "pupil.major_px"]].values
        if ANGLE in df:
            df.loc[swap, ANGLE] = (df.loc[swap, ANGLE] + 90.0) % 180.0
    return int(swap.sum())


def versions_agreement(a: pd.DataFrame, b: pd.DataFrame, settings: dict = None,
                       tol: float = 0.05) -> float:
    """Share (%) of the frames detected in both MEYE versions of a video
    (original and contrast-enhanced) whose major axes agree within *tol*.
    Two segmentations of the same frames that disagree on most of them mean
    the pupil cannot be measured reliably in that video."""
    cfg = {**DEFAULTS, **(settings or {})}
    m = a.merge(b, on="frame", suffixes=("_a", "_b"))   # the same frames, by number
    if m.empty:
        return np.nan
    a = m[[c for c in m if c.endswith("_a")]].rename(columns=lambda c: c[:-2])
    b = m[[c for c in m if c.endswith("_b")]].rename(columns=lambda c: c[:-2])
    def major(df):
        return np.fmax(df["pupil.major_px"], df["pupil.minor_px"])
    ok = ((a["pupil.score"] >= cfg["pupil_score_min"]) & (b["pupil.score"] >= cfg["pupil_score_min"])
          & (a["eye.score"] >= cfg["eye_score_min"]) & (b["eye.score"] >= cfg["eye_score_min"]))
    ma, mb = major(a)[ok], major(b)[ok]
    if not len(ma):
        return np.nan
    return round(float((np.abs(ma / mb - 1) <= tol).mean() * 100), 2)


def coverage_filters(raw: pd.DataFrame, fps: float, first_onset: float,
                     settings: dict = None) -> tuple:
    """Stages A, B and B2 on a copy of *raw*. Returns (df with the removed
    geometry set to NaN and the ellipse area added, confidence mask,
    correction mask, coverage %)."""
    cfg = {**DEFAULTS, **(settings or {})}
    df = raw.copy()
    df["time_s"] = df["frame"] / fps
    df[AREA] = np.pi / 4 * df["pupil.major_px"] * df["pupil.minor_px"]
    mask_conf = ((df["eye.score"] < cfg["eye_score_min"])
                 | (df["pupil.score"] < cfg["pupil_score_min"]))
    n_filtered = int(mask_conf.sum())
    for col in GEOM_COLS + [ANGLE]:
        df.loc[mask_conf, col] = np.nan
    mask_corr = _correction_mask(df, fps, first_onset, cfg)
    for col in GEOM_COLS + [ANGLE]:
        df.loc[mask_corr, col] = np.nan
    mask_hampel = _hampel_mask(df, fps, cfg) & ~mask_conf & ~mask_corr
    for col in GEOM_COLS + [ANGLE]:
        df.loc[mask_hampel, col] = np.nan
    mask_corr = mask_corr | mask_hampel
    n_corrected = int((mask_corr & ~mask_conf).sum())
    n = len(df)
    cov = round((n - n_filtered - n_corrected) / n * 100, 2) if n else 0.0
    return df, mask_conf, mask_corr, cov


def preprocess_recording(raw: pd.DataFrame, fps: float, first_onset: float,
                         settings: dict = None) -> tuple:
    """Clean one recording. *fps* is the manifest's frame rate and
    *first_onset* the first stimulus onset in the recording's real time.
    Returns (frames, qc)."""
    cfg = {**DEFAULTS, **(settings or {})}
    swapped = 0
    if cfg["sort_axes"]:
        raw = raw.copy(); swapped = sort_axes(raw)
    df, mask_conf, mask_corr, cov = coverage_filters(raw, fps, first_onset,
                                                     cfg)
    n_filtered = int(mask_conf.sum())
    n_corrected = int((mask_corr & ~mask_conf).sum())
    df[FLAG] = (mask_conf | mask_corr).astype(int)

    short = int(cfg["interp_short_frames"])
    for col in GEOM_COLS:
        df[col] = _interp(df[col], short)
    c, s = _angle_components(df[ANGLE])
    df[ANGLE] = _angle_from(_interp(pd.Series(c), short).values,
                            _interp(pd.Series(s), short).values)

    if cfg["d0_enabled"]:
        dark_end = cfg["d0_dark_end_s"]
        dark_frames = int(fps * (first_onset if dark_end is None
                                 else dark_end))
        for col in (PIXEL_AREA, "pupil.major_px", AREA):
            p99 = df.loc[:dark_frames, col].dropna().quantile(0.99)
            if p99 > 0:
                too_large = df[col] > p99 * cfg["d0_factor"]
                if too_large.any():
                    df.loc[too_large, col] = np.nan
                    df[col] = _interp(df[col], short)
                    if cfg["d0_flags"]:
                        df.loc[too_large, FLAG] = 1

    df[HIPPUS] = hippus_band_amplitude(df["pupil.major_px"].values, fps,
                                       cfg["hippus_window_s"],
                                       cfg["hippus_band_hz"])
    df[KIN] = (smooth_signal(df[AREA].values, fps, cfg["kinetic_window_s"])
               if cfg["kinetic_window_s"] > 0 else df[AREA].values)
    df[KIN_DIAM] = (smooth_signal(df[DIAM].values, fps, cfg["kinetic_window_s"])
                    if cfg["kinetic_window_s"] > 0 else df[DIAM].values)

    n = len(df)
    qc = {
        "n_frames": int(n), "fps": float(fps),
        "n_filtered": n_filtered, "n_corrected": n_corrected,
        "coverage_filters_pct": cov,
        "axes_swapped_pct": round(100 * swapped / n, 2) if n else 0.0,
        "coverage_pct": round(float((df[FLAG] == 0).mean() * 100), 2)
        if n else 0.0,
        "mean_eye_score": float(df["eye.score"].mean()) if n else np.nan,
        "mean_pupil_score": float(df["pupil.score"].mean()) if n else np.nan,
        "mean_blink_score": float(df["blink.score"].mean()) if n else np.nan,
    }
    return df, qc
