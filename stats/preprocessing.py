import os
import re
import json
import numpy as np
import pandas as pd
from scipy import stats

# ── Project root (5 levels up from this file) ─────────────────────────────────
_ROOT       = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_OUTPUT_DIR = os.path.join(_ROOT, "output")

# ── Default config ────────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "iqr_multiplier":      1.5,
    "alpha":               0.05,
    # Missing values — categorical always uses the mode; numeric picks
    # among:
    #   "interpolate": within-sample linear interpolation across
    #       ordered series (e.g. an intensity ramp). Preserves each
    #       sample's response curve; falls back to the group median
    #       at series boundaries or when a series has < 2 valid pts.
    #   "median"     : legacy — NaN replaced with the group median.
    #   "mean"       : NaN replaced with the group mean.
    #   "knn"        : k-NN imputation (k=5) across measure columns.
    #   "drop_rows"  : any row with a NaN in a measure col is dropped.
    #   "drop_cols"  : any column with > mv_drop_pct of NaN is dropped.
    #   "none"       : nothing is filled in; every test uses the values
    #       that exist (the default: the mixed models handle a missing
    #       value without inventing one).
    "missing_numeric":       "none",
    "missing_categorical":   "mode",
    # mv_drop_pct is a per-COLUMN gate, applied regardless of method:
    #   · method == "drop_cols" → the column is dropped entirely above
    #     this threshold (unchanged, explicit opt-in behaviour).
    #   · any other method (median/mean/interpolate/knn) → imputation
    #     is SKIPPED for that column above this threshold; the NaNs
    #     are left as-is rather than fabricating most of a column from
    #     a handful of real values. Downstream tests already handle
    #     NaN honestly (drop per comparison, report the real n), so
    #     this is a "don't impute blindly" gate, not a "silently lose
    #     the variable" gate — nothing is dropped from the dataset.
    #   30 % (small-n basic research is the primary use case, and this
    #   project's groups typically run 3-15 animals) sits in the
    #   commonly-cited caution zone for SIMPLE
    #   single imputation specifically (median/mean/interpolate, which
    #   is all this GUI offers — no multiple imputation with uncertainty
    #   propagation). Past this point, too much of a small column would
    #   be invented rather than observed; <5-10 % is broadly considered
    #   trivial for any imputation method (Schafer 1999; Bennett 2001).
    "mv_drop_pct":           30,
    # Outlier detection method:
    #   "iqr"           : Tukey rule, threshold = iqr_multiplier × IQR.
    #   "zscore"        : |z| > zscore_threshold.
    #   "modified_z"    : Modified Z with MAD > modified_z_threshold.
    #   "isolation"     : sklearn IsolationForest (falls back to IQR
    #                     when sklearn is not installed).
    #   "none"          : skip outlier detection.
    "outlier_detect":        "iqr",
    "outlier_scope":         "group",   # "group" or "global"
    "zscore_threshold":      3.0,       # standard cutoff, user-configurable
    "modified_z_threshold":  3.5,       # Iglewicz & Hoaglin's own recommended
                                         # cutoff — not exposed as configurable
                                         # since there's no principled reason
                                         # to move it.
    # Outlier handling — what to do with detected outliers:
    #   "remove"    : delete the value (the cell becomes empty and is
    #                 never filled back in, since missing values are
    #                 handled before outliers); the rest of the row stays.
    #   "median" / "interpolate": replace, same semantics as
    #                 missing_numeric.
    #   "winsorize" : cap at the detection threshold.
    #   "drop_row"  : remove the offending row.
    #   "flag"      : leave the value untouched, add a diagnostic col.
    # "remove" is the default: an outlier is excluded rather than
    # replaced by an invented value, which would shrink the variance.
    # "interpolate" and "winsorize" can occasionally return NaN when the
    # outlier sits at a boundary with no valid neighbour.
    "outlier_replacement":   "remove",
    # Safety gate on REPLACEMENT (detection still runs and is still
    # reported): if more than this share of a group's values for a
    # column are flagged, that is evidence the detector is being
    # applied to a genuinely skewed/multimodal distribution rather
    # than routine contamination — replacing that many points would
    # erase the group's real variance rather than clean it. Under
    # IQR × 1.5 / |z| > 3 and normality the expected flag rate is
    # ~1-2 %; 15 % is still well above
    # that. On its own, a percentage already scales sensibly across
    # group sizes: at n=5 a single flagged point is 20 % — above 15 %,
    # so replacement is blocked outright; at n=15 up to 2 points (13 %)
    # clear the gate; at n=1000 up to ~150 (a routine cleaning rate at
    # that scale, not "inventing" the dataset). outlier_replace_max_n
    # below exists only to patch the narrow boundary case a pure
    # percentage can still let slip at small n (e.g. exactly 3/20 =
    # 15 %, not strictly over the gate) — it must stay switched off
    # once a group is no longer small, or it becomes the dataset's
    # limiting factor instead of the percentage (a 2-point cap on a
    # 1000-subject group would be absurd). See
    # outlier_replace_max_n_group_ceiling. Columns over whichever gate
    # applies keep their outlier flags (same as strategy "flag")
    # instead of being replaced.
    "outlier_pct_skip":      15,
    # Absolute cap, independent of group size, but ONLY evaluated for
    # groups at or under outlier_replace_max_n_group_ceiling — never
    # replace more than this many points in a single (group, column)
    # while the group is that small, even when the percentage gate
    # above would allow it.
    "outlier_replace_max_n": 2,
    # Group-size ceiling above which outlier_replace_max_n stops
    # applying entirely and only outlier_pct_skip governs. 20 covers
    # this project's documented typical group size (3-15 animals) with
    # a little headroom, without ever engaging on a large sample.
    "outlier_replace_max_n_group_ceiling": 20,
    # Distribution checks (informative; per-group p-values written to
    # the descriptive report).
    #   "auto" picks Shapiro (n < 50) or D'Agostino (n ≥ 50) per group.
    "normality":             "auto",       # auto | shapiro | dagostino | anderson | none
    "homoscedasticity":      "levene",     # levene | bartlett | brown_forsythe | none
    # Transformations applied after imputation. Shape-stabilizing methods
    # (log/sqrt/boxcox/yeojohnson) run BEFORE outlier removal, so the
    # outlier detector sees the transformed scale instead of confusing a
    # skewed raw distribution's long tail for genuine outliers. Scale-
    # standardizing methods (zscore/minmax) run AFTER outlier removal
    # instead — both use the column's own mean/std or min/max, and a
    # genuine outlier would otherwise distort those statistics for every
    # other value in the column before it gets a chance to be replaced.
    # See _PRE_OUTLIER_TRANSFORMS / _POST_OUTLIER_TRANSFORMS below.
    "transform":             "none",       # none | log | sqrt | boxcox | yeojohnson | zscore | minmax
    "transform_scope":       "non_normal", # non_normal | all
}

# Which `transform` methods run before vs. after outlier replacement in
# process_preprocessing() — see the DEFAULT_CONFIG["transform"] comment
# above for why the split exists.
_PRE_OUTLIER_TRANSFORMS  = {"log", "sqrt", "boxcox", "yeojohnson"}
_POST_OUTLIER_TRANSFORMS = {"zscore", "minmax"}

# ── Column classification ─────────────────────────────────────────────────────
_MEASURE_PATTERNS = (
    # Electrophysiology (ERG, VEP)
    "_erg_", "_vep_", "_op_", "_flicker_",
    "_erg_a_", "_erg_b_", "_vep_n_", "_vep_p_",
    # Optomotor (OptoDrum)
    "visual_acuity", "contrast_",
    # Behaviour (SLEAP): speed and distance
    "_cm_per_s", "_deg_per_s", "_distance_cm", "total_distance",
    # Behaviour (SLEAP): time; "bout_duration" covers
    # mean_bout_duration_{zone}_s, where the zone name separates
    # "duration" from "_s"
    "_duration_s", "_latency_s", "time_in_", "bout_duration",
    # Behaviour (SLEAP): counts
    "_revisits_count", "_bouts_count", "transitions_count",
    # Behaviour (SLEAP): spatial strategy and summary measures
    "path_efficiency", "heading_error", "quadrant_entropy", "mean_distance_to_",
    "avoidance_index", "escape", "session_duration",
    # Circadian: IS, IV, RA and their percentage scales
    "_is_pct", "_iv_continuity_pct", "_ra_pct",
    # Circadian: rhythm indices (short suffixes, underscore-guarded)
    "_is", "_iv", "_ra",
    # Circadian: activity levels and timing
    "_m10", "_l5", "_onset_zt", "_onset_clock", "_period_h", "_amplitude",
    "_total_activity",
    # Circadian: re-entrainment
    "_days_to_reentrain", "_shift_rate_h", "_reentrain_tau",
)
_ID_COLS = {
    "recording id", "recording_id",
    "sample", "sample id", "sample_id",
    "mouse id", "mouse_id",
    "animal id", "animal_id",
    "subject", "subject id", "subject_id",
    "patient id", "patient_id",
    "id",
}

# Column-name suffixes that look like measures (because of `_erg_`/`_vep_`/…
# prefixes) but are detection-quality metadata or preprocessing flags (the
# `{col}_outlier` markers written when flagged values are kept), NOT
# biological measurements.
# These should pass through as numeric metadata so they remain in the CSV for
# filtering but are not statistically tested or plotted.
_NON_MEASURE_SUFFIXES = ("_detected", "_quality_pct", "_outlier")


def drop_degenerate_measures(df: pd.DataFrame, measure_cols: list,
                                 max_nan_frac: float = 0.90) -> tuple:
    """Split *measure_cols* into (kept, dropped_reasons).

    A measurement column is DROPPED when either:
      * more than `max_nan_frac` of its rows are NaN
      * it carries zero non-null variance (all remaining values are
        identical) — every stats engine downstream would divide by
        zero on such a column, which is what triggers the
        scipy `divide by zero encountered in scalar divide` warning
        storm.

    Returns:
      kept    : list of columns that survived the check
      reasons : dict {col: reason_string} for the dropped ones, for
                logging / reporting.

    Callers can safely default to `max_nan_frac=0.90` — anything
    denser than 10 % NaN across the whole dataset is unlikely to
    produce a reliable test result and is dropped by convention.
    Set `max_nan_frac=1.0` to keep every column regardless of NaN
    density (useful for exhaustive audits).
    """
    kept = []
    reasons = {}
    n = len(df)
    if n == 0:
        return list(measure_cols), reasons
    for col in measure_cols:
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        nan_frac = float(s.isna().sum()) / n
        if nan_frac > max_nan_frac:
            reasons[col] = (f"NaN fraction {nan_frac:.0%} exceeds "
                              f"threshold {max_nan_frac:.0%}")
            continue
        non_null = s.dropna()
        if len(non_null) < 2:
            reasons[col] = (f"only {len(non_null)} non-null value(s); "
                              "cannot compute variance")
            continue
        if non_null.nunique(dropna=True) < 2:
            reasons[col] = "zero variance — every value is identical"
            continue
        kept.append(col)
    return kept, reasons


def classify_columns(df: pd.DataFrame) -> dict:
    """
    Returns a dict with keys:
        id       : list — identifier columns (Mouse ID)
        trial    : list — Trial column if present
        meta_cat : list — low-cardinality categorical metadata
        meta_num : list — numeric metadata (not a measurement)
        measure  : list — all measurement columns
    """
    id_cols      = []
    trial_cols   = []
    meta_cat     = []
    meta_num     = []
    measure_cols = []

    for col in df.columns:
        col_lower = str(col).lower().strip()
        if col_lower in _ID_COLS:
            id_cols.append(col)
            continue
        if col_lower == "trial":
            trial_cols.append(col)
            continue
        if any(pat in col_lower for pat in _MEASURE_PATTERNS):
            # Skip detection-quality metadata even when the column name
            # contains a measure pattern (e.g. *_erg_a_detected).
            if any(col_lower.endswith(sfx) for sfx in _NON_MEASURE_SUFFIXES):
                meta_num.append(col)
                continue
            measure_cols.append(col)
            continue
        # Numeric column header (e.g. "0.011", "5", "1e-3") = stimulus value → measure
        try:
            float(col_lower)
            measure_cols.append(col)
            continue
        except ValueError:
            pass
        if pd.api.types.is_numeric_dtype(df[col]):
            meta_num.append(col)
        else:
            meta_cat.append(col)

    return {
        "id":      id_cols,
        "trial":   trial_cols,
        "meta_cat": meta_cat,
        "meta_num": meta_num,
        "measure":  measure_cols,
    }


def get_available_reports(project: str) -> list:
    """
    Scans output/{project}/ for *_report.csv files across all domains.
    Returns list of dicts: {domain, report_name, path, stats_subfolder}.
    stats_subfolder is the key used for Statistical Analysis output paths;
    for Behavior (SLEAP) it encodes paradigm and report type, e.g.
    "Behavior (SLEAP)/Water Maze/metrics".  For all other domains it equals domain.
    """
    project_out = os.path.join(_OUTPUT_DIR, project)
    if not os.path.isdir(project_out):
        return []
    results = []
    for domain in sorted(os.listdir(project_out)):
        if domain in ("Statistical Analysis", "(2) Statistical analysis",
                        "(1) Wave analysis", "(3) Results visualization",
                        "Visualization (plots)", "(4) VisoTrace reports"):
            continue
        domain_path = os.path.join(project_out, domain)
        if not os.path.isdir(domain_path):
            continue
        for root, _, files in os.walk(domain_path):
            for fname in sorted(files):
                if fname.endswith("_report.csv") and not fname.startswith("_"):
                    results.append({
                        "domain":          domain,
                        "report_name":     fname,
                        "path":            os.path.join(root, fname),
                        "stats_subfolder": _compute_stats_subfolder(
                            domain, root, fname, project_out
                        ),
                    })
    return results


def _compute_stats_subfolder(domain: str, root: str, fname: str,
                              project_out: str) -> str:
    """
    Derive the Statistical Analysis output subfolder from a report's location.
    For Behavior (SLEAP): "Behavior (SLEAP)/{Paradigm}/metrics".
    For all other domains: the domain name itself.
    """
    if domain != "Behavior (SLEAP)":
        return domain
    domain_path = os.path.join(project_out, domain)
    rel         = os.path.relpath(root, domain_path).replace("\\", "/")
    parts       = rel.split("/")
    paradigm    = parts[0] if parts and parts[0] != "." else domain
    if "_metrics_report" in fname:
        rtype = "metrics"
    else:
        rtype = os.path.splitext(fname)[0]
    return f"{domain}/{paradigm}/{rtype}"


def get_projects() -> list:
    if not os.path.isdir(_OUTPUT_DIR):
        return []
    return [p for p in sorted(os.listdir(_OUTPUT_DIR))
            if os.path.isdir(os.path.join(_OUTPUT_DIR, p))]


def resolve_output_folder(project: str, stats_subfolder: str = "") -> str:
    # Statistical outputs land directly under the numbered folder.
    # VisoTrace is single-domain, so no per-domain level is inserted
    # between the project and the step.
    return os.path.join(_OUTPUT_DIR, project, "(2) Statistical analysis",
                        "preprocessing")


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        user_cfg = json.load(f)
    return {k: user_cfg.get(k, v) for k, v in DEFAULT_CONFIG.items()}


# ── Step helpers ──────────────────────────────────────────────────────────────

# ── Ordered-series detection + within-sample interpolation ──────────────────

# Match a floating-point ordinal embedded between underscores in a column
# name, e.g. "scot_white_2.30_erg_b_amp_uV" → captures "2.30".
_ORDINAL_RE = re.compile(r"(?:^|_)(?P<val>-?\d+(?:\.\d+)?)(?=_)")


def _group_ordered_series(measure_cols: list) -> dict:
    """
    Group measure columns into "ordered series" that share the same
    stratum × measurement identity but differ only in a numeric ordinal
    embedded in the column name.

    Example
    -------
    Input columns:
        scot_white_2.30_erg_b_amp_uV, scot_white_2.39_erg_b_amp_uV,
        scot_white_9_erg_b_amp_uV, phot_white_flicker_erg_flicker_count

    Output:
        {
          "scot_white_@_erg_b_amp_uV": [
              (2.30, "scot_white_2.30_erg_b_amp_uV"),
              (2.39, "scot_white_2.39_erg_b_amp_uV"),
              (9.0,  "scot_white_9_erg_b_amp_uV"),
          ]
        }

    Columns whose name has no numeric ordinal (flicker, OP counts,
    single-value measures like `visual_acuity`) are omitted — they cannot
    be interpolated and fall back to the group-median policy.
    """
    series: dict = {}
    for col in measure_cols:
        m = _ORDINAL_RE.search(col)
        if not m:
            continue
        val = float(m["val"])
        key = col[:m.start("val")] + "@" + col[m.end("val"):]
        series.setdefault(key, []).append((val, col))
    for key in series:
        series[key].sort(key=lambda t: t[0])
    # Drop series with a single point — nothing to interpolate against
    return {k: v for k, v in series.items() if len(v) >= 2}


def _interpolate_within_row(df: pd.DataFrame, series_map: dict,
                             mask: pd.DataFrame = None) -> pd.DataFrame:
    """
    Fill NaN (or *mask* True cells when provided) with within-sample linear
    interpolation across each ordered series.

    Boundary NaNs — those at the first or last ordinal position, which
    pandas' linear method won't extrapolate — remain NaN and are left for
    the group-median fallback layer to fill.

    Parameters
    ----------
    df : DataFrame
        Wide dataframe (one row per sample).
    series_map : dict
        Output of `_group_ordered_series`.
    mask : DataFrame, optional
        Same shape as `df`. When provided, cells with True are treated as
        NaN before interpolation (used by the outlier path).
    """
    df = df.copy()
    for _, ordered in series_map.items():
        # Belt-and-braces filter: silently drop any column that isn't
        # in df anymore. `series_map` may have been built from a stale
        # column list (e.g., after drop_cols) — falling through with a
        # KeyError here is the "['col1', 'col2'] not in index" error.
        ordered = [(v, c) for v, c in ordered if c in df.columns]
        if len(ordered) < 2:
            continue    # single point → nothing to interpolate against
        cols_in_order = [c for _, c in ordered]
        ordinals      = [v for v, _ in ordered]
        block         = df[cols_in_order].astype(float).copy()
        if mask is not None:
            m_block = mask.reindex(columns=cols_in_order, fill_value=False)
            block   = block.mask(m_block)
        # Interpolate row-wise using the ordinal as the x-axis so the
        # spacing between intensities is respected.
        x = pd.Index(ordinals, name="_x")
        interp = block.T.set_index(x).interpolate(method="index",
                                                    limit_area="inside").T
        interp.columns = cols_in_order
        # Only overwrite the cells that were originally NaN or masked —
        # never touch a valid observation.
        target_mask = df[cols_in_order].isna()
        if mask is not None:
            target_mask = target_mask | mask.reindex(columns=cols_in_order,
                                                      fill_value=False)
        for c in cols_in_order:
            df.loc[target_mask[c], c] = interp.loc[target_mask[c], c]
    return df


def _handle_missing(df: pd.DataFrame, cols: dict, cfg: dict,
                    group_cols: list | None = None) -> pd.DataFrame:
    """
    Impute missing values. Method controlled by cfg["missing_numeric"]:
      · interpolate → within-sample interp on ordered series, then group
                      median fallback for anything left.
      · median      → group median (falls back to global median).
      · mean        → group mean   (falls back to global mean).
      · knn         → k-NN imputation (k=5) across ALL measure columns
                      (sklearn required; falls back to group median).
      · drop_rows   → drop any row containing a NaN in a measure column.
      · drop_cols   → drop any measure column with > mv_drop_pct % NaN.
      · none        → nothing is filled in (numeric or categorical).
    Every method except drop_cols instead SKIPS imputation (leaves NaN)
    on a column above mv_drop_pct % missing, rather than dropping it.
    Categorical columns use mode (or drop) via cfg["missing_categorical"].
    """
    df = df.copy()
    grp_valid = [c for c in (group_cols or []) if c in df.columns]
    method    = cfg.get("missing_numeric", "none")
    if method == "none":
        return df
    measure   = [c for c in cols["measure"] if c in df.columns]
    meta_num  = [c for c in cols["meta_num"] if c in df.columns]

    # ── Drop-columns first (before any other pass) ──
    if method == "drop_cols":
        drop_pct = float(cfg.get("mv_drop_pct", 30))
        thresh   = drop_pct / 100.0
        keep     = [c for c in measure
                     if df[c].isna().mean() <= thresh]
        dropped  = [c for c in measure if c not in keep]
        if dropped:
            df = df.drop(columns=dropped)
        measure = keep
        # Refill the rest with group median
        method = "median"
    else:
        # Skip-imputation gate: a column whose NaN share exceeds
        # mv_drop_pct keeps its NaNs under ANY single-imputation
        # method (median/mean/interpolate/knn) rather than having more
        # than that share of its values invented. Unlike drop_cols,
        # the column and its real values are kept in the dataset —
        # only the fill is skipped, so downstream tests still see it
        # and report the honest (smaller) n.
        skip_pct  = float(cfg.get("mv_drop_pct", 30))
        skip_frac = skip_pct / 100.0
        measure   = [c for c in measure
                      if df[c].isna().mean() <= skip_frac]

    # ── Interpolate pass (only for the interpolate method) ──
    if method == "interpolate":
        series_map = _group_ordered_series(measure)
        if series_map:
            df = _interpolate_within_row(df, series_map)

    # ── KNN imputation ──
    if method == "knn":
        try:
            from sklearn.impute import KNNImputer
            imp = KNNImputer(n_neighbors=5)
            if measure:
                arr = imp.fit_transform(df[measure])
                df[measure] = arr
        except Exception:
            # Fallback to group median if sklearn is unavailable
            method = "median"

    # ── Group median / mean fill (also the fallback for interpolate) ──
    fill_stat = None
    if method in ("median", "interpolate"):
        fill_stat = "median"
    elif method == "mean":
        fill_stat = "mean"

    if fill_stat is not None:
        for col in measure + meta_num:
            if col not in df.columns or not df[col].isna().any():
                continue
            if grp_valid:
                # For MEASURE columns, only impute inside a subgroup if
                # that subgroup has at least 50 % valid observations.
                # Reason: with only 1 valid value out of 6,
                # `groupby.transform("median")` propagates that single
                # value to every NaN row → all 6 rows collapse to the
                # same number, SD = 0, and the "no error band" is a
                # cosmetic symptom of a data-fabrication problem.
                # Below the threshold, keep NaN; downstream stats and
                # plots handle NaN honestly (skip points; report gap).
                # Metadata columns keep the unconditional fill — a
                # stray covariate NaN should never drop a row.
                if col in measure:
                    grp = df.groupby(grp_valid)[col]
                    valid_frac = grp.transform(
                        lambda s: s.notna().mean())
                    grp_fill = grp.transform(fill_stat)
                    # Only fill NaN where the subgroup is well-observed.
                    mask = df[col].isna() & (valid_frac >= 0.5)
                    df.loc[mask, col] = grp_fill[mask]
                else:
                    grp_fill = df.groupby(grp_valid)[col].transform(
                        fill_stat)
                    df[col] = df[col].fillna(grp_fill)
            # Global fallback: safe for metadata (a stray NaN in a
            # covariate column should not delete the row) but never
            # applied to measure columns for the same reason above.
            if col in meta_num and df[col].isna().any():
                global_stat = (df[col].median() if fill_stat == "median"
                                else df[col].mean())
                df[col] = df[col].fillna(global_stat)

    # ── Drop rows on demand ──
    if cfg.get("missing_numeric") == "drop_rows":
        df = df.dropna(subset=measure)

    # ── Categorical ──
    for col in cols["meta_cat"]:
        if col not in df.columns or not df[col].isna().any():
            continue
        if cfg["missing_categorical"] == "mode" and not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])
        elif cfg["missing_categorical"] == "drop":
            df = df.dropna(subset=[col])
    return df


def _average_repeated(df: pd.DataFrame, cols: dict,
                        subject_col: str = None,
                        keep_cols: list = None) -> tuple:
    """
    Collapse repeated measurements to one row per subject, averaging
    the numeric columns.

    Returns ``(df, note)`` where *note* explains what happened, so the
    caller can surface it instead of leaving the user to wonder.

    *subject_col* names the unit to average over. When omitted this
    falls back to the legacy behaviour of grouping by a literal
    ``Trial`` column, which only ever worked for datasets carrying
    one. Grouping deliberately excludes any other identifier column:
    keeping a per-recording ID in the key is what made this a no-op
    before, since a unique value per row leaves nothing to collapse.

    *keep_cols* are the factors the analysis compares (Compare by,
    Within factors, Split by). They stay in the key, so a sample keeps
    one row per level of a within-subject factor and only the
    recordings repeated inside one cell are averaged.
    """
    if subject_col and subject_col in df.columns:
        key = [subject_col] + [c for c in (keep_cols or [])
                               if c in df.columns and c != subject_col]
        # Carry through the categorical metadata that is constant
        # within a subject (Genotype, Sex). Anything that varies is a
        # repeated factor and is the very thing being averaged over,
        # so it cannot be preserved.
        for c in cols["meta_cat"]:
            if c in key or c not in df.columns:
                continue
            if df.groupby(subject_col, observed=True)[c].nunique().max() <= 1:
                key.append(c)
        num_cols = [c for c in cols["measure"] + cols["meta_num"]
                      if c in df.columns and c not in key]
        if not num_cols:
            return df, "nothing to average (no numeric columns)"
        out = df.groupby(key, as_index=False, observed=True)[num_cols].mean()
        if len(out) == len(df):
            return df, (f"no averaging needed: every row of "
                          f"'{subject_col}' is already unique")
        return out, (f"averaged {len(df)} rows into {len(out)} by "
                      f"'{subject_col}'")

    if not cols["trial"]:
        return df, ("no averaging performed: no subject column was "
                      "given and the data has no 'Trial' column")
    id_cols  = [c for c in cols["id"] + cols["meta_cat"] if c in df.columns]
    num_cols = [c for c in cols["measure"] + cols["meta_num"] if c in df.columns]
    out = df.groupby(id_cols, as_index=False)[num_cols].mean()
    return out, f"averaged {len(df)} rows into {len(out)} across trials"


# Back-compat alias: the old name took (df, cols) and returned a frame.
def _average_trials(df: pd.DataFrame, cols: dict) -> pd.DataFrame:
    return _average_repeated(df, cols)[0]


def _outlier_mask(df: pd.DataFrame, cols_measure: list,
                   detect: str, iqr_multiplier: float,
                   group_cols: list, zscore_threshold: float = 3.0,
                   modified_z_threshold: float = 3.5) -> pd.DataFrame:
    """Return a boolean DataFrame — True where the value is flagged as
    an outlier under the selected *detect* method. Per-group scope
    applies when group_cols are provided AND method supports it."""
    mask = pd.DataFrame(False, index=df.index, columns=cols_measure)
    grp_valid = [c for c in group_cols if c in df.columns]

    def _flag_iqr(subseries):
        q1, q3 = subseries.quantile(0.25), subseries.quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - iqr_multiplier * iqr, q3 + iqr_multiplier * iqr
        return (subseries < lo) | (subseries > hi)

    def _flag_zscore(subseries):
        std = subseries.std()
        if not std:
            return pd.Series(False, index=subseries.index)
        return ((subseries - subseries.mean()) / std).abs() > zscore_threshold

    def _flag_mad(subseries):
        med = subseries.median()
        mad = (subseries - med).abs().median() or 1
        return (0.6745 * (subseries - med) / mad).abs() > modified_z_threshold

    if detect == "isolation":
        try:
            from sklearn.ensemble import IsolationForest
        except ImportError:
            detect = "iqr"

    if detect == "isolation":
        for col in cols_measure:
            if col not in df.columns:
                continue
            s = df[col].dropna()
            if len(s) < 10:
                continue
            try:
                iso = IsolationForest(contamination="auto",
                                        random_state=42, n_estimators=100)
                pred = iso.fit_predict(s.values.reshape(-1, 1))
                out_idx = s.index[pred == -1]
                mask.loc[out_idx, col] = True
            except Exception:
                continue
        return mask

    flagger = {"iqr": _flag_iqr, "zscore": _flag_zscore,
                "modified_z": _flag_mad}.get(detect)
    if flagger is None:
        return mask   # "none" → all False

    for col in cols_measure:
        if col not in df.columns:
            continue
        if grp_valid:
            for _, grp_idx in df.groupby(grp_valid).groups.items():
                sub = df.loc[grp_idx, col]
                m = flagger(sub)
                mask.loc[grp_idx[m.reindex(grp_idx).fillna(False)], col] = True
        else:
            m = flagger(df[col])
            mask.loc[m.fillna(False), col] = True
    return mask


def _replace_outliers_iqr(df: pd.DataFrame, cols: dict, multiplier: float,
                           group_cols: list, cfg: dict = None) -> tuple:
    """
    Detect outliers and apply the selected handling strategy.

    Detection (cfg["outlier_detect"]):
      iqr | zscore | modified_z | isolation | none

    Handling (cfg["outlier_replacement"]):
      remove | interpolate | median | winsorize | drop_row | flag
    """
    df        = df.copy()
    summary   = {}
    grp_valid = [c for c in group_cols if c in df.columns]
    cfg       = cfg or {}
    detect    = cfg.get("outlier_detect", "iqr")
    scope     = cfg.get("outlier_scope", "group")
    strategy  = cfg.get("outlier_replacement", "remove")

    measure_cols = [c for c in cols["measure"] if c in df.columns]
    scope_grp = grp_valid if scope == "group" else []
    outlier_mask = _outlier_mask(
        df, measure_cols, detect, multiplier, scope_grp,
        zscore_threshold=float(cfg.get("zscore_threshold", 3.0)),
        modified_z_threshold=float(cfg.get("modified_z_threshold", 3.5)),
    )

    for col in measure_cols:
        n_out = int(outlier_mask[col].sum())
        if n_out:
            summary[col] = {"n": n_out,
                             "pct": round(100 * n_out / len(df), 1)}

    if strategy == "flag":
        # Non-destructive: keep the values, add *_outlier boolean cols
        for col in measure_cols:
            if outlier_mask[col].any():
                df[f"{col}_outlier"] = outlier_mask[col]
        return df, summary

    # ── Replacement-skip gate ────────────────────────────────────────
    # Every strategy below actually alters or removes data. When more
    # than outlier_pct_skip % of a (group, column) is flagged, that is
    # evidence the distribution itself is skewed or multimodal rather
    # than routinely contaminated — replacing that many points would
    # erase real variance, not clean noise. Those cells are excluded
    # from whatever strategy runs below and recorded as a diagnostic
    # flag column instead, the same non-destructive marker the "flag"
    # strategy uses for everything.
    #
    # Two gates, whichever is stricter for a given group wins — but the
    # absolute-count gate only applies to small groups (see
    # outlier_replace_max_n_group_ceiling): a fixed count is a sensible
    # patch for the narrow boundary case a pure percentage can still
    # let slip in a 3-15-animal group, and an absurd one for a
    # 1000-subject group, where only the percentage should ever bind.
    skip_pct  = float(cfg.get("outlier_pct_skip", 15))
    skip_frac = skip_pct / 100.0
    max_n_raw = cfg.get("outlier_replace_max_n", 2)
    # 0 is a legitimate, maximally-strict configured value ("never
    # auto-replace outliers in a small group") and must NOT collapse
    # to "unset" the way None/"" (never configured at all) do: treating 0
    # as unset would disable the gate (max_n -> inf), the opposite of
    # what 0 asks for.
    max_n_raw = float(max_n_raw) if max_n_raw not in (None, "") else float("inf")
    max_n_ceiling = cfg.get("outlier_replace_max_n_group_ceiling", 20)
    max_n_ceiling = (float(max_n_ceiling)
                      if max_n_ceiling not in (None, "") else float("inf"))
    def _exceeds_gate(sub: pd.Series) -> bool:
        """Whether *sub* (one (group, column) slice of outlier_mask)
        exceeds either skip gate — shared by the grouped and ungrouped
        branches below so the two never drift out of sync."""
        n_group = len(sub)
        if not n_group:
            return False
        n_flagged = sub.sum()
        # Absolute cap only active while the group is at or under the
        # ceiling; above it, only skip_frac binds.
        max_n = max_n_raw if n_group <= max_n_ceiling else float("inf")
        return n_flagged / n_group > skip_frac or n_flagged > max_n

    if (skip_frac < 1.0 or max_n_raw < float("inf")) and outlier_mask.values.any():
        skipped_mask = pd.DataFrame(False, index=df.index, columns=measure_cols)
        for col in measure_cols:
            if grp_valid:
                for _, grp_idx in df.groupby(grp_valid).groups.items():
                    sub = outlier_mask.loc[grp_idx, col]
                    if _exceeds_gate(sub):
                        skipped_mask.loc[grp_idx, col] = sub
            else:
                sub = outlier_mask[col]
                if _exceeds_gate(sub):
                    skipped_mask[col] = sub
        if skipped_mask.values.any():
            outlier_mask = outlier_mask & ~skipped_mask
            # Flag columns added in one step: inserting them one at a time
            # fragments a wide table.
            flags = {f"{col}_outlier": skipped_mask[col]
                     for col in measure_cols if skipped_mask[col].any()}
            present = [c for c in flags if c in df.columns]
            for c in present:
                df[c] = flags.pop(c)
            if flags:
                df = pd.concat([df, pd.DataFrame(flags, index=df.index)],
                               axis=1)

    if strategy == "remove":
        for col in measure_cols:
            if outlier_mask[col].any():
                df.loc[outlier_mask[col], col] = np.nan
        return df, summary

    if strategy == "drop_row":
        rows_to_drop = outlier_mask.any(axis=1)
        df = df.loc[~rows_to_drop].copy()
        return df, summary

    if strategy == "winsorize":
        # Cap at the group's IQR fence (uses iqr_multiplier for the cap)
        for col in measure_cols:
            if not outlier_mask[col].any():
                continue
            if grp_valid:
                for _, grp_idx in df.groupby(grp_valid).groups.items():
                    sub = df.loc[grp_idx, col]
                    q1, q3 = sub.quantile(0.25), sub.quantile(0.75)
                    iqr = q3 - q1
                    lo, hi = q1 - multiplier * iqr, q3 + multiplier * iqr
                    df.loc[grp_idx, col] = sub.clip(lower=lo, upper=hi)
            else:
                q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
                iqr = q3 - q1
                lo, hi = q1 - multiplier * iqr, q3 + multiplier * iqr
                df[col] = df[col].clip(lower=lo, upper=hi)
        return df, summary

    series_cols = set()
    if strategy == "interpolate":
        series_map = _group_ordered_series(cols["measure"])
        if series_map:
            df = _interpolate_within_row(df, series_map, mask=outlier_mask)
            series_cols = {c for ordered in series_map.values()
                           if len(ordered) >= 2 for _v, c in ordered}

    # Median fallback for any remaining outliers: every outlier under the
    # "median" strategy and, under "interpolate", the ones interpolation
    # could not reach (a series boundary, or a column that belongs to no
    # ordered series and so has nothing to interpolate against).
    for col in measure_cols:
        remaining = ((outlier_mask[col] & df[col].isna())
                     if strategy == "interpolate" and col in series_cols
                     else outlier_mask[col])
        if not remaining.any():
            continue
        if grp_valid:
            for _, grp_idx in df.groupby(grp_valid).groups.items():
                idx = grp_idx.intersection(remaining[remaining].index)
                if len(idx):
                    df.loc[idx, col] = df.loc[grp_idx, col].median()
        else:
            df.loc[remaining, col] = df[col].median()

    return df, summary


# ── Transformations ───────────────────────────────────────────────────────────

def _apply_transform(df: pd.DataFrame, cols: dict, cfg: dict,
                      alpha: float, group_cols: list,
                      column_groups: list = None) -> pd.DataFrame:
    """Apply the requested transformation to measure columns.
    Scope 'non_normal' first runs Shapiro-Wilk per column (pooled across
    groups) and only transforms columns that fail (p < alpha); scope
    'all' transforms every measure column.

    *column_groups* lists sets of columns that are levels of one
    repeated-measures family (intensities, phases, conditions...). Each
    such set is transformed as one unit, so its levels stay on one
    scale: it is transformed whole when any of its levels fails the
    normality check, Box-Cox / Yeo-Johnson use one lambda estimated from
    all its levels, and z-score / min-max use the family's pooled mean
    and SD (or minimum and maximum). Standardising each level on its own
    would set every level to mean 0 and erase the very differences
    between levels the family is tested for."""
    method = cfg.get("transform", "none")
    if method == "none":
        return df
    scope = cfg.get("transform_scope", "non_normal")

    measure = [c for c in cols["measure"] if c in df.columns]
    if not measure:
        return df

    # Units: a family's columns together, every other column alone.
    units, seen = [], set()
    for grp in (column_groups or []):
        unit = [c for c in grp if c in measure and c not in seen]
        if unit:
            units.append(unit)
            seen.update(unit)
    units += [[c] for c in measure if c not in seen]

    def _fails_normality(col):
        s = df[col].dropna()
        if len(s) < 3:
            return False
        try:
            _, p = stats.shapiro(s.values[:5000])
            return p < alpha
        except Exception:
            return False

    # Pick target units
    if scope == "non_normal":
        targets = [u for u in units if any(_fails_normality(c) for c in u)]
    else:
        targets = units
    if not targets:
        return df

    df = df.copy()
    for unit in targets:
        block = df[unit].astype(float)
        pooled = block.stack().dropna()
        if method == "log":
            for col in unit:
                df[col] = np.log1p(np.clip(block[col], a_min=0, a_max=None))
        elif method == "sqrt":
            for col in unit:
                df[col] = np.sqrt(np.clip(block[col], a_min=0, a_max=None))
        elif method in ("boxcox", "yeojohnson"):
            if len(pooled) < 3 or (method == "boxcox" and (pooled <= 0).any()):
                continue
            try:
                fit = stats.boxcox if method == "boxcox" else stats.yeojohnson
                _t, lmbda = fit(pooled.values)
                for col in unit:
                    s = block[col].dropna()
                    if len(s):
                        df.loc[s.index, col] = fit(s.values, lmbda=lmbda)
            except Exception:
                continue
        elif method == "zscore":
            std = pooled.std()
            if std:
                for col in unit:
                    df[col] = (block[col] - pooled.mean()) / std
        elif method == "minmax":
            rng = pooled.max() - pooled.min()
            if rng:
                for col in unit:
                    df[col] = (block[col] - pooled.min()) / rng
    return df



# ── Core function ─────────────────────────────────────────────────────────────

def process_preprocessing(report_path: str, output_folder: str,
                           group_cols: list, average_trials: bool = False,
                           on_progress=None, config: dict = None,
                           subject_col: str = None,
                           measure_cols: list = None,
                           column_groups: list = None) -> dict:
    """
    Preprocessing pipeline for a *_report.csv file.

    Steps:
      1. Load CSV and classify columns
      2. Handle missing values (group-conditional when grouping is provided)
      3. Average trials (optional)
      4. Shape-stabilizing transform (log/sqrt/boxcox/yeojohnson, if
         selected) → outlier replacement (per group) → scale-standardizing
         transform (zscore/minmax, if selected) — see
         _PRE_OUTLIER_TRANSFORMS / _POST_OUTLIER_TRANSFORMS for why the
         two transform families run on opposite sides of outlier removal
      5. Save preprocessed.csv

    *measure_cols*, when given, names the measurement columns outright:
    VisoStats classifies an arbitrary table by content, and a measurement
    whose name matches none of _MEASURE_PATTERNS would otherwise be
    treated as metadata here, so no outlier rule or transform would ever
    reach it.

    *column_groups* lists the columns of each repeated-measures family,
    transformed as one unit (see _apply_transform).

    Returns
    -------
    traces : dict
        Metadata about what preprocessing did to each measure column, so
        downstream consumers (VisoTrace stats_summary.csv) can document
        every decision in a single audit-friendly row per variable.
        Keys::
            mv_method            str
            mv_skip_pct          float — columns above this % missing
                                  are left unimputed rather than filled
            missing_categorical  str
            n_missing_filled     dict {col: n_filled}
            outlier_method       str ("iqr" | "zscore" | "modified_z" |
                                  "isolation" | "none")
            outlier_multiplier   float
            outlier_handling     str
            outlier_pct_skip     float — (group, column) cells above
                                  this % flagged are left unreplaced
            outlier_replace_max_n int/float — absolute cap on points
                                  replaced per (group, column),
                                  independent of group size
            zscore_threshold     float
            n_outliers_flagged   dict {col: {"n": int, "pct": float}}
            transform_applied    str
            transform_scope      str
            iqr_multiplier       float
    """
    cfg = {**DEFAULT_CONFIG, **(config or {})}
    os.makedirs(output_folder, exist_ok=True)

    def _classify(frame):
        found = classify_columns(frame)
        if measure_cols is None:
            return found
        named = [c for c in measure_cols if c in frame.columns]
        for key in found:
            if key != "measure":
                found[key] = [c for c in found[key] if c not in named]
        found["measure"] = named
        return found

    total   = 5
    current = 0
    def _progress(label):
        nonlocal current
        current += 1
        if on_progress:
            on_progress(current, total, label)

    # 1. Load + classify
    df   = pd.read_csv(report_path)
    cols = _classify(df)
    _progress("Loaded data")

    # 2. Missing values — count how many NaNs we impute per measure column
    measure_before = [c for c in cols["measure"] if c in df.columns]
    n_missing_before = {c: int(df[c].isna().sum()) for c in measure_before}
    df = _handle_missing(df, cols, cfg, group_cols=group_cols)
    n_missing_filled = {c: n_missing_before.get(c, 0) -
                            int(df[c].isna().sum())
                          for c in measure_before if c in df.columns}
    n_missing_filled = {c: v for c, v in n_missing_filled.items() if v > 0}
    # `_handle_missing` may drop columns (drop_cols method) or emit
    # extra `_outlier` flag columns via the flag strategy that follows;
    # either way the original `cols` is now stale. Re-classify so the
    # downstream `_group_ordered_series` / interpolate / IQR paths
    # never receive a column name that isn't in df — that mismatch
    # raises the "['col1', 'col2'] not in index" KeyError.
    cols = _classify(df)
    _progress("Handled missing values")

    # 3. Average repeated measurements per subject
    avg_note = None
    if average_trials:
        df, avg_note = _average_repeated(df, cols, subject_col,
                                         group_cols)
        cols = _classify(df)
    _progress("Averaged repeated measurements")

    # 4a. Shape-stabilizing transformations — BEFORE outliers, so the
    # transformed scale is what the outlier detector sees.
    if cfg.get("transform") in _PRE_OUTLIER_TRANSFORMS:
        df = _apply_transform(df, cols, cfg, cfg["alpha"], group_cols,
                              column_groups)

    # 4b. Outliers
    df, outlier_summary = _replace_outliers_iqr(df, cols, cfg["iqr_multiplier"],
                                                  group_cols, cfg=cfg)
    if outlier_summary:
        print(f"  Outliers flagged: {outlier_summary}")

    # 4c. Scale-standardizing transformations — AFTER outliers, since
    # zscore/minmax compute off the column's own mean/std or min/max and
    # a genuine outlier would otherwise distort those for every other
    # value before it gets replaced.
    if cfg.get("transform") in _POST_OUTLIER_TRANSFORMS:
        df = _apply_transform(df, cols, cfg, cfg["alpha"], group_cols,
                              column_groups)
    _progress("Replaced outliers")

    # 5. Save preprocessed CSV
    df.to_csv(os.path.join(output_folder, "preprocessed.csv"), index=False)
    _progress("Saved preprocessed.csv")

    return {
        "mv_method":            cfg.get("missing_numeric", "median"),
        "mv_skip_pct":          float(cfg.get("mv_drop_pct", 30)),
        "missing_categorical":  cfg.get("missing_categorical", "mode"),
        "n_missing_filled":     n_missing_filled,
        "outlier_method":       cfg.get("outlier_detect", "iqr"),
        "outlier_multiplier":   float(cfg.get("iqr_multiplier", 1.5)),
        "outlier_handling":     cfg.get("outlier_handling", "replace_median"),
        "outlier_pct_skip":     float(cfg.get("outlier_pct_skip", 15)),
        "outlier_replace_max_n": cfg.get("outlier_replace_max_n", 2),
        "zscore_threshold":     float(cfg.get("zscore_threshold", 3.0)),
        "n_outliers_flagged":   outlier_summary or {},
        "transform_applied":    cfg.get("transform", "none"),
        "transform_scope":      cfg.get("transform_scope", "none"),
        "iqr_multiplier":       float(cfg.get("iqr_multiplier", 1.5)),
        # What the averaging step actually did, so the caller can say
        # so rather than leaving a ticked box with no visible effect.
        "averaging_note":       avg_note,
    }


def validate_repeated_measures(df, subject_col: str, within_cols: list) -> None:
    """
    Confirm *df* can support a repeated-measures analysis, raising
    ``ValueError`` with an actionable message when it cannot.

    Within and Mixed designs require each sample to be measured at two
    or more levels of the within factor. A column that identifies
    recordings rather than samples gives every sample exactly one
    observation, which no repeated-measures engine can fit: each
    variable fails on its own and the run reaches the end with no
    results and nothing said about why. Checking up front turns that
    into a message naming the column at fault.

    Recordings named per session (SAMP01P0, SAMP01P30, SAMP01P90 for
    three sessions of SAMP01) are the usual way this arises, since the
    metadata then carries one identifier per recording and none per
    sample.
    """
    if not subject_col:
        raise ValueError(
            "This design needs a Sample column identifying which rows "
            "belong to the same sample, and none was found in the "
            "metadata. Add a Sample column on the Metadata step.")
    if subject_col not in df.columns:
        raise ValueError(
            f"Sample column '{subject_col}' is not present in the data.")

    missing = [c for c in within_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Within-subject factor(s) {missing} are not present in the "
            f"data.")

    for wcol in within_cols:
        per_subject = df.groupby(subject_col, observed=True)[wcol].nunique()
        if per_subject.empty or per_subject.max() < 2:
            n_subj = int(per_subject.shape[0])
            n_lvl = int(df[wcol].nunique())
            raise ValueError(
                f"Repeated-measures analysis is not possible with the "
                f"current Sample column. '{wcol}' has {n_lvl} levels, but "
                f"every one of the {n_subj} values of '{subject_col}' "
                f"appears at only one of them, so there is nothing to "
                f"compare within a sample.\n\n"
                f"This usually means '{subject_col}' identifies each "
                f"RECORDING rather than each sample. If the same "
                f"sample was recorded once per level of '{wcol}', use "
                f"Derive sample column on the Metadata step to build "
                f"the grouping, then select it as the Sample column. "
                f"Otherwise the data is between-subjects and should be "
                f"analysed with the Between subjects design.")


def result_col(row, *names):
    """Read one value from an ANOVA table row (repeated_anova), trying
    each of *names* in order and returning the first that is present and
    not NaN, or ``None`` if none match."""
    for n in names:
        if n in row.index:
            v = row[n]
            if pd.notna(v):
                return v
    return None
