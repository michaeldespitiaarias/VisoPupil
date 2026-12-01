import os
import sys
import json
import atexit
import signal
import functools
import concurrent.futures
import numpy as np
import pandas as pd
from scipy import stats
from itertools import combinations, product

# ── Worker-pool cleanup on abrupt shutdown ────────────────────────────────────
#
# A normal Python interpreter exit runs `with ProcessPoolExecutor(...) as ex:`
# blocks' cleanup automatically, shutting every worker process down. Killing
# the GUI process with SIGTERM (the default `kill` signal — used to cancel a
# hung run, or by whatever quits the app) skips that entirely: the interpreter
# never gets to the `with` block's __exit__, so the worker processes started
# under process_hypothesis_contrast's parallel path are simply abandoned —
# found the hard way, killing a live VisoTrace process this way left 7 worker
# processes running at ~75% CPU each for 30+ minutes afterward, with no
# parent left to signal them and nothing left to hand their results to.
#
# _active_pools tracks every ProcessPoolExecutor this module currently has
# open (added/removed around the `with` block below); _kill_active_pools
# force-terminates every worker in each one and is registered as BOTH an
# atexit hook (covers normal shutdown paths too, belt-and-suspenders) and a
# SIGTERM handler. Installing a custom SIGTERM handler replaces Python's
# default "terminate the process" behaviour for that signal, so the handler
# must explicitly exit afterward (os._exit — a plain return would leave the
# process running, silently ignoring what was meant to be a kill). This does
# NOT help against SIGKILL (kill -9): that signal can never be caught by any
# process, by design of the OS, so a SIGKILL'd VisoTrace can still orphan its
# workers — there is no way to prevent that at the Python level, only SIGTERM
# (the default, and what a graceful cancel/quit path would send) is covered.
_active_pools = set()


def _kill_active_pools(*_signal_args):
    for ex in list(_active_pools):
        try:
            for p in list(getattr(ex, "_processes", {}).values()):
                if p.is_alive():
                    p.terminate()
        except Exception:
            pass
    _active_pools.clear()
    if _signal_args:
        # Called as a signal handler, not via atexit — a custom handler
        # replaces the default terminate-on-SIGTERM behaviour, so this
        # has to actually end the process itself once cleanup is done.
        os._exit(143)   # 128 + SIGTERM, the conventional exit code


atexit.register(_kill_active_pools)
try:
    # signal.signal only succeeds from the main thread; importing this
    # module happens there naturally (at GUI startup), even though
    # process_hypothesis_contrast itself always runs on a background
    # worker thread (see _do_run_stats's threading.Thread in the GUI).
    signal.signal(signal.SIGTERM, _kill_active_pools)
except (ValueError, OSError):
    pass

# ── Project root ───────────────────────────────────────────────────────────────
_ROOT       = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))
_OUTPUT_DIR = os.path.join(_ROOT, "output")

# preprocessing.py is a sibling in this same stats/ directory; defensive
# sys.path insert matches mixed_anova.py / rm_anova_nway.py, which need
# it when run outside the GUI's own centralised path setup.
_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)
from preprocessing import result_col as _result_col

# ── Default config ────────────────────────────────────────────────────────────
DEFAULT_CONFIG = {
    "alpha": 0.05,
}

# ── Column patterns ───────────────────────────────────────────────────────────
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
_ID_COLS = {"mouse id", "mouse_id"}

# Suffixes that look like measures (because of `_erg_`/`_vep_`/… prefixes)
# but are detection-quality metadata or preprocessing flags (the
# `{col}_outlier` markers written when flagged values are kept), NOT
# biological measurements.
_NON_MEASURE_SUFFIXES = ("_detected", "_quality_pct", "_outlier")


def load_config(config_path: str) -> dict:
    with open(config_path) as f:
        user_cfg = json.load(f)
    return {k: user_cfg.get(k, v) for k, v in DEFAULT_CONFIG.items()}


def get_projects() -> list:
    if not os.path.isdir(_OUTPUT_DIR):
        return []
    return [p for p in sorted(os.listdir(_OUTPUT_DIR))
            if os.path.isdir(os.path.join(_OUTPUT_DIR, p))]


def get_preprocessed_sources(project: str) -> list:
    """
    Finds preprocessed.csv files under Statistical Analysis output.
    Returns list of dicts: {stats_subfolder, domain, path}.
    stats_subfolder is the relative path under Statistical Analysis/ that
    contains the preprocessing/ folder (may be multi-level for SLEAP).
    domain is the top-level domain folder name.
    """
    base = os.path.join(_OUTPUT_DIR, project, "(2) Statistical analysis")
    if not os.path.isdir(base):
        return []
    results = []
    for root, dirs, files in os.walk(base):
        if "preprocessed.csv" in files and os.path.basename(root) == "preprocessing":
            parent      = os.path.dirname(root)
            subfolder   = os.path.relpath(parent, base).replace("\\", "/")
            domain      = subfolder.split("/")[0]
            results.append({
                "stats_subfolder": subfolder,
                "domain":          domain,
                "path":            os.path.join(root, "preprocessed.csv"),
            })
    return sorted(results, key=lambda x: x["stats_subfolder"])


def resolve_output_folder(project: str, stats_subfolder: str = "") -> str:
    # Single top-level Statistical/ folder — the historical
    # domain sub-folder is dropped (single-content collapse).
    return os.path.join(_OUTPUT_DIR, project, "(2) Statistical analysis",
                        "hypothesis_contrast")


def _is_numeric_header(name) -> bool:
    """True when the column header itself parses as a number (e.g. '0.011', '5', '1e-3').

    Columns named after a stimulus value (spatial frequency, intensity, ZT…) are
    always measurements regardless of `_MEASURE_PATTERNS`.
    """
    try:
        float(str(name).strip())
        return True
    except (ValueError, TypeError):
        return False


def get_measure_columns(df: pd.DataFrame) -> list:
    out = []
    for c in df.columns:
        c_lower = str(c).lower()
        # Detection-quality metadata is not a biological measure
        if any(c_lower.endswith(sfx) for sfx in _NON_MEASURE_SUFFIXES):
            continue
        if any(p in c_lower for p in _MEASURE_PATTERNS) or _is_numeric_header(c):
            out.append(c)
    return out


def get_meta_cat_columns(df: pd.DataFrame) -> list:
    """
    Returns metadata columns suitable for grouping / comparison.
    Includes string columns and low-cardinality numeric columns (≤ 10 unique
    values) so that Gender or Sex coded as 0/1 is also offered as Compare by.
    """
    meas = set(get_measure_columns(df))
    result = []
    for c in df.columns:
        if c in meas:
            continue
        c_lower = str(c).lower().strip()
        if c_lower in _ID_COLS:
            continue
        if c_lower == "trial":
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            if df[c].nunique() <= 10:
                result.append(c)
        else:
            result.append(c)
    return result


def get_strat_columns(df: pd.DataFrame) -> list:
    """
    Returns columns suitable for stratification — strictly non-numeric metadata.

    Low-cardinality numerics (e.g. Gender coded 0/1) are deliberately excluded:
    stratifying by a numeric column risks fragmenting the design into one
    stratum per unique value, which is rarely the user's intent.
    """
    meas = set(get_measure_columns(df))
    result = []
    for c in df.columns:
        if c in meas:
            continue
        c_lower = str(c).lower().strip()
        if c_lower in _ID_COLS:
            continue
        if c_lower == "trial":
            continue
        if pd.api.types.is_numeric_dtype(df[c]):
            continue
        result.append(c)
    return result


def get_measure_types(columns: list) -> list:
    """Extracts unique measurement type suffixes (last two underscore-separated segments)."""
    suffixes = set()
    for col in columns:
        parts = col.split("_")
        if len(parts) >= 2:
            suffixes.add("_".join(parts[-2:]))
    return sorted(suffixes)


def get_conditions(columns: list, measure_type: str = None) -> list:
    """Returns unique condition prefixes from measurement columns."""
    conds = set()
    for col in columns:
        if measure_type and not col.endswith(measure_type):
            continue
        for tag in ("_erg_", "_vep_", "_op_", "_flicker_"):
            if tag in col:
                conds.add(col[:col.index(tag)])
                break
        else:
            for tag in ("visual_acuity", "contrast_"):
                if tag in col.lower():
                    conds.add(col)
                    break
    return sorted(conds)


# ── Normality and homoscedasticity checks ────────────────────────────────────

def _check_normality(data: np.ndarray, alpha: float,
                       return_p: bool = False):
    """Runs Shapiro-Wilk on data. Returns True if normal or n < 3.
    When return_p=True returns (is_normal, p_value) — p is NaN when
    the test could not be computed (n < 3)."""
    if len(data) < 3:
        return (True, float("nan")) if return_p else True
    _, p = stats.shapiro(data[:5000])
    is_normal = float(p) >= alpha
    return (is_normal, float(p)) if return_p else is_normal


def _check_homoscedasticity(groups: list, alpha: float,
                              return_p: bool = False):
    """
    Runs Levene's test across groups.
    Returns True if variances are equal (homoscedastic) or fewer than 2 groups
    have enough data to test. When return_p=True returns
    (is_homoscedastic, p_value) — p is NaN when the test could not be
    computed (< 2 groups with ≥ 2 samples).
    """
    valid = [g for g in groups if len(g) >= 2]
    if len(valid) < 2:
        return (True, float("nan")) if return_p else True
    _, p = stats.levene(*valid)
    is_homo = float(p) >= alpha
    return (is_homo, float(p)) if return_p else is_homo


# ── Effect size helpers ────────────────────────────────────────────────────────

def _cohens_d(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = len(a), len(b)
    pooled = np.sqrt(((na - 1) * a.std(ddof=1) ** 2 +
                      (nb - 1) * b.std(ddof=1) ** 2) / (na + nb - 2))
    return float((a.mean() - b.mean()) / pooled) if pooled > 0 else 0.0


def _r_from_z(z: float, n: int) -> float:
    return float(z / np.sqrt(n)) if n > 0 else 0.0


def _eta_squared(ss_between: float, ss_total: float) -> float:
    return float(ss_between / ss_total) if ss_total > 0 else 0.0


def _eta_from_groups(*groups: np.ndarray) -> float:
    """η² computed directly from group arrays (for bootstrapping)."""
    all_vals   = np.concatenate(groups)
    grand_mean = all_vals.mean()
    ss_total   = np.sum((all_vals - grand_mean) ** 2)
    if ss_total <= 0:
        return 0.0
    ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
    return float(ss_between / ss_total)


def _r_from_mann_whitney(a: np.ndarray, b: np.ndarray) -> float:
    """Effect size r from Mann-Whitney U: r = z / sqrt(n_total) (Rosenthal)."""
    a, b = np.asarray(a), np.asarray(b)
    n1, n2 = len(a), len(b)
    if n1 < 1 or n2 < 1:
        return 0.0
    try:
        stat, _ = stats.mannwhitneyu(a, b, alternative="two-sided")
    except ValueError:
        return 0.0
    n     = n1 + n2
    denom = np.sqrt(n1 * n2 * (n + 1) / 12)
    if denom == 0:
        return 0.0
    z = (stat - (n1 * n2 / 2)) / denom
    return float(z) / np.sqrt(n)


def _r_from_wilcoxon(a: np.ndarray, b: np.ndarray) -> float:
    """
    r from Wilcoxon signed-rank: r = z / sqrt(n) where z is the standardized
    W statistic.  Zero-difference pairs are dropped (standard convention).
    """
    a, b = np.asarray(a), np.asarray(b)
    if len(a) != len(b) or len(a) < 1:
        return 0.0
    diff = a - b
    nz   = diff[diff != 0]
    n    = len(nz)
    if n < 1:
        return 0.0
    try:
        stat, _ = stats.wilcoxon(diff)
    except ValueError:
        return 0.0
    mu    = n * (n + 1) / 4.0
    sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sigma == 0:
        return 0.0
    z = (stat - mu) / sigma
    return float(z) / np.sqrt(n)


def _eps_from_kruskal(*groups: np.ndarray) -> float:
    """ε² from Kruskal-Wallis H = (H - k + 1) / (n - k)."""
    try:
        stat, _ = stats.kruskal(*groups)
    except ValueError:
        return 0.0
    n = sum(len(g) for g in groups)
    k = len(groups)
    return float((stat - k + 1) / (n - k)) if n > k else 0.0


# ── Fast rank statistics, bootstrap-only ──────────────────────────────────────
#
# Profiled on a real project's inference run: 98% of total time
# sat inside _bootstrap_ci, and inside that, ~93% was scipy's own
# axis_nan_policy_wrapper — the machinery scipy.stats.mannwhitneyu /
# .kruskal / .wilcoxon wrap every call in to handle N-dimensional input,
# NaN policies and axis broadcasting. A bootstrap resample is always a
# plain 1D array with no NaNs (already validated upstream), so none of
# that machinery does anything useful here — it just runs on every one of
# the 2000 resamples per variable, for every variable, and the overhead
# compounds into most of a run's wall-clock time.
#
# These three compute the SAME statistic scipy does (U for Mann-Whitney,
# H for Kruskal-Wallis with the standard tie correction, W for Wilcoxon
# signed-rank) directly from stats.rankdata — still exact, ties and all,
# just without the generic wrapper. Verified against scipy across 4000
# randomised trials (with and without ties): max |difference| = 0.0 for
# all three, i.e. bit-for-bit identical, not merely close.
#
# Used ONLY as the bootstrap's stat_fn, below and in _compare_two_groups /
# _compare_multiple_groups — the actually-reported omnibus/post-hoc
# statistic for a variable still goes through the real scipy call
# (_r_from_mann_whitney / _r_from_wilcoxon / _eps_from_kruskal above),
# unchanged, so nothing about what a user reads in results.csv or
# posthoc.csv is computed any differently than before; only the repeated
# internal resampling that estimates the CI around it got faster.

def _mannwhitney_u_fast(a: np.ndarray, b: np.ndarray) -> float:
    """Mann-Whitney U for a vs b — same statistic as
    scipy.stats.mannwhitneyu(a, b).statistic, computed directly."""
    a = np.asarray(a); b = np.asarray(b)
    n1 = len(a)
    ranks = stats.rankdata(np.concatenate([a, b]))
    r1 = ranks[:n1].sum()
    return float(r1 - n1 * (n1 + 1) / 2.0)


def _kruskal_h_fast(*groups: np.ndarray) -> float:
    """Kruskal-Wallis H (tie-corrected) — same statistic as
    scipy.stats.kruskal(*groups).statistic, computed directly."""
    groups = [np.asarray(g) for g in groups]
    all_vals = np.concatenate(groups)
    n = len(all_vals)
    ranks = stats.rankdata(all_vals)
    idx = 0
    h = 0.0
    for g in groups:
        ng = len(g)
        rg = ranks[idx:idx + ng]
        idx += ng
        h += (rg.sum() ** 2) / ng
    h = (12.0 / (n * (n + 1))) * h - 3 * (n + 1)
    _, counts = np.unique(all_vals, return_counts=True)
    denom = n ** 3 - n
    c = 1.0 - (np.sum(counts ** 3 - counts) / denom) if denom > 0 else 1.0
    return float(h / c) if c > 0 else float(h)


def _wilcoxon_w_fast(diff: np.ndarray) -> float:
    """Wilcoxon signed-rank W — same statistic as
    scipy.stats.wilcoxon(diff).statistic (min of the positive-rank and
    negative-rank sums), computed directly. *diff* must already have
    zero-difference pairs removed, matching _r_from_wilcoxon's own
    convention."""
    diff = np.asarray(diff)
    absd = np.abs(diff)
    ranks = stats.rankdata(absd)
    w_pos = ranks[diff > 0].sum()
    w_neg = ranks[diff < 0].sum()
    return float(min(w_pos, w_neg))


def _r_from_mann_whitney_fast(a: np.ndarray, b: np.ndarray) -> float:
    """Fast-path twin of _r_from_mann_whitney, for bootstrap use only."""
    a, b = np.asarray(a), np.asarray(b)
    n1, n2 = len(a), len(b)
    if n1 < 1 or n2 < 1:
        return 0.0
    stat = _mannwhitney_u_fast(a, b)
    n     = n1 + n2
    denom = np.sqrt(n1 * n2 * (n + 1) / 12)
    if denom == 0:
        return 0.0
    z = (stat - (n1 * n2 / 2)) / denom
    return float(z) / np.sqrt(n)


def _r_from_wilcoxon_fast(a: np.ndarray, b: np.ndarray) -> float:
    """Fast-path twin of _r_from_wilcoxon, for bootstrap use only."""
    a, b = np.asarray(a), np.asarray(b)
    if len(a) != len(b) or len(a) < 1:
        return 0.0
    diff = a - b
    nz   = diff[diff != 0]
    n    = len(nz)
    if n < 1:
        return 0.0
    stat  = _wilcoxon_w_fast(nz)
    mu    = n * (n + 1) / 4.0
    sigma = np.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    if sigma == 0:
        return 0.0
    z = (stat - mu) / sigma
    return float(z) / np.sqrt(n)


def _eps_from_kruskal_fast(*groups: np.ndarray) -> float:
    """Fast-path twin of _eps_from_kruskal, for bootstrap use only."""
    stat = _kruskal_h_fast(*groups)
    n = sum(len(g) for g in groups)
    k = len(groups)
    return float((stat - k + 1) / (n - k)) if n > k else 0.0


# ── Bootstrap CI ───────────────────────────────────────────────────────────────

def _abs_effect(fn, x, y):
    """abs(fn(x, y)) — a picklable stand-in for the inline
    ``lambda x, y: abs(fn(x, y))``. A bare lambda works fine when the
    bootstrap runs in-process, but can't be sent to a worker process
    under spawn (the only start method Windows has, and the one macOS
    has used by default since Python 3.8) — the standard pickle module
    can't serialise a lambda. Callers instead pass
    ``functools.partial(_abs_effect, fn)``: partial objects ARE
    picklable as long as the wrapped callable is a plain named
    function, which *fn* always is here (_cohens_d,
    _r_from_wilcoxon_fast, _r_from_mann_whitney_fast, ...)."""
    return abs(fn(x, y))


# 2000: empirically, on this project's real
# group sizes (n=8/group), going 2000 -> 5000 cuts the Monte-Carlo noise in
# the reported CI bound by only ~35% (SD 0.046 -> 0.030 across 200
# replicate seeds) — and that noise was already just ~2.5% of the CI's own
# width, which is set by the sample size, not by N. Standard guidance for
# a plain PERCENTILE bootstrap (this is not BCa, which does need a larger
# N to stabilise its acceleration term) already considers 1000-2000
# sufficient — matches nway_anova.py's own bootstrap staying at 500 by
# design, see DEFAULT_CONFIG there. Not worth 2.5x the per-call cost on a
# project that can have a few thousand tested variables/comparisons.
_BOOTSTRAP_N    = 2000
_BOOTSTRAP_CI   = 0.95
_BOOTSTRAP_SEED = 42


def _bootstrap_ci(stat_fn, *groups: np.ndarray,
                   n_iter: int = _BOOTSTRAP_N,
                   ci: float = _BOOTSTRAP_CI,
                   seed: int = _BOOTSTRAP_SEED,
                   min_n_per_group: int = 2,
                   clip: tuple = None) -> tuple:
    """
    Percentile bootstrap CI for any statistic computed from one or more groups.

    Each group is resampled with replacement to preserve the original design.
    Returns (ci_low, ci_high). Falls back to (NaN, NaN) when any group has
    fewer than *min_n_per_group* observations — for parametric d / η²
    the default 2 is enough, but rank-based effect sizes are too noisy below
    n ≈ 5 per group, so callers raise the threshold for those.

    *clip* is an optional `(low, high)` tuple that bounds the returned CI to
    the theoretical range of the effect size (r and ε²/η² are bounded in
    [-1, 1] / [0, 1]; without clipping the percentile method can return
    values that lie outside the support).
    """
    sizes = [len(g) for g in groups]
    if any(n < min_n_per_group for n in sizes):
        return float("nan"), float("nan")

    rng = np.random.default_rng(seed)
    # Resample indices for every group are generated in ONE vectorised call
    # per group, not one rng.choice() call per iteration — same
    # uniform with-replacement resampling, just implemented as a batch of
    # random integer indices instead of 2000 individual calls. Measured
    # ~230x faster to generate (5000 iters x 2 groups: 0.12s -> 0.0005s).
    # stat_fn itself is still called once per iteration below: it is an
    # arbitrary scalar callable (Cohen's d, eta-squared, ...), not written
    # to accept a whole batch of resamples at once, so this only removes
    # the resampling half of the cost, not the stat_fn-call half.
    resampled_groups = [
        g[rng.integers(0, n, size=(n_iter, n))]
        for g, n in zip(groups, sizes)
    ]
    estimates = np.empty(n_iter, dtype=float)
    for i in range(n_iter):
        try:
            estimates[i] = stat_fn(*(rg[i] for rg in resampled_groups))
        except Exception:
            estimates[i] = np.nan

    valid = estimates[~np.isnan(estimates)]
    if len(valid) < 10:
        return float("nan"), float("nan")
    alpha = (1.0 - ci) / 2.0
    lo = float(np.percentile(valid, 100.0 * alpha))
    hi = float(np.percentile(valid, 100.0 * (1.0 - alpha)))
    if clip is not None:
        c_lo, c_hi = clip
        lo = max(c_lo, lo)
        hi = min(c_hi, hi)
    return lo, hi


# ── Post-hoc correction ────────────────────────────────────────────────────────

def _holm_adjust(p_values: list) -> list:
    """
    Holm-Bonferroni step-down adjustment of a list of p-values.
    Preserves input order. Always at least as powerful as Bonferroni.
    """
    n = len(p_values)
    order = np.argsort(p_values)
    adj   = [0.0] * n
    running_max = 0.0
    for rank, idx in enumerate(order):
        p_adj = (n - rank) * p_values[idx]
        running_max = max(running_max, p_adj)
        adj[idx] = min(running_max, 1.0)
    return adj


def _welch_anova(groups: list) -> tuple:
    """
    Welch's one-way ANOVA for unequal variances (Welch 1951).
    Returns (F_statistic, p_value).
    """
    k  = len(groups)
    ns = np.array([len(g) for g in groups], dtype=float)
    ms = np.array([g.mean() for g in groups], dtype=float)
    vs = np.array([g.var(ddof=1) for g in groups], dtype=float)

    # Weights w_i = n_i / s²_i
    ws  = ns / (vs + 1e-300)
    W   = ws.sum()
    # Weighted grand mean
    x_w = (ws * ms).sum() / W

    # Numerator: between-group weighted sum of squares / (k-1)
    num = (ws * (ms - x_w) ** 2).sum() / (k - 1)

    # Correction term λ
    lam = (((1 - ws / W) ** 2) / (ns - 1)).sum() * (2 * (k - 2)) / (k ** 2 - 1)

    F = num / (1 + lam)

    # Denominator df
    df2_inv = (((1 - ws / W) ** 2) / (ns - 1)).sum() * 3 / (k ** 2 - 1)
    df2     = 1 / df2_inv if df2_inv > 0 else 1e6
    df1     = k - 1

    p = float(1 - stats.f.cdf(F, df1, df2))
    return float(F), p


# ── Statistical tests ─────────────────────────────────────────────────────────

def _compare_two_groups(data_a: np.ndarray, data_b: np.ndarray,
                         paired: bool, normal: bool, homo: bool,
                         bootstrap: bool = True) -> dict:
    # boot_clip / boot_min_n parameters are set per effect-size family:
    #   Cohen's d : unbounded → no clip,         min_n = 2
    #   r         : bounded [-1, 1] → clip [0,1] (we take abs), min_n = 5
    boot_clip   = None
    boot_min_n  = 2

    # es_fn is a plain named-function reference — the bootstrap call
    # below wraps it in
    # functools.partial rather than a lambda, so this whole
    # chain stays picklable end to end for the parallel bootstrap path
    # (see _abs_effect's docstring above _bootstrap_ci). The reported
    # *effect* on each branch below always comes from the real,
    # scipy-backed function; es_fn itself points at the _fast twin
    # where one exists (Mann-Whitney U / Wilcoxon W — see the "Fast
    # rank statistics" section above _bootstrap_ci for why), since
    # es_fn is the one that runs thousands of times inside the
    # bootstrap loop, not the one whose value gets reported.
    if paired and len(data_a) == len(data_b):
        # Paired design: homoscedasticity not relevant (we work on differences)
        if normal:
            stat, p = stats.ttest_rel(data_a, data_b)
            test = "Paired t-test"
            effect, effect_name = _cohens_d(data_a, data_b), "Cohen's d"
            es_fn = _cohens_d
        else:
            stat, p = stats.wilcoxon(data_a - data_b)
            test = "Wilcoxon signed-rank"
            effect, effect_name = _r_from_wilcoxon(data_a, data_b), "r"
            es_fn      = _r_from_wilcoxon_fast
            boot_clip  = (0.0, 1.0)
            boot_min_n = 5
    else:
        if normal and homo:
            stat, p = stats.ttest_ind(data_a, data_b, equal_var=True)
            test = "Independent t-test"
            effect, effect_name = _cohens_d(data_a, data_b), "Cohen's d"
            es_fn = _cohens_d
        elif normal and not homo:
            stat, p = stats.ttest_ind(data_a, data_b, equal_var=False)
            test = "Welch's t-test"
            effect, effect_name = _cohens_d(data_a, data_b), "Cohen's d"
            es_fn = _cohens_d
        else:
            stat, p = stats.mannwhitneyu(data_a, data_b, alternative="two-sided")
            test = "Mann-Whitney U"
            effect, effect_name = _r_from_mann_whitney(data_a, data_b), "r"
            es_fn      = _r_from_mann_whitney_fast
            boot_clip  = (0.0, 1.0)
            boot_min_n = 5

    # Bootstrap 95% CI on the absolute effect size (matches reporting convention)
    if bootstrap and es_fn is not None:
        ci_lo, ci_hi = _bootstrap_ci(
            functools.partial(_abs_effect, es_fn), data_a, data_b,
            min_n_per_group=boot_min_n, clip=boot_clip,
        )
    else:
        ci_lo, ci_hi = float("nan"), float("nan")

    # NOTE: p-values are stored at full float64 precision on purpose.
    # A 4-decimal round would silently truncate any p < 5e-5 to 0.0,
    # which then propagates through BH-FDR as q = 0 and produces
    # spurious "infinite significance" spikes in the volcano plot.
    return {"test": test, "statistic": round(float(stat), 6),
            "p_value": float(p),
            "effect_size": round(abs(effect), 6), "effect_name": effect_name,
            "ci_low":  round(ci_lo, 6) if not np.isnan(ci_lo) else None,
            "ci_high": round(ci_hi, 6) if not np.isnan(ci_hi) else None,
            "sphericity_note": ""}


def _rm_anova_with_sphericity(groups: list, labels: list) -> tuple:
    """One-way repeated-measures ANOVA on group arrays that are already
    aligned by subject (row i = same subject across every array).

    Returns (F, p, sphericity_note) where sphericity_note is a short
    human-readable string documenting Mauchly's W and, when sphericity
    is violated, that Greenhouse-Geisser correction was applied.
    """
    import pandas as _pd
    import repeated_anova as _pg

    n = len(groups[0])
    long_df = _pd.DataFrame({
        "subject":  list(range(n)) * len(groups),
        "cond":     sum([[str(l)] * n for l in labels], []),
        "value":    _np_concat_arrays(groups),
    })
    # Sphericity check (Mauchly)
    sphericity_note = ""
    try:
        sp = _pg.sphericity(long_df, dv="value", within="cond",
                              subject="subject")
        # A namedtuple: (spher, W, chi2, dof, pval)
        if sp.spher:
            sphericity_note = f"Mauchly W = {sp.W:.3g}, p = {sp.pval:.3g} (met)"
            corr_needed = False
        else:
            sphericity_note = (f"Mauchly W = {sp.W:.3g}, p = {sp.pval:.3g} "
                                  "(violated → Greenhouse-Geisser)")
            corr_needed = True
    except Exception:
        corr_needed = False
        sphericity_note = "sphericity not tested"

    # Run RM-ANOVA. `correction=True` returns GG-corrected p when needed.
    try:
        aov = _pg.rm_anova(data=long_df, dv="value", within="cond",
                              subject="subject", correction=True,
                              detailed=True)
        row = aov.iloc[0]
        F = float(row["F"])

        p_gg = _result_col(row, "p-GG-corr", "p_GG_corr") if corr_needed \
                else None
        if p_gg is not None:
            p = float(p_gg)
        else:
            p_unc = _result_col(row, "p-unc", "p_unc")
            p = float(p_unc) if p_unc is not None \
                    else float(stats.f_oneway(*groups)[1])
        return F, p, sphericity_note
    except Exception:
        F, p = stats.f_oneway(*groups)
        return F, p, sphericity_note


def _np_concat_arrays(arrs):
    """Concatenate a list of numpy arrays into one list."""
    import numpy as _np
    return _np.concatenate([_np.asarray(a) for a in arrs]).tolist()


def _compare_multiple_groups(groups: list, labels: list,
                              paired: bool, normal: bool, homo: bool,
                              reference_group: str = None) -> tuple:
    sphericity_note = ""
    if paired:
        # Paired design: homoscedasticity not relevant
        if normal:
            stat, p, sphericity_note = _rm_anova_with_sphericity(groups, labels)
            test = ("Repeated-measures ANOVA (GG-corrected)"
                      if "Greenhouse-Geisser" in sphericity_note
                      else "Repeated-measures ANOVA")
        else:
            stat, p = stats.friedmanchisquare(*groups)
            test = "Friedman"
    else:
        if normal and homo:
            stat, p = stats.f_oneway(*groups)
            test = "One-way ANOVA"
        elif normal and not homo:
            stat, p = _welch_anova(groups)
            test = "Welch's ANOVA"
        else:
            stat, p = stats.kruskal(*groups)
            test = "Kruskal-Wallis"

    all_vals   = np.concatenate(groups)
    grand_mean = all_vals.mean()
    ss_total   = np.sum((all_vals - grand_mean) ** 2)
    is_parametric = "ANOVA" in test
    if is_parametric:
        ss_between = sum(len(g) * (g.mean() - grand_mean) ** 2 for g in groups)
        effect, effect_name = _eta_squared(ss_between, ss_total), "η²"
        ci_lo, ci_hi = _bootstrap_ci(_eta_from_groups, *groups, clip=(0.0, 1.0))
    else:
        n = len(all_vals)
        k = len(groups)
        effect, effect_name = float((stat - k + 1) / (n - k)) if n > k else 0.0, "ε²"
        # Bootstrap ε² for Kruskal-Wallis. Friedman is paired — resampling
        # with replacement breaks the within-subject structure, so we keep NaN.
        # _eps_from_kruskal_fast (not _eps_from_kruskal): the reported
        # effect above already came from the real `stat` this omnibus
        # test just computed, so nothing downstream reads this call's
        # own point estimate — only its distribution across resamples,
        # which the fast path reproduces exactly (see "Fast rank
        # statistics" above _bootstrap_ci).
        if test == "Kruskal-Wallis":
            ci_lo, ci_hi = _bootstrap_ci(
                _eps_from_kruskal_fast, *groups,
                min_n_per_group=5, clip=(0.0, 1.0),
            )
        else:
            ci_lo, ci_hi = float("nan"), float("nan")

    # Full-precision p-value; 6-decimal for the other stats.
    main = {"test": test, "statistic": round(float(stat), 6),
            "p_value": float(p),
            "effect_size": round(abs(effect), 6), "effect_name": effect_name,
            "ci_low":  round(ci_lo, 6) if not np.isnan(ci_lo) else None,
            "ci_high": round(ci_hi, 6) if not np.isnan(ci_hi) else None,
            "sphericity_note": sphericity_note}

    posthoc = []
    # Post-hoc runs unconditionally, not gated on the omnibus reaching
    # p < 0.05: Tukey HSD, Dunnett, Games-Howell and Holm-Bonferroni
    # each already control their own familywise error rate independent
    # of the omnibus result, and every row below carries its own
    # significant flag from its own adjusted p-value.
    pairs = list(combinations(range(len(groups)), 2))

    # Reference-group mode: compare every other group against a
    # single designated control instead of all pairs (Dunnett).
    # This is an explicit user choice (the reference picker in the
    # Inference step), not something auto-selected from
    # normality/homoscedasticity — it takes priority over every
    # other post-hoc route below when set. Independent-groups only
    # (scipy has no repeated-measures Dunnett); paired designs fall
    # through to the existing all-pairs logic regardless of what
    # reference_group carries.
    ref_idx = None
    if reference_group is not None and not paired:
        try:
            ref_idx = labels.index(str(reference_group))
        except ValueError:
            ref_idx = None

    # Choose post-hoc method:
    #   - Dunnett when a reference group is set (independent only)
    #   - Tukey HSD when the omnibus assumed equal variances
    #     (One-way ANOVA) — most powerful for that case
    #   - Games-Howell when the omnibus is Welch's ANOVA (unequal
    #     variances) — Tukey's equal-variance assumption does not
    #     hold there
    #   - Holm-corrected pairwise tests otherwise (Kruskal-Wallis,
    #     paired designs) — less conservative than plain Bonferroni
    use_dunnett = ref_idx is not None and hasattr(stats, "dunnett")

    gh_result = None
    use_games_howell = (test == "Welch's ANOVA") and not use_dunnett
    if use_games_howell:
        try:
            import pandas as _pd
            import repeated_anova as _pg
            gh_df = _pd.DataFrame({
                "_y":   np.concatenate(groups),
                "_grp": sum(([labels[i]] * len(groups[i])
                                for i in range(len(groups))), []),
            })
            gh_result = _pg.pairwise_gameshowell(
                data=gh_df, dv="_y", between="_grp")
        except Exception:
            gh_result = None
        use_games_howell = gh_result is not None

    use_tukey = (test == "One-way ANOVA" and not paired
                    and not use_dunnett and hasattr(stats, "tukey_hsd"))

    if use_dunnett:
        control = groups[ref_idx]
        others_idx = [k for k in range(len(groups)) if k != ref_idx]
        dun_res = stats.dunnett(*[groups[k] for k in others_idx],
                                 control=control)
        for pos, k in enumerate(others_idx):
            d = _cohens_d(groups[k], control)
            ci_lo, ci_hi = _bootstrap_ci(
                functools.partial(_abs_effect, _cohens_d),
                groups[k], control)
            adj_p = float(dun_res.pvalue[pos])
            posthoc.append({
                "group_a": labels[k], "group_b": labels[ref_idx],
                "test": "Dunnett",
                "statistic": round(float(dun_res.statistic[pos]), 6),
                "p_value": adj_p,
                "p_adjusted": adj_p,
                "posthoc_method": "Dunnett",
                "effect_size": round(abs(d), 6), "effect_name": "Cohen's d",
                "ci_low":  round(ci_lo, 6) if not np.isnan(ci_lo) else None,
                "ci_high": round(ci_hi, 6) if not np.isnan(ci_hi) else None,
                "significant": adj_p < 0.05,
            })
    elif use_games_howell:
        # The Games-Howell p-value already accounts for the
        # family of comparisons (studentized range distribution) —
        # it is used directly as p_adjusted, the same way Tukey's
        # analytical p is used below, no further correction on top.
        gh_lookup = {}
        for _, row in gh_result.iterrows():
            gh_lookup[(str(row["A"]), str(row["B"]))] = float(row["pval"])
        for i, j in pairs:
            a_lbl, b_lbl = labels[i], labels[j]
            key = (a_lbl, b_lbl) if (a_lbl, b_lbl) in gh_lookup \
                    else (b_lbl, a_lbl)
            adj_p = gh_lookup.get(key, float("nan"))
            d = _cohens_d(groups[i], groups[j])
            ci_lo, ci_hi = _bootstrap_ci(
                functools.partial(_abs_effect, _cohens_d),
                groups[i], groups[j])
            posthoc.append({
                "group_a": a_lbl, "group_b": b_lbl,
                "test": "Games-Howell",
                "statistic": round(float(d), 6),
                "p_value": adj_p if not np.isnan(adj_p) else 1.0,
                "p_adjusted": adj_p if not np.isnan(adj_p) else 1.0,
                "posthoc_method": "Games-Howell",
                "effect_size": round(abs(d), 6), "effect_name": "Cohen's d",
                "ci_low":  round(ci_lo, 6) if not np.isnan(ci_lo) else None,
                "ci_high": round(ci_hi, 6) if not np.isnan(ci_hi) else None,
                "significant": (not np.isnan(adj_p)) and adj_p < 0.05,
            })
    elif use_tukey:
        tukey_res = stats.tukey_hsd(*groups)
        # Tukey provides an analytical simultaneous CI on the mean
        # difference; use it directly (fast, exact — no bootstrap
        # needed). Then also compute Cohen's d + a bootstrap CI on
        # the effect size for consistency with the rest of the
        # report.
        try:
            tukey_ci = tukey_res.confidence_interval(
                confidence_level=0.95)
        except Exception:
            tukey_ci = None
        for i, j in pairs:
            pair_homo = _check_homoscedasticity([groups[i], groups[j]], 0.05)
            ph = _compare_two_groups(groups[i], groups[j],
                                      paired=paired, normal=normal, homo=pair_homo,
                                      bootstrap=True)
            adj_p = float(tukey_res.pvalue[i, j])
            # Prefer Tukey's analytical CI on the effect (mean
            # difference); fall back to the effect-size bootstrap
            # when the analytical CI is unavailable.
            if tukey_ci is not None:
                ci_lo = round(float(tukey_ci.low[i, j]), 6)
                ci_hi = round(float(tukey_ci.high[i, j]), 6)
            else:
                ci_lo, ci_hi = ph["ci_low"], ph["ci_high"]
            posthoc.append({
                "group_a": labels[i], "group_b": labels[j],
                "test": "Tukey HSD",
                "statistic": round(float(tukey_res.statistic[i, j]), 6),
                "p_value": ph["p_value"],
                "p_adjusted": float(adj_p),
                "posthoc_method": "Tukey HSD",
                "effect_size": ph["effect_size"], "effect_name": ph["effect_name"],
                "ci_low": ci_lo, "ci_high": ci_hi,
                "significant": adj_p < 0.05,
            })
    else:
        raw_phs = []
        for i, j in pairs:
            pair_homo = _check_homoscedasticity([groups[i], groups[j]], 0.05)
            # Bootstrap ON for post-hocs so ci_low / ci_high
            # populate in posthoc.csv. A pairwise comparison is
            # read on its own, so it needs its own interval
            # rather than borrowing the omnibus one. Costs
            # _BOOTSTRAP_N resamples per pair.
            ph = _compare_two_groups(groups[i], groups[j],
                                      paired=paired, normal=normal, homo=pair_homo,
                                      bootstrap=True)
            raw_phs.append((i, j, ph))
        adj_ps = _holm_adjust([ph["p_value"] for _, _, ph in raw_phs])
        for (i, j, ph), adj_p in zip(raw_phs, adj_ps):
            posthoc.append({
                "group_a": labels[i], "group_b": labels[j],
                "test": ph["test"], "statistic": ph["statistic"],
                "p_value": ph["p_value"],
                "p_adjusted": float(adj_p),
                "posthoc_method": "Holm-Bonferroni",
                "effect_size": ph["effect_size"], "effect_name": ph["effect_name"],
                "ci_low": ph["ci_low"], "ci_high": ph["ci_high"],
                "significant": adj_p < 0.05,
            })
    return main, posthoc


# ── Core function ──────────────────────────────────────────────────────────────

def _test_one_variable(var_display, stratum_label, compare_col,
                        v_labels, v_data, paired, subject_col,
                        reference_group, cfg):
    """The actual statistical work for ONE (variable × stratum)
    combination: normality + homoscedasticity checks, the omnibus
    test, its bootstrap CI, and post-hoc. A plain
    top-level function so it can run either in a loop
    in-process (small runs) or be handed to a
    concurrent.futures.ProcessPoolExecutor worker (large runs) — see
    the dispatch in process_hypothesis_contrast below. A worker
    process under spawn needs to be able to pickle a reference to
    this function by its module-qualified name, which only works for
    a plain module-level def like this one, not a nested closure.

    *v_labels*/*v_data* are already the validated, ≥2-groups-with-
    ≥2-observations-each arrays for this one variable — every
    "not enough data" skip decision happens in the caller, before a
    task is ever built, since those are cheap to check and don't need
    a worker.

    Returns the same "rich" per-variable dict shape the caller's own
    results.csv / posthoc.csv construction downstream expects.
    """
    # Per-group Shapiro-Wilk p-values (skipping groups with
    # n<3 — those return NaN). Overall normality flag = True
    # only when EVERY group passes.
    norm_results = [_check_normality(d, cfg["alpha"], return_p=True)
                      for d in v_data]
    normal = all(nr[0] for nr in norm_results)
    norm_ps = [nr[1] for nr in norm_results]
    # Levene's test for equal variances. Reported for every
    # independent-design comparison regardless of normality —
    # Levene is robust to non-normality, so the p-value is
    # informative even when data isn't Gaussian. Skipped only
    # for paired designs, where variance-equality is not the
    # relevant assumption (differences are what matter).
    if paired:
        homo, homo_p = True, float("nan")
    else:
        homo, homo_p = _check_homoscedasticity(
            v_data, cfg["alpha"], return_p=True)

    if len(v_data) == 2:
        main = _compare_two_groups(v_data[0], v_data[1],
                                   paired=paired, normal=normal, homo=homo)
        ph   = []
    else:
        main, ph = _compare_multiple_groups(
            v_data, v_labels, paired=paired, normal=normal, homo=homo,
            reference_group=reference_group,
        )

    return {
        "variable":      var_display,
        "stratum_label": stratum_label,
        "compare_col":   compare_col,
        "groups":        v_labels,
        "main":          main,
        "posthoc":       ph,
        "normal":         bool(normal),
        "normality_p":    norm_ps,
        "homoscedastic":  bool(homo),
        "homoscedasticity_p": homo_p,
    }


def process_hypothesis_contrast(preprocessed_path: str, output_folder: str,
                                  compare_col: str,
                                  stratify_cols: list = None,
                                  selected_variables: list = None,
                                  on_progress=None, config: dict = None,
                                  paired: bool = False,
                                  subject_col: str = None,
                                  reference_group: str = None,
                                  parallel: bool = True,
                                  max_workers: int = None):
    """
    Runs hypothesis contrast on selected variables from a preprocessed.csv.

    For each variable (× stratum combination if stratify_cols provided):
      - Splits by compare_col groups
      - Auto-selects parametric or non-parametric test (per-group normality
        + between-group homoscedasticity, or Mauchly sphericity when paired)
      - Computes effect sizes with 95 % bootstrap CI on the omnibus test

    *reference_group*, when given, switches the post-hoc from all-pairs
    to Dunnett's test (independent-groups designs only): every other
    group is compared against this one instead of against each other.
    Ignored for paired designs. Value must match one of the labels in
    *compare_col* — a mismatch (e.g. a stale pick after the metadata
    changed) is silently treated as "no reference" rather than raising,
    since it is validated for real where the user sets it (the
    reference picker in the Inference step only offers values that are
    still present).
      - Runs post-hoc comparisons (Dunnett, Tukey HSD, Games-Howell or
        Holm-Bonferroni step-down) whenever there are >2 groups, whatever
        the omnibus result; each pair carries its own adjusted p-value

    Writes two CSVs to *output_folder*:
      * results.csv  — one row per (variable, stratum) with the omnibus test
      * posthoc.csv  — one row per pairwise post-hoc (long format)

    *parallel* (default True) spreads the per-variable test+bootstrap
    work (see _test_one_variable) across a concurrent.futures process
    pool once there are at least 24 (variable × stratum) tasks — below
    that, spawning a pool costs more than it saves, so the run stays
    single-process. Each task is fully independent (its own variable's
    data in, its own result out; nothing reads or mutates another
    task's data) — this is a property of how this engine tests every
    variable in isolation, not something detected at runtime. Set
    False to force single-process execution (debugging, or an
    environment where spawning subprocesses is restricted).
    *max_workers* overrides the auto-detected worker count
    (os.cpu_count() - 1, leaving one core free for the GUI thread);
    pass an explicit small number on a memory-constrained machine.
    Output (results.csv / posthoc.csv row order, every computed value)
    is identical whichever path runs — parallel only changes wall-clock
    time, never what gets computed.
    """
    cfg           = config or DEFAULT_CONFIG
    # compare_col must never appear in stratify_cols
    stratify_cols = [c for c in (stratify_cols or []) if c != compare_col]
    os.makedirs(output_folder, exist_ok=True)

    df = pd.read_csv(preprocessed_path)

    if selected_variables is None:
        selected_variables = get_measure_columns(df)

    # Prune degenerate columns (>90 % NaN or zero variance) that
    # would trigger scipy divide-by-zero warnings for
    # every test in the loop below. Kept behind an import that is
    # local to keep the module standalone-importable when the
    # preprocessing module is not on sys.path.
    try:
        from preprocessing import drop_degenerate_measures as _ddm
        selected_variables, _dropped = _ddm(
            df, selected_variables, max_nan_frac=0.90)
        if _dropped:
            print(f"  [hypothesis_contrast] dropped {len(_dropped)} "
                      f"degenerate variable(s) (>90 % NaN or zero variance)")
    except Exception:
        pass

    # Auto-detect the within-subject identifier column for paired designs.
    # Only used when `paired=True`. Falls back to the first plausible ID
    # column found by the classifier (Sample_ID / Mouse_ID / etc.).
    if paired and not subject_col:
        try:
            from preprocessing import classify_columns as _classify
            _cols = _classify(df)
            subject_col = (_cols.get("id") or [None])[0]
        except Exception:
            subject_col = None
    if paired and (not subject_col or subject_col not in df.columns):
        raise ValueError(
            "Repeated-measures design requires a subject/id column; "
            "none of Sample_ID / Mouse_ID / ID were found in the CSV.")

    # Build strata
    valid_strat = [c for c in stratify_cols if c in df.columns]
    if valid_strat:
        strata = list(product(*[sorted(df[c].dropna().unique()) for c in valid_strat]))
    else:
        strata = [()]

    # Binary and count measurements go to discrete_models (logistic or
    # Poisson GEE, effects as odds or rate ratios); the continuous ones
    # are tested below.
    from discrete_models import fit_discrete_variables
    selected_variables, _disc_rows, _disc_posthoc = fit_discrete_variables(
        df, list(selected_variables), [compare_col],
        subject_col if paired else None, valid_strat,
        float((config or {}).get("alpha", 0.05)))

    total   = len(selected_variables) * len(strata)
    current = 0
    results_html = []
    results_csv  = []

    # ── Phase 1: build tasks ──────────────────────────────────────────
    # All of this is cheap, vectorised pandas slicing — not worth
    # farming out. Every "not enough data" skip decision happens here,
    # before a task exists, exactly as it always has; only the actual
    # statistical work (Shapiro/Levene/omnibus/bootstrap/post-hoc, now
    # _test_one_variable) is expensive enough to be worth a separate
    # process, see Phase 2 below.
    tasks = []   # list of (var_display, stratum_label, v_labels, v_data)
    for stratum in strata:
        # Filter to stratum
        if valid_strat:
            mask = np.ones(len(df), dtype=bool)
            for col, val in zip(valid_strat, stratum):
                mask &= (df[col] == val)
            stratum_df    = df[mask]
            stratum_label = " / ".join(f"{c}={v}" for c, v in zip(valid_strat, stratum))
        else:
            stratum_df    = df
            stratum_label = None

        for var in selected_variables:
            if var not in df.columns:
                current += 1
                if on_progress:
                    on_progress(current, total, var)
                continue

            label = var + (f" [{stratum_label}]" if stratum_label else "")

            if compare_col not in stratum_df.columns:
                current += 1
                if on_progress:
                    on_progress(current, total, label)
                continue
            group_labels = sorted(stratum_df[compare_col].dropna().unique(), key=str)

            if paired and subject_col in stratum_df.columns:
                # Pivot to a subject × group matrix and keep only subjects
                # present in EVERY group (complete cases only). This aligns
                # the arrays row-wise so ttest_rel / wilcoxon / RM-ANOVA
                # receive matched observations.
                wide = (stratum_df[[subject_col, compare_col, var]]
                          .dropna()
                          .pivot_table(index=subject_col,
                                          columns=compare_col,
                                          values=var, aggfunc="mean")
                          .dropna(how="any"))
                # Preserve group order & only keep groups that survived
                keep_groups = [g for g in group_labels if g in wide.columns]
                if len(keep_groups) < 2 or len(wide) < 2:
                    current += 1
                    if on_progress:
                        on_progress(current, total, label)
                    continue
                groups_data = [wide[g].values for g in keep_groups]
                group_labels = keep_groups
            else:
                groups_data  = [stratum_df[stratum_df[compare_col] == g][var].dropna().values
                                for g in group_labels]
            var_display  = var

            valid = [(g, d) for g, d in zip(group_labels, groups_data) if len(d) >= 2]
            if len(valid) < 2:
                current += 1
                if on_progress:
                    on_progress(current, total, label)
                continue

            v_labels = [str(v[0]) for v in valid]
            v_data   = [v[1] for v in valid]
            tasks.append((var_display, stratum_label, v_labels, v_data))

    # ── Phase 2: run tasks — sequential in-process, or spread across a
    #    process pool for large runs ───────────────────────────────────
    # Every task is fully independent: it reads only its own variable's
    # arrays (built above, never mutated afterward) and writes only its
    # own result — no task reads another task's data or result. The one
    # cross-variable step, BH-FDR, runs later in the caller's own
    # summary-building pass over the *finished* results.csv, not here.
    # _PARALLEL_MIN_TASKS gates out small runs (most projects — this
    # project's own "small-n basic research, 3-15 animals per group"
    # scale is about GROUP size, not variable count, so plenty of runs
    # stay well under this) where spawning a pool would cost more in
    # process-startup overhead than it saves.
    _PARALLEL_MIN_TASKS = 24
    n_cpu = os.cpu_count() or 1
    workers = max_workers if max_workers is not None else max(1, n_cpu - 1)
    use_parallel = parallel and len(tasks) >= _PARALLEL_MIN_TASKS and workers > 1

    def _finish_task(var_display, stratum_label, v_labels, v_data, result):
        """Shared by both paths below: turn one task's (inputs, rich
        result dict) into its results_html + results_csv rows."""
        main, ph, normal, norm_ps, homo, homo_p = (
            result["main"], result["posthoc"], result["normal"],
            result["normality_p"], result["homoscedastic"],
            result["homoscedasticity_p"])
        results_html.append(result)
        # Shapiro p-values persisted as a pipe-joined string so the
        # CSV stays flat; a NaN group is written as "nan" (readable
        # + easy to parse back). The overall bool + Levene p give a
        # quick at-a-glance read; the per-group p list preserves
        # the audit trail.
        norm_p_str = "|".join(
            "nan" if (p is None or (isinstance(p, float) and np.isnan(p)))
            else f"{p:.4g}"
            for p in norm_ps)
        # Sample sizes per group (min / max / total). Downstream
        # plots (bubble = effect × sample size) need `n_total`
        # per row; absent → dropped from the plot entirely.
        _cell_ns = [len(d) for d in v_data]
        # For an UNPAIRED (between-subjects) test, each v_data array is
        # an independent group, so summing cell sizes gives the true
        # total subject count. For a PAIRED (repeated-measures) test,
        # every array holds the SAME subjects measured again at each
        # level, so summing instead multiplies the real subject count
        # by the number of levels. A paired design's own cell sizes
        # are already equal by construction (every level needs the
        # same complete-case subjects), so the first cell's own size
        # IS the true n_total.
        _n_total = int(_cell_ns[0]) if (paired and _cell_ns) else int(sum(_cell_ns))
        results_csv.append({
            "variable":    var_display,
            "stratum":     stratum_label or "all",
            "compare_col": compare_col,
            "n_groups":    len(v_labels),
            "n_total":     _n_total,
            "n_cell_min":  int(min(_cell_ns)) if _cell_ns else 0,
            "n_cell_max":  int(max(_cell_ns)) if _cell_ns else 0,
            "groups":      "|".join(v_labels),
            "test":        main["test"],
            "statistic":   main["statistic"],
            "p_value":     main["p_value"],
            "effect_size":      main["effect_size"],
            "effect_name":      main["effect_name"],
            "effect_size_type": main["effect_name"],
            "ci_low":      main.get("ci_low"),
            "ci_high":     main.get("ci_high"),
            "significant": main["p_value"] < cfg["alpha"],
            "n_posthoc":   len(ph),
            "posthoc_method": ph[0]["posthoc_method"] if ph else "",
            "paired":         bool(paired),
            "subject_col":    subject_col if paired else "",
            "sphericity_note": main.get("sphericity_note", ""),
            # Diagnostic assumption checks
            "normal":              bool(normal),
            "normality_test":      "Shapiro-Wilk",
            "normality_p_pergroup": norm_p_str,
            "homoscedastic":       bool(homo),
            "homoscedasticity_test": ("" if paired
                                            else "Levene"),
            "homoscedasticity_p":  ("" if np.isnan(homo_p)
                                        else f"{homo_p:.4g}"),
        })

    if not use_parallel:
        for var_display, stratum_label, v_labels, v_data in tasks:
            result = _test_one_variable(
                var_display, stratum_label, compare_col, v_labels, v_data,
                paired, subject_col, reference_group, cfg)
            _finish_task(var_display, stratum_label, v_labels, v_data, result)
            current += 1
            label = var_display + (f" [{stratum_label}]" if stratum_label else "")
            if on_progress:
                on_progress(current, total, label)
    else:
        # Results are collected keyed by task index and replayed in
        # that same order below — futures complete in whatever order
        # workers finish them, but results.csv/posthoc.csv stay in the
        # exact same row order the sequential path would have produced
        # (stratum-major, then variable order), so output is byte-for-
        # byte comparable to a sequential run and nothing downstream
        # (tests, diffing two runs) has to special-case which path ran.
        pending = {}
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as ex:
            # Registered/unregistered around the pool's own lifetime so
            # _kill_active_pools (SIGTERM handler + atexit hook, see the
            # top of this file) only ever targets a pool that's actually
            # open — never a stale reference to one already shut down.
            _active_pools.add(ex)
            try:
                futures = {
                    ex.submit(_test_one_variable, var_display, stratum_label,
                                compare_col, v_labels, v_data, paired,
                                subject_col, reference_group, cfg): i
                    for i, (var_display, stratum_label, v_labels, v_data)
                    in enumerate(tasks)
                }
                for fut in concurrent.futures.as_completed(futures):
                    i = futures[fut]
                    pending[i] = fut.result()
                    current += 1
                    if on_progress:
                        var_display, stratum_label, _, _ = tasks[i]
                        label = var_display + (f" [{stratum_label}]"
                                                  if stratum_label else "")
                        on_progress(current, total, label)
            finally:
                _active_pools.discard(ex)
        for i, (var_display, stratum_label, v_labels, v_data) in enumerate(tasks):
            _finish_task(var_display, stratum_label, v_labels, v_data,
                          pending[i])

    results_csv += _disc_rows
    if results_csv:
        pd.DataFrame(results_csv).to_csv(
            os.path.join(output_folder, "results.csv"), index=False
        )

    # Long-format post-hoc detail — one row per pairwise comparison.
    posthoc_rows = []
    for r in results_html:
        for ph_row in r["posthoc"]:
            posthoc_rows.append({
                "variable":    r["variable"],
                "stratum":     r["stratum_label"] or "all",
                "compare_col": r["compare_col"],
                "group_a":     ph_row["group_a"],
                "group_b":     ph_row["group_b"],
                "test":        ph_row["test"],
                "p_value":     ph_row["p_value"],
                "p_adjusted":  ph_row["p_adjusted"],
                "posthoc_method": ph_row.get("posthoc_method", ""),
                "effect_size": ph_row["effect_size"],
                "effect_name": ph_row["effect_name"],
                "ci_low":      ph_row.get("ci_low"),
                "ci_high":     ph_row.get("ci_high"),
                "significant": ph_row["significant"],
            })
    posthoc_rows += _disc_posthoc
    if posthoc_rows:
        pd.DataFrame(posthoc_rows).to_csv(
            os.path.join(output_folder, "posthoc.csv"), index=False
        )
