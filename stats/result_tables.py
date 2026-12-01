"""
The results every VisoSuite report and workbook share, written from the
models that actually ran:

  * methods_text: the methods paragraph, naming each test that produced a
    row of stats_summary.csv, so it never describes a model that did not
    run;
  * descriptives: mean ± SD and n of each measurement per level of each
    factor, from the preprocessed table (dispersion is always SD);
  * add_sensitivity: for every test, its effect and the smallest effect it
    could detect with 80 % power at its own degrees of freedom, both as
    Cohen's f so that every effect-size type is on one scale;
  * results_table_html: the compact results table of the report;
  * write_workbook: Statistics.xlsx (results, descriptives, pairwise
    comparisons, measurements not analysed, methods and settings).

Byte-identical in every VisoSuite app.
"""
from __future__ import annotations

import html as _html
import math
import os

import numpy as np
import pandas as pd

ALPHA = 0.05
POWER = 0.80

_INTERACTION = (" x ", " × ", ":")


# ── Small helpers ────────────────────────────────────────────────────────────
def _num(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return np.nan
    return v if np.isfinite(v) else np.nan


def _text(row, *names):
    for name in names:
        v = row.get(name) if hasattr(row, "get") else None
        if v is not None and not (isinstance(v, float) and np.isnan(v)) \
                and str(v).strip() not in ("", "nan", "None"):
            return str(v)
    return ""


def _col(df, name):
    if name in df.columns:
        return df[name].astype(str).fillna("")
    return pd.Series([""] * len(df), index=df.index)


def _fmt(v, digits=3):
    v = _num(v)
    if not np.isfinite(v):
        return ""
    if v == 0:
        return "0"
    mag = math.floor(math.log10(abs(v)))
    decimals = max(0, digits - 1 - mag)
    return f"{v:.{decimals}f}"


def _fmt_df(v):
    v = _num(v)
    if not np.isfinite(v):
        return ""
    return f"{v:.0f}" if abs(v - round(v)) < 1e-6 else f"{v:.1f}"


def _fmt_p(v):
    v = _num(v)
    if not np.isfinite(v):
        return ""
    return "< 0.001" if v < 0.001 else f"{v:.3f}"


# ── Factors and the methods paragraph ───────────────────────────────────────
def factor_terms(summary: pd.DataFrame) -> list:
    """The factors tested, in the order they first appear: main-effect
    terms, with a coefficient's level ("Genotype = KO") reduced to its
    factor."""
    out = []
    for term in _col(summary, "term"):
        term = term.strip()
        if not term or any(s in term for s in _INTERACTION):
            continue
        term = term.split(" = ")[0].strip()
        if term and term not in out:
            out.append(term)
    return out


def _kinds(summary: pd.DataFrame) -> pd.Series:
    """What produced each row: "mixed", "nested", "nway", "art" or the
    test's own name."""
    test = _col(summary, "test")
    mode = _col(summary, "mode").str.lower()
    kind = test.copy()
    kind[mode.str.contains("random intercept per", regex=False)
         | test.str.contains("mixed model", regex=False)] = "mixed"
    kind[mode.str.contains("nested", regex=False)
         | (mode == "mixed-effects (random intercept)")] = "nested"
    kind[(test == "F") & (mode == "parametric")] = "nway"
    kind[(mode == "art") | test.str.contains("ART", regex=False)] = "art"
    kind[test.str.contains("GEE", regex=False)
         | test.str.contains("Firth", regex=False)] = "discrete"
    kind[test.str.contains("Cox", regex=False)] = "cox"
    return kind


def methods_text(summary: pd.DataFrame, subject_word: str = "subject") -> str:
    """The methods paragraph for the tests in *summary* (plain text)."""
    if summary is None or summary.empty:
        return ""
    kind = _kinds(summary)
    counts = kind.value_counts()
    parts = []

    def n_tests(k):
        n = int(counts.get(k, 0))
        return f"{n} test" + ("" if n == 1 else "s")

    if counts.get("mixed", 0):
        parts.append(
            f"Repeated measures were tested with a linear mixed model with "
            f"a random intercept per {subject_word} (REML): one F test per "
            f"factor and interaction, with denominator degrees of freedom by "
            f"containment, and partial η² as the effect size; a missing "
            f"value does not remove the {subject_word} from the test "
            f"({n_tests('mixed')}).")
    if counts.get("nested", 0):
        parts.append(
            f"Nested data were tested with a linear mixed model with a "
            f"random intercept for the grouping unit (and for each "
            f"{subject_word} within it when the {subject_word} was measured "
            f"repeatedly): one F test per factor and interaction, with "
            f"denominator degrees of freedom by containment (factors "
            f"constant within the unit tested between units), and partial "
            f"η² as the effect size ({n_tests('nested')}).")
    if counts.get("nway", 0) or counts.get("art", 0):
        text = ("Factorial designs between subjects were tested with an "
                "N-way ANOVA (Type II sums of squares)")
        if counts.get("art", 0):
            text += (", or with the Aligned Rank Transform where cells "
                     "were not normal")
        n = int(counts.get("nway", 0) + counts.get("art", 0))
        parts.append(text + f" ({n} test{'' if n == 1 else 's'}).")
    if counts.get("discrete", 0):
        parts.append(
            f"Binary outcomes were tested with a logistic and counts with a "
            f"Poisson generalised estimating equation, with each "
            f"{subject_word} as a cluster and a bias-reduced (Mancl-DeRouen) "
            f"covariance; Wald F tests with the number of "
            f"{subject_word}s minus one as denominator degrees of freedom; "
            f"under complete separation, Firth-penalised logistic regression; "
            f"counts with a Pearson dispersion above 1.5 were refitted as a "
            f"negative binomial; effects as odds or rate ratios "
            f"({n_tests('discrete')}).")
    if counts.get("cox", 0):
        parts.append(
            f"Latencies and times to an event were tested with a Cox "
            f"proportional-hazards model, an observation without the event "
            f"being censored at the end of its trial or stage, with a "
            f"robust covariance by {subject_word}; effects as hazard ratios, "
            f"with the proportional-hazards assumption checked on the "
            f"Schoenfeld residuals ({n_tests('cox')}).")
    single = [(k, int(v)) for k, v in counts.items()
              if k not in ("mixed", "nested", "nway", "art", "discrete",
                           "cox", "", "nan")]
    if single:
        listing = ", ".join(f"{k} ({v})" for k, v in single)
        parts.append(
            f"Single-factor comparisons used {listing}, each chosen for its "
            f"measurement from the group sizes, normality (Shapiro-Wilk) and "
            f"equality of variances (Levene).")
    if ("caution" in summary.columns
            and summary["caution"].fillna("").astype(str).str.strip()
            .ne("").any()):
        parts.append(
            f"Results based on a cluster-robust covariance with fewer than "
            f"10 {subject_word}s are flagged, since that covariance can "
            f"understate the uncertainty.")
    if "role" in summary.columns and _col(summary, "role").eq(
            "primary").any():
        roles = summary.drop_duplicates("variable")["role"].astype(str)
        n_primary = int((roles == "primary").sum())
        parts.append(
            f"{n_primary} measure{' was' if n_primary == 1 else 's were'} "
            f"declared primary before the analysis; primary and "
            f"exploratory measures were corrected for multiple testing "
            f"separately.")
    parts.append(
        "P-values were corrected across measurements within each term with "
        "the Benjamini-Hochberg false discovery rate (q-values), and pairwise "
        "comparisons were Holm-corrected within each family. Dispersion is "
        "reported as SD.")
    return " ".join(parts)


# ── Descriptives ────────────────────────────────────────────────────────────
def _value_columns(var, pre: pd.DataFrame) -> list:
    """The preprocessed columns behind a measurement: itself, or the levels
    of a repeated-measures family named after it ({level}_{var})."""
    if var in pre.columns:
        return [var]
    return [c for c in pre.columns if str(c).endswith("_" + str(var))]


def descriptives(summary: pd.DataFrame, pre: pd.DataFrame,
                 factors=None) -> pd.DataFrame:
    """Mean ± SD (ddof 1) and n of each measurement per level of each
    factor that is a column of *pre*. A family is summarised by each
    animal's mean over its levels, which is what its between-group main
    effect compares."""
    cols = ["variable", "factor", "level", "n", "mean", "sd"]
    if summary is None or summary.empty or pre is None or pre.empty:
        return pd.DataFrame(columns=cols)
    factors = [f for f in (factors or factor_terms(summary))
               if f in pre.columns]
    rows = []
    for var in dict.fromkeys(_col(summary, "variable")):
        vcols = _value_columns(var, pre)
        if not vcols:
            continue
        values = pre[vcols].apply(pd.to_numeric, errors="coerce")
        values = values.mean(axis=1, skipna=True)
        for fac in factors:
            for level, idx in pre.groupby(pre[fac].astype(str)).groups.items():
                v = values.loc[idx].dropna()
                if v.empty:
                    continue
                rows.append({"variable": var, "factor": fac, "level": level,
                             "n": int(v.size), "mean": float(v.mean()),
                             "sd": (float(v.std(ddof=1)) if v.size > 1
                                    else np.nan)})
    return pd.DataFrame(rows, columns=cols)


def constant_reason(df, variable, columns=None):
    """The reason written for a measurement without variation, naming its
    value: every value equal is a result in itself (no difference to
    test), not a missing one. *columns* are the measurement's columns
    (a family's levels); otherwise the column itself, or the columns
    ending in "_{variable}"."""
    name = str(variable).split(" (")[0]
    cols = [c for c in (columns or []) if c in df.columns]
    if not cols:
        cols = ([name] if name in df.columns else
                [c for c in df.columns if str(c).endswith("_" + name)])
    if not cols:
        return ""
    values = pd.to_numeric(df[cols].stack(), errors="coerce").dropna()
    if values.empty or values.nunique() != 1:
        return ""
    v = float(values.iloc[0])
    text = str(int(v)) if v == int(v) else f"{v:.4g}"
    return (f"Every value is {text}, in every group and level, so there is "
            f"no difference to test.")


# ── Sensitivity ──────────────────────────────────────────────────────────────
def effect_to_f(value, kind) -> float:
    """An effect size as Cohen's f: η², ε² and partial η² through
    sqrt(η² / (1 - η²)); a standardised difference (d, dz, g, β) as d / 2;
    r through r / sqrt(1 - r²); an odds ratio through the logistic
    conversion d = |ln OR| · sqrt(3) / π (Chinn 2000), then d / 2. Rate and
    hazard ratios have no accepted conversion and stay blank."""
    v = abs(_num(value))
    if not np.isfinite(v):
        return np.nan
    k = str(kind or "").lower()
    if "odds ratio" in k:
        return (abs(math.log(v)) * math.sqrt(3) / math.pi / 2
                if v > 0 else np.nan)
    if "ratio" in k:
        return np.nan
    if "η" in k or "eta" in k or "ε" in k or "epsilon" in k:
        return math.sqrt(v / (1 - v)) if v < 1 else np.nan
    if k.strip() == "r" or k.startswith("r ") or "rank" in k:
        return v / math.sqrt(1 - v * v) if v < 1 else np.nan
    if ("d" in k.split() or "cohen" in k or "hedges" in k or "β" in k
            or "standardi" in k or k.strip() in ("dz", "g")):
        return v / 2
    return np.nan


def detectable_f(df1, df2, alpha: float = ALPHA, power: float = POWER):
    """The smallest Cohen's f an F test with (df1, df2) degrees of freedom
    detects with *power* at *alpha* (noncentrality λ = f² · (df1 + df2 +
    1)); approximate for a repeated-measures test."""
    from scipy import optimize, stats
    df1, df2 = _num(df1), _num(df2)
    if not (np.isfinite(df1) and np.isfinite(df2)) or df1 < 1 or df2 < 1:
        return np.nan
    crit = stats.f.ppf(1 - alpha, df1, df2)

    def gap(lam):
        return stats.ncf.sf(crit, df1, df2, lam) - power
    hi = 10.0
    while gap(hi) < 0 and hi < 1e6:
        hi *= 4
    if gap(hi) < 0:
        return np.nan
    lam = optimize.brentq(gap, 1e-9, hi)
    return math.sqrt(lam / (df1 + df2 + 1))


def _dfs(row):
    df1, df2 = _num(row.get("df1")), _num(row.get("df2"))
    if np.isfinite(df1) and np.isfinite(df2):
        return df1, df2
    n = _num(row.get("n_total"))
    k = _num(row.get("n_groups"))
    k = k if np.isfinite(k) and k >= 2 else 2
    if not np.isfinite(n):
        return np.nan, np.nan
    return k - 1, n - k


def add_sensitivity(summary: pd.DataFrame, alpha: float = ALPHA,
                    power: float = POWER) -> pd.DataFrame:
    """*summary* with effect_f (the effect as Cohen's f) and
    detectable_f_80 (the smallest f the test detects with 80 % power at
    its own degrees of freedom): a non-significant result whose
    detectable effect is large says the study could not have seen a
    moderate effect, not that there is none."""
    out = summary.copy()
    if out.empty:
        out["effect_f"] = []
        out["detectable_f_80"] = []
        return out
    eff, det = [], []
    for _i, row in out.iterrows():
        kind = _text(row, "effect_name", "effect_size_type")
        eff.append(effect_to_f(row.get("effect_size"), kind))
        df1, df2 = _dfs(row)
        det.append(detectable_f(df1, df2, alpha, power))
    out["effect_f"] = np.round(eff, 4)
    out["detectable_f_80"] = np.round(det, 4)
    return out


# ── The compact results table ───────────────────────────────────────────────
def _statistic(row):
    test = _text(row, "test")
    stat = _num(row.get("statistic", row.get("F")))
    if not np.isfinite(stat):
        return ""
    df1, df2 = _num(row.get("df1")), _num(row.get("df2"))
    if test.startswith("F") or "ANOVA" in test or "ART" in test:
        if np.isfinite(df1) and np.isfinite(df2):
            return f"F({_fmt_df(df1)}, {_fmt_df(df2)}) = {_fmt(stat)}"
        return f"F = {_fmt(stat)}"
    return _fmt(stat)


def _effect(row):
    v = _num(row.get("effect_size"))
    if not np.isfinite(v):
        return ""
    lo, hi = _num(row.get("ci_low")), _num(row.get("ci_high"))
    kind = _text(row, "effect_name", "effect_size_type")
    text = _fmt(v)
    if np.isfinite(lo) and np.isfinite(hi):
        text += f" [{_fmt(lo)}, {_fmt(hi)}]"
    return f"{text} {kind}".strip()


def results_rows(summary: pd.DataFrame, desc: pd.DataFrame = None,
                 alpha: float = ALPHA) -> pd.DataFrame:
    """One row per test: measurement, term, test, statistic, p, q, effect
    with its interval, and the group means of the term's factor."""
    rows = []
    for _i, r in summary.iterrows():
        var, term = _text(r, "variable"), _text(r, "term")
        means = ""
        if desc is not None and not desc.empty and term:
            d = desc[(desc["variable"] == var) & (desc["factor"] == term)]
            means = " · ".join(
                f"{lv} {_fmt(m)} ± {_fmt(s) or '–'} ({int(n)})"
                for lv, m, s, n in zip(d["level"], d["mean"], d["sd"],
                                       d["n"]))
        q = _num(r.get("p_value_fdr_bh"))
        notes = []
        if _text(r, "residual_check").startswith("residuals not normal"):
            notes.append("residuals not normal")
        if _text(r, "ph_check").startswith("hazards may not"):
            notes.append("hazards may not be proportional")
        if _text(r, "caution"):
            notes.append(_text(r, "caution").split(":")[0])
        rows.append({
            "Measurement": var, "Role": _text(r, "role"),
            "Stratum": _text(r, "stratum"),
            "Term": term, "Test": _text(r, "test") or _text(r, "mode"),
            "Statistic": _statistic(r), "p": _fmt_p(r.get("p_value")),
            "q (FDR)": _fmt_p(q), "Effect [CI]": _effect(r),
            "Mean ± SD (n) by group": means,
            "Notes": "; ".join(notes),
            "_q": q if np.isfinite(q) else _num(r.get("p_value")),
            "_sig": bool(np.isfinite(q) and q < alpha)})
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    if out["Stratum"].isin(["", "all"]).all():
        out = out.drop(columns=["Stratum"])
    for col in ("Mean ± SD (n) by group", "Notes", "Role"):
        if (out[col] == "").all():
            out = out.drop(columns=[col])
    keys = ["_q"]
    if "Role" in out.columns:
        out["_primary"] = out["Role"] != "primary"
        keys = ["_primary", "_q"]
    out = out.sort_values(keys, na_position="last", kind="stable")
    return out.drop(columns=[c for c in ("_primary",) if c in out])


_TABLE_CSS = """<style>
.res-scroll{max-height:520px;overflow:auto;border:1px solid #E3E6EA;
 border-radius:8px}
.res-table{width:100%;border-collapse:collapse;font-size:13px}
.res-table th{position:sticky;top:0;background:#F6F7F9;text-align:left;
 font-weight:700;color:#4A5563;padding:7px 10px;border-bottom:1px solid #D9DDE3}
.res-table td{padding:6px 10px;border-bottom:1px solid #EEF0F3;
 vertical-align:top}
.res-table td.var{font-family:"SF Mono",Menlo,Consolas,monospace;
 font-size:12px;white-space:nowrap}
.res-table td.num{white-space:nowrap}
.res-table tr.sig td{font-weight:600}
</style>"""


def results_table_html(summary: pd.DataFrame, preprocessed_path=None,
                       alpha: float = ALPHA, factors=None) -> str:
    """The report's Results section: the compact table, significant rows
    (q < alpha) in bold, sorted by q."""
    if summary is None or summary.empty:
        return ""
    pre = None
    if preprocessed_path and os.path.isfile(str(preprocessed_path)):
        try:
            pre = pd.read_csv(preprocessed_path)
        except Exception:                               # noqa: BLE001
            pre = None
    desc = descriptives(summary, pre, factors) if pre is not None else None
    table = results_rows(summary, desc, alpha)
    if table.empty:
        return ""
    shown = [c for c in table.columns if not c.startswith("_")]
    esc = _html.escape
    head = "".join(f"<th>{esc(c)}</th>" for c in shown)
    body = []
    for _i, r in table.iterrows():
        cells = "".join(
            f"<td class='var'>{esc(str(r[c]))}</td>" if c == "Measurement"
            else f"<td class='num'>{esc(str(r[c]))}</td>"
            if c in ("Statistic", "p", "q (FDR)")
            else f"<td>{esc(str(r[c]))}</td>" for c in shown)
        body.append(f"<tr class='{'sig' if r['_sig'] else ''}'>{cells}</tr>")
    return (_TABLE_CSS
            + "<section><h2>Results</h2><p class='muted'>Every test, sorted "
              "by q; in bold, those that survive the false discovery rate "
              f"(q &lt; {alpha:g}). Group means are mean ± SD (n). The full "
              "audit is in stats_summary.csv and Statistics.xlsx.</p>"
              "<div class='res-scroll'><table class='res-table'>"
              f"<thead><tr>{head}</tr></thead><tbody>{''.join(body)}</tbody>"
              "</table></div></section>")


# ── The statistics workbook ─────────────────────────────────────────────────
_SE_COLUMNS = ("std_error", "se", "stderr", "sem", "bse")


def write_workbook(path, summary: pd.DataFrame, posthoc=None,
                   preprocessed_path=None, not_analysed=None,
                   settings=None, subject_word: str = "subject",
                   alpha: float = ALPHA) -> str:
    """Statistics.xlsx: Results, Descriptives, Pairwise, Not analysed and
    Methods sheets. Dispersion is SD only: no standard-error column is
    written. Returns the path."""
    pre = None
    if preprocessed_path and os.path.isfile(str(preprocessed_path)):
        try:
            pre = pd.read_csv(preprocessed_path)
        except Exception:                               # noqa: BLE001
            pre = None
    summary = (summary.reset_index(drop=True) if summary is not None
               else pd.DataFrame())
    desc = descriptives(summary, pre)
    table = results_rows(summary, desc, alpha) if not summary.empty \
        else pd.DataFrame()
    sens = add_sensitivity(summary) if not summary.empty else summary
    if not table.empty:
        table = table.drop(columns=[c for c in table.columns
                                    if c.startswith("_")])
        table["n"] = [_num(v) for v in summary.loc[table.index, "n_total"]] \
            if "n_total" in summary.columns else np.nan
        table["Effect as f"] = sens.loc[table.index, "effect_f"].values
        table["Detectable f (80 % power)"] = \
            sens.loc[table.index, "detectable_f_80"].values
    sheets = {"Results": table,
              "Descriptives": desc.round(4) if not desc.empty else desc}
    if posthoc is not None and len(posthoc):
        ph = posthoc.drop(columns=[c for c in posthoc.columns
                                   if str(c).lower() in _SE_COLUMNS])
        sheets["Pairwise"] = ph
    if not_analysed is not None and len(not_analysed):
        sheets["Not analysed"] = not_analysed
    methods = [{"Item": "Methods",
                "Value": methods_text(summary, subject_word)}]
    for k, v in (settings or {}).items():
        methods.append({"Item": str(k), "Value": str(v)})
    sheets["Methods"] = pd.DataFrame(methods)

    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with pd.ExcelWriter(path, engine="openpyxl") as xw:
        for name, df in sheets.items():
            (df if df is not None and len(df.columns)
             else pd.DataFrame({"": []})).to_excel(xw, sheet_name=name,
                                                    index=False)
            ws = xw.sheets[name]
            ws.freeze_panes = "A2"
            for cell in ws[1]:
                cell.font = cell.font.copy(bold=True)
            for col in ws.columns:
                width = max((len(str(c.value)) for c in col
                             if c.value is not None), default=8)
                ws.column_dimensions[col[0].column_letter].width = \
                    min(max(10, width + 2), 70)
    return path


def write_stats_workbook(stats_dir, settings=None,
                         subject_word: str = "subject",
                         alpha: float = ALPHA):
    """Statistics.xlsx in *stats_dir*, from the stats_summary.csv,
    posthoc.csv, preprocessed.csv and not_analysed.csv found there.
    Returns its path, or None when there is no summary to write."""
    def _read(name):
        path = os.path.join(stats_dir, name)
        try:
            return pd.read_csv(path) if os.path.isfile(path) else None
        except Exception:                               # noqa: BLE001
            return None
    summary = _read("stats_summary.csv")
    if summary is None or summary.empty:
        return None
    flat = {}
    for key, value in (settings or {}).items():
        if isinstance(value, dict):
            for k, v in value.items():
                flat[f"{key}.{k}"] = v
        elif not isinstance(value, (list, tuple)) or len(value) < 20:
            flat[key] = value
    return write_workbook(os.path.join(stats_dir, "Statistics.xlsx"),
                          summary, _read("posthoc.csv"),
                          os.path.join(stats_dir, "preprocessed.csv"),
                          _read("not_analysed.csv"), flat, subject_word,
                          alpha)
