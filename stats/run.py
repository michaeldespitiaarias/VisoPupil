"""
Analysis orchestration: design in, results out.

This is the piece that turns the wizard's answers into a run. It decides
which of the five analysis modules handles a given design, calls it, and
then adds the one thing none of them can add for themselves — a
multiple-comparison correction across every variable tested, which by
definition needs all of them finished first.

WHY THE DISPATCH LIVES HERE
---------------------------
The five modules each cover one shape of design and share a results schema
but not an interface: some take a single compare column, others a list;
the repeated-measures ones need a subject column; the nested one needs a
random effect. Scattering that mapping through the GUI would put a
statistical decision inside a button handler, where it cannot be tested
without a display. Keeping it here means the routing rule is a function
that takes a description of a design and can be checked against every
combination directly.

    design      factors                    module
    ---------   ------------------------   -----------------------------
    between     1                          hypothesis_contrast
    between     2-3                        nway_anova
    within      1-3                        repeated_mixed (default);
                                           hypothesis_contrast (paired) or
                                           rm_anova_nway (complete cases)
    mixed       >=1 between + >=1 within   repeated_mixed (default);
                                           mixed_anova (complete cases)
    nested      1+ fixed + random          mixed_effects

The module is identical in every VisoSuite application; what differs
between them (the level column of stats_summary.csv) is read from
helpers/app_profile.py.
"""
from __future__ import annotations

import contextlib
import io
import os
import re
import sys

import numpy as np
import pandas as pd

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from hypothesis_contrast import process_hypothesis_contrast  # noqa: E402
from mixed_anova import process_mixed_anova                  # noqa: E402
from mixed_effects import process_mixed_effects              # noqa: E402
from nway_anova import process_nway_anova                    # noqa: E402
from repeated_mixed import process_repeated_mixed            # noqa: E402
from result_tables import add_sensitivity                    # noqa: E402
from rm_anova_nway import process_rm_anova_nway              # noqa: E402

_HELPERS = os.path.join(os.path.dirname(_HERE), "helpers")
if _HELPERS not in sys.path:
    sys.path.insert(0, _HELPERS)
from app_profile import LEVEL_COLUMN, level_of, measure_base  # noqa: E402


def measure_role(variable, primary) -> str:
    """"primary" when *variable* (a column, a family or a trial-level
    model named "{metric} ({kind})") belongs to a measure listed in
    *primary*, else "exploratory"."""
    name = str(variable).split(" (")[0]
    names = {name, measure_base(name)}
    return "primary" if names & set(primary or ()) else "exploratory"

MAX_FACTORS = 3


class DesignError(ValueError):
    """A design the engine cannot analyse. Carries a message written for
    the person who chose it, not for the caller."""


def choose_module(design, compare_cols, within_cols, random_col=None,
                  model="mixed"):
    """Name the module that handles this design, or raise DesignError with
    a reason. Returns the module's own name as a string so callers and
    tests can assert on the routing without executing anything.

    *model* decides the repeated measures (Within and Mixed designs):
    "mixed", the default, fits a mixed model with a random intercept per
    sample (repeated_mixed), which keeps a sample missing one value;
    "anova" runs the complete-case tests (paired test, repeated-measures or
    mixed ANOVA), which leave such a sample out."""
    compare_cols = list(compare_cols or [])
    within_cols = list(within_cols or [])
    n = len(compare_cols) + len(within_cols)

    if n == 0:
        raise DesignError("No factor was chosen, so there is nothing to "
                          "compare.")
    if n > MAX_FACTORS:
        raise DesignError(
            f"{n} factors were chosen. The analysis modules go up to "
            f"{MAX_FACTORS}-way designs.")

    if design == "between":
        if within_cols:
            raise DesignError("A between-subjects design cannot carry "
                              "within-subject factors.")
        return "hypothesis_contrast" if n == 1 else "nway_anova"

    if design == "within":
        if compare_cols and within_cols:
            raise DesignError("A within-subjects design has all its factors "
                              "on the within side.")
        if model == "mixed":
            return "repeated_mixed"
        return "hypothesis_contrast" if n == 1 else "rm_anova_nway"

    if design == "mixed":
        if not compare_cols or not within_cols:
            raise DesignError(
                "A mixed design needs at least one factor that varies "
                "between samples and at least one that varies within them.")
        overlap = set(compare_cols) & set(within_cols)
        if overlap:
            raise DesignError(
                f"'{sorted(overlap)[0]}' is on both sides of a mixed "
                "design. A column varies either between samples or within "
                "them, not both.")
        return "repeated_mixed" if model == "mixed" else "mixed_anova"

    if design == "nested":
        if not random_col:
            raise DesignError("A nested design needs a random-effect "
                              "column.")
        if random_col in compare_cols + within_cols:
            raise DesignError(
                f"'{random_col}' is both the random effect and a factor. "
                "The random effect models variability between groups; it "
                "cannot also be a group being compared.")
        return "mixed_effects"

    raise DesignError(f"Unknown design type '{design}'.")


def run_analysis(preprocessed_path, output_folder, design, compare_cols,
                 within_cols=None, stratify_col=None, subject_col=None,
                 random_col=None, reference_group=None, config=None,
                 selected_variables=None, on_progress=None, model="mixed"):
    """Route the design to its module and run it. Writes results.csv and
    posthoc.csv into *output_folder*, the schema every module shares.

    *selected_variables* is the list of measurement columns to test, and
    passing it is not optional in practice. Left as None, every vendored
    module falls back to its own get_measure_columns, which identifies
    measurements by matching VisoTrace's name patterns ("_erg_", "_vep_",
    "avoidance_index", ...). On a table VisoStats was built to accept —
    one whose columns are named by whoever ran the assay — that matches
    nothing, the run finds no variables, and it fails with "no variable
    was tested" on data that is perfectly fine. Callers pass the content
    classifier's measure list, which is the whole reason that classifier
    exists.

    Returns the module name that ran, so the caller can record which route
    produced the numbers — the same auditability the modules give per row.
    """
    within_cols = list(within_cols or [])
    compare_cols = list(compare_cols or [])
    module = choose_module(design, compare_cols, within_cols, random_col,
                           model)
    strat = [stratify_col] if stratify_col else None
    common = dict(preprocessed_path=preprocessed_path,
                  output_folder=output_folder,
                  stratify_cols=strat, on_progress=on_progress,
                  config=config, selected_variables=selected_variables)
    # The modules report a variable they could not test only by printing
    # it; keep those lines (still printed, so the log has them) to say
    # why in not_analysed.csv.
    log = _Tee(sys.stdout)
    with contextlib.redirect_stdout(log):
        _dispatch(module, design, compare_cols, within_cols, subject_col,
                  random_col, reference_group, common)
    record_not_analysed(preprocessed_path, output_folder, selected_variables,
                        stratify_col, log.getvalue())
    return module


@contextlib.contextmanager
def capture_output():
    """Collect what is printed inside the block, still printing it. Wrap
    every test of one run in it, family tests included, and pass the text
    to record_not_analysed."""
    log = _Tee(sys.stdout)
    with contextlib.redirect_stdout(log):
        yield log


class _Tee(io.StringIO):
    """Collects what is printed while still passing it through."""

    def __init__(self, stream):
        super().__init__()
        self._stream = stream

    def write(self, text):
        try:
            self._stream.write(text)
        except Exception:                                # noqa: BLE001
            pass
        return super().write(text)


def _dispatch(module, design, compare_cols, within_cols, subject_col,
              random_col, reference_group, common):
    if module == "hypothesis_contrast":
        paired = (design == "within")
        process_hypothesis_contrast(
            compare_col=(within_cols or compare_cols)[0],
            paired=paired,
            subject_col=subject_col if paired else None,
            reference_group=reference_group, **common)
    elif module == "nway_anova":
        process_nway_anova(compare_cols=compare_cols, **common)
    elif module == "rm_anova_nway":
        process_rm_anova_nway(within_cols=within_cols,
                              subject_col=subject_col, **common)
    elif module == "mixed_anova":
        process_mixed_anova(between_cols=compare_cols,
                            within_cols=within_cols,
                            subject_col=subject_col, **common)
    elif module == "repeated_mixed":
        process_repeated_mixed(between_cols=compare_cols,
                               within_cols=within_cols,
                               subject_col=subject_col, **common)
    elif module == "mixed_effects":
        process_mixed_effects(fixed_cols=compare_cols + within_cols,
                              random_col=random_col, **common)


NOT_ANALYSED = "not_analysed.csv"
# Printed after each family test, so the lines before it (whose engine
# names the variable only as "value") can be told apart per family.
FAMILY_DONE = "  [family done] "


def clear_previous_results(output_folder):
    """Remove what an earlier run left in *output_folder* that this run
    appends to or reads back (results.csv, posthoc.csv, not_analysed.csv),
    so running again never piles one run's rows on top of the last."""
    for name in ("results.csv", "posthoc.csv", NOT_ANALYSED):
        path = os.path.join(output_folder, name)
        if os.path.isfile(path):
            os.remove(path)


def family_progress_marker(_done, _total, name):
    """on_progress for a family engine: marks where each family ends in
    the captured output (see _family_failure)."""
    print(f"{FAMILY_DONE}'{name}'")


def record_not_analysed(preprocessed_path, output_folder, selected_variables,
                        stratify_col=None, log_text="", families=None,
                        untested_reason=None):
    """Write not_analysed.csv: every requested measurement (and, when the
    run is split, every stratum of it) that produced no result, with the
    reason. A variable that silently disappears from a report reads as a
    variable that showed nothing, which is a different conclusion.

    *families* are the column groups tested together as one repeated-
    measures family ({"name", "columns"} or {"name", "vars"}); each is
    reported under its name, the variable its results carry.
    *untested_reason*, when given, is why the plain measurements were not
    tested at all (a run made of family tests only).

    Returns the rows written; the file is removed when there are none, so
    a stale one from an earlier run never survives."""
    path = os.path.join(output_folder, NOT_ANALYSED)
    try:
        df = pd.read_csv(preprocessed_path)
    except Exception:                                    # noqa: BLE001
        return []
    try:
        res = pd.read_csv(os.path.join(output_folder, "results.csv"))
    except Exception:                                    # noqa: BLE001
        res = pd.DataFrame(columns=["variable"])
    wanted = [v for v in (selected_variables or []) if v in df.columns]
    fam_cols = {}
    for fam in families or []:
        cols = [c for c in (fam.get("columns") or fam.get("vars") or [])
                if c in df.columns]
        if fam.get("name") and cols and fam["name"] not in wanted:
            fam_cols[fam["name"]] = cols
    tested = res.get("variable", pd.Series(dtype=str)).astype(str)
    strata = (sorted({str(x) for x in res["stratum"].dropna()})
              if stratify_col and "stratum" in res else [])
    try:
        from preprocessing import drop_degenerate_measures
        _kept, degenerate = drop_degenerate_measures(
            df, wanted + [c for cols in fam_cols.values() for c in cols],
            max_nan_frac=0.90)
    except Exception:                                    # noqa: BLE001
        degenerate = {}

    rows = []
    for var in wanted + list(fam_cols):
        cols = fam_cols.get(var)
        mine = res[tested == var]
        if (mine.empty and cols
                and not all(c in degenerate for c in cols)
                and _flat_series(df, cols)):
            rows.append({"variable": var, "stratum": "",
                         "reason": "Every sample has the same value at every "
                                   "level of the series, so there is nothing "
                                   "to compare across it."})
            continue
        if mine.empty:
            reason = (untested_reason if untested_reason and cols is None
                      else _reason(var, None, degenerate, log_text, cols))
            rows.append({"variable": var, "stratum": "", "reason": reason})
            continue
        if strata:
            seen = {str(x) for x in mine["stratum"].dropna()}
            for st in strata:
                if st not in seen:
                    rows.append({"variable": var, "stratum": st,
                                 "reason": _reason(var, st, degenerate,
                                                   log_text, cols)})
    from result_tables import constant_reason
    for row in rows:
        if ("do not vary" in row["reason"]
                or "every value is the same" in row["reason"]):
            row["reason"] = (constant_reason(df, row["variable"],
                                             fam_cols.get(row["variable"]))
                             or row["reason"])
    if rows:
        pd.DataFrame(rows, columns=["variable", "stratum", "reason"]).to_csv(
            path, index=False)
    elif os.path.exists(path):
        os.remove(path)
    return rows


def _family_failure(name, log_text):
    """What the engine printed while testing family *name*, or None."""
    segment = []
    for line in log_text.splitlines():
        if line.startswith(FAMILY_DONE):
            if line[len(FAMILY_DONE):].strip("'") == name:
                break
            segment = []
        else:
            segment.append(line)
    else:
        return None
    for line in segment:
        m = re.search(r"(?:failed|skipped '[^']*'): (.*)", line)
        if m:
            return m.group(1).strip()
    return None


def _flat_series(df, columns):
    """True when every sample has one value at every level of the series,
    so a repeated-measures model has nothing to compare."""
    block = df[columns].apply(pd.to_numeric, errors="coerce")
    spread = block.max(axis=1) - block.min(axis=1)
    return bool(spread.notna().any()) and float(spread.max()) == 0.0


def _reason(var, stratum, degenerate, log_text, columns=None):
    """Why *var* has no result: the module's own message when it gave
    one, otherwise what the data itself shows. A family (*columns* set)
    counts as missing or constant only when every one of its columns
    is."""
    if columns:
        why = _family_failure(var, log_text)
        if why:
            return f"The test failed: {why}"
    for line in log_text.splitlines():
        m = re.search(re.escape(f"] {var} [") + r"(.*?)\] .*?failed: (.*)",
                      line)
        if m and (stratum is None or m.group(1) in (stratum, "None")):
            return f"The test failed: {m.group(2).strip()}"
    keys = columns or [var]
    if all(k in degenerate for k in keys):
        why = degenerate[keys[0]]
        if "NaN fraction" in why:
            return "More than 90 % of its values are missing."
        return "Its values do not vary, so there is nothing to test."
    if stratum:
        return "Too few values in this stratum to run the test."
    return "Too few values per group to run the test."


def bh_fdr(pvalues):
    """Benjamini-Hochberg adjusted p-values, in the input's own order.

    NaNs are carried through untouched rather than treated as 1.0: a
    variable whose test could not run has no p-value to correct, and
    feeding it in as a real one would inflate the number of comparisons and
    make every other variable's q-value more conservative than it should
    be.
    """
    p = np.asarray(pvalues, dtype=float)
    out = np.full(p.shape, np.nan)
    ok = ~np.isnan(p)
    n = int(ok.sum())
    if n == 0:
        return out

    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx], kind="mergesort")]
    ranked = p[order] * n / np.arange(1, n + 1)
    # Enforce monotonicity from the largest p downwards, so a q-value can
    # never be smaller than that of a larger p-value.
    ranked = np.minimum.accumulate(ranked[::-1])[::-1]
    out[order] = np.clip(ranked, 0.0, 1.0)
    return out


def _magnitude(effect_size, effect_name):
    """Cohen's small/medium/large bucket for one effect size, using the
    threshold set that matches its own type — eta-family measures
    (eta-squared, epsilon-squared, omega-squared, partial eta-squared) are
    on a 0-1 variance-explained scale and use Cohen's (1988) 0.01/0.06/0.14
    cutoffs; a correlation r uses 0.1/0.3/0.5; everything else (Cohen's d
    and its relatives) uses 0.2/0.5/0.8. Ported from VisoTrace's own
    classification, which the same convention justifies regardless of the
    domain the effect size was measured in.
    """
    try:
        ae = abs(float(effect_size))
    except (TypeError, ValueError):
        return ""
    if np.isnan(ae):
        return ""
    name = str(effect_name or "").lower()
    if any(k in name for k in ("eta", "epsilon", "omega", "partial", "η²",
                                "ε²")):
        small, med, large = 0.01, 0.06, 0.14
    elif name.strip() == "r" or "correlation" in name:
        small, med, large = 0.1, 0.3, 0.5
    else:
        small, med, large = 0.2, 0.5, 0.8
    if ae < small:
        return "Negligible"
    if ae < med:
        return "Small"
    if ae < large:
        return "Medium"
    return "Large"


def _order_summary_columns(df):
    """Impose a fixed, semantically grouped column order on the final
    stats_summary.csv, regardless of which of the five analysis modules
    produced results.csv (each writes its own native column layout).

    Six groups, in reading order: **identity** (which row this is) →
    **what was tested** (design, factors, term, which model/engine ran
    it, sample size) → **result** (the test statistic and both p-values)
    → **assumption checks** (what the test's own validity rested on) →
    **effect** (size, CI, plain-language magnitude) → **preprocessing
    outcome** (how many of THIS variable's own values were actually
    touched). Preprocessing CONFIGURATION (missing-value/outlier
    thresholds — which method, which cutoff) has no column here: every
    value in it is a single run-wide setting, constant across every row
    of the file by construction, so repeating it on every row would add
    bulk without adding information; it lives, once, in the report's
    own Configuration section (`meta["preprocessing"]`). The two
    preprocessing OUTCOME columns (`n_missing_filled`,
    `n_outliers_flagged`) are the opposite case — how many values were
    actually replaced for THIS variable genuinely varies row to row, so
    unlike the configuration they are not redundant. `n_posthoc`/
    `posthoc_method` (hypothesis_contrast.py's own summary of its own
    posthoc.csv rows for that variable) are dropped outright rather
    than categorised: posthoc.csv is the source of the pairwise
    comparisons, and stats_summary carries no posthoc rows or
    posthoc_* columns.
    Any column not explicitly categorised (a future module's own
    field) keeps its original relative position, appended at the end,
    so nothing is ever silently dropped by an unrecognised name.
    """
    identity = (["variable", "role"]
                + ([LEVEL_COLUMN] if LEVEL_COLUMN else []) + ["stratum"])
    tested = [
        "design", "compare_cols", "term", "mode", "model_detail",
        "module", "engine",
        "n_total", "n_cell_min", "n_cell_max", "n_groups",
        "paired", "subject_col",
    ]
    result = [
        "test", "statistic", "df1", "df2",
        "p_value", "p_value_fdr_bh", "significant", "significant_fdr",
    ]
    assumptions = [
        "normal", "normality_test", "normality_p_pergroup",
        "homoscedastic", "homoscedasticity_test", "homoscedasticity_p",
        "sphericity_note", "sphericity_epsilon",
        "residual_normality_p", "residual_check",
        "ph_test_p", "ph_check", "caution",
    ]
    effect = [
        "effect_size", "effect_name", "effect_size_type",
        "ci_low", "ci_high", "magnitude", "effect_f", "detectable_f_80",
    ]
    outcome = ["n_missing_filled", "n_outliers_flagged"]

    ordered, seen = [], set()
    for group in (identity, tested, result, assumptions, effect, outcome):
        for col in group:
            if col in df.columns and col not in seen:
                ordered.append(col)
                seen.add(col)
    ordered += [c for c in df.columns if c not in seen]
    return df[ordered]


def build_summary(output_folder, alpha=0.05, config=None, module=None,
                   design=None, preprocessing_traces=None, primary=None):
    """Read results.csv, add the across-variable correction, and write
    stats_summary.csv.

    *design* names the Design step's own choice ("between", "within",
    "mixed", "nested") verbatim when the caller passes it, exactly
    like *module* already does — a per-row way to tell the designs
    apart that decoding `module` alone cannot give (e.g. "nway_anova"
    covers both a 2- and a 3-factor BETWEEN design).

    *preprocessing_traces* is the dict `process_preprocessing()`
    returns (`{"n_missing_filled": {col: n}, "n_outliers_flagged":
    {col: {"n": int, "pct": float}}, ...}`). When passed, this looks
    up each row's own `variable` in both maps and writes
    `n_missing_filled`/`n_outliers_flagged` — the per-variable OUTCOME
    of preprocessing, distinct from the run-wide CONFIGURATION already
    recorded once in the report's Configuration section. `None` (the
    default) leaves both columns absent.

    *primary* lists the measures that answer the hypothesis (Design
    step); when given, every row carries `role` ("primary" or
    "exploratory") and each role is corrected separately, so that the
    exploratory measures do not dilute the correction of the primary ones.

    The correction is applied within each (stratum, term) family rather
    than across the whole file. Splitting by stratum runs separate
    analyses, so correcting across strata would penalise a variable for
    comparisons made in a different subset entirely; splitting by term
    keeps a main effect from being corrected against an interaction, which
    answers a different question.
    A term is the factor tested, whichever engine tested it, so every
    variable's test of the same factor shares one family.
    """
    res_path = os.path.join(output_folder, "results.csv")
    if not os.path.isfile(res_path):
        raise RuntimeError(
            f"No results.csv was produced (expected at {res_path}), so no "
            "variable was tested. Check that the factors chosen actually "
            "have data in the preprocessed table.")

    df = pd.read_csv(res_path)
    if df.empty:
        raise RuntimeError("results.csv is empty: no variable produced a "
                           "test result.")

    # A measurement column named {level}_{metric} carries its level (a
    # Stimulation label, a condition) in its name only; the profile's
    # LEVEL_COLUMN names it. Blank for a family-tested row, whose variable
    # is the bare metric spanning every level.
    if LEVEL_COLUMN:
        df[LEVEL_COLUMN] = df["variable"].map(level_of)

    df["p_value"] = pd.to_numeric(df.get("p_value"), errors="coerce")
    # The single-factor engine names its factor in compare_col and writes
    # no term; every other engine writes term. Filled in before the
    # correction, so a factor's effect forms ONE family however each
    # variable reached it: a plain column tested on its own and a repeated
    # series tested through a mixed model both answer "does this factor
    # change the measurement?". From here on every row also says which
    # factor it tests, which the report's effect matrix is laid out by.
    if "compare_col" in df.columns:
        if "term" not in df.columns:
            df["term"] = df["compare_col"]
        else:
            df["term"] = df["term"].where(df["term"].notna(),
                                          df["compare_col"])
    # Both parts as full-length columns: a missing column must give every
    # row the same value, never a one-row Series that pandas would align
    # to the first row only.
    stratum = (df["stratum"] if "stratum" in df.columns
               else pd.Series("all", index=df.index))
    term = (df["term"] if "term" in df.columns
            else pd.Series("", index=df.index))
    df["_family"] = stratum.astype(str) + "||" + term.astype(str)
    if primary:
        df["role"] = df["variable"].map(lambda v: measure_role(v, primary))
        df["_family"] = df["_family"] + "||" + df["role"]

    df["p_value_fdr_bh"] = np.nan
    for _fam, block in df.groupby("_family", dropna=False):
        df.loc[block.index, "p_value_fdr_bh"] = bh_fdr(
            block["p_value"].to_numpy())
    df["significant_fdr"] = df["p_value_fdr_bh"] < alpha
    df.drop(columns=["_family"], inplace=True)

    if "effect_size" in df.columns:
        names = (df["effect_name"] if "effect_name" in df.columns
                 else pd.Series([""] * len(df), index=df.index))
        df["magnitude"] = [_magnitude(e, n)
                           for e, n in zip(df["effect_size"], names)]

    # Reconcile three engine-specific duplicate columns down to the
    # ones a reader actually needs: each is only ever populated by one
    # of the six engines, near-empty everywhere else in the file.
    #
    # test/statistic/F are the same concept — the named statistic and
    # its value — split three ways by which engine wrote the row:
    # hypothesis_contrast.py already writes test+statistic (its own
    # t-test/Mann-Whitney/named post-hoc routes), while the ANOVA-
    # family engines (nway_anova, rm_anova_nway, mixed_anova,
    # mixed_effects, rm_anova_families) write a bare F. Folded into
    # test="F"/statistic=<value> here so every row uses the same two
    # columns regardless of engine; only backfills rows where test
    # isn't already set, so hypothesis_contrast's own named tests are
    # never overwritten.
    if "F" in df.columns:
        for c in ("test", "statistic"):
            if c not in df.columns:
                df[c] = pd.NA
        f_mask = pd.to_numeric(df["F"], errors="coerce").notna() & df["test"].isna()
        df.loc[f_mask, "test"] = "F"
        df.loc[f_mask, "statistic"] = df.loc[f_mask, "F"]
        df.drop(columns=["F"], inplace=True)

    # term_raw (an engine's own internal coefficient key, e.g. a
    # statsmodels dummy-coded label) is already reduced to the
    # human-readable "term" by the engine itself before either reaches
    # this file; compare_col (singular) has just been folded into term
    # above, and groups duplicates n_cell_*, populated by no other
    # engine. n_posthoc/posthoc_method are
    # hypothesis_contrast.py's own summary of ITS OWN posthoc.csv rows
    # for that variable; posthoc.csv is the source of the pairwise
    # comparisons, so the summary carries no posthoc_* columns. All five
    # are write-only — nothing downstream (the reports, the GUI) reads
    # them from the final summary — so they are dropped here rather
    # than carried as five more mostly-empty columns.
    df.drop(columns=[c for c in ("term_raw", "compare_col", "groups",
                                 "n_posthoc", "posthoc_method")
                    if c in df.columns], inplace=True)

    if module:
        # A row that names the engine that fitted it (the discrete and
        # trial-level models do) keeps it; the rest take the run's.
        if "module" in df.columns:
            df["module"] = df["module"].where(df["module"].notna(), module)
        else:
            df["module"] = module
    if design:
        df["design"] = design
    # Preprocessing CONFIGURATION (missing-value/outlier thresholds) is
    # deliberately not written per-row here: it is one run-wide
    # setting, the same value on every single row by construction, and
    # it already lives once in the report's own Configuration section
    # (this same `config` dict, passed there as `meta["preprocessing"]`
    # by the caller). `config`/`module` stay as parameters here so
    # callers that pass them keep working; only the `pre_*` columns
    # themselves are gone.
    if "model_note" in df.columns:
        if "model_detail" in df.columns:
            df["model_detail"] = df["model_detail"].where(
                df["model_detail"].notna(), df["model_note"])
            df = df.drop(columns="model_note")
        else:
            df = df.rename(columns={"model_note": "model_detail"})

    # Per-variable preprocessing OUTCOMES — see this function's own
    # docstring: how many of THIS variable's own values were actually
    # imputed/replaced, from the traces process_preprocessing returns.
    if preprocessing_traces:
        n_missing_map = preprocessing_traces.get("n_missing_filled", {}) or {}
        n_outliers_map = preprocessing_traces.get("n_outliers_flagged", {}) or {}

        def _n_outliers(var):
            entry = n_outliers_map.get(var, {})
            return (entry.get("n", 0) if isinstance(entry, dict)
                    else int(entry or 0))

        df["n_missing_filled"] = df["variable"].map(
            lambda v: int(n_missing_map.get(v, 0)))
        df["n_outliers_flagged"] = df["variable"].map(_n_outliers)

    # Each test's effect and the smallest effect it could detect, both as
    # Cohen's f (result_tables.add_sensitivity).
    df = add_sensitivity(df, alpha=alpha)
    df = _order_summary_columns(df)

    out = os.path.join(output_folder, "stats_summary.csv")
    df.to_csv(out, index=False)
    # results.csv is a strict subset of the summary, so it is removed to
    # leave one file that is unambiguously the results. posthoc.csv stays:
    # it holds the pairwise comparisons, which the summary does not carry.
    try:
        os.remove(res_path)
    except OSError:
        pass
    return out
