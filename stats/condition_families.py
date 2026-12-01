"""
Condition families: repeated-measures testing for pupil_metrics_report.csv
(the per-animal route of Statistical Analysis).

The per-animal table is wide: one row per animal, one column per
{condition}_{metric} (``control_white_constriction_ratio``,
``drug_white_constriction_ratio``, ...), where a condition is a treatment
and a light (``{treatment}_{light}``, or just ``{light}``). Every condition
of an animal is measured on that same animal, so the conditions of one metric
are repeated measures by construction. This module finds those families in
the column names and tests each metric across its conditions in one model,
instead of one test per column.

A condition splits into two within-animal factors: Treatment (control
first, then alphabetical) and Light (in LED order). Only the factors that
actually vary enter the model.

The table also carries every trial on its own, as {condition}_trial{k}_
{metric} columns. With by_trial, a family is built from those instead, and
Trial (1, 2, 3, ...) becomes a third within-animal factor, so a response
that differs between the first light and the later ones is tested rather
than averaged away. Without it, those columns are ignored: they are never
tested one by one.

Routing, by what the caller passes:

  * random_col set      -> a MixedLM with the random column as the grouping,
                           the animal nested in it, and the fixed factors
                           plus the within factors.
  * model "mixed"       -> (the default) a MixedLM with a random intercept
                           per animal: the factors picked plus the varying
                           condition factors, with every interaction. Each
                           animal enters with whatever it has, so an animal
                           missing a recording or a trial is not dropped.
                           One Wald test per term, then pairwise comparisons
                           of the estimated marginal means of every factor
                           and within each level of every other factor,
                           Holm-corrected per family. With the trials
                           compared, each recording (an animal's treatment
                           and light) holds several trials and gets its own
                           random intercept nested in the animal: the
                           treatment and the light are tested between
                           recordings, the trial within them. With
                           reference_treatment, every treatment is compared
                           with that one, one family across the other
                           factors' levels.
  * model "anova", compare_cols set
                        -> mixed_anova, between = compare_cols, within = the
                           varying condition factors.
  * model "anova", within_cols set
                        -> rm_anova_nway, within = within_cols + the varying
                           condition factors.
  * model "anova", nothing
                        -> one varying factor: a paired test over its levels
                           (hypothesis_contrast); two or more: rm_anova_nway.

A complete-case repeated-measures ANOVA drops every animal that misses a
condition; complete_case_losses() counts them so the interface can say so
before the run.

The metric list is fixed (plr_metrics' own names); this module never
guesses a metric from a pattern. Recording QC columns ({condition}_
n_valid_trials) are not metrics and never form a family. Every metric,
the hippus amplitude included, is tested.
"""
from __future__ import annotations

import os
import re
import tempfile

import pandas as pd

from video_name import (order_conditions, order_lights, order_treatments,
                        split_condition)

# Every metric the per-animal table carries, longest first so a suffix
# match never stops at a shorter metric that ends the same way.
PUPIL_METRICS = tuple(sorted((
    "constriction_ratio", "t50_s", "t90_s", "constriction_velocity",
    "AUC_stim", "recovery_pct", "recovery_ratio", "recovery_slope",
    "PIPR_early", "PIPR_sustained", "dark_slope_pct_per_min",
    "dark_change_pct", "hippus_amplitude_pct", "prelight_change_pct",
    "stimulus_mean_pct",
), key=len, reverse=True))

# Metrics kept out of the tests unless asked for. None: the hippus
# amplitude is tested like the rest.
NOT_TESTED_BY_DEFAULT = ()

TREATMENT_COL = "Treatment"
LIGHT_COL = "Light"
TRIAL_COL = "Trial"
RECORDING_COL = "Recording"     # an animal's treatment and light: one video

_TRIAL_SUFFIX = re.compile(r"^(?P<cond>.+)_trial(?P<trial>\d+)$")


def split_trial(condition: str):
    """(condition, trial number) of a per-trial condition label
    ("control_white_trial2" -> ("control_white", 2)), or (condition, None)
    for a label that names no trial."""
    m = _TRIAL_SUFFIX.match(str(condition))
    if m:
        return m.group("cond"), int(m.group("trial"))
    return str(condition), None


def parse_condition_col(col: str):
    """(condition, metric) of a {condition}_{metric} column, or None."""
    for metric in PUPIL_METRICS:
        suffix = "_" + metric
        if col.endswith(suffix) and len(col) > len(suffix):
            return col[: -len(suffix)], metric
    return None


def metric_columns(columns, include_hippus: bool = False) -> list:
    """The columns that are pupil metrics (one value per animal and
    condition, the per-trial columns left out), in their original order."""
    out = []
    for c in columns:
        parsed = parse_condition_col(str(c))
        if parsed is None or split_trial(parsed[0])[1] is not None:
            continue
        if parsed[1] in NOT_TESTED_BY_DEFAULT and not include_hippus:
            continue
        out.append(c)
    return out


def detect_condition_families(columns, min_levels: int = 2,
                              include_hippus: bool = False,
                              by_trial: bool = False) -> list:
    """Group {condition}_{metric} columns by metric. Returns one dict per
    metric with at least *min_levels* levels: key, name, columns, levels
    (ordered by light, then treatment, then trial), treatments, lights and
    trials (each column's level split into its factors; trials are None
    unless *by_trial*). With *by_trial* a metric measured per trial forms
    its family from the per-trial columns, and a metric measured once per
    recording (dark adaptation, hippus) keeps its condition columns;
    without it the per-trial columns are left out."""
    per_cond, per_trial, first_seen = {}, {}, {}
    for i, col in enumerate(columns):
        parsed = parse_condition_col(str(col))
        if parsed is None:
            continue
        cond, metric = parsed
        if metric in NOT_TESTED_BY_DEFAULT and not include_hippus:
            continue
        bucket = per_trial if split_trial(cond)[1] is not None else per_cond
        bucket.setdefault(metric, {}).setdefault(cond, col)
        first_seen.setdefault(metric, i)
    groups = dict(per_cond)
    if by_trial:
        groups.update(per_trial)
    families = []
    for metric, by_cond in groups.items():
        if len(by_cond) < min_levels:
            continue
        bases = order_conditions(sorted({split_trial(c)[0]
                                         for c in by_cond}))
        levels = sorted(by_cond,
                        key=lambda c: (bases.index(split_trial(c)[0]),
                                       split_trial(c)[1] or 0))
        families.append({
            "key": metric, "name": metric,
            "columns": [by_cond[c] for c in levels],
            "levels": levels,
            "treatments": [split_condition(split_trial(c)[0])[0]
                           for c in levels],
            "lights": [split_condition(split_trial(c)[0])[1]
                       for c in levels],
            "trials": [split_trial(c)[1] for c in levels],
        })
    families.sort(key=lambda f: first_seen[f["key"]])
    return families


def family_columns(families: list) -> set:
    cols = set()
    for fam in families:
        cols.update(fam["columns"])
    return cols


def varying_factors(families: list) -> list:
    """The condition factors with two or more levels in any family."""
    out = []
    if any(len(set(f["treatments"])) > 1 for f in families):
        out.append(TREATMENT_COL)
    if any(len(set(f["lights"])) > 1 for f in families):
        out.append(LIGHT_COL)
    if any(len({t for t in f.get("trials", []) if t is not None}) > 1
           for f in families):
        out.append(TRIAL_COL)
    return out


def complete_case_losses(df: pd.DataFrame, families: list,
                         subject_col: str) -> dict:
    """{metric: animals a complete-case repeated-measures model would drop
    because they miss at least one of the family's conditions}."""
    out = {}
    for fam in families:
        cols = [c for c in fam["columns"] if c in df.columns]
        if not cols:
            continue
        missing = df[cols].isna().any(axis=1)
        out[fam["name"]] = int(missing.sum())
    return out


def _long(df, fam, id_vars):
    long = df.melt(id_vars=id_vars, value_vars=fam["columns"],
                   var_name="_col", value_name="value")
    tmap = dict(zip(fam["columns"], fam["treatments"]))
    lmap = dict(zip(fam["columns"], fam["lights"]))
    long[TREATMENT_COL] = long["_col"].map(tmap).replace("", "none")
    long[LIGHT_COL] = long["_col"].map(lmap)
    trials = fam.get("trials") or []
    if any(t is not None for t in trials):
        long[TRIAL_COL] = long["_col"].map(dict(zip(fam["columns"], trials)))
    t_order = order_treatments(long[TREATMENT_COL].unique())
    l_order = order_lights(long[LIGHT_COL].unique())
    long[TREATMENT_COL] = pd.Categorical(long[TREATMENT_COL],
                                         categories=t_order, ordered=True)
    long[LIGHT_COL] = pd.Categorical(long[LIGHT_COL], categories=l_order,
                                     ordered=True)
    order = [TREATMENT_COL, LIGHT_COL] + ([TRIAL_COL] if TRIAL_COL in long
                                          else [])
    long = long.sort_values(order).drop(columns=["_col"])
    for c in order:
        long[c] = long[c].astype(str)
    long[RECORDING_COL] = long[TREATMENT_COL] + " " + long[LIGHT_COL]
    return long


def process_condition_families(preprocessed_path: str, output_folder: str,
                               compare_cols: list = None,
                               within_cols: list = None,
                               random_col: str = None,
                               subject_col: str = None,
                               stratify_cols: list = None,
                               selected_variables: list = None,
                               on_progress=None, config: dict = None,
                               include_hippus: bool = False,
                               by_trial: bool = False,
                               model: str = "mixed",
                               reference_treatment: str = None) -> None:
    """Test every condition family among *selected_variables* (every column
    when None) and append the rows to results.csv / posthoc.csv in
    *output_folder*. A no-op without a subject column or a family."""
    if not subject_col:
        return
    df = pd.read_csv(preprocessed_path)
    cols = (selected_variables if selected_variables is not None
            else list(df.columns))
    families = detect_condition_families(cols, include_hippus=include_hippus,
                                         by_trial=by_trial)
    if not families:
        return
    compare_cols = list(compare_cols or [])
    within_cols = list(within_cols or [])
    stratify_cols = list(stratify_cols or [])
    cfg = config or {}
    total, done = len(families), 0
    all_results, all_posthoc = [], []

    with tempfile.TemporaryDirectory() as tmp:
        for fam in families:
            factors = [c for c, vals in ((TREATMENT_COL, fam["treatments"]),
                                         (LIGHT_COL, fam["lights"]),
                                         (TRIAL_COL, fam.get("trials", [])))
                       if len({v for v in vals if v is not None}) > 1]
            id_vars = ([subject_col] + compare_cols + within_cols
                       + stratify_cols + ([random_col] if random_col else []))
            id_vars = [c for c in dict.fromkeys(id_vars) if c in df.columns]
            long = _long(df, fam, id_vars)
            # A family whose values are all identical has nothing to test;
            # a model fitted to it returns numerical residue, not a result.
            if long["value"].dropna().nunique() < 2:
                print(f"  [condition_families] skipped '{fam['name']}': its "
                      f"values do not vary.")
                continue
            tmp_csv = os.path.join(tmp, f"{fam['name']}.csv")
            long.to_csv(tmp_csv, index=False)
            tmp_out = os.path.join(tmp, f"{fam['name']}_out")
            os.makedirs(tmp_out, exist_ok=True)
            try:
                if not factors:
                    raise ValueError("its conditions differ in neither "
                                     "treatment, light nor trial")
                if random_col:
                    _fit_nested_condition_model(
                        long, tmp_out, fam["name"], compare_cols, factors,
                        random_col, subject_col, cfg.get("alpha", 0.05))
                elif model == "mixed":
                    _fit_animal_model(
                        long, tmp_out, fam["name"],
                        compare_cols + within_cols, factors, subject_col,
                        stratify_cols, cfg.get("alpha", 0.05),
                        reference_treatment)
                elif compare_cols:
                    from mixed_anova import process_mixed_anova
                    process_mixed_anova(
                        preprocessed_path=tmp_csv, output_folder=tmp_out,
                        between_cols=compare_cols,
                        within_cols=within_cols + factors,
                        subject_col=subject_col, stratify_cols=stratify_cols,
                        selected_variables=["value"], on_progress=None,
                        config=cfg)
                elif within_cols or len(factors) > 1:
                    from rm_anova_nway import process_rm_anova_nway
                    process_rm_anova_nway(
                        preprocessed_path=tmp_csv, output_folder=tmp_out,
                        within_cols=within_cols + factors,
                        subject_col=subject_col, stratify_cols=stratify_cols,
                        selected_variables=["value"], on_progress=None,
                        config=cfg)
                else:
                    from hypothesis_contrast import (
                        process_hypothesis_contrast)
                    process_hypothesis_contrast(
                        preprocessed_path=tmp_csv, output_folder=tmp_out,
                        compare_col=factors[0], paired=True,
                        subject_col=subject_col, stratify_cols=stratify_cols,
                        selected_variables=["value"], on_progress=None,
                        config=cfg)
            except Exception as exc:                    # noqa: BLE001
                print(f"  [condition_families] skipped '{fam['name']}': "
                      f"{exc}")
                done += 1
                if on_progress:
                    on_progress(done, total, fam["name"])
                continue
            for name, bucket in (("results.csv", all_results),
                                 ("posthoc.csv", all_posthoc)):
                path = os.path.join(tmp_out, name)
                if os.path.isfile(path):
                    part = pd.read_csv(path)
                    part["variable"] = fam["name"]
                    bucket.append(part)
            done += 1
            if on_progress:
                on_progress(done, total, fam["name"])

    for name, parts in (("results.csv", all_results),
                        ("posthoc.csv", all_posthoc)):
        if not parts:
            continue
        combined = pd.concat(parts, ignore_index=True)
        path = os.path.join(output_folder, name)
        if os.path.isfile(path):
            combined = pd.concat([pd.read_csv(path), combined],
                                 ignore_index=True)
        combined.to_csv(path, index=False)


def _fit_nested_condition_model(long_df, output_folder, var_name, fixed_cols,
                                factors, random_col, subject_col, alpha):
    """Nested design's condition family: a random intercept per
    *random_col* (litter, cage) and per animal (*subject_col*) nested in
    it, with the condition factors within the animal
    (repeated_mixed.nested_model_rows: F tests with denominator degrees of
    freedom by containment). Writes results.csv and posthoc.csv into
    *output_folder*."""
    from repeated_mixed import nested_model_rows, write_rows
    results, posthoc = nested_model_rows(
        long_df, var_name, list(fixed_cols), random_col,
        subject_col=subject_col, within=list(factors), alpha=alpha)
    write_rows(output_folder, results, posthoc)


def _fit_animal_model(long_df, output_folder, var_name, fixed_cols, factors,
                      subject_col, stratify_cols, alpha,
                      reference_treatment=None):
    """value ~ fixed * factors (sum-coded) + (1 | animal), per stratum: the
    suite's repeated-measures mixed model (repeated_mixed), with the
    treatments and lights in their display order. With Trial among the
    factors, + (1 | animal:recording)."""
    from repeated_mixed import fit_subject_model

    def order(col, values):
        if col == TREATMENT_COL:
            return order_treatments(values)
        if col == LIGHT_COL:
            return order_lights(values)
        return None

    nested = RECORDING_COL if (TRIAL_COL in factors
                               and RECORDING_COL in long_df) else None
    ref = ({TREATMENT_COL: reference_treatment}
           if reference_treatment and TREATMENT_COL in factors else None)
    fit_subject_model(long_df, output_folder, var_name, fixed_cols, factors,
                      subject_col, stratify_cols, alpha, level_order=order,
                      subject_word="animal", nested_col=nested,
                      reference=ref)
