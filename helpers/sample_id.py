"""
Derive a sample identifier from per-recording IDs.

Repeated-measures designs need to know which rows belong to the same
sample. Labs routinely encode that in the recording name rather than in
a column of its own, naming three sessions of one sample SAMP01P0,
SAMP01P30 and SAMP01P90. The metadata then holds one identifier per
recording and none per sample, and nothing links them. Asking for that
column to be typed by hand is tedious and error-prone, so this module
proposes the rule instead.

A sample is whatever the repeated measurements share: an animal, a
participant, a cell line, a dish. Nothing in this module assumes which.

The point is not to guess cleverly, it is to guess *checkably*. Each
candidate rule is applied and then judged against the design it has to
support:

  * does it actually group rows (fewer samples than recordings)?
  * does every sample appear at most once per level of the within
    factor, and ideally at every level?
  * do the between-sample covariates stay constant inside each sample?

A rule that satisfies all three is not a guess, it is a verified
reconstruction of the design, and the evidence is handed back so the
interface can show it before anything is applied.

Public API
----------
propose_sample_rules(ids, within_values=None, covariates=None)
    Ranked list of candidate rules, best first. Empty when none group.

apply_rule(ids, rule) -> list
    The derived sample IDs for a chosen rule.
"""
from __future__ import annotations

import re


# Candidate rules, tried in order. Each is (key, label, callable).
# A callable returns the derived sample for one ID, or None when the
# rule does not apply to that ID (which disqualifies the rule).
def _split_on(delim):
    def fn(value):
        if delim not in value:
            return None
        head = value.rsplit(delim, 1)[0].strip()
        return head or None
    return fn


_TRAILING_ALNUM = re.compile(r"^(.+?)[A-Za-z]+\d+$")
_TRAILING_DIGITS = re.compile(r"^(.*?\D)\d+$")


def _strip_trailing_alnum(value):
    m = _TRAILING_ALNUM.match(value)
    return m.group(1) if m else None


def _strip_trailing_digits(value):
    m = _TRAILING_DIGITS.match(value)
    return m.group(1) if m else None


_RULES = [
    ("split_underscore", "Text before the last underscore", _split_on("_")),
    ("split_hyphen",     "Text before the last hyphen",     _split_on("-")),
    ("split_space",      "Text before the last space",      _split_on(" ")),
    ("split_dot",        "Text before the last dot",        _split_on(".")),
    ("strip_alnum",      "Remove a trailing letter-and-number suffix "
                          "(for example P30)",              _strip_trailing_alnum),
    ("strip_digits",     "Remove trailing digits",          _strip_trailing_digits),
]


def apply_rule(ids, rule) -> list:
    """Derived sample IDs for *rule*, which may be a rule dict from
    ``propose_sample_rules`` or a bare rule key."""
    key = rule["key"] if isinstance(rule, dict) else rule
    for k, _label, fn in _RULES:
        if k == key:
            return [fn(str(i)) for i in ids]
    raise KeyError(f"unknown sample rule: {key!r}")


def _evaluate(derived, ids, within_values, covariates):
    """Judge one candidate. Returns a dict of evidence, or None when
    the rule does not apply cleanly to every ID."""
    if any(d is None or d == "" for d in derived):
        return None

    n_samples = len(set(derived))
    n_records = len(set(str(i) for i in ids))
    # A rule that groups nothing, or collapses everything into one
    # sample, tells us nothing.
    if n_samples >= n_records or n_samples < 2:
        return None

    evidence = {
        "n_samples": n_samples,
        "n_records": n_records,
        "mean_sample_len": (sum(len(d) for d in set(derived))
                              / max(1, n_samples)),
        "within_complete": None,
        "within_unique": None,
        "covariates_consistent": None,
        "inconsistent_covariates": [],
    }

    if within_values is not None:
        levels = sorted({str(v) for v in within_values if v is not None
                          and str(v) != "" and str(v).lower() != "nan"})
        per_sample = {}
        for subj, lvl in zip(derived, within_values):
            per_sample.setdefault(subj, []).append(str(lvl))
        # Unique: no sample repeats a level (a repeat means the rule
        # merged two different samples).
        evidence["within_unique"] = all(
            len(v) == len(set(v)) for v in per_sample.values())
        # Complete: every sample covers every level (a balanced design).
        evidence["within_complete"] = bool(levels) and all(
            set(v) == set(levels) for v in per_sample.values())

    if covariates:
        bad = []
        for name, values in covariates.items():
            per_sample = {}
            for subj, val in zip(derived, values):
                per_sample.setdefault(subj, set()).add(str(val))
            if any(len(s) > 1 for s in per_sample.values()):
                bad.append(name)
        evidence["covariates_consistent"] = not bad
        evidence["inconsistent_covariates"] = bad

    return evidence


def _score(ev):
    """Rank candidates. A rule that reconstructs a balanced design with
    consistent covariates outranks everything else; a rule that merges
    distinct samples (a repeated within level) is worse than useless."""
    if ev.get("within_unique") is False:
        return -1.0
    score = 0.0
    if ev.get("within_complete"):
        score += 100.0
    if ev.get("within_unique"):
        score += 50.0
    if ev.get("covariates_consistent"):
        score += 25.0
    elif ev.get("covariates_consistent") is False:
        score -= 25.0
    # Mild preference for the rule that groups more aggressively, as a
    # tie-break only: fewer samples means more recordings explained.
    if ev["n_records"]:
        score += (1.0 - ev["n_samples"] / ev["n_records"]) * 10.0
    # Final tie-break, deliberately tiny so it never outweighs the
    # checks above: prefer the rule that leaves less of the suffix
    # behind. Two rules often reconstruct the same grouping, one
    # cleanly (SAMP01P30 to SAMP01) and one with a leftover character
    # (SAMP01P30 to SAMP01P); both are equally valid for grouping, but
    # the cleaner label is what the user has to read and trust.
    score -= min(ev.get("mean_sample_len", 0.0), 100.0) * 0.001
    return score


def propose_sample_rules(ids, within_values=None, covariates=None,
                            max_results: int = 3) -> list:
    """
    Rank rules that derive a sample ID from per-recording *ids*.

    Parameters
    ----------
    ids : sequence
        The per-recording identifiers, one per metadata row.
    within_values : sequence, optional
        The within-sample factor value for each row. When given, each
        candidate is checked for whether it produces a design where a
        sample appears at most once per level (and ideally at all of
        them). This is what turns a guess into a verified rule.
    covariates : dict of {name: sequence}, optional
        Between-sample columns that must stay constant inside a
        sample (Genotype, Sex, and so on). A rule that makes one of
        them vary within a sample has merged two samples.
    max_results : int
        How many candidates to return.

    Returns
    -------
    list of dict, best first. Each carries ``key``, ``label``,
    ``derived``, ``score`` and the evidence fields from ``_evaluate``.
    Rules that do not apply cleanly, group nothing, or merge distinct
    samples are omitted.
    """
    ids = [str(i) for i in ids]
    if not ids:
        return []

    out = []
    for key, label, fn in _RULES:
        derived = [fn(i) for i in ids]
        ev = _evaluate(derived, ids, within_values, covariates)
        if ev is None:
            continue
        score = _score(ev)
        if score < 0:
            continue
        out.append({"key": key, "label": label, "derived": derived,
                     "score": score, **ev})

    out.sort(key=lambda r: -r["score"])
    # Drop duplicates that produce an identical grouping, keeping the
    # best-ranked (and therefore best-explained) phrasing of the rule.
    seen, unique = set(), []
    for r in out:
        sig = tuple(r["derived"])
        if sig in seen:
            continue
        seen.add(sig)
        unique.append(r)
    return unique[:max_results]


def preview_pairs(ids, derived, limit: int = 6) -> list:
    """``(recording_id, sample_id)`` pairs for a preview table, taking
    whole samples so the grouping is visible rather than a truncated
    slice through it."""
    by_subject = {}
    for rid, subj in zip(ids, derived):
        by_subject.setdefault(subj, []).append(rid)
    pairs = []
    for subj, rids in by_subject.items():
        for rid in rids:
            pairs.append((rid, subj))
        if len(pairs) >= limit:
            break
    return pairs
