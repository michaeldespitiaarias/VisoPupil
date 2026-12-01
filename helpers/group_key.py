"""
Canonical text for a group value.

The Plots mode reconciles two sources that describe the same groups:
`preprocessed.csv`, which the group picker reads, and the metadata
table, which the waveform plots read. A column of whole numbers can
reach them in different dtypes, because a single missing cell promotes
an integer column to float, and pandas then renders the same group as
`14` in one file and `14.0` in the other. Matching palette keys against
either one by their text is exact, so the two never meet and the plot
comes out empty while every other type succeeds.

Group identity is not a property of how a number was stored, so it is
resolved here once and applied to every value the mode hands to a plot
module: the source CSV, the metadata CSV and the palette keys.

Whole-valued numbers lose the decimal tail, everything else keeps its
own text with surrounding blanks removed. Non-numeric values pass
through untouched, so `WT`, `Drug_A_high` and `wt · Young · Pre` are
unaffected.
"""
from __future__ import annotations


def group_key(value) -> str:
    """Canonical text for one group value."""
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    try:
        number = float(text)
    except (TypeError, ValueError):
        return text
    # NaN is not a group. Keep the original text rather than inventing
    # a label for it; callers drop empties before building a palette.
    if number != number:
        return text
    if number.is_integer():
        return str(int(number))
    return text


def canonicalise_column(series):
    """Apply :func:`group_key` across a pandas Series, returning text."""
    return series.map(group_key)
