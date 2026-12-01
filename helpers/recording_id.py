"""
Recording and animal identifiers, identical in every VisoSuite application.

normalize_id makes two spellings of one identifier compare equal: case,
surrounding spaces and a numeric identifier stored as a decimal number
("858.0" for "858") are ignored, while the identifier itself must match.
mouse_id_from_filename reads the recording identifier from a formatted
filename `{recording}_{adaptation}_{colour}_{intensity}_{label}.csv` by
locating its adaptation field (scot, phot or flicker), so that an
identifier containing underscores is read whole.
"""
from __future__ import annotations

import os
import re

_LIGHT_TOKENS = ("scot", "phot", "flicker")
_LIGHT_RE = re.compile(r"_(" + "|".join(_LIGHT_TOKENS) + r")(_|$)")


def mouse_id_from_filename(filename: str) -> str:
    """Extract the recording id prefix from a Formatter-written
    filename, anchoring on the first scot/phot/flicker token rather
    than the first underscore. Falls back to the first token when no
    light token is found (defensive only: every file written by the
    Formatter includes one)."""
    stem = os.path.splitext(filename)[0]
    m = _LIGHT_RE.search(stem)
    if m:
        return stem[:m.start()]
    return filename.split("_")[0]


def normalize_id(value) -> str:
    """Normalize a recording/sample identifier for tolerant matching.

    Two people who mean the same animal rarely type it identically —
    stray leading/trailing whitespace, a different case ("M001" vs
    "m001"), or a numeric ID that round-tripped through Excel/pandas
    as a float ("858.0" instead of "858"). None of those should be
    enough to silently drop an animal from a metadata join, so every
    identifier comparison in VisoTrace runs both sides through this
    same normalization before comparing:

    - ``None`` / NaN -> ``""`` (never matches a real id, only itself)
    - an integer-valued float -> its integer string (``858.0`` -> ``858``)
    - anything else -> stripped and case-folded

    Case-folding is safe here because two truly distinct animal IDs
    that differ only by letter case would be an unworkably fragile
    naming scheme to begin with; treating them as the same id resolves
    the far more common case of an honest retyping difference.
    """
    if value is None:
        return ""
    if isinstance(value, float):
        if value != value:              # NaN
            return ""
        if value.is_integer():
            return str(int(value)).strip().casefold()
    return str(value).strip().casefold()
