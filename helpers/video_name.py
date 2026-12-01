"""
Recording names, conditions and their order.

One parser for every place that reads a recording name (the video names
of the inference station's manifest), so the Data step, the pipeline and
the statistics agree on what a recording is:

    {MouseID}[_{treatment}]_photomotor_{light}[_{extra}...]

* The anchor token ``photomotor`` is matched with typo tolerance: real
  exports carry ``photmotor``.
* ``light`` is one word from the LED vocabulary (LED_ORDER), also matched
  with typo tolerance.
* Everything between the Mouse ID and the anchor is the treatment, joined
  by underscores (``sildenafilandpopper``, ``low_dose``). No treatment is
  allowed.
* Extra tokens after the light are ignored. Which MEYE version a
  recording uses (original or CLAHE) comes from the station's manifest.

A condition is ``{treatment}_{light}``, or just ``{light}`` when the
recording has no treatment.
"""
from __future__ import annotations

import difflib
import os
import re

ANCHOR = "photomotor"

# Light sources, in wavelength order; white last. The statistics and the
# figures list lights in this order, never alphabetically.
LED_ORDER = ("uv", "violet", "blue", "cyan", "green", "yellow", "amber",
             "orange", "red", "white")

# Treatment labels that read as the reference condition; listed first.
CONTROL_WORDS = ("control", "ctrl", "vehicle", "saline", "sham", "baseline",
                 "none", "untreated", "naive")

RECORDING_EXTENSIONS = (".csv", ".csv.gz")


def _match(token: str, vocab, cutoff: float):
    low = token.lower()
    if low in vocab:
        return low
    best = difflib.get_close_matches(low, vocab, n=1, cutoff=cutoff)
    return best[0] if best else None


def recording_stem(filename: str) -> str:
    """File name without its directory and recording extension."""
    base = os.path.basename(filename)
    for ext in RECORDING_EXTENSIONS:
        if base.lower().endswith(ext):
            return base[: -len(ext)]
    return os.path.splitext(base)[0]


def parse_recording_name(filename: str) -> dict:
    """Parse a recording file name. Raises ValueError, with the reason in
    plain words, when the name does not follow the convention.

    Returns {"file", "video", "mouse_id", "treatment", "light", "version",
    "anchor_corrected"}; "video" names the recording regardless of its
    version, so the original and CLAHE files of one recording share it.
    """
    stem = recording_stem(filename)
    tokens = [t for t in re.split(r"[_\s]+", stem) if t]
    anchor_at = None
    corrected = False
    for i, tok in enumerate(tokens[1:], start=1):
        hit = _match(tok, (ANCHOR,), 0.8)
        if hit:
            anchor_at = i
            corrected = tok.lower() != ANCHOR
            break
    if anchor_at is None:
        raise ValueError(
            f"'{stem}' has no '{ANCHOR}' token after the Mouse ID")
    if anchor_at + 1 >= len(tokens):
        raise ValueError(f"'{stem}' names no light after '{ANCHOR}'")
    light = _match(tokens[anchor_at + 1], LED_ORDER, 0.75)
    if light is None:
        raise ValueError(
            f"'{tokens[anchor_at + 1]}' in '{stem}' is not a known light "
            f"({', '.join(LED_ORDER)})")
    mouse_id = tokens[0]
    treatment = "_".join(tokens[1:anchor_at])
    extras = [t.lower() for t in tokens[anchor_at + 2:]]
    version = "clahe" if any("clahe" in t for t in extras) else "original"
    # The recording keeps the name it was saved under (a misspelt anchor
    # or light included): that is the name stimulus_timing.csv and the
    # user know it by. Only the version suffix is dropped, so the
    # original and CLAHE files of one recording share it.
    video = "_".join(tokens[:anchor_at + 2])
    return {"file": stem, "video": video, "mouse_id": mouse_id,
            "treatment": treatment, "light": light, "version": version,
            "anchor_corrected": corrected}


def condition_label(treatment: str, light: str) -> str:
    return f"{treatment}_{light}" if treatment else light


def split_condition(label: str) -> tuple:
    """(treatment, light) of a condition label; the light is its last
    token."""
    parts = str(label).split("_")
    if parts and parts[-1].lower() in LED_ORDER:
        return "_".join(parts[:-1]), parts[-1].lower()
    return str(label), ""


def light_rank(light: str) -> int:
    low = str(light).lower()
    return LED_ORDER.index(low) if low in LED_ORDER else len(LED_ORDER)


def is_control(treatment: str) -> bool:
    return str(treatment).strip().lower() in CONTROL_WORDS or \
        str(treatment).strip() == ""


def order_treatments(treatments) -> list:
    """Control (or no treatment) first, then alphabetical."""
    uniq = list(dict.fromkeys(treatments))
    return sorted(uniq, key=lambda t: (not is_control(t), str(t).lower()))


def order_lights(lights) -> list:
    return sorted(dict.fromkeys(lights), key=lambda l: (light_rank(l), l))


def order_conditions(labels) -> list:
    """Conditions ordered by light (LED order), then treatment (control
    first)."""
    labels = list(dict.fromkeys(labels))
    treatments = order_treatments([split_condition(c)[0] for c in labels])
    t_rank = {t: i for i, t in enumerate(treatments)}

    def key(c):
        t, l = split_condition(c)
        return (light_rank(l), t_rank.get(t, 0), c)
    return sorted(labels, key=key)
