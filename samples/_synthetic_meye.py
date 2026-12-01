"""
Synthetic MEYE CSVs with a known pupillary light reflex.

Used by the test suite and by _fabricate_samples.py. Each recording follows
the protocol: the pupil dilates slowly in the dark, constricts to
baseline × (1 − constriction) within a few seconds of each light onset,
holds, then recovers over tens of seconds after the offset. On top of that:
measurement noise, a slow hippus oscillation, blinks (low pupil score, high
blink score) and, optionally, stretches where the eye is not detected at all.

Geometry is in MEYE's 128 × 128 space; the fitted ellipse is slightly
elongated, and its area π/4 · major · minor equals the simulated area.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DEFAULT_PROTOCOL_STIMS = ((300.0, 360.0), (480.0, 540.0), (660.0, 720.0))


def pupil_area(t, stims, baseline=1000.0, constriction=0.6, tau_on=2.5,
               tau_off=20.0, pipr=0.10, dark_rise=0.12, trial_scale=None):
    """Noise-free area over time *t* (seconds)."""
    t = np.asarray(t, float)
    first = stims[0][0]
    # Slow dilation during dark adaptation, reaching the baseline at the
    # first onset.
    a = baseline * (1 - dark_rise * np.exp(-t / 90.0)) / \
        (1 - dark_rise * np.exp(-first / 90.0))
    a = np.where(t < first, a, baseline)
    level = np.ones_like(t)
    for k, (on, off) in enumerate(stims):
        scale = trial_scale[k] if trial_scale is not None else 1.0
        depth = constriction * scale
        during = (t >= on) & (t < off)
        level[during] = 1 - depth * (1 - np.exp(-(t[during] - on) / tau_on))
        after = t >= off
        end_level = 1 - depth * (1 - np.exp(-(off - on) / tau_on))
        nxt = stims[k + 1][0] if k + 1 < len(stims) else np.inf
        seg = after & (t < nxt)
        dt = t[seg] - off
        target = 1 - pipr * depth
        level[seg] = target + (end_level - target) * np.exp(-dt / tau_off)
    return a * level


def make_recording(duration=780.0, fps=30.0, stims=DEFAULT_PROTOCOL_STIMS,
                   shift=0.0, seed=0, noise=0.012, hippus=0.015,
                   blinks_per_min=2.0, dropouts=(), **kw) -> pd.DataFrame:
    """One recording as a MEYE CSV frame. *shift* delays every real light
    edge by that many seconds relative to the nominal protocol; *dropouts*
    are (start, end) stretches in seconds where the eye is not detected."""
    rng = np.random.default_rng(seed)
    n = int(round(duration * fps))
    t = np.arange(n) / fps
    real_stims = [(on + shift, off + shift) for on, off in stims]
    area = pupil_area(t, real_stims, **kw)
    area = area * (1 + hippus * np.sin(2 * np.pi * 0.2 * t
                                       + rng.uniform(0, 6.28)))
    area = area * (1 + rng.normal(0, noise, n))
    d = np.sqrt(4 * area / np.pi)
    ecc = 1.06
    major, minor = d * ecc, d / ecc
    x = 64 + rng.normal(0, 0.4, n)
    y = 62 + rng.normal(0, 0.4, n)
    eye = np.clip(rng.normal(0.96, 0.015, n), 0, 1)
    pup = np.clip(rng.normal(0.92, 0.03, n), 0, 1)
    blink = np.clip(rng.normal(0.03, 0.02, n), 0, 1)
    n_blinks = rng.poisson(blinks_per_min * duration / 60.0)
    for start in rng.uniform(0, duration - 1, n_blinks):
        m = (t >= start) & (t < start + rng.uniform(0.2, 0.5))
        blink[m] = 0.95
        pup[m] = 0.15
        major[m] *= 0.3
    for lo, hi in dropouts:
        m = (t >= lo) & (t < hi)
        eye[m] = 0.2
        pup[m] = 0.1
        major[m] = rng.uniform(2, 40, m.sum())
        minor[m] = rng.uniform(2, 40, m.sum())
    return pd.DataFrame({
        "frame": np.arange(n), "pupil.x": x, "pupil.y": y,
        "pupil.score": pup, "pupil.major_px": major, "pupil.minor_px": minor,
        "pupil.angle_deg": rng.uniform(0, 180, n),
        "pupil.area_px2": np.pi / 4 * major * minor, "eye.score": eye,
        "blink.score": blink})
