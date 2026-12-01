"""
VisoPupil colour identity, on top of the suite-wide tokens in design.py.

One brand hue per application: VisoTrace blue, VisoTrack green, VisoRhythm
purple, VisoStats crimson, VisoPupil amber. A mode is a TONE of its app's
hue, light to dark in pipeline order: Pupil Analysis keeps the base amber,
Statistical Analysis is mix(base, black, 0.25) and Plots mix(base, black,
0.48), the same two steps every VisoSuite app uses. The base amber (#A86200)
carries white button text at 4.8:1.

Each family is an eight-token set derived from its primary by one blend
formula (primary_dark = mix(primary, black, 0.35); grad_end = mix(primary,
white, 0.25); halo = 0.88; light_bg = 0.93; light_hover = 0.85; glow =
0.55; glow_soft = 0.70 toward white). The two darker families set glow and
glow_soft in HSL instead, because the plain formula greys a dark primary.

The accent is used sparingly (design.py explains the rule): primary
buttons, the active step, focus, selection and links. Headings and body
text stay neutral.

DO NOT add helper functions here; widgets live in widgets.py.
"""
from __future__ import annotations

from design import *            # noqa: F401,F403  (re-exported)
from design import (C_APP_BG, C_BORDER, C_DIVIDER, C_SURFACE, C_TEXT,
                    C_TEXT_2, F_BODY, F_BODY_B, F_BUTTON, F_CAPTION, F_PAGE,
                    F_SECTION, F_SMALL, WIN_H, WIN_MIN_H, WIN_W, accent_set)

APP_HUE_NAME = "amber"

# ── VisoPupil amber: Pupil Analysis, Home and the welcome screen ─────────────
C_VP_AMBER           = "#A86200"
C_VP_AMBER_DARK      = "#6D4000"
C_VP_AMBER_END       = "#BE8940"
C_VP_AMBER_HALO      = "#F5ECE0"
C_VP_AMBER_LIGHT     = "#F9F4ED"
C_VP_AMBER_HOVER     = "#F2E7D9"
C_VP_AMBER_GLOW      = "#D8B88C"
C_VP_AMBER_GLOW_SOFT = "#E5D0B2"

# Statistical Analysis: mix(C_VP_AMBER, black, 0.25).
C_VP_AMBER_STATS           = "#7E4A00"
C_VP_AMBER_STATS_DARK      = "#523000"
C_VP_AMBER_STATS_END       = "#9E7740"
C_VP_AMBER_STATS_HALO      = "#F0E9E0"
C_VP_AMBER_STATS_LIGHT     = "#F6F2ED"
C_VP_AMBER_STATS_HOVER     = "#ECE4D9"
C_VP_AMBER_STATS_GLOW      = "#D3B07E"
C_VP_AMBER_STATS_GLOW_SOFT = "#E2CAA8"

# Plots: mix(C_VP_AMBER, black, 0.48).
C_VP_AMBER_VIZ           = "#573300"
C_VP_AMBER_VIZ_DARK      = "#392100"
C_VP_AMBER_VIZ_END       = "#816640"
C_VP_AMBER_VIZ_HALO      = "#EBE7E0"
C_VP_AMBER_VIZ_LIGHT     = "#F3F1ED"
C_VP_AMBER_VIZ_HOVER     = "#E6E0D9"
C_VP_AMBER_VIZ_GLOW      = "#CFA870"
C_VP_AMBER_VIZ_GLOW_SOFT = "#DFC5A0"

# Progress bar, named for its role so widgets.py never names a hue.
C_PROGRESS_START = C_VP_AMBER_END
C_PROGRESS_END   = C_VP_AMBER_DARK


def _family(primary, dark, end, halo, light, hover, glow, glow_soft):
    fam = {"primary": primary, "primary_dark": dark, "grad_dark": dark,
           "grad_end": end, "halo": halo, "glow": glow,
           "glow_soft": glow_soft, "light_bg": light, "light_hover": hover}
    fam.update(accent_set(primary, dark))
    return fam


_MODE_THEMES = {
    "pupil": _family(C_VP_AMBER, C_VP_AMBER_DARK, C_VP_AMBER_END,
                     C_VP_AMBER_HALO, C_VP_AMBER_LIGHT, C_VP_AMBER_HOVER,
                     C_VP_AMBER_GLOW, C_VP_AMBER_GLOW_SOFT),
    "stats": _family(C_VP_AMBER_STATS, C_VP_AMBER_STATS_DARK,
                     C_VP_AMBER_STATS_END, C_VP_AMBER_STATS_HALO,
                     C_VP_AMBER_STATS_LIGHT, C_VP_AMBER_STATS_HOVER,
                     C_VP_AMBER_STATS_GLOW, C_VP_AMBER_STATS_GLOW_SOFT),
    "viz": _family(C_VP_AMBER_VIZ, C_VP_AMBER_VIZ_DARK, C_VP_AMBER_VIZ_END,
                   C_VP_AMBER_VIZ_HALO, C_VP_AMBER_VIZ_LIGHT,
                   C_VP_AMBER_VIZ_HOVER, C_VP_AMBER_VIZ_GLOW,
                   C_VP_AMBER_VIZ_GLOW_SOFT),
}
# Home and the welcome screen wear the app's own identity colour.
_MODE_THEMES["home"] = _MODE_THEMES["pupil"]

# ── Names the pages have always used, mapped onto the tokens ─────────────────
C_TILE      = C_SURFACE
C_BODY_BG   = C_APP_BG
C_MUTED     = C_TEXT_2
FONT_TITLE   = F_PAGE
FONT_SECTION = F_SECTION
FONT_LABEL   = F_BODY_B
FONT_NORMAL  = F_BODY
FONT_SMALL   = F_SMALL
FONT_MICRO   = F_CAPTION
FONT_BTN     = F_BUTTON
WIN_H_MIN    = WIN_MIN_H
BAR_W        = 520
BAR_H        = 6
PAD_X        = 28
PAD_Y_SEC    = 14
