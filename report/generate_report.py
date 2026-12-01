"""
Pupil analysis report.

One self-contained HTML file (figures are interactive Plotly plots, with
Plotly.js embedded so the file works offline) written to
``output/{Project}/(4) VisoPupil reports/Pupil analysis report.html``.

Sections, in reading order:
    1. Summary: animals, recordings, valid trials, conditions.
    2. Input contract and protocol: the checks of the inference station's
       output, the protocol and the experimenter's exclusions with their
       reasons.
    3. Detection quality: coverage per recording and per trial, coverage
       and exclusions by batch × group (batch is confounded with recording
       date and resolution), the station's original/CLAHE choices and the
       MEYE build behind each raw CSV.
    4. Stimulus timing: how each light edge was found (detected, paired,
       derived, nominal) per light, the measured shift from the protocol,
       and the light pulses the protocol does not explain.
    5. Group curves (animal-adjusted mean ± SD), with the assumption they
       rest on.
    6. Per-trial responses, as point clouds.
    7. Outliers removed, per metric and light × treatment × trial cell.
    8. Alerts: failed recordings, failed baseline minutes, segmentation
       checks (trials whose segmentation fails at light onset, videos whose
       two segmentations disagree, axes stored unsorted), negative and
       sub-threshold responses, animals missing conditions, empty
       per-animal cells.
    9. Every setting used, the protocol, and the station's own run
       settings.

Descriptive only: comparisons between conditions and groups are tested,
and reported, by Statistical Analysis.

Figures use the per-figure colour swatches every VisoSuite report shares
(_fig_card / _palette_html).
"""

import os
import re
import sys
sys.dont_write_bytecode = True

import html
import json
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.offline import get_plotlyjs

_C_PRIMARY      = "#A86200"   # VisoPupil amber
_C_ALERT = "#C62828"
_C_OK    = "#2E7D32"

_CITATION = {"tool_name": "VisoPupil", "version": "1.0",
             "upstream": "Mazziotti R. et al. (2021). MEYE: web app for "
                         "translational and real-time pupillometry. eNeuro "
                         "8(5):ENEURO.0122-21.2021. "
                         "doi:10.1523/ENEURO.0122-21.2021"}

# ── Plotly template ──────────────────────────────────────────────────────────

_PLOTLY_LAYOUT = dict(
    font=dict(family="Helvetica Neue, Helvetica, Arial, sans-serif",
              size=18, color="#2A3040"),
    paper_bgcolor="white",
    plot_bgcolor="#FBFCFE",
    hoverlabel=dict(bgcolor="white", bordercolor="#B8C2D0",
                     font_size=14, font_family="Helvetica Neue"),
    legend=dict(bgcolor="rgba(255,255,255,0.96)", bordercolor="#E5EBF3",
                 borderwidth=1, font=dict(size=16)),
    xaxis=dict(showgrid=False, showline=True, linewidth=1, ticklen=5, zeroline=False,
                linecolor="#B8C2D0", ticks="outside", tickcolor="#B8C2D0",
                tickfont=dict(size=15),
                title_font=dict(size=16, color="#2A3040")),
    yaxis=dict(showgrid=False, showline=True, linewidth=1, ticklen=5, zeroline=False,
                linecolor="#B8C2D0", ticks="outside", tickcolor="#B8C2D0",
                tickfont=dict(size=15),
                title_font=dict(size=16, color="#2A3040")),
    margin=dict(l=68, r=24, t=54, b=58),
)

_PLOTLY_CONFIG = {
    "displayModeBar": True,
    "displaylogo":    False,
    "responsive":     True,
    "modeBarButtonsToRemove": ["lasso2d", "select2d", "autoScale2d"],
    "toImageButtonOptions": {"format": "png", "scale": 10},
}

_AXIS_PUB = dict(
    showline=True, linecolor="#374151", linewidth=1.4,
    ticks="outside", tickcolor="#374151", ticklen=6,
    tickfont=dict(size=16, color="#111827"),
    showgrid=False, zeroline=False, mirror=False,
)


def _plotly_div(fig, div_id: str, height: int = 380) -> str:
    """Return a self-contained plotly HTML fragment (no plotly.js — it
    is injected once at document level)."""
    fig.update_layout(autosize=True, height=height, **_PLOTLY_LAYOUT)
    try:
        fig.update_xaxes(**_AXIS_PUB)
        fig.update_yaxes(**_AXIS_PUB)
    except Exception:
        pass
    try:
        fig.update_layout(legend=dict(bgcolor="rgba(0,0,0,0)",
                                             bordercolor="rgba(0,0,0,0)",
                                             borderwidth=0))
    except Exception:
        pass
    return fig.to_html(
        full_html=False, include_plotlyjs=False,
        div_id=div_id, config=_PLOTLY_CONFIG,
        default_width="100%", default_height=f"{height}px",
    )


def _plotly_js_script() -> str:
    """Return the entire plotly.js bundle inside a <script> tag so all
    figures work fully offline."""
    return f"<script>{get_plotlyjs()}</script>"


# ── Palette — the REAL VisoStats/VisoTrace/VisoRhythm report pattern ─────────
# Ported directly from VisoRhythm's own report/generate_report.py (itself
# ported from VisoStats' own report/stats_report.py, itself ported from
# VisoTrace's own Statistical Analysis report) — not approximated a fourth


PAL_DEFAULT = {"primary": _C_PRIMARY}
_ROLE_LABELS = {"primary": "Plot colour"}


def _palette_html(plot_id: str, roles=("primary",), role_labels=None,
                  defaults=None) -> str:
    """*defaults* lets a figure carry its own role->colour map (one
    swatch per group value) instead of the fixed single-role
    PAL_DEFAULT — falls back to PAL_DEFAULT when not given. roles=()
    (no role has a sensible single-colour meaning — e.g. a green/red
    threshold bar or a multi-tier stacked bar, where "recolour" isn't
    one swatch's job) renders no control at all, not an empty one:
    a swatch-less Reset button would be worse than no control, since
    it promises an action with nothing behind it."""
    if not roles:
        return ""
    defaults = defaults if defaults is not None else PAL_DEFAULT
    labels = dict(_ROLE_LABELS)
    if role_labels:
        labels.update(role_labels)
    inputs = "".join(
        f"<input type='color' value='{defaults[r]}' "
        f"title='{_esc(labels.get(r, r))} — click to recolour' "
        f"data-plot='{plot_id}' data-role='{r}'/>"
        for r in roles if r in defaults)
    if not inputs:
        return ""
    return (f"<div class='plot-palette' data-plot='{plot_id}'>{inputs}"
            f"<button class='pp-reset' data-plot='{plot_id}' "
            f"title='Reset colours'>Reset</button></div>")


def _fig_card(fig, div_id: str, title: str, height: int = 380,
              half: bool = False, roles=("primary",), role_labels=None,
              defaults=None) -> str:
    """One Plotly figure wrapped in the real `.fig-block`/`.fig-half` +
    `.plot-header`/`.plot-palette` anatomy. *title* renders as plain
    HTML-escaped text in the `<h3>`; bold weight comes from
    `.fig-subtitle`'s own CSS, not an inline `<b>` tag — so *fig*
    itself must carry no `title=` of its own. roles=() omits the
    palette control entirely (see _palette_html)."""
    plot_html = _plotly_div(fig, div_id, height=height)
    if not plot_html:
        return ""
    cls = "fig-half" if half else "fig-block"
    palette = _palette_html(div_id, roles, role_labels, defaults)
    return (f"<div class='{cls}' id='plot-{div_id}'>"
            f"<div class='plot-header'><h3 class='fig-subtitle'>"
            f"{_esc(title)}</h3>{palette}</div>"
            f"{plot_html}</div>")


# JS repaint engine, ported verbatim from VisoRhythm's own report (itself
# trimmed from VisoStats' own _PALETTE_JS): every figure here uses only
# `meta.role` + `meta.attr` (one colour, one or more attribute paths) —
# none need `attrs_alpha`/`role_map`/`colorscale_from`/`comparison`, which
# exist in VisoStats' own copy for volcano and heat-map figures this
# report has no equivalent of.
_PALETTE_JS = """
<script>
(function () {
  const DEFAULTS = __DEFAULTS__;
  function paletteFor(plotId) {
    const p = Object.assign({}, DEFAULTS);
    document.querySelectorAll(
      `.plot-palette input[type=color][data-plot="${plotId}"]`
    ).forEach(i => { p[i.dataset.role] = i.value; });
    return p;
  }
  function repaint(plotId) {
    const host = document.getElementById('plot-' + plotId);
    if (!host) return;
    const palette = paletteFor(plotId);
    host.querySelectorAll('.plotly-graph-div').forEach(div => {
      if (!div.data) return;
      div.data.forEach((trace, idx) => {
        const meta = trace.meta;
        if (!meta || !meta.role || !meta.attr) return;
        const attrs = Array.isArray(meta.attr) ? meta.attr : [meta.attr];
        const c = palette[meta.role] || DEFAULTS[meta.role] || DEFAULTS.primary;
        const updates = {};
        attrs.forEach(a => { updates[a] = c; });
        try { Plotly.restyle(div, updates, [idx]); } catch (e) {}
      });
    });
  }
  document.addEventListener('input', e => {
    if (e.target.matches('.plot-palette input[type=color]')) repaint(e.target.dataset.plot);
  });
  document.addEventListener('click', e => {
    if (!e.target.matches('.pp-reset')) return;
    const plotId = e.target.dataset.plot;
    document.querySelectorAll(
      `.plot-palette input[type=color][data-plot="${plotId}"]`
    ).forEach(i => { i.value = DEFAULTS[i.dataset.role]; });
    repaint(plotId);
  });
})();
</script>
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def _esc(s) -> str:
    """HTML-escape a value."""
    if s is None or (isinstance(s, float) and pd.isna(s)):
        return ""
    return html.escape(str(s))


def _fmt(v, decimals: int = 1) -> str:
    if v is None or (isinstance(v, float) and (np.isnan(v) or not np.isfinite(v))):
        return "—"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, float):
        return f"{v:.{decimals}f}"
    return str(v)


def _slug(s) -> str:
    """Filesystem/DOM-id-safe stem for a plot div id."""
    out = re.sub(r"[^a-zA-Z0-9]+", "-", str(s)).strip("-").lower()
    return out or "x"





# ── Report data ──────────────────────────────────────────────────────────────
PRE_DIR = "(1) preprocessing"
RESP_DIR = "(2) response"
REPORTS_ROOT = "(4) VisoPupil reports"
REPORT_NAME = "Pupil analysis report.html"

_QC_ROLES = {"pass": _C_OK, "fail": _C_ALERT}
_QC_ROLE_LABELS = {"pass": "Meets the coverage threshold",
                   "fail": "Below the coverage threshold"}
# The colour-blind-safe group order of group_curves.GROUP_PALETTE.
_GROUP_COLORS = ["#E69F00", "#882255", "#56B4E9", "#0072B2", "#D55E00",
                 "#009E73", "#CC79A7"]
# Light colours and outline of the stimulus marks (group_curves); white
# light is marked yellow.
_STIM_COLOURS = {"white": "#F2C200", "green": "#2CA02C", "blue": "#1F77B4",
                 "uv": "#6A5ACD", "violet": "#8A2BE2", "red": "#D62728",
                 "amber": "#FFB000", "yellow": "#F2C200", "cyan": "#17BECF",
                 "orange": "#FF7F0E"}


def _read(path, **kw):
    try:
        return pd.read_csv(path, **kw) if os.path.isfile(path) \
            else pd.DataFrame()
    except Exception:                                   # noqa: BLE001
        return pd.DataFrame()


def _load(root: str) -> dict:
    pre, resp = os.path.join(root, PRE_DIR), os.path.join(root, RESP_DIR)
    proto = {}
    path = os.path.join(resp, "protocol.json")
    if os.path.isfile(path):
        with open(path, encoding="utf-8") as fh:
            proto = json.load(fh)
    run_settings = {}
    rs = os.path.join(pre, "run_settings.json")
    if os.path.isfile(rs):
        try:
            with open(rs, encoding="utf-8") as fh:
                run_settings = json.load(fh)
        except (OSError, ValueError):
            run_settings = {}
    return {
        "qc": _read(os.path.join(pre, "pupil_qc.csv")),
        "timing": _read(os.path.join(pre, "stimulus_timing.csv")),
        "choice": _read(os.path.join(pre, "enhancement_choice.csv")),
        "provenance": _read(os.path.join(pre, "meye_provenance.csv")),
        "timing_checks": _read(os.path.join(pre,
                                            "stimulus_timing_checks.csv")),
        "contract": _read(os.path.join(pre, "contract_check.csv")),
        "exclusions": _read(os.path.join(pre, "exclusions.csv")),
        "run_settings": run_settings,
        "filter_version": proto.get("filter_version", ""),
        "failed": _read(os.path.join(pre, "failed_recordings.csv")),
        "trials": _read(os.path.join(resp, "per_trial.csv")),
        "trials_all": _read(os.path.join(resp, "per_trial_all.csv")),
        "outliers": _read(os.path.join(resp, "outliers.csv")),
        "flags": _read(os.path.join(resp, "summary_flags.csv")),
        "wide": _read(os.path.join(resp, "pupil_metrics_report.csv")),
        "curves": _read(os.path.join(resp, "group_curves.csv")),
        "protocol": proto.get("protocol") or {},
        "settings": proto.get("settings") or {},
    }


def _table(df: pd.DataFrame, cols, headers=None, num=()) -> str:
    headers = headers or cols
    head = "".join(f"<th>{_esc(h)}</th>" for h in headers)
    rows = []
    for _, r in df.iterrows():
        cells = []
        for c in cols:
            v = r.get(c)
            if c in num:
                cells.append(f"<td class='num'>{_fmt(v, 2) if isinstance(v, float) else _esc(v)}</td>")
            else:
                cells.append(f"<td>{_esc(v)}</td>")
        rows.append("<tr>" + "".join(cells) + "</tr>")
    return (f"<table class='compact'><thead><tr>{head}</tr></thead>"
            f"<tbody>{''.join(rows)}</tbody></table>")


def _group_map(wide: pd.DataFrame, group_col, group_cols=None):
    """{Mouse ID: group}: the animal's values in *group_cols* joined with
    " · " (the key the app's swatches use), or in *group_col*."""
    cols = list(group_cols or ([group_col] if group_col else []))
    if not cols or wide.empty or not all(c in wide.columns for c in cols):
        return {}
    from group_key import group_key
    out = {}
    for m, values in zip(wide["Mouse_ID"], wide[cols].itertuples(index=False)):
        if all(pd.notna(v) for v in values):
            out[str(m)] = " · ".join(group_key(v) for v in values)
    return out


# ── Sections ─────────────────────────────────────────────────────────────────
def _intro(project, d) -> str:
    n_rec = len(d["qc"])
    return f"""
<section class="intro">
  <p>This report summarises the Pupil analysis of project
  <b>{_esc(project)}</b>: {n_rec} recording(s) of the pupillary light
  reflex, cleaned, measured per trial and summarised per animal and per
  group. All figures are embedded, so the file can be shared or archived
  on its own.</p>
  <p class="muted">Reading order: the <b>summary</b>, then the <b>input
  contract and protocol</b>, <b>detection quality</b> and the <b>stimulus
  timing</b> the windows rest on, then the
  <b>group curves</b> and the <b>per-trial responses</b>, and last the
  <b>outliers removed</b> and the <b>alerts</b>. Every setting used is
  listed at the end.</p>
  <p class="reading-key">Use the swatches next to a title to recolour that
  plot; hover for detail; drag to zoom; the camera icon saves a PNG.
  Nothing here is a statistical test: Statistical Analysis's report is
  where conditions and groups are compared.</p>
</section>"""


def _summary(d) -> str:
    qc, t = d["qc"], d["trials_all"]
    analysed = int(qc["included"].fillna(False).astype(bool).sum()) \
        if "included" in qc else 0
    valid = int((~t["excluded"].astype(bool)).sum()) if "excluded" in t \
        else 0
    animals = d["wide"]["Mouse_ID"].nunique() if len(d["wide"]) else 0
    conds = sorted(t["condition"].unique()) if "condition" in t else []
    cards = [("Animals", str(animals), "", "in the per-animal table"),
             ("Recordings", str(analysed), f" / {len(qc)}",
              "analysed / found"),
             ("Valid trials", str(valid), f" / {len(t)}",
              "pre and stimulus windows ≥ coverage threshold"),
             ("Conditions", str(len(conds)), "", ", ".join(conds)[:80])]
    out = ['<section class="stat-grid">']
    for label, value, suffix, sub in cards:
        out.append(f'<div class="stat"><div class="stat-head"><span '
                   f'class="stat-pill">{_esc(label)}</span></div>'
                   f'<div class="stat-value">{value}<span class="stat-total">'
                   f'{_esc(suffix)}</span></div><div class="stat-sub">'
                   f'{_esc(sub)}</div></div>')
    out.append("</section>")
    return "\n".join(out)


def _fig_coverage(qc, threshold, div_id) -> str:
    if qc.empty or "coverage_pct" not in qc:
        return ""
    q = qc.dropna(subset=["coverage_pct"]).sort_values("coverage_pct")
    fig = go.Figure()
    for role in ("pass", "fail"):
        part = q[(q["coverage_pct"] >= threshold) == (role == "pass")]
        if part.empty:
            continue
        fig.add_trace(go.Bar(
            x=part["coverage_pct"], y=part["video"], orientation="h",
            marker=dict(color=_QC_ROLES[role]), name="",
            hovertemplate="%{y}: %{x:.1f} %<extra></extra>",
            meta={"role": role, "attr": ["marker.color"]}))
    fig.add_vline(x=threshold, line=dict(color="#000", width=1.2,
                                         dash="dash"))
    fig.update_layout(xaxis_title="Frames genuinely detected (%)",
                      xaxis_range=[0, 100], showlegend=False,
                      barmode="overlay",
                      yaxis=dict(tickmode="array", tickvals=list(q["video"]),
                                 ticktext=list(q["video"]),
                                 tickfont=dict(size=11)))
    return _fig_card(fig, div_id, "Coverage per recording",
                     height=max(300, 20 * len(q) + 120), half=True,
                     roles=("pass", "fail"), role_labels=_QC_ROLE_LABELS,
                     defaults=_QC_ROLES)


def _quality(d, group_map) -> str:
    qc, t = d["qc"], d["trials_all"]
    thr = 100 * float(d["settings"].get("min_coverage", 0.8))
    parts = [f"<section><h2>Detection quality</h2><p class='muted'>Coverage "
             f"is the share of frames MEYE genuinely detected (after the "
             f"confidence, blink, size and jump checks), never counting "
             f"interpolated frames. A trial needs {thr:.0f} % in its pre "
             f"and stimulus windows.</p>"]
    parts.append(f"<div class='fig-row'>{_fig_coverage(qc, thr, 'cov')}"
                 f"{_fig_trial_coverage(t, thr, 'trialcov')}</div>")
    if len(qc) and "batch" in qc:
        q = qc.copy()
        q["group"] = q["mouse_id"].astype(str).map(group_map).fillna("") \
            if group_map else ""
        agg = q.groupby(["batch", "group"], dropna=False).agg(
            recordings=("video", "count"),
            mean_coverage=("coverage_pct", "mean")).reset_index()
        if "excluded" in t:
            tt = t.copy()
            tt["group"] = tt["mouse_id"].astype(str).map(group_map) \
                .fillna("") if group_map else ""
            ex = tt.groupby(["batch", "group"], dropna=False)["excluded"] \
                .agg(["sum", "count"]).reset_index()
            agg = agg.merge(ex, on=["batch", "group"], how="left")
            agg["excluded_trials"] = [f"{int(s)} / {int(c)}" for s, c in
                                      zip(agg["sum"].fillna(0),
                                          agg["count"].fillna(0))]
        cols = ["batch", "group", "recordings", "mean_coverage",
                "excluded_trials"]
        heads = {"batch": "Batch", "group": "Group",
                 "recordings": "Recordings",
                 "mean_coverage": "Mean coverage (%)",
                 "excluded_trials": "Excluded trials"}
        parts.append("<h3>By batch and group</h3><p class='muted'>A batch "
                     "is one recording setup (frame rate, resolution, "
                     "date). Batch and group should be balanced; when they "
                     "are not, a batch effect can pass for a group "
                     "effect.</p>")
        use = [c for c in cols if c in agg]
        parts.append(_table(agg, use, [heads[c] for c in use],
                            num=("mean_coverage",)))
    if len(d["choice"]):
        c = d["choice"]
        n = int((c["chosen"] == "clahe").sum())
        parts.append(f"<h3>Original or CLAHE</h3><p class='muted'>The "
                     f"inference station ran MEYE on each video and on a "
                     f"contrast-enhanced (CLAHE) copy, and kept the CLAHE "
                     f"output only where it detected at least 2 coverage "
                     f"points more. {n} of {len(c)} recordings use it. "
                     f"CLAHE reads constriction about 0.05 lower on good "
                     f"recordings; the version is on every per-trial "
                     f"row.</p>")
        cols = [k for k in ("video", "coverage_original", "coverage_clahe",
                            "delta_pts", "chosen", "reason",
                            "filter_version") if k in c]
        heads = {"video": "Recording", "coverage_original": "Original (%)",
                 "coverage_clahe": "CLAHE (%)",
                 "delta_pts": "Difference (points)", "chosen": "Used",
                 "reason": "Why", "filter_version": "Filters"}
        parts.append(_table(c, cols, [heads[k] for k in cols],
                            num=("coverage_original", "coverage_clahe",
                                 "delta_pts")))
    pv = d["provenance"]
    if len(pv) and {"runtime", "device"} <= set(pv.columns):
        agg = pv.groupby(["runtime", "device"]).size().reset_index(name="n")
        parts.append("<h3>MEYE build</h3><p class='muted'>Which MEYE build "
                     "and device produced each raw CSV (per video in "
                     "meye_provenance.csv). TensorFlow and ONNX Runtime "
                     "builds give the same pupil area to within a frame "
                     "per video.</p>")
        parts.append(_table(agg, ["runtime", "device", "n"],
                            ["Runtime", "Device", "Raw CSVs"]))
    parts.append("</section>")
    return "".join(parts)


def _fig_trial_coverage(t, thr, div_id) -> str:
    if t.empty or "cov_stim_pct" not in t:
        return ""
    fig = go.Figure()
    rng = np.random.default_rng(3)
    for role in ("pass", "fail"):
        m = (~t["excluded"].astype(bool)) == (role == "pass")
        part = t[m]
        if part.empty:
            continue
        fig.add_trace(go.Scatter(
            x=part["cov_pre_pct"] + rng.uniform(-0.4, 0.4, len(part)),
            y=part["cov_stim_pct"], mode="markers", name="",
            text=part["video"] + " · trial " + part["trial"].astype(str),
            hovertemplate="%{text}<br>pre %{x:.0f} %, stimulus %{y:.0f} %"
                          "<extra></extra>",
            marker=dict(color=_QC_ROLES[role], size=7, opacity=0.7,
                        line=dict(color="white", width=0.6)),
            meta={"role": role, "attr": ["marker.color"]}))
    for line in (dict(x0=thr, x1=thr, y0=0, y1=100),
                 dict(x0=0, x1=100, y0=thr, y1=thr)):
        fig.add_shape(type="line", line=dict(color="#000", width=1,
                                             dash="dash"), **line)
    fig.update_layout(xaxis_title="Pre-window coverage (%)",
                      yaxis_title="Stimulus-window coverage (%)",
                      xaxis_range=[0, 102], yaxis_range=[0, 102],
                      showlegend=False)
    return _fig_card(fig, div_id, "Coverage per trial", height=340,
                     half=True, roles=("pass", "fail"),
                     role_labels={"pass": "Valid trial",
                                  "fail": "Excluded trial"},
                     defaults=_QC_ROLES)


def _source_kind(src) -> str:
    src = str(src)
    if src.startswith("nominal"):
        return "nominal"
    if src == "video":        # found from the LED's corneal reflection, outside the station
        return "detected"
    return src if src in ("detected", "paired") else "derived"


def _timing(d) -> str:
    tm = d["timing"]
    if tm.empty:
        return ""
    head = ("<section><h2>Stimulus timing</h2><p class='muted'>The trial "
            "windows start at each light's real onset, which the inference "
            "station found from the video's brightness: <b>detected</b> "
            "edges are brightness steps (or, where the timing file says "
            "<i>video</i>, edges of the LED's corneal reflection found in "
            "the video outside the station); <b>paired</b> ones come from the "
            "strongest pulse of the light's nominal length when an edge "
            "was missed; <b>derived</b> ones from the other edge plus or "
            "minus the light's duration; the rest are the protocol's "
            "<b>nominal</b> times (uv is mostly invisible to the camera). "
            "The same times align the group curves. Detection has not been "
            "validated against hand-annotated onsets.</p>")
    t = tm.copy()
    t["light"] = t["video"].map(_light_of(d))
    rows = []
    for edge in ("onset", "offset"):
        rows.append(t.assign(edge=edge,
                             kind=t[f"{edge}_source"].map(_source_kind)))
    ev = pd.concat(rows, ignore_index=True)
    counts = ev.groupby(["light", "kind"]).size().unstack(fill_value=0)
    for k in ("detected", "paired", "derived", "nominal"):
        if k not in counts:
            counts[k] = 0
    counts = counts[["detected", "paired", "derived", "nominal"]] \
        .reset_index()
    out = [head, "<h3>How the light edges were found</h3>",
           _table(counts, ["light", "detected", "paired", "derived",
                           "nominal"],
                  ["Light", "Detected", "Paired", "Derived", "Nominal"])]
    real = t[t["onset_source"].isin(("detected", "paired", "video"))]
    if len(real) and "nominal_onset" in real:
        m = real.assign(shift=real["onset"] - real["nominal_onset"])
        agg = m.groupby(["light", "trial"]).agg(
            recordings=("video", "count"), mean_shift_s=("shift", "mean"),
            sd_s=("shift", "std"),
            max_abs_s=("shift", lambda s: s.abs().max())).reset_index()
        out.append("<h3>Real minus nominal onset</h3>")
        out.append(_table(agg, ["light", "trial", "recordings",
                                "mean_shift_s", "sd_s", "max_abs_s"],
                          ["Light", "Trial", "Recordings", "Mean shift (s)",
                           "SD (s)", "Largest |shift| (s)"],
                          num=("mean_shift_s", "sd_s", "max_abs_s")))
    chk = d["timing_checks"]
    if len(chk):
        out.append(f"<h3>Light pulses the protocol does not explain</h3>"
                   f"<p class='muted'>{len(chk)} pulse(s) in "
                   f"{chk['video'].nunique()} recording(s): such a "
                   f"recording may not follow the protocol.</p>")
        cols = [c for c in ("video", "onset_s", "offset_s") if c in chk]
        out.append(_table(chk, cols, ["Recording", "Onset (s)",
                                      "Offset (s)"][:len(cols)],
                          num=("onset_s", "offset_s")))
    out.append("</section>")
    return "".join(out)


def _light_of(d) -> dict:
    qc = d["qc"]
    if len(qc) and {"video", "light"} <= set(qc.columns):
        return dict(zip(qc["video"], qc["light"]))
    return {}


def _contract(d) -> str:
    proto = d["protocol"] or {}
    trials = proto.get("trials") or []
    out = ["<section><h2>Input contract and protocol</h2><p class='muted'>"
           "VisoPupil reads the folder the inference station wrote: the "
           "chosen MEYE output per video, the manifest (frame rate, frame "
           "count, batch, version), the stimulus times and the protocol. "
           "Every check below either stopped the analysis or names what it "
           "left out.</p>"]
    if trials:
        tt = pd.DataFrame({"trial": [str(k) for k in
                                     range(1, len(trials) + 1)],
                           "onset": [f"{float(a):g}" for a, _b in trials],
                           "offset": [f"{float(b):g}" for _a, b in trials]})
        label = proto.get("label") or proto.get("name") or ""
        out.append(f"<h3>Protocol: {_esc(label)}</h3>")
        out.append(_table(tt, ["trial", "onset", "offset"],
                          ["Trial", "Nominal onset (s)",
                           "Nominal offset (s)"]))
    ex = d["exclusions"]
    out.append("<h3>Exclusions</h3>")
    if len(ex):
        e = ex.copy()
        e["what"] = ["whole recording" if str(k) in ("", "nan") else
                     f"trial {int(float(k))}" for k in e["trial"]]
        out.append("<p class='muted'>Recorded by the experimenter before "
                   "any analysis; an excluded recording is not analysed, an "
                   "excluded trial keeps its row, marked, and is masked in "
                   "the curves.</p>")
        out.append(_table(e, ["video", "what", "reason"],
                          ["Recording", "Excluded", "Reason"]))
    else:
        out.append("<p>None.</p>")
    c = d["contract"]
    out.append("<h3>Checks</h3>")
    if len(c):
        out.append(_table(c, ["level", "folder", "video", "message"],
                          ["Level", "Folder", "Recording", "Check"]))
    else:
        out.append("<p class='ok'>Every check passed.</p>")
    out.append("</section>")
    return "".join(out)


def _curves(d, group_colors) -> str:
    cv = d["curves"]
    if cv.empty:
        return ""
    cv = cv[cv["family"] == "response"]
    trials = (d["protocol"] or {}).get("trials") or []
    first = trials[0][0] if trials else 0.0
    figs = []
    series_all = list(dict.fromkeys(cv["series"]))
    # As in the PDF figures: with two or more groups, the colour is the
    # group's and the line style marks the treatment; with one group or
    # none, the colour marks the treatment.
    groups = [g for g in dict.fromkeys(cv["group"].fillna("").astype(str))
              if g]
    has_groups = len(groups) > 1
    treatments = list(dict.fromkeys(cv["treatment"].fillna("").astype(str)))
    defaults = {}
    for s in series_all:
        row = cv.loc[cv["series"] == s].iloc[0]
        grp = str(row["group"]) if pd.notna(row["group"]) else ""
        trt = str(row["treatment"]) if pd.notna(row["treatment"]) else ""
        if has_groups:
            defaults[s] = (group_colors or {}).get(grp) or (_GROUP_COLORS[
                groups.index(grp) % len(_GROUP_COLORS)] if grp
                else "#9E9E9E")
        else:
            # Compared by treatment, the treatment's own swatch.
            defaults[s] = (group_colors or {}).get(trt) or _GROUP_COLORS[
                treatments.index(trt) % len(_GROUP_COLORS)]
    dashes = ("solid", "dash", "dot", "dashdot")
    for light, sub in cv.groupby("light", sort=False):
        fig = go.Figure()
        # Each light marked by a triangle at its onset, under the time
        # axis's numbers, in the light's colour.
        stim = _STIM_COLOURS.get(str(light), "#F2C200")
        for on, _off in trials:
            fig.add_annotation(x=(on - first + 60) / 60.0, xref="x",
                               y=0, yref="paper", yanchor="top", yshift=-22,
                               text="▲", showarrow=False,
                               font=dict(color=stim, size=16))
        for series, ss in sub.groupby("series", sort=False):
            ss = ss[ss["time_s"] >= first - 60]
            x = (ss["time_s"] - first + 60) / 60.0
            m, e = ss["mean"], ss["spread"]
            c = defaults.get(series, _C_PRIMARY)
            n = ss.loc[m.notna(), "n"]
            # With one group, the treatment alone names the series.
            trt0 = ss["treatment"].iloc[0]
            name = str(trt0) if not has_groups and pd.notna(trt0) and \
                str(trt0) else series
            label = f"{name} (n = {int(n.min())}–{int(n.max())})" \
                if len(n) and n.min() != n.max() else \
                f"{name} (n = {int(n.max()) if len(n) else 0})"
            # One band per unbroken stretch: a masked minute must leave a
            # gap, not a polygon edge drawn across it.
            ok = (m.notna() & e.notna()).to_numpy()
            runs = np.split(np.arange(len(ok)),
                            np.where(np.diff(ok.astype(int)) != 0)[0] + 1)
            for run in runs:
                if not len(run) or not ok[run[0]]:
                    continue
                xr = x.iloc[run]
                fig.add_trace(go.Scatter(
                    x=pd.concat([xr, xr[::-1]]),
                    y=pd.concat([(m + e).iloc[run], (m - e).iloc[run][::-1]]),
                    fill="toself", fillcolor=c, opacity=0.18,
                    line=dict(width=0), hoverinfo="skip", showlegend=False,
                    meta={"role": series, "attr": ["fillcolor"]}))
            fig.add_trace(go.Scatter(
                x=x, y=m, mode="lines", name=label,
                line=dict(color=c, width=2.4, dash=(
                    dashes[treatments.index(str(ss["treatment"].iloc[0]
                                                if pd.notna(ss["treatment"]
                                                            .iloc[0]) else ""))
                           % len(dashes)] if has_groups else "solid")),
                hovertemplate="%{x:.2f} min: %{y:.1f} %<extra></extra>",
                meta={"role": series, "attr": ["line.color"]}))
        fig.add_hline(y=100, line=dict(color="#888", width=1, dash="dot"))
        fig.update_xaxes(title_standoff=30)
        fig.update_layout(xaxis_title="Time from a minute before the first "
                                      "light (min)",
                          yaxis_title="Pupil area (% baseline)",
                          legend=dict(orientation="h", y=1.12))
        roles = tuple(dict.fromkeys(sub["series"]))
        figs.append(_fig_card(fig, f"curve-{_slug(light)}",
                              f"Pupil response · {light} light", height=380,
                              roles=roles, role_labels={r: r for r in roles},
                              defaults=defaults))
    return (f"<section><h2>Group curves</h2><p class='muted'>"
            f"Animal-adjusted mean ± SD: each group's time course with every "
            f"animal's constant offset removed, so an animal entering or "
            f"leaving the average (a masked minute of poor detection) does "
            f"not make the curve jump. It assumes animals differ by a "
            f"constant offset. Where every animal is present it equals the "
            f"plain mean. A group curve's minimum is shallower than the mean "
            f"per-trial peak, because animals peak at different times. The "
            f"PDF figures (response, velocity, hippus, detection score, and "
            f"the response as a heatmap; adaptation and stimulus windows) are "
            f"in (2) response/figures. Each light is the triangle at its "
            f"onset on the time axis, in the light's colour."
            f"</p>{''.join(figs)}</section>")


def _fig_trial_cloud(t, metric, label, group_map, group_colors, div_id,
                     by_treatment=False):
    if t.empty or metric not in t:
        return ""
    t = t[~t["excluded"].astype(bool)].copy()
    if by_treatment:
        t["group"] = t["treatment"].fillna("").astype(str)
    else:
        t["group"] = t["mouse_id"].astype(str).map(group_map).fillna("") \
            if group_map else ""
    conds = list(dict.fromkeys(t["condition"]))
    trials = sorted(t["trial"].unique())
    groups = list(dict.fromkeys(t["group"])) or [""]
    defaults = {g or "primary": (group_colors or {}).get(g) or
                _GROUP_COLORS[i % len(_GROUP_COLORS)]
                for i, g in enumerate(groups)}
    slot = {(c, tr): i for i, (c, tr) in
            enumerate((c, tr) for c in conds for tr in trials)}
    rng = np.random.default_rng(7)
    band = 0.7 / max(1, len(groups))
    fig = go.Figure()
    for gi, g in enumerate(groups):
        part = t[t["group"] == g].dropna(subset=[metric])
        if part.empty:
            continue
        x = [slot[(c, tr)] + (gi - (len(groups) - 1) / 2) * band
             + rng.uniform(-band * 0.3, band * 0.3)
             for c, tr in zip(part["condition"], part["trial"])]
        fig.add_trace(go.Scatter(
            x=x, y=part[metric], mode="markers", name=g or "",
            text=part["video"], hovertemplate="%{text}: %{y:.3g}"
                                              "<extra></extra>",
            marker=dict(color=defaults[g or "primary"], size=7, opacity=0.75,
                        line=dict(color="white", width=0.6)),
            meta={"role": g or "primary", "attr": ["marker.color"]}))
    fig.update_layout(
        yaxis_title=label, showlegend=bool(group_map) or by_treatment,
        xaxis=dict(tickmode="array", tickvals=list(slot.values()),
                   ticktext=[f"{c}<br>trial {tr}" for c, tr in slot]))
    roles = tuple(g or "primary" for g in groups)
    return _fig_card(fig, div_id, label, height=360, roles=roles,
                     role_labels={r: r for r in roles}, defaults=defaults)


def _responses(d, group_map, group_colors, by_treatment=False) -> str:
    t = d["trials"]
    if t.empty:
        return ""
    figs = (_fig_trial_cloud(t, "constriction_ratio", "Constriction ratio",
                             group_map, group_colors, "cr", by_treatment)
            + _fig_trial_cloud(t, "recovery_pct", "Recovery (% baseline)",
                               group_map, group_colors, "rec",
                               by_treatment))
    return (f"<section><h2>Per-trial responses</h2><p class='muted'>Each "
            f"point is one valid trial, after outlier removal, by condition "
            f"and trial. The first light of a session often differs from "
            f"the later ones, which is why the statistics keep trials "
            f"apart.</p>{figs}</section>")


def _outliers(d) -> str:
    o = d["outliers"]
    rule = d["settings"].get("outlier_rule", "iqr")
    pct = float(d["settings"].get("outlier_pct_skip", 15.0))
    txt = ("Tukey's fences (Q1 − 1.5·IQR, Q3 + 1.5·IQR)" if rule == "iqr"
           else "a modified Z-score above 3.5" if rule == "modified_z"
           else "no rule (screening switched off)")
    head = (f"<section><h2>Outliers removed</h2><p class='muted'>Per metric, "
            f"within each light × treatment × trial cell holding at least 5 "
            f"values, values outside {txt} were removed: left empty for that "
            f"metric of that trial only, never replaced. When more than "
            f"{pct:g} % of a cell was flagged (or more than 2 values in a "
            f"cell of 20 or fewer), nothing was removed from it and the "
            f"values are only listed as kept. Every flagged value is in "
            f"outliers.csv, and the untouched data in per_trial_all.csv.</p>")
    if o.empty:
        return head + "<p class='ok'>No value was flagged.</p></section>"
    o = o.copy()
    o["trial"] = [("recording" if pd.isna(v) or v == "" else
                   str(int(float(v)))) for v in o["trial"]]
    act = o.get("action", pd.Series("removed", index=o.index)).astype(str)
    o["removed"] = act.str.startswith("removed").astype(int)
    o["kept"] = (~act.str.startswith("removed")).astype(int)
    agg = o.groupby(["metric", "condition", "trial"], dropna=False)[
        ["removed", "kept"]].sum().reset_index()
    return head + _table(agg, ["metric", "condition", "trial", "removed",
                               "kept"],
                         ["Metric", "Condition", "Trial", "Values removed",
                          "Flagged but kept"]) + "</section>"


def _alerts(d, group_map) -> str:
    alerts = []
    f = d["failed"]
    if len(f):
        alerts.append(("high", f"{len(f)} recording(s) could not be "
                       "analysed", "; ".join(
                           f"{r['video']}: {r['error']}"
                           for _, r in f.head(10).iterrows())))
    qc = d["qc"]
    if "cov_baseline_pct" in qc:
        thr = 100 * float(d["settings"].get("min_coverage", 0.8))
        bad = qc[pd.to_numeric(qc["cov_baseline_pct"], errors="coerce")
                 < thr]
        if len(bad):
            alerts.append(("mid", f"{len(bad)} recording(s) with a baseline "
                           "minute below the coverage threshold (no dark "
                           "adaptation, hippus or group curve)",
                           ", ".join(bad["video"].astype(str))))
    t = d["trials_all"]
    if "response_flag" in t:
        for flag, text, level in (
                ("negative", "trial(s) where the pupil was larger during the "
                 "light than before it", "high"),
                ("below_threshold", "trial(s) with a constriction below the "
                 "response threshold (no response to time)", "mid")):
            part = t[t["response_flag"] == flag]
            if len(part):
                by = part.groupby(["condition", "trial"]).size()
                alerts.append((level, f"{len(part)} {text}", "; ".join(
                    f"{c} trial {tr}: {n}" for (c, tr), n in by.items())))
    if "segmentation_flag" in t:
        flags = t["segmentation_flag"].fillna("").astype(str)
        for key, text in (
                ("abrupt_drop", "trial(s) where the major axis drops by more than 30 % "
                 "between two consecutive frames around light onset: the segmentation "
                 "fragments the pupil there, and their reflex measures are not reliable"),
                ("fast_t50", "trial(s) whose constriction reaches half its amplitude in "
                 "under 0.2 s, faster than the pupil responds: either the segmentation "
                 "fails at light onset or the light came on before the recorded onset "
                 "(check the stimulus timing)")):
            seg = t[flags == key]
            if len(seg):
                by = seg.groupby(["condition", "trial"]).size()
                alerts.append(("high", f"{len(seg)} {text}",
                               "; ".join(f"{c} trial {tr}: {n}" for (c, tr), n in by.items())))
    if "versions_agree_pct" in qc:
        agree = pd.to_numeric(qc["versions_agree_pct"], errors="coerce")
        low = qc[agree < 50]
        if len(low):
            alerts.append(("mid", f"{len(low)} recording(s) where the original "
                           "and contrast-enhanced segmentations agree on fewer "
                           "than half of the frames detected in both (major "
                           "axes within 5 %): the pupil may not be measurable "
                           "reliably in these videos",
                           ", ".join(f"{v} ({a:.0f} %)" for v, a in
                                     zip(low["video"], agree[agree < 50]))))
    if "axes_swapped_pct" in qc:
        sw = pd.to_numeric(qc["axes_swapped_pct"], errors="coerce")
        if (sw > 0).any():
            alerts.append(("info", "Ellipse axes stored unsorted by the station",
                           f"In {int((sw > 0).sum())} recording(s) (mean "
                           f"{sw[sw > 0].mean():.1f} % of frames) the column "
                           "named major axis held the smaller one; VisoPupil "
                           "uses the larger axis as the pupil diameter."))
    w = d["wide"]
    if len(w) and "condition" in t:
        conds = sorted(t["condition"].unique())
        missing = []
        have = t.groupby("mouse_id")["condition"].apply(set)
        for m, s in have.items():
            lack = [c for c in conds if c not in s]
            if lack:
                missing.append(f"{m} ({', '.join(lack)})")
        if missing:
            alerts.append(("mid", f"{len(missing)} animal(s) missing a "
                           "condition (unbalanced design)",
                           "; ".join(missing)))
    fl = d["flags"]
    if "summary_flag" in fl:
        ins = fl[fl["summary_flag"] == "insufficient_trials"]
        if len(ins):
            by = ins.drop_duplicates(["mouse_id", "condition"]) \
                .groupby("condition").size()
            alerts.append(("info", "Per-animal cells left empty for having "
                           "fewer valid trials than the minimum",
                           "; ".join(f"{c}: {n} animal(s)"
                                     for c, n in by.items())))
    if not alerts:
        return ("<section><h2>Alerts</h2><p class='ok'>Nothing to flag.</p>"
                "</section>")
    rows = "".join(f"<div class='alert alert-{lvl}'><div class='alert-title'>"
                   f"{_esc(title)}</div><div class='alert-body'>{_esc(body)}"
                   f"</div></div>" for lvl, title, body in alerts)
    return f"<section><h2>Alerts</h2>{rows}</section>"


_SETTING_LABELS = {
    "eye_score_min": "Minimum eye score", "pupil_score_min":
    "Minimum pupil score", "blink_score_max": "Maximum blink score",
    "area_floor_frac": "Area floor (fraction of baseline)",
    "area_jump_thr": "Size jump limit (ratio to the 11-frame median)",
    "baseline_rule": "Area baseline for the corrections",
    "coverage_rule": "Window coverage counted over",
    "d0_flags": "Frames removed as too large count as undetected",
    "d0_dark_end_s": "End of the dark phase for that check (s)",
    "hippus_norm_smooth_s": "Hippus normaliser smoothing (s)",
    "hippus_band_hz": "Hippus band (Hz)", "centroid_jump_px":
    "Centroid jump limit (px)", "hampel_k": "Hampel threshold (× MAD)",
    "hampel_window_s": "Hampel window (s)", "interp_short_frames":
    "Short-gap interpolation (frames)", "d0_enabled":
    "Remove areas far above the dark phase", "d0_factor":
    "Implausible-size factor (× dark 99th percentile)",
    "kinetic_window_s": "Kinetic filter window (s)", "hippus_window_s":
    "Hippus window (s)", "pre_s": "Pre-stimulus window (s)", "post_s":
    "Post-stimulus window (s)", "min_coverage": "Minimum window coverage",
    "response_threshold": "Response threshold (constriction ratio)",
    "peak_percentile": "Peak percentile", "outlier_rule": "Outlier rule",
    "iqr_k": "IQR multiplier", "min_valid_trials":
    "Minimum valid trials per animal and condition",
    "display_window_s": "Curve display smoothing (s)", "block_s":
    "Curve coverage block (s)", "fade_s": "Animal fade at gaps (s)",
    "min_n_eff": "Minimum effective n for a curve",
    "baseline_window_s": "Baseline window before the first light (s)",
    "pipr_early_s": "Early PIPR window (s)",
    "pipr_sustained_s": "Sustained PIPR window (s)",
    "modified_z": "Modified Z threshold", "outlier_min_cell":
    "Smallest cell screened for outliers",
    "outlier_pct_skip": "Keep a cell's outliers when flagged exceeds (%)",
    "outlier_max_n": "…or when more than this many are flagged",
    "outlier_max_n_cell_ceiling": "…in cells of at most this size",
}


def _settings(d) -> str:
    rows = "".join(
        f"<tr><td>{_esc(_SETTING_LABELS.get(k, k))}</td>"
        f"<td class='num mono'>{_esc(v)}</td></tr>"
        for k, v in d["settings"].items())
    trials = (d["protocol"] or {}).get("trials") or []
    proto = "".join(
        f"<tr><td>{k}</td><td class='num'>{float(a):g}</td>"
        f"<td class='num'>{float(b):g}</td></tr>"
        for k, (a, b) in enumerate(trials, start=1))
    station = ""
    if d["run_settings"]:
        station = ("<h3>Inference station</h3><p class='muted'>The station's "
                   "own run_settings.json, per station folder.</p><details>"
                   "<summary>Show</summary><pre class='mono'>"
                   + _esc(json.dumps(d["run_settings"], indent=2))
                   + "</pre></details>")
    fv = (f"<p class='muted'>Detection filters: {_esc(d['filter_version'])}"
          f"</p>" if d.get("filter_version") else "")
    return (f"<section><h2>Settings</h2><h3>Protocol</h3><table class="
            f"'compact'><thead><tr><th>Trial</th><th>Nominal onset (s)</th>"
            f"<th>Nominal offset (s)</th></tr></thead><tbody>{proto}</tbody>"
            f"</table><h3>Detection and metrics</h3>{fv}<table "
            f"class='compact'><tbody>{rows}</tbody></table>{station}"
            f"</section>")


_CSS = """
* { box-sizing: border-box; }
html { -webkit-font-smoothing: antialiased; -moz-osx-font-smoothing: grayscale; }
body {
  margin: 0;
  font-family: -apple-system, "Segoe UI", "Helvetica Neue", "Helvetica", Arial, sans-serif;
  background: #F1F4FA;
  color: #1A2233;
  line-height: 1.6;
}
.wrap { max-width: 1220px; margin: 0 auto; padding: 28px 24px 40px; }

/* ───────── Header ───────── */
header {
  position: relative;
  overflow: hidden;
  background:
    radial-gradient(1000px 300px at 90% -20%, rgba(216,184,140,0.35) 0%, transparent 60%),
    linear-gradient(135deg, #6D4000 0%, #A86200 35%, #BE8940 75%, #D8B88C 100%);
  color: white;
  padding: 22px 32px 22px;
  border-radius: 14px;
  margin-bottom: 22px;
  box-shadow: 0 6px 18px rgba(109, 64, 0, 0.25),
              0 2px 5px rgba(109, 64, 0, 0.15);
}
header::before {
  content: "";
  position: absolute; inset: 0;
  background: radial-gradient(circle at 12% 90%,
                              rgba(255,255,255,0.08) 0%, transparent 40%);
  pointer-events: none;
}
.header-wave {
  position: absolute;
  right: 0; top: 0;
  width: 55%; height: 100%;
  opacity: 0.85;
  pointer-events: none;
  overflow: visible;
}
.header-content { position: relative; z-index: 2; max-width: 62%; }
.eyebrow {
  display: inline-block;
  font-size: 10px; font-weight: 700;
  letter-spacing: 2px; text-transform: uppercase;
  color: rgba(255,255,255,0.72);
  padding: 3px 10px;
  border: 1px solid rgba(255,255,255,0.28);
  border-radius: 999px;
  margin-bottom: 8px;
  backdrop-filter: blur(6px);
}
header h1 {
  margin: 0;
  font-size: 26px; font-weight: 800;
  letter-spacing: -0.4px; line-height: 1.15;
  text-shadow: 0 1px 3px rgba(0,0,0,0.15);
}

/* ───────── Intro ───────── */
section.intro {
  background: white;
  padding: 22px 28px;
  margin-bottom: 20px;
  border-radius: 12px;
  border-left: 4px solid #A86200;
  box-shadow: 0 1px 4px rgba(168, 98, 0, 0.06);
}
section.intro p {
  margin: 0;
  font-size: 14.5px; color: #2A3040; line-height: 1.65;
}
section.intro b { color: #6D4000; font-weight: 700; }
.reading-key { margin-top: 14px !important;
                padding-top: 12px;
                border-top: 1px dashed #D5DEE9;
                font-size: 13px !important; color: #5F6D7A !important;
                line-height: 1.5 !important; }
.plot-header { display: flex; align-items: center;
                 justify-content: space-between; gap: 14px;
                 flex-wrap: wrap; }
.plot-header h3 { flex: 1 1 auto; }
.plot-palette { display: inline-flex; align-items: center; gap: 6px;
                  margin-bottom: 6px; flex-wrap: wrap; }
.plot-palette input[type="color"] { width: 20px; height: 20px;
       border: 1px solid #EEF2F7; border-radius: 4px; background: white;
       padding: 0; cursor: pointer; }
.pp-reset { padding: 2px 8px; background: transparent; color: #5F6D7A;
       border: 1px solid #EEF2F7; border-radius: 4px; font-size: 10.5px;
       font-weight: 600; cursor: pointer;
       font-family: -apple-system, "Segoe UI", Helvetica, Arial, sans-serif; }
.pp-reset:hover { background: #F9F4ED; color: #A86200;
       border-color: #A86200; }

/* ───────── Sections ───────── */
section {
  background: white;
  padding: 28px 32px;
  margin-bottom: 22px;
  border-radius: 12px;
  border: 1px solid #F5ECE0;
  box-shadow: 0 1px 4px rgba(168, 98, 0, 0.05);
}
h2 {
  color: #6D4000;
  margin: 0 0 20px 0;
  font-size: 21px; font-weight: 800;
  letter-spacing: -0.2px;
  padding-bottom: 12px;
  border-bottom: 2px solid #F5ECE0;
  position: relative;
}
h2::before {
  content: "";
  position: absolute; left: 0; bottom: -2px;
  width: 46px; height: 3px;
  background: linear-gradient(90deg, #A86200 0%, #D8B88C 100%);
  border-radius: 3px;
}
h3 {
  color: #A86200;
  margin: 24px 0 14px 0;
  font-size: 15px; font-weight: 700;
  letter-spacing: 0.1px;
}

/* ───────── Stat cards ───────── */
.stat-grid {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 16px;
  padding: 4px 0 !important;
  background: transparent !important;
  border: none !important;
  box-shadow: none !important;
}
.stat {
  position: relative;
  background: white;
  border: 1px solid #E5EBF3;
  border-radius: 14px;
  padding: 20px 22px 18px;
  overflow: hidden;
  transition: transform 0.18s ease, box-shadow 0.18s ease;
  box-shadow: 0 1px 3px rgba(168,98,0,0.04);
}
.stat::after {
  content: "";
  position: absolute; left: 0; top: 0; bottom: 0;
  width: 3px;
  background: linear-gradient(180deg, #A86200 0%, #D8B88C 100%);
}
.stat:hover {
  transform: translateY(-2px);
  box-shadow: 0 8px 20px rgba(168, 98, 0, 0.12);
}
.stat-head {
  display: flex; align-items: center; justify-content: space-between;
  margin-bottom: 10px;
}
.stat-pill {
  font-size: 10.5px; font-weight: 700;
  letter-spacing: 1.2px; text-transform: uppercase;
  color: #A86200;
  background: #F5ECE0;
  padding: 4px 10px;
  border-radius: 999px;
}
.stat-value {
  font-size: 30px; font-weight: 800;
  color: #6D4000;
  letter-spacing: -0.8px;
  font-variant-numeric: tabular-nums;
  line-height: 1.05;
  margin-bottom: 12px;
}
.stat-total { color: #6B7B93; font-weight: 600; font-size: 18px; }
.stat-sub {
  font-size: 11.5px; color: #6B7B93;
  font-weight: 500; line-height: 1.4;
}

/* ───────── Tables ───────── */
table { border-collapse: collapse; width: 100%; font-size: 13px; }
table.compact th, table.compact td {
  padding: 10px 14px; border-bottom: 1px solid #EEF2F7;
}
table.compact th {
  background: #F8F2EA;
  font-weight: 700; text-align: left;
  color: #A86200;
  text-transform: uppercase;
  letter-spacing: 0.6px; font-size: 11px;
}
table.compact tbody tr:hover td { background: #FCF9F4; }
table.wide { font-size: 13px; }
.num { text-align: right; font-variant-numeric: tabular-nums; }
.mono { font-family: "SF Mono", Menlo, Consolas, monospace; font-size: 11.5px; }
.label { font-weight: 700; color: #6D4000; }
.mute { color: #999; font-size: 11px; }

/* ───────── Figures (Plotly interactive) ───────── */
.fig-block {
  margin: 16px 0;
  background: #FBFCFE;
  padding: 14px;
  border-radius: 10px;
  border: 1px solid #EEF2F7;
}
.fig-block img { max-width: 100%; height: auto; border-radius: 4px; }
.fig-row {
  display: grid; grid-template-columns: repeat(2, 1fr);
  gap: 16px; margin: 16px 0;
}
.fig-half {
  background: #FBFCFE;
  padding: 12px;
  border-radius: 10px;
  border: 1px solid #EEF2F7;
  min-width: 0;
}
.fig-half img { max-width: 100%; height: auto; display: block; border-radius: 4px; }
.fig-half .plotly-graph-div,
.fig-block .plotly-graph-div { width: 100% !important; }
.fig-subtitle { margin: 0 0 4px; padding: 0; font-size: 12.5px;
                  font-weight: 700; color: #A86200; letter-spacing: 0.15px;
                  border: none; }
.js-plotly-plot .modebar { opacity: 0.55; transition: opacity 0.2s; }
.js-plotly-plot:hover .modebar { opacity: 1; }

/* ───────── Alerts ───────── */
.alert {
  padding: 14px 18px;
  margin: 10px 0;
  border-radius: 10px;
  border-left: 4px solid;
  background: #FBFCFE;
}
.alert-title { font-weight: 700; font-size: 14px; }
.alert-body  {
  font-size: 13px; color: #555; margin-top: 5px;
  word-break: break-word;
}
.alert-high { background: #FFF1F1; border-color: #C62828; }
.alert-high .alert-title { color: #B71C1C; }
.alert-mid  { background: #FFF6EA; border-color: #F57C00; }
.alert-mid  .alert-title { color: #B34700; }
.alert-info { background: #F9F4ED; border-color: #A86200; }
.alert-info .alert-title { color: #6D4000; }
.ok { color: #2E7D32; font-weight: 700; }

.hint {
  color: #6B7B93; font-size: 12px;
  margin: 8px 0 14px 0; font-style: italic;
}
.muted { color: #6B7B93; }
a { color: #A86200; text-decoration: none; font-weight: 600; }
a:hover { text-decoration: underline; color: #6D4000; }
footer {
  text-align: center;
  color: #6B7B93; font-size: 12px;
  margin-top: 30px; padding: 18px 14px;
  border-top: 1px solid #E5EBF3;
}
footer .foot-cite {
  font-size: 12.5px; color: #2A3040;
  margin-bottom: 4px; font-weight: 500;
}
footer .foot-cite b { color: #6D4000; font-weight: 700; }

/* ───────── Responsive ───────── */
@media (max-width: 900px) {
  .stat-grid { grid-template-columns: repeat(2, 1fr); }
  .fig-row { grid-template-columns: 1fr; }
  header h1 { font-size: 26px; }
  .header-content { max-width: 100%; }
  .header-wave { opacity: 0.35; width: 100%; }
}
@media (max-width: 560px) {
  .stat-grid { grid-template-columns: 1fr; }
}
"""




_HEADER_SVG = """
<svg class="header-wave" viewBox="0 0 480 140" preserveAspectRatio="xMaxYMid meet" aria-hidden="true">
  <defs>
    <linearGradient id="wg1" x1="0" x2="1" y1="0" y2="0">
      <stop offset="0"    stop-color="rgba(255,255,255,0)"/>
      <stop offset="0.35" stop-color="rgba(255,255,255,0.65)"/>
      <stop offset="1"    stop-color="rgba(255,255,255,0.15)"/>
    </linearGradient>
  </defs>
  <rect x="150" y="18" width="46" height="104" fill="rgba(255,255,255,0.12)"/>
  <rect x="290" y="18" width="46" height="104" fill="rgba(255,255,255,0.12)"/>
  <path d="M 40,40 L 150,40 C 158,40 160,96 172,98 L 196,99 C 214,99 222,52 250,46
           L 290,44 C 298,44 300,98 312,99 L 336,100 C 354,100 362,54 390,48 L 460,46"
        fill="none" stroke="url(#wg1)" stroke-width="2.8"
        stroke-linejoin="round" stroke-linecap="round"/>
</svg>
""".strip()


def generate_report(project: str, output_root: str, group_col: str = None,
                    group_colors: dict = None, group_cols=None) -> str:
    """Write the report and return its path. *output_root* is the
    project's "(1) Pupil analysis" folder; the report goes to the sibling
    "(4) VisoPupil reports" folder. *group_col* / *group_colors* colour the
    figures by the Compare-by column chosen in the app; *group_cols*, up
    to three columns joined with " · ", takes the place of *group_col*."""
    d = _load(output_root)
    group_map = _group_map(d["wide"], group_col, group_cols)
    # Treatment from the file names (not a metadata column): the figures
    # colour by each trial's or curve's own treatment.
    by_treatment = group_col == "Treatment" and not group_map
    reports_dir = os.path.join(os.path.dirname(output_root), REPORTS_ROOT)
    os.makedirs(reports_dir, exist_ok=True)
    path = os.path.join(reports_dir, REPORT_NAME)
    sections = [s for s in (
        _intro(project, d), _summary(d), _contract(d),
        _quality(d, group_map),
        _timing(d), _curves(d, group_colors),
        _responses(d, group_map, group_colors, by_treatment), _outliers(d),
        _alerts(d, group_map), _settings(d)) if s]
    defaults = dict(PAL_DEFAULT)
    defaults.update(_QC_ROLES)
    for i, s in enumerate(dict.fromkeys(d["curves"].get("series", []))):
        defaults.setdefault(s, _GROUP_COLORS[i % len(_GROUP_COLORS)])
    for i, g in enumerate(sorted(set(group_map.values()))):
        defaults[g] = (group_colors or {}).get(g) or \
            _GROUP_COLORS[i % len(_GROUP_COLORS)]
    if by_treatment:
        for i, g in enumerate(dict.fromkeys(
                d["trials"].get("treatment", pd.Series(dtype=str))
                .dropna().astype(str))):
            defaults[g] = (group_colors or {}).get(g) or \
                _GROUP_COLORS[i % len(_GROUP_COLORS)]
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>VisoPupil · {_esc(project)}</title>
<style>{_CSS}</style>
{_plotly_js_script()}
</head>
<body>
<div class="wrap">
  <header>
    {_HEADER_SVG}
    <div class="header-content">
      <div class="eyebrow">VisoPupil · Pupil analysis</div>
      <h1>{_esc(project)}</h1>
    </div>
  </header>
  {''.join(sections)}
  <footer>
    <div class="foot-cite"><b>Please cite:</b> {_esc(_CITATION['tool_name'])}
    v{_esc(_CITATION['version'])}, and for the pupil segmentation
    {_esc(_CITATION['upstream'])}</div>
    <div>Generated {stamp}</div>
  </footer>
</div>
{_PALETTE_JS.replace("__DEFAULTS__", json.dumps(defaults))}
</body>
</html>
"""
    with open(path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return path


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print('Usage: python generate_report.py "Project" '
              '"<output>/<Project>/(1) Pupil analysis"')
        sys.exit(1)
    print(generate_report(sys.argv[1], sys.argv[2]))
