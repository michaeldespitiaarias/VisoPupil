"""
The statistical report: one self-contained HTML file.

Plotly is embedded in the file, so the report opens in any browser with
no network. The module is identical in every VisoSuite application; the
application's name, the word for the unit measured, the colours of the
report chrome and any application-specific sentence of the methods
paragraph are read from helpers/app_profile.py. "sig", "pos",
"accent" and "up" are data roles, coloured with the profile's data
colour, distinct from the chrome and from the fixed blue of "down", with
which "up" is paired in the fold-change volcano.
"""
from __future__ import annotations

import html
import json as _json
import os

import numpy as np
import pandas as pd

from result_tables import (add_sensitivity, factor_terms,  # noqa: E402
                           methods_text, results_table_html)

import sys as _sys

_HELPERS = os.path.join(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__))), "helpers")
if _HELPERS not in _sys.path:
    _sys.path.insert(0, _HELPERS)
from app_profile import (APP_NAME, BRAND, SUBJECT_WORD,  # noqa: E402
                         extra_methods, level_of, measure_base)

# Report chrome (the application's Statistical Analysis tone) and the data
# colour, from the application profile; no tkinter import is needed, so the
# report can be generated without a display.
C_BRAND = BRAND["primary"]
C_BRAND_DARK = BRAND["dark"]
C_BRAND_LIGHT = BRAND["light"]
C_DATA_ACCENT = BRAND["data"]
C_TEXT = "#1A2233"
C_MUTED = "#6B7B93"
C_BORDER = "#E5E7EB"

# Data-encoding roles.
PAL_DEFAULT = {
    "sig":    C_DATA_ACCENT,  # significant (survives BH-FDR)
    "ns":     "#B0B7B4",    # non-significant
    "pos":    "#0D8B6F",    # positive effect direction (spine envelope)
    "neg":    "#E57373",    # negative effect direction (spine envelope)
    "accent": C_DATA_ACCENT,  # heat-map high end, p-curve, discovery curve
    "up":     C_DATA_ACCENT,  # log2 FC above the threshold (increase)
    "down":   "#1565C0",    # log2 FC below the threshold (decrease)
    "mid":    "#B0B7B4",    # between thresholds, or not significant
    "bubble_mid": "#F0AF52",  # borderline bucket, its own picker/role
}
# One colour per measurement family in Family coherence (colour-blind
# safe order, then darker variants).
FAMILY_COLOURS = ["#E69F00", "#0072B2", "#D55E00", "#009E73", "#CC79A7",
                  "#56B4E9", "#882255", "#5D6D7E", "#B8860B", "#1B4F72",
                  "#8E3B14", "#0B5345"]
PAL_DEFAULT.update({f"fam{i}": c for i, c in enumerate(FAMILY_COLOURS)})
_ROLE_LABELS = {
    "sig": "Significant (survives BH-FDR)",
    "ns": "Not significant",
    "pos": "Positive effect direction",
    "neg": "Negative effect direction",
    "accent": "Curve / heat-map high end",
    "up": "log₂ FC above threshold (increase)",
    "down": "log₂ FC below threshold (decrease)",
    "mid": "Between thresholds, or not significant",
    "bubble_mid": "Borderline (0.05 ≤ q < 0.10)",
}

SECTIONS = ("effect_matrix", "significance_landscape", "effect_distribution",
            "effect_vs_n", "family_coherence", "robustness",
            "pairwise_effects")

_FONT = "'Helvetica Neue', Helvetica, Arial"
_AXIS_PUB = dict(showline=True, linecolor="#374151", linewidth=1.4,
                 ticks="outside", tickcolor="#374151", ticklen=6,
                 tickfont=dict(size=13, color="#111827"),
                 showgrid=False, zeroline=False, mirror=False)
_HOVERLABEL = dict(bgcolor="white", bordercolor=C_BRAND,
                   font=dict(size=13, color="#111827"))
PLOTLY_CONFIG = {"displayModeBar": True, "displaylogo": False,
                 "responsive": True,
                 "toImageButtonOptions": {"format": "png", "scale": 10}}


def _esc(v):
    return html.escape("" if v is None else str(v))


def _apply_pub_axes(fig):
    try:
        fig.update_xaxes(**_AXIS_PUB)
        fig.update_yaxes(**_AXIS_PUB)
    except Exception:
        pass
    return fig


def _fig_frag(fig, first):
    """A figure's raw HTML, with no wrapping card — used inside both the
    single-plot and the two-plot (fig-row) layouts. Plotly itself is
    embedded once in the document head by build_report, so no figure
    carries it and a section that draws nothing (or fails) cannot leave
    the report without it. `first` is kept for the section builders'
    shared signature."""
    return _apply_pub_axes(fig).to_html(
        full_html=False, include_plotlyjs=False,
        config=PLOTLY_CONFIG)


def _palette_html(plot_id, roles, role_labels=None):
    labels = dict(_ROLE_LABELS)
    if role_labels:
        labels.update(role_labels)
    inputs = "".join(
        f"<input type='color' value='{PAL_DEFAULT[r]}' "
        f"title='{_esc(labels.get(r, r))} — click to recolour' "
        f"data-plot='{plot_id}' data-role='{r}'/>"
        for r in roles if r in PAL_DEFAULT)
    return (f"<div class='plot-palette' data-plot='{plot_id}'>{inputs}"
            f"<button class='pp-reset' data-plot='{plot_id}' "
            f"title='Reset colours'>Reset</button></div>")


def _single_card(plot_id, subtitle, roles, body, role_labels=None):
    """One figure filling the section, VisoTrace's .fig-block anatomy."""
    return (f"<div class='fig-block' id='plot-{plot_id}'>"
            f"<div class='plot-header'><h3 class='fig-subtitle'>"
            f"{_esc(subtitle)}</h3>"
            f"{_palette_html(plot_id, roles, role_labels)}</div>"
            f"{body}</div>")


def _mini_card(plot_id, subtitle, roles, body, role_labels=None,
              extra_header_html=""):
    """Half-width figure for a two-plot section, VisoTrace's .fig-half."""
    return (f"<div class='fig-half' id='plot-{plot_id}'>"
            f"<div class='plot-header'><h3 class='fig-subtitle'>"
            f"{_esc(subtitle)}</h3>"
            f"<div class='plot-header-tools'>{extra_header_html}"
            f"{_palette_html(plot_id, roles, role_labels)}</div></div>"
            f"{body}</div>")


def _comparison_select_html(plot_id, contrasts):
    """Native <select> naming which two groups the fold-change volcano
    currently shows. VisoTrace's own control, ported directly: no "all"
    entry, because a fold change is a statement about one pair — showing
    several at once would put different comparisons on the same axes and
    leave the x-axis without a single meaning. Absent entirely with fewer
    than two contrasts, since there is nothing to choose between."""
    if not contrasts or len(contrasts) < 2:
        return ""
    options = "".join(f"<option value='{_esc(c)}'>{_esc(c)}</option>"
                      for c in contrasts)
    return (f"<label class='plot-chan-wrap' "
           f"title='Which two groups this view compares'>"
           f"<span>Comparison</span>"
           f"<select class='plot-comparison' data-plot='{plot_id}'>"
           f"{options}</select></label>")


def _hint(msg):
    return f"<div class='fig-hint'>{_esc(msg)}</div>"


_CSS = f"""
<style>
 :root {{ --brand:{C_BRAND}; --brand-dark:{C_BRAND_DARK};
          --brand-light:{C_BRAND_LIGHT}; --text:{C_TEXT};
          --text-2:#4E5867; --muted:{C_MUTED}; --border:{C_BORDER};
          --surface:#FFFFFF; --page:#F5F6F8; --surface-alt:#FAFBFC;
          --warn:#8A5300; --warn-bg:#FFF7E6; }}
 * {{ box-sizing:border-box; }}
 body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",
        "Helvetica Neue",Helvetica,Arial,sans-serif; background:var(--page);
        color:var(--text); line-height:1.6; font-size:15px;
        -webkit-font-smoothing:antialiased; }}
 .wrap {{ max-width:1180px; margin:0 auto; padding:32px 24px 56px; }}
 header {{ background:var(--surface); border:1px solid var(--border);
           border-top:3px solid var(--brand); border-radius:10px;
           padding:22px 28px; margin-bottom:16px; }}
 .header-content {{ display:flex; flex-direction:column; gap:4px; }}
 header h1 {{ margin:0; font-size:26px; font-weight:700;
              letter-spacing:-.3px; line-height:1.2; color:var(--text);
              text-wrap:balance; }}
 .eyebrow {{ font-size:11px; font-weight:700; letter-spacing:1.4px;
             text-transform:uppercase; color:var(--brand); }}
 section.intro {{ background:var(--surface); padding:20px 28px;
                  margin-bottom:16px; border-radius:10px;
                  border:1px solid var(--border); }}
 section.intro p {{ margin:0; font-size:15px; color:var(--text-2);
                    line-height:1.65; max-width:78ch; }}
 section.intro b {{ color:var(--text); font-weight:650; }}
 .reading-key {{ margin-top:12px !important; padding-top:12px;
                 border-top:1px solid var(--border);
                 font-size:13px !important; color:var(--muted) !important;
                 line-height:1.5 !important; }}
 section {{ background:var(--surface); border:1px solid var(--border);
            border-radius:10px; padding:24px 28px; margin-bottom:16px; }}
 h2 {{ color:var(--text); margin:0 0 6px; font-size:19px; font-weight:700;
       letter-spacing:-.2px; }}
 h2 + .muted, h2 + p {{ margin-top:0; }}
 .stat-grid {{ display:grid; grid-template-columns:repeat(4,1fr); gap:12px;
              margin-top:14px; }}
 @media (max-width:860px) {{ .stat-grid {{ grid-template-columns:1fr 1fr; }} }}
 .stat {{ background:var(--surface-alt); border:1px solid var(--border);
          border-radius:8px; padding:16px 18px 14px; }}
 .stat-head {{ display:flex; align-items:baseline;
              justify-content:space-between; margin-bottom:6px; }}
 .stat-pill {{ font-size:11px; font-weight:700; letter-spacing:.8px;
              text-transform:uppercase; color:var(--muted); }}
 .stat-pct {{ font-size:13px; font-weight:700; color:var(--brand);
             font-variant-numeric:tabular-nums; }}
 .stat-pct-unit {{ font-size:10px; opacity:.7; margin-left:1px; }}
 .stat-value {{ font-size:28px; font-weight:700; color:var(--text);
               letter-spacing:-.5px; font-variant-numeric:tabular-nums;
               line-height:1.1; margin-bottom:10px; }}
 .stat-sep {{ color:var(--border); font-weight:500; margin:0 2px; }}
 .stat-total {{ color:var(--muted); font-weight:600; font-size:20px; }}
 .stat-bar {{ height:4px; background:var(--brand-light); border-radius:2px;
             overflow:hidden; margin-bottom:8px; }}
 .stat-fill {{ height:100%; background:var(--brand); border-radius:2px; }}
 .stat-sub {{ font-size:12px; color:var(--muted); line-height:1.4; }}
 /* Caution reads as caution, not as brand identity. */
 .stat.warn {{ background:var(--warn-bg); border-color:#F0D9A8; }}
 .stat.warn .stat-pill, .stat.warn .stat-pct {{ color:var(--warn); }}
 .stat.warn .stat-fill {{ background:#C98A1A; }}
 .muted {{ color:var(--muted); font-size:14px; max-width:80ch; }}
 table.plain {{ border-collapse:collapse; width:100%; margin-top:12px;
               font-size:14px; }}
 table.plain th {{ text-align:left; font-size:11px; font-weight:700;
                  letter-spacing:.8px; text-transform:uppercase;
                  color:var(--muted); padding:8px 10px;
                  border-bottom:1px solid var(--border); }}
 table.plain td {{ padding:9px 10px; border-bottom:1px solid var(--border);
                  vertical-align:top; }}
 table.plain td.var {{ font-weight:600; white-space:nowrap; }}
 .table-scroll {{ overflow-x:auto; }}
 .cfg-toggle summary {{ cursor:pointer; font-size:13px; font-weight:600;
        color:var(--brand); padding:8px 0; }}
 .cfg-body {{ margin-top:10px; padding:12px 14px; background:var(--surface-alt);
        border:1px solid var(--border); border-radius:8px;
        font-family:"SF Mono",Menlo,Consolas,monospace; font-size:12.5px;
        color:var(--text); white-space:pre-wrap; word-break:break-word;
        overflow-x:auto; }}
 .fig-block {{ margin:10px 0 4px; background:var(--surface); padding:12px;
              border-radius:8px; border:1px solid var(--border); }}
 .fig-block > div {{ width:100% !important; }}
 .fig-row {{ display:grid; grid-template-columns:1fr 1fr; gap:12px;
            margin:10px 0 4px; }}
 .fig-half {{ background:var(--surface); padding:12px; border-radius:8px;
             border:1px solid var(--border); min-width:0; }}
 .fig-half > div {{ width:100% !important; }}
 .fig-subtitle {{ margin:0 0 4px; padding:0; font-size:13px;
                  font-weight:650; color:var(--text); border:none; }}
 .fig-hint {{ font-size:13px; color:var(--muted); margin:8px 4px 0; }}
 .js-plotly-plot .modebar {{ opacity:.6; transition:opacity .2s; }}
 .js-plotly-plot:hover .modebar {{ opacity:1; }}
 @media (max-width:960px) {{ .fig-row {{ grid-template-columns:1fr; }} }}
 .plot-header {{ display:flex; align-items:center;
                 justify-content:space-between; gap:14px;
                 flex-wrap:wrap; }}
 .plot-header h3 {{ flex:1 1 auto; }}
 .plot-palette {{ display:inline-flex; align-items:center; gap:6px;
                  margin-bottom:6px; }}
 .plot-palette input[type=color] {{ width:20px; height:20px;
        border:1px solid var(--border); border-radius:4px; background:#fff;
        padding:0; cursor:pointer; }}
 .pp-reset {{ padding:2px 8px; background:transparent; color:var(--muted);
        border:1px solid var(--border); border-radius:4px; font-size:11px;
        font-weight:600; cursor:pointer; font-family:inherit; }}
 .pp-reset:hover {{ background:var(--brand-light); color:var(--brand);
        border-color:var(--brand); }}
 .plot-chan-wrap {{ display:inline-flex; align-items:center; gap:6px;
        font-size:12px; color:var(--muted); }}
 .plot-chan-wrap > span {{ font-weight:600; color:var(--text-2); }}
 .plot-comparison {{ padding:4px 8px; border:1px solid var(--border);
        border-radius:6px; background:#fff; color:var(--text);
        font-size:12px; font-weight:500; cursor:pointer; }}
 .plot-comparison:hover, .plot-comparison:focus-visible {{
        border-color:var(--brand); outline:none; }}
 :focus-visible {{ outline:2px solid var(--brand); outline-offset:2px; }}
 @media print {{
   body {{ background:#fff; }}
   section, header, section.intro {{ break-inside:avoid; }}
   .plot-palette, .pp-reset, .reading-key {{ display:none; }}
 }}
</style>
"""

# JS repaint engine, extended from VisoTrace's own _rm/_rm_pt scheme:
#   meta.role + meta.attr        -> one colour, one or more attributes
#   meta.attrs_alpha             -> {attr: alpha|null}, each its own alpha
#   meta.role_map                -> {role: [point indices]}, per-point array
#   meta.colorscale_from         -> heat-map colourscale rebuilt from one hex
_PALETTE_JS = """
<script>
(function () {
  const DEFAULTS = __DEFAULTS__;

  function hexToRgba(hex, alpha) {
    const r = parseInt(hex.slice(1, 3), 16),
          g = parseInt(hex.slice(3, 5), 16),
          b = parseInt(hex.slice(5, 7), 16);
    return `rgba(${r},${g},${b},${alpha})`;
  }
  function colourFor(palette, role, alpha) {
    const hex = palette[role] || DEFAULTS[role] || DEFAULTS.sig;
    return (alpha != null) ? hexToRgba(hex, alpha) : hex;
  }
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
        if (!meta) return;
        const updates = {};
        if (meta.attrs_alpha) {
          Object.entries(meta.attrs_alpha).forEach(([attr, alpha]) => {
            updates[attr] = colourFor(palette, meta.role, alpha);
          });
        } else if (meta.role && meta.attr) {
          const attrs = Array.isArray(meta.attr) ? meta.attr : [meta.attr];
          const c = colourFor(palette, meta.role, meta.alpha);
          attrs.forEach(a => { updates[a] = c; });
        }
        if (meta.role_map) {
          const current = trace.marker && trace.marker.color;
          const n = (trace.x && trace.x.length) || (trace.y && trace.y.length) || 0;
          let arr = Array.isArray(current) && current.length === n
            ? current.slice() : new Array(n).fill(colourFor(palette, 'ns'));
          Object.entries(meta.role_map).forEach(([role, indices]) => {
            const c = colourFor(palette, role);
            indices.forEach(i => { arr[i] = c; });
          });
          // Wrapped one level deeper, as for the heat-map colourscale:
          // restyle's per-trace-index broadcasting reads a bare array as
          // "one value per trace" against the one-element traceIndices
          // array below, not "this whole array is the value for the one
          // trace", so an unwrapped per-point array would collapse into
          // one colour for every point.
          updates[meta.attr || 'marker.color'] = [arr];
        }
        if (meta.colorscale_from) {
          const end = colourFor(palette, meta.colorscale_from);
          // Wrapped one level deeper than it looks like it should need:
          // restyle's per-trace-index broadcasting otherwise reads the
          // two [pos, colour] stops as two separate trace updates.
          updates.colorscale = [[[0, '#FFFFFF'], [1, end]]];
        }
        if (Object.keys(updates).length) {
          try { Plotly.restyle(div, updates, [idx]); } catch (e) {}
        }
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
  // Comparison dropdown: shows only the traces whose meta.comparison
  // matches the selected pair. A fold change describes one pair, so this
  // is visibility, not colour — repaint() is not involved.
  function applyComparisonFilter(plotId) {
    const host = document.getElementById('plot-' + plotId);
    const div = host && host.querySelector('.plotly-graph-div');
    if (!div || !div.data) return;
    const sel = document.querySelector(
      `select.plot-comparison[data-plot="${plotId}"]`);
    if (!sel) return;
    const visibility = div.data.map(t =>
      !(t.meta && t.meta.comparison) || t.meta.comparison === sel.value);
    try { Plotly.restyle(div, {visible: visibility}); } catch (e) {}
  }
  document.addEventListener('change', e => {
    if (e.target.matches('select.plot-comparison')) {
      applyComparisonFilter(e.target.dataset.plot);
    }
  });
})();
</script>
"""


def _stat_card(label, k, t, sub, extra_cls=""):
    """VisoTrace's own rich card: pill label, optional percentage in the
    header, big value with an optional "/ total" denominator, a progress
    bar for proportional cards, and a sub-line. Ported field for field
    from its `_card()` (Overview section of the Statistical Analysis
    report)."""
    show_pct = t is not None
    pct = (100.0 * k / t) if (show_pct and t) else 0.0
    head_pct = (f"<span class='stat-pct'>{pct:.1f}"
               f"<span class='stat-pct-unit'>%</span></span>"
               if show_pct else "")
    denom = (f"<span class='stat-sep'> / </span>"
            f"<span class='stat-total'>{t}</span>" if show_pct else "")
    bar = (f"<div class='stat-bar'>"
          f"<div class='stat-fill' style='width:{pct:.1f}%'></div></div>"
          if show_pct else "")
    cls = f"stat {extra_cls}".strip()
    return (f"<div class='{cls}'>"
           f"<div class='stat-head'><span class='stat-pill'>{_esc(label)}"
           f"</span>{head_pct}</div>"
           f"<div class='stat-value'>{k}{denom}</div>{bar}"
           f"<div class='stat-sub'>{_esc(sub)}</div></div>")


def _overview(summary, meta):
    n_vars = summary["variable"].nunique() if "variable" in summary else 0
    n_rows = len(summary)
    alpha = meta.get("alpha", 0.05)
    sig_raw = int((pd.to_numeric(summary.get("p_value"), errors="coerce")
                   < alpha).sum())
    q = pd.to_numeric(summary.get("p_value_fdr_bh"), errors="coerce")
    sig_fdr = int((q < alpha).sum())
    warn = "" if sig_fdr == sig_raw else "warn"

    cards = "".join([
        _stat_card("Measurements", n_vars, None,
                  "distinct measurements analysed"),
        _stat_card("Tests run", n_rows, None,
                  "significance tests performed"),
        _stat_card(f"Sig. raw (p < {alpha})", sig_raw, n_rows,
                  "significant before multiple-testing correction"),
        _stat_card(f"Sig. FDR (q < {alpha})", sig_fdr, n_rows,
                  "survive Benjamini-Hochberg correction", warn),
    ])
    return ('<section><h2>Overview</h2>'
            '<p class="muted">Study-wide counts. <b>Significant (raw)</b> '
            'is the naive count before correcting for multiple testing; '
            '<b>BH-FDR</b> is what survives correction — the honest '
            'number to report.</p>'
            f'<div class="stat-grid">{cards}</div></section>')


def _not_analysed(rows):
    """Measurements that were asked for but produced no result, with the
    reason. Listed rather than left out: a measurement missing from every
    figure would otherwise read as one that simply showed nothing."""
    if not rows:
        return ""
    split = any(r.get("stratum") for r in rows)
    head = "<th>Measurement</th>" + ("<th>Subset</th>" if split else "") \
        + "<th>Reason</th>"
    body = "".join(
        "<tr><td class='var'>" + _esc(r.get("variable", "")) + "</td>"
        + ("<td>" + _esc(str(r.get("stratum") or "").split("=", 1)[-1])
           + "</td>" if split else "")
        + "<td>" + _esc(r.get("reason", "")) + "</td></tr>"
        for r in rows)
    n = len({r.get("variable") for r in rows})
    noun = "measurement" if n == 1 else "measurements"
    return ('<section><h2>Not analysed</h2>'
            f'<p class="muted">{n} {noun} selected for this analysis '
            'produced no result, so none of the figures below include '
            f'{"it" if n == 1 else "them"}.</p>'
            '<div class="table-scroll"><table class="plain">'
            f'<thead><tr>{head}</tr></thead><tbody>{body}</tbody>'
            '</table></div></section>')


def _tagline(meta, summary=None):
    """The intro paragraph: the factors tested and the methods paragraph
    written from the tests that actually ran (result_tables.methods_text),
    plus a stratum addendum when the run was split."""
    project = meta.get("project") or meta.get("source") or "this project"
    terms = factor_terms(summary) if summary is not None else []
    if not terms:
        terms = list(meta.get("compare_cols") or []) + \
            list(meta.get("within_cols") or [])
    interactions = (summary is not None and "term" in summary.columns
                    and summary["term"].astype(str)
                    .str.contains(" x | × |:", regex=True).any())
    line = (f"Statistical analysis for project <b>{_esc(project)}</b>, "
            f"testing <b>{_esc(', '.join(terms) or 'the declared design')}"
            f"</b>{' and their interactions' if interactions else ''}. "
            + _esc(methods_text(summary, meta.get("subject_word")
                                or SUBJECT_WORD))
            + _esc(extra_methods(summary))
            if summary is not None else
            f"Statistical analysis for project <b>{_esc(project)}</b>.")
    stratify_col = meta.get("stratify_col")
    stratum_level = meta.get("stratum_level")
    if stratum_level:
        line += (f" This report shows the analysis restricted to "
                f"<b>{_esc(stratum_level)}</b>.")
    elif stratify_col:
        line += f" Stratified by <b>{_esc(stratify_col)}</b>."
    return line


def _configuration(meta):
    """Collapsed by default, VisoTrace's own <details>/<summary> pattern:
    the settings matter for reproducing a result, not for reading one.
    Dumped as JSON, matching VisoTrace's own `_config_block()` — a plain
    key/value listing hides nesting (preprocessing settings inside the
    run's settings) that JSON keeps explicit."""
    cfg = {
        "design": meta.get("design"),
        "module": meta.get("module"),
        "compare_cols": meta.get("compare_cols") or [],
        "within_cols": meta.get("within_cols") or [],
        "stratify_col": meta.get("stratify_col"),
        "subject_col": meta.get("subject_col"),
        "posthoc": meta.get("posthoc_mode"),
        "reference_group": meta.get("reference_group"),
        "significance_level": meta.get("alpha", 0.05),
        "correction": "Benjamini-Hochberg FDR, within (split, term)",
        "preprocessing": meta.get("preprocessing") or {},
    }
    try:
        cfg_text = _json.dumps(cfg, indent=2, default=str)
    except Exception:
        cfg_text = str(cfg)
    return ('<section><h2>Configuration</h2>'
            '<p class="muted">Every setting that shaped these numbers, so '
            'the analysis can be repeated exactly.</p>'
            '<details class="cfg-toggle">'
            '<summary>Show / hide the exact settings used for this run'
            '</summary>'
            f'<pre class="cfg-body">{_esc(cfg_text)}</pre>'
            '</details></section>')


# ─── shared numeric readers ─────────────────────────────────────────────
def _num(df, col):
    if col in df.columns:
        return pd.to_numeric(df[col], errors="coerce")
    return pd.Series(np.nan, index=df.index, dtype=float)


def _factor_col(summary):
    """"term" on multi-factor output; "compare_col" on the single-factor
    engine (hypothesis_contrast.py), which has no "term" column at all."""
    if "term" in summary.columns:
        return "term"
    if "compare_col" in summary.columns:
        return "compare_col"
    return None


def _jitter_ties(y, seed=42):
    """Tie-jitter for a −log10(q) axis: BH-FDR's monotonicity can force
    several nearby p-values to share the exact same q, which would stack
    their dots exactly on top of each other. A small spread keeps every
    point clickable; the hover still reports the true q."""
    y = pd.Series(y).copy()
    rng = np.random.default_rng(seed)
    counts = y.round(6).value_counts()
    dup = set(counts[counts > 1].index)
    return y.apply(lambda v: v + rng.uniform(-0.04, 0.04)
                   if round(v, 6) in dup else v)


# ─── 1. Effect matrix (heat map) ─────────────────────────────────────────
def _fig_heatmap(summary, alpha):
    import plotly.graph_objects as go
    col = _factor_col(summary)
    if col is None:
        return _hint("No factor column to lay out.")
    eff = _num(summary, "effect_size").abs()
    q = _num(summary, "p_value_fdr_bh")
    d = summary.assign(_eff=eff, _q=q).dropna(subset=["_eff"])
    if d.empty:
        return _hint("No effect size could be estimated.")
    piv_e = d.pivot_table(index="variable", columns=col, values="_eff",
                          aggfunc="max")
    piv_q = d.pivot_table(index="variable", columns=col, values="_q",
                          aggfunc="max").reindex(index=piv_e.index,
                                                 columns=piv_e.columns)
    order = piv_e.abs().max(axis=1).sort_values(ascending=False).index
    piv_e, piv_q = piv_e.loc[order], piv_q.reindex(index=order)

    def _cell(v, c, e, q):
        if pd.isna(e):
            return f"<b>{v}</b><br>{c}<br>(no data)<extra></extra>"
        q_s = "—" if pd.isna(q) else f"{q:.3g}"
        flag = ("<br><b style='color:#FE8603'>✓ survives BH-FDR</b>"
                if (not pd.isna(q)) and q < alpha else "")
        return (f"<b>{v}</b><br>{c}<br>|effect| = {e:.3g}<br>"
               f"q (BH-FDR) = {q_s}{flag}<extra></extra>")
    hover = [[_cell(v, c, piv_e.loc[v, c], piv_q.loc[v, c])
             for c in piv_e.columns] for v in piv_e.index]

    fig = go.Figure(go.Heatmap(
        z=piv_e.values, x=[str(c) for c in piv_e.columns],
        y=[str(i) for i in piv_e.index],
        colorscale=[[0, "#FFF9F2"], [1, PAL_DEFAULT["accent"]]],
        colorbar=dict(thickness=12, len=0.72, tickfont=dict(size=13)),
        text=hover, hovertemplate="%{text}", hoverongaps=False,
        meta={"colorscale_from": "accent"}))
    fig.update_layout(
        height=max(240, min(26 * len(piv_e) + 100, 800)),
        margin=dict(l=190, r=20, t=10, b=50),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=_FONT, size=11, color="#374151"),
        xaxis=dict(side="top", tickfont=dict(size=13)),
        yaxis=dict(autorange="reversed", tickfont=dict(size=13)),
        hoverlabel=_HOVERLABEL)
    return _fig_frag(fig, first=True)


# ─── 2. Effect-size volcano ───────────────────────────────────────────────
def _fig_volcano_effect(summary, alpha, first):
    import plotly.graph_objects as go
    eff = _num(summary, "effect_size")
    q = _num(summary, "p_value_fdr_bh")
    d = summary.assign(_eff=eff, _q=q).dropna(subset=["_eff", "_q"])
    if d.empty:
        return _hint("No measurement produced both an effect size and a "
                     "corrected p-value.")
    d = d.assign(_y=_jitter_ties(
        (-np.log10(d["_q"].clip(lower=1e-20))).clip(upper=20.0)))
    sig = d["_q"] < alpha
    roles = np.where(sig, "sig", "ns").tolist()

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=d["_eff"], y=d["_y"], mode="markers",
        marker=dict(color=[PAL_DEFAULT[r] for r in roles], size=9,
                   line=dict(color="white", width=1), opacity=0.7),
        text=d["variable"],
        hovertemplate="<b>%{text}</b><br>effect = %{x:.3g}<br>"
                     "-log10(q) = %{y:.2f}<extra></extra>",
        showlegend=False,
        meta={"role_map": {r: [i for i, rr in enumerate(roles) if rr == r]
                          for r in set(roles)}, "attr": "marker.color"}))
    fig.add_shape(type="line", x0=0, x1=1, xref="paper",
                 y0=-np.log10(alpha), y1=-np.log10(alpha),
                 line=dict(color="#000000", width=1.5, dash="dash"))
    fig.add_annotation(xref="paper", x=1.01, y=-np.log10(alpha),
                       xanchor="left", yanchor="middle",
                       text=f"q = {alpha}", showarrow=False,
                       font=dict(size=12, color="#000000"))
    fig.update_layout(
        height=380, margin=dict(l=54, r=72, t=20, b=44),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=_FONT, size=11, color="#374151"),
        xaxis=dict(title="<b>Effect size</b>"),
        yaxis=dict(title="<b>-log₁₀(q-value)</b>"),
        hoverlabel=_HOVERLABEL)
    return _fig_frag(fig, first)


# ─── 3. log2 fold-change volcano ──────────────────────────────────────────
# A biologically-scaled companion to the effect-size volcano: x is the
# fold change in the raw group means (log2), not a standardised effect
# size, so it reads directly as "how much did the measurement move".
# +-1 (2x / 0.5x, the standard genomics convention) is the magnitude
# threshold — a point earns "up"/"down" colour only once it clears BOTH
# this and FDR significance, everything else stays "mid".
LFC_THRESH = 1.0   # log2(2.0): dashed threshold lines sit at x = -1, +1


def _stratum_subset(df, stratum_level):
    """The rows of *df* in one Split-by level ("Col=value", several joined
    by " / "), or *df* whole for an unsplit run."""
    if not stratum_level or str(stratum_level) == "all":
        return df
    try:
        from group_key import group_key
    except ImportError:                                  # pragma: no cover
        group_key = str
    keep = pd.Series(True, index=df.index)
    for part in str(stratum_level).split(" / "):
        if "=" not in part:
            continue
        col, val = part.split("=", 1)
        if col in df.columns:
            keep &= df[col].map(group_key) == group_key(val)
    return df[keep]


def _level_label(column, family):
    """The level a measurement column holds within its family: the one
    the application profile reads from the name, or what remains of the
    name once the family's is removed."""
    label = level_of(column)
    if label:
        return str(label)
    rest = str(column).replace(str(family), "", 1).strip("_ ")
    return rest or str(column)


def _order_levels(pairs):
    """(level, column) pairs ordered by numeric value when every level is
    a number, low < medium < high for those words, and in table order
    otherwise."""
    def _as_number(text):
        try:
            return float(str(text).replace(",", ".").rstrip(
                "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ "))
        except ValueError:
            return None
    values = [_as_number(lv) for lv, _c in pairs]
    if pairs and all(v is not None for v in values):
        return [p for _v, p in sorted(zip(values, pairs), key=lambda t: t[0])]
    words = {"low": 0, "mid": 1, "medium": 1, "high": 2}
    if pairs and all(str(lv).lower() in words for lv, _c in pairs):
        return sorted(pairs, key=lambda p: words[str(p[0]).lower()])
    return list(pairs)


def _family_levels(variable, columns, families=None):
    """The (level, column) pairs of a repeated-measures family, in level
    order: the columns declared for it (*families*, as VisoStats' level
    families are), or those whose measure, as the application profile
    reads it from the name, is *variable*. Empty for a plain column."""
    columns = list(columns)
    declared = (families or {}).get(str(variable))
    if declared:
        cols = [c for c in declared if c in columns]
        return [(str(c), c) for c in cols]
    pairs = [(_level_label(c, variable), c) for c in columns
             if c != variable and measure_base(c) == str(variable)]
    if not pairs:
        suffix = f"_{variable}"
        pairs = [(c[: -len(suffix)], c) for c in columns
                 if c.endswith(suffix) and len(c) > len(suffix)]
    return _order_levels(pairs)


def _fig_volcano_lfc(summary, alpha, first, preprocessed_path, factor,
                     reference_group, stratum_level=None,
                     families=None):
    import plotly.graph_objects as go
    if not preprocessed_path or not factor or not os.path.isfile(
            preprocessed_path):
        return _hint("No preprocessed table available for the fold-change "
                     "volcano."), []
    try:
        df_pre = pd.read_csv(preprocessed_path)
    except Exception:
        return _hint("Preprocessed data unavailable."), []
    if factor not in df_pre.columns:
        return _hint(f"'{factor}' is not a column in the preprocessed "
                     "table."), []
    df_pre = _stratum_subset(df_pre, stratum_level)

    q_col = _num(summary, "p_value_fdr_bh")
    d = summary.assign(_q=q_col)
    # A multi-term engine (nway_anova/mixed_anova/rm_anova_nway) writes
    # one row per (variable, term) — main effect of A, main effect of B,
    # the interaction, and so on. Fold change here is always computed
    # against *factor* alone (the run's own primary factor), so only the
    # row that actually tested that factor's own main effect is kept;
    # otherwise the same raw-mean fold change would be plotted once per
    # unrelated term, each paired with that other term's own q-value —
    # visually duplicate x-positions stacked at different heights that
    # do not describe what their own y-axis claims. hypothesis_contrast's
    # own output has no "term" column (nothing to disambiguate: every
    # row already is one variable's own single test against *factor*),
    # so those rows are kept as they are.
    if "term" in d.columns:
        d = d[d["term"].isna() | (d["term"].astype(str) == factor)]
    rows = []
    # The actual reference level used per variable, so the axis can name
    # it — VisoTrace's own reasoning: "saying so is what keeps the reader
    # from having to guess what the ratio is against." A explicit choice
    # may still fall back to the first level for a variable that doesn't
    # have it (e.g. a level absent after filtering), so this is the level
    # actually applied, not merely the one requested.
    ref_used = []
    for _idx, r in d.iterrows():
        var = str(r["variable"])
        if var in df_pre.columns:
            # The ordinary case: this row's own variable IS a literal
            # preprocessed.csv column.
            level_cols = [(None, var)]
        else:
            # A family row (level, phase, Stimulation or condition
            # families): its own results name the family, not a literal
            # column — the real per-level data lives in one column per
            # level, each ending "_{var}" (e.g. "entrainment_IS"/
            # "re_entrainment_IS" for family "IS"). Expand into one
            # fold-change point per level rather than silently
            # dropping every family row, which is what left this
            # volcano showing only the 1-2 non-family variables a real
            # run also happens to carry.
            level_cols = _family_levels(var, df_pre.columns, families)
        for level, col in level_cols:
            series = pd.to_numeric(df_pre[col], errors="coerce")
            groups = [(g, series[df_pre[factor] == g].dropna())
                     for g in sorted(df_pre[factor].dropna().unique())]
            groups = [(g, s) for g, s in groups if len(s) >= 2]
            if len(groups) < 2:
                continue
            means = {g: float(s.mean()) for g, s in groups}
            if any(m <= 0 for m in means.values()):
                continue  # log2 undefined for non-positive means
            a = (reference_group if reference_group in means
                else sorted(means)[0])
            ref_used.append(a)
            label = f"{var} ({level})" if level else var
            for b in sorted(g for g in means if g != a):
                rows.append({"variable": label, "lfc": float(np.log2(
                    means[b] / means[a])), "q": r["_q"],
                            "contrast": f"{b} vs {a}"})
    if not rows:
        return _hint("Fold-change volcano is not available for this "
                     "dataset (no measurement has strictly positive means "
                     "in every group)."), []

    dd = pd.DataFrame(rows).dropna(subset=["q"])
    if dd.empty:
        return _hint("No measurement has both a fold change and a "
                     "corrected p-value."), []
    dd = dd.assign(_y=_jitter_ties(
        (-np.log10(dd["q"].clip(lower=1e-20))).clip(upper=20.0)))
    sig = dd["q"] < alpha
    dd = dd.assign(_role=np.where(
        ~sig, "mid", np.where(dd["lfc"] > LFC_THRESH, "up",
                              np.where(dd["lfc"] < -LFC_THRESH, "down",
                                      "mid"))))

    # One trace PER CONTRAST, not one merged trace — a fold change is a
    # statement about one pair, so showing several at once would put
    # different comparisons on the same axes and leave the x-axis without
    # a single meaning. Only the first is visible on load, matching the
    # comparison <select>'s own default; the rest stay in the figure,
    # toggled by that selector's change handler in the JS below.
    contrast_order = sorted(dd["contrast"].dropna().unique())
    fig = go.Figure()
    for i, contrast in enumerate(contrast_order):
        sub = dd[dd["contrast"] == contrast].reset_index(drop=True)
        roles = sub["_role"].tolist()
        fig.add_trace(go.Scatter(
            x=sub["lfc"], y=sub["_y"], mode="markers",
            marker=dict(color=[PAL_DEFAULT[r] for r in roles], size=9,
                       line=dict(color="white", width=1), opacity=0.7),
            text=[f"{v} · {c}" for v, c in zip(sub["variable"],
                                                   sub["contrast"])],
            hovertemplate="<b>%{text}</b><br>log₂ FC = %{x:.3g}<br>"
                         "-log10(q) = %{y:.2f}<extra></extra>",
            showlegend=False, visible=(i == 0),
            meta={"role_map": {r: [j for j, rr in enumerate(roles)
                                   if rr == r] for r in set(roles)},
                 "attr": "marker.color", "comparison": contrast}))
    fig.add_shape(type="line", x0=0, x1=1, xref="paper",
                 y0=-np.log10(alpha), y1=-np.log10(alpha),
                 line=dict(color="#000000", width=1.5, dash="dash"))
    for x0 in (LFC_THRESH, -LFC_THRESH):
        fig.add_vline(x=x0, line=dict(color="#000000", width=1.2,
                                      dash="dash"))
    fig.add_annotation(xref="x", x=LFC_THRESH, yref="paper", y=1.02,
                       xanchor="left", yanchor="bottom",
                       text=f"|FC| = {2 ** LFC_THRESH:.2f}×",
                       showarrow=False, font=dict(size=11, color="#374151"))
    fig.add_vline(x=0, line=dict(color="#374151", width=0.8))

    # Name the reference on the axis. When none was explicitly chosen the
    # first level was used, and saying so is what keeps the reader from
    # having to guess what the ratio is against — this is the answer to
    # "where is the reference group", made visible on the plot itself
    # rather than only inside the Report step's picker. Every contrast
    # here shares the same reference, so one label serves all of them.
    ref_label = ref_used[0] if ref_used else factor
    if not reference_group:
        ref_label = f"{ref_label}, first level"
    fig.update_layout(
        height=380, margin=dict(l=54, r=20, t=20, b=44),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=_FONT, size=11, color="#374151"),
        xaxis=dict(title=f"<b>log₂ fold change</b> (vs. {_esc(ref_label)})"),
        yaxis=dict(title="<b>-log₁₀(q-value)</b>"),
        hoverlabel=_HOVERLABEL)
    return _fig_frag(fig, first), contrast_order


# ─── 4. Rank spine ─────────────────────────────────────────────────────
def _fig_spine(summary, alpha, first):
    import plotly.graph_objects as go
    eff = _num(summary, "effect_size")
    q = _num(summary, "p_value_fdr_bh")
    n = _num(summary, "n_total")
    d = summary.assign(_eff=eff, _q=q, _n=n).dropna(subset=["_eff"]).copy()
    if d.empty:
        return _hint("No effect size could be estimated.")
    d["abs_eff"] = d["_eff"].abs()
    d = d.sort_values("abs_eff", ascending=False).reset_index(drop=True)
    d["rank"] = np.arange(len(d)) + 1
    sig = (d["_q"] < alpha).fillna(False)
    roles = np.where(sig, "sig", "ns").tolist()
    sizes = np.nan_to_num(np.clip(np.sqrt(d["_n"].fillna(1)) * 3 + 6,
                                  4, 14), nan=6.0)
    cutoff = int(d.loc[sig, "rank"].max()) if sig.any() else None

    fig = go.Figure()
    eff_pos, eff_neg = d["_eff"].clip(lower=0), d["_eff"].clip(upper=0)
    fig.add_trace(go.Scatter(
        x=d["rank"], y=eff_pos, mode="lines",
        line=dict(color="rgba(13,139,111,.55)", width=.5, shape="spline"),
        fill="tozeroy", fillcolor="rgba(13,139,111,.14)",
        hoverinfo="skip", showlegend=False,
        meta={"role": "pos", "attrs_alpha": {"line.color": .55,
                                             "fillcolor": .14}}))
    fig.add_trace(go.Scatter(
        x=d["rank"], y=eff_neg, mode="lines",
        line=dict(color="rgba(229,115,115,.55)", width=.5, shape="spline"),
        fill="tozeroy", fillcolor="rgba(229,115,115,.12)",
        hoverinfo="skip", showlegend=False,
        meta={"role": "neg", "attrs_alpha": {"line.color": .55,
                                             "fillcolor": .12}}))
    stem_x, stem_y = [], []
    for x, y in zip(d["rank"], d["_eff"]):
        stem_x += [x, x, None]
        stem_y += [0, y, None]
    fig.add_trace(go.Scatter(x=stem_x, y=stem_y, mode="lines",
                             line=dict(color="rgba(107,123,127,.35)",
                                     width=1),
                             hoverinfo="skip", showlegend=False))
    fig.add_hline(y=0, line=dict(color="#374151", width=1.2))
    fig.add_trace(go.Scatter(
        x=d["rank"], y=d["_eff"], mode="markers",
        marker=dict(color=[PAL_DEFAULT[r] for r in roles], size=sizes,
                   line=dict(color="white", width=1.2), opacity=0.7),
        text=d["variable"],
        hovertemplate="<b>#%{x} · %{text}</b><br>"
                     "effect = %{y:.3g}<extra></extra>",
        showlegend=False,
        meta={"role_map": {r: [i for i, rr in enumerate(roles) if rr == r]
                          for r in set(roles)}, "attr": "marker.color"}))
    if cutoff is not None:
        fig.add_vline(x=cutoff + 0.5,
                     line=dict(color="#000000", width=1.2, dash="dash"),
                     annotation_text=f"FDR cutoff (rank {cutoff})",
                     annotation_position="top right")
    fig.update_layout(
        height=380, margin=dict(l=54, r=14, t=20, b=44),
        paper_bgcolor="white", plot_bgcolor="#FBFDFC",
        font=dict(family=_FONT, size=11, color="#374151"),
        xaxis=dict(title="<b>Rank (|effect| descending)</b>"),
        yaxis=dict(title="<b>Effect size (signed)</b>"),
        hoverlabel=_HOVERLABEL)
    return _fig_frag(fig, first)


# ─── 5. Effect-size distribution (violin) ────────────────────────────────
def _fig_shape(summary, alpha, first):
    import plotly.graph_objects as go
    eff = _num(summary, "effect_size").abs()
    q = _num(summary, "p_value_fdr_bh")
    d = summary.assign(_eff=eff, _q=q).dropna(subset=["_eff"])
    if d.empty:
        return _hint("No effect sizes to plot.")
    sig = (d["_q"] < alpha).fillna(False)
    ns_vals, sig_vals = d.loc[~sig, "_eff"], d.loc[sig, "_eff"]

    def _stats(vals, label):
        if len(vals) == 0:
            return f"<b>{label}</b><br>n = 0<extra></extra>"
        return (f"<b>{label}</b><br>n = {len(vals)}<br>"
               f"mean = {np.mean(vals):.3g}<br>"
               f"median = {np.median(vals):.3g}<extra></extra>")

    fig = go.Figure()
    if len(ns_vals):
        fig.add_trace(go.Violin(
            y=ns_vals, x=["Non-significant"] * len(ns_vals),
            line=dict(color=PAL_DEFAULT["ns"], width=1.8),
            fillcolor="rgba(176,183,180,.28)",
            points="all", pointpos=0, jitter=.15,
            marker=dict(color=PAL_DEFAULT["ns"], size=7, opacity=0.6),
            meanline=dict(visible=True, color=PAL_DEFAULT["ns"], width=2),
            box_visible=False, spanmode="hard", showlegend=False,
            hovertemplate=_stats(ns_vals.values, "Non-significant"),
            meta={"role": "ns", "attrs_alpha": {"line.color": None,
                                               "marker.color": None,
                                               "meanline.color": None,
                                               "fillcolor": .28}}))
    if len(sig_vals):
        fig.add_trace(go.Violin(
            y=sig_vals, x=["Significant"] * len(sig_vals),
            line=dict(color=PAL_DEFAULT["sig"], width=1.8),
            fillcolor="rgba(254,134,3,.22)",
            points="all", pointpos=0, jitter=.15,
            marker=dict(color=PAL_DEFAULT["sig"], size=7, opacity=0.6),
            meanline=dict(visible=True, color=PAL_DEFAULT["sig"], width=2),
            box_visible=False, spanmode="hard", showlegend=False,
            hovertemplate=_stats(sig_vals.values, "Significant (q < α)"),
            meta={"role": "sig", "attrs_alpha": {"line.color": None,
                                                "marker.color": None,
                                                "meanline.color": None,
                                                "fillcolor": .22}}))
    fig.update_layout(
        height=380, margin=dict(l=54, r=14, t=20, b=44),
        paper_bgcolor="white", plot_bgcolor="#FBFDFC",
        font=dict(family=_FONT, size=11, color="#374151"),
        # "group" mode reserves a per-category offset slot sized for
        # however many traces the FIGURE holds overall, even though
        # each of these two traces only ever occupies its own,
        # different x-category — that draws both violins off-centre
        # from their own tick label.
        # "overlay" draws each trace centred on its own x-value with
        # no such phantom offset, which is what a genuine one-violin-
        # per-category chart needs.
        yaxis=dict(title="<b>|effect size|</b>"), violinmode="overlay",
        hoverlabel=_HOVERLABEL)
    return _fig_frag(fig, first)


# ─── 6. Effect vs sample size (bubble) ───────────────────────────────────
def _fig_bubble(summary, alpha):
    """Each test's effect against the smallest effect its design detects
    with 80 % power at its own degrees of freedom, both as Cohen's f
    (result_tables.add_sensitivity)."""
    import plotly.graph_objects as go
    s = (summary if "detectable_f_80" in summary.columns
         else add_sensitivity(summary, alpha))
    d = s.assign(_eff=_num(s, "effect_f"), _det=_num(s, "detectable_f_80"),
                 _q=_num(s, "p_value_fdr_bh")).dropna(subset=["_eff", "_det"])
    if d.empty:
        return _hint("No test carries both an effect size and the degrees "
                     "of freedom needed to work out what it could detect.")
    roles = []
    for qv in d["_q"]:
        if pd.isna(qv):
            roles.append("ns")
        elif qv < alpha:
            roles.append("sig")
        elif qv < 0.10:
            roles.append("bubble_mid")
        else:
            roles.append("ns")
    top = float(max(d["_eff"].max(), d["_det"].max())) * 1.1 or 1.0
    fig = go.Figure()
    fig.add_shape(type="line", x0=0, y0=0, x1=top, y1=top,
                  line=dict(color="#9CA3AF", width=1.2, dash="dash"),
                  layer="below")
    fig.add_annotation(x=top * 0.92, y=top * 0.84, xanchor="right",
                       yanchor="bottom", showarrow=False,
                       text="effect = detectable effect",
                       font=dict(size=11, color="#6B7280"))
    terms = d["term"].astype(str) if "term" in d.columns else ""
    fig.add_trace(go.Scatter(
        x=d["_det"], y=d["_eff"], mode="markers",
        marker=dict(color=[PAL_DEFAULT[r] for r in roles], size=10,
                   line=dict(color="white", width=1), opacity=0.8),
        text=d["variable"].astype(str) + " · " + terms,
        hovertemplate="<b>%{text}</b><br>effect f = %{y:.3g}<br>"
                     "detectable f = %{x:.3g}<extra></extra>",
        showlegend=False,
        meta={"role_map": {r: [i for i, rr in enumerate(roles) if rr == r]
                          for r in set(roles)}, "attr": "marker.color"}))
    fig.update_layout(
        height=400, margin=dict(l=64, r=20, t=20, b=44),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=_FONT, size=11, color="#374151"),
        xaxis=dict(title="<b>Smallest effect detectable</b> (f, 80 % power)",
                  range=[0, top]),
        yaxis=dict(title="<b>Observed effect</b> (f)", range=[0, top]),
        hoverlabel=_HOVERLABEL)
    return _fig_frag(fig, first=True)


# ─── 7. P-curve ───────────────────────────────────────────────────────────
def _fig_pcurve(summary, alpha, first):
    import plotly.graph_objects as go
    p = _num(summary, "p_value")
    sig_p = p[(p < alpha) & (~p.isna())]
    if len(sig_p) < 5:
        return _hint("P-curve needs at least 5 significant tests to be "
                     f"informative. Found {len(sig_p)}.")
    edges = np.linspace(0, alpha, 6)
    counts, _ = np.histogram(sig_p, bins=edges)
    centres = (edges[:-1] + edges[1:]) / 2
    pct = counts / counts.sum() * 100
    uniform = np.full_like(pct, 100 / len(counts))

    fig = go.Figure()
    fig.add_trace(go.Scatter(x=centres, y=uniform, mode="lines",
                             line=dict(color="#000000", width=1.5,
                                     dash="dash"), name="Uniform (null)",
                             hovertemplate="Uniform null = %{y:.1f}%"
                                          "<extra></extra>"))
    fig.add_trace(go.Bar(
        x=centres, y=pct, name="Observed",
        marker=dict(color=PAL_DEFAULT["accent"],
                  line=dict(color="white", width=.6)), opacity=0.7,
        hovertemplate="%{y:.1f}% of significant tests<extra></extra>",
        meta={"role": "accent", "attr": "marker.color"}))
    fig.update_layout(
        height=300, margin=dict(l=54, r=14, t=32, b=44),
        paper_bgcolor="white", plot_bgcolor="#FBFDFC",
        font=dict(family=_FONT, size=11, color="#374151"),
        xaxis=dict(title="<b>p-value</b>"),
        yaxis=dict(title="<b>% of significant tests</b>", ticksuffix="%"),
        legend=dict(orientation="h", y=1.05, x=1, xanchor="right"),
        hoverlabel=_HOVERLABEL, bargap=0.05)
    return _fig_frag(fig, first)


# ─── 8. Cumulative discovery curve ───────────────────────────────────────
def _fig_discovery(summary, alpha, first):
    import plotly.graph_objects as go
    q = _num(summary, "p_value_fdr_bh").dropna()
    if q.empty:
        return _hint("No q-values available.")
    q_min = max(float(q.min()), 1e-6)
    q_scan = np.geomspace(q_min, 0.5, 100)
    cum = [int((q <= qv).sum()) for qv in q_scan]
    n_at_alpha = int((q < alpha).sum())

    fig = go.Figure()
    # name="" matches VisoTrace's own trace, with no showlegend override:
    # Plotly invents a "trace 0" name only when no name is given at all,
    # and an explicit empty name is not the same as no name.
    fig.add_trace(go.Scatter(
        x=q_scan, y=cum, mode="lines", name="",
        line=dict(color=PAL_DEFAULT["accent"], width=2.5, shape="hv"),
        hovertemplate="q ≤ %{x:.3g}<br>discoveries = %{y}"
                     "<extra></extra>",
        meta={"role": "accent", "attr": "line.color"}))
    fig.add_trace(go.Scatter(x=[alpha, alpha], y=[0, max(cum) or 1],
                             mode="lines",
                             line=dict(color="#000000", width=1.4,
                                     dash="dash"),
                             hoverinfo="skip", showlegend=False))
    fig.add_annotation(xref="paper", x=1.01, y=max(cum) if cum else 1,
                       yref="y", xanchor="left", yanchor="top",
                       text=f"α = {alpha}<br>{n_at_alpha} discoveries",
                       showarrow=False, align="left",
                       font=dict(size=11, color="#000000"))
    fig.update_layout(
        height=300,
        # Right margin sized for the "α = 0.05 · N discoveries"
        # annotation, same reasoning as VisoTrace's own.
        margin=dict(l=54, r=150, t=20, b=44),
        paper_bgcolor="white", plot_bgcolor="#FBFDFC",
        font=dict(family=_FONT, size=11, color="#374151"),
        xaxis=dict(title="<b>q-value threshold (log)</b>", type="log"),
        yaxis=dict(title="<b>Cumulative discoveries</b>"),
        hoverlabel=_HOVERLABEL)
    return _fig_frag(fig, first)


# ─── Section composers ────────────────────────────────────────────────────
def _sec_effect_matrix(summary, alpha, first, **_kw):
    body = _fig_heatmap(summary, alpha)
    card = _single_card("heatmap", "Effect matrix", ["accent"], body)
    return ('<section><h2>Effect matrix</h2>'
            '<p class="muted">Bird\'s-eye view of the whole study. Cell '
            'colour intensity = |effect size|. Hover any cell for the '
            'exact effect and q-value. Full per-variable audit lives in '
            '<code>stats_summary.csv</code> next to this report.</p>'
            + card + '</section>')


def _sec_significance_landscape(summary, alpha, first, preprocessed_path=None,
                                primary_factor=None, reference_group=None,
                                stratum_level=None, families=None, **_kw):
    lfc_body, contrasts = _fig_volcano_lfc(
        summary, alpha, first, preprocessed_path, primary_factor,
        reference_group, stratum_level, families)
    eff_body = _fig_volcano_effect(summary, alpha, False)
    row = ('<div class="fig-row">'
          + _mini_card("volcano_lfc", "log₂ FC × significance",
                      ["up", "down", "mid"], lfc_body,
                      extra_header_html=_comparison_select_html(
                          "volcano_lfc", contrasts))
          + _mini_card("volcano_effect", "Effect size × significance",
                      ["sig", "ns"], eff_body)
          + '</div>')
    return ('<section><h2>Significance landscape</h2>'
            '<p class="muted">Two complementary readings of the same '
            'tests. <b>Y-axis on both</b>: -log₁₀(q); the dashed '
            'line marks q = α. <b>Left</b>: biological magnitude '
            '(log₂ fold change) — dashed lines mark ±1 (2× / 0.5×); a '
            'point earns colour only if it clears both that AND FDR. '
            '<b>Right</b>: standardised effect size vs q.</p>'
            + row + '</section>')


def _sec_effect_distribution(summary, alpha, first, **_kw):
    spine_body = _fig_spine(summary, alpha, first)
    shape_body = _fig_shape(summary, alpha, False)
    row = ('<div class="fig-row">'
          + _mini_card("spine", "Rank spine", ["sig", "ns", "pos", "neg"],
                      spine_body)
          + _mini_card("shape", "Effect-size distribution", ["sig", "ns"],
                      shape_body)
          + '</div>')
    return ('<section><h2>Effect distribution</h2>'
            '<p class="muted"><b>Left</b>: measurements ranked by '
            '|effect|; marker size scales with n; the dashed line marks '
            'the last significant rank. <b>Right</b>: distribution of '
            '|effect| across all tests, split significant vs not. '
            'Answers whether this is a few-big-findings study or a '
            'many-small one.</p>' + row + '</section>')


def _sec_effect_vs_n(summary, alpha, first, **_kw):
    body = _fig_bubble(summary, alpha)
    card = _single_card("bubble", "Effect vs detectable effect",
                        ["sig", "bubble_mid", "ns"], body,
                        role_labels={"bubble_mid":
                                    "Borderline (0.05 ≤ q < 0.10)"})
    return ('<section><h2>Sensitivity</h2>'
            '<p class="muted">Each test\'s effect against the smallest '
            'effect its design could detect with 80 % power at its own '
            'degrees of freedom, both as Cohen\'s f (0.10 small, 0.25 '
            'medium, 0.40 large). Above the line the test had the power '
            'to see an effect of its size; a non-significant test below '
            'it could not have, so it says little about whether the '
            'effect exists.</p>' + card + '</section>')


def _sec_robustness(summary, alpha, first, **_kw):
    pc_body = _fig_pcurve(summary, alpha, first)
    disc_body = _fig_discovery(summary, alpha, False)
    row = ('<div class="fig-row">'
          + _mini_card("pcurve", "P-curve", ["accent"], pc_body)
          + _mini_card("cumulative", "Cumulative discoveries", ["accent"],
                      disc_body, role_labels={"accent": "Curve"})
          + '</div>')
    return ('<section><h2>Robustness of the significant hits</h2>'
            '<p class="muted"><b>Left</b>: distribution of significant '
            'p-values — a right-skewed histogram suggests genuine '
            'effects; a flat one is what noise alone would produce. '
            '<b>Right</b>: how many discoveries survive at every possible '
            'q-cutoff.</p>' + row + '</section>')


# ─── Pairwise effects: forest plot of every comparison in posthoc.csv ─────
_FOREST_MAX_VARIABLES = 150


def _forest_label(row):
    """'Trial: 1 vs 2' overall; 'Trial = 1 · popper vs control' for a simple
    effect at one level of another factor."""
    a, b = str(row.get("group_a", "")), str(row.get("group_b", ""))
    at = row.get("at")
    at = "" if at is None or (isinstance(at, float) and np.isnan(at)) else str(at)
    factor = row.get("compare_col") if "compare_col" in row else None
    factor = "" if factor is None or (isinstance(factor, float)
                                      and np.isnan(factor)) else str(factor)
    if at:
        return f"{at} · {a.split(' · ')[-1]} vs {b.split(' · ')[-1]}"
    return f"{factor}: {a} vs {b}" if factor else f"{a} vs {b}"


def _fig_forest(rows, alpha, effect_name):
    """One measurement's comparisons: the effect size and its confidence
    interval, one row each, significant ones in the accent colour. A ratio
    (odds, rate or hazard ratio) has no effect at 1 and is drawn on a log
    axis, so that 2 and 0.5 sit equally far from it."""
    import plotly.graph_objects as go
    rows = rows.reset_index(drop=True)
    ratio = "ratio" in str(effect_name).lower()
    labels = [_forest_label(r) for _, r in rows.iterrows()]
    y = list(range(len(rows)))[::-1]
    fig = go.Figure()
    fig.add_vline(x=1 if ratio else 0, line=dict(color="#6B7280", width=1))
    for role, keep in (("ns", ~rows["_sig"]), ("sig", rows["_sig"])):
        part = rows[keep]
        if part.empty:
            continue
        yy = [y[i] for i in part.index]
        lo, hi, d = part["_lo"], part["_hi"], part["_d"]
        fig.add_trace(go.Scatter(
            x=d, y=yy, mode="markers", showlegend=False,
            marker=dict(color=PAL_DEFAULT[role], size=9,
                        line=dict(color="white", width=1)),
            error_x=dict(type="data", symmetric=False,
                         array=(hi - d).where(hi.notna(), 0),
                         arrayminus=(d - lo).where(lo.notna(), 0),
                         color=PAL_DEFAULT[role], thickness=1.6, width=0),
            text=[labels[i] for i in part.index],
            customdata=np.c_[lo.to_numpy(float), hi.to_numpy(float),
                             part["_p"].to_numpy(float)],
            hovertemplate=("<b>%{text}</b><br>" + _esc(effect_name)
                           + " = %{x:.2f} (%{customdata[0]:.2f}, "
                           "%{customdata[1]:.2f})<br>adjusted p = "
                           "%{customdata[2]:.3g}<extra></extra>"),
            meta={"role": role, "attr": ["marker.color", "error_x.color"]}))
    fig.update_layout(
        height=90 + 26 * len(rows), margin=dict(l=20, r=20, t=16, b=44),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=_FONT, size=11, color="#374151"),
        xaxis=dict(title=f"<b>{_esc(effect_name)}</b> (confidence interval)",
                   type="log" if ratio else "linear"),
        yaxis=dict(tickmode="array", tickvals=y, ticktext=labels,
                   automargin=True),
        hoverlabel=_HOVERLABEL)
    return _fig_frag(fig, first=True)


def _sec_pairwise_effects(summary, alpha, first, posthoc=None,
                          stratum_level=None, **_kw):
    """Every pairwise comparison of posthoc.csv as a forest plot: the
    effect size with its confidence interval (for the mixed models, d with
    the interval Bonferroni-adjusted for the comparisons of its family),
    one measurement at a time."""
    head = ('<section><h2>Pairwise effects</h2><p class="muted">Each '
            'comparison of a measurement, with its effect size and '
            'confidence interval; filled in the accent colour when it '
            'survives the multiple-comparison correction. For the mixed '
            'models the effect is d, the difference divided by the SD of one '
            'value (within a subject for a factor that varies within '
            "subjects; across subjects, Cohen's d, for one that varies "
            'between them), and the interval is adjusted '
            '(Bonferroni) for the comparisons of its family. Bonferroni is '
            'a little stricter than the Holm correction of the tests, so the '
            'interval of a significant comparison can just reach 0. For a binary outcome, a count or a latency the effect is an odds, rate or hazard ratio, drawn on a log axis around 1.</p>')
    if posthoc is None or posthoc.empty or "effect_size" not in posthoc:
        return head + _hint("No pairwise comparison was run.") + "</section>"
    ph = posthoc.copy()
    if stratum_level and "stratum" in ph:
        ph = ph[ph["stratum"].astype(str) == str(stratum_level)]
    ph["_d"] = pd.to_numeric(ph["effect_size"], errors="coerce")
    ph["_lo"] = pd.to_numeric(ph.get("ci_low"), errors="coerce") \
        if "ci_low" in ph else np.nan
    ph["_hi"] = pd.to_numeric(ph.get("ci_high"), errors="coerce") \
        if "ci_high" in ph else np.nan
    p = ph["p_adjusted"] if "p_adjusted" in ph else ph.get("p_value")
    ph["_p"] = pd.to_numeric(p, errors="coerce") if p is not None else np.nan
    ph["_sig"] = (ph["_p"] < alpha).fillna(False).astype(bool)
    ph = ph.dropna(subset=["_d"])
    if ph.empty:
        return head + _hint("No comparison carries an effect size.") \
            + "</section>"
    variables = list(dict.fromkeys(ph["variable"].astype(str)))
    shown = variables[:_FOREST_MAX_VARIABLES]
    blocks = []
    for k, var in enumerate(shown):
        rows = ph[ph["variable"].astype(str) == var]
        name = (rows["effect_name"].mode().iloc[0]
                if "effect_name" in rows and rows["effect_name"].notna().any()
                else "effect size")
        hidden = "" if k == 0 else ' style="display:none"'
        blocks.append(f"<div class='forest-var' data-var='{_esc(var)}'"
                      f"{hidden}>{_fig_forest(rows, alpha, str(name))}</div>")
    select = ""
    if len(shown) > 1:
        opts = "".join(f"<option value='{_esc(v)}'>{_esc(v)}</option>"
                       for v in shown)
        select = ("<label class='plot-chan-wrap' title='Which measurement'>"
                  "<span>Measurement</span><select class='forest-select' "
                  "onchange=\"var s=this.value,h=document.getElementById("
                  "'plot-forest');h.querySelectorAll('.forest-var').forEach("
                  "function(e){var on=e.dataset.var===s;e.style.display=on?"
                  "'':'none';if(on&&window.Plotly){e.querySelectorAll("
                  "'.plotly-graph-div').forEach(function(g){Plotly.Plots."
                  "resize(g);});}});\">" + opts + "</select></label>")
    note = ("" if len(variables) <= _FOREST_MAX_VARIABLES else
            _hint(f"The first {_FOREST_MAX_VARIABLES} of {len(variables)} "
                  f"measurements are shown; posthoc.csv holds them all."))
    card = (f"<div class='fig-block' id='plot-forest'>"
            f"<div class='plot-header'><h3 class='fig-subtitle'>Effect "
            f"sizes and confidence intervals</h3><div class="
            f"'plot-header-tools'>{select}{_palette_html('forest', ['sig', 'ns'])}"
            f"</div></div>{''.join(blocks)}</div>")
    return head + card + note + "</section>"


_COHERENCE_FC = float(np.log2(1.25))   # dashed lines at |FC| = 1.25x


def _family_series(summary, df_pre, factor, families=None):
    """Every repeated-measures family of the summary with the (level,
    column) pairs it spans and the q-value of its *factor* effect.

    A family is either one summary row naming a measure tested across its
    levels (a family model), or several summary rows, one per level
    column, that share a measure (each level tested on its own)."""
    q = _num(summary, "p_value_fdr_bh")
    d = summary.assign(_q=q)
    if "term" in d.columns:
        d = d[d["term"].isna() | (d["term"].astype(str) == str(factor))]
    out = {}
    columns = list(df_pre.columns)
    for _i, r in d.iterrows():
        var = str(r["variable"])
        if var in columns:
            base = measure_base(var)
            if base == var:
                continue
            fam = out.setdefault(base, {"levels": [], "q": {}})
            fam["levels"].append((_level_label(var, base), var))
            fam["q"][var] = r["_q"]
        else:
            pairs = _family_levels(var, columns, families)
            if len(pairs) < 2:
                continue
            fam = out.setdefault(var, {"levels": [], "q": {}})
            fam["levels"] = pairs
            fam["q"] = {c: r["_q"] for _lv, c in pairs}
    result = {}
    for name, fam in out.items():
        pairs = _order_levels(list(dict.fromkeys(fam["levels"])))
        if len(pairs) >= 2:
            result[name] = {"levels": pairs, "q": fam["q"]}
    return result


def _group_means(series, groups):
    means = {}
    for g in sorted(groups.dropna().unique(), key=str):
        vals = series[groups == g].dropna()
        if len(vals) >= 2:
            means[str(g)] = float(vals.mean())
    return means


def _fig_family_coherence(fams, df_pre, factor, contrasts, alpha):
    """One line per family across its levels: the log2 fold change of
    each level for the selected comparison. Filled markers: the family's
    effect survives the correction."""
    import plotly.graph_objects as go
    groups = df_pre[factor].astype(str)
    level_order = []
    for fam in fams.values():
        for lv, _c in fam["levels"]:
            if lv not in level_order:
                level_order.append(lv)
    level_order = [lv for lv, _c in _order_levels(
        [(lv, lv) for lv in level_order])]
    fig = go.Figure()
    fig.add_hline(y=0, line=dict(color="#374151", width=1.2))
    for y_ref in (-_COHERENCE_FC, _COHERENCE_FC):
        fig.add_hline(y=y_ref, line=dict(color="#000000", width=1,
                                         dash="dash"))
    roles, ymax = {}, 0.0
    for i, (name, fam) in enumerate(fams.items()):
        role = f"fam{i % len(FAMILY_COLOURS)}"
        roles.setdefault(role, []).append(name)
        for k, (a, b, label) in enumerate(contrasts):
            xs, ys, symbols, hovers = [], [], [], []
            for lv, col in fam["levels"]:
                means = _group_means(
                    pd.to_numeric(df_pre[col], errors="coerce"), groups)
                if a not in means or b not in means \
                        or means[a] <= 0 or means[b] <= 0:
                    continue
                lfc = float(np.log2(means[b] / means[a]))
                qv = fam["q"].get(col, np.nan)
                xs.append(lv)
                ys.append(lfc)
                ymax = max(ymax, abs(lfc))
                symbols.append("circle" if (pd.notna(qv) and qv < alpha)
                               else "circle-open")
                q_txt = "—" if pd.isna(qv) else f"{float(qv):.3g}"
                hovers.append(f"<b>{_esc(name)}</b><br>{_esc(label)}<br>"
                              f"level = {_esc(lv)}<br>"
                              f"log₂ FC = {lfc:+.3g}<br>q = {q_txt}"
                              "<extra></extra>")
            if len(xs) < 2:
                continue
            colour = PAL_DEFAULT[role]
            fig.add_trace(go.Scatter(
                x=xs, y=ys, mode="lines+markers", name=name,
                line=dict(color=colour, width=2),
                marker=dict(color=colour, size=10, symbol=symbols,
                            line=dict(color=colour, width=2)),
                hovertemplate=hovers, visible=(k == 0), legendgroup=name,
                meta={"role": role, "attr": ["line.color", "marker.color",
                                             "marker.line.color"],
                      "comparison": label}))
    if not fig.data:
        return None, roles
    top = max(ymax * 1.1, _COHERENCE_FC * 1.5)
    fig.update_layout(
        height=420, margin=dict(l=60, r=20, t=20, b=50),
        paper_bgcolor="white", plot_bgcolor="white",
        font=dict(family=_FONT, size=11, color="#374151"),
        xaxis=dict(title="<b>Level</b>", type="category",
                   categoryorder="array", categoryarray=level_order),
        yaxis=dict(title="<b>log₂ fold change</b>", range=[-top, top]),
        legend=dict(orientation="v", font=dict(size=10)),
        hoverlabel=_HOVERLABEL)
    return fig, roles


def _sec_family_coherence(summary, alpha, first, preprocessed_path=None,
                          primary_factor=None, reference_group=None,
                          stratum_level=None, families=None, **_kw):
    head = ('<section><h2>Family coherence</h2><p class="muted">For each '
            'measurement recorded across a series of levels (stimulus '
            'intensities, phases, stimulation labels or conditions), the '
            'log₂ fold change between two groups at every level, one line '
            'per measurement. A measurement whose line stays on one side '
            'of 0 changes in a consistent direction across the series. '
            'Dashed lines mark a fold change of 1.25× either way; a filled '
            'marker means the effect of the factor on that measurement '
            'survives the Benjamini-Hochberg correction. Measurements that '
            'share the same levels are drawn together; the Comparison '
            'menu selects which two groups the fold change compares.</p>')
    if not preprocessed_path or not os.path.isfile(preprocessed_path) \
            or not primary_factor:
        return head + _hint("No group comparison to draw.") + "</section>"
    try:
        df_pre = pd.read_csv(preprocessed_path)
    except Exception:                                   # noqa: BLE001
        return head + _hint("Preprocessed data unavailable.") + "</section>"
    if primary_factor not in df_pre.columns:
        return head + _hint(f"'{_esc(primary_factor)}' is not a column of "
                            "the preprocessed table.") + "</section>"
    df_pre = _stratum_subset(df_pre, stratum_level)
    fams = _family_series(summary, df_pre, primary_factor, families)
    if not fams:
        return head + _hint("No measurement was recorded across two or "
                            "more levels.") + "</section>"
    levels = sorted({str(g) for g in df_pre[primary_factor].dropna()})
    if len(levels) < 2:
        return head + _hint("Fewer than two groups to compare.") \
            + "</section>"
    ref = (str(reference_group) if reference_group
           and str(reference_group) in levels else levels[0])
    contrasts = [(ref, b, f"{b} vs {ref}") for b in levels if b != ref]

    by_levels = {}
    for name, fam in fams.items():
        key = tuple(lv for lv, _c in fam["levels"])
        by_levels.setdefault(key, {})[name] = fam
    cards = []
    for n, (key, group) in enumerate(sorted(by_levels.items(),
                                            key=lambda kv: (-len(kv[1]),
                                                            kv[0]))):
        fig, roles = _fig_family_coherence(group, df_pre, primary_factor,
                                           contrasts, alpha)
        if fig is None:
            continue
        plot_id = f"coherence_{n}"
        labels = {r: ", ".join(names) for r, names in roles.items()}
        title = (f"{len(group)} measurement{'s' if len(group) != 1 else ''}"
                 f" · levels {key[0]} to {key[-1]}")
        cards.append(
            f"<div class='fig-block' id='plot-{plot_id}'>"
            f"<div class='plot-header'><h3 class='fig-subtitle'>"
            f"{_esc(title)}</h3><div class='plot-header-tools'>"
            f"{_comparison_select_html(plot_id, [c[2] for c in contrasts])}"
            f"{_palette_html(plot_id, list(roles), labels)}</div></div>"
            f"{_fig_frag(fig, first and n == 0)}</div>")
    if not cards:
        return head + _hint("No family has a strictly positive mean in "
                            "both groups at two or more levels, where a "
                            "fold change is defined.") + "</section>"
    return head + "".join(cards) + "</section>"


_SECTION_BUILDERS = {
    "effect_matrix": _sec_effect_matrix,
    "significance_landscape": _sec_significance_landscape,
    "effect_distribution": _sec_effect_distribution,
    "effect_vs_n": _sec_effect_vs_n,
    "family_coherence": _sec_family_coherence,
    "robustness": _sec_robustness,
    "pairwise_effects": _sec_pairwise_effects,
}


def build_report(summary_csv, output_path, meta=None, posthoc_csv=None,
                 sections=None, preprocessed_path=None):
    """Write the report. Returns its path.

    *sections* selects what to include; anything omitted is neither
    rendered nor computed, so turning a section off actually saves the work
    rather than hiding the result. *preprocessed_path*, when given, feeds
    the fold-change volcano — without it that half of Significance
    landscape explains its own absence rather than raising.

    Deliberately absent: any table of raw numbers. stats_summary.csv and
    posthoc.csv already carry every one; this file is the figures and the
    story they tell.
    """
    meta = dict(meta or {})
    alpha = float(meta.get("alpha", 0.05))
    wanted = set(sections if sections is not None else SECTIONS)

    summary = pd.read_csv(summary_csv)
    if summary.empty:
        raise ValueError("The summary table is empty, so there is no report "
                         "to write.")

    posthoc = None
    if posthoc_csv and os.path.isfile(posthoc_csv):
        try:
            posthoc = pd.read_csv(posthoc_csv)
        except Exception:                               # noqa: BLE001
            posthoc = None
    primary_factor = ((meta.get("compare_cols") or [None])[0]
                      or (meta.get("within_cols") or [None])[0])

    from plotly.offline import get_plotlyjs

    parts = [_overview(summary, meta)]
    level = meta.get("stratum_level")
    parts.append(results_table_html(
        summary[summary["stratum"].astype(str) == str(level)]
        if level and "stratum" in summary.columns else summary,
        preprocessed_path, alpha))
    skipped = [r for r in (meta.get("not_analysed") or [])
               if not meta.get("stratum_level") or not r.get("stratum")
               or str(r.get("stratum")) == str(meta.get("stratum_level"))]
    if skipped:
        parts.append(_not_analysed(skipped))
    first_figure = True
    for key, builder in _SECTION_BUILDERS.items():
        if key not in wanted:
            continue
        try:
            parts.append(builder(
                summary, alpha, first_figure,
                preprocessed_path=preprocessed_path,
                primary_factor=primary_factor,
                reference_group=meta.get("reference_group"),
                posthoc=posthoc, stratum_level=meta.get("stratum_level"),
                families=meta.get("families")))
            first_figure = False
        except Exception as exc:                       # noqa: BLE001
            title = key.replace("_", " ").title()
            parts.append(f'<section><h2>{_esc(title)}</h2>'
                        f'<p class="muted">This section could not be '
                        f'built: {_esc(exc)}</p></section>')

    parts.append(_configuration(meta))
    # One copy of the library for the whole document, and none at all
    # when no section ended up drawing a figure.
    plotly_js = (f"\n<script>{get_plotlyjs()}</script>"
                 if any("Plotly.newPlot" in p for p in parts) else "")

    title = meta.get("title") or "Statistical analysis report"
    project = meta.get("project") or meta.get("source") or title
    doc = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{_esc(title)}</title>{_CSS}{plotly_js}</head>
<body><div class="wrap">
<header><div class="header-content">
  <div class="eyebrow">{_esc(APP_NAME)} · Statistical Analysis</div>
  <h1>{_esc(project)}</h1>
</div></header>
<section class="intro">
  <p>{_tagline(meta, summary)}</p>
  <p class="reading-key">Use the swatches next to each title to recolour;
    hover for detail; drag to zoom; the camera icon saves the figure as
    PNG.</p></section>
{''.join(parts)}
{_PALETTE_JS.replace("__DEFAULTS__", _json.dumps(PAL_DEFAULT))}
</div></body></html>"""

    os.makedirs(os.path.dirname(os.path.abspath(output_path)), exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as fh:
        fh.write(doc)
    return output_path


def _stratum_levels(summary):
    """The distinct levels Split by produced, or none when unstratified.

    stats_summary.csv's stratum column carries labels like "Genotype=WT",
    written by the vendored engine (`" / ".join(f"{c}={v}" ...)`); "all" is
    its own value for an unstratified run and is never treated as a level
    to split on.
    """
    if "stratum" not in summary.columns:
        return []
    levels = [s for s in summary["stratum"].astype(str).unique()
             if s and s != "all"]
    return sorted(levels)


def _stratum_filename(base_name, level):
    """"Genotype=WT" becomes "{base} - WT.html" — the column name is
    already stated once in Configuration; repeating it in every filename
    of a multi-level split adds length without adding information."""
    tail = level.split("=", 1)[1] if "=" in level else level
    safe = "".join(c if (c.isalnum() or c in " ()-_") else "_"
                   for c in tail).strip() or "level"
    return f"{base_name} - {safe}.html"


def build_reports(summary_csv, output_dir, meta=None, posthoc_csv=None,
                  sections=None, preprocessed_path=None,
                  base_name="Statistical analysis report"):
    """Write one report per stratum level, or one plain report when the run
    was not split.

    Splitting runs the underlying analysis separately per level (Split by),
    and a single combined report would mix those runs back together under
    one Overview and one set of figures — the same conflation the analysis
    itself was careful to avoid. One file per level keeps that separation
    visible in the reports the way it already is in the numbers.

    Returns the list of paths written, in the same order as the level names
    (sorted) with the unstratified case as a single-element list.
    """
    meta = dict(meta or {})
    summary = pd.read_csv(summary_csv)
    levels = _stratum_levels(summary)

    if not levels:
        path = os.path.join(output_dir, f"{base_name}.html")
        return [build_report(summary_csv, path, meta=meta,
                             posthoc_csv=posthoc_csv, sections=sections,
                             preprocessed_path=preprocessed_path)]

    paths = []
    for level in levels:
        part = summary[summary["stratum"].astype(str) == level]
        part_csv = os.path.join(
            output_dir, f".stratum_{_stratum_filename(base_name, level)}.csv")
        part.to_csv(part_csv, index=False)
        level_meta = dict(meta, title=f"{meta.get('title', base_name)} — "
                                      f"{level.split('=', 1)[-1]}",
                          stratum_level=level)
        out_path = os.path.join(output_dir,
                                _stratum_filename(base_name, level))
        try:
            paths.append(build_report(part_csv, out_path, meta=level_meta,
                                      posthoc_csv=posthoc_csv,
                                      sections=sections,
                                      preprocessed_path=preprocessed_path))
        finally:
            try:
                os.remove(part_csv)
            except OSError:
                pass
    return paths
