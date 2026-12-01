"""
Tests for the HTML report.

Adapted from VisoStats' own tests/test_stats_report.py — SECTIONS,
build_report/build_reports, the eight figures and LFC_THRESH are all
structurally unchanged in VisoTrack's own report/stats_report.py
(confirmed by diff: only the brand colour constants, the brand name
string, and the fold-change volcano's own term-filter + family-column
fallback logic differ). Variable names in fixtures are left generic
(not circadian-specific) since the report itself has no domain
assumptions — same reasoning VisoStats' own fixtures use.

The property that matters most is self-containment: a report that
fetches Plotly from a CDN stops rendering the day the machine is
offline, which for a document meant to accompany a published result
is a failure nobody notices until it matters. That is asserted
directly rather than assumed.
"""
import os
import re
import sys

import numpy as np
import pandas as pd
import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(_ROOT, "report"))

from stats_report import build_report  # noqa: E402


@pytest.fixture
def summary(tmp_path):
    p = tmp_path / "stats_summary.csv"
    pd.DataFrame({
        "variable": ["entrainment_IS", "entrainment_period_h", "entrainment_amplitude"],
        "stratum": ["all"] * 3,
        "term": ["Group"] * 3,
        "test": ["One-way ANOVA", "Kruskal-Wallis", "One-way ANOVA"],
        "n_total": [24, 24, 24],
        "statistic": [8.31, 2.04, 0.44],
        "p_value": [0.0009, 0.36, 0.65],
        "p_value_fdr_bh": [0.0027, 0.54, 0.65],
        "effect_size": [0.72, 0.09, 0.02],
        "effect_name": ["eta squared"] * 3,
    }).to_csv(p, index=False)
    return str(p)


@pytest.fixture
def meta():
    return {"design": "between", "module": "hypothesis_contrast",
            "compare_cols": ["Group"], "within_cols": [],
            "stratify_col": None, "subject_col": "Mouse ID",
            "posthoc_mode": "All pairwise comparisons", "alpha": 0.05,
            "n_samples": 24, "source": "water_maze_metrics_report.csv",
            "preprocessing": {"missing_numeric": "median",
                              "mv_drop_pct": 30, "transform": "none"}}


def _external_refs(html_text):
    """URLs the DOCUMENT itself would fetch: the src/href of script, link,
    img and iframe tags.

    Searching the raw file for "https://" does not answer this question. The
    inlined plotly.js is 3.6 MB of library source that contains attribution
    strings for OpenStreetMap, Mapbox, Carto and Stamen, plus one mention of
    cdn.plot.ly in a comment. None of those are resources this report
    fetches, and an assertion that searched the whole file flagged every one
    of them.
    """
    tags = re.findall(r"<(?:script|link|img|iframe)\b[^>]*>", html_text,
                      flags=re.I)
    refs = []
    for tag in tags:
        m = re.search(r'(?:src|href)\s*=\s*["\']([^"\']+)', tag, flags=re.I)
        if m:
            refs.append(m.group(1))
    return [r for r in refs if r.lower().startswith(("http://", "https://",
                                                     "//"))]


class TestSelfContainment:
    def test_the_document_fetches_nothing(self, summary, meta, tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta),
                    encoding="utf-8").read()
        assert _external_refs(text) == []

    def test_plotly_is_carried_in_the_file(self, summary, meta, tmp_path):
        out = build_report(summary, str(tmp_path / "r.html"), meta)
        size = os.path.getsize(out)
        assert size > 1_000_000, f"report is only {size} bytes — Plotly is " \
                                 "not embedded"

    def test_a_report_without_figures_does_not_carry_the_library(
            self, summary, meta, tmp_path):
        out = build_report(summary, str(tmp_path / "r.html"), meta,
                           sections=["overview", "results"])
        assert os.path.getsize(out) < 200_000


class TestContent:
    def test_reports_corrected_and_uncorrected_counts(self, summary, meta,
                                                      tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta),
                    encoding="utf-8").read()
        assert "Significant" in text
        assert "entrainment_IS" in text
        assert "entrainment_period_h" in text

    def test_warns_when_correction_changes_the_answer(self, tmp_path, meta):
        p = tmp_path / "s.csv"
        pd.DataFrame({
            "variable": ["a", "b"], "stratum": ["all"] * 2,
            "term": ["G"] * 2, "test": ["t-test"] * 2, "n_total": [10, 10],
            "statistic": [2.4, 2.3], "p_value": [0.04, 0.045],
            "p_value_fdr_bh": [0.08, 0.08],
            "effect_size": [0.5, 0.5], "effect_name": ["d"] * 2,
        }).to_csv(p, index=False)
        text = open(build_report(str(p), str(tmp_path / "r.html"), meta),
                    encoding="utf-8").read()
        assert "class='stat warn'" in text

    def test_configuration_records_the_preprocessing(self, summary, meta,
                                                     tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta),
                    encoding="utf-8").read()
        assert "missing_numeric" in text and "median" in text
        assert "Benjamini-Hochberg" in text

    def test_pairwise_comparisons_are_not_duplicated_in_the_report(
            self, summary, meta, tmp_path):
        ph = tmp_path / "posthoc.csv"
        pd.DataFrame({"variable": ["entrainment_IS"], "stratum": ["all"],
                      "group_a": ["A"], "group_b": ["B"],
                      "test": ["Tukey HSD"], "p_value": [0.002],
                      "p_adjusted": [0.006], "effect_size": [1.1],
                      "ci_low": [0.3], "ci_high": [1.9]}).to_csv(ph,
                                                                 index=False)
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 posthoc_csv=str(ph)),
                    encoding="utf-8").read()
        assert "Pairwise comparisons" not in text
        assert "Tukey HSD" not in text

    def test_a_measurement_name_cannot_break_out_into_a_script_tag(
            self, tmp_path, meta):
        p = tmp_path / "s.csv"
        pd.DataFrame({
            "variable": ["<script>alert(1)</script>"], "stratum": ["all"],
            "term": ["G"], "test": ["t"], "n_total": [6],
            "statistic": [1.0], "p_value": [0.5],
            "p_value_fdr_bh": [0.5], "effect_size": [0.6],
            "effect_name": ["d"]}).to_csv(p, index=False)
        text = open(build_report(str(p), str(tmp_path / "r.html"), meta,
                                 sections=["effect_distribution"]),
                    encoding="utf-8").read()
        assert "<script>alert(1)</script>" not in text
        assert "</script>" not in text.split("alert(1)")[0][-40:]             if "alert(1)" in text else True


class TestSections:
    def test_the_always_included_sections_cannot_be_turned_off(
            self, summary, meta, tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=[]), encoding="utf-8").read()
        assert "Overview" in text
        assert "Configuration" in text

    def test_an_unticked_analytical_section_is_absent(self, summary, meta,
                                                      tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["effect_matrix"]),
                    encoding="utf-8").read()
        assert "Effect matrix" in text
        assert "Significance landscape" not in text
        assert "<h2>Sensitivity</h2>" not in text

    def test_every_analytical_section_renders(self, summary, meta,
                                              tmp_path):
        from stats_report import SECTIONS
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=list(SECTIONS)),
                    encoding="utf-8").read()
        for heading in ("Effect matrix", "Significance landscape",
                        "Effect distribution", "Sensitivity",
                        "Robustness of the significant hits"):
            assert heading in text, heading

    def test_plotly_is_embedded_once_not_per_figure(self, summary, meta,
                                                     tmp_path):
        from stats_report import SECTIONS
        out = build_report(summary, str(tmp_path / "r.html"), meta,
                           sections=list(SECTIONS))
        with open(out, encoding="utf-8") as fh:
            html = fh.read()
        # The library's own licence banner marks each embedded copy.
        assert html.count("* plotly.js v") == 1


class TestEdgeCases:
    def test_empty_summary_raises(self, tmp_path, meta):
        p = tmp_path / "empty.csv"
        pd.DataFrame(columns=["variable", "p_value"]).to_csv(p, index=False)
        with pytest.raises(ValueError, match="no report"):
            build_report(str(p), str(tmp_path / "r.html"), meta)

    def test_all_nan_effects_still_produce_a_report(self, tmp_path, meta):
        p = tmp_path / "s.csv"
        pd.DataFrame({
            "variable": ["a"], "stratum": ["all"], "term": ["G"],
            "test": ["t"], "n_total": [4], "statistic": [np.nan],
            "p_value": [np.nan], "p_value_fdr_bh": [np.nan],
            "effect_size": [np.nan], "effect_name": ["d"]}).to_csv(
            p, index=False)
        text = open(build_report(str(p), str(tmp_path / "r.html"), meta),
                    encoding="utf-8").read()
        assert "No effect size could be estimated" in text


class TestInteractiveControls:
    def test_every_figure_has_a_palette_and_a_reset(self, summary, meta,
                                                    tmp_path):
        from stats_report import SECTIONS
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=list(SECTIONS)),
                    encoding="utf-8").read()
        n_palettes = text.count("class='plot-palette'")
        assert n_palettes >= 4, f"only {n_palettes} palette strips"
        assert text.count("pp-reset") >= n_palettes

    def test_pickers_are_bound_to_their_own_plot(self, summary, meta,
                                                 tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["significance_landscape",
                                           "effect_matrix"]),
                    encoding="utf-8").read()
        assert "data-plot='volcano_effect'" in text
        assert "data-plot='heatmap'" in text

    def test_roles_are_named_by_meaning_not_by_hue(self, summary, meta,
                                                   tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["significance_landscape"]),
                    encoding="utf-8").read()
        assert "data-role='sig'" in text and "data-role='ns'" in text
        assert "Significant (survives BH-FDR)" in text

    def test_download_is_configured_for_print_resolution(self, summary,
                                                         meta, tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["significance_landscape"]),
                    encoding="utf-8").read()
        assert '"scale": 10' in text
        assert '"displaylogo": false' in text

    def test_traces_carry_the_role_metadata_the_repainter_reads(
            self, summary, meta, tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["significance_landscape"]),
                    encoding="utf-8").read()
        assert '"role_map"' in text and '"attr"' in text
        assert "marker.color" in text

    def test_heatmap_rebuilds_its_colourscale_from_one_end(self, summary,
                                                           meta, tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["effect_matrix"]),
                    encoding="utf-8").read()
        assert "colorscale_from" in text
        assert "data-role='accent'" in text


class TestRobustnessSection:
    def test_needs_enough_significant_results_to_say_anything(
            self, summary, meta, tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["robustness"]),
                    encoding="utf-8").read()
        assert "at least 5 significant tests" in text

    def test_renders_once_there_are_enough(self, meta, tmp_path):
        p = tmp_path / "many.csv"
        pd.DataFrame({
            "variable": [f"v{i}" for i in range(6)],
            "stratum": ["all"] * 6, "term": ["G"] * 6,
            "test": ["t"] * 6, "n_total": [12] * 6,
            "statistic": [4, 3.5, 3, 2.8, 2.5, 2.2],
            "p_value": [0.001, 0.004, 0.008, 0.012, 0.02, 0.03],
            "p_value_fdr_bh": [0.006] * 6,
            "effect_size": [0.9, 0.8, 0.7, 0.6, 0.5, 0.4],
            "effect_name": ["d"] * 6,
        }).to_csv(p, index=False)
        text = open(build_report(str(p), str(tmp_path / "r.html"), meta,
                                 sections=["robustness"]),
                    encoding="utf-8").read()
        assert "data-plot='pcurve'" in text
        assert "data-plot='cumulative'" in text
        assert '"scale": 10' in text


class TestReducedResultsTable:
    """The report carries the compact results table (measurement, term,
    test, statistic, p, q, effect with its interval, group means as
    mean ± SD), not the old full per-row table: every other number stays
    in stats_summary.csv, posthoc.csv and Statistics.xlsx."""

    def test_the_compact_table_and_not_the_full_one(self, summary, meta,
                                                    tmp_path):
        from stats_report import SECTIONS
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=list(SECTIONS)),
                    encoding="utf-8").read()
        assert "<h2>Results</h2>" in text
        assert "q (FDR)" in text and "Effect [CI]" in text
        assert "class=\"badge" not in text
        assert "table.results" not in text


class TestConfigurationIsCollapsible:
    def test_configuration_is_wrapped_in_details(self, summary, meta,
                                                  tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta),
                    encoding="utf-8").read()
        assert "<details class=\"cfg-toggle\">" in text
        assert "<summary>" in text
        assert "<details class=\"cfg-toggle\" open" not in text


class TestSectionFailureIsolation:
    def test_a_broken_section_reports_its_own_failure_and_others_still_render(
            self, summary, meta, tmp_path, monkeypatch):
        import stats_report as sr

        def _boom(_summary, _alpha, _first, **_kw):
            raise RuntimeError("synthetic failure")
        monkeypatch.setattr(sr, "_sec_effect_matrix", _boom)
        monkeypatch.setitem(sr._SECTION_BUILDERS, "effect_matrix", _boom)

        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["effect_matrix",
                                           "significance_landscape"]),
                    encoding="utf-8").read()
        assert "could not be built" in text
        assert "synthetic failure" in text
        assert "data-plot='volcano_effect'" in text


class TestPerStratumReports:
    @pytest.fixture
    def split_summary(self, tmp_path):
        p = tmp_path / "stats_summary.csv"
        rows = []
        for geno in ("Genotype=WT", "Genotype=KO"):
            for i, v in enumerate(["entrainment_IS", "entrainment_period_h"]):
                rows.append({"variable": v, "stratum": geno, "term": "Group",
                            "test": "t", "n_total": 10, "statistic": 2.0,
                            "p_value": 0.01 + i * 0.1,
                            "p_value_fdr_bh": 0.02 + i * 0.1,
                            "effect_size": 0.7, "effect_name": "d"})
        pd.DataFrame(rows).to_csv(p, index=False)
        return str(p)

    def test_one_file_per_level_named_by_the_level(self, split_summary,
                                                    meta, tmp_path):
        from stats_report import build_reports
        out = tmp_path / "out"
        out.mkdir()
        paths = build_reports(split_summary, str(out), meta=meta)
        names = sorted(os.path.basename(p) for p in paths)
        assert names == ["Statistical analysis report - KO.html",
                         "Statistical analysis report - WT.html"]

    def test_each_report_only_carries_its_own_level(self, split_summary,
                                                     meta, tmp_path):
        from stats_report import build_reports
        out = tmp_path / "out"
        out.mkdir()
        paths = build_reports(split_summary, str(out), meta=meta,
                              sections=["significance_landscape"])
        wt = [p for p in paths if p.endswith("WT.html")][0]
        text = open(wt, encoding="utf-8").read()
        assert "entrainment_IS" in text or "significance-landscape" in text

    def test_an_unstratified_run_still_writes_one_plain_report(self, meta,
                                                                tmp_path):
        from stats_report import build_reports
        p = tmp_path / "s.csv"
        pd.DataFrame({"variable": ["a"], "stratum": ["all"], "term": ["G"],
                      "test": ["t"], "n_total": [10], "statistic": [1.0],
                      "p_value": [0.2], "p_value_fdr_bh": [0.3],
                      "effect_size": [0.2],
                      "effect_name": ["d"]}).to_csv(p, index=False)
        out = tmp_path / "out"
        out.mkdir()
        paths = build_reports(str(p), str(out), meta=meta)
        assert paths == [str(out / "Statistical analysis report.html")]

    def test_no_leftover_per_stratum_csv(self, split_summary, meta,
                                         tmp_path):
        from stats_report import build_reports
        out = tmp_path / "out"
        out.mkdir()
        build_reports(split_summary, str(out), meta=meta)
        leftovers = [f for f in os.listdir(out) if f.endswith(".csv")]
        assert leftovers == []


class TestEffectMatrixOnSingleFactorOutput:
    def test_renders_from_compare_col_when_term_is_absent(self, meta,
                                                          tmp_path):
        p = tmp_path / "s.csv"
        pd.DataFrame({
            "variable": ["a", "b"], "stratum": ["all"] * 2,
            "compare_col": ["Group", "Group"], "test": ["t"] * 2,
            "n_total": [10, 10], "statistic": [2.0, 1.0],
            "p_value": [0.01, 0.4], "p_value_fdr_bh": [0.02, 0.4],
            "effect_size": [0.8, 0.1], "effect_name": ["d"] * 2,
        }).to_csv(p, index=False)
        text = open(build_report(str(p), str(tmp_path / "r.html"), meta,
                                 sections=["effect_matrix"]),
                    encoding="utf-8").read()
        assert "data-plot='heatmap'" in text
        assert "No factor column" not in text


class TestFoldChangeVolcano:
    @pytest.fixture
    def preprocessed(self, tmp_path):
        p = tmp_path / "preprocessed.csv"
        rows = []
        for grp, level in (("Control", 10.0), ("Treated", 15.0)):
            for i in range(6):
                rows.append({"Mouse ID": f"{grp[:1]}{i}", "Group": grp,
                            "entrainment_amplitude": level + i * 0.1})
        pd.DataFrame(rows).to_csv(p, index=False)
        return str(p)

    @pytest.fixture
    def s_summary(self, tmp_path):
        p = tmp_path / "stats_summary.csv"
        pd.DataFrame({"variable": ["entrainment_amplitude"], "stratum": ["all"],
                      "compare_col": ["Group"], "test": ["t"],
                      "n_total": [12], "statistic": [3.0],
                      "p_value": [0.01], "p_value_fdr_bh": [0.02],
                      "effect_size": [1.2],
                      "effect_name": ["d"]}).to_csv(p, index=False)
        return str(p)

    def test_uses_the_preprocessed_tables_own_means(self, s_summary,
                                                    preprocessed, meta,
                                                    tmp_path):
        m = dict(meta, compare_cols=["Group"], reference_group="Control")
        text = open(build_report(
            s_summary, str(tmp_path / "r.html"), m,
            sections=["significance_landscape"],
            preprocessed_path=preprocessed), encoding="utf-8").read()
        assert "data-plot='volcano_lfc'" in text
        # 15.0 / 10.0 = log2(1.5) ~= 0.585, present as trace data.
        assert "0.58" in text or "0.585" in text

    def test_missing_preprocessed_path_explains_itself(self, s_summary,
                                                       meta, tmp_path):
        m = dict(meta, compare_cols=["Group"])
        text = open(build_report(
            s_summary, str(tmp_path / "r.html"), m,
            sections=["significance_landscape"]), encoding="utf-8").read()
        assert "No preprocessed table available" in text
        assert "data-plot='volcano_effect'" in text

    def test_family_row_expands_into_one_point_per_level(
            self, meta, tmp_path):
        """VisoTrack-specific: a Phase Families row (variable="IS",
        no literal preprocessed.csv column of that name) must fall
        back to the "_{var}" column-suffix search and plot one point
        per phase level, rather than being silently dropped."""
        p = tmp_path / "preprocessed.csv"
        rows = []
        for grp, ent, alt in (("Control", 0.62, 0.60),
                              ("Treated", 0.63, 0.45)):
            for i in range(6):
                rows.append({"Mouse ID": f"{grp[:1]}{i}", "Group": grp,
                            "entrainment_IS": ent + i * 0.001,
                            "altered_photoperiod_IS": alt + i * 0.001})
        pd.DataFrame(rows).to_csv(p, index=False)
        s = tmp_path / "s.csv"
        pd.DataFrame({"variable": ["IS", "IS"], "stratum": ["all"] * 2,
                      "term": ["Group", "Phase"],
                      "compare_col": ["Group"] * 2, "test": ["mixed"] * 2,
                      "n_total": [12, 12], "statistic": [3.0, 2.0],
                      "p_value": [0.01, 0.2], "p_value_fdr_bh": [0.02, 0.3],
                      "effect_size": [1.2, 0.3],
                      "effect_name": ["d"] * 2}).to_csv(s, index=False)
        m = dict(meta, compare_cols=["Group"], reference_group="Control")
        text = open(build_report(
            str(s), str(tmp_path / "r.html"), m,
            sections=["significance_landscape"],
            preprocessed_path=str(p)), encoding="utf-8").read()
        assert "IS (entrainment)" in text
        assert "IS (altered_photoperiod)" in text


class TestFullFigureComposition:
    @pytest.fixture
    def rich_summary(self, tmp_path):
        p = tmp_path / "stats_summary.csv"
        rng = np.random.default_rng(9)
        n = 10
        rows = []
        for i in range(n):
            rows.append({
                "variable": f"v{i}", "stratum": "all", "term": "Group",
                "test": "t", "n_total": 12 + i,
                "statistic": rng.uniform(1, 4),
                "p_value": max(1e-5, 0.001 * (i + 1)),
                "p_value_fdr_bh": max(1e-5, 0.003 * (i + 1)),
                "effect_size": rng.uniform(-1.5, 1.5),
                "effect_name": "d",
                "ci_low": rng.uniform(-2, 0), "ci_high": rng.uniform(0, 2),
            })
        pd.DataFrame(rows).to_csv(p, index=False)
        return str(p)

    def test_all_eight_plot_ids_render(self, rich_summary, meta, tmp_path):
        from stats_report import SECTIONS
        text = open(build_report(rich_summary, str(tmp_path / "r.html"),
                                 meta, sections=list(SECTIONS)),
                    encoding="utf-8").read()
        for plot_id in ("heatmap", "volcano_effect", "spine", "shape",
                        "bubble", "pcurve", "cumulative"):
            assert f"data-plot='{plot_id}'" in text, plot_id

    def test_default_significance_colour_is_the_app_accent(
            self, rich_summary, meta, tmp_path):
        """The default colour of the data roles is the application's data
        accent (C_DATA_ACCENT, from its profile); "down" keeps its own
        blue so the two fold-change directions stay distinguishable, and
        "ns"/"mid" stay grey."""
        from stats_report import C_DATA_ACCENT, PAL_DEFAULT
        assert PAL_DEFAULT["sig"] == C_DATA_ACCENT
        assert PAL_DEFAULT["accent"] == C_DATA_ACCENT
        assert PAL_DEFAULT["up"] == C_DATA_ACCENT
        assert PAL_DEFAULT["ns"] == "#B0B7B4"
        assert PAL_DEFAULT["down"] == "#1565C0"
        text = open(build_report(rich_summary, str(tmp_path / "r.html"),
                                 meta, sections=["significance_landscape"]),
                    encoding="utf-8").read()
        assert C_DATA_ACCENT in text


class TestHeatmapRecolourIsWellFormed:
    def test_colorscale_update_is_wrapped_for_a_single_trace(
            self, summary, meta, tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["effect_matrix"]),
                    encoding="utf-8").read()
        assert "updates.colorscale = [[[0, '#FFFFFF'], [1, end]]];" in text


class TestNoStrayLegendEntries:
    def test_marker_traces_are_not_added_to_a_legend(
            self, meta, tmp_path):
        p = tmp_path / "s.csv"
        rng = np.random.default_rng(9)
        pd.DataFrame({
            "variable": [f"v{i}" for i in range(10)], "stratum": ["all"]*10,
            "term": ["Group"]*10, "test": ["t"]*10,
            "n_total": [12+i for i in range(10)],
            "statistic": rng.uniform(1, 4, 10),
            "p_value": [max(1e-5, 0.001*(i+1)) for i in range(10)],
            "p_value_fdr_bh": [max(1e-5, 0.003*(i+1)) for i in range(10)],
            "effect_size": rng.uniform(-1.5, 1.5, 10),
            "effect_name": ["d"]*10,
            "ci_low": rng.uniform(-2, 0, 10), "ci_high": rng.uniform(0, 2, 10),
        }).to_csv(p, index=False)
        from stats_report import SECTIONS
        text = open(build_report(str(p), str(tmp_path / "r.html"),
                                 meta, sections=list(SECTIONS)),
                    encoding="utf-8").read()
        assert '"showlegend":false' in text
        assert "trace 1" not in text and "trace 2" not in text \
            and "trace 3" not in text


class TestPerPointRecolourDoesNotCollapseTheArray:
    def test_role_map_update_is_wrapped_for_a_single_trace(
            self, summary, meta, tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["significance_landscape"]),
                    encoding="utf-8").read()
        assert "updates[meta.attr || 'marker.color'] = [arr];" in text


class TestFoldChangeReferenceIsNamedOnThePlot:
    @pytest.fixture
    def preprocessed(self, tmp_path):
        p = tmp_path / "preprocessed.csv"
        rows = []
        for grp, level in (("Control", 10.0), ("Treated", 15.0)):
            for i in range(6):
                rows.append({"Mouse ID": f"{grp[:1]}{i}", "Group": grp,
                            "entrainment_amplitude": level + i * 0.1})
        pd.DataFrame(rows).to_csv(p, index=False)
        return str(p)

    @pytest.fixture
    def s_summary(self, tmp_path):
        p = tmp_path / "stats_summary.csv"
        pd.DataFrame({"variable": ["entrainment_amplitude"], "stratum": ["all"],
                      "compare_col": ["Group"], "test": ["t"],
                      "n_total": [12], "statistic": [3.0],
                      "p_value": [0.01], "p_value_fdr_bh": [0.02],
                      "effect_size": [1.2],
                      "effect_name": ["d"]}).to_csv(p, index=False)
        return str(p)

    def test_explicit_reference_appears_in_the_axis_title(
            self, s_summary, preprocessed, meta, tmp_path):
        m = dict(meta, compare_cols=["Group"], reference_group="Control")
        text = open(build_report(
            s_summary, str(tmp_path / "r.html"), m,
            sections=["significance_landscape"],
            preprocessed_path=preprocessed), encoding="utf-8").read()
        assert "vs. Control" in text

    def test_unset_reference_says_it_fell_back_to_the_first_level(
            self, s_summary, preprocessed, meta, tmp_path):
        m = dict(meta, compare_cols=["Group"])
        text = open(build_report(
            s_summary, str(tmp_path / "r.html"), m,
            sections=["significance_landscape"],
            preprocessed_path=preprocessed), encoding="utf-8").read()
        assert "first level" in text


class TestComparisonSelector:
    @pytest.fixture
    def preprocessed_3level(self, tmp_path):
        p = tmp_path / "preprocessed.csv"
        rows = []
        for grp, level in (("Control", 10.0), ("Low", 12.0), ("High", 20.0)):
            for i in range(6):
                rows.append({"Mouse ID": f"{grp[:1]}{i}", "Group": grp,
                            "entrainment_amplitude": level + i * 0.1})
        pd.DataFrame(rows).to_csv(p, index=False)
        return str(p)

    @pytest.fixture
    def s_summary(self, tmp_path):
        p = tmp_path / "stats_summary.csv"
        pd.DataFrame({"variable": ["entrainment_amplitude"], "stratum": ["all"],
                      "compare_col": ["Group"], "test": ["t"],
                      "n_total": [18], "statistic": [3.0],
                      "p_value": [0.01], "p_value_fdr_bh": [0.02],
                      "effect_size": [1.2],
                      "effect_name": ["d"]}).to_csv(p, index=False)
        return str(p)

    def test_three_levels_produce_a_selector_with_both_contrasts(
            self, s_summary, preprocessed_3level, meta, tmp_path):
        m = dict(meta, compare_cols=["Group"], reference_group="Control")
        text = open(build_report(
            s_summary, str(tmp_path / "r.html"), m,
            sections=["significance_landscape"],
            preprocessed_path=preprocessed_3level), encoding="utf-8").read()
        assert "select class='plot-comparison'" in text
        assert "High vs Control" in text
        assert "Low vs Control" in text

    def test_two_levels_show_no_selector(self, tmp_path, meta):
        p = tmp_path / "preprocessed.csv"
        rows = []
        for grp, level in (("Control", 10.0), ("Treated", 15.0)):
            for i in range(6):
                rows.append({"Mouse ID": f"{grp[:1]}{i}", "Group": grp,
                            "entrainment_amplitude": level + i * 0.1})
        pd.DataFrame(rows).to_csv(p, index=False)
        s = tmp_path / "s.csv"
        pd.DataFrame({"variable": ["entrainment_amplitude"], "stratum": ["all"],
                      "compare_col": ["Group"], "test": ["t"],
                      "n_total": [12], "statistic": [3.0], "p_value": [0.01],
                      "p_value_fdr_bh": [0.02], "effect_size": [1.2],
                      "effect_name": ["d"]}).to_csv(s, index=False)
        m = dict(meta, compare_cols=["Group"], reference_group="Control")
        text = open(build_report(
            str(s), str(tmp_path / "r.html"), m,
            sections=["significance_landscape"],
            preprocessed_path=str(p)), encoding="utf-8").read()
        assert "select class='plot-comparison'" not in text

    def test_only_the_first_contrast_is_visible_on_load(
            self, s_summary, preprocessed_3level, meta, tmp_path):
        m = dict(meta, compare_cols=["Group"], reference_group="Control")
        text = open(build_report(
            s_summary, str(tmp_path / "r.html"), m,
            sections=["significance_landscape"],
            preprocessed_path=preprocessed_3level), encoding="utf-8").read()
        assert '"visible":true' in text
        assert '"visible":false' in text


class TestNoStrayLegendOnDiscoveryCurve:
    def test_discovery_curve_is_not_in_a_legend(self, summary, meta,
                                                tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["robustness"]),
                    encoding="utf-8").read()
        assert '"showlegend":false' in text


class TestLFCThresholdIsGenomicsConvention:
    def test_threshold_constant_is_one(self):
        from stats_report import LFC_THRESH
        assert LFC_THRESH == 1.0

    def test_annotation_reads_two_x(self, s_summary, preprocessed, meta,
                                    tmp_path):
        m = dict(meta, compare_cols=["Group"], reference_group="Control")
        text = open(build_report(
            s_summary, str(tmp_path / "r.html"), m,
            sections=["significance_landscape"],
            preprocessed_path=preprocessed), encoding="utf-8").read()
        assert "|FC| = 2.00" in text

    @pytest.fixture
    def preprocessed(self, tmp_path):
        p = tmp_path / "preprocessed.csv"
        rows = []
        for grp, level in (("Control", 10.0), ("Treated", 25.0)):
            for i in range(6):
                rows.append({"Mouse ID": f"{grp[:1]}{i}", "Group": grp,
                            "entrainment_amplitude": level + i * 0.1})
        pd.DataFrame(rows).to_csv(p, index=False)
        return str(p)

    @pytest.fixture
    def s_summary(self, tmp_path):
        p = tmp_path / "stats_summary.csv"
        pd.DataFrame({"variable": ["entrainment_amplitude"], "stratum": ["all"],
                      "compare_col": ["Group"], "test": ["t"],
                      "n_total": [12], "statistic": [3.0],
                      "p_value": [0.01], "p_value_fdr_bh": [0.02],
                      "effect_size": [1.2],
                      "effect_name": ["d"]}).to_csv(p, index=False)
        return str(p)


class TestDiscoveryCurveMatchesVisoTrace:
    def test_axis_titles_match_visotrace_exactly(self, summary, meta,
                                                 tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["robustness"]),
                    encoding="utf-8").read()
        assert "q-value threshold (log)" in text
        assert "Cumulative discoveries" in text

    def test_annotation_names_alpha_and_the_discovery_count(
            self, summary, meta, tmp_path):
        text = open(build_report(summary, str(tmp_path / "r.html"), meta,
                                 sections=["robustness"]),
                    encoding="utf-8").read()
        assert "discoveries" in text
        assert "\\u03b1 = 0.05" in text or "α = 0.05" in text


class TestNotAnalysed:
    """Measurements the run could not test are named in the report, with
    the reason, instead of being absent from every figure."""

    def _html(self, summary, meta, tmp_path, rows, **extra):
        out = tmp_path / "r.html"
        build_report(summary, str(out), meta=dict(meta, not_analysed=rows,
                                                  **extra),
                     sections=[])
        return out.read_text(encoding="utf-8")

    def test_listed_with_the_reason(self, summary, meta, tmp_path):
        html = self._html(summary, meta, tmp_path, [
            {"variable": "Flat_signal", "stratum": "",
             "reason": "Its values do not vary, so there is nothing to test."}])
        assert "<h2>Not analysed</h2>" in html
        assert "Flat_signal" in html and "do not vary" in html

    def test_no_section_when_everything_was_tested(self, summary, meta,
                                                   tmp_path):
        assert "Not analysed" not in self._html(summary, meta, tmp_path, [])

    def test_a_split_report_lists_only_its_own_subset(self, summary, meta,
                                                      tmp_path):
        rows = [{"variable": "A_only", "stratum": "Genotype=WT",
                 "reason": "Too few values in this stratum to run the test."},
                {"variable": "B_only", "stratum": "Genotype=KO",
                 "reason": "Too few values in this stratum to run the test."}]
        html = self._html(summary, meta, tmp_path, rows,
                          stratum_level="Genotype=WT")
        assert "A_only" in html and "B_only" not in html


class TestFamilyCoherence:
    """One line per repeated-measures family across its levels, for the
    selected comparison."""

    @pytest.fixture
    def tables(self, tmp_path, rng):
        n = 12
        pre = pd.DataFrame({"Group": ["Control"] * 6 + ["Treated"] * 6})
        for level, shift in (("low", 1.0), ("mid", 1.5), ("high", 2.0)):
            pre[f"{level}_signal"] = np.r_[rng.normal(10, 1, 6),
                                           rng.normal(10 * shift, 1, 6)]
        pre["plain_measure"] = rng.normal(5, 1, n)
        pre_path = tmp_path / "preprocessed.csv"
        pre.to_csv(pre_path, index=False)
        summary = pd.DataFrame([
            {"variable": "signal", "stratum": "all", "term": "Group",
             "p_value": 0.001, "p_value_fdr_bh": 0.002,
             "effect_size": 0.6, "effect_name": "partial η²",
             "n_total": n},
            {"variable": "plain_measure", "stratum": "all", "term": "Group",
             "p_value": 0.5, "p_value_fdr_bh": 0.5, "effect_size": 0.1,
             "effect_name": "Cohen's d", "n_total": n}])
        s_path = tmp_path / "stats_summary.csv"
        summary.to_csv(s_path, index=False)
        return s_path, pre_path

    def test_a_family_is_drawn_across_its_levels_in_order(self, tables,
                                                          tmp_path):
        s_path, pre_path = tables
        out = tmp_path / "r.html"
        build_report(str(s_path), str(out),
                     meta={"compare_cols": ["Group"], "alpha": 0.05},
                     sections=["family_coherence"],
                     preprocessed_path=str(pre_path))
        html = out.read_text(encoding="utf-8")
        assert "<h2>Family coherence</h2>" in html
        assert "plot-coherence_0" in html
        # The levels run low, mid, high, not alphabetically.
        assert '"categoryarray":["low","mid","high"]' in html
        assert "plain_measure" not in html.split(
            "<h2>Family coherence</h2>")[1].split("</section>")[0]

    def test_without_families_the_section_says_so(self, tables, tmp_path):
        s_path, pre_path = tables
        summary = pd.read_csv(s_path)
        summary = summary[summary["variable"] == "plain_measure"]
        summary.to_csv(s_path, index=False)
        out = tmp_path / "r.html"
        build_report(str(s_path), str(out),
                     meta={"compare_cols": ["Group"], "alpha": 0.05},
                     sections=["family_coherence"],
                     preprocessed_path=str(pre_path))
        assert "No measurement was recorded across two or more levels" \
            in out.read_text(encoding="utf-8")

    def test_declared_families_are_used(self, tmp_path, rng):
        pre = pd.DataFrame({"Group": ["A"] * 5 + ["B"] * 5,
                            "first": rng.normal(10, 1, 10),
                            "second": rng.normal(12, 1, 10)})
        pre_path = tmp_path / "preprocessed.csv"
        pre.to_csv(pre_path, index=False)
        pd.DataFrame([{"variable": "ladder", "stratum": "all",
                       "term": "Group", "p_value": 0.2,
                       "p_value_fdr_bh": 0.2, "effect_size": 0.1,
                       "effect_name": "partial η²", "n_total": 10}]
                     ).to_csv(tmp_path / "s.csv", index=False)
        out = tmp_path / "r.html"
        build_report(str(tmp_path / "s.csv"), str(out),
                     meta={"compare_cols": ["Group"], "alpha": 0.05,
                           "families": {"ladder": ["first", "second"]}},
                     sections=["family_coherence"],
                     preprocessed_path=str(pre_path))
        assert "plot-coherence_0" in out.read_text(encoding="utf-8")
