"""
Smoke tests: the GUI must actually construct, and its gates must hold.

These cannot judge whether the interface *looks* right; that needs a
person. They catch what stops it from running at all: a widget option
Tk rejects, a page builder that fails on real data, a gate that lets a
user through with nothing to run. Every page of every mode is built on
the bundled Demo Light Colours project, then the window is destroyed
without entering the event loop.

Skipped where no display is available, so a headless run reports
honestly instead of failing for the wrong reason.
"""
import json
import os
import sys

import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..")
_APP = os.path.join(_ROOT, "app")
sys.path.insert(0, _APP)

tk = pytest.importorskip("tkinter")


def _display_available():
    try:
        r = tk.Tk()
        r.destroy()
        return True
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not _display_available(), reason="no display available for tkinter")

DEMO = "Demo Light Colours"


def _load_gui_module():
    import importlib.util
    path = os.path.join(_APP, "VisoPupil GUI.py")
    spec = importlib.util.spec_from_file_location("visopupil_gui", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(autouse=True)
def _no_blocking_dialogs(monkeypatch):
    """A message box nobody answers would hang the suite; record it."""
    import tkinter.messagebox  # noqa: F401
    seen = []
    for name in ("showwarning", "showerror", "showinfo"):
        monkeypatch.setattr(tk.messagebox, name,
                            lambda *a, _n=name, **k: seen.append((_n, a)))
    monkeypatch.setattr(tk.messagebox, "askyesno",
                        lambda *a, **k: seen.append(("askyesno", a)) or False)
    return seen


@pytest.fixture(scope="module")
def gui():
    return _load_gui_module()


@pytest.fixture
def app(gui):
    a = gui.VisoPupilApp()
    a.root.withdraw()
    yield a
    import design
    import i18n
    design.set_appearance("light")
    i18n.set_language("en")
    try:
        a.root.destroy()
    except Exception:
        pass


def _point_at_demo(app):
    app.data_var.set(os.path.join(_ROOT, "samples", "data", DEMO))
    app.output_var.set(os.path.join(_ROOT, "samples", "output"))
    app.project_var.set(DEMO)


def _walk_mode(app, mode):
    app._enter_mode(mode)
    assert app.mode == mode
    for i in range(len(app._flow)):
        app.step_index = i
        app._show_step()
        app.root.update_idletasks()


class TestConstruction:
    def test_app_builds_on_the_welcome_screen(self, app):
        assert app.root.title() == "VisoPupil"
        assert app.mode is None
        assert app._view == "welcome"

    def test_home_builds(self, app):
        app._show_home()
        app.root.update_idletasks()
        assert app._view == "home"

    def test_a_folder_without_station_output_blocks_pupil_analysis(
            self, app, tmp_path):
        app.data_var.set(str(tmp_path))
        app.output_var.set(str(tmp_path))
        app.project_var.set("Empty")
        assert "Station" in app._mode_blocker("pupil")

    @pytest.mark.parametrize("mode", ["pupil", "stats", "viz"])
    def test_every_step_builds_on_the_demo(self, app, mode):
        _point_at_demo(app)
        _walk_mode(app, mode)

    def test_the_demo_recordings_are_found(self, app):
        _point_at_demo(app)
        _walk_mode(app, "pupil")
        # 24 recordings; the station chose the CLAHE version of one.
        assert len({r["video"] for r in app._recordings}) == 24
        assert sum(r["version"] == "clahe" for r in app._recordings) == 1
        assert not app._intake["blocked"]
        assert {r["fps"] for r in app._recordings} == {25.0, 30.0}
        sources = {t["onset_source"] for r in app._recordings
                   for t in r["timing"]}
        assert sources == {"detected", "nominal"}

    def test_the_pilots_exclusions_reach_the_recordings(self, app):
        app.data_var.set(os.path.join(_ROOT, "samples", "data",
                                      "Demo Pilot"))
        app.output_var.set(os.path.join(_ROOT, "samples", "output"))
        app.project_var.set("Demo Pilot")
        _walk_mode(app, "pupil")
        whole = [r["video"] for r in app._recordings if r["excluded_video"]]
        trials = {r["video"]: r["excluded_trials"] for r in app._recordings
                  if r["excluded_trials"]}
        assert whole == ["P04_popper_photomotor_white"]
        assert list(trials) == ["P02_control_photomotor_white"]
        assert app._protocol()["name"] == "pilot-plr"


    def test_changing_data_folder_replaces_the_metadata(self, app):
        """The metadata found for one Data folder must not stay on after
        the user points Data folder at another project."""
        _point_at_demo(app)
        _walk_mode(app, "pupil")
        first = app.pupil_metadata_path_var.get()
        assert DEMO in first
        app._show_home()
        pilot = os.path.join(_ROOT, "samples", "data", "Demo Pilot")
        app.data_var.set(pilot)
        app.project_var.set("Demo Pilot")
        _walk_mode(app, "pupil")
        assert app.pupil_metadata_path_var.get() == os.path.join(
            pilot, "metadata.csv")
        id_col = app._pupil_metadata_grid_cols[0]
        ids = {str(r[id_col]) for r in app._pupil_metadata_grid_rows}
        assert ids and all(i.startswith("P") for i in ids)

    def test_animals_missing_from_the_metadata_are_named(
            self, app, tmp_path):
        import shutil
        pilot = tmp_path / "Demo Pilot"
        shutil.copytree(os.path.join(_ROOT, "samples", "data",
                                     "Demo Pilot"), pilot)
        meta = (pilot / "metadata.csv").read_text().splitlines()
        dropped = meta[1].split(",")[0]
        (pilot / "metadata.csv").write_text("\n".join(meta[:1] + meta[2:]))
        app.data_var.set(str(pilot))
        app.output_var.set(str(tmp_path))
        app.project_var.set("Demo Pilot")
        _walk_mode(app, "pupil")
        notes = app._recording_warnings()
        assert any("no row in the metadata" in n and dropped in n
                   for n in notes)

    def test_the_recordings_table_scrolls_sideways(self, app):
        _point_at_demo(app)
        _walk_mode(app, "pupil")
        holder = {}
        orig = app._render_recordings_table

        def spy(parent):
            holder["parent"] = parent
            return orig(parent)
        app._render_recordings_table = spy
        app.step_index = app._flow.index("recordings")
        app._show_step()
        bars = [w for w in holder["parent"].winfo_children()[0]
                .winfo_children()[0].winfo_children()
                if isinstance(w, tk.Scrollbar)]
        assert {str(b.cget("orient")) for b in bars} == {"vertical",
                                                         "horizontal"}


    def test_treatment_from_the_file_names_can_be_compared(self, app,
                                                           gui):
        drug = "Demo Drug Combination"
        app.data_var.set(os.path.join(_ROOT, "samples", "data", drug))
        app.output_var.set(os.path.join(_ROOT, "samples", "output"))
        app.project_var.set(drug)
        _walk_mode(app, "pupil")
        assert app._treatment_choice_offered()
        app.pupil_compare_cols = [gui._TREATMENT]
        app.step_index = app._flow.index("compare")
        app._show_step()
        assert app._resolved_pupil_compare_cols() == [gui._TREATMENT]
        assert set(app.pupil_group_colors["_all"]) >= {
            "control", "popper", "sildenafil", "sildenafilandpopper"}
        _walk_mode(app, "viz")
        assert app._viz_candidates()[0] == gui._TREATMENT
        app.viz_compare_cols = [gui._TREATMENT]
        assert app._viz_group_values() == [
            "control", "popper", "sildenafil", "sildenafil + popper"]

    def test_dumbbell_pairs_build_and_plot(self, app, gui, tmp_path):
        """The Dumbbells type shows its pair editor; the pairs reach Plots
        and round-trip through the saved analysis."""
        drug = "Demo Drug Combination"
        app.data_var.set(os.path.join(_ROOT, "samples", "data", drug))
        app.output_var.set(os.path.join(_ROOT, "samples", "output"))
        app.project_var.set(drug)
        _walk_mode(app, "viz")
        app.viz_plot_types["dumbbells"].set(True)
        app.step_index = len(app._flow) - 1
        app._show_step()
        app.root.update_idletasks()
        assert app.viz_dumbbell_pairs[0] == ["t50_s", "t90_s"]
        state = app._analysis_state()
        assert state["plots"]["dumbbell_pairs"][0] == ["t50_s", "t90_s"]
        import plots_pupil
        src = tmp_path / "t.csv"
        table = plots_pupil.treatment_long(app._stats_df)   # compared by treatment
        table.to_csv(src, index=False)
        col = gui._TREATMENT
        groups = sorted(table[col].dropna().astype(str).unique())
        out = plots_pupil.process_plots_pupil(
            str(src), str(tmp_path / "viz"), col,
            {g: "#000000" for g in groups}, plot_types={"dumbbells"},
            dumbbell_pairs=[("t50_s", "t90_s")])
        assert out and all(p.endswith("t50_s__t90_s.pdf") for p in out)

class TestModeBlocker:
    def test_empty_fields_block_every_mode(self, app):
        for mode in ("pupil", "stats", "viz"):
            assert app._mode_blocker(mode)

    def test_a_station_folder_unblocks_pupil_only(self, app, tmp_path):
        app.data_var.set(os.path.join(_ROOT, "samples", "data", DEMO))
        app.output_var.set(str(tmp_path))
        app.project_var.set("P")
        assert not app._mode_blocker("pupil")
        assert app._mode_blocker("stats")
        assert app._mode_blocker("viz")

    def test_the_per_animal_table_unblocks_stats_and_viz(self, app):
        _point_at_demo(app)
        for mode in ("pupil", "stats", "viz"):
            assert not app._mode_blocker(mode)

    def test_entering_a_blocked_mode_leaves_it_unset(self, app):
        app._enter_mode("stats")
        assert app.mode is None


class TestProtocolAndDetection:
    def test_the_demo_protocol_is_valid(self, app):
        _point_at_demo(app)
        app._refresh_recordings()
        ok, why = app._validate_protocol()
        assert ok, why

    def test_a_pre_window_longer_than_the_dark_is_refused(self, app):
        _point_at_demo(app)
        app._refresh_recordings()
        app.pre_s_var.set("400")
        ok, why = app._validate_protocol()
        assert not ok
        assert "pre window" in why

    def test_a_non_numeric_threshold_is_refused(self, app):
        app.detect_vars["eye_score_min"].set("high")
        ok, why = app._validate_detection()
        assert not ok

    def test_the_station_filters_are_locked_and_a_change_is_reported(
            self, app):
        assert not app.unlock_filters_var.get()
        assert app._filters_changed() == []
        app.detect_vars["eye_score_min"].set("0.7")
        assert app._filters_changed() == ["Minimum eye score"]
        settings = app._pupil_settings()
        assert settings["eye_score_min"] == 0.7
        assert settings["area_jump_thr"] == 0.25      # shown as × 4

    def test_large_area_removal_is_off_by_default(self, app):
        assert app._pupil_settings()["d0_enabled"] is False
        app.d0_enabled_var.set(True)
        assert app._pupil_settings()["d0_enabled"] is True
        app._restore_detection()
        assert app._pupil_settings()["d0_enabled"] is False


class TestStatistics:
    def test_the_conditions_form_families(self, app):
        _point_at_demo(app)
        _walk_mode(app, "stats")
        assert app._condition_families
        levels = app._family_conditions()
        assert levels == ["uv_white"] or len(levels) >= 2

    def test_trial_as_a_factor_switches_the_families(self, app):
        _point_at_demo(app)
        _walk_mode(app, "stats")
        assert all(t is None for f in app._condition_families
                   for t in f["trials"])
        app.by_trial_var.set(True)
        app._on_by_trial()
        trial_fams = [f for f in app._condition_families
                      if any(t is not None for t in f["trials"])]
        assert trial_fams
        assert {1, 2, 3} <= {t for f in trial_fams for t in f["trials"]}

    def test_one_condition_offers_the_trials_alone(self, app, tmp_path):
        """A protocol with one condition and several lights has no family
        across conditions; Trial still makes the lights repeated
        measures, and switching it on turns the comparison on."""
        import numpy as np
        import pandas as pd
        _point_at_demo(app)
        _walk_mode(app, "stats")
        rng = np.random.default_rng(1)
        table = pd.DataFrame({"Mouse_ID": [f"M{i}" for i in range(8)],
                              "Gender": ["Female", "Male"] * 4})
        table["control_white_constriction_ratio"] = rng.normal(0.5, 0.1, 8)
        for t in (1, 2, 3):
            table[f"control_white_trial{t}_constriction_ratio"] = \
                rng.normal(0.5, 0.1, 8)
        path = tmp_path / "pupil_metrics_report.csv"
        table.to_csv(path, index=False)
        app._load_stats_source(str(path))
        app.step_index = app._flow.index("factors")
        app._show_step()
        assert app._condition_families == []
        app.by_trial_var.set(True)
        app._on_by_trial()
        assert app._condition_families
        assert app.test_conditions_var.get()
        assert {1, 2, 3} <= {t for f in app._condition_families
                             for t in f["trials"]}
        app.by_trial_var.set(False)
        app._on_by_trial()
        assert not app.test_conditions_var.get()

    def test_the_mixed_model_is_the_default(self, app):
        assert app.family_model_var.get() == "mixed"

    def test_condition_comparison_alone_is_enough(self, app):
        _point_at_demo(app)
        _walk_mode(app, "stats")
        app.compare_cols, app.within_cols = [], []
        app.test_conditions_var.set(True)
        ok, why = app._validate_factors()
        assert ok, why

    def test_treatment_is_a_factor_tested_across_the_conditions(
            self, app, gui):
        drug = "Demo Drug Combination"
        app.data_var.set(os.path.join(_ROOT, "samples", "data", drug))
        app.output_var.set(os.path.join(_ROOT, "samples", "output"))
        app.project_var.set(drug)
        _walk_mode(app, "stats")
        assert app._stats_treatment_offered()
        app.test_conditions_var.set(False)
        app.step_index = app._flow.index("factors")
        app._show_step()
        first = next(v for side, i, v, _c in app._stats_factor_combos
                     if i == 0)
        first.set(gui._TREATMENT)
        app._sync_factor_controls()
        assert app.treatment_factor
        assert app.test_conditions_var.get()
        assert gui._TREATMENT not in app.compare_cols
        ok, why = app._validate_factors()
        assert ok, why
        app.test_conditions_var.set(False)
        ok, why = app._validate_factors()
        assert not ok and "Condition comparison" in why

    def test_nested_needs_a_random_effect(self, app):
        _point_at_demo(app)
        _walk_mode(app, "stats")
        app.design_type.set("nested")
        app.random_col.set(app.random_col.get())
        ok, why = app._validate_design()
        assert not ok
        assert "random effect" in why


class TestRedraw:
    """Language and appearance switch in place: the window, the mode,
    the step and every choice stay."""

    def test_appearance_switch_keeps_the_page(self, app):
        _point_at_demo(app)
        _walk_mode(app, "stats")
        app.step_index = 2
        app._show_step()
        app.by_trial_var.set(True)
        root = app.root
        app._set_appearance("dark")
        assert app.root is root
        assert (app.mode, app.step_index, app._view) == ("stats", 2, "step")
        assert app.by_trial_var.get() is True
        import design
        assert design.is_dark()
        app._set_appearance("light")
        assert not design.is_dark()

    def test_language_switch_keeps_the_page(self, app):
        _point_at_demo(app)
        _walk_mode(app, "pupil")
        app.step_index = 1
        app._show_step()
        app._set_language("es")
        assert (app.mode, app.step_index, app._view) == ("pupil", 1, "step")
        app._set_language("en")


class TestSavedAnalyses:
    def test_choices_round_trip(self, app, tmp_path):
        _point_at_demo(app)
        app.by_trial_var.set(True)
        app.family_model_var.set("anova")
        app.d0_enabled_var.set(True)
        path = tmp_path / "a.visopupil.json"
        app._write_analysis(str(path))
        state = json.loads(path.read_text(encoding="utf-8"))
        assert state["stats"]["by_trial"] is True
        assert state["stats"]["family_model"] == "anova"
        assert state["pupil"]["remove_large_areas"] is True
        app.by_trial_var.set(False)
        app.family_model_var.set("mixed")
        app.d0_enabled_var.set(False)
        app._open_analysis(str(path))
        assert app.by_trial_var.get() is True
        assert app.family_model_var.get() == "anova"
        assert app.d0_enabled_var.get() is True


class TestDirectoryConventions:
    def test_numbered_output_folders_are_siblings(self, app, tmp_path):
        app.output_var.set(str(tmp_path))
        app.project_var.set("Demo")
        base = os.path.join(str(tmp_path), "Demo")
        assert app._pupil_dir() == os.path.join(base, "(1) Pupil analysis")
        assert app._stats_dir() == os.path.join(base,
                                                "(2) Statistical analysis")
        assert app._viz_dir() == os.path.join(base,
                                              "(3) Results visualization")
        assert app._reports_dir() == os.path.join(base,
                                                  "(4) VisoPupil reports")


class TestThemeAndFlowTables:
    def test_every_mode_has_a_theme_and_a_title(self, gui):
        for mode in gui._MODE_FLOWS:
            assert mode in gui._MODE_TITLES
            assert mode in gui._MODE_SUBTITLES
            assert mode in gui._MODE_THEMES

    def test_every_flow_step_has_a_label_an_intro_and_help(self, gui):
        import help_modal
        for flow in gui._MODE_FLOWS.values():
            for step in flow:
                assert step in gui._WIZARD_LABELS
                assert gui._STEP_INTRO.get(step), step
                assert help_modal._HELP_CONTENT.get(step), step


def _settings_dialog(root):
    import tkinter as tk
    wins = [w for w in root.winfo_children()
            if isinstance(w, tk.Toplevel) and w.winfo_exists()]
    return wins[-1] if wins else None


def _segments(widget):
    import widgets
    out = []
    for child in widget.winfo_children():
        if isinstance(child, widgets.SegmentedControl):
            out.append(child)
        out += _segments(child)
    return out


def _settle(root, until):
    import time
    end = time.time() + 2
    while time.time() < end and not until():
        root.update()
        time.sleep(0.02)


class TestSettingsDialog:
    """Language and appearance are chosen in one Settings dialog; a
    choice redraws the window in place and the dialog comes back."""

    def test_appearance_choices_redraw_and_reopen(self, app):
        import design
        try:
            app._show_settings()
            dlg = _settings_dialog(app.root)
            assert dlg is not None
            lang, look = _segments(dlg)
            assert [v for v, _ in look._opts] == ["light", "dark", "system"]
            look._command("dark")
            _settle(app.root, lambda: _settings_dialog(app.root) is not None)
            assert design.is_dark()
            assert app._settings["appearance"] == "dark"
            dlg = _settings_dialog(app.root)
            assert dlg is not None
            _segments(dlg)[1]._command("system")
            _settle(app.root, lambda: _settings_dialog(app.root) is not None)
            assert design.appearance() == "system"
            assert design.is_dark() == (design.system_appearance() == "dark")
            _segments(_settings_dialog(app.root))[0]._command("es")
            _settle(app.root, lambda: _settings_dialog(app.root) is not None)
            assert _settings_dialog(app.root).title() == "Ajustes"
        finally:
            import i18n
            i18n.set_language("en")
            design.set_appearance("light")
