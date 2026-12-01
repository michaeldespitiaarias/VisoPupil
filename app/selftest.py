"""
Self-test: ``VisoPupil --selftest`` (or ``python "app/VisoPupil GUI.py"
--selftest``) runs the bundled Demo Light Colours project through Pupil
Analysis, Statistical Analysis and Plots without showing a window, then
exits with 0 when every stage produced its outputs and 1 otherwise. The
full trace goes to the log file (see runtime_support.start_logging).

Build scripts run it straight after packaging, so an executable that
starts but cannot actually analyse anything (a missing library, a worker
process that fails to start) is caught on the machine that built it.
"""
import os
import shutil
import sys
import tempfile
import time
import traceback

EXAMPLE = "Demo Light Colours"


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _pdf_count(folder):
    return sum(f.endswith(".pdf")
               for _r, _d, files in os.walk(folder) for f in files)


def _check_no_error(out_project):
    log = os.path.join(out_project, "error.log")
    if os.path.isfile(log):
        with open(log, encoding="utf-8") as fh:
            raise RuntimeError(fh.read()[-3000:])


def main():
    import __main__ as gui
    started = time.time()
    work = tempfile.mkdtemp(prefix="visopupil-selftest-")
    try:
        project = os.path.join(work, "data", EXAMPLE)
        shutil.copytree(os.path.join(gui._SAMPLES_DATA_DIR, EXAMPLE), project)
        output = os.path.join(work, "output")
        out_project = os.path.join(output, EXAMPLE)

        app = gui.VisoPupilApp()
        # A run reports failure through a Tk callback that never
        # fires without an event loop; capture it directly instead.
        failures = []
        app._run_failed = lambda message, notify=True: failures.append(
            message)
        app.root.withdraw()
        try:
            app.data_var.set(project)
            app.output_var.set(output)
            app.project_var.set(EXAMPLE)

            app._enter_mode("pupil")
            for i in range(len(app._flow)):
                app.step_index = i
                app._show_step()
            app.pupil_compare_cols = ["Genotype"]
            app._show_step()
            app._do_run_pupil()
            _require(not failures, "; ".join(failures))
            _check_no_error(out_project)
            report_csv = os.path.join(out_project, "(1) Pupil analysis",
                                      "(2) response",
                                      "pupil_metrics_report.csv")
            _require(os.path.isfile(report_csv), "per-animal table missing")
            print(f"pupil analysis: ok ({time.time() - started:.0f} s)")

            app._enter_mode("stats")
            app.design_type.set("between")
            app.by_trial_var.set(True)
            app.step_index = app._flow.index("factors")
            app._show_step()
            for side, i, var, _combo in app._stats_factor_combos:
                if side == "between" and i == 0:
                    var.set("Genotype")
            app._sync_factor_controls()
            app.step_index = app._flow.index("report")
            app._show_step()
            app._do_run_stats()
            _require(not failures, "; ".join(failures))
            _check_no_error(out_project)
            _require(os.path.isfile(os.path.join(
                out_project, "(2) Statistical analysis", "stats_summary.csv")),
                "stats_summary.csv missing")
            print(f"statistical analysis: ok ({time.time() - started:.0f} s)")

            app._enter_mode("viz")
            app.step_index = app._flow.index("figures")
            app._show_step()
            for i, var, _combo in app._viz_compare_combos:
                if i == 0:
                    var.set("Genotype")
            app._sync_viz_controls()
            app._do_run_viz()
            _require(not failures, "; ".join(failures))
            _check_no_error(out_project)
            n_pdf = _pdf_count(os.path.join(out_project,
                                            "(3) Results visualization"))
            _require(n_pdf > 0, "plots produced no PDF")
            print(f"plots: ok, {n_pdf} PDFs ({time.time() - started:.0f} s)")
        finally:
            app.root.destroy()
        print("SELFTEST PASSED")
        return 0
    except Exception:
        print("SELFTEST FAILED")
        traceback.print_exc(file=sys.stdout)
        return 1
    finally:
        sys.stdout.flush()
        shutil.rmtree(work, ignore_errors=True)
