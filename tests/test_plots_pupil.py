"""
Plots compared by treatment: treatment is named in the recordings' file
names and varies within an animal, so the per-animal table is reshaped to
one row per animal and treatment before plotting. Built on the bundled
Demo Drug Combination output.
"""
import os

import pandas as pd
import pytest

import plots_pupil
from condition_families import TREATMENT_COL

_DEMO = os.path.join(os.path.dirname(__file__), "..", "samples", "output",
                     "Demo Drug Combination", "(1) Pupil analysis",
                     "(2) response")


@pytest.fixture
def table():
    path = os.path.join(_DEMO, "pupil_metrics_report.csv")
    if not os.path.isfile(path):
        pytest.skip("samples not baked")
    return pd.read_csv(path)


def test_the_table_names_its_treatments(table):
    assert plots_pupil.table_treatments(table.columns) == \
        ["control", "popper", "sildenafil", "sildenafil + popper"]


def test_one_row_per_animal_and_recorded_treatment(table):
    long = plots_pupil.treatment_long(table)
    assert TREATMENT_COL in long.columns
    # 8 animals x 4 treatments, minus the 3 recordings the demo lacks.
    assert len(long) == 29
    assert long.groupby("Mouse_ID")[TREATMENT_COL].nunique().max() == 4
    assert "white_constriction_ratio" in long.columns
    assert "white_trial1_constriction_ratio" in long.columns
    row = long[(long["Mouse_ID"] == table["Mouse_ID"].iloc[0])
               & (long[TREATMENT_COL] == "popper")]
    assert row["white_constriction_ratio"].iloc[0] == pytest.approx(
        table["popper_white_constriction_ratio"].iloc[0])


def test_compared_by_treatment_bars_per_treatment_and_lines_per_trial(
        table, tmp_path):
    src = tmp_path / "long.csv"
    plots_pupil.treatment_long(table).to_csv(src, index=False)
    colours = {"control": "#E69F00", "popper": "#882255",
               "sildenafil": "#56B4E9", "sildenafil + popper": "#0072B2"}
    written = plots_pupil.process_plots_pupil(
        str(src), str(tmp_path / "out"), TREATMENT_COL, colours,
        plot_types={"lineplots", "barplots"})
    names = {os.path.relpath(p, tmp_path / "out") for p in written}
    assert os.path.join("barplots", "constriction_ratio__white.pdf") in names
    assert os.path.join("lineplots", "constriction_ratio__trials.pdf") \
        in names
    assert all(os.path.isfile(p) for p in written)
