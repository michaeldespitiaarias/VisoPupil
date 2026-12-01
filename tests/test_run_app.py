"""Tests of stats/run.py specific to VisoPupil: the measurement
columns its own engines write."""
import os
import sys

import numpy as np
import pandas as pd
import pytest

_ROOT = os.path.join(os.path.dirname(__file__), "..")
sys.path.insert(0, os.path.join(_ROOT, "stats"))
sys.path.insert(0, os.path.join(_ROOT, "helpers"))

from run import (  # noqa: E402
    NOT_ANALYSED, DesignError, bh_fdr, build_summary, choose_module,
    clear_previous_results, record_not_analysed, run_analysis,
)


class TestConditionColumn:
    """build_summary names the condition a {condition}_{metric} variable
    belongs to (condition_families.parse_condition_col), so a reader can
    tell which treatment and light a plain-tested column is."""

    def test_condition_graded_variable_gets_its_condition(self, tmp_path):
        out = tmp_path / "o"
        out.mkdir()
        pd.DataFrame({
            "variable": ["drug_white_constriction_ratio", "uv_t50_s"],
            "stratum": ["all"] * 2, "term": ["Genotype"] * 2,
            "p_value": [0.5, 0.2],
        }).to_csv(out / "results.csv", index=False)
        df = pd.read_csv(build_summary(str(out)))
        got = dict(zip(df["variable"], df["Condition"]))
        assert got["drug_white_constriction_ratio"] == "drug_white"
        assert got["uv_t50_s"] == "uv"

    def test_family_and_unknown_variables_get_a_blank_condition(
            self, tmp_path):
        """A family-tested row's variable is already the bare metric name
        (spanning every condition at once), and an arbitrary column is not
        condition-graded at all: both read blank."""
        out = tmp_path / "o"
        out.mkdir()
        pd.DataFrame({
            "variable": ["constriction_ratio", "some_arbitrary_column"],
            "stratum": ["all"] * 2, "term": ["Treatment"] * 2,
            "p_value": [0.1, 0.9],
        }).to_csv(out / "results.csv", index=False)
        df = pd.read_csv(build_summary(str(out)))
        cond = df.set_index("variable")["Condition"]
        assert cond["constriction_ratio"] == "" or pd.isna(
            cond["constriction_ratio"])
        assert (cond["some_arbitrary_column"] == ""
                or pd.isna(cond["some_arbitrary_column"]))
