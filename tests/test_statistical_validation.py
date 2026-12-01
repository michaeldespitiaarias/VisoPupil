"""Statistical validation on simulated data with a known truth: the
engines must agree with reference implementations and keep their error
rates (Track 1 of the validation plan for VisoStats)."""
import os

import numpy as np
import pandas as pd
import pytest
from scipy import stats

import repeated_mixed as rm
from hypothesis_contrast import process_hypothesis_contrast


def _two_groups(seed, shift=0.0, n=10):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "Sample ID": [f"s{i}" for i in range(2 * n)],
        "Group": ["A"] * n + ["B"] * n,
        "Weight_g": np.r_[rng.normal(20, 2, n), rng.normal(20 + shift, 2, n)],
    })


def test_two_groups_match_scipy(tmp_path):
    df = _two_groups(4, shift=2.0)
    p = tmp_path / "pre.csv"
    df.to_csv(p, index=False)
    out = tmp_path / "out"
    out.mkdir()
    process_hypothesis_contrast(str(p), str(out), compare_col="Group",
                                selected_variables=["Weight_g"],
                                parallel=False)
    row = pd.read_csv(out / "results.csv").iloc[0]
    a = df.loc[df["Group"] == "A", "Weight_g"]
    b = df.loc[df["Group"] == "B", "Weight_g"]
    ref = {"Independent t-test": stats.ttest_ind(a, b).pvalue,
           "Welch's t-test": stats.ttest_ind(a, b, equal_var=False).pvalue,
           "Mann-Whitney U": stats.mannwhitneyu(a, b).pvalue}
    assert row["test"] in ref
    assert float(row["p_value"]) == pytest.approx(ref[row["test"]],
                                                  rel=1e-6)


def _repeated(seed, group_shift=0.0, time_shift=0.0, n=10):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(2 * n):
        g = "A" if s < n else "B"
        u = rng.normal(0, 2)
        for k, t in enumerate(("pre", "post")):
            rows.append({"Subject": f"S{s}", "G": g, "T": t,
                         "value": 10 + u + group_shift * (g == "B")
                         + time_shift * k + rng.normal(0, 1)})
    return pd.DataFrame(rows)


@pytest.mark.slow
def test_mixed_model_false_positive_rate_is_nominal():
    """Under the null, each term is significant about 5 % of the time
    (300 simulated experiments of 10 + 10 subjects)."""
    hits = {"G": 0, "T": 0, "G x T": 0}
    n_sim = 300
    for seed in range(n_sim):
        res, _ph = rm.subject_model_rows(_repeated(seed), "v", ["G"], ["T"],
                                         "Subject")
        for r in res:
            hits[r["term"]] += r["p_value"] < 0.05
    for term, k in hits.items():
        assert 0.025 <= k / n_sim <= 0.085, (term, k / n_sim)


@pytest.mark.slow
def test_mixed_model_detects_a_known_effect():
    """A within-subject shift of 1 residual SD with 20 subjects (paired
    dz = 0.71, power about 0.92) is found at about that rate, and its
    estimate is unbiased."""
    found, est = 0, []
    for seed in range(100):
        res, ph = rm.subject_model_rows(_repeated(seed, time_shift=1.0),
                                        "v", ["G"], ["T"], "Subject")
        found += next(r for r in res if r["term"] == "T")["p_value"] < 0.05
        # post - pre, whichever order the pair was written in.
        est += [f["estimate"] if f["group_a"] == "post" else -f["estimate"]
                for f in ph if f["factor"] == "T" and f["at"] == ""]
    assert 85 <= found <= 98
    assert np.mean(est) == pytest.approx(1.0, abs=0.1)
