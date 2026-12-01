"""stats/discrete_models.py: logistic and Poisson GEE for binary and count
outcomes, Firth under separation, Cox for latencies with a trial maximum,
validated on simulated data with a known truth."""
import numpy as np
import pandas as pd
import pytest

import discrete_models as dm
import repeated_mixed as rm


def _sim(seed, kind, log_eff=0.0, n=10, trials=4):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(2 * n):
        g = "A" if s < n else "B"
        u = rng.normal(0, 0.5)
        for t in ("t1", "t2"):
            for _r in range(trials):
                eta = (-0.3 if kind == "binary" else 1.2) \
                    + log_eff * (g == "B") + u
                y = (rng.random() < 1 / (1 + np.exp(-eta))
                     if kind == "binary" else rng.poisson(np.exp(eta)))
                rows.append({"S": f"s{s}", "G": g, "T": t, "value": float(y)})
    return pd.DataFrame(rows)


def _ratio_b_over_a(ph):
    e = next(p for p in ph if p["factor"] == "G" and p["at"] == "")
    return e["effect_size"] if e["group_a"] == "B" else 1 / e["effect_size"]


def test_outcome_kinds():
    assert dm.outcome_kind([0, 1, 1, 0, 1]) == "binary"
    assert dm.outcome_kind([0, 3, 5, 2, 7]) == "count"
    assert dm.outcome_kind([0.2, 0.5, 1.3, 2.2]) == "continuous"
    assert dm.outcome_kind([2, 5, 2, 5]) == "continuous"   # two levels only


@pytest.mark.parametrize("kind", ["binary", "count"])
def test_a_known_ratio_is_recovered(kind):
    est = [np.log(_ratio_b_over_a(dm.discrete_rows(
        _sim(seed, kind, np.log(2)), "v", ["G"], ["T"], "S")[1]))
        for seed in range(60)]
    assert np.exp(np.mean(est)) == pytest.approx(2.0, rel=0.15)


@pytest.mark.slow
@pytest.mark.parametrize("kind", ["binary", "count"])
def test_false_positive_rate_is_nominal(kind):
    hits = 0
    for seed in range(150):
        res, _ph = dm.discrete_rows(_sim(seed, kind), "v", ["G"], ["T"], "S")
        hits += next(r for r in res if r["term"] == "G")["p_value"] < 0.05
    assert 0.01 <= hits / 150 <= 0.09


def test_separation_is_fitted_with_firth_and_stays_finite():
    d = _sim(1, "binary")
    d.loc[d["G"] == "B", "value"] = 1.0          # every B trial escapes
    res, ph = dm.discrete_rows(d, "escape", ["G"], ["T"], "S")
    g = next(r for r in res if r["term"] == "G")
    assert g["engine"] == "Firth logistic" and g["p_value"] < 0.05
    assert np.isfinite(_ratio_b_over_a(ph))


def test_the_mixed_model_hands_binary_outcomes_over():
    res, _ph = rm.subject_model_rows(_sim(2, "binary"), "escape", ["G"],
                                     ["T"], "S")
    assert res and all(r["module"] == "discrete_models" for r in res)
    assert all("logistic" in r["test"] for r in res)


def _cox(seed, hr=1.0, n=10, trials=4, tmax=60.0):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(2 * n):
        g = "A" if s < n else "B"
        u = rng.normal(0, 0.3)
        for t in ("t1", "t2"):
            for _r in range(trials):
                rate = np.exp(np.log(hr) * (g == "B") + u) / 30
                tt = rng.exponential(1 / rate)
                rows.append({"S": f"s{s}", "G": g, "T": t,
                             "time": min(tt, tmax), "event": int(tt < tmax)})
    return pd.DataFrame(rows)


def test_cox_recovers_a_known_hazard_ratio_with_censoring():
    est = []
    for seed in range(60):
        _res, ph = dm.cox_rows(_cox(seed, hr=2.0), "latency", "time",
                               "event", ["G", "T"], "S")
        e = next(p for p in ph if p["factor"] == "G")
        est.append(np.log(e["effect_size"]) * (1 if e["group_a"] == "B"
                                               else -1))
    assert np.exp(np.mean(est)) == pytest.approx(2.0, rel=0.15)


@pytest.mark.slow
def test_cox_false_positive_rate_is_nominal():
    hits = 0
    for seed in range(150):
        res, _ph = dm.cox_rows(_cox(seed), "latency", "time", "event",
                               ["G", "T"], "S")
        hits += next(r for r in res if r["term"] == "G")["p_value"] < 0.05
    assert 0.01 <= hits / 150 <= 0.10


def test_between_subject_engines_hand_discrete_outcomes_over(tmp_path):
    """A binary and a count column reach discrete_models from the
    single-factor and the factorial engines; the continuous column keeps
    its usual test."""
    from hypothesis_contrast import process_hypothesis_contrast
    from nway_anova import process_nway_anova
    rng = np.random.default_rng(7)
    n = 40
    df = pd.DataFrame({
        "Sample ID": [f"s{i}" for i in range(n)],
        "Group": ["A", "B"] * (n // 2),
        "Sex": ["F"] * (n // 2) + ["M"] * (n // 2),
        "Survived": rng.integers(0, 2, n).astype(float),
        "Cells_count": rng.poisson(6, n).astype(float),
        "Weight_g": rng.normal(20, 2, n)})
    p = tmp_path / "pre.csv"
    df.to_csv(p, index=False)
    variables = ["Survived", "Cells_count", "Weight_g"]
    one = tmp_path / "one"
    one.mkdir()
    process_hypothesis_contrast(str(p), str(one), compare_col="Group",
                                selected_variables=variables, parallel=False)
    res = pd.read_csv(one / "results.csv").set_index("variable")
    assert "logistic" in res.loc["Survived", "test"]
    assert "Poisson" in res.loc["Cells_count", "test"]
    assert "logistic" not in str(res.loc["Weight_g", "test"])
    two = tmp_path / "two"
    two.mkdir()
    process_nway_anova(str(p), str(two), compare_cols=["Group", "Sex"],
                       selected_variables=variables)
    res = pd.read_csv(two / "results.csv")
    assert set(res.loc[res["variable"] == "Survived", "term"]) == {
        "Group", "Sex", "Group x Sex"}
    ph = pd.read_csv(two / "posthoc.csv")
    assert (ph.loc[ph["variable"] == "Cells_count", "effect_name"]
            == "rate ratio").all()


def test_overdispersed_counts_are_refitted_as_negative_binomial(rng):
    from discrete_models import discrete_rows
    rows = []
    for i in range(30):
        g = "B" if i % 2 else "A"
        lam = rng.gamma(shape=0.8, scale=(6 if g == "B" else 3) / 0.8)
        rows.append({"subject": f"S{i}", "Group": g,
                     "value": int(rng.poisson(lam))})
    res, _ = discrete_rows(pd.DataFrame(rows), "visits", ["Group"], [],
                           "subject", kind="count")
    assert res and "negative binomial" in res[0]["test"]
    assert "overdispersed counts" in res[0]["model_detail"]


def test_few_clusters_are_flagged(rng):
    from discrete_models import discrete_rows
    rows = [{"subject": f"S{i}", "Group": "B" if i % 2 else "A",
             "value": int(rng.random() < (0.7 if i % 2 else 0.3))}
            for i in range(8) for _ in range(5)]
    for k, r in enumerate(rows):
        r["subject"] = f"S{k // 5}"
    res, _ = discrete_rows(pd.DataFrame(rows), "escape", ["Group"], [],
                           "subject", kind="binary")
    assert res and res[0]["caution"].startswith("8 clusters")


def test_non_proportional_hazards_are_flagged(rng):
    from discrete_models import cox_rows
    rows = []
    for i in range(60):
        g = "B" if i % 2 else "A"
        # B: early events or very late ones, crossing A's hazard.
        t = (rng.exponential(2) if rng.random() < 0.5 else
             rng.uniform(30, 40)) if g == "B" else rng.uniform(8, 14)
        rows.append({"animal": f"M{i % 20}", "Group": g, "time": min(t, 45),
                     "event": int(t < 45)})
    res, _ = cox_rows(pd.DataFrame(rows), "latency", "time", "event",
                      ["Group"], "animal")
    assert res[0]["ph_check"].startswith("hazards may not")
    assert res[0]["ph_test_p"] < 0.05


def test_a_cox_model_without_estimates_falls_back(rng):
    """Every latency ties at one frame or two: the Cox model has nothing
    to estimate, and each animal's mean latency is tested instead."""
    from discrete_models import cox_rows
    rows = [{"animal": f"M{i}", "Group": "B" if i % 2 else "A",
             "time": [0.033, 0.067][(i + j) % 2] + (0.5 if i % 2 else 0),
             "event": 1} for i in range(12) for j in range(3)]
    res, _ = cox_rows(pd.DataFrame(rows), "latency", "time", "event",
                      ["Group"], "animal")
    assert res
    assert res[0]["p_value"] == res[0]["p_value"]
