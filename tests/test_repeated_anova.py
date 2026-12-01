"""stats/repeated_anova.py: the repeated-measures and split-plot ANOVA
tables, Mauchly's test, the Greenhouse-Geisser epsilon and the
Games-Howell comparisons. The reference values were computed with
pingouin 0.5.5 on the same tables. Identical in every application."""
import numpy as np
import pandas as pd
import pytest
from scipy import stats

import repeated_anova as ra


def _table(seed=1):
    rng = np.random.default_rng(seed)
    rows = []
    for s in range(10):
        offset = rng.normal(0, 2)
        for a in range(3):
            for b in range(4):
                rows.append({
                    "s": f"S{s}", "A": f"a{a}", "B": f"b{b}",
                    "G": "g1" if s < 5 else "g2",
                    "y": round(float(offset + a * 0.5
                                     + rng.normal(0, 1 + 0.5 * b)
                                     + (0.8 if (s < 5 and b == 2) else 0)),
                               4)})
    return pd.DataFrame(rows)


class TestOneWay:
    def test_table_matches_the_reference(self):
        one = _table().groupby(["s", "B"], as_index=False)["y"].mean()
        aov = ra.rm_anova(one, dv="y", within="B", subject="s",
                          detailed=True, correction=True)
        row = aov.iloc[0]
        assert row["SS"] == pytest.approx(2.4965966048888886, rel=1e-9)
        assert row["DF"] == 3
        assert row["F"] == pytest.approx(0.5819412507546364, rel=1e-9)
        assert row["p-unc"] == pytest.approx(0.6319671200491118, rel=1e-9)
        assert row["p-GG-corr"] == pytest.approx(0.5562417254312768,
                                                 rel=1e-9)
        assert row["ng2"] == pytest.approx(0.031233791638273136, rel=1e-9)
        assert row["eps"] == pytest.approx(0.613344748108023, rel=1e-9)
        assert row["W-spher"] == pytest.approx(0.17185707070715056, rel=1e-9)
        assert row["p-spher"] == pytest.approx(0.019302341062744914,
                                               rel=1e-9)
        assert aov.iloc[1]["SS"] == pytest.approx(38.611061537333335,
                                                  rel=1e-9)

    def test_auto_correction_follows_mauchly(self):
        one = _table().groupby(["s", "B"], as_index=False)["y"].mean()
        aov = ra.rm_anova(one, dv="y", within="B", subject="s",
                          correction="auto")
        # Mauchly rejects sphericity (p = 0.019), so the correction applies.
        assert "p-GG-corr" in aov.columns

    def test_two_levels_need_no_correction(self):
        one = _table().groupby(["s", "A"], as_index=False)["y"].mean()
        one = one[one["A"].isin(["a0", "a1"])]
        assert ra.epsilon(one, dv="y", within="A", subject="s") == 1.0
        sp = ra.sphericity(one, dv="y", within="A", subject="s")
        assert sp.spher and sp.pval == 1.0

    def test_incomplete_subjects_are_left_out(self):
        one = _table().groupby(["s", "B"], as_index=False)["y"].mean()
        full = ra.rm_anova(one, dv="y", within="B", subject="s",
                           detailed=True)
        gap = one.drop(one.index[0])
        part = ra.rm_anova(gap, dv="y", within="B", subject="s",
                           detailed=True)
        assert part.iloc[1]["DF"] == full.iloc[1]["DF"] - 3


class TestTwoWay:
    REF = {"A": (14.02917512016667, 2, 18, 3.4186950665819147,
                 0.05514408241179509, 0.02924197638124721,
                 0.6079661134362021),
           "B": (7.489789814666665, 3, 27, 0.5819412507546365,
                 0.6319671200491118, 0.015827217748809966,
                 0.613344748108023),
           "A * B": (25.617124897833328, 6, 54, 1.1733541014155067,
                     0.33425243359390083, 0.052136262119509946, None)}

    def test_table_matches_the_reference(self):
        aov = ra.rm_anova(_table(), dv="y", within=["A", "B"],
                          subject="s", detailed=True).set_index("Source")
        for source, (ss, d1, d2, f, p, ng2, eps) in self.REF.items():
            row = aov.loc[source]
            assert row["SS"] == pytest.approx(ss, rel=1e-9)
            assert (row["ddof1"], row["ddof2"]) == (d1, d2)
            assert row["F"] == pytest.approx(f, rel=1e-9)
            assert row["p-unc"] == pytest.approx(p, rel=1e-9)
            assert row["ng2"] == pytest.approx(ng2, rel=1e-9)
            if eps is not None:
                assert row["eps"] == pytest.approx(eps, rel=1e-9)

    def test_main_effect_corrections_match_the_reference(self):
        aov = ra.rm_anova(_table(), dv="y", within=["A", "B"],
                          subject="s", effsize="np2").set_index("Source")
        assert aov.loc["A", "p-GG-corr"] == pytest.approx(0.0863525989270917,
                                                          rel=1e-9)
        assert aov.loc["B", "p-GG-corr"] == pytest.approx(0.5562417254312768,
                                                          rel=1e-9)
        # Partial eta squared = SS / (SS + its error).
        row = aov.loc["A"]
        assert row["np2"] == pytest.approx(
            row["F"] * row["ddof1"] / (row["F"] * row["ddof1"]
                                       + row["ddof2"]), rel=1e-9)

    def test_interaction_epsilon_is_that_of_its_contrasts(self):
        """Greenhouse-Geisser epsilon of the interaction from the
        eigenvalues of the covariance of its orthonormal contrasts."""
        d = _table()
        wide = d.pivot_table(index="s", columns=["A", "B"], values="y")
        c = np.kron(ra._helmert(3), ra._helmert(4))
        lam = np.linalg.eigvalsh(np.cov(wide.to_numpy() @ c, rowvar=False))
        expected = lam.sum() ** 2 / (len(lam) * np.sum(lam ** 2))
        aov = ra.rm_anova(d, dv="y", within=["A", "B"],
                          subject="s").set_index("Source")
        assert aov.loc["A * B", "eps"] == pytest.approx(expected, rel=1e-9)

    def test_three_factors(self):
        rng = np.random.default_rng(4)
        rows = [{"s": s, "A": a, "B": b, "C": c,
                 "y": s * 0.3 + (a == "a1") * 2 + rng.normal()}
                for s in range(8) for a in ("a0", "a1")
                for b in ("b0", "b1", "b2") for c in ("c0", "c1")]
        aov = ra.rm_anova(pd.DataFrame(rows), dv="y", within=["A", "B", "C"],
                          subject="s").set_index("Source")
        assert list(aov.index) == ["A", "B", "C", "A * B", "A * C",
                                   "B * C", "A * B * C"]
        assert aov.loc["A", "p-unc"] < 0.001
        assert aov.loc["A * B * C", "ddof1"] == 2
        assert aov.loc["A * B * C", "ddof2"] == 14


class TestMixed:
    REF = {"G": (0.0008058054444444384, 1, 8, 0.00016604237852992776,
                 0.9900345016733593, 2.0754866542815115e-05),
           "B": (2.4965966048888886, 3, 24, 0.5508721508306357,
                 0.6524384297071626, 0.06442291980439957),
           "Interaction": (2.3544222989999923, 3, 24, 0.5195014978687189,
                           0.6728978322821134, 0.06097792200619719)}

    def test_table_matches_the_reference(self):
        d = _table().groupby(["s", "G", "B"], as_index=False)["y"].mean()
        aov = ra.mixed_anova(d, dv="y", within="B", subject="s",
                             between="G", correction=False
                             ).set_index("Source")
        for source, (ss, d1, d2, f, p, np2) in self.REF.items():
            row = aov.loc[source]
            assert row["SS"] == pytest.approx(ss, rel=1e-6)
            assert (row["DF1"], row["DF2"]) == (d1, d2)
            assert row["F"] == pytest.approx(f, rel=1e-6)
            assert row["p-unc"] == pytest.approx(p, rel=1e-6)
            assert row["np2"] == pytest.approx(np2, rel=1e-6)

    def test_epsilon_uses_the_pooled_within_group_covariance(self):
        """The pooled within-group covariance is that of the data with
        each group's means removed; epsilon does not depend on scale."""
        d = _table().groupby(["s", "G", "B"], as_index=False)["y"].mean()
        aov = ra.mixed_anova(d, dv="y", within="B", subject="s",
                             between="G", correction=True
                             ).set_index("Source")
        centred = d.copy()
        centred["y"] -= centred.groupby(["G", "B"])["y"].transform("mean")
        wide = centred.pivot_table(index="s", columns="B", values="y")
        assert aov.loc["B", "eps"] == pytest.approx(ra.epsilon(wide),
                                                    rel=1e-9)
        eps = aov.loc["B", "eps"]
        expected = stats.f(3 * eps, 24 * eps).sf(aov.loc["Interaction", "F"])
        assert aov.loc["Interaction", "p-GG-corr"] == pytest.approx(
            expected, rel=1e-9)


class TestGamesHowell:
    REF = [("x", "y", -0.6600208656772851, 11.986279612135663,
            0.7903735913686672, -0.2729054843140505),
           ("x", "z", -5.331813112738006, 11.856582141318507,
            0.0005044321026131948, -2.5162159638858808),
           ("y", "z", -1.9053159318231354, 10.369930223556327,
            0.1857417631864987, -0.7530235162397492)]

    def test_matches_the_reference(self):
        rng = np.random.default_rng(7)
        d = pd.DataFrame({"y": np.round(np.r_[rng.normal(0, 1, 8),
                                              rng.normal(1, 3, 10),
                                              rng.normal(2, 0.5, 7)], 4),
                          "g": ["x"] * 8 + ["y"] * 10 + ["z"] * 7})
        gh = ra.pairwise_gameshowell(d, dv="y", between="g")
        for (a, b, t, dfree, p, g), (_i, row) in zip(self.REF, gh.iterrows()):
            assert (row["A"], row["B"]) == (a, b)
            assert row["T"] == pytest.approx(t, rel=1e-9)
            assert row["df"] == pytest.approx(dfree, rel=1e-9)
            assert row["pval"] == pytest.approx(p, rel=1e-6)
            assert row["hedges"] == pytest.approx(g, rel=1e-9)
