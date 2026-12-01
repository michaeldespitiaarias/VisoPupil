# VisoPupil test suite

The suite covers the engines, the statistical modules, the reports and,
without a visible window, the graphical interface.

```bash
pytest                         # complete suite, from the repository root
pytest -m "not slow"           # without the end-to-end runs
pytest tests/test_run.py -v      # one file
```

Markers (`pytest.ini`, `--strict-markers`): `slow` (end-to-end runs),
`requires_openpyxl`, `requires_statsmodels`.

## Conventions

- `conftest.py` adds the source folders to the import path and
  provides a random generator with seed 42.
- `VISOSUITE_SETTINGS_DIR` points to a temporary folder, so that no test
  reads or modifies the user's settings or recent analyses.
- `conftest.py` sets one BLAS thread per process before NumPy loads, as the mixed-model fits require.
- Tests build their inputs in `tmp_path`; `samples/output/` is
  read-only reference data used by the integration tests.
- Deprecation, user, runtime and future warnings are ignored globally;
  a test that asserts a warning enables it locally.
- The graphical tests are skipped when tkinter has no display.

## Files

| File | Content |
|---|---|
| `test_condition_families.py` | Condition families: treatment, light and trial factors, nested recordings, reference comparisons |
| `test_discrete_models.py` | Logistic and Poisson GEE, Firth regression under separation and the Cox model: outcome classification, recovery of known ratios, false-positive rate, hand-over from the linear engines |
| `test_gui_smoke.py` | Headless construction of every page of every workflow, project switching, analysis save and restore, grouping carried across workflows (skipped without a display) |
| `test_hypothesis_contrast.py` | Single-factor tests: test selection, paired and independent routes, post-hoc procedures, bootstrap intervals |
| `test_i18n.py` | Every interface string has a Spanish entry, and no page shows English text in Spanish |
| `test_intake.py` | Reading and contract checks of station folders |
| `test_metadata_io.py` | Reading and writing CSV, Excel and tab-separated metadata |
| `test_mixed_anova.py` | Complete-case mixed ANOVA: split-plot and multi-factor routes, between-subject error stratum, pairwise comparisons |
| `test_mixed_effects.py` | Nested designs: containment degrees of freedom, pairwise comparisons, discrete outcomes, convergence rule |
| `test_nway_anova.py` | Two- and three-factor between-subject ANOVA and Aligned Rank Transform |
| `test_packaging.py` | Every module loaded by name at run time is declared in the standalone build |
| `test_packaging_app.py` | Constants of the interface that must equal those of the engines |
| `test_plots_pupil.py` | Plots by treatment, trial plots and group curves |
| `test_preprocessing.py` | Missing values, outlier detection and handling, safety gates, transformations, family-wise transformation |
| `test_pupil_engines.py` | Cleaning, per-trial measures, outliers and group curves |
| `test_repeated_anova.py` | Repeated-measures and split-plot ANOVA tables, Mauchly's test, Greenhouse-Geisser epsilon and Games-Howell comparisons, against reference values |
| `test_repeated_mixed.py` | Default repeated-measures mixed model: equality with the mixed ANOVA on complete data, retention of incomplete subjects, rank-deficient designs, d and its interval, residual check |
| `test_result_tables.py` | Methods paragraph, descriptives (mean ± SD), sensitivity columns, results table and statistics workbook |
| `test_rm_anova_nway.py` | Complete-case repeated-measures ANOVA with two or more within-subject factors |
| `test_run.py` | Design routing, Benjamini-Hochberg families and the column layout of `stats_summary.csv` |
| `test_run_app.py` | Columns of `stats_summary.csv` derived from the application's measurement names |
| `test_samples.py` | Designed effects of the bundled example projects |
| `test_statistical_validation.py` | Simulated data with known truth: agreement with SciPy, nominal false-positive rate and power of the mixed model (partly `slow`) |
| `test_stats_report.py` | Statistical analysis report: self-containment, sections, results table, family coherence, per-stratum filtering |
| `test_synthetic_recovery.py` | Recovery of known values from synthetic recordings by the measurement engines |
