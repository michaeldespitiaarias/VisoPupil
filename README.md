<p align="center">
  <img src="assets/VisoPupil_logo.png" alt="VisoPupil" width="800">
</p>

# VisoPupil

VisoPupil is a desktop application for the analysis of the pupillary
light reflex. It reads the folders written by VisoPupil Station: the
per-frame pupil segmentation produced by
[MEYE](https://github.com/fabiocarrara/meye) for each infrared
recording, the measured stimulus times, the protocol and the
exclusions set by the experimenter. It cleans each trace, measures
every light response, summarises the responses per animal and group,
tests them under the experimental design of the study and represents
them in PDF figures and self-contained HTML reports. VisoPupil does not
process video and does not run MEYE; publications based on VisoPupil
also cite MEYE (see [`NOTICE`](NOTICE)).

| Workflow | Steps | Result |
|---|---|---|
| **Pupil Analysis** | Data, Protocol, Detection, Compare | Per-trial and per-animal tables (`pupil_metrics_report.csv`), group curves and heatmaps, the Pupil analysis report |
| **Statistical Analysis** | Metadata, Design, Factors, Preprocessing, Report | `stats_summary.csv`, `posthoc.csv`, `Statistics.xlsx`, the Statistical analysis report |
| **Plots** | Data, Figures | Lineplots, barplots, heatmaps, dumbbell plots and group curves |

## Tutorial

<a href="https://youtu.be/1JfqBVrTgus"><img src="https://img.youtube.com/vi/1JfqBVrTgus/maxresdefault.jpg" alt="VisoPupil tutorial" width="640"></a>

The video runs the bundled example project through every workflow of the
application; the chapters in its description mark each step.

## Installation

### Standalone application

Self-contained builds are published on the repository's
[Releases](../../releases) page:

| Platform | Archive |
|---|---|
| macOS, Apple silicon (macOS 12.3 or later) | `VisoPupil-macOS-Apple-Silicon.zip` |
| macOS, Intel processor (macOS 11 or later) | `VisoPupil-macOS-Intel.zip` |
| Windows 10 or 11, 64-bit | `VisoPupil-Windows.zip` |

Each archive contains Python, every required package and the example
projects; no installation and no network connection are required, and
the unpacked application runs from any location, removable media
included. The application is `VisoPupil.app` on macOS and `VisoPupil.exe`,
inside the unpacked `VisoPupil` folder, on Windows; the Windows executable
depends on the files beside it and remains in that folder.

The builds are not signed. On first launch macOS requests confirmation
through the context menu (**Open** → **Open**) or, when only *Move to
Trash* is offered, through **System Settings → Privacy & Security →
Open Anyway**; Windows SmartScreen requests **More info → Run anyway**.
Each session is logged to `~/Library/Logs/VisoPupil/VisoPupil.log` (macOS) or
`%LOCALAPPDATA%\VisoPupil\Logs\VisoPupil.log` (Windows).

### From source

Python 3.10 to 3.13 with tkinter is required.
[`install/INSTALL.md`](install/INSTALL.md) describes the procedure step
by step; in summary:

```bash
git clone https://github.com/michaeldespitiaarias/VisoPupil.git
cd VisoPupil
bash install/install.sh      # macOS and Linux; install\install.bat on Windows
```

The installer creates a virtual environment in `.venv/` with the tested
package versions. `app/Launch VisoPupil.command` (macOS, Linux) and
`app\Launch VisoPupil.bat` (Windows) start the application from that
environment when it exists. In an existing environment,
`pip install -r docs/requirements.txt` installs the dependencies and
`python "app/VisoPupil GUI.py"` starts the application.

### Building the standalone application

`bash packaging/build_macos.sh arm64` (or `x86_64`, under Rosetta on
Apple silicon) and `packaging\build_windows.bat` build the application
with a private Python 3.12 and the pinned package set in
`packaging/requirements-lock.txt`, run the packaged application's
`--selftest` (one bundled example through every workflow) and write the
archive to `dist/macOS/` or `dist/Windows/` only when the self-test
passes. The archives are attached to the GitHub release by hand.
Signing and notarisation are
described in [`packaging/SIGNING.md`](packaging/SIGNING.md).

## Example projects

**No data at hand? Try an example project** on Home copies a bundled
project to `~/Documents/VisoPupil examples/` and fills in the Data
folder, Output folder and Project name. Three projects, each structured
as a VisoPupil Station folder, are included: *Demo Light Colours*,
*Demo Drug Combination* and *Demo Pilot* (a pilot protocol with one
excluded recording and one excluded trial). Each project ships with its
complete output; [`samples/README.md`](samples/README.md) describes the
designed effect of each one.

## Interface

A sidebar lists Home, the workflows and the steps of the open workflow;
a completed step can be reopened from it. Each step ends with **Back**
and **Next**, and a step that cannot yet proceed states the reason
beside them. Every step has a help button (**?**) describing its
options. The interface is available in English and Spanish, with a
light, a dark or a system-matched appearance, both selected under
**Settings**; a change redraws the window on the same page with every
choice retained.

**Saved analyses and provenance.** Each run writes its settings to
`{Output folder}/{Project}/VisoPupil analysis.visopupil.json`, listed under
*Recent analyses* on the start screen and on Home. **Open analysis**
restores every choice (folders, protocol windows, detection settings, metadata table, colours, design, factors, preprocessing, report sections, plot groups); **Save analysis** writes the
current choices to any location. The file also records the provenance
of the run: application version, Python and operating system, the
versions of the analysis packages, and the number, total size and a
SHA-256 fingerprint of the files of the data folder; the workbook adds
a SHA-256 of the analysed table.

**Grouping.** The Compare step of Pupil Analysis combines up to three metadata columns into one grouping (groups named by their values joined with " · ") and, optionally, splits the figures by a further column: the group curves and their heatmaps are drawn once per level under `figures/{level}/`, with one palette shared across levels or one per level. Statistical Analysis starts its factors and *Split by* from this grouping (*Treatment* enables Condition comparison), and Plots starts from the factors of Statistical Analysis (or, without them, from the same grouping and colours). Later changes in each workflow are retained.

**Measurements without a result.** Every measurement selected for
Statistical Analysis that produces no result is listed with the reason
in `not_analysed.csv` and in the *Not analysed* section of the report.
A measurement whose values are all equal is listed with that value
(for example, no freezing bout in any recording): with no variation
there is no difference between groups to test, and the value itself is
the result. A measurement with too few values per group is listed with
the counts. When a model cannot be fitted, the measurement is tested
with the complete-case test of its design instead (see *Repeated
measures*).

## Input data

The Data folder is one VisoPupil Station folder or a folder containing
several; folders recorded under the same protocol are combined.

```
{station folder}/
├── raw/{video}_raw.csv            MEYE output selected for each video
├── protocol.json                  protocol and exclusions
├── videos_manifest.csv            frame rate, frame count, batch, version
├── stimulus_timing.csv            onset and offset of every trial, with source
├── stimulus_timing_checks.csv     light pulses not explained by the protocol
├── enhancement/                   enhancement choice and MEYE provenance
├── run_settings.json              station settings
└── metadata.csv                   Mouse ID and covariates
```

- **Recording names**: `{MouseID}[_{treatment}]_photomotor_{light}`.
  The text between the identifier and `photomotor` is the treatment,
  which may be absent. Typographical variants of `photomotor` and of
  the light are matched to the nearest valid word; the recording keeps
  its original name.
- **Frame rate, batch and version** are taken from the manifest only;
  time is frame / frame rate.
- **Stimulus timing**: onsets and offsets are taken from
  `stimulus_timing.csv` whatever their source (`detected`, `paired`,
  `derived`, `nominal`); edges marked `video` (located in the video from
  the corneal reflection of the LED) count as detected.
- **Protocol**: every protocol-dependent value (trial windows,
  alignment, figure axes) is read from `protocol.json`. A folder
  without it is read with the built-in protocol, and the Data step
  states so.
- **Contract checks**: every raw file requires a manifest row with a
  matching frame count and a stimulus time for every trial; combined
  folders share one protocol; every exclusion names an existing
  recording and trial; the coverage-filter version of the station
  matches that of VisoPupil. Each check either stops the analysis or
  names what it leaves out.
- **Metadata**: `metadata.csv` of the station folder (or of the Data
  folder) is read on the Data step. An animal with recordings and
  without a metadata row is analysed without a group, and the Data step
  names it.

## Output

```
{Output folder}/{Project}/
├── (1) Pupil analysis/
│   ├── (1) preprocessing/     {video}_preprocessed.csv.gz, pupil_qc.csv,
│   │                          contract_check.csv, stimulus_timing.csv and
│   │                          copies of the station's exclusions,
│   │                          enhancement choice, MEYE provenance,
│   │                          timing checks and settings
│   └── (2) response/          per_trial.csv, per_trial_all.csv,
│                              outliers.csv, recording_metrics.csv,
│                              pupil_metrics_report.csv,
│                              summary_flags.csv, timeseries_*.csv,
│                              curves_per_animal.csv.gz,
│                              group_curves.csv, figures/
├── (2) Statistical analysis/  stats_summary.csv, posthoc.csv,
│                              not_analysed.csv, Statistics.xlsx
├── (3) Results visualization/
├── (4) VisoPupil reports/     Pupil analysis report.html,
│                              Statistical analysis report.html
└── VisoPupil analysis.visopupil.json
```

## Pupil Analysis

1. **Cleaning**, in the 128 × 128 space of MEYE: frames below the eye
   or pupil score thresholds or above the blink threshold, sizes
   implausible for a pupil (relative to the minute before the first
   onset), abrupt changes of size or centre and isolated spikes (Hampel
   filter) are removed, interpolated and flagged. These are the
   coverage filters of VisoPupil Station (`coverage-2026-10-02`); they
   are locked unless unlocked on the Detection step. The two ellipse
   axes are sorted before filtering, so that the major axis is always
   the larger one (`axes_swapped_pct` in `pupil_qc.csv`). Coverage is
   the share of frames with a genuine detection. The removal of areas
   far above the dark phase is available and disabled by default, since
   a sustained dilation after a light is a genuine response.
2. **Kinetic signal**: a 1 s Savitzky-Golay filter of the ellipse area
   or, with *Reflex measured on → Pupil diameter* (Detection step), of
   the major axis; every response measure reads it.
3. **Per trial** (pre = 60 s before the light, stim, post = 60 s after
   it, at the measured times): the measures of the table below and a
   response flag. A trial is excluded when the protocol excludes it or
   when its pre or stimulus window falls below the minimum coverage,
   counted over the full length of the window.
4. **Exclusions**: an excluded recording is not analysed and is listed
   with its reason; an excluded trial keeps its row, marked, and is
   masked in the curves.
5. **Outliers**: Tukey's fences within each light × treatment × trial
   cell of at least five values; an outlier is removed, never replaced,
   and listed in `outliers.csv`. When more than 15 % of a cell is
   flagged (or more than two values in a cell of 20 or fewer), no value
   of that cell is removed and the flagged values are listed as kept.
6. **Per animal**: `pupil_metrics_report.csv`, one row per animal, with
   `{condition}_{metric}` (mean of the valid trials) and
   `{condition}_trial{k}_{metric}` (each trial) columns.
7. **Group curves**: response (pupil area), diameter (major axis, with
   the same smoothing, baseline and masking), velocity, hippus and
   detection score in aligned time, as the animal-adjusted mean ± SD;
   and response, diameter, velocity and hippus heatmaps (one row per
   treatment or group, time across). Response and diameter are drawn on
   a logarithmic scale centred on 100 % of baseline and velocity on a
   linear scale centred on 0, both from black (constriction) through
   white (no change) to red (`#B2182B`, dilation); hippus runs from
   white to the same red. Rows are labelled by name, and cells without
   data are hatched. Each light is marked by a triangle in its colour
   at its onset. With one *Compare by* group or none, colour encodes the
   treatment; with two or more, colour encodes the group and line style
   the treatment. Group colours follow the Okabe-Ito palette in the
   order that maximises their separation under deutan, protan and tritan
   colour-vision deficiency.

Every value axis uses equally spaced ticks on a round step (1, 2, 2.5
or 5 × 10^k) including 0; data on one side of 0 receive three ticks from
0, and data on both sides extend below 0 only as far as required (at
most four ticks). Baseline (100 %) is drawn as a dotted reference line.
Condition names omit the light when every condition shares it and show
a combined treatment as "A + B".

**Treatment.** The treatment is read from the recording names and
varies within an animal. When the recordings name two or more
treatments and the metadata has no Treatment column, *Compare by*
offers **Treatment** in Pupil Analysis and Plots: the curves and the
report take one colour per treatment, and Plots reads the per-animal
table as one row per animal and treatment (one bar per treatment and
measure; trials across with one line per treatment,
`{metric}__trials.pdf`). Treatment is compared alone; a metadata column
can still split the figures.

## Metrics

Each trial is divided into three windows in the real time of the
recording: **pre** (60 s before the light), **stim** (the light) and
**post** (60 s after it), with lengths set on the Protocol step. A
trial whose pre or stimulus window has less than 80 % detected frames
is excluded, and the post-window measures are empty when the post
window fails. The response measures read the kinetic signal. When the
reflex is measured on the diameter, the response threshold is converted
to its diameter equivalent, 1 − √(1 − threshold).

| Column | Measure | Definition | Unit |
|---|---|---|---|
| `constriction_ratio` | Constriction depth | (baseline − peak) / baseline; baseline = median of pre, peak = 5th percentile of stim | 0–1 |
| `t50_s`, `t90_s` | Constriction time | Time from light onset to the first value below baseline − 0.5 × amplitude (− 0.9 ×), amplitude = baseline − peak | s |
| `constriction_velocity` | Constriction rate | 0.8 × amplitude / baseline × 100 / (t90 − t10) | % baseline/s |
| `AUC_stim` | Constriction over the light | ∫(baseline − signal) dt over stim / (baseline × light duration) | fraction of baseline |
| `recovery_pct` | Pupil after the light | Mean of post / baseline × 100 | % baseline |
| `recovery_ratio` | Recovered share of the constriction | (mean of post − peak) / amplitude, when the constriction ratio is at least 0.10 | 0–1 (may exceed 1) |
| `recovery_slope` | Redilation rate | Slope of a straight line over post | % baseline/s |
| `PIPR_early`, `PIPR_sustained` | Post-illumination pupil response | Mean of the first 10 s / the last 15 s of post | % baseline |
| `prelight_change_pct` | Stability at light onset | Mean of the last 10 s of pre / baseline × 100 (100 = stable) | % baseline |
| `stimulus_mean_pct` | Pupil over the stimulus | Mean from light onset to the end of post / baseline × 100 | % baseline |
| `response_flag` | Response type | `ok`; `below_threshold` (constriction ratio below 0.10; t50, t90 and velocity empty); `negative` (pupil larger during the light than before) | label |
| `segmentation_flag` | Implausible response | `abrupt_drop` (major axis falling by more than 30 % between consecutive detected frames from 1 s before to 3 s after onset), `fast_t50` (t50 below 0.2 s); flagged trials are kept and listed in the report's alerts | label |
| `dark_slope_pct_per_min` | Trend during dark adaptation | Slope of a straight line through the detected frames from 0 to the first onset, as % of the end-of-adaptation baseline (median of the minute before the first onset) per minute | %/min |
| `dark_change_pct` | Change during dark adaptation | The same slope × the duration of dark adaptation | % |
| `hippus_amplitude_pct` | Spontaneous oscillation in darkness | Mean of the hippus signal (10 s rolling SD of the major axis, band-passed 0.05–1 Hz) over the minute before the first onset, as % of the mean major axis | % diameter |

Per-trial measures are averaged over the valid trials per animal and
condition. Outliers are removed per measure within each light ×
treatment × trial cell, as described above.

**Group curves** (per second of aligned time, `curves_per_animal.csv.gz`):

| Column | Content | Unit |
|---|---|---|
| `response` | Pupil area smoothed over 15 s within each protocol segment, as % of the baseline area (median of the minute before the first onset) | % baseline |
| `diameter` | Major axis with the same smoothing, as % of its own baseline | % baseline |
| `velocity` | Rate of change of `response` | % baseline/s |
| `hippus` | Hippus signal as % of the baseline major axis | % diameter |
| `eye_score`, `pupil_score` | MEYE detection scores | % |

`pupil_qc.csv` also reports, per recording, `versions_agree_pct`: the
share of frames detected in both segmentations of the station (original
and CLAHE-enhanced, when both are present under
`enhancement/<version>/raw/`) whose major axes agree within 5 %; below
50 % the report warns that the pupil may not be reliably measurable.
One-minute blocks with less than 80 % detected frames, and excluded
trials, are left empty in the curves.

## Statistical analysis

The Statistical Analysis workflow reads `pupil_metrics_report.csv`
joined with the metadata. Every measure is tested.

**Condition comparison.** Each measure is tested across the treatments
and lights recorded for each animal as within-subject factors, alone or
together with the *Compare by* factors. *Compare the trials too* adds
the trial as a further within-subject factor; each recording (an
animal's treatment and light) then receives its own random intercept
nested in the animal, treatment and light are tested between
recordings and the trial within them, and d is standardised by the
recording and residual variances together. *Compare treatments* sets
the comparisons to every pair or to each treatment against a reference
treatment, Holm-adjusted together across lights and trials.
*Treatment* is also offered under *Compare by* (Between and Within
designs) as an alias that enables Condition comparison; it is never
used as a between-subject column.

### Designs

The Design step sets the experimental design, which determines the
factor selectors of the Factors step and the model applied:

| Design | Structure | Model |
|---|---|---|
| **Between subjects** | Each animal belongs to one level of each factor | One factor: Student's or Welch's t test, Mann-Whitney U, one-way or Welch's ANOVA, or Kruskal-Wallis, selected from group size, normality (Shapiro-Wilk) and homogeneity of variance (Levene). Two or three factors: N-way ANOVA (Type II sums of squares), or the Aligned Rank Transform when cells depart from normality |
| **Within subjects** | Every animal is measured at every level | Linear mixed model with a random intercept per animal (default). Complete-case alternative: paired t test, Wilcoxon signed-rank, repeated-measures ANOVA with Greenhouse-Geisser correction or Friedman (one factor); N-way repeated-measures ANOVA (two or three factors) |
| **Mixed** | Between- and within-subject factors, up to two of each | Linear mixed model with a random intercept per animal (default). Complete-case alternative: mixed ANOVA (split-plot ANOVA with Greenhouse-Geisser correction for one factor of each kind; otherwise ordinary least squares with the animal as a fixed factor and Type II sums of squares, terms of between-subject factors only being tested on animal means against the between-subject residual) |
| **Nested** | Animals grouped in a higher-level unit (litter, cage, cohort) | Linear mixed model with a random intercept for that unit (and for each animal within it when the animal is measured repeatedly); F tests with denominator degrees of freedom by containment, factors constant within the unit being tested between units |

### Repeated measures

The default model for Within and Mixed designs and for Condition comparison is a
linear mixed model with every interaction of the factors and a random
intercept per animal, fitted by restricted maximum likelihood
(statsmodels MixedLM, sum-to-zero coding). A animal with missing
values contributes every value present. Each factor and interaction is
tested with F = Wald χ² / df1, with denominator degrees of freedom by
the containment rule: terms of between-subject factors only against
animals − 1 − between-subject parameters, terms involving a
within-subject factor against observations − animals −
within-subject parameters. With complete data these equal the F, the
degrees of freedom and the p-value of the repeated-measures ANOVA. The
effect size is partial η² = F·df1 / (F·df1 + df2). When empty cells
make the full design rank-deficient, the highest-order interactions are
removed one order at a time and the retained order is recorded in
`model_detail`. A fit is accepted only with finite standard errors of
the fixed effects and a non-degenerate residual variance, and only when
the optimiser converges: lbfgs, bfgs, Powell and Nelder-Mead are tried
in turn. When the variance between
animals is estimated at zero, the boundary of its range, optimisers
commonly stop there without declaring convergence; such a solution is
used when two optimisers agree on every fixed effect, and `model_detail`
states it. A measurement whose model still cannot be fitted is tested
with the complete-case test of its design (mixed or repeated-measures
ANOVA, paired or independent-groups test) on each animal's mean per
cell, and its `caution` names the fallback and the reason; only a
measurement without variation or with fewer than three animals
remains without a test, listed in `not_analysed.csv` with the reason.
The nested models (Nested design)
are the same model with the higher-level unit in the place of the
animal and, for repeated values, the animal nested in it.

Pairwise comparisons are t tests of estimated marginal means, overall
and within each level of every other factor, Holm-adjusted within each
family. Each comparison reports d, the difference divided by the
standard deviation of a single value: the residual SD for a
within-subject factor, and the total SD (animal plus residual
variance) for a between-subject factor (column `sd` of `posthoc.csv`).
Its confidence interval (`ci_low`, `ci_high`) is Bonferroni-adjusted
for the comparisons of its family. Each fit also reports a Shapiro-Wilk
test of its conditional residuals (`residual_normality_p`); when the
residuals depart from normality, `residual_check` recommends a log or
Box-Cox transformation on the Preprocessing step.

The complete-case tests listed under *Designs* remain available under
*Repeated measures* on the Design step; they exclude every animal
lacking a value at any level.

### Binary and count outcomes

A measurement whose values are only 0 and 1 is analysed with a
logistic model, and one whose values are non-negative integers with at
least three distinct values with a Poisson model, both as generalised
estimating equations with the animal as the cluster (exchangeable
working correlation when an animal contributes several values,
independence otherwise) and the bias-reduced covariance of Mancl and
DeRouen. Each factor is tested with a Wald F statistic whose
denominator degrees of freedom are the number of clusters minus one.
Under complete separation (a group in which every value is 0, or every
value is 1) a Firth-penalised logistic regression with a
cluster-robust covariance is fitted instead. Counts whose Pearson
dispersion exceeds 1.5 are refitted as a negative binomial, with the
dispersion parameter estimated by the method of moments. With fewer
than ten clusters the robust covariance can understate the uncertainty;
such results carry a caution (`caution`). Effects are odds ratios or
rate ratios; pairwise comparisons of marginal means are Holm-adjusted,
with Bonferroni-adjusted confidence intervals, and are drawn on a
logarithmic axis centred on 1. When the model cannot be fitted, each
animal's mean per cell is tested with the complete-case test of the
design.

### Single-factor tests and post-hoc comparisons

For a single factor with more than two levels, the post-hoc procedure
is selected in the following order:

| Procedure | Condition | Comparisons |
|---|---|---|
| **Dunnett** | Between-subject design with one factor, and post-hoc comparisons set to *Against reference group* | Every level against the reference level |
| **Tukey HSD** | Omnibus test: one-way ANOVA (equal variances) | All pairs |
| **Games-Howell** | Omnibus test: Welch's ANOVA (unequal variances) | All pairs |
| **Holm-Bonferroni** | Every other case (Kruskal-Wallis, paired designs) | All pairs, by Mann-Whitney U, Wilcoxon signed-rank or paired t test |

Post-hoc comparisons are reported whatever the outcome of the omnibus
test, since each procedure controls its own family-wise error rate;
each comparison carries its own adjusted p-value and significance flag.

### Effect sizes and confidence intervals

| Effect | Confidence interval | Reported for |
|---|---|---|
| Mean difference | Analytical | Tukey HSD, Dunnett, Welch's and paired t tests |
| Cohen's d | Percentile bootstrap | Games-Howell comparisons |
| Cohen's d, η², ε², r | Percentile bootstrap, 2000 resamples, seed 42 | Omnibus tests and parametric pairs |
| Partial η² | — | F tests of the linear models |
| d (mixed models) | Analytical, Bonferroni-adjusted | Pairwise comparisons of the mixed models |
| Odds, rate and hazard ratios | Wald, Bonferroni-adjusted | Binary, count and time-to-event outcomes |

A bootstrap interval is reported only when every group contains at
least two observations for a parametric effect size, or five for a
rank-based one; otherwise it is left empty.

### Preprocessing

The Preprocessing step handles missing values, outliers and
transformations before testing, within each cell of the analysis
factors.

- **Missing values**: *Leave missing* (default; every test uses the
  values present), *Group median / mode*, *Mean*, *Interpolate*
  (within an ordered series) or *Drop rows*. A column whose missing share exceeds
  *Skip / drop when missing exceeds* (default 30 %) keeps its gaps (or
  is dropped, under *Drop rows*).
- **Outliers**: detected with Tukey's fences (*IQR × 1.5*, default, or
  *IQR × 3.0*), *Z-score* (threshold 3.0) or *Modified Z* (MAD, 3.5);
  handled by *Remove the value* (default; the value is left empty and
  never imputed), *Replace with group median*, *Interpolate*, *Drop
  row* or *Keep and flag*. Removal and replacement are withheld in a
  group where more than 15 % of the values are flagged, or where more
  than two values would be removed in a group of 20 or fewer; the
  flagged values are then marked in a `{column}_outlier` column of
  `preprocessed.csv`, which is never tested or plotted.
- **Transformations**: *None* (default), *log(x + 1)*, *Square-root*,
  *Box-Cox*, *Yeo-Johnson*, *Z-score standardize* or *Min-max
  normalize*. Shape transformations are applied before outlier
  handling and scale transformations after it. The levels of a
  repeated-measures family are transformed as one unit (one Box-Cox or
  Yeo-Johnson parameter, pooled mean and SD), so that the difference
  between levels is preserved.

The settings are recorded once in the report's *Configuration*
section; `stats_summary.csv` records, per measurement, the number of
values imputed (`n_missing_filled`) and flagged (`n_outliers_flagged`).

### Multiple testing, sensitivity and outputs

P-values are adjusted with the Benjamini-Hochberg false discovery rate
across measurements within each combination of stratum and term
(`p_value_fdr_bh`). Measures declared primary on the Design step (the
measures that answer the hypothesis, optional) are corrected separately
from the exploratory ones, carry `role` = `primary` in
`stats_summary.csv` and are listed first in the report and workbook. `stats_summary.csv` contains one row per
measurement, stratum and term, with the test, statistic, degrees of
freedom, p- and q-values, assumption checks, effect size and interval,
and sample sizes; `posthoc.csv` contains every pairwise comparison.

The summary table of the report and the workbook carry a *Notes* column
gathering, for each test, residuals that depart from normality, hazards
that may not be proportional and the caution on few clusters.

For each test, `effect_f` expresses the observed effect as Cohen's f
(η² through √(η² / (1 − η²)), d as d / 2, an odds ratio through
d = |ln OR| · √3 / π), and `detectable_f_80` gives the smallest f
detectable with 80 % power at α = 0.05 with the test's own degrees of
freedom (noncentral F distribution). A non-significant result with a
large detectable effect indicates that a moderate effect could not have
been detected. The report's *Sensitivity* section plots both
quantities.

The HTML report opens with a summary table (measurement, term, test,
statistic, p, q, effect with its interval, and mean ± SD (n) per
group) and a methods paragraph describing the models applied, followed
by the *Not analysed*, effect, significance, *Sensitivity*, *Family
coherence* (for each measurement recorded across a series of levels, the
log₂ fold change between two groups at every level, so that a change of
direction along the series is visible) and *Pairwise effects* (forest
plot of every comparison) sections. One report is written per *Split
by* level, or a single report without it; its figures describe the
first Compare-by factor, and the results table and the effect matrix
list every term, interactions included. Each run
also writes `Statistics.xlsx` beside `stats_summary.csv`, with the
sheets *Results*, *Descriptives* (mean ± SD and n per group),
*Pairwise*, *Not analysed* and *Methods* (methods paragraph, every
setting and the provenance of the run). Dispersion is reported as the
standard deviation throughout.

## Plots

- **Lineplots, barplots and heatmaps** of the measures across
  conditions or trials.
- **Dumbbells**: for a pair of measures selected on the Figures step,
  the median of each per group and condition or trial, the first as an
  open circle and the second filled, joined by a line.
- **Group curves**: lineplots and heatmaps of response, diameter,
  velocity and hippus, as described under Pupil Analysis.

*Compare by* combines up to three columns; *Split by* draws each level
separately, with one palette shared across levels or one per level.

## Repository layout

```
├── app/              Graphical interface, launchers, self-test,
│                     interface text (English, Spanish)
├── steps/            intake/ (station folder contract), timing/,
│                     preprocessing/, response/
├── stats/            Preprocessing, statistical engines, condition
│                     families, summary tables
├── viz/              Plot engines
├── report/           Pupil analysis and Statistical analysis reports
├── helpers/    Metadata input/output, group identity, recording
│                     names
├── samples/          Three example projects with their output
├── tests/            pytest suite (see tests/README.md)
├── assets/           Logo and application icons
├── install/          Installation guide and installer scripts
├── packaging/        Standalone build, pinned package versions, signing
├── docs/             Copyright, contributor agreement, requirements
├── NOTICE            MEYE copyright and citation
└── .github/          Release build workflow
```

## Requirements

Python 3.10 to 3.13 with tkinter (included with Python on macOS and
Windows; `python3-tk` on Debian and Ubuntu) and the packages listed in
`docs/requirements.txt` (pandas 2 or 3; plotly below 6, which changes how
the reports embed their figures). The exact tested versions are
listed in `packaging/requirements-lock.txt`. No external binaries are
needed, and the application runs offline; the HTML reports embed Plotly.

## License

VisoPupil is distributed under the [PolyForm Noncommercial License 1.0.0](LICENSE):
free for noncommercial research and teaching, including use by universities, public
research organisations and other noncommercial institutions. Commercial use requires a
separate license from the copyright holder; the terms are summarised in
[`docs/COPYRIGHT.md`](docs/COPYRIGHT.md). MEYE, whose output VisoPupil reads, keeps its own
license; its copyright and citation are given in [`NOTICE`](NOTICE).
