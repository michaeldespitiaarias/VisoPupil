"""
Help dialog and its content.

Same anatomy as every VisoSuite application: a centred, modal dialog with
collapsible sections, themed to the workflow it opens on top of; the first
section starts expanded.
"""
from __future__ import annotations

from i18n import tr
from theme import _MODE_THEMES
from widgets import set_accent, show_help_dialog

_WIZARD_LABELS = {
    "welcome": "VisoPupil", "home": "Project",
    "recordings": "Data", "protocol": "Protocol", "detection": "Detection",
    "compare": "Compare",
    "metadata": "Metadata", "design": "Design", "factors": "Factors",
    "preprocessing": "Preprocessing", "report": "Report",
    "data": "Data", "figures": "Plots",
}

# (section title, body) per page. Written as what the control does and why
# it matters, not as a restatement of its label.
_HELP_CONTENT = {
    "welcome": [
        ("What VisoPupil is",
         "The pupillary light reflex stage of VisoSuite, as its own "
         "application. It reads MEYE pupil segmentations of infrared videos "
         "(one CSV per recording), cleans each trace, measures every light "
         "response, summarises them per animal and per group, and compares "
         "conditions and groups with the same care for provenance as the "
         "rest of the suite."),
        ("What it is not",
         "It does not segment the pupil. MEYE does that, upstream, and "
         "VisoPupil starts from its output, the way VisoTrack starts from "
         "SLEAP's. Please cite MEYE (Mazziotti et al., 2021, eNeuro) along "
         "with VisoPupil."),
        ("Getting started",
         "Press Get started, then set the data folder, the output folder "
         "and a project name. Pupil Analysis opens once those are filled "
         "in; Statistical Analysis and Plots open once Pupil Analysis has "
         "written its per-animal table for this project."),
        ("Citation and documentation",
         "Please cite: [Authors: to be defined]. Journal (year). v1.0. "
         "Full documentation: github.com/michaeldespitiaarias/VisoPupil."),
    ],
    "home": [
        ("What VisoPupil analyses",
         "The folder VisoPupil Station writes on the computer that holds the "
         "videos: the chosen MEYE output of every recording, the stimulus "
         "times, the protocol and the experimenter's exclusions. Pupil "
         "Analysis turns them into per-trial metrics, a per-animal table "
         "and group curves; the other two modes compare and plot them."),
        ("Data folder",
         "A VisoPupil Station folder (containing raw/ and "
         "videos_manifest.csv), or a folder of them, such as one per "
         "batch; folders recorded with the same protocol are combined. "
         "The metadata table is looked for in the station folder and in "
         "the data folder."),
        ("Output folder",
         "Where results are written. VisoPupil never writes into the data "
         "folder, so an analysis can never overwrite its own inputs."),
        ("Project name",
         "The subfolder created inside the output folder for the results "
         "of this project. It is proposed from the name of the data "
         "folder and is not overwritten once edited."),
        ("The three modes",
         "Pupil Analysis cleans the traces and measures the responses. "
         "Statistical Analysis compares conditions, trials and groups. "
         "Plots draws the metrics and the group curves."),
    ],
    "recordings": [
        ("Recordings",
         "One raw MEYE CSV per recording, from the station's raw/ folder, "
         "named {MouseID}[_{treatment}]_photomotor_{light}. Everything "
         "between the Mouse ID and 'photomotor' is the treatment, and there "
         "may be none; small typos in 'photomotor' and in the light are "
         "corrected. The frame rate, the batch and the version (original "
         "or CLAHE, chosen by the station) come from videos_manifest.csv: "
         "VisoPupil never assumes a frame rate."),
        ("Checks",
         "Every raw CSV needs a manifest row whose frame count matches it, "
         "and a stimulus time for every trial of the protocol; folders "
         "combined must share one protocol; every exclusion must name a "
         "recording in the folder and a trial within the protocol. A red "
         "line stops the analysis; an amber one names what was left out or "
         "falls back to a default, so nothing is dropped silently."),
        ("Metadata",
         "The table naming each animal's group (Genotype, Gender, Group...), "
         "with a Mouse ID column matching the recording names. Shown as an "
         "editable grid: add a column, rename one, or fix a typo. The Mouse "
         "ID column stays first and keeps its name."),
        ("Unbalanced designs",
         "The step warns when an animal misses a condition, and when "
         "groups were recorded unevenly across batches. Statistical "
         "Analysis's default mixed model keeps animals that miss a "
         "condition; a repeated-measures ANOVA drops them."),
    ],
    "protocol": [
        ("Protocol",
         "Read from the station's protocol.json: the nominal onset and "
         "offset of every light, in seconds of video time. Each light is "
         "one trial. Every number that depends on the protocol (trial "
         "windows, alignment, figure axes) comes from it. A Station 1.0.0 "
         "folder has no protocol.json and is read as the thesis PLR "
         "protocol, which the Data step says."),
        ("Exclusions",
         "Written by the experimenter in the videos folder before any "
         "analysis and passed on by the station, each with its reason. An "
         "excluded recording is not analysed at all; an excluded trial "
         "keeps its row, marked, is masked in the curves and gives no "
         "alignment point. An exclusion is never undone because the data "
         "look good."),
        ("Windows",
         "Each trial's pre window, which ends at the light's onset, gives "
         "its baseline; its post window, which starts at the offset, gives "
         "its recovery. Coverage counts detected frames over a window's "
         "full length, so a window cut short by the end of a recording is "
         "not complete: the step warns when the last post window ends "
         "after the protocol's minimum duration."),
        ("Stimulus times",
         "The station found each light's real onset and offset from the "
         "video's brightness: detected edges, paired ones (both edges from "
         "the strongest pulse of the light's length when an edge was "
         "missed), ones derived from the other edge, and nominal ones where "
         "the light was invisible to the camera (uv, mostly). The windows "
         "start at the real times and the curves are aligned on them. "
         "Untick to use the nominal times only."),
    ],
    "detection": [
        ("Station filters",
         "Detection confidence, corrections and the temporal filter are the "
         "coverage filters the station used to choose between each video's "
         "original and CLAHE outputs. They are locked so that VisoPupil "
         "applies the same rules; unlocking them is possible, and the "
         "report then says they were changed."),
        ("Cleaning",
         "Frames MEYE is not confident about, blinks, sizes that cannot be "
         "a pupil and sudden jumps are removed and interpolated; each of "
         "those frames is flagged, so coverage (the share of frames "
         "genuinely detected) never counts an interpolated frame. Removing "
         "areas far above the dark phase is off by default: a sustained "
         "dilation after a light (a drug's effect) is real data."),
        ("Kinetic signal",
         "A 1 s Savitzky-Golay filter of the ellipse area, the signal every "
         "response metric reads. Area rather than diameter: relative "
         "changes are about twice as large."),
        ("Trials",
         "A trial is analysed when its pre and stimulus windows each hold "
         "at least the minimum share of detected frames. A constriction "
         "below the smallest response has no timing (t50, t90 and velocity "
         "stay empty). A negative constriction, the pupil larger during the "
         "light than before it, is kept and listed in the report."),
        ("Outliers",
         "Removed, never replaced: within each light × treatment × trial "
         "cell of at least 5 values, a value outside Tukey's fences (or a "
         "modified Z-score above 3.5) is left empty for that metric of that "
         "trial. Screening per trial keeps a real first-light effect from "
         "being removed as an outlier. As in Statistical Analysis, when "
         "more than 15 % of a cell is flagged, or more than 2 values in a "
         "cell of 20 or fewer, nothing is removed from that cell: that "
         "many points describe a skewed cell rather than contamination. "
         "Every flagged value is listed in outliers.csv, removed or kept, "
         "and the untouched values are kept in per_trial_all.csv."),
    ],
    "compare": [
        ("Compare by",
         "Up to three metadata columns combine into one grouping, named "
         "by their values (\"WT · Female\"), which groups the animals in "
         "the group curves and the report; Treatment, read from the file "
         "names, is compared alone. Statistical Analysis and Plots start "
         "from the same grouping, and every metadata column is carried "
         "into the per-animal table."),
        ("Split by",
         "Draws the group curves and their heatmaps separately for each "
         "level of this column, in one subfolder per level."),
        ("Group colours",
         "One swatch per group; with Split by, one palette for every "
         "stratum or one per stratum. Click a swatch to open the colour "
         "picker."),
        ("Batch and group",
         "Recordings per batch and group, to spot a group recorded mostly "
         "in one batch before running."),
        ("Run analysis",
         "Cleans every recording, measures every trial, removes outliers, "
         "writes per_trial.csv and pupil_metrics_report.csv, builds the "
         "group curves and their figures, and opens the Pupil analysis "
         "report."),
    ],
    "metadata": [
        ("Source",
         "The pupil_metrics_report.csv of this project, produced by "
         "Pupil Analysis: one row per animal and one column per "
         "condition and metric ({condition}_{metric})."),
        ("Grouping columns",
         "The columns identifying or grouping animals, as an editable grid. "
         "Mouse_ID stays first and keeps its name."),
        ("Measurement columns",
         "Every pupil metric per condition, listed read-only. The per-"
         "condition trial counts are quality information and are never "
         "tested."),
    ],
    "design": [
        ("Primary measures",
         "Optional. The measures that answer the hypothesis, declared before "
         "looking at the results. The Benjamini-Hochberg correction is applied "
         "to them separately from the exploratory measures, so that adding "
         "exploratory measures does not weaken the correction of the primary "
         "ones; the report lists them first."),
        ("When a model cannot be fitted",
         "When the mixed model, or the logistic, Poisson or Cox model, cannot "
         "be fitted for a measurement, the measurement is tested with the "
         "complete-case test of the design (mixed or repeated-measures ANOVA, "
         "paired or independent-groups test) on each subject's mean per cell, "
         "and its notes say so. A measurement without variation, or with fewer "
         "than three subjects, cannot be tested and is listed with the reason."),
        ("Experimental design",
         "Between subjects and Nested work on the metadata columns. Within "
         "and Mixed need a column that repeats per animal, which none does "
         "in a one-row-per-animal table; use Condition comparison on the "
         "next step for the conditions and trials each animal was recorded "
         "under."),
        ("Post hoc",
         "All pairwise comparisons runs Tukey HSD, Games-Howell or Holm-"
         "Bonferroni; Against a reference group runs Dunnett, for a single "
         "Between factor."),
        ("Random effect column",
         "Nested design only: the higher grouping unit (litter, cage, "
         "cohort) modelled as a random intercept."),
    ],
    "factors": [
        ("Compare by",
         "The columns that define the groups, up to three."),
        ("Condition comparison",
         "Tests each metric across the treatments and lights each animal "
         "was recorded under, as repeated measures, alone or with the "
         "factors above. The step says how many animals miss a condition "
         "and would drop out."),
        ("Model for the conditions",
         "Mixed model (the default): a random intercept per animal, the "
         "factors picked and the conditions with every interaction, fitted "
         "on whatever each animal has, so incomplete animals stay in. Each "
         "factor and interaction gets one F test (with no value missing, "
         "the repeated-measures ANOVA's own), then pairwise comparisons of "
         "the estimated means, overall and within each level of every other "
         "factor, Holm-corrected. Repeated-measures ANOVA: the classical "
         "test, on complete animals only."),
        ("Compare the trials too",
         "Adds Trial (the first light, the second, ...) as a further "
         "within-animal factor, using each trial's own value instead of the "
         "mean of an animal's trials. A response that changes from the "
         "first light to the later ones is then tested rather than "
         "averaged away. Every animal needs a value in every condition and "
         "trial to enter the repeated-measures test."),
        ("Split by (optional)",
         "Run the comparison separately for each value of this column."),
    ],
    "preprocessing": [
        ("Nothing is imputed or replaced",
         "The metrics arrive already cleaned: outliers were removed per "
         "trial in Pupil Analysis, and nothing is imputed, screened again "
         "or transformed here. Filling a missing cell with a group median "
         "would shrink the variance and inflate significance."),
        ("Distribution checks",
         "The normality and equal-variance checks decide between the "
         "parametric test and its rank-based or Welch alternative, for each "
         "measurement."),
    ],
    "report": [
        ("Report",
         "The suite's statistical report, with a reference group for fold "
         "change and optional sections. Nothing here changes the "
         "statistics."),
    ],
    "data": [
        ("Source",
         "The same per-animal table and grouping grid as Statistical "
         "Analysis's Metadata step; edits carry over."),
    ],
    "figures": [
        ("Compare by",
         "The columns that define the groups, up to three, combined into "
         "one grouping shared by every figure."),
        ("Split by (optional)",
         "Draw the figures separately for each value of this column, one "
         "subfolder per level."),
        ("Plot types",
         "Lineplots: mean ± SD of a metric across its conditions. "
         "Barplots: one file per condition, for a metric recorded in one "
         "condition only. Heatmaps: groups as rows and conditions as "
         "columns. Group curves: the animal-adjusted mean ± SD time "
         "courses (pupil area, pupil diameter, velocity, hippus, detection "
         "score), drawn with these groups and colours, and heatmaps of the "
         "area, diameter, velocity and hippus (white for no change, black "
         "for constriction, red for dilation). Metrics that can be "
         "negative get an axis that shows it."),
    ],
}


def show_help(root, page_id: str, mode: str = None):
    label = _WIZARD_LABELS.get(page_id, page_id or "Project")
    entries = _HELP_CONTENT.get(page_id) or [
        ("Not documented yet",
         "There is nothing to explain about this step yet.")]
    set_accent(_MODE_THEMES.get(mode or "home", _MODE_THEMES["home"]))
    return show_help_dialog(
        root, tr(label),
        tr("What each control on this step does and how to use it."),
        [(tr(t), tr(b)) for t, b in entries],
        window_title=f"VisoPupil  ·  {tr('Help')}", close_text=tr("Close"))
