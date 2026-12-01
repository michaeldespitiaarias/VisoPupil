# VisoPupil example projects

Three example projects of synthetic MEYE output, each structured as a
VisoPupil Station folder (`raw/`, `protocol.json`,
`videos_manifest.csv`, `stimulus_timing.csv`, `enhancement/`,
`run_settings.json`, `metadata.csv`) and each with a designed pupil
response. The effects are synthetic and make no physiological claim.

`_fabricate_samples.py` writes the MEYE output with
`_synthetic_meye.py` (a pupil area that constricts with each light and
recovers after it, with detection noise, hippus, blinks and the
dropouts listed below, stored as `{video}_raw.csv.gz`) and then drives
the application's own workflow methods without a window through Pupil
Analysis, Statistical Analysis and Plots, so `output/` contains the
output of an interactive run. The per-recording preprocessed traces are
not stored.

```bash
python samples/_fabricate_samples.py    # deletes and rewrites data/ and output/
```

| Project | Design | Designed effects | Further conditions |
|---|---|---|---|
| **Demo Light Colours** | 8 animals (WT, KO), each under UV, green and white light, without treatment; default protocol | Smaller constriction under UV light and about 22 % smaller constriction in KO animals (Genotype, Light and their interaction) | Two recording batches (25 and 30 frames/s); measured light edges a few seconds from the protocol, UV edges nominal; one recording whose CLAHE-enhanced output was selected by the station; one trial lost to a detection dropout and excluded alone |
| **Demo Drug Combination** | 8 WT animals under white light, each under control, sildenafil, popper and their combination, three recordings missing; default protocol | Popper reduces the constriction of the first light much more than that of later lights; sildenafil reduces it slightly throughout; the combination less than the sum of both | Unbalanced 2 × 2 design (animals missing a condition remain in the mixed model); trial as a within-subject factor |
| **Demo Pilot** | 6 animals under white light, control and popper; pilot protocol (lights at 300, 600 and 780 s) in recordings ending at 845 s | Popper reduces the constriction of the first light | The post window of trial 3 extends beyond the end of every recording, so its post-window measures are empty; one recording and one trial excluded by the experimenter, applied and reported |

The statistical analysis of Demo Light Colours compares Genotype
together with the lights; those of Demo Drug Combination and Demo Pilot
compare the treatments and the trials. `tests/test_samples.py` verifies
that each designed effect, exclusion and truncation is present in the
output.
