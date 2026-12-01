# Audit of bases and rhythm labels — Phase 11

This was a research audit. The phase 10 export, existing modules and earlier reports were preserved. The audit code reads WFDB headers and annotations and can read metadata CSVs. It does not filter waveforms, extract a rhythm dataset, download PTB-XL signals, create splits or train models.

## Sources and reproducibility

- [PTB-XL 1.0.3 official dataset description](https://physionet.org/content/ptb-xl/1.0.3/).
- [Official SCP Dictionary in Browser](https://physionet.org/content/ptb-xl/1.0.3/scp_statements.csv).
- [Preview of PTB-XL record metadata](https://physionet.org/content/ptb-xl/1.0.3/ptbxl_database.csv) — preview is partial, not full CSV.
- [Official WFDB symbols and rhythm tags](https://archive.physionet.org/physiobank/annotations.shtml).
- [MIT-BIH — record, discharges and artifacts](https://archive.physionet.org/physiobank/database/html/mitdbdir/intro.htm).
- [Example original PTB-XL header](https://physionet.org/content/ptb-xl/1.0.3/records500/00000/00001_hr.hea) — control of units, fs and order of departures without downloading waveform.

Audit results and their origin: `results/preprocessing/phase11_rhythm_audit/`. `src/rhythm_audit.py` and `examples/audit_rhythm_datasets.py` are new files; the former heartbeat preprocessing remains a separate, unchanged pipeline.

## MIT-BIH source checks

WFDB rdheader/rdann read all 48 local records. We recognize the rhythm only from the annotation of the `+` symbol and its aux_note fields, e.g. `(AFIB`; not from the A/V/N. Nul impact symbol at the end of some aux and white characters are removed when parsing, but the original text and annotation index are preserved in the audience.

Range rule: semi-open range `[position of +, position of next +)`. The state of the last tag is moved to the end of the record, openly marking right-sided censoring. This is an interpretation of the maintained state of annotation, not the clinical certainty of onset or end arrhythmia. The first state declaration can describe the rhythm already going on before the record; it is not a proof of the beginning of the new episode. The number of ‘observed episodes’ means the maximum continuous sections of the same label; the secondary tag of the same condition does not create another episode. All raw marker limits shall be separated.

Before the first `+` is UNKNOWN rather than N. The damaged or unknown tag interrupts a certain state and opens UNKNOWN. The conflicting tags in the same sample mean an ambiguous interval; we do not select the last one. Only another valid tag restores the documented label. Characters other than `+`, even with rhythm-like text, do not change the state and are reported. The quality of `~` is not considered as the start or end rhythm; the times below are not after the signal quality review.

### Verified local inventory

| Aux code | Recordings | Patient groups | Observed episodes | State duration [s] |
| --- | ---: | ---: | ---: | ---: |
| AB | 1 | 1 | 3 | 88.288889 |
| AFIB | 8 | 7 | 107 | 7956.419444 |
| AFL | 3 | 3 | 45 | 785.180556 |
| B | 12 | 12 | 221 | 2510.930556 |
| BII | 1 | 1 | 5 | 699.802778 |
| IVR | 2 | 2 | 4 | 146.388889 |
| N | 42 | 41 | 530 | 63326.719444 |
| NOD | 3 | 3 | 36 | 279.075000 |
| P | 4 | 4 | 60 | 6611.827778 |
| PREX | 1 | 1 | 103 | 740.605556 |
| SBR | 1 | 1 | 1 | 1805.344444 |
| SVTA | 7 | 7 | 26 | 210.513889 |
| T | 12 | 12 | 83 | 1140.797222 |
| VFL | 1 | 1 | 6 | 143.863889 |
| VT | 13 | 13 | 61 | 214.050000 |

All 15 codes in the dictionary were observed: AB, AFIB, AFL, B, BII, IVR, N, NOD, P, PREX, SBR, SVTA, T, VFL and VT. The audit found no separate sinus tachycardia label. SVTA, VT and an arbitrary heart rate threshold cannot supply that label. See `mitdb_rhythm_inventory.csv` and the audit JSON for record IDs per rhythm. The phase 10 patient map keeps 201/202 in the same group.

The audit found **1291 + markers and 1291 contiguous rhythm-labeled intervals**, with 1243 transitions between different known labels. There were no undocumented, damaged or conflicting rhythm markers in this data. UNKNOWN includes **47 initial intervals with a total time of 6,858333 s**. All 48 records have rhythm markers. The records are still 86666.666667 s; the known states and UNKNOWN accurately cover the recordings. These results do not show that each fragment has a proper clinical label or good quality. The final states in 48 records are transferred to the EOF; the actual end of these episodes is unknown.

Key records:

- AFIB: 201, 202, 203, 210, 217, 219, 221, 222 — 8 recordings, but 7 people.
- AFL: 202, 203, 222 — 3 people.
- SBR: only 232 — 1 person.
- SVTA: 114, 201, 207, 209, 220, 222, 234 — 7 people.
- VT: 106, 200, 203, 205, 207, 210, 213, 214, 215, 217, 221, 223, 233 — 13 people.

### Length of episodes and feasibility of 10-second examples

`mitdb_theoretical_10s_capacity.csv` contains only the arithmetic of the length of the states: the sum of the floor(number_sample_epizodu / (10*fs)), without creating ECG windows and without any safety margins. This is the upper capacity for the unobstructed windows at a given annotation rule, not the number of ready examples and not the number of independent patients.

- AFIB: 752 potential slots, 66 episodes >=10 s, 7 groups with such an episode.
- AFL: 60 slots, 14 episodes >=10 s, 3 groups.
- SBR: 180 slots, but from one episode and one person.
- SVTA: 12 slots with 5 longer episodes, only 3 groups.
- VT: 8 slots with 2 episodes >=10 s, only **1 group**, despite 61 observed episodes combined.

Many short seizures may be clinically relevant; we do not call them incorrect. They simply do not provide separate homogeneous episodes of 10 s. We do not increase their length by padding, stretching or combining separate episodes. We do not announce a new diagnostic standard of minimal seizure length.

## PTB-XL: what is verified and not counted

The search in the project and home directory did not find `ptbxl_database.csv` nor `scp_statements.csv`. The attempt to read raw little CSV from the terminal ended in a DNS error. The official web-viewer made available the entire SCP dictionary and only the beginning of the record table. There is no basis for calculating the frequency for the full database from this preview. We separately wrote a clearly described transcription of 12 lines of rhythm from the dictionary — this is not the original downloaded CSV nor a list of records.

The official website gives **21799 records and 18869 patients** for version 1.0.3. These are reference numbers from the documentation, not our independent metadata count. The actual locally verified frequency per code and the number of people per code remain **UNKNOWN**, not 0. We do not use the frequency from previous versions or other blogs.

### Accurate rhythm-flagged SCP definitions

| Code | Description in the official dictionary | Full-dataset recordings | Full-dataset patients |
| --- | --- | --- | --- |
| SR | sinus rhythm | not established | not established |
| AFIB | atrial fibrillation | not established | not established |
| STACH | sinus tachycardia | not established | not established |
| SARRH | sinus arrhythmia | not established | not established |
| SBRAD | sinus bradycardia | not established | not established |
| PACE | normal functioning artificial pacemaker | not established | not established |
| SVARR | supraventricular arrhythmia | not established | not established |
| BIGU | bigeminal pattern (unknown origin, SV or Ventricular) | not established | not established |
| AFLT | atrial flutter | not established | not established |
| SVTAC | supraventricular tachycardia | not established | not established |
| PSVT | paroxysmal supraventricular tachycardia | not established | not established |
| TRIGU | trigeminal pattern (unknown origin, SV or Ventricular) | not established | not established |

The dictionary also includes diagnostic diagnosis (e.g. NORM, 1AVB/2AVB/3AVB, WPW, branch blocks, myocardial infarctions, ST/T hypertrophy and changes) and forms of statements. The official diagnostic categories are NORM, MI, STTC, CD and HYP. **NORM is a normal ECG, not an SR rhythm label. PAC/PVC is a form of statement about stimulation, not timing beats, nor definitions of sine tachycardia/VT.** The full dictionary is the source, not the new map of AAMI.

There is no dedicated VT among the 12 rhythm-flagged codes of this dictionary. This is not evidence of the clinical absence of VT in any record or text of the report. STACH and SBRAD have a clear sinus meaning; SVTAC, PSVT and SVARR are not their substitutes. BIGU/TRIGU do not determine the ventricular origin, so they are not directly identical to MIT B/T.

### Granularity, coexistence and certifications

SCP statements are assigned to the entire 10-second record, without the limits of each rhythm. Diagnosing, form and rhythm can coexist; multiple rhythm codes are also possible. It cannot be demonstrated from their presence that the rhythm includes each sample, or calculate exact episodes times as count × 10 s.

The `scp_codes` dictionary maps SCP codes to likelihood. In the documentation **0 means unknown likelihood**. It neither confirms absence nor represents a calibrated model probability. Record 1 shows SR:0, record 2 shows SBRAD:0, and record 17 shows AFLT:100 and AFIB:0 together. The preview illustrates the structure and cannot estimate prevalence. Excluding statements with a score of 0 would discard recorded rhythm codes. The parser counts code presence independently of the likelihood value and reports likelihood separately. It assigns no priority to conflicting or co-occurring codes.

There are `patient_id`, `ecg_id`, fields of human validation and quality and `strat_fold` 1–10. Official folds include groups of patients; author's recommendation 1–8/9/10 remains metadata, not formed here a split. Without full CSV, there has been neither verification nor distribution of labels in folds nor actual compatibility of patients between folds.

## Artifacts and reproduction

In the audit directory are: mitdb_rhythm_audit.json, inventory CSV, raw markers CSV, ranges CSV, integrated episodes CSV, transitions CSV, unknown intervals CSV and theoretical_10s_capacity CSV. PTB-XL: ptbxl_metadata_audit.json (obvious deficiencies), ptbxl_source_observations.json and ptbxl_rhythm_definitions_verified.csv (transscription with origin). `preservation_before.json` contains SHA-256 82 existing source files, tests, old reports and exports.

```bash
cd ~/Pulpit/ECG-APP
.venv/bin/python -m examples.audit_rhythm_datasets \
  --output-dir results/preprocessing/phase11_rhythm_audit_reproduced
.venv/bin/python -m pytest
```

When full CSVs are available, `--ptb-database <plik>` and `--scp-statements <oryginalny_plik>` can be added, always to the new result directory. The parser analyses metadata only; it does not collect signals, it does not create splits or training labels. It is required to document the version, completeness and hash CSVs. Data from the test fixtures are not assigned to the real database.

The main project proposals and the plan of the next stage are in [`RHYTHM_CLASS_FEASIBILITY.md`](RHYTHM_CLASS_FEASIBILITY.md) and [`PROPOSED_RHYTHM_PREPROCESSING_PLAN.md`](PROPOSED_RHYTHM_PREPROCESSING_PLAN.md) . The clear compatibility of concepts, without arbitrary combination of diagnosis, is in [`RHYTHM_LABEL_COMPATIBILITY.csv`](../../../results/dataset_audits/rhythm/RHYTHM_LABEL_COMPATIBILITY.csv) . Previous reports, README and phase 10 dataset have not been overwritten.


## Final verification and phase 10 behaviour

The historical `.venv/bin/python -m pytest` run recorded **373 passed, 132 warnings in 57.65s**, with 342 earlier tests and 31 new ones. WFDB generated the pandas warnings. The new tests cover only the audit, including unknown or corrupt markers, record and patient grouping, optional metadata and source preservation. Other cases include auxiliary-text padding, the UNKNOWN prefix, persistent states, repetitions and conflicts within one sample, censoring, interval bounds and sums, score 0, co-labels, patient/fold metadata in controlled fixtures and signal-duration arithmetic.

The new modules passed syntax checks. SHA-256 checks against the pre-audit baseline confirmed preservation of **82 existing files**, including modules, tests, scripts, reports, the patient map and the full export. Results are in the audit directory. All **676 source files** matched the phase 10 manifest. Export tests still confirmed 109452 segments and 47 patient groups. Known and UNKNOWN state durations summed to the recording lengths. The result is recorded in `final_verification.json`.

Reports: RHYTHM_DATASET_AUDIT.md, [`RHYTHM_LABEL_COMPATIBILITY.csv`](../../../results/dataset_audits/rhythm/RHYTHM_LABEL_COMPATIBILITY.csv), [`RHYTHM_CLASS_FEASIBILITY.md`](RHYTHM_CLASS_FEASIBILITY.md) and [`PROPOSED_RHYTHM_PREPROCESSING_PLAN.md`](PROPOSED_RHYTHM_PREPROCESSING_PLAN.md). Implementation: src/rhythm_audit.py, examples/audit_rhythm_datasets.py and tests/test_rhythm_audit.py. Earlier documentation and reports were preserved. No PTB-XL signals were downloaded and no rhythm dataset or model was produced. Full PTB-XL rhythm and patient counts required the complete 1.0.3 CSVs.
