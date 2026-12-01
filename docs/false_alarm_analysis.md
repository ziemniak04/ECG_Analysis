# MIT-BIH false alarm analysis

The standalone evaluator compares the saved MIT-BIH baseline and RR checkpoints
on the same continuous validation recordings. Both models share the application
preprocessing and automatic peak detections. Expert positions are used for scoring.
The RR model uses timing from automatic peaks and the scaling saved in its
checkpoint. Decision thresholds come from the existing inference loader.

```bash
python -m src.false_alarm_analysis \
  --data-root "$HOME/Pulpit/ECG-APP/data/mitdb/physionet.org/files/mitdb/1.0.0" \
  --split-export "$HOME/Pulpit/ECG-APP/data/processed/ecg_dataset_v1/recordings"
```

The evaluator verifies the export shard checksums and reconstructs the existing
patient-group split in memory from the labels, patient groups and record IDs.
The original training cache can also be supplied with `--split-cache`. Both
sources must reproduce the verified validation and test memberships and class
counts. Only records 102, 116, 118, 203, 208, 214 and 230 are evaluated. The
output directory must be new. It contains `per_recording.csv` and `summary.json`.

## Definitions

- Expert beat symbols use the project's AAMI-style mapping. Non-beat symbols
  are counted and filtered. Recognized unmapped beats remain available for timing
  matches and are excluded from the binary matrix.
- Matching uses an inclusive tolerance of 150 ms by default. The algorithm
  finds the greatest number of one-to-one chronological pairs and then minimizes
  total absolute sample distance. It matches detections before checking labels
  or classifier window availability.
- The binary population includes matched pairs with a class of N, S, V or F on
  both sides. N is non-alert. S, V and F are alert classes. TP is alert to alert,
  FP is N to alert, TN is N to N, and FN is alert to N. The multiclass matrix
  preserves substitutions within S, V and F. The reports also record separate
  N-to-S, N-to-V and N-to-F counts.
- Q predictions and references, unmapped beats, and matched detections without
  predictions are reported separately. Binary exclusion counters are mutually
  exclusive and use the order unmapped reference, Q, then no prediction.
  Unmatched references and detections have separate class breakdowns. Alerts
  on unmatched detections have no verified normal-beat reference.
- Precision is TP/(TP+FP), recall is TP/(TP+FN), specificity is TN/(TN+FP),
  FPR is FP/(FP+TN), and FDR is FP/(TP+FP). Undefined rates are JSON null
  and blank CSV cells. End-to-end alert recall divides TP by all S/V/F expert
  beats, including missed beats and beats without a scored prediction.
- False-positive indications per hour divide FP by the full analyzed recording
  duration in hours. Aggregate rates use pooled counts and exposure time.

## Results and limitations

The validation run covered seven full recordings (3.51 hours per model).
Both models shared 17,028 detections and 17,003 matched peaks. The detector
missed 327 expert beats, including 269 V and two F beats, and returned 25 extra
peaks. Seven detections lacked a full classification window.

| Measure | Baseline | RR |
| --- | ---: | ---: |
| False-positive beat indications | 1,037 | 927 |
| N-to-S / N-to-V / N-to-F | 225 / 320 / 492 | 225 / 332 / 370 |
| False-positive indications per hour | 295.37 | 264.04 |
| Precision | 60.30% | 63.82% |
| Recall among scored pairs | 77.82% | 83.16% |
| End-to-end alert recall | 68.54% | 71.15% |
| Q predictions | 2,109 | 2,287 |
| Scored binary pairs | 14,879 | 14,583 |
| Alert-class predictions on extra peaks | 7 | 15 |

The RR model produced 110 fewer verified false-positive beat indications.
The biggest source of the net decrease was N-to-F errors. N-to-V errors
increased, and results varied by record. The Q exclusion changes the number of
scored pairs for each model. The original thresholds were tuned on validation
data, and these recordings have also been used for model selection.
This run provides a validation comparison only.

The existing detector rejects recordings with fewer than three initial peaks.
The CLI stops with the record ID if detection fails. The scoring API can
represent an empty detection list separately. A beat indication is the unit of
this report. Event grouping, clinical alarm counts and event-level sensitivity
require a separate validation protocol. Rare classes can be concentrated in
individual patients, which limits the scope of the validation comparison.

## Streamlit panel

Start the viewer with `streamlit run streamlit_app.py` and expand **False Alarm
Analysis** after loading a beat recording. The panel uses the detections and
predictions from the current analysis. The saved seven-record comparison is
displayed separately and read from the existing report.

- **Training:** Select **Local record**, then **MIT-BIH 100**.
- **Validation:** Select **Local record**, then **MIT-BIH 102**.
- **Uploaded reference:** Select **Upload**, add the matching WFDB `.hea` and
  `.dat` in the sidebar, then add the `.atr` in the panel. Use a native
  two-lead 360 Hz recording and whole-record annotation sample positions.
  The reference must identify the uploaded record by filename. For a known
  MIT-BIH waveform, the original record identifier is also accepted.

The panel reconstructs the training, validation and test memberships using
the checksummed original NPZ export. It looks for the export in
`data/processed/ecg_dataset_v1` or in the sibling `processed` directory of
the resolved `data/mitdb` directory. Local scores require the source header,
signal and ATR checksums in the export manifest. A renamed upload receives a
MIT-BIH identity only when its decoded full signal exactly matches an original.
The **Verified MIT-BIH** reference label also requires an original ATR checksum.
External references require the user's confirmation of expert review and carry
the **User-supplied (expert provenance unverified)** label. Their scores
describe agreement with the supplied reference. External uploads have no
MIT-BIH split and confer no independence claim.

The development panel blocks the held-out IDs and checks native uploaded
waveforms against all eight checksum-verified held-out signals before scoring.
The check uses offset-tolerant normalized waveform correlation across both
leads and flags matching native excerpts, including typical renaming, lead
reordering, amplitude and polarity changes. It requires the complete protected
source inventory and at least five seconds of native, nonflat two-lead input.
The waveform check is designed for accidental reuse of native signals. It
provides no provenance guarantee for arbitrary transformations or composite
signals. Use only uploads whose origin is known. Final evaluation requires a
separate approved workflow.

Uploaded annotations must have in-range samples and a compatible sampling
frequency when the ATR declares one. The panel checks one-to-one peak
alignment within 150 ms in the analyzed interval. Uploaded references require
at least three pairs and at least 50% pairing relative to the larger of the
detection and reference counts. These checks are compatibility checks.
Annotations beyond the analyzed prefix are omitted from scoring. The FP rate
uses the actual analyzed duration. The UI shows N/A for FP/hour when no
binary pairs were scored.

Coverage uses all expert beats inside the analyzed interval as the
denominator. The matched fraction measures peak alignment. The scored
fraction measures inclusion in the binary matrix. The unscored fraction
includes missed beats and all matched exclusions. Coverage below 80% displays
a warning alongside the conditional binary metrics.

## PTB-XL rhythm evaluation

Select a local PTB-XL example and expand **False Alarm Analysis**. The panel
uses the existing prediction after the model's decision thresholds for one
complete 1,000-sample, 12-lead window at 100 Hz. It shows the reference rhythm,
predicted rhythm, exact class agreement and a single binary outcome. SR is
non-alert. AFIB, STACH and SBRAD are alert rhythms. An AFIB recording predicted
as STACH is a binary TP and an incorrect exact rhythm classification.

References use the original PTB-XL SCP statements and the same exclusive
four-class cohort as the model. The panel checks the metadata hashes against
the complete export manifest, verifies the WFDB header and data hashes, and
requires exact equality between the decoded signal and the analyzed signal in
standard lead order. Missing, multiple or unsupported rhythm statements,
ordinary uploads and unverified signals receive an informational message.
Folds 1–8 are training, fold 9 is validation and fold 10 is blocked in this
panel. The existing viewer computes its prediction before calling the panel,
so use only verified fold 1–9 examples during development.

For local examples, use individual links for both the original .hea and .dat
files under `data/ptbxl/records100/<group>/`, preserving their relative paths
from `filename_lr`. Before linking, confirm the record's fold and exclusive
rhythm against the original CSVs and verify both source hashes from the
complete manifest. Keep this directory local and ignored by Git. The panel
finds the complete manifest under `processed/ptbxl_rhythm_v1/runs/` in the
checkout's data directory or alongside the resolved source waveform directory.
The following verified examples cover one record per class in each split:

| Split | SR | AFIB | STACH | SBRAD |
| --- | --- | --- | --- | --- |
| Training | 00001_lr | 00282_lr | 00103_lr | 00002_lr |
| Validation | 00008_lr | 00152_lr | 00849_lr | 00069_lr |

The panel displays individual outcomes. For a group of distinct recordings
from one development split, `aggregate_rhythms()` summarizes previously
computed outcomes with TP, FP, TN, FN, precision, recall, specificity, FPR,
FDR, exact match count and false positives by predicted rhythm. Undefined
ratios are returned as `None`. Group size and selection matter. The local
examples are for checking behavior and do not estimate population
performance. Training scores are in-sample, and validation scores are
development results. The unit is a single isolated ECG recording. It cannot
establish an hourly false alarm rate or the number of clinical alarm events.
