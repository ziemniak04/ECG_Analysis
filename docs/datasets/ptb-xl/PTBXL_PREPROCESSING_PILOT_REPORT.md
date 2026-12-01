# Phase 13 — PTB-XL adapter and small pilot

> **Historical phase document.** See the [final ECG data validation report](../../preprocessing/FINAL_ECG_DATA_VALIDATION_REPORT.md) for the completed export.

Status at the time: **adapter implemented, original-signal pilot blocked by DNS**.
The attempts to download from the official PhysioNet ended with `Name or service not known`.
The metadata identified 8 records. There were 0 complete downloads (0 files), 0 waveform reads, 0 processed records and 0 real ECG plots. No pilot NPZ arrays existed at this checkpoint. The manifest in `data/processed/ptbxl_rhythm_pilot/` documents the unsuccessful attempt.

## Selection of records

Phase 12 audit module was reused. The record must have exactly one rhythm code among **all 12** recognized codes, belonging to SR/AFIB/STACH/SBRAD. A missing rhythm code does not imply SR; overlapping codes are not automatically resolved. Other SCPs and their values, including zeros, have been retained to indicate possible unknown certainty. The two smallest `ecg_id` were selected for class, in order of SR, AFIB, STACH, SBRAD. This is a limited adaptor test, without dividing patients or balancing the training set. Maximum 8 records; no automatic substitution of damaged record to others.

| Code | ecg_id | patient_id | strat_fold | filename_lr |
| --- | ---: | ---: | ---: | --- |
| SR | 1 | 15709 | 3 | `records100/00000/00001_lr` |
| SR | 3 | 20372 | 5 | `records100/00000/00003_lr` |
| AFIB | 152 | 9796 | 9 | `records100/00000/00152_lr` |
| AFIB | 282 | 437 | 5 | `records100/00000/00282_lr` |
| STACH | 103 | 13722 | 4 | `records100/00000/00103_lr` |
| STACH | 108 | 11810 | 8 | `records100/00000/00108_lr` |
| SBRAD | 2 | 13243 | 2 | `records100/00000/00002_lr` |
| SBRAD | 12 | 11031 | 8 | `records100/00000/00012_lr` |

All four classes are present in the **selected metadata**. At the time of this check, waveform reads had yet to confirm any of them.

## Adapter and checks

`src/ptbxl_rhythm.py` uses existing `ptbxl_metadata`, `filter_ecg` and `ECGNormalizer`. It does not change MIT-BIH modules.
Reading through WFDB uses exactly `filename_lr`. The following shall be checked: file number identity and header, 100 Hz, 1000 samples, 12 channels, mV units, original order `I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6`, calibration, size and sum of control data and finite value. Adopted strict pilot format: one common format-16 file, 24000 bytes. Other formats or order are reported, they are never secretly converted.
The patient and fold come from an unchanged metadata line; the header does not provide an independent confirmation of the patient's identity.

## Preprocessing configuration

- Butterworth SOS: high-pass 0.5 Hz and low-pass 45 Hz, order 4 of each filter; filtering forward and backward with zero phase, only offline.
- At 100 Hz, Nyquist is 50 Hz. The 45 Hz cutoff is valid but close to Nyquist and cannot recover information lost during sampling. The adapter rejects notch filtering for this pilot. A 50 Hz notch would fall at Nyquist and a 60 Hz notch above it.
- Z-score after filtering: separate averages and deviations for each 10-second discharge, `ddof=0`, epsilon `1e-8`. Accurate statistics go to export. Common parameters on patients from different folds are not matched.
- Future processing of new records must use an identical window, frequency, order of operations and normalization. Normalization removes the absolute scale of the amplitude; depends on the entire window and artifacts. Filtering has border effects. Visual control remains necessary.

Unlike MIT-BIH: whole 10 seconds instead of 252-sample segments around the beats, 12 instead of 2 channels, 100 instead of 360 Hz, normalizing a single short recording instead of a long recording. Labels refer to the rhythm of the entire recording; they are not mapping AAMI beats.

## File formats and artifacts

After a successful reading, each recording will go to `recordings/<ecg_id:05d>_rhythm.npz` in a separate pilot directory. `X`: float32 `[12,1000]`; `y`: scalar int64, SR=0, AFIB=1, STACH=2, SBRAD=3. Export retains `ecg_id`, `patient_id`, `strat_fold`, rhythm code, all primary SCPs and values, raw SCP cell, quality metadata, channel names, 100 Hz, configuration with statistics and SHA256 sources. Reading `np.load(..., allow_pickle=False)` or `load_pilot_record(path)`; JSON fields are Unicode text, without pickle.

Implementation files: `src/ptbxl_rhythm.py`, `examples/prepare_ptbxl_pilot.py` and `tests/test_ptbxl_rhythm.py`.
Documentation and manifests: [`PTBXL_PREPROCESSING_CONFIG.json`](../../../results/dataset_audits/ptb-xl/PTBXL_PREPROCESSING_CONFIG.json), [`PTBXL_PILOT_MANIFEST.json`](../../../results/dataset_audits/ptb-xl/PTBXL_PILOT_MANIFEST.json), this report and [`PHASE14_FULL_PTBXL_EXPORT_PLAN.md`](PHASE14_FULL_PTBXL_EXPORT_PLAN.md).
Artifacts: `results/preprocessing/phase13_ptbxl_pilot/`. Run manifest: `data/processed/ptbxl_rhythm_pilot/pilot_manifest.json`. The planned plots were one per class under `plots/` at 300 dpi, with leads I, II, V1 and V5, shared 0–10 s axes and columns for raw mV, filtered mV and dimensionless Z-scores. No such figures had been produced at this checkpoint. Waveform morphology and diagnostic interpretation were outside the scope.

## Missing Files and Resume

Each file below has the URL `https://physionet.org/files/ptb-xl/1.0.3/` + path and location `data/ptbxl/` + path:

- `records100/00000/00001_lr.hea`
- `records100/00000/00001_lr.dat`
- `records100/00000/00003_lr.hea`
- `records100/00000/00003_lr.dat`
- `records100/00000/00152_lr.hea`
- `records100/00000/00152_lr.dat`
- `records100/00000/00282_lr.hea`
- `records100/00000/00282_lr.dat`
- `records100/00000/00103_lr.hea`
- `records100/00000/00103_lr.dat`
- `records100/00000/00108_lr.hea`
- `records100/00000/00108_lr.dat`
- `records100/00000/00002_lr.hea`
- `records100/00000/00002_lr.dat`
- `records100/00000/00012_lr.hea`
- `records100/00000/00012_lr.dat`

The ready script contains exact curl commands only for these 16 files and skips files already existing. In the VS Code terminal with network access:

```bash
cd ~/Pulpit/ECG-APP
bash results/preprocessing/phase13_ptbxl_pilot/download_selected_pilot.sh
.venv/bin/python -m examples.prepare_ptbxl_pilot --no-download \
  --output-dir data/processed/ptbxl_rhythm_pilot_verified \
  --artifact-dir results/preprocessing/phase13_ptbxl_pilot_verified \
  --report-dir results/preprocessing/phase13_ptbxl_pilot_verified
.venv/bin/python -m pytest
```

New paths retain the original test result. The next run requires more free paths. The corrupted existing file requires an informed review; the program does not overwrite it. It does not download the entire database. In an environment without a network, the code does not replace the data with synthetic signals.

## Verification

Adapter tests use temporary synthetic WFDB fixtures to exercise the code. Results from these fixtures are separate from the original-data pilot. Tests cover exclusive rhythm selection, metadata, file format and lead order, checksums, missing or corrupt data, 100 Hz and Nyquist constraints, finite values, determinism, source preservation, export/readback and plot axes. The original-waveform integration test skips without the required files. See `results/preprocessing/phase13_ptbxl_pilot/final_verification.json` for the historical run and preservation checks.

## Sources and restrictions

[Official PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/), [file catalog 1.0.3](https://physionet.org/files/ptb-xl/1.0.3/), [example official header](https://physionet.org/content/ptb-xl/1.0.3/records100/00000/00001_lr.hea). Local metadata and phase 12 results are the source of selection; their SHA256 are recorded in the manifesto. The header of the sample record supports format setting, but does not prove the correctness of all eight records. The pilot of eight ECG does not represent the entire population or the quality of the base. To complete the empirical part of phase 13 you need to actually read all selected files and review graphs. Anna's full exports and works have not been initiated.

Full session `.venv/bin/python -m pytest`: **437 passed, 1 skipped**, 438 tests, 81.22 s; 174 deprecation warnings of WFDB/pandas. dependency The test of actual integration was omitted due to missing waveforms. SHA256 Control: 121 previous files unchanged; 676 MIT-BIH source files compatible with Phase 10 manifesto. Details in `final_verification.json`.
