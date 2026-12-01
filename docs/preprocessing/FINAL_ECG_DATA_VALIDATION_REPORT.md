# Final ECG data validation (phase 15)

**Both exports were complete and matched their manifests.** The handoff treats
MIT-BIH heartbeat classification and PTB-XL rhythm classification as separate
tasks. The audit read and verified saved arrays. It did not download data,
rerun the production preprocessing or export, or alter data and modules.
Existing tests continued to cover their respective preprocessing behavior.

## Verified data

| Property | MIT-BIH heartbeat | PTB-XL rhythm |
|---|---|---|
| Examples | 109,452 beats | 19,605 ECGs |
| Recordings | 48 | 19,605 |
| People or groups | 47 patient groups | 17,223 patient IDs |
| Logical X | float32 `[109452,2,252]` | float32 `[19605,12,1000]` |
| y | int64 0–4 | int64 0–3 |
| Sampling rate | 360 Hz | 100 Hz |
| Export SHA-256 checks | 48/48 shards | 19,605/19,605 recordings |
| Source SHA-256 checks | 676/676 files | 39,210/39,210 files |

The complete PTB-XL run is
`data/processed/ptbxl_rhythm_v1/runs/90b449bf54b649509519747f417b9e5e/PTBXL_DOWNLOAD_MANIFEST.json`.
Its manifest SHA-256 is
`ec81bfdfcaf8037591f65fa8999ae1f11a4c4d2930b4346fbf9a0bd1e3c6e9e1`.
The run selected and exported 19,605 records, with zero failed or unattempted
records. An earlier incomplete run is retained as a historical record.

MIT-BIH class counts match the manifest and phases 9–10: N 90,594, S 2,781,
V 7,235, F 802 and Q 8,040. All per-beat fields were aligned. Annotation indices
were unique within each recording and retained their order. Original ATR files
confirmed symbols and positions, headers confirmed channels and sampling rates,
and patient_groups.json confirmed the group metadata. The existing validator
confirmed the shared group for 201/202. Source and artifact checksums matched
the original export.

The PTB-XL distribution matched the independently reconstructed phase 12 cohort.

| Index | Rhythm | Recordings | Patients per class | Recording share |
|---|---|---:|---:|---:|
| 0 | SR | 16,687 | 14,986 | 85.116% |
| 1 | AFIB | 1,484 | 1,220 | 7.569% |
| 2 | STACH | 805 | 763 | 4.106% |
| 3 | SBRAD | 629 | 608 | 3.208% |

Patient counts by class can overlap. Official folds were preserved with zero
patient/fold conflicts. Counts from the export matched the completed run's class
and fold CSVs. The audit did not create splits.

## PTB-XL integrity

The existing `load_pilot_record` checked each NPZ for finite float32
`X[12,1000]`, a scalar int64 label, and agreement of ECG ID, patient ID, fold
and all SCP codes with the original CSVs. Export IDs matched the cohort with
no missing, extra or duplicate records or paths. Manifest rows were sorted
by ECG ID. Source headers confirmed the sampling rate, 1,000 samples, 12 leads,
lead names and order, and mV units. Source hashes matched the manifest and the
NPZ metadata. Filtering and normalization settings matched phase 13.
Normalization statistics were scoped to each recording. Waveforms were not
recomputed.

The audit found no missing exports, invalid labels or inconsistent metadata.
The hashes establish agreement with the saved source and export. Clinical
diagnostic accuracy, model performance, remote signatures and server
authenticity were outside the scope.

## Audit of 222 pytest warnings

All warnings were `Pandas4Warning` from WFDB 4.3.1 with pandas 3.1.0.
The warnings concern the deprecated DataFrame argument `inplace=True`.
The audit used the full pytest log and reviewed the cited dependency code.

| WFDB location | Operation | Count |
|---|---|---:|
| annotation.py:3062 | set_index(inplace=True) on annotation classes at import | 1 |
| annotation.py:3232 | set_index(inplace=True) on annotation labels at import | 1 |
| annotation.py:1472 | set_index(inplace=True) during annotation conversion | 130 |
| _header.py:172 | drop(inplace=True) while writing WFDB test fixtures | 90 |
| Total | One deprecation family across four locations | 222 |

The 90 header warnings came from 48 bulk export and 42 adapter warnings. The
130 annotation conversion warnings came from MIT-BIH loading, segmentation,
export and related tests. The log contained no numerical NaN or overflow
warnings and no invalid-label warnings. Tests explicitly covered finite values.

Keep the verified versions and check WFDB compatibility before upgrading
pandas. The warnings did not require a data or preprocessing correction.
The audit left site-packages and warning filters untouched. Machine-readable
details are in warnings_audit.json and warnings_audit.csv.

## Loaders, tests and preservation

The audit ran `load_record_shard` on all MIT-BIH shards and `load_pilot_record`
on all PTB-XL files. The NumPy examples in loading_examples.py returned
`[2271,2,252]` and `[1,12,1000]` after adding the PTB-XL batch axis. PyTorch
was unavailable in that environment. The handoff documents `torch.from_numpy`,
and the audit did not install dependencies or run the conversion.

The historical full run of `.venv/bin/python -m pytest -ra` recorded
**465 passed, 222 warnings, 0 failed, 0 skipped** in 135.78 seconds.
Controlled fixtures exercised the code, and the separate audit verified all
actual exported data.

Size and modification time checks on **98,812 existing files** found no changes.
The audit compared SHA-256 hashes for each export and source with the original
manifests. Recorded code hashes matched the modules at the time of the audit.

## Documents and artifacts

- [Dataset handoff](../datasets/mit-bih/ECG_DATA_HANDOFF_FOR_ANNA.md) documents
  the common contract, examples, groups, folds, normalization and limitations.
- `results/preprocessing/phase15_final_validation/` contains
  verify_readonly.py, dataset_validation.json, verified_export_checksums.csv
  (19,653 exports), preservation_snapshot.json, validation.log, pytest.log,
  warnings_audit.json/csv, ptbxl_class_distribution.json,
  ptbxl_patient_fold_distribution.json, loading_examples.py/log and
  final_summary.json.

The completed run superseded the status reported in the earlier checkpoint
A/B reports, which were preserved. Model architecture, patient-separated
validation choices, training, evaluation and Streamlit were outside this phase.
