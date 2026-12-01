# Phase 14: historical PTB-XL export checkpoints

> **Historical status.** Checkpoint B exported 3 verified recordings before a DNS error. The later complete run exported 19,605 recordings. For the completed cohort and verification, see the [final ECG data validation report](../../preprocessing/FINAL_ECG_DATA_VALIDATION_REPORT.md) and the [final dataset handoff](../mit-bih/ECG_DATA_HANDOFF_FOR_ANNA.md).


**Status at checkpoint B: the S3 download stopped because of DNS and the export was incomplete.** After approval, three attempts to fetch `records100/00000/00004_lr.hea` returned `URLError: [Errno -2] Name or service not known`. A separate curl request reported `Could not resolve host: physionet-open.s3.amazonaws.com`. This was a network failure and did not establish that the ECG was missing or corrupt.

- New complete records taken in this test: **0**. Eight pilot records remain locally; pipeline in the ascending order of ecg_id reached three of them before the first attempt to download a new one.
- Correctly processed and exported actual records: **3**, ecg_id **1, 2, 3**, from **3 patients**.
- Download attempt errors: **1** (ecg_id 4, DNS). Not yet tested: **19601**. Total exports remain until completion **19602** ECG.
- No selected record was excluded or replaced. The cohort remained **19605 ECGs / 17223 patients**. The report found no clinical or structural inconsistencies in the three records it could read. The remaining waveform availability and validity were unverified.

| Rhythm | Partial export at checkpoint B | Target cohort |
| --- | ---: | ---: |
| SR | 2 | 16687 |
| AFIB | 0 | 1484 |
| STACH | 0 | 805 |
| SBRAD | 1 | 629 |

These partial numbers are not the final distribution of the full dataset and do not justify training.

## Progress and integrity retained

Output: `data/processed/ptbxl_rhythm_v1/recordings/00001_rhythm.npz`, `00002_rhythm.npz`, `00003_rhythm.npz`. Each has a float32 X `[12,1000]`, scalar y int64, original ecg_id/patient_id/strat_fold, SCP, lead names, 100 Hz and configuration. The logical variant of the current partial X: `[3,12,1000]`.

The checkpoint B run and CSVs are in `data/processed/ptbxl_rhythm_v1/runs/4760b72c29934d1ab406cf7b9ded933a`. Its manifest is `data/processed/ptbxl_rhythm_v1/runs/4760b72c29934d1ab406cf7b9ded933a/PTBXL_DOWNLOAD_MANIFEST.json`. All **19605** selected IDs are marked exported, failed or not_attempted. The saved [`PTBXL_DOWNLOAD_MANIFEST.json`](../../../results/dataset_audits/ptb-xl/PTBXL_DOWNLOAD_MANIFEST.json) and companion CSVs now under results/dataset_audits/ptb-xl document checkpoint A.

Independent SHA-256 checks of the three exports and their sources passed, as did a comparison of full metadata rows, labels, folds and recomputed X. Class and fold tables were compared with the NPZ files. Normalization remains Z-score per recording and lead after order 4 zero-phase Butterworth filtering at 0.5/45 Hz with the notch disabled. The phase 13 configuration was preserved. Dataset identity binds the metadata, cohort and code hashes.

The phase 14 code received control of the CLI stop after the first exhausted error and the public distinction failed/not_attempted; no numerical preprocessing or phase modules 10–13 were changed. The stop test checks the progress record and slows the locks. Previous MIT-BIH data, pilot, CSV source and phase 10–13 reports are preserved. SHA256 151 previous files were tested (only permitted phase 14 files and two indicated reports were changed) and 676 MIT-BIH source files were compatible with phase 10. Copies of both reports prior to the update were preserved in checkpoint B directory.

## Tests and reproduction

`.venv/bin/python -m pytest`: **465 passed**, 0 failed, 0 skipped, 110.10 s; 222 deprecation warnings WFDB/pandas. Test result does not mean validation of undownloaded waveforms. Logs and independent controls: `results/preprocessing/phase14_checkpoint_b/` (`execution.log`, `pytest.log`, `export_integrity.json`, `verified_exports.csv`, `final_verification.json`).

After restoring DNS/HTTPS access to S3, in the VS Code terminal from the project directory:

```bash
cd ~/Pulpit/ECG-APP
.venv/bin/python -m src.ptbxl_bulk --execute --approve-bulk
.venv/bin/python -m pytest
```

The operator had approved this execution. The command keeps the dataset directory, verifies existing NPZs without overwriting and resumes temporary files. It released the locks from the attempt. Each subsequent attempt writes its own run directory. Verify `status == "complete"`, 19605 successful recordings, 17223 patients, the four class counts and all output hashes in the completed run. Validation failures stop the CLI without changing selection rules.

Checkpoint B introduced no training, splits, balancing, Streamlit changes or phase 15 work. The obstacle at the time was DNS resolution for S3.

---

## Historical checkpoint A report

### Phase 14 — checkpoint A: full pipeline PTB-XL prepared, without bulk download

Status: ** looks forward to Magdalena's express consent to checkpoint B**. No bulk download or full export has been started. No target `data/processed/ptbxl_rhythm_v1/` has been created.

## Verified numbers

The independent reconstruction from local CSVs matched the existing phase 12 audit: **19605 ECGs / 17223 patients**, 12 recognized rhythm codes, and SR=16687, AFIB=1484, STACH=805, SBRAD=629. The cohort retained original SCP codes, identifiers and folds, without likelihood or quality thresholds or assigning missing labels to SR.

Required files: **39210** (.hea + .dat), only records100 from filename_lr tracks. Locally read the WFDB and verified eight pairs of pilots (**16 files**), without overwriting. Remains **39194 files** outside verified pairs. Newly downloaded in phase 14: **0**. Full export: **0**. This is not a completed dataset report.

All 18869 patients in the source metadata had one consistent strat_fold. The cohort preserves those folds. The audit CSVs give record and patient counts per class and fold. At checkpoint A, exported=0 meant that full export had not run. The verified pilot remained available.

## Storage and transfer

- The .dat files of full cohort: 470520000 bytes, contract result 1000×12×2 bytes (confirmed for local pilot).
- Part of .dat outside verified pairs: **470328000 bytes** (approximately 470.33 MB). Another file format will be reported as an error, it will not be cut.
- Accurate total transfer with headers: **unknown**. No 39210 HEAD requests or remote listing were executed.
- Uncompressed X: 941040000 bytes, y: 156840 bytes. Compression rate, JSON/NPZ charge, filesystem blocks, and staging site are not exactly known. Known budget components: 1411524840 bytes (~1,412 GB); this is not a total requirement or an upper limit.
- Available during the dry-run: **379015442432 bytes** (~379.02 GB / 352.99 GiB). No local capacity lock for known ingredients has been detected. Disk status should be checked again before checkpoint B.

## Implementation and reproduction

The new independent module `src/ptbxl_bulk.py`, tests `tests/test_ptbxl_bulk.py`. The module reuses the existing WFDB reading, filtering, normalization and format of a single NPZ. It does not modify previous modules or configurations. The dataset version of ptbxl-rhythm-v1 has a separate rule of full cohort; the digital processing version remains identical to phase 13.

Dry-run without network and without write effects outside the openly selected new report:

```bash
cd ~/Pulpit/ECG-APP
.venv/bin/python -m src.ptbxl_bulk
# Optionally, a report under a NEW path:
.venv/bin/python -m src.ptbxl_bulk --dry-run-report results/preprocessing/phase14_checkpoint_a/dry_run_second.json
.venv/bin/python -m pytest
```

**Only after express consent of the user** (not made on checkpoint A):

```bash
.venv/bin/python -m src.ptbxl_bulk --execute --approve-bulk
```

The same command resumes full operation. The flag is an open confirmation of the operator; the code does not interpret the launch itself as consent. No flag blocks execution. Endpoint https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/ was indicated by the user after a successful pilot; its current availability was not tested on checkpoint A.

## Downloads, failures and resumption

Only pairs of selected cohorts are downloaded. Original files are never overwritten. Each existing pair must pass the WFDB validation before missing the download. Resume uses `.part` files in `data/ptbxl/.phase14_staging/`, HTTP Range and Content-Range control; if the server ignores Range, only the temporary file starts again. Content-Length, expected data size and limit on header size are checked. Trials: 3, timeout 30 s for socket operation, exponential backoff 1/2 s (general limit 30 s). It does not require an AWS CLI or certification.

The complete pair of staging must pass the validation of the header, ecg_id, 12 channels, 100 Hz, 1000 samples, order, mV, calibration, checksum and finite values. Only then does the atomic installation without overwriting (`os.link`) on the same filesystem. `.part` to the completed staging file passes atomicly (`os.replace`). These are only operations on files managed by the new downloader. If the interruption occurs between header and data installation, the next run ends the pair after revalidation.

The run did not retrieve a trusted list of server SHA-256 hashes. we save local SHA256 and check the totals of WFDB channels (non-cryptographic). HTTP Range does not in itself provide the invariability of the remote object; the full pair is checked before publication. We do not claim that these checks prove the clinical correctness of the label.

Network failure: leave staging and restart when connection is restored. A file with a mistaken checksum, incorrect format or existing damaged original: check the specified path and after the informed decision of the operator move it to quarantine; the program does not remove or replace it automatically. Unsolved error remains manifest in the manifest. The lock prevents simultaneous runs; after a hard break, the operator must first ensure that the process is not working, before permanently removing `.run.lock` or `.download.lock`. Do not run parallel independent downloaders in the same folders.

## Exports and manifests

Each exported record holds float32 `[12,1000]`, int64 y and associated metadata. Processing uses a bounded amount of memory per recording. A run appends to `runs/<run_id>/events.jsonl` after each record. It writes its own manifest, two CSVs and Markdown report at completion. Earlier run artifacts remain intact. If interrupted, the JSONL log preserves progress and a later run rechecks the full inventory. The run directory contains its own manifest (`runs/<run_id>/PTBXL_DOWNLOAD_MANIFEST.json`) and report (`runs/<run_id>/PTBXL_FULL_EXPORT_REPORT.md`) alongside the CSVs.

`dataset_identity.json` binds the cohort, metadata, exact configuration and code hashes. A changed identity requires a new version directory. Exported NPZs are immutable. Resumption reads the source, recomputes the record and compares **all fields** against the existing NPZ. The manifest records readback and SHA256 results. Records remain sorted by ecg_id and the final N counts actual successful records. Interrupted runs can leave unpublished temporary NPZs in `.pending` for manual review.

The archived CSVs and manifest under results/dataset_audits/ptb-xl document checkpoint A. Checkpoint B wrote its own run directory and preserved checkpoint A. See [`PTBXL_DATASET_FOR_ANNA.md`](PTBXL_DATASET_FOR_ANNA.md) for the data interface. Git ignores the large processed outputs, original waveforms and staging files. See `.gitignore` for the excluded paths.

## Checks and phase scope

The actual validation was carried out for eight existing waveform pilots, not for other records. Controlled synthetic fixtures test HTTP, failures, resume and export; they are not proof of the correctness of uncollected clinical data. No splits, balances, models, training, evaluation or Streamlit were introduced. Full test results and behavior of previous files will be stored in `results/preprocessing/phase14_checkpoint_a/final_verification.json`.

Sources: actual local CSV and phase reports 12–13; [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/); public S3 used in the pilot. The earlier phase 14 plan retains historical information about the DNS lock; has been deliberately intact. The new report is based on the existing successful manifesto `phase13_ptbxl_pilot_verified`.

The historical test session recorded **464 passed**, 0 failed, 0 skipped in 103.48 s, with 219 WFDB/pandas deprecation warnings. Phase 14 added 26 tests. SHA-256 checks confirmed preservation of 143 earlier files and agreement for 676 MIT-BIH source files from phase 10. Checkpoint A did not create the full export or download staging directory. The added `data/ptbxl/.gitignore` excludes waveforms and staging while allowing versioned metadata.
