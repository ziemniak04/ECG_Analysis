# Final ECG dataset handoff

**Both complete exports were verified.** MIT-BIH heartbeat classification and PTB-XL rhythm classification use separate inputs, label indices and patient identifiers. This handoff documents data preparation and integrity. Model performance and clinical utility were outside the scope.

## Locations and representation

Paths are relative to the project root. The examples use `.venv/bin/python`.

| Dataset | Location and manifest | Logical X | y | Sampling rate |
|---|---|---|---|---|
| MIT-BIH heartbeat | `data/processed/ecg_dataset_v1/`, `dataset_metadata.json` | float32 `[109452,2,252]` | int64 `[109452]` | 360 Hz |
| PTB-XL rhythm | `data/processed/ptbxl_rhythm_v1/`, `runs/90b449bf54b649509519747f417b9e5e/PTBXL_DOWNLOAD_MANIFEST.json` | float32 `[19605,12,1000]` | int64 `[19605]` | 100 Hz |

MIT-BIH stores 48 shards as `recordings/<record_id>.npz`, each with shape `[n,2,252]`. PTB-XL stores 19,605 individual `recordings/<ecg_id:05d>_rhythm.npz` files, each with shape `[12,1000]` and a scalar label. Load one shard or record at a time. Compressed NPZ files are decompressed on read and cannot be efficiently memory-mapped. Both loaders use `allow_pickle=False`.

**The specified PTB-XL run is complete:** 19,605 successful records from 17,223 patients, with zero failed or unattempted records. The earlier run `4760b72c29934d1ab406cf7b9ded933a`, the checkpoint A manifest and the DNS reports are retained as historical artifacts.

## Labels

MIT-BIH uses five AAMI-style heartbeat classes.

| Index | Class | Beats | Share |
|---|---|---:|---:|
| 0 | N | 90594 | 82.771% |
| 1 | S | 2781 | 2.541% |
| 2 | V | 7235 | 6.610% |
| 3 | F | 802 | 0.733% |
| 4 | Q | 8040 | 7.346% |

The `mitdb-aami-style-v1` mapping is N ← N,L,R,e,j; S ← A,a,J,S; V ← V,E; F ← F; Q ← /,f,Q. N includes some conduction abnormalities. Q includes paced, fusion and unknown beats. Original symbols, positions and annotation indices remain available. Each window uses the expert position: 90 samples before it and 162 from it, or `[p-90,p+162)`. The original export omitted incomplete windows and did not detect new R-peaks.

PTB-XL requires exactly one of all 12 rhythm codes, and it must be one of the four targets. Other SCP codes and likelihoods are retained. Missing codes do not imply SR, and zero likelihood can indicate unknown confidence. The cohort does not resolve overlapping rhythms by priority or likelihood.

| Index | Rhythm | Recordings | Patients per class | Recording share |
|---|---|---:|---:|---:|
| 0 | SR | 16687 | 14986 | 85.116% |
| 1 | AFIB | 1484 | 1220 | 7.569% |
| 2 | STACH | 805 | 763 | 4.106% |
| 3 | SBRAD | 629 | 608 | 3.208% |

SR denotes sinus rhythm, AFIB atrial fibrillation, STACH sinus tachycardia, and SBRAD sinus bradycardia. SR alone does not establish a normal diagnostic ECG or a healthy patient. A rhythm label applies to the whole 10-second recording and does not establish that every sample belongs to that rhythm. Patients can have different rhythms in separate recordings, so class-specific patient counts can exceed the 17,223 unique patients when summed. PAC/PVC and AAMI beat classes describe different targets.

## Minimal loading and tensor conversion

```python
from pathlib import Path
import json
from src.prepare_dataset import load_record_shard
from src.ptbxl_rhythm import load_pilot_record

# MIT-BIH: one recording shard, multiple beats
mit_root = Path("data/processed/ecg_dataset_v1")
mit_manifest = json.loads((mit_root / "dataset_metadata.json").read_text())
beat = load_record_shard(mit_root / mit_manifest["shards"][0]["file"])
X_beat, y_beat = beat["X"], beat["y"]  # float32 [n,2,252], int64 [n]
patient_groups = beat["patient_groups"]

# PTB-XL: one 10-second record, add a batch dimension
rhythm_root = Path("data/processed/ptbxl_rhythm_v1")
run = rhythm_root / "runs/90b449bf54b649509519747f417b9e5e"
manifest = json.loads((run / "PTBXL_DOWNLOAD_MANIFEST.json").read_text())
assert manifest["status"] == "complete"
rhythm = load_pilot_record(rhythm_root / manifest["records"][0]["file"])
X_rhythm, y_rhythm = rhythm["X"][None, ...], rhythm["y"].reshape(1)
# float32 [1,12,1000], int64 [1]
patient_id, fold = int(rhythm["patient_id"]), int(rhythm["strat_fold"])
scp = json.loads(str(rhythm["original_scp_codes"]))
```

In an environment with PyTorch installed:

```python
import torch
X_beat_tensor, y_beat_tensor = torch.from_numpy(X_beat), torch.from_numpy(y_beat)
X_rhythm_tensor, y_rhythm_tensor = torch.from_numpy(X_rhythm), torch.from_numpy(y_rhythm)
```


The checked NumPy examples returned MIT-BIH shapes `[2271,2,252]` and `[2271]`, and PTB-XL shapes `[1,12,1000]` and `[1]`. PyTorch conversion was not run in the preprocessing environment. `from_numpy` shares memory with its input, so avoid mutating the loaded arrays through the tensors. The existing `load_pilot_record` validator also reads the full PTB-XL export.

## Metadata and patient separation

MIT-BIH preserves aligned `record_ids`, `patient_groups`, `annotation_positions`, `annotation_indices`, `original_symbols` and `annotation_aux_notes`. Channel names, sampling rate, classes and `preprocessing_config` are shard metadata. The 48 recordings form 47 dataset-level patient groups. Records 201 and 202 belong to the same group and must stay together. The remaining singleton groups follow the documented structure of the database.

PTB-XL preserves `ecg_id`, `patient_id`, `strat_fold`, `rhythm_code`, `original_scp_codes`, `original_metadata`, lead names, the 100 Hz sampling rate, source SHA-256 hashes, and `preprocessing_configuration` with fitted statistics. No patients crossed official folds in the metadata or export. The recommended split is folds 1–8 for training, 9 for validation and 10 for testing. The handoff preserves fold metadata and does not create new splits. Fold counts are in the completed run and phase 15 artifacts.

Keep all recordings and beats from each patient in the same split. Randomly splitting beats or windows can introduce patient leakage. Patient identifiers have separate namespaces in the two datasets, and identities were not matched across datasets.

## Preprocessing, leads and limitations

Both exports use fourth-order 0.5 Hz high-pass and 45 Hz low-pass Butterworth SOS filters, applied offline with zero phase. Settings are stored in the exports. PTB-XL uses no 50/60 Hz notch at 100 Hz, where Nyquist is 50 Hz. Phase 15 preserved those settings.

Z-score statistics are independent per channel and computed after filtering. MIT-BIH uses the full recording before segmentation, and PTB-XL uses the full 10-second recording. Full-record normalization can use samples after the current beat, so it is offline and non-causal. New data require the same window context and operation order. Normalization removes the amplitude scale and is sensitive to artifacts. Filtering changes bandwidth and morphology and can introduce boundary effects. Valid shapes and finite values cannot establish clinical quality. Any global normalization would require a separately approved data version and parameters fitted only on training data.

PTB-XL uses I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5 and V6 in that order. Original units are mV and the normalized output is dimensionless. MIT-BIH retains its two original channels, so the same index can identify different leads across recordings, such as MLII/V1 or V5/MLII. See `lead_configuration.csv` and the shard metadata. Long ambulatory MIT-BIH recordings and 10-second resting PTB-XL ECGs also differ in recording context.

## Class imbalance

N and SR dominate. The smallest classes are F with 802 beats and SBRAD with 629 recordings from 608 patients. Global class counts describe the exports. Consider weights, sampling or augmentation only within the patient-separated training set. Preserve the validation and test distributions. Duplicating examples does not increase patient diversity. Accuracy alone can conceal poor performance on rare classes. The handoff did not calculate model metrics.

## Reproduction and verification

All 19,605 PTB-XL files and 48 MIT-BIH shards passed loader, dtype, shape, finite-value, ID, label and checksum checks. The audit also verified 39,210 PTB-XL and 676 MIT-BIH source files. See the [final data validation report](../../preprocessing/FINAL_ECG_DATA_VALIDATION_REPORT.md), `results/preprocessing/phase15_final_validation/dataset_validation.json` and `verified_export_checksums.csv`. Saved code hashes matched the modules at audit time.

To repeat verification without downloading or preprocessing:

```bash
cd ~/Pulpit/ECG-APP
.venv/bin/python -m src.prepare_dataset --verify-only
PYTHONPATH=. .venv/bin/python results/preprocessing/phase15_final_validation/loading_examples.py
.venv/bin/python -m pytest -ra
```

The full audit writes new artifacts exclusively in its own directory. To repeat it, use a fresh audit directory so existing results stay intact. The verifier can check the complete exports without running the exporter or downloader.

The phase 15 suite recorded **465 passed and 222 warnings**. WFDB triggered all warnings through deprecated pandas calls. Environment: WFDB 4.3.1, pandas 3.1.0, NumPy 2.5.4, SciPy 1.18.1 and pytest 9.2.0. Repeat validation after dependency changes. Modeling, training, evaluation, application development and split creation were outside this historical phase.
