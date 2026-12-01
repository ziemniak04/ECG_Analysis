# Final MIT-BIH heartbeat classification export (phase 10)

The complete existing export was verified again with its data files preserved.
The export is stored in `data/processed/ecg_dataset_v1/`.

## Export summary

- 48 recordings and 47 MIT-BIH patient groups.
- 109,452 complete mapped segments. The logical input array `X` has shape
  `[109452, 2, 252]` and dtype float32. Labels `y` use int64.
- Class counts match phase 9 exactly: N 90,594, S 2,781, V 7,235, F 802 and Q 8,040.
- The export contains 48 NPZ shards, `dataset_metadata.json`,
  `patient_groups.json`, `class_distribution.csv` and `lead_configuration.csv`.
- All shards can be loaded without pickle. Array axes and per-beat metadata agree.
- The existing workflow applies per-recording Z-score after filtering and before
  segmentation. Statistics are fitted independently for each recording.

## Source and patient-group verification

The [PhysioNet documentation](https://physionet.org/content/mitdb/1.0.0/) identifies
48 recordings from 47 people and states that records 201 and 202 share a patient.
The [group mapping](../../../metadata/patient_groups.json) keeps these two records
together. The remaining records are singletons based on the documented totals
and the identified duplicate. Group tokens identify dataset groups. Relationships
outside MIT-BIH are unknown.

A second `--verify-only` run checked every shard, class counts, original
annotation positions and symbols, channels in the WFDB headers, and SHA-256
checksums for **676 source files**. The code hashes matched the export manifest.
Source data and exported data were preserved.

## Tests

The historical run of `.venv/bin/python -m pytest` recorded **342 passed** in
64.10 seconds, with 132 warnings from WFDB's use of pandas. It included 321
earlier tests and 21 export tests covering deterministic export, existing-file
protection, dtypes, shapes, labels, all shards, lead configurations and the
shared 201/202 group.

The readback example for record 100 returned float32 `X` with shape
`(2271, 2, 252)` and int64 `y` with shape `(2271,)`. See the
[dataset guide](DATASET_FOR_ANNA.md) for additional readback instructions.

## Files and scope

The verification reused the existing implementation in
`src/prepare_dataset.py`, tests in `tests/test_prepare_dataset.py`, patient
mapping and export. The phase updated the dataset guide and preprocessing guide
and recorded this report. The phase preserved preprocessing code and settings
and did not regenerate the full dataset.

The export stores original annotation symbols in `original_symbols`, the
preprocessing and segmentation settings in `preprocessing_config`, and the
mapping version in `mapping_version`.

From the repository root:

```python
from src.prepare_dataset import load_record_shard

data = load_record_shard("data/processed/ecg_dataset_v1/recordings/100.npz")
X, y = data["X"], data["y"]
record_ids = data["record_ids"]
patient_groups = data["patient_groups"]
```

## Limitations

The export preserves the original lead names and order. The same channel index
can refer to different leads across recordings. Offline normalization requires
a compatible procedure for new inputs. Noise, boundary effects and substantial
class imbalance remain. The data describe beat labels and cannot establish a
rhythm or patient diagnosis.

This historical phase covered MIT-BIH beats and five AAMI-style groups.
Rhythm classification and PTB-XL require a separate data contract. Splitting,
balancing, modeling, training, evaluation and Streamlit were outside the phase.
