# Dataset ECG for Anna — Post-phase 10 transfer

The verified export is in `data/processed/ecg_dataset_v1/` relative to the project root `~/Pulpit/ECG-APP`. It includes 48 local recordings, **109452 segments**, 47 patient groups, two channels and 252 samples per segment. Model training and validation were outside the scope of this handoff. The segments are sampled at 360 Hz. The export has its original class distribution and has no built-in train, validation or test split.

## File layout and memory

```text
data/processed/ecg_dataset_v1/
├── recordings/
│   ├── 100.npz
│   ├── 101.npz
│   └── ... 48 files, one per recording
├── dataset_metadata.json
├── patient_groups.json
├── class_distribution.csv
└── lead_configuration.csv
```

The export uses one NPZ shard per recording to limit memory use during export and readback. The complete export is approximately 186.46 MiB, and the uncompressed logical X array is approximately 210.43 MiB. Compressed NPZ does not support efficient memory mapping. Load and decompress one shard at a time. Global order follows ascending record ID and original annotation order. Logical X has shape `[109452, 2, 252]` and each shard has shape `[beats_in_recording, 2, 252]`.

The exporter writes `dataset_metadata.json` last. Its `status="complete"` marks a finished export. A partial or failed directory without the manifest is incomplete. Existing directories are protected.

## Working Python Reading Example

Start from the project directory by selecting the `.venv/bin/python` interpreter:

```python
from pathlib import Path
import json
import numpy as np
from src.prepare_dataset import load_record_shard

root = Path("data/processed/ecg_dataset_v1")
metadata = json.loads((root / "dataset_metadata.json").read_text())
assert metadata["segment_count"] == 109452

entry = metadata["shards"][0]
    data = load_record_shard(root / entry["file"])  # validated readback, allow_pickle=False
X = data["X"]                         # float32, [2271, 2, 252] for 100
Y = data["y"]                         # int64, [2271]
record_ids = data["record_ids"]
patient_groups = data["patient_groups"]
channel_names = data["channel_names"]
config = json.loads(str(data["preprocessing_config"]))
print(X.shape, X.dtype, Y.shape, Y.dtype)
print(channel_names, np.unique(patient_groups))
print(metadata["class_names"])
```

The standard NumPy also suffices: `with np.load(path, allow_pickle=False) as f: X = f["X"]; y = f["y"]`. Each shard is self-described. For iteration without merging:

```python
for entry in metadata["shards"]:
    data = load_record_shard(root / entry["file"])
    X, y = data["X"], data["y"]
    # This is where Anna can transfer the arrays to her own data interface.
    # Modeling, training, splitting and inference are outside this example.
```

In an environment with PyTorch, use `torch.from_numpy(X)` and `torch.from_numpy(y)` without changing the axes. Names and IDs remain Unicode metadata. The tensors share storage with the arrays, so avoid mutating the inputs. In particular, `from_numpy` shares memory with its source. The preprocessing project does not require PyTorch.

## Fields of each NPZ file

| Field | Type and shape | Meaning |
| --- | --- | --- |
| X | float32 `[n, 2, 252]` | ECG after filtration and Z-score, dimensionless amplitude |
| y | int64 `[n]` | Class indices 0–4 |
| record_ids | Unicode `[n]` | Original three-digit source ID of the video |
| patient_groups | Unicode `[n]` | Verified groups of persons within MIT-BIH |
| annotation_positions | int64 `[n]` | Original expert sample indexes in the recording |
| original_symbols | Unicode `[n]` | Original WFDB symbols, with letter size distinction |
| annotation_indices | int64 `[n]` | Indices in the original .atr annotation array |
| annotation_aux_notes | Unicode `[n]` | Original auxiliary annotation notes |
| class_names | Unicode `[5]` | N, S, V, F, Q in the order of indices |
| sampling_frequency | float scalar | Original 360 Hz, without resampling |
| channel_names | Unicode `[2]` | Names in the original order of the header, common to a given Shard |
| preprocessing_config | Unicode JSON scalar | Filter and normalization settings and statistics, segmentation window, mapping and versions |

Only fields per impact have the first dimension n; class_names, fs, channel_names and config are metadata of the entire recording. The manifesto contains all the hardy, numbers, groups, channels, SHA-256 and versions of libraries and code.

## Labels and numbers

| Index | Class | MIT-BIH symbols | Count |
| --- | --- | --- | ---: |
| 0 | N | N, L, R, e, j | 90594 |
| 1 | S | A, a, J, S | 2781 |
| 2 | V | V, E | 7235 |
| 3 | F | F | 802 |
| 4 | Q | /, f, Q | 8040 |

This is exactly the numbers from phase 9. Mapping `mitdb-aami-style-v1` is saved in configuration. N does not mean only healthy patient; Q also includes stimulated impacts. There are no labels -1 in the final export. Unknown symbol causes error instead of silent assignment. No missing segments were invented. 112647 ads = 109452 complete windows + 3153 fails + 42 incomplete boundary windows.

## Patient groups: what is verified and what does the identifier mean?

Sources: [official PhysioNet card](https://physionet.org/content/mitdb/1.0.0/) and [original MIT-BIH description](https://archive.physionet.org/physiobank/database/html/mitdbdir/intro.htm). They document 48 recordings from 47 people and a joint patient of 201/202. records.

- 201 and 202 share a common token **`mitdb_group_201_202`**, based on an openly described account.
- The remaining records receive separate tokens `mitdb_group_<record_id>`. Their separateness is due to the number of people described and the sole repetition 201/202, with one patient in the recording; it does not come from the imaginary list of actual IDs of people.
- Tokens are technical identifiers of dataset groups, not real patient identifiers. We do not know the names or links to other bases. Singletons have open `relationship_basis="distinct_by_documented_cardinality"`, pair — `explicit_same_subject_201_202`.

A clear map with origin and scope of certainty is in the Versjonal `metadata/patient_groups.json` and identical copy in the export. There are 47 groups in total. The grouping is ready for use by Anna, but ** no split was created**.

Anna must share the data according to patient_groups so that the windows of the same person do not appear on both sides of the division. 201 and 202 must remain together. Random division of the impact itself, which may additionally occur on each other, threatens to leakage. The choice of division and validation belongs to Anna. Earlier phase reports 7–9 with unresolved groups document the former state; final export uses a new open map.

## Preprocessing and normalization

The sequence has not been amended:

1. WFDB reads the local .hea/.dat files and expert .atr annotations.
2. Butterworth SOS high-pass 0.5 Hz, then low-pass 45 Hz, order 4; two-way zero-phase filtration; note disabled.
3. Z-score full recording **alone for each channel**, after filtering, before cutting windows; population std ddof=0, epsilon 1e-8; channels almost constant zeroed according to the current policy.
4. The `[annotation-90, annotation+162)` window contains 252 samples and the annotation is at index 90. The 0.25/0.45 s durations are rounded independently using floor(t*fs+0.5). No new peaks are detected and incomplete windows are omitted.
5. Previous map of AAMI-style, metadata behaviour, only at the end of the conversion X from float64 to float32.

The exact parameters and numbered mean/std (offset/scale) are in the `preprocessing_config` of each NPZ. The `ECGNormalizer` class already allows the playback of the parameters from the dictionary; no intervention model has been added.

**Per-recording** means that each recording determines its average and scale independently. There are no common parameters from the combined training and test. However, it uses all available records, also future samples: the procedure is offline and does not correspond to the prediction in real time from a short window. With new full recordings, you have to consistently use the same preprocessing, with the new statistics of this recording. For playback of the already processed record you need to use the saved parameters and the same filtering context.

**Global training-only** is another strategy: common parameters tailored only to training patients and then frozen for new data. Depending on Anna's future split. This fit has not been performed and both strategies should not be mixed without re-, open data preparation. Changing the entry policy is an integration decision with Anna. Normalization per channel removes the absolute mV scale and the amplitude relationships between channels; this is not dataset for diagnostic measurements of amplitude.

## Channel audit — important limitation of CNN entry

| Original channel order | Number of recordings |
| --- | ---: |
| MLII, V1 | 40 |
| MLII, V5 | 2 |
| V5, V2 | 2 |
| MLII, V2 | 2 |
| V5, MLII | 1 |
| MLII, V4 | 1 |

Exceptions to MLII/V1 are 100 and 123 (MLII/V5), 102 and 104 (V5/V2), 103 and 117 (MLII/V2), **114 (V5/MLII)** and 124 (MLII/V4). The export retains names and order from the headers. The loader and model must respect the lead metadata. See `lead_configuration.csv`, the manifest and the shard metadata. The two channels are not anatomically equivalent across all recordings. No lead harmonization or renaming was performed. The source documentation also notes possible analog inter-channel skew. Annotation positions were not shifted to compensate for it.

## Imbalance and tasks of Anna

N dominates, and F is less than 1% of windows. Global proportions are not training weights. Anna should first determine patient-separated split, check class coverage in training and then, if necessary, use the 9th phase tools. Validation and testing should not be balanced. Reproduction of beats does not increase the number of patients. Oversampling, undersampling, augmentation, weight selection or split formation have not been performed.

## Export verification and reproduction

```bash
cd ~/Pulpit/ECG-APP
# Existing exports: only check (without overwriting)
.venv/bin/python -m src.prepare_dataset --verify-only

# New Export — Enter NEW, non-existent directory
.venv/bin/python -m src.prepare_dataset \
  --output-dir data/processed/ecg_dataset_reproduced

.venv/bin/python -m pytest
```

Use `--data-dir` to specify another source directory. The default full export requires all 48 original recordings and the corresponding patient map. A mismatch with phase 9 counts stops the export instead of adding or removing records.

SHA-256 hashes of all 676 local source files, including ancillary files, were identical before and after preparation. The manifest also records NPZ and metadata checksums, code hashes, and Python and dependency versions. The `verify-only` command independently checks every shard for finite values, dtypes, labels and groups, checks annotations and lead metadata against WFDB, and compares source hashes. Repeat numerical comparisons in the same software environment. Different library versions can yield small floating-point differences. Conversion to float32 is deliberate rounding.

The original base and exports are excluded by `.gitignore`. To Git you can add code, documentation and `metadata/patient_groups.json`, without large data.

## Known limitations

- The dataset uses expert annotations and fixed-length windows. Automatic detection, wave delineation and clinical evaluation are outside its scope.
- Some windows include fragments of adjacent hits, noise and artifacts; the complete shape of the window does not guarantee signal quality.
- Filtration can alter morphology and cause boundary effects; zero-phase is not causal.
- Q includes paced/fusion/unknown, N also includes some conduction disorders; these are not the patient's diagnosis.
- Stimulator recordings have been preserved, so you should not compare numbers directly with works using 44 records.
- Groups are verified only within this database, and singleton separation is inferred from documented numbers.
- Channels vary between records; no same semantics of the index 0/1. should be established
- The model, patient divisions, training, evaluation and application still belong exclusively to Anna.


## Export scope: MIT-BIH heartbeat classification

This export is intended exclusively for the classification of **single, expert-listed MIT-BIH beats** to N/S/V/F/Q. It does not contain the objectives of rhythm classification, PTB-XL labels or examples prepared from PTB-XL.

The planned rhythm classification will be a separate task: the rhythm label describes activity over time, is not identical to the type of single impact. Future PTB-XL support will require separate data contract and labels. Do not automatically transfer to it the current 252 samples, two channels, fs=360 Hz, AAM maps or groups of MIT-BIH people. We do not implement or preprocess these extensions now.

### Field names and names used in phase 10 specification

His keys have not been renamed to preserve the ready-to-go export:

- `original_annotation_symbols` from the specification are recorded as `original_symbols`;
- `preprocessing_configuration` is saved as JSON in `preprocessing_config`;
- `segmentation_configuration` is part of the same JSON: times requested, before_samples, after_samples, sequel_length, rounding, interval and bundary_policy;
- `label_mapping_version` is saved under the key `mapping_version` including JSON and in dataset_metadata.json.

All of this information is present; no filtering or recalculation of labels is needed. An example of an open reading under the names of the specification:

```python
import json
from src.prepare_dataset import load_record_shard

data = load_record_shard("data/processed/ecg_dataset_v1/recordings/100.npz")
X, y = data["X"], data["y"]
original_annotation_symbols = data["original_symbols"]
preprocessing_configuration = json.loads(str(data["preprocessing_config"]))
segmentation_configuration = {
    key: preprocessing_configuration[key]
    for key in ("before_seconds_requested", "after_seconds_requested", "before_samples",
                "after_samples", "sequence_length", "rounding", "interval", "boundary_policy")
}
label_mapping_version = preprocessing_configuration["mapping_version"]
```

The above section only reads data and metadata. It does not change format or implement the classification of rhythm, model, training, split or model inference.
