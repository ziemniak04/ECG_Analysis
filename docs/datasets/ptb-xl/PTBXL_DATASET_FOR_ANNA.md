# PTB-XL dataset handoff and historical checkpoint

> **Historical status.** Checkpoint B exported 3 verified recordings before a DNS error. The later complete run exported 19,605 recordings. For the completed cohort and verification, see the [final ECG data validation report](../../preprocessing/FINAL_ECG_DATA_VALIDATION_REPORT.md) and the [final dataset handoff](../mit-bih/ECG_DATA_HANDOFF_FOR_ANNA.md).


**Checkpoint B ended with an incomplete export.** The approved S3 download stopped on a DNS error. At that checkpoint, `data/processed/ptbxl_rhythm_v1/recordings/` contained three verified NPZs for ECG IDs 1, 2 and 3. The partial counts were SR=2, AFIB=0, STACH=0 and SBRAD=1, from 3 patients. The partial export was not suitable for designing splits.

The historical manifest at `data/processed/ptbxl_rhythm_v1/runs/4760b72c29934d1ab406cf7b9ded933a/PTBXL_DOWNLOAD_MANIFEST.json` records status incomplete: 3 exported, 1 failed (ECG 4, DNS), and 19601 not_attempted. The error indicates an access failure. The target cohort was 19605 ECGs from 17223 patients, with SR 16687, AFIB 1484, STACH 805 and SBRAD 629. No records were arbitrarily excluded or replaced.

The phase preserved parameters, mapping, IDs, original SCP codes and official folds. SHA-256, metadata alignment, CSV counts and recomputed X were verified for the three exports. The pilot and MIT-BIH were preserved. The historical suite recorded **465 passed**. Synthetic tests exercised the code and did not verify undownloaded waveforms.

The checkpoint B procedure resumed the run after network access returned, from the project directory:

```bash
.venv/bin/python -m src.ptbxl_bulk --execute --approve-bulk
```

The resumption command checks existing exports without overwriting them and writes a separate run. For readback, use the completed manifest, confirm its complete status and check the counts and hashes. The archived checkpoint A manifest records planning and pilot evidence. The readback example below requires a completed export.

Details of the failure and progress: [`PTBXL_FULL_EXPORT_REPORT.md`](PTBXL_FULL_EXPORT_REPORT.md). The contract below remains unchanged; an earlier description of the checkpoint A status is historical.

---

## Data interface

At checkpoint A, the implementation was ready for controlled execution and the bulk export had yet to run. The pilot and MIT-BIH remained separate. Use the completed phase 14 run for the readback example.

## Data contract

Target directory: `data/processed/ptbxl_rhythm_v1/`. The exporter produces one `recordings/<ecg_id:05d>_rhythm.npz` per valid recording. The logical float32 X has shape `[N,12,1000]` with 12 standard leads, 10 seconds and 100 Hz. Each shard holds X of shape `[12,1000]` and a scalar int64 y. Mapping: **SR=0, AFIB=1, STACH=2, SBRAD=3**. SR labels sinus rhythm and does not imply a healthy ECG or NORM. STACH and SBRAD are sinus rhythms and do not cover every tachycardia or bradycardia.

Channel order is I, II, III, AVR, AVL, AVF, V1, V2, V3, V4, V5, V6. The adapter verifies the recorded order and mV units. It preserves lead names, order and units. Z-score outputs are dimensionless.

Export retains `ecg_id`, `patient_id`, `strat_fold`, `rhythm_code`, `original_scp_codes` (JSON), `original_metadata` (JSON with raw SCP cell, all codes, likelihood and quality), `channel_names`, `class_names`, `sampling_frequency`, `preprocessing_configuration` and `source_hashes`. JSON is stored as Unicode, without pickle. patient_id comes from CSV, rather than independent identification of the patient by the header.

Cohort: exactly one code out of all 12 recognized rhythm codes and must belong to four goals. A missing rhythm code does not imply SR. We do not select the label priority or the largest likelihood; zero may mean unknown certainty. Other diagnoses can still coexist. The exclusion of overlapping rhythms limits representativeness.

## Configuration and limitations

The export reuses the validated phase 13 settings: fourth-order (order 4) Butterworth high-pass 0.5 Hz and low-pass 45 Hz, applied offline as zero-phase SOS. The notch is disabled because 50/60 Hz is at or above Nyquist with fs=100 Hz. After filtering, Z-score is computed per lead over each complete recording using ddof=0 and epsilon=1e-8. Fitted statistics are saved. It fits no shared parameters across folds. Future recordings need the same full-window procedure. Normalization is non-causal, removes the absolute amplitude scale and is sensitive to artifacts. Boundary effects and the proximity of the cutoff to Nyquist remain limitations.

Dataset identity records the unchanged configuration of the remote control as a processing version and a separate full cohort rule. The `selection_rule` field inside the original configuration describes the origin of the remote control; the full selection is defined in `cohort_selection_rule` manifesto rather than the two-by-class rule.

## Read after export

Each run creates a separate `runs/<run_id>/PTBXL_DOWNLOAD_MANIFEST.json`, CSV and report. Show a specific verified run; do not randomly select a incomplete attempt. Do not load all records into RAM and don't assume N=19605 if the manifest reports errors.

```python
import json
from pathlib import Path
from src.ptbxl_rhythm import load_pilot_record

root = Path('data/processed/ptbxl_rhythm_v1')
run = root / 'runs' / '90b449bf54b649509519747f417b9e5e'
manifest = json.loads((run / 'PTBXL_DOWNLOAD_MANIFEST.json').read_text())
assert manifest['status'] == 'complete'  # review failures before accepting a partial export
for row in manifest['records']:  # deterministic ascending ecg_id
    if row['status'] not in ('exported', 'validated_existing_export'):
        continue
    record = load_pilot_record(root / row['file'])
    X, y = record['X'], record['y']  # float32 [12,1000], scalar int64
    patient_id = int(record['patient_id'])
    fold = int(record['strat_fold'])
    original_scp = json.loads(str(record['original_scp_codes']))
    # Anna can convert each contiguous NumPy array with torch.from_numpy(X).
    # A batch of B such arrays has [B,12,1000]; no model is implemented here.
    break
```

`load_pilot_record` is a re-used validator of the single write format, also used in full export; the function name does not mean that it only loads the first eight ECGs.

## Patients, Folds and Class Distribution

We maintain official `strat_fold` values. It has been verified that the patient does not occur in several folds. Official recommendation 1–8 training, 9 validation, 10 test is information for Anna; this module does not create splits. It is necessary to maintain patient separation when selecting records. Balance, weights and global statistics are allowed to be determined only from training after the determination of the division; not from the entire schedule table.

Selected cohort: SR 16687 / 14986 patients; AFIB 1484 / 1220; STACH 805 / 763; SBRAD 629 / 608. A total of 19605 ECG / 17223 patients. The sum of patients per class is not a number of unique people: the same person can have different rhythms in different ECGs. SR dominates, rare classes have fewer diverse patients. CSV files clearly separate selected from exported; on checkpoint A exported=0, because the pilot is not a full export. After performing, use a specific run CSV, taking into account actual failures.

MIT-BIH classifies AAMI single hits, 2 channels / 252 samples / 360 Hz. PTB-XL classifies the named rhythm of the entire short write, 12 channels / 1000 samples / 100 Hz. Do not combine X or y of these two tasks into one set. No modeling, evaluation or Streamlit has been done.

Sources: existing phase reports 12–13 and local CSV PTB-XL 1.0.3. [Official Documentation](https://physionet.org/content/ptb-xl/1.0.3/). Public download endpoint indicated and used in remote control: https://physionet-open.s3.amazonaws.com/ptb-xl/1.0.3/ . Network availability is not checked by Dry-run.
