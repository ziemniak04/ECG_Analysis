# ECG Analysis — Deep Learning-Based ECG Classification and False Alarm Evaluation

ECG Analysis is a collaborative university project for studying how automated ECG classifiers identify heartbeats and rhythms, and where their predictions disagree with reference annotations. The pipeline prepares and validates ECG data, trains deep learning classifiers, and presents waveforms and predictions in Streamlit. A separate False Alarm Analysis layer compares eligible predictions with verified references.

The application is a research and educational prototype. It is not a certified medical device.

## Key features

- ECG filtering, per-lead normalization, annotation-aligned heartbeat segmentation, and validated dataset exports.
- Residual 1D-CNN classifiers for MIT-BIH heartbeats and PTB-XL rhythms, with an RR interval variant for MIT-BIH.
- Interactive waveform and prediction views, flagged-event navigation, model metrics, and CSV downloads where available.
- Reference-based evaluation of false-positive indications and detection coverage, with automated tests for the data pipeline, inference, and Streamlit integration.

## Datasets

| Dataset | Signal and prediction unit | Project labels |
| --- | --- | --- |
| MIT-BIH Arrhythmia Database | Two channels at 360 Hz. One 0.7-second window (252 samples) per beat. | AAMI-style groups **N** (normal group), **S** (supraventricular ectopic), **V** (ventricular ectopic), **F** (fusion), and **Q** (paced, paced-fusion, or unclassifiable beats in this mapping). |
| PTB-XL | Twelve leads at 100 Hz. One 10-second recording (1,000 samples per lead) per label. | **SR** (sinus rhythm), **AFIB** (atrial fibrillation), **STACH** (sinus tachycardia), and **SBRAD** (sinus bradycardia). |

**MIT-BIH.** Dataset preparation uses expert beat positions from WFDB `.atr` files as alignment points. The segment begins 90 samples before the reference position and ends 162 samples after it, with the right endpoint excluded. This places each beat at a consistent point in the model input. With continuous ECG input, the application detects and refines R-peak candidates before extracting windows. Training, validation, and test splits are assigned deterministically by patient group, with approximately 70/15/15 proportions for groups.

**PTB-XL.** The project selects recordings whose SCP metadata contains exactly one recognized rhythm code and whose code maps to one of the four supported classes. This cohort is a subset of PTB-XL. The local recordings listed in Streamlit depend on which files are present and are intended for demonstration. The model uses the dataset's patient-separated folds 1–8 for training, 9 for validation, and 10 for testing.

## Signal preprocessing

The default offline filter cascades a fourth-order 0.5 Hz Butterworth high-pass and a fourth-order 45 Hz Butterworth low-pass. Both stages use second-order sections and forward–backward zero-phase filtering. This attenuates slow drift and high-frequency content. The default pipeline leaves the optional notch filter disabled.

MIT-BIH normalization uses per-channel z-scores computed over the filtered recording before segmentation. PTB-XL preparation uses per-lead z-scores over each complete 10-second recording. For a longer PTB-XL-style input, the viewer classifies successive complete 10-second windows and applies normalization per window. Z-score scaling puts leads on a comparable numerical scale for the models. The dataset exporters write NumPy archives with labels and provenance. Validation checks cover waveform integrity, labels, and patient group or fold assignments.

## Deep learning models

| Checkpoint | Input | Output |
| --- | --- | --- |
| `mitbih.pt` | Two-channel beat window | One of five heartbeat classes |
| `mitbih_rr.pt` | Two-channel beat window plus standardized RR interval features | One of five heartbeat classes |
| `ptbxl.pt` | Twelve-lead, 10-second window | One of four rhythm classes |

The models share a PyTorch architecture with an initial 1D convolution, residual blocks with batch normalization and LeakyReLU, adaptive average pooling, and a fully connected head with dropout. The RR variant concatenates timing features with the pooled signal features before classification. It uses automatic peak timings when analyzing continuous ECG in the app. The loader uses decision thresholds embedded in the checkpoint or reads the corresponding threshold JSON when available.

## False Alarm Analysis

### MIT-BIH beat evaluation

The evaluator matches automatic detections to expert WFDB beat annotations with chronological one-to-one pairing and a default tolerance of 150 ms. In the scored binary pairs, **N** is non-alert and **S/V/F** are alerts. An expert alert predicted as an alert counts as TP, an expert N predicted as an alert counts as FP, an expert N predicted as N counts as TN, and an expert alert predicted as N counts as FN.

The evaluator reports precision, recall, false positive rate, false discovery rate, and verified false-positive beat indications per hour of analyzed ECG. It tracks Q references and predictions, unmapped references, missing classifier windows, missed beats, and extra detections separately. Binary metrics apply to eligible matched pairs. Detection and scoring coverage show how much of the reference set those metrics represent. End-to-end alert recall includes all expert S/V/F beats in its denominator, including missed beats. An unmatched detection has no verified normal beat against which to count a false positive.

### PTB-XL rhythm evaluation

The panel compares a single verified 10-second window with its reference rhythm from the original metadata. It checks metadata and waveform provenance against a complete export manifest. **SR** is non-alert and **AFIB**, **STACH**, and **SBRAD** are alerts. Each recording yields one TP, FP, TN, or FN outcome and a separate exact rhythm result. For example, AFIB predicted as STACH counts as a binary TP and an incorrect exact rhythm classification. A single isolated recording provides no meaningful estimate of a population-level false alarm rate.

These retrospective measures describe beat or recording indications. Clinical alarm-event rates require their own event definition and validation protocol.

## Streamlit interface

Load a local recording, upload a WFDB `.hea` and `.dat` pair, or upload a numeric CSV with one column per lead and specify its sampling rate. The viewer selects the task by channel count. It shows waveform overviews and detail views, model classifications, and navigation to flagged events where available. The viewer supports flagged-event CSV exports. The MIT-BIH panel also offers a scoring CSV when reference checks pass.

Reference-based scores require compatible reference data. Local MIT-BIH scoring requires matching original annotations and a verified export. A compatible user-supplied MIT-BIH-style ATR can be scored after the user confirms expert review, with its provenance shown as unverified. PTB-XL reference scoring is limited to verified local examples. Ordinary uploads can receive predictions without reference-based scores.

## Installation and running

Use Python 3.12. Run commands from the repository root with the virtual environment active.

```bash
git clone https://github.com/ziemniak04/ECG_Analysis.git
cd ECG_Analysis
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_phase4.txt
python -m pip install torch scikit-learn streamlit plotly tqdm pytest
```

The [ML setup guide](docs/ml_pipeline.md#1-setup-windows-powershell) includes Windows PowerShell instructions.

1. Download `ml_models_and_results.zip` from the [pretrained model release](https://github.com/ziemniak04/ECG_Analysis/releases/tag/v1.0.0-models). Extract its `models/` directory into the repository root. The checkout already contains the corresponding metric and threshold JSON files under `results/ml/`.
2. For local MIT-BIH recordings, place the original WFDB files under `data/mitdb/physionet.org/files/mitdb/1.0.0/`. Run `python -m src.prepare_dataset` to create the verified export in `data/processed/ecg_dataset_v1/`.
3. For local PTB-XL recordings, preserve the PhysioNet `filename_lr` paths under `data/ptbxl/records100/` and use the original metadata in `data/ptbxl/metadata/`. Run `python -m src.ptbxl_bulk` for a dry run. After reviewing the plan and approving the bulk download and export, run `python -m src.ptbxl_bulk --execute --approve-bulk`. The [PTB-XL export plan](docs/datasets/ptb-xl/PHASE14_FULL_PTBXL_EXPORT_PLAN.md) describes the output, and the [reference setup](docs/false_alarm_analysis.md#ptb-xl-rhythm-evaluation) explains how to select examples for the panel.

Raw ECG waveforms, generated dataset exports, and model checkpoints are kept outside the Git checkout's tracked files. Upload-based prediction can run with the checkpoints and a compatible input file, without keeping the complete datasets locally.

```bash
python -m streamlit run streamlit_app.py
```

## Project structure

```text
streamlit_app.py                  # Streamlit entry point
src/
  preprocessing.py                # Filtering and normalization
  segmentation.py                  # Beat alignment and window extraction
  prepare_dataset.py               # MIT-BIH dataset export
  ptbxl_rhythm.py                   # PTB-XL record preparation
  ptbxl_bulk.py                     # PTB-XL bulk export
  ml/                              # Models, training, inference, evaluation, and views
  false_alarm_analysis.py          # MIT-BIH scoring
  ptbxl_false_alarm_analysis.py    # PTB-XL scoring
  false_alarm_panel.py             # Streamlit integration
docs/
  datasets/                        # Dataset setup, handoffs, and audits
  preprocessing/                   # Preprocessing and validation reports
examples/                          # Reproducible validation examples
results/
  dataset_audits/                  # Dataset audit artifacts
  false_alarm_analysis/            # Saved MIT-BIH validation comparison
  ml/                              # Saved model metrics and thresholds
tests/                             # Unit, integration, and regression tests
```

## Evaluation and testing

Model evaluation reports accuracy, per-class and macro metrics including precision, recall, specificity, F1 and area under the precision–recall curve, plus confusion matrices. Saved split-specific results and the evaluation protocol are described in the [ML documentation](docs/ml_pipeline.md#6-results-and-interpretation). MIT-BIH metrics on expert-aligned test windows and continuous-recording False Alarm Analysis answer different questions.

Run the suite with `python -m pytest -q`. Some checks require original recordings, processed exports, or locally generated figures. The [visual validation guide](docs/preprocessing/FINAL_ECG_VISUAL_VALIDATION.md) describes the report artifacts.

The combined `main` at commit `5c5769f` was independently checked with 556 passing tests across two passes using locally available data, checkpoints, and dependencies. The first pass ran 543 tests successfully. The remaining 13 passed after generating the required visual validation artifacts.

## Limitations

- Evaluation applies to the selected datasets, label mappings, and splits. Generalization to other ECG sources, recording conditions, or patient populations has not been established.
- Expert-aligned beat benchmarks isolate classification. Continuous recordings also depend on automatic detection and valid extraction windows.
- False Alarm Analysis requires a compatible reference and reports coverage alongside classification errors. The development panel blocks held-out MIT-BIH test recordings and PTB-XL fold 10 from reference scoring. Held-out model evaluation uses a separate workflow.
- False-positive beat indications are individual scoring outcomes. Clinical alarms can combine multiple indications over time. Clinical safety, diagnostic validity, and regulatory approval have not been established.

## Contributors

- **Magdalena** — ECG data engineering, preprocessing, dataset preparation and validation, and False Alarm Analysis development and integration.
- **Anna** ([BinaryWiz4rd](https://github.com/BinaryWiz4rd)) — deep learning models, model training and evaluation, and the Streamlit application.

## Documentation and references

- [Documentation index](docs/README.md)
- [Preprocessing and dataset preparation](docs/preprocessing/README_preprocessing.md)
- [MIT-BIH and PTB-XL data handoff](docs/datasets/mit-bih/ECG_DATA_HANDOFF_FOR_ANNA.md)
- [Model pipeline and setup](docs/ml_pipeline.md)
- [False Alarm Analysis methodology](docs/false_alarm_analysis.md)
- [MIT-BIH Arrhythmia Database on PhysioNet](https://physionet.org/content/mitdb/1.0.0/)
- [PTB-XL on PhysioNet](https://physionet.org/content/ptb-xl/1.0.3/)
