# Final visual validation of ECG preprocessing

The figures use original local recordings from MIT-BIH and PTB-XL. The data, preprocessing methods and earlier reports were preserved. No data downloads or model training were required.

## Methods and example selection

MIT-BIH: The existing compare_recording workflow processed the entire recording before extracting the 10–20 s excerpt. Z-scores use per-recording, per-lead statistics, so the excerpt may have a nonzero mean and a standard deviation other than one. The examples use unchanged NPZ beat windows. For each class, the first complete window after 10 s was selected in record order 100, 200, 208, 102. Each symbol and position was verified against the original .atr and existing AAMI mapping.

PTB-XL: The lowest eligible ecg_id per class was selected by requiring exactly one of the 12 recognized rhythm codes. Selection did not use waveform appearance or likelihood. Missing codes do not imply SR, and zero can represent unknown confidence. WFDB loading, filtering and normalization reproduced the saved float32 export exactly. The manifest includes the original SCP codes, IDs and folds.

Filters: Existing fourth-order zero-phase SOS Butterworth high-pass (0.5 Hz) and low-pass (45 Hz) filters were applied offline. The notch was disabled because 50/60 Hz reaches or exceeds Nyquist at 100 Hz. Z-score statistics are independent for each recording and lead.

Selection is deterministic and illustrative. An individual example cannot establish class representativeness, classifier performance or a clinical diagnosis.

## Figures and captions

The original 400 dpi PNG and vector PDF files are local artifacts, excluded
from Git. The paths in this section identify the files from the historical
run. The original manifest identifies the historical generator by SHA-256.
Keep that manifest intact and write any newly generated figures and manifest
to a separate directory.

### Figure 1

MIT-BIH 100, both original leads, 10–20 s. Red markers and symbols show the unchanged expert annotation positions. Raw and filtered signals share amplitude limits in mV. Dimensionless Z-scores use the full recording.

Figure 1: mit_stages (`results/preprocessing/final_visual_validation/mitbih_100_stages.png`)

Vector PDF: `results/preprocessing/final_visual_validation/mitbih_100_stages.pdf`

### Figure 2

MIT-BIH 200, both original leads, 10–20 s. Red markers and symbols show the unchanged expert annotation positions. Raw and filtered signals share amplitude limits in mV. Dimensionless Z-scores use the full recording.

Figure 2: mit_stages (`results/preprocessing/final_visual_validation/mitbih_200_stages.png`)

Vector PDF: `results/preprocessing/final_visual_validation/mitbih_200_stages.pdf`

### Figure 3

One exported beat per class (N/S/V/F/Q), with both leads in their original order. The line at t=0 marks the expert annotation position. Q illustrates the selected symbol only. The [p−90,p+162) windows contain 252 samples at 360 Hz.

Figure 3: mit_beats (`results/preprocessing/final_visual_validation/mitbih_aami_heartbeat_examples.png`)

Vector PDF: `results/preprocessing/final_visual_validation/mitbih_aami_heartbeat_examples.pdf`

### Figure 4

PTB-XL ecg_id=1, SR (Sinus rhythm), leads II/V1/V5. The label is the sole rhythm code among the 12 recognized codes. The full 10 s use 0.5–45 Hz filtering without a notch and Z-score normalization per recording and lead. The result matches the saved export.

Figure 4: ptb_stages (`results/preprocessing/final_visual_validation/ptbxl_SR_00001_stages.png`)

Vector PDF: `results/preprocessing/final_visual_validation/ptbxl_SR_00001_stages.pdf`

### Figure 5

PTB-XL ecg_id=152, AFIB (Atrial fibrillation), leads II/V1/V5. The label is the sole rhythm code among the 12 recognized codes. The full 10 s use 0.5–45 Hz filtering without a notch and Z-score normalization per recording and lead. The result matches the saved export.

Figure 5: ptb_stages (`results/preprocessing/final_visual_validation/ptbxl_AFIB_00152_stages.png`)

Vector PDF: `results/preprocessing/final_visual_validation/ptbxl_AFIB_00152_stages.pdf`

### Figure 6

PTB-XL ecg_id=103, STACH (Sinus tachycardia), leads II/V1/V5. The label is the sole rhythm code among the 12 recognized codes. The full 10 s use 0.5–45 Hz filtering without a notch and Z-score normalization per recording and lead. The result matches the saved export.

Figure 6: ptb_stages (`results/preprocessing/final_visual_validation/ptbxl_STACH_00103_stages.png`)

Vector PDF: `results/preprocessing/final_visual_validation/ptbxl_STACH_00103_stages.pdf`

### Figure 7

PTB-XL ecg_id=2, SBRAD (Sinus bradycardia), leads II/V1/V5. The label is the sole rhythm code among the 12 recognized codes. The full 10 s use 0.5–45 Hz filtering without a notch and Z-score normalization per recording and lead. The result matches the saved export.

Figure 7: ptb_stages (`results/preprocessing/final_visual_validation/ptbxl_SBRAD_00002_stages.png`)

Vector PDF: `results/preprocessing/final_visual_validation/ptbxl_SBRAD_00002_stages.pdf`

### Figure 8

Four PTB-XL rhythm labels, with one original 10-second recording per label and leads II and V1. The plots show the exported arrays after filtering and Z-score normalization. These examples illustrate waveforms and cannot establish diagnostic accuracy or population representativeness.

Figure 8: ptb_overview (`results/preprocessing/final_visual_validation/ptbxl_four_rhythm_examples.png`)

Vector PDF: `results/preprocessing/final_visual_validation/ptbxl_four_rhythm_examples.pdf`

## Visual validation and limitations

Each raw/filtered pair shares amplitude limits and a time axis. Filter attenuation can alter amplitude and shape. Z-score normalization changes scale and offset. PTB-XL statistics are computed per lead over the complete 10 s. The MIT-BIH excerpt uses statistics from the full recording.

MIT-BIH markers and relative window origins remain at expert annotation positions. No new R-peaks were detected and the signals were not shifted. Zero-phase filtering adds no constant delay, but can change the shape or index of local extrema.

Q groups several AAMI beat types. The symbol / identifies a paced beat. N does not imply a healthy patient, and F identifies a fusion beat. AFIB/STACH/SBRAD label complete PTB-XL recordings. Beat and rhythm labels come from the original annotations or metadata.

Offline filtering can introduce boundary effects and remove amplitude or subtle morphology information. Visual checks cannot establish preservation of every P/QRS/T feature or clinical utility. The 100 Hz signals contain less information than the 500 Hz versions. Wave delineation and medical evaluation were outside the scope.

## Reproduction and artifacts

Figures are exported as 400 dpi PNG and vector PDF with embedded fonts. Axes and units are in English. PTB-XL examples use selected leads, and MIT-BIH shows both original leads.

Artifacts are in results/preprocessing/final_visual_validation/. The manifest records example beat indices, symbols, positions, ECG IDs, patient groups, folds, configurations, SHA-256 checksums and captions. The CSV describes the displayed MIT-BIH excerpts.

Run from the repository root with the original datasets and completed exports
available. Choose fresh paths for both outputs:

```bash
mkdir -p results/preprocessing
.venv/bin/python -m examples.final_ecg_visual_validation \
  --output-dir results/preprocessing/final_visual_validation_english \
  --report-path results/preprocessing/final_visual_validation_english.md
```

The generator writes a new manifest in the selected figure directory.
Existing outputs are protected. The historical regression tests look for their manifest under
`results/preprocessing/final_visual_validation/`; a checkout without that
fixture skips those tests. The checksum test checks the generator revision
recorded in the fixture. The historical manifest therefore belongs with the
historical generator. Use newly generated artifacts to verify the current
generator.

## Visual review of all eight figures

All eight PNGs were checked for complete panels, legible labels, units, shared time axes, original channel names and unclipped major deflections. MIT-BIH 100 shows an offset change after high-pass filtering. The reduction in rapid oscillations is clearer in lead V1 of record 200. The filtered PTB-XL AFIB 152 and STACH 103 examples have more centered baselines. These observations apply to the displayed examples.

The Z-score panel preserves the timing of the filtered waveform and changes amplitude and offset. Signals were neither shifted nor subjected to new peak detection. The t=0 marker shows the original annotation and can occur away from the maximum in some leads. Z-score amplitudes should not be compared directly across patients, channels or different y-axis ranges. Values beyond three standard deviations can occur naturally. No clipping was applied.

The Q example is the original **Q** symbol from record **208**. It represents one subtype of Q. Visual similarities between N and S examples are compatible with the original annotations and provide no estimate of classifier performance.

### Sources of the five beat windows

| Class | Original symbol | Record | Annotation sample | Export row (zero-based) |
|---|---|---|---:|---:|
| N | `N` | 100 | 3862 | 12 |
| S | `A` | 100 | 66792 | 229 |
| V | `V` | 100 | 546792 | 1905 |
| F | `F` | 200 | 218881 | 880 |
| Q | `Q` | 208 | 454171 | 2086 |

PTB-XL reference examples are SR (00001), AFIB (00152), STACH (00103) and SBRAD (00002). The manifest retains the original SCP codes, patient ID and fold. The existing adapter verified that each recording had exactly one of the 12 rhythm codes.

## Tests and final file checks

**101 passed, 0 failed, 0 skipped** in 74.67 s, with 65 WFDB/pandas deprecation warnings. The 13 new tests covered all eight figures, PNG resolution, PDF format, captions, five .atr/NPZ beat windows, four exclusive SCP labels, patient IDs and folds, channel names and units, time positions, and SHA-256 checksums. Existing tests covered preprocessing comparison, visualization, the PTB-XL adapter and AAMI mapping.

Command: `.venv/bin/python -m pytest tests/test_final_visual_validation.py tests/test_preprocessing_comparison.py tests/test_visualization.py tests/test_ptbxl_rhythm.py tests/test_label_mapping.py -ra`. Log: `results/preprocessing/final_visual_validation/pytest.log`. Warnings were retained.

Separate checks confirmed 400 dpi metadata in each PNG and embedded fonts in all eight PDFs using pdffonts. The renderer used available bold 700 instead of semibold, as recorded in generation.log. SHA-256 hashes were saved for all 16 figure files. The script confirmed unchanged sizes and modification times for 98,826 existing files. Source and export hashes matched the existing manifests. Source datasets, previous reports and preprocessing modules were preserved.

The reproducible generator is `examples/final_ecg_visual_validation.py`. Checks on original data are in `tests/test_final_visual_validation.py`. See visual_validation_manifest.json, final_verification.json, pdf_fonts.json and mitbih_display_statistics.csv in the figure directory.
