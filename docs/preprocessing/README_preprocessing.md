# ECG loading and visualization (phases 1–3)

The scope of Magdalena: data engineering and preprocessing ECG. The current implementation includes only local reading of MIT-BIH and graphs of raw signals. It does not contain filtering, segmentation, class labels, Tensor exports or Anna parts.

## File locations and inspection

The project was found in `~/Pulpit/ECG-APP`; the expected `~/ECG-APP` does not exist. The existing `main.py` has been left unchanged.

Data relative to the project directory:

```
data/mitdb/physionet.org/files/mitdb/1.0.0/
```

Local inspection: 48 `.hea` headers, 48 `.dat` signal files, 49 `.atr` annotations files. All 48 records have a set of files; an additional `102-0.atr` is not a separate record. None of these files are empty. We do not download the database again.

The header describes the sampling frequency, channels and way of recording. `.dat` contains samples, and `.atr` — expert annotations. Not every notation means heart beat, e.g. `+` is a sign of rhythm change.

## Environment

System Python: 3.12.3, no active virtual environment. The numpy, wfdb, SciPy, pandas and matplotlib are missing; the system pytest is available. `python -m venv .venv` created a incomplete environment because the system has no ensurepip. An installation attempt by `pip --python .venv/bin/python install wfdb matplotlib pytest` failed due to a DNS error. System packages have not been changed.

After the system package `python3.12-venv` and access to the packages, you can create a new environment under a new name (without overwriting the incomplete `.venv`):

```bash
cd ~/Pulpit/ECG-APP
python3 -m venv .venv-preprocessing
source .venv-preprocessing/bin/activate
python -m pip install -r requirements_preprocessing.txt
python -m pytest -q
python -m examples.inspect_ecg
```

In VS Code, select an interpreter for a new environment. Add its directory to local Git exclusions if you use a name other than `.venv`.

## Data interface for Anna

```python
from src.data_loader import load_recording, list_recordings
record = load_recording("100")
print(record.signals.shape)  # [simples, channels], not CNN input yet
print(record.sampling_frequency)
print(record.channel_names)
print(record.annotation_positions, record.annotation_symbols)
```

The default path is set for the module using pathlib, regardless of the current directory. You can pass `root=...` indicating another local directory. The recursive search rejects the ambiguous location. Reading uses `wfdb.rdrecord()` and `wfdb.rdann(..., "atr")`, without `pn_dir` and without network. Incomplete records are reported by `inspect_recordings()` and omitted by `list_recordings()`; direct reading reports error.

The signal is float64 in the physical units of the header; for the record 100 these are mV. Dimensions, finite values, metadata channels and ranges are checked, and the order of the annotations is recorded. We retain record ID, positions, symbols and notes. The record ID is not declared as patient ID. The determination of patient groups and validation are part of further integration; we do not perform data divisions.

## Plots

`python -m examples.inspect_ecg` prints the metadata for record 100 and writes:

- `results/preprocessing/record_100_first_10s.png`: a separate panel for each channel, first 10 seconds; red tags indicate impact annotations, grey remaining annotations. Symbols are preserved without mapping to classes.
- `results/preprocessing/records_100_101_200_comparison.png`: the first channels of three records on a common timeline. The names of departures and units are on the axes; channels need not be equivalent leads.

The timeline is based on the sample index divided by the sampling frequency. Two channels show different views of the same electrical activity of the heart. The differences between the records may result from rhythm, drifting and interference; the graph itself is not a diagnosis.

`--data-dir` and `--output-dir` arguments allow you to change locations. Saves refuse to overwrite an existing image; select a new result directory when restarted. Backend Agg allows you to save images without a graphical interface.

## Tests and limitations

Tests include local 48 records, expert record annotations 100, dimensions, incomplete or corrupt files, incorrect identifiers and directories, graphs, time range, and file protection against overwriting. Integration tests require a local database.

At the present stage, the dependencies block the start of tests and the generation of graphs. WFDB has not been confirmed and images have not been generated; file control and header is independent of WFDB. We do not provide experimental results.

The database, large processed data, environment and image results are excluded by `.gitignore`. Phases 4–12, including filtering and format `[samples, channels, sequence_length]`, remain outside the currently approved scope.


## Update — Phase 4: ECG filtering

The above information about inaccessible libraries and the lack of filtering describes the earlier state of the project. The `.venv` environment is currently running; phases 1–3 have been verified (65 tests). The current range also includes filtering, without normalization and segmentation. New dependencies describe `requirements_phase4.txt` (scipy and earlier libraries).

### Methods and API

The `src/preprocessing.py` module provides:

- `highpass_filter(values, sampling_frequency, cutoff_hz=0.5, order=4)`: Butterworth's high-pass filter suppresses slow baseline changes, including a fixed component.
- `lowpass_filter(values, sampling_frequency, cutoff_hz=45.0, order=4)`: Butterworth's low-pass filter reduces fast interference; it smoothes out some of the sharp details of the signal.
- `notch_filter(values, sampling_frequency, frequency_hz=50.0, quality_factor=30.0)`: narrowband rejection filter for 50 or 60 Hz. Bigger Q means narrower damping band, approximately f/Q for a single pass.
- `filter_ecg(...)`: high-pass 0.5 Hz by default, then low-pass 45 Hz, both in order 4. `notch_hz=None` by default disables the notch. If it is explicitly enabled, it works before the remaining filters. Any Butterworth filter can be disabled by passing `None` as its frequency.
- `filter_recording(record, **kwargs)`: uses the above function and returns the new ECGrecording, maintaining the sampling frequency, ID, channels, units and original annotations.
- `powerline_diagnostics(...)`: an auxiliary Welch spectrum assessment near 50/60 Hz; does not automatically activate the notch.

```python
from src.data_loader import load_recording
from src.preprocessing import filter_recording, filter_ecg

raw = load_recording("100")
filtered = filter_recording(raw)  # notch disabled
single_channel = filter_ecg(raw.signals[:, 0], raw.sampling_frequency)
# Only after the interference analysis can be used openly:
# filtered = filter_recording(raw, notch_hz=60, quality_factor=30)
assert filtered.sampling_frequency == raw.sampling_frequency
assert filtered.signals.shape == raw.signals.shape
```

Input: `[samples]` or `[samples, channels]`. Samples always lie on the 0 axis. The float64 score has the same shape; the input is not modified, there is no resampling. Action on many channels is independent for each channel. For data on the order of the axis other than the loader you should first change the order of the axis.

Butterworth's coefficients are formed by `scipy.signal.butter(..., output="sos")`. Notch uses `iirnotch` and converts a single biquad to SOS. All stages use `sosfiltfilt`, i.e. filtration forward and backward with the edge padding. This limits the phase shift, but it is **non-causal**: it uses future samples and is not directly suitable for real-time processing. The two transitions double the effective order of amplitude characteristics; at Butterworth's nominal cut-off frequency, damping is approximately 6 dB after both transitions, instead of about 3 dB of a single transition.

The parameters must be finite numbers, fs > 0, frequency in (0, fs/2), high-pass < low-pass, positive integer order, Q > 0. NaN, infinity, empty and non-numerical data are discarded. The signal for completion of `sosfiltfilt` causes readable ValueError, without a silent transition to a causal filter. The constant signal is supported. The fulfilment of the minimum technical length does not guarantee good quality of very short recording at cut-off of 0.5 Hz.

### When to use a notch filter

The 45 Hz low-pass filter attenuates 50/60 Hz but does not remove it completely. The example compares spectra from complete recordings before and after filtering with the notch disabled. Welch uses 4-second windows. The diagnostic compares the peak PSD within ±0.5 Hz with the median background 2–5 Hz away, separately per channel. At least 4 seconds of data and sufficient margin below Nyquist are required. The peak-to-background ratio is a heuristic influenced by physiological activity and the low-pass response. Absolute residual power also matters.

For the tested full recordings, the PSD peak near 60 Hz decreased by about 23.65–23.67 dB after filtering with the notch disabled. Relative peaks remain, particularly in V1 of record 101. Near 50 Hz, the unfiltered peak-to-background ratio is about 1.02–1.29, so this heuristic did not identify a clear narrow peak. The notch remains configurable. Residual power and effects on waveform morphology should inform that choice, since a relative peak near 60 Hz alone was insufficient to justify it.

Figures and parameters are in `results/preprocessing/phase4/powerline_diagnostics.json`. This is a diagnostic of signal processing, without evaluating the model.

### Reproduction and figures

From the repository root:

```bash
.venv/bin/python -m pytest
.venv/bin/python -m examples.filter_ecg
```

The script uses an existing loader and filters full records of 100, 101, 200. Saves in `results/preprocessing/phase4/` six PNG:

- `record_100_raw_filtered_10s.png` i `record_100_raw_filtered_detail.png`;
- `record_101_raw_filtered_10s.png` i `record_101_raw_filtered_detail.png`;
- `record_200_raw_filtered_10s.png` i `record_200_raw_filtered_detail.png`.

Each image shows both channels on a common timeline: the raw signal is blue, filtered orange, amplitude in mV. The first variant shows 10–20 seconds, 10–13 seconds detail. Filtration occurs before cutting the fragment; we do not filter these short windows separately. The record refuses to overwrite the images and JSON. When restarting, use a new directory, such as `--output-dir results/preprocessing/phase4_run2`. The images can be opened in the VS Code explorer.

### Morphology and limitations

Detailed comparisons of all three records have been observed. In MLII, QRS complexes are still recognisable and smaller before and after QRS, corresponding to P and T waves; they are best seen in the example 101. In 100 and 200, the evaluation of small structures can be less unambiguous. Second V1 channels in 101 and 200 remain harder to evaluate due to small amplitude and interference. Filtration does not guarantee the visibility of all the collapses in each channel or each beat.

Baseline correction shifts the waveform vertically. Low-pass filtering smooths details and can change peak amplitudes. High-pass filtering can alter slower components, including ST/T. Visible P/QRS/T features in a few snippets cannot establish diagnostic preservation of amplitudes, intervals or morphology. Automatic delineation and clinical validation were outside the scope. A 0.5 Hz cutoff is an engineering choice and does not establish suitability for ST analysis.

The complement does not eliminate artifacts at the beginning and end of the recording; their scope depends on the characteristics of the filter and signal, not only the padlen. Parameters should be maintained and documented coherently. Filters do not learn statistics from other patients. If the recording is divided into independent parts, it should not filter through the boundary of such division; for future integration segmentation should use the appropriate context from the same allowed recording.

### Phase 4 tests

Added `tests/test_preprocessing.py`: suppression of synthetic base line 0.1 Hz and 90 Hz interference, behaviour of 10 Hz, notch 50/60 Hz, no phase shift in the band, shapes for one and many channels, no input mutations, constant and short signals, incorrect parameters, infinite values, order and deactivation of filters, spectral diagnostics and full 100/101/200 records with metadata. MIT-BIH data are not saved or modified. No standardisation, segmentation or Anna tasks were implemented.

Final result `.venv/bin/python -m pytest`: **127 passed, 62 Warnings in 23.11s** (65 previous tests and 62 new ones). Warnings concern the use of outdated pandas argument inside WFDB; no errors occurred. The six PNG generation script and JSON report ended with code 0.


## Update — Phase 5: ECG standardisation

The current range includes loading, graphs, filtering and normalization. Earlier passages about the lack of normalization describe the state of phase 4. We do not yet implement segmentation, CNN, training, validation or Streamlit. We use existing filters without changing their default parameters.

### What normalization does

Normalization changes the level and scale of the amplitude so that the channels have a comparable numerical scale. It does not change the number of samples, their order or time. The result is dimensionless: it should not be described as mV or used directly for diagnostic amplitude measurements. The original ECGs and units are preserved in the source object; the functions return the new float64 array and do not modify the input.

Available methods in `src/preprocessing.py`:

- `zscore_normalize(values, ...)`: `(x - mean) / std`, where std is population deviation (`ddof=0`). For the normal channel, the matched data have an average of about 0 and a deviation of about 1. It does not force normal distribution or a limited range.
- `minmax_normalize(values, feature_range=(0, 1), ...)`: `low + (x - min) / (max - min) * (high - low)`. The target range is configurable.
- `normalize_ecg(values, method="zscore", ...)`: common interface of both methods.
- `ECGNormalizer`: public `fit`, `transform`, `to_dict`, `from_dict`, `save`, `load` for reusable statistics.

The supported shapes are `[samples]` and `[samples, channels]`. Each channel is standardized independently along the 0 axis. It is not possible to directly transfer the future CNN tensor `[beats, channels, length]`; its operation is not part of phase 5.

### Default selection for subsequent integration

The adopted starting point is **Z-score per recording and per channel, after filtering and before future segmentation**. The entire recording receives one transformation per channel; we do not currently normalize each beat separately. Z-score centers the signal around zero and scales it with a deviation, instead of tying the range to the two extremes themselves. It's a design justification, not a model comparison result. Both methods are sensitive to artifacts and protractive observations; the advantage of Z-score in the classification of this project has not been demonstrated. See [documentation of scale and impact of outliers](https://scikit-learn.org/stable/auto_examples/preprocessing/plot_all_scaling.html). No scicit-learning dependencies added.

Normalization of independent channels removes information about their absolute scale and amplitude relations between channels; per-recording also removes some of the amplitude differences between recordings. This decision should be transmitted to Annie. Parameters and mode should be maintained identical in the preparation of input and interference. The selected default is prepared in the API, but segmentation and export of CNN inputs have not been implemented.

### Scope of statistics and protection against leakage

`normalize_ecg` and ancillary functions calculate the statistics by default only from the transmitted table **one recording** (`scope="recording"`). Examples and graphs match 100, 101 and 200 separately, without combining their statistics. We do not create a global scaler from the entire database and do not determine the distribution of patients.

`scope="segment"` is available if the caller consciously transmits a single fragment; it does not create or detect segments. `scope` is a range and metadata declaration, not a function that checks the patient's identity. For auxiliary functions, it is worth giving `source_ids` openly instead of the default `("unspecified",)`.

Per-recording uses all available recordings, including later samples. This is an offline procedure, requiring the same access in the inference. In independent recordings, it does not transfer statistics between patients; however, it is not the equivalent of a scaler tailored only for training. You must not calculate statistics across the time limit of the breakdown of data. When the inference is to operate on a single new window, you must consciously select a different, consistent mode — e.g. frozen training statistics — instead of pretending to have access to the entire future record.

With frozen parameters, validation, testing and inference call **only transform**. Do not refit with `fit` or the `normalize_ecg` convenience wrapper in this mode. For this optional mode, call `ECGNormalizer.fit(..., scope="training", source_ids=...)` on samples from the established patient-separated training split only. Record IDs do not automatically identify patients, and the normalizer cannot verify whether the supplied sources belong to training. See the [training-only transformation guidance](https://github.com/scikit-learn/scikit-learn/blob/main/doc/common_pitfalls.rst).

```python
from src.data_loader import load_recording
from src.preprocessing import filter_recording, normalize_ecg, ECGNormalizer

record = filter_recording(load_recording("100"))
x = normalize_ecg(record.signals, source_ids=[record.record_id],
                  channel_names=record.channel_names)  # default: per-record Z-score
assert x.shape == record.signals.shape

# Preserving parameters of a single recording:
scaler = ECGNormalizer("zscore").fit(
    record.signals, scope="recording", source_ids=[record.record_id],
    channel_names=record.channel_names,
)
scaler.save("results/preprocessing/record_100_scaler.json")  # does not overwrite file
restored = ECGNormalizer.load("results/preprocessing/record_100_scaler.json")
x_again = restored.transform(record.signals, channel_names=record.channel_names)
```

Template for Anna, to be used only after the training set has been established (variables are not created in phase 5):

```python
# training_samples: [samples, channels] exclusively from training,
# the same order and meaning of channels in each source.
scaler = ECGNormalizer("zscore").fit(
    training_samples, scope="training", source_ids=training_record_ids,
    channel_names=channel_names,
)
scaler.save("results/preprocessing/training_normalizer.json")
# In another process/inference, no refund:
scaler = ECGNormalizer.load("results/preprocessing/training_normalizer.json")
x_new = scaler.transform(new_filtered_samples, channel_names=channel_names)
```

Fit accepts one array; it does not implement online accumulations or collect multiple files. Large collections should not be unreflexively copied to memory. Statistics are counted with equal weight of each sample, not every patient. JSON contains format version, method, epsilon, range, clipping, offset, scale, range of statistics, source ID, channel names and number of samples. When transforming, the same channel names and order channels are required if given at fit. If the names are not written, only the number of channels is checked — the caller must ensure that the departures are compatible. JSON does not contain ECG and does not save filter parameters: filter must be configured the same way separately.

### Coastal cases and error policy

- The default `epsilon=1e-8` is an absolute threshold in input units (after MIT-BIH: mV filter), configurable for other data scales. When std or range is <= epsilon, the channel gives a constant 0 in Z-score or the lower limit of the range in Min-Max. We do not strengthen so little noise.
- This policy follows the fitted statistics. A channel marked constant remains zero for Z-score or at the lower output bound for Min-Max during transform. This can hide later variation in that channel. Check the fit and channel compatibility on new data.
- Single-element and constant signals are supported. NaN and Inf produce a descriptive ValueError. Empty, complex and nonnumeric arrays are rejected. The implementation does not impute samples.
- We check the parameters and the end result. Overfill for extreme numbers causes ValueError, instead of returning NaN/Inf.
- The default `clip=False` does not cut them. `clip=True` is only available for Min-Max and can distort the amplitudes. The Z-score of the new data does not have to have an average of 0 or std 1.

### Plots and commands

```bash
cd ~/Pulpit/ECG-APP
.venv/bin/python -m pytest
.venv/bin/python -m examples.normalize_ecg
```

`examples/normalize_ecg.py` uses the existing loader and `filter_recording` (0.5–45 Hz, order 4, no notch). Normalizes full recordings separately and shows seconds 10–13 of each channel in three columns: after filtering before normalization (mV), Z-score, Min-Max (dimensionless results). The average and std of the shown cut does not have to be 0 and 1: the statistics come from the entire recording.

Outputs under `results/preprocessing/phase5/`:

- `record_100_normalization.png`, `record_101_normalization.png`, `record_200_normalization.png`;
- six `record_<ID>_<zscore|minmax>_parameters.json` files — statistics **per-recording**, not training parameters;
- `normalization_summary.json` — results statistics, configuration and performance check.

You can open the files by clicking on the VS Code explorer. Enter a new directory when you re-generate, e.g. `--output-dir results/preprocessing/phase5_run2`. We do not overwrite existing images or JSON. The database remains unchanged and the results are excluded from the Git existing `results/preprocessing/` rule .

### Normalization tests

`tests/test_normalization.py` checks known results, independent channels, shapes, unmodified inputs, constant and near-constant signals, configurable ranges and epsilon, NaN and Inf, invalid parameters, and reproducible serialization and readback. They also cover transform without refitting, frozen training parameters, clipping, channel validation and JSON validation. Both methods were checked on full filtered recordings 100, 101 and 200.


Final verification of phase 5: `.venv/bin/python -m pytest` — **186 passed, 68 Warnings in 28.87s** (127 earlier and 59 new). Warnings come from the outdated use of pandas inside WFDB; there were no errors. Syntax control by compileall passed. The script generated three PNGs, six JSONs with parameters and a JSON report, finishing work with code 0.

For both channels, each of the three full Z-score recordings gave a mean close 0 (absolutely below 2e-17) and std close 1; Min-Max gave a minimum of 0 and a maximum of 1. The reconstruction of JSON parameters gave exactly the same transformation results for all six cases. The images were viewed: the course of time remains the same, the shift and the scale of the amplitude are changing. In Min-Max, local fragments are concentrated in a narrow range by the extreme of full recording; we do not automatically identify them with artifacts. These are not the results of classification or clinical evaluation. The MIT-BIH database remained unchanged; the work was stopped after phase 5.


## Phase 6 — Synchronized comparison of preprocessing

Added `examples/compare_preprocessing.py`, visualization module `src/preprocessing_comparison.py` and tests `tests/test_preprocessing_comparison.py`. Previous functions of loader, filtering and normalization remain unchanged; their implementation has not been duplicated. No impact segmentation or class mapping has been introduced.

### Procedure and reproduction

```bash
cd ~/Pulpit/ECG-APP
.venv/bin/python -m examples.compare_preprocessing
.venv/bin/python -m pytest
```

The script reads local records of 100, 101 and 200. It uses existing `filter_recording()` with default settings: Butterworth high-pass 0.5 Hz and low-pass 45 Hz, order 4, SOS, zero-phase, notch disabled. It then calls existing `normalize_ecg()` with default Z-score (epsilon 1e-8), per recording and per channel. Statistics are not shared between recordings and no global scaler is created.

The whole recording is filtered and normalized before selecting the episode to be displayed. By default, we show 10–20 seconds: a repetitive, illustrated passage inside the recording, away from the beginning. The selection was not optimized according to the labels and is not proof of the representativeness of the entire record or all arrhythmias. This is only the visualization compartment, not the impact segmentation. You can change the interval and directory:

```bash
.venv/bin/python -m examples.compare_preprocessing \
  --start-seconds 30 --duration-seconds 10 \
  --output-dir results/preprocessing/phase6_run2
```

The option `--data-dir` indicates another local location of the database. Select a new output directory for restarting; existing PNG and CSV are not overwritten. The requested range must be available in full; we do not reduce it quietly at the end of the recording.

### Figures

Three PNG files under `results/preprocessing/phase6/`:

- `record_100_preprocessing_comparison.png`;
- `record_101_preprocessing_comparison.png`;
- `record_200_preprocessing_comparison.png`.

Each image has three columns: raw ECG, filtered ECG, filtered and standardized Z-score ECG. Poems correspond to all available channels (for these recordings: two). The names of the outputs and units are on Y-axis; the stages above the panels and fs in the title. For raw and filtered data we use units from the header (here mV), and the result of Z-score is dimensionless. We do not force a common range of amplitudes between mV and the dimensionless scale.

All panels have exactly the same timeline: the original sample / fs index. For 360 Hz range [10, 20) s contains 3600 samples with 3600–7199 indices; the right edge of the axis is described as 20 s. There is no resampling or moving arrays. The images 18×8 inches are recorded in 300 dpi (5400×2400 pixels for two channels). Open them by clicking on the VS Code explorer.

Red points and original symbols mean only marked beats according to the existing `BEAT_SYMBOLS` list. We do not set new peaks or move markers to the local maximum. Each panel uses the same original positions; the height of the point originates from a given stage and channel. Positions on the left edge enter the compartment, on the right side not. Markers other than impacts, e.g. `+`, are ignored in this comparison; they have not been changed to classes.

### CSV table

`preprocessing_statistics.csv` contains 18 lines: 3 recordings × 2 channels × 3 stages. Average, population deviation (`ddof=0`), minimum and maximum refer to **exactly to the visible fragment** and not to the entire recording. The table also records the recording ID, index and channel name, stage, unit, fs, beginning and end of the range (exclusive end), number of samples and range of statistics and normalization.

The Z-score statistics come from the full recording. An excerpt can have a mean other than 0 and a standard deviation other than 1. This is expected. The example does not fit across training and validation.

### How to Read Changes

High-pass limits the slow base component; it can move the run level and change the free ECG components. Low-pass smoothes out quick oscillations, but it can also change the amplitudes of sharp details. Filtration is not a guarantee to preserve all parameters of morphology. Filtration forward and backward limits phase shift and offline; shore effects still exist, therefore we do not filter a short fragment separately.

Z-score changes the displacement and scale of the amplitude in each channel. For a channel not considered permanent, it is a growing linear transformation: it retains the extremity index of the filtered signal and the order of samples. It does not remove further interference or restore mV units. For constant or near-constant channels, the previously documented zero rule applies.

Time indices and annotation positions are compatible between stages. This does not mean that each local maximum after filtering must fall on the same sample: smoothing can change the local morphology and location of the maximum. No R detection or quantitative evaluation of peak shifts in actual recordings has been performed; tags are unchanged expert reference points, not the result of the detector.

### Phase 6 tests

The tests check the existing filter and normalization functions, shapes, unmodified inputs, shared time axes, original annotation coordinates, range limits and missing annotations, and one- and two-channel inputs. Additional checks cover non-beat exclusions, labels, units, 300 dpi PNG output, overwrite protection, CSV values and records 100/101/200. Peak-index preservation was checked for normalization of a fixed synthetic signal. It does not imply that filtering preserves every peak.


Phase 6: `.venv/bin/python -m pytest` — **203 passed, 71 yards in 36.33s** (186 previous and 17 new). Warnings came from the Pandas used inside WFDB; there were no errors. Syntax checks of new files by compileall went through. The comparison script ended with code 0 by writing three PNG and CSV with 18 lines.

All three generated comparisons were watched. In the MLII record 100, the mean of the visible fragment changed from about -0.3184 mV to -0.00147 mV after filtration, illustrating the change in the base level. The second channel of record 101 still shows oscillations despite smoothing; we do not interpret filtering as removing all noise. In the record 200 different original impact symbols remain in the same time coordinates in all stages. Normalization scaled the amplitudes, preserving the temporal course of the filtered signal. These are illustrative observations, without clinical validation. The database or default parameters for filtering and normalization were not changed; the work was stopped after phase 6.


## Phase 7 — Impact segmentation according to expert annotations

Added `src/segmentation.py`, `examples/segment_ecg.py` and `tests/test_segmentation.py`. No loader, filters, normalization or MIT-BIH data has been changed. We are not looking for new R peaks: the reference point is always the expert position read by the existing loader, using `wfdb.rdann(..., "atr")`.

### The exact definition of the window

For fs and requested times `before_seconds` and `after_seconds`:

```text
before_samples = floor(before_seconds * fs + 0.5)
after_samples  = floor(after_seconds  * fs + 0.5)
start = annotation_position - before_samples
stop  = annotation_position + after_samples
window = signal[start:stop]  # stop is exclusive
length = before_samples + after_samples
```

Each time is rounded separately to the nearest sample, with halves up. We require positive times that give at least one sample on each side. At 360 Hz, 0,25 s and 0,45 s we get 90 + 162 = **252 samples**, without an additional `+1`. Annotation always falls under index 90 (indexting from zero), not in the geometric center of the asymmetric window. The last sample has a relative time of 161/360 s and the right exclusive limit of 0,45 s. For other fs, actual times after rounding may be minimally different from requested; the number of samples and fs are preserved in configuration.

If you start < 0 or stop > the number of video samples, skip the whole window. We allow the start > 0 and stop > the length of the recording. We do not complete with zeros, we do not shorten the windows and we do not change the notation point. The report contains the total number of border omissions and separate infringements of the left and right border. For writing shorter than the whole window both reasons may relate to the same annotation — in the total number we count it once.

### Annotation Selection

The existing `BEAT_SYMBOLS` list contains N, L, R, B, A, a, J, S, V, r, F, e, j, n, E, /, f and Q. Symbol meanings were checked against the installed WFDB annotation table. Custom codes from other databases require explicit validation. The segmenter preserves original symbols and assigns no labels to unannotated ECG. It excludes rhythm markers `+`, quality markers `~`, artifact markers `|`, P/T waves, pacing spikes without a beat and other non-beat annotations. This is a beat-symbol list rather than an AAMI class map.

Errors (incomplete, negative, off-record, unordered), inconsistent metadata and NaN/Inf cause ValueError. Empty annotations and no correct beats give a correct empty array of `[0, channels, length]`. Repeated entries are retained in the original order along with annotation index, without automatically removing duplicates.

### API and structure for Anna

```python
from src.data_loader import load_recording
from src.segmentation import segment_recording, segment_heartbeats

record = load_recording("100")
beats = segment_recording(record)  # full filtering, Z-score per recording, then windows
print(beats.X.shape)              # (2271, 2, 252)
print(beats.annotation_symbols)   # original symbols, yet without AAMI classes
print(beats.report)
```

`segment_heartbeats(...)` extracts windows from a supplied `[samples]` or `[samples, channels]` array. The caller supplies the signal and aligned annotations. This function does not repeat filtering or normalization. Supply aligned lead names and units. When unavailable, the segmenter uses generic names and `unspecified` units. The `segment_recording(...)` wrapper runs `filter_recording` and `ECGNormalizer` on the full recording before extracting windows. It supports single-lead recordings, configurable window sizes and explicit filtering options through `filter_kwargs`.

The result is `SegmentedHeartbeats` in memory:

- `X`: float64, `[number_of_beats, number_of_channels, sequence_length]`, for the current dimensional wrapper;
- `record_ids`, `annotation_positions`, `annotation_indices`, `annotation_symbols`, `annotation_aux_notes`: one entry per window, in the same order.
- `patient_group_ids`: an openly transmitted group (`patient_group_id=...`) or an empty string meaning **unknown group**, never automatically recording ID;
- `sampling_frequency`, `channel_names`, `units`, `before_samples`, `after_samples`;
- `report`: the number of extractions, failures and shore omissions, the number of excluded symbols and the original indexes of omitted annotations;
- `configuration`: times requested, actual number of samples, rounding method, border policy, list of impact symbols, origin of patient group, filtration parameters and matched normalization statistics.

`annotation_positions` is the original sample index in the recording; `annotation_indices` is the index in the original ADNOTATION board. Anna can use record_ids to later include a reliable patient map. Record_ids alone do not guarantee patient separation between recordings; unfilled groups must not be treated as a ready-to-distribution. We have not established patient groups or splits.

`y`, AAMI grouping, balancing, augmentation or final dataset export has not been added. Future use of PyTorch will require an open conversion of dtype to an agreed type (e.g. float32); here we do not add PyTorch dependencies.

### Normalisation and reproducibility

By default, wrapper uses existing settings: Butterworth 0.5–45 Hz, order 4, zero-phase, no notch; Z-score per channel full recording, epsilon 1e-8. We do not count common statistics for 100, 101 and 200 and we do not normalize each beat separately. The configuration retains accurate statistics and metadata of the standardizer used.

Per-recording uses the entire recording, including future samples; it is offline. Inference must have the same context or use a consciously established other variant. Do not filter or calculate statistics across the border of independent time parts. Windows may overlap and contain parts of adjacent beats; this is not detection of morphological boundaries. Future divisions cannot randomly separate the windows of the same patient.

Optionally `segment_recording(record, normalizer=fitted_scaler)` uses ONLY `transform` of the provided scaler, without refund. Anna can pass the previously saved and loaded ECGNormalizer only on her training set. The compatibility of the channels and configuration must be preserved. Wrapper does not check the identity of patients or the permission to use the scaler sources. Tests confirm that the transmitted statistics remain unchanged.

Offline filtering can still cause edge effects. Leaving incomplete windows is not a guarantee that there are no such effects in complete windows close to the start or end. Short records can be rejected by the existing filter before segmentation; the low-level function does not require filtering and correctly reports the lack of complete windows.

### Launch and local results

```bash
cd ~/Pulpit/ECG-APP
.venv/bin/python -m examples.segment_ecg
.venv/bin/python -m pytest
```

The script processes one full recording at a time and does not save X arrays to files. For a large database, the results of all recordings in RAM should not be gathered unnecessarily. CLI parameters: `--data-dir`, `--output-dir`, `--before-seconds`, `--after-seconds`. Regeneration requires a new directory, e.g. `--output-dir results/preprocessing/phase7_run2`: we do not overwrite existing images or JSON.

| Record | All annotations | Extracted windows | Non-beat annotations | Incomplete windows | Left / right boundary |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 2274 | 2271 | 1 | 2 | 1 / 1 |
| 101 | 1874 | 1864 | 9 | 1 | 1 / 0 |
| 200 | 2792 | 2600 | 191 | 1 | 0 / 1 |

Reasons for the exclusion of failures: 100 — `+`: 1; 101 — `+`: 1, `~`: 4, `|`: 4; 200 — `+`: 148, `~`: 43. Thus, together, 3, 10 and 192 annotations were omitted, respectively, from two separate categories (un hit and incomplete windows).

`results/preprocessing/phase7/` contains for each ID 100, 101, 200:

- `record_<ID>_raw_annotations.png`: the original ECG of both channels in 10–20 seconds with unchanged positions and expert symbols (the existing chart also shows grey non-flashes);
- `record_<ID>_heartbeat_segments.png`: the first three complete hits from this compartment, both channels, after filtering and Z-score. X axis is the time relative to the expert position; the red point and line at 0s indicate this annotation. The original sample number and the symbol are in the title of the panel;
- `segmentation_summary.json`: diagnostic numbers, configuration, shapes and positions of the examples shown; **is not the final export of dataset** and does not contain an X matrix.

The images are written in 300 dpi. They can be opened by clicking on the VS Code explorer. These are pictures of the cut-out by annotation, without clinical evaluation or model results.


### Phase 7 verification

`.venv/bin/python -m pytest`: **239 passed, 74 warnings in 38.55s** — 203 previous and 36 new tests. Warnings apply to pandas inside WFDB; no errors occurred. Tests include window length and alignment, precise and incomplete limits, rounding at other fs, various channels, original symbols and notes, source ID and optional patient group, blank results, rejection of NaN/Inf and incorrect data, no mutations and refit of the training scaler, default configuration, graph coordinates, and full records of 100/101/200. The syntax control of the new files through the compileall has passed.

The script of the examples ended with code 0, writing six PNG and diagnostic JSON. The graphs of the segments of all three recordings were viewed: position 0 s corresponds to the original annotation. In the second channel this is not always the maximum tilt; we do not move this point. We do not draw from examples of conclusions about clinical correctness or effectiveness of the future model. Dataset matrix has not been written and phase 8 has not been started.


## Phase 8 — mapping of original symbols to five AAMI-style classes

Added `src/label_mapping.py`, `examples/map_heartbeat_labels.py` and `tests/test_label_mapping.py`. The module reuses `SegmentedHeartbeats`, `segment_recording` and the existing preprocessing workflow. No signal is recomputed by label mapping. The `annotation_symbols` arrays retain the original case-sensitive WFDB symbols.

### Purpose, convention and sources

The grouping combines specific types of beats into five common entry categories for subsequent classification. It's not a rhythm diagnosis or a model assessment. Symbol definitions are checked in [official PhysioNet table](https://archive.physionet.org/physiobank/annotations.shtml) and the assignment in Table 1 of work [Das and Ari, 2014, ECG Beats Classification Using Mix of Features](https://onlinelibrary.wiley.com/doi/10.1155/2014/178436). We call them **AAMI-style**: no audit of the full, licensed text of EC57 nor do we declare the entire evaluation protocol to conform to the norm. There are different sets of records in the publications, including the exclusion of stimulator recordings; no such shutdowns are performed automatically here.

| Class | Index | Original symbols | Group interpretation |
| --- | ---: | --- | --- |
| N | 0 | N, L, R, e, j | Normal and related beats, including bundle branch blocks and atrial or junctional escape beats |
| S | 1 | A, a, J, S | Supraventricular ectopic beats |
| V | 2 | V, E | Ventricular agitation, including replacements |
| F | 3 | F | Fusion of a ventricular and a normal beat |
| Q | 4 | /, f, Q | Stimulated, stimulated and normal fusion and unclassified |

The order `CLASS_NAMES = ('N', 'S', 'V', 'F', 'Q')` is constant. The indexes are the contract of the project interface, not the numeric codes WFDB. N does not mean only a healthy heart, and Q does not mean any error or unknown symbol. `J` and `j`, `F` and `f`, `A` and `a` have different meanings. Normalization does not change labels.

### Unknown, not covered by map and non-hitting

`map_symbol(symbol)` and default `map_segments(segments)` stop with ValueError if the symbol is not assigned. There is no automatic assignment to N or Q. `B`, `n`, `r` are recognized stroke symbols in phase 7, but do not belong to the default map indicated by the design. They are clearly undirected. `?` (learning/unclassified during learning) is not the original `Q`; it is ignored by the existing phase 7 selection and it has not been added to Q. This policy may differ from extended maps found in other works.

`unknown_policy="mark"` retains every segment and means no assignment of `y=-1`, `mapped_classes="UNMAPPED"`. This is a technical marker, **not sixth grade and not the correct CNN target**. Before future use, Anna has to check `mapped_mask` and deal with such cases. We do not remove them automatically or balance them. The report provides `unmapped_symbol_counts` and the public percentage denominators.

Failures such as `+` (rhythm), `~` (quality) or `|` (artefact) are excluded earlier in segmentation. It is not possible to add them to their own map as hits by this API. The incomplete boundary windows have also been omitted in phase 7. Reports retain these reasons separately from symbols not sorted during mapping.

Configuration: `mapping={symbol: class_name, ...}` in `map_symbol`, `map_segments` and `summarize_recordings` replaces the entire default map rather than extending it quietly. Classes and their indexes remain constant. An example of conscious extension is `custom = {**DEFAULT_MAPPING, "r": "V"}`; it is not used in our results. The own map is validated, copied and arranged by determination; it should be kept with the data.

### The actual number of selected recordings

The following numbers refer to complete segments after phase 7, without balancing:

| Record | N | S | V | F | Q | Total segments | Unmapped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 100 | 2237 | 33 | 1 | 0 | 0 | 2271 | 0 |
| 101 | 1859 | 3 | 0 | 0 | 2 | 1864 | 0 |
| 200 | 1742 | 30 | 826 | 2 | 0 | 2600 | 0 |
| Total selected | 5838 | 66 | 827 | 2 | 2 | 6735 | 0 |

| Record | N [%] | S [%] | V [%] | F [%] | Q [%] |
| --- | ---: | ---: | ---: | ---: | ---: |
| 100 | 98,5029 | 1,4531 | 0,0440 | 0 | 0 |
| 101 | 99,7318 | 0,1609 | 0 | 0 | 0,1073 |
| 200 | 67,0000 | 1,1538 | 31,7692 | 0,0769 | 0 |

The percentages are involved in assigned segments; for these recordings it is also a share in all segments because there is no unmapped. The data are not an estimate of the frequency of diseases in the population. We do not count class weights or balance factors.

Original symbols of complete segments: 100 — N=2237, A=33, V=1; 101 — N=1859, A=3, Q=2; 200 — N=1742, A=30, V=826, F=2. The detailed numbers of all raw notations are separately in `original_symbol_counts.csv` and JSON; they should not be identified with the number of finished windows.

Compliance with phase 7:

- 100: 2274 annotations = 2271 segments + 1 failure (`+`) + 2 border windows;
- 101: 1874 = 1864 + 9 failures (`+`:1, `~`:4, `|`:4) + 1 edge window;
- 200: 2792 = 2600 + 191 failures (`+`:148, `~`:43) + 1 edge window.

Mapping did not reject any segment in these three recordings. Total classes agree exactly with the segmentation output.

### Structure ready for Anna's further work

```python
from src.data_loader import load_recording
from src.segmentation import segment_recording
from src.label_mapping import map_segments, class_distribution

segments = segment_recording(load_recording("100"))
labeled = map_segments(segments)  # default: error on non-map symbol
print(labeled.X.shape)           # (2271, 2, 252), same X as in segments
print(labeled.y.shape)           # (2271,), int64, classes 0..4
print(labeled.class_names)       # ('N', 'S', 'V', 'F', 'Q')
print(labeled.mapped_classes)    # original segments get group labels
print(labeled.segments.annotation_symbols)
print(class_distribution(labeled))
```

`LabeledHeartbeats` is a wrapper containing the existing `SegmentedHeartbeats` (without copying a large X-plate), `y`, `mapped_classes`, `class_names`, selected map and policy unknown. `mapped_mask` informs about the assignment. For each index and they are kept unchanged in `.segments`: original symbol, recording ID, sample position, annotation index, auxiliary note, available patient group, channel names and units, fs, report and preprocessing configuration. Nothing is sorted or reset with respect to X. No PyTorch dependencies were added, X conversion to float32 or final dataset export.

The patient groups are still **unsolved** (string blanks according to phase 7); the report gives the number of such segments. We do not create new patient IDs. Record ID alone does not guarantee patient separation — official [MIT-BIH document](https://physionet.org/content/mitdb/1.0.0/) describes 48 entries of 47 people and a joint patient records 201/202. We retain information for Anna, but we do not implement her patient maps or validations.

### A summary of all available records

```python
from src.label_mapping import summarize_recordings
summary = summarize_recordings()  # default all complete local records
# Alternatively, restrict the record selection:
summary = summarize_recordings(record_ids=["100", "101", "200"])
```

The function processes after one recording, uses the actual existing segmentation and returns small compilations per recording and sum. It does not connect ECG arrays in RAM and does not export anything. It reports all the source symbols of annotations separately from segment and unknown symbols. Repeated IDs in the list are rejected to prevent double counting. Exceptions with incorrect data are not ignored. The current results only apply to 100, 101, 200; we do not declare that a full set of all 48 recordings is performed.

The percentages of `class_percentages_of_mapped` have the denominator mapped_count; `class_percentages_of_segments` — all segments, including the unmapped. The sum of the latter may be <100% when there are symbols not allocated. For empty data percentages and numbers are 0; the order and presence of all five classes remains constant.

### Reproduction and output files

```bash
cd ~/Pulpit/ECG-APP
.venv/bin/python -m examples.map_heartbeat_labels
.venv/bin/python -m pytest
```

Outputs under `results/preprocessing/phase8/`:

- `original_symbols.png`: symbols of all annotations and complete segments separately for each recording;
- `aami_class_counts.png`: the number of five classes per recording and combined;
- `available_class_examples.png`: the actual segment of each current class, both channels, original symbol, ID and position; here all five classes occur cumulatively (Q comes from 101, F from 200);
- `class_distribution.csv`: 20 lines (three recordings and a total of × five classes), numbers and percentages with open denominators;
- `original_symbol_counts.csv`: all source symbols, number of annotations and segments and number of exclusions before mapping;
- `label_mapping_summary.json`: map, indices, numbers, segmentative reasons for exclusion, unresolved groups and metadata examples; it does not contain X and is not a final export of dataset.

Figures are exported at 300 dpi. The selection of the example is deterministic: the first available complete segment of the class in the order of records 100, 101, 200. We don't look for the prettiest runs; Q can present a highly disturbed signal. If the class does not exist, we do not create an artificial example — the script is missing. Open files in VS Code Explorer. Regeneration requires a new directory, e.g. `--output-dir results/preprocessing/phase8_run2`. The `--data-dir` option indicates the local base. The record does not overwrite existing results.

### Limitations

These are beat groups. The export does not identify AF rhythm or establish patient diagnoses. N and Q are heterogeneous, and the source symbols remain available. Counts depend on annotation version, record selection and boundary windows. Normalization remains per recording. A shared fit must not include validation or test patients. Offline and inference constraints from phases 5/7 still apply. At phase 8, the final export, balancing, augmentation, models, training, metrics and patient validation were outside scope.


### Phase 8 verification

Final `.venv/bin/python -m pytest`: **283 passed, 77 Warnings in 68.46s** (239 previous and 44 new tests). Warnings came from pandas inside WFDB; no errors occurred. New tests verify each of the 15 default map symbols, indices, determinism, unknown symbols and Sentinel, its own maps, the preservation of metadata and order, unresolved patient groups, numbers and both percentage denominators, empty inputs, incorrect metadata, aggregation without double counting, and true record segmentation 100/101/200.

Syntax control by compileall has passed. The script of examples ended with code 0 and generated three PNGs, two CSVs and diagnostic JSONs. All three images have been viewed. A total of 6735 complete segments and 6735 assigned labels; there were no unordered symbols. Examples of all five classes come from actual annotated windows. MIT-BIH files and previous preprocessing modules have not been changed. Phase 9 has not been started.


## Phase 9 - Class imbalance classes and optional tools only for training

Added `src/class_imbalance.py`, `examples/analyze_class_imbalance.py` and `tests/test_class_imbalance.py`. We use existing loader, filters, normalization, segmentation and default map from phase 8 unchanged. New analysis features adopt `LabeledHeartbeats`; they do not modify its ECG, labels, or metadata.

### Full analysis of actual local data

All **48 complete local recordings**, including paced recordings, were processed without further exclusions. Each recording was loaded, filtered and normalized with the existing settings, segmented into windows of 252 samples and mapped to the existing five classes. Processing was recording by recording and did not combine the entire X array in RAM. The counts come from the actual processed recordings.

| Class | Number of complete segments | Share [%] |
| --- | ---: | ---: |
| N | 90594 | 82,77053 |
| S | 2781 | 2,54084 |
| V | 7235 | 6,61020 |
| F | 802 | 0,73274 |
| Q | 8040 | 7,34569 |
| Total | 109452 | 100 |

Majority Class: **N**. Smallest nonempty class: **F**. N/F ratio = **112,96009975**, or about 113:1. There are no empty classes in the entire database. Descriptions `majority_classes` and `minority_nonempty_classes` return the letters to handle the draws correctly.

The default configurable tag `rare_count_threshold=1000` means **0 < number < 1000**, separately for the entire or single record analysed. Globally, it's F. This is not a clinical threshold or a balance selection rule. Empty classes are reported separately, they do not enter the denominator majority/minority. For an empty input, the quotient is `None` and the percentage is 0; at one empty class the quotient is 1. The percentages of the analysis relate only to Mapped segments. Unallocated labels -1 are counted separately, never as N/Q.

Global population audit:

```text
112647 total annotations
= 109452 complete segments
+ 3153 non-beat markers
+ 42 incomplete boundary windows

109452 complete segments = 109452 N/S/V/F/Q labels + 0 unmapped
```

This relationship was tested in each recording and the compatibility of the number after the total indices with the existing mapping report. Global numbers of original symbols in segments: `/`=7025, A=2546, E=106, F=802, J=83, L=8072, N=75022, Q=33, R=7255, S=2, V=7129, a=150, e=16, f=982, j=229. Q as a group therefore includes 8007 beats `/` or `f` and only 33 original Q. The entire Q group must not be identified solely with unclassified beats or disturbances.

### Differences between recordings

`recording_class_distribution.csv` covers all 48 records. It reports five class counts and percentages per record, rare and absent classes, majority and minority information, and the number of absent classes. Records and patients are distinct units.

Classes are recorded in the following number of recordings: N — 47, S — 32, V — 37, F — 17, Q — 9. In **46 of 48 records** missing at least one class. For F as many as 734 of 802 windows come from 208 and 213 records; such concentration does not mean a large variety of patients and is not solved by repetition of samples alone. List of recordings containing rare classes and list of missing classes are in JSON and table per record.

All 109452 patient groups remain unsolved as before. We keep the original recording ID, and `recording_patient_groups.csv` means groups as unresolved, without inventing identifiers. Reports per record retain preprocessing configuration and segmentation reasons for exclusion; existing `LabeledHeartbeats` retains full positions and source metadata. Record ID alone does not guarantee patient separation. Anna must first establish reliable patient groups, including the relationship of the 201/202 records described in the MIT-BIH documentation.

### Why class imbalance matters

A large number of N-beats can dominate the teaching, while mistakes on rare S/F will remain poorly visible as a result of the aggregate. Accuracy counts the correct decisions without taking into account that most examples may belong to one class: high value does not guarantee recognition of minorities. Accuracy, F1, AUPRC or other model metrics have not been implemented or calculated here. Their selection and subsequent evaluation belong to Anna. The global base rates are not an estimate of the frequency of arrhythmias in the clinical population.

### Possible strategies — analysis, unused pipeline training

| Strategy | Benefits | Disadvantages and risks for ECG |
| --- | --- | --- |
| Class weights | Keep all samples without expanding the ECG array | Also amplify erroneous or noisy rare-class labels. Heavy weights can make optimization harder. Patient diversity stays the same |
| Random oversampling | Simple and reproducible. Presents rare beats more often while preserving morphology | Repeats windows and patients, may encourage memorization and increases steps or samples. It adds no new information |
| Random undersampling | Reduces the number of samples and the cost of calculations | It can remove many useful and diverse N beats; alignment to the smallest class can be very lossy |
| Augmentation | Potentially increases the variety of training signals | The noise, scaling or time deformations can change P/QRS/T and the meaning of the label; they require separate justification and control. Augmentation and synthetic beats have not been implemented. |

For later experiments, a reasonable reference point is the weights of classes or controlled oversampling training; their advantage in this project has not been demonstrated. Aggressive undersampling of the whole majority can remove important data. Do not automatically combine strong weights and full oversampling because both methods can unduly increase the impact of the same minority. The choice of strategy, its intensity and the way it is used in the loss or sampler function belongs to Anna. We do not determine them on the basis of test results.

Resampling of the entire base prior to division threatens to leak — copies of the same beat and the patient can be found in different parts. The weights and distribution of the sampler also have to be based solely on the training. Validation and test retain the original distribution. See [official discussion of resampling and leakage](https://github.com/scikit-learn-contrib/imbalanced-learn/blob/master/doc/common_pitfalls.rst). No imbalanced-learning or scikit-learn dependencies were added.

### Analysis API

```python
from src.class_imbalance import analyze_database, analyze_labeled
report = analyze_database()  # a real full local base, without balancing
# report = analyze_database(record_ids=["100", "101", "200"])
# analyze_labeled(labelled) analyses an existing object without reprocessing.
```

`describe_counts` implements pure arithmetic and can be tested on small fixtures. However, the production reports of the script come exclusively from `analyze_database` and actual windows. The sums from phase 8 for 100/101/200 remain unchanged. The `progress` parameter allows you to observe the processing of recordings. We do not export the final dataset.

### Training tools: conditions of use and security restrictions

There is no default entry for balance or function automatically activated by analysis. Added:

- `make_training_subset(labeled, indices, *, partition, patient_split_confirmed)` requires explicit nonempty indices, `partition="train"`, `patient_split_confirmed=True`, resolved patient groups and valid labels 0..4.
- `training_class_weights(subset)` — counts only from the given training `n_train / (k_present * count_class)`. For absent classes it returns 0, without dividing by zero. This is a variant [model inverse-frequency](https://sklearn.org/stable/modules/generated/sklearn.utils.class_weight.compute_class_weight.html), where k is the number of classes present in the training; we do not count scales from the global table. The result is a dictionary of the class index → float, without implementation of the loss.
- `training_sampling_indices(subset, strategy=..., random_seed=...)` returns indices into the source `LabeledHeartbeats`. It creates no ECGs and does not return indices relative to the subset. Supply an explicit nonnegative seed. Retain the same library versions to reproduce the sample order.

`TrainingSubset` also stores original record IDs, patient groups, annotation positions and the source size. Both functions revalidate the contract. They reject a bare y vector, missing subset, unmapped label, validation or test partition, and unconfirmed patient separation.

**Limitation:** The API relies on the caller to confirm the split. It cannot establish whether the source was previously restricted to training, whether the patient groups are genuine, or whether any patient also appears in validation or test. Rejecting the full input is a safeguard against accidental use of the complete dataset. The modeling workflow is responsible for constructing and verifying the split. Never invent groups to pass validation.

Integrative template (variables are to determine Anna in advance; phase 9 does not create them):

```python
from src.class_imbalance import (
    make_training_subset, training_class_weights, training_sampling_indices,
)
train = make_training_subset(
    labeled_source_with_resolved_patient_groups,
    anna_train_indices,
    partition="train", patient_split_confirmed=True,
)
# The choice of strategy is Anna's, not a command to combine both methods:
weights = training_class_weights(train)
sampled_source_indices = training_sampling_indices(
    train, strategy="oversample", random_seed=42,
)
# Anna's later code can use source_indices to access X and y.
# Do not use this on validation/test and do not count scales from these parts.
```

These operations have not been performed on the actual complete set or have not been developed. Tool tests use small synthetic fixtures; the actual size of the analysis does not come from these fixtures. The lack of class in the training is a problem of data coverage, which weight 0 or repetition of samples will not solve. Using scales, age length, sampler and subsequent evaluation are Anna's duties. Preprocessing statistics should not be adapted globally to independent patients; the previous limits of normalization per recording are still valid.

### Reproduction and output files

```bash
cd ~/Pulpit/ECG-APP
.venv/bin/python -m examples.analyze_class_imbalance
.venv/bin/python -m pytest
```

Parameters: `--data-dir`, `--output-dir`, `--rare-count-threshold`. When re-generating, select a new directory, e.g. `--output-dir results/preprocessing/phase9_run2`; we do not overwrite existing files.

Outputs under `results/preprocessing/phase9/`:

- `class_counts.png` — actual global numbers;
- `class_percentages.png` — percentage shares;
- `class_counts_log.png` — number on the logarithmic axis; empty classes are omitted in this chart but remain in the table;
- `recording_class_heatmap.png` — 48 records × five classes, color ln(1+count) and numbers in cells are crude numbers; zero remains data zero;
- `class_distribution.csv` — 5 rows of numbers, shares and zero/rare flags;
- `recording_class_distribution.csv` — 48 rows with record-level counts and percentages, rare classes and missing classes.
- `recording_patient_groups.csv` — records preserved and openly unresolved patient groups;
- `segmentation_audit.csv` — the conformity of the sum of annotations, segments, mapped/unmapped and the reasons for exclusion in each record;
- `imbalance_summary.json` — full description report and configurations (without ECG and without global training scales).

The images are written in 300 dpi; you will open them in the VS Code explorer. All results are excluded by the existing Git `results/preprocessing/` rule. No database or map of AAMI has been changed and phase 10 has not been started.


### Phase 9 verification

The final `.venv/bin/python -m pytest` run recorded **321 passed, 80 warnings in 34.72s**, with 283 prior tests and 38 new tests. The warnings came from deprecated pandas calls in WFDB. Tests covered counts and percentages, ties, majority/minority cases, zeros, empty inputs, unmapped symbols, determinism, metadata, training selections, weighting, present and absent sampler classes, source indices and integration with recordings 100/101/200.

The full 48-record analysis exited with code 0 without calling balancing tools. The audit checked JSON counts and percentages and four CSV row counts (5, 48, 48, 48). Four figures were reviewed. No source signals or earlier artifacts were overwritten. The phase 9 scripts passed compileall. This phase preserved the AAMI map and did not add models, training, splitting, evaluation, augmentation, SMOTE or final export.


## Phase 10 — final export and transfer of dataset to Annie

The export was completed and independently read. The finished data are in ** `data/processed/ecg_dataset_v1/` **. The full interface manual, running example Python, groups of people, normalization, channel limitations and reproduction are in ** [`DATASET_FOR_ANNA.md`](../datasets/mit-bih/DATASET_FOR_ANNA.md) **.

### Final result

- 109452 complete segments with 48 recordings and 47 groups of people within MIT-BIH;
- Logical X `[109452, 2, 252]`, float32 and dimensionless. Labels y `[109452]`, int64.
- Classes N=90594, S=2781, V=7235, F=802, Q=8040, accurately in accordance with phase 9;
- all ECGs completed, labels 0–4, original symbols and expert positions retained;
- data are not balanced or broken down by harvest;
- 48 NPZ (one per recording), two JSONs and two CSVs: a total of 52 files, approximately 186.46 MiB;
- 3153 failings and 42 incomplete windows excluded according to earlier segmentation, without adding missing samples.

The recording is hardened to avoid connecting large arrays into RAM. Per-beat fields have the same number of rows; recording metadata (e.g. two channel names and five class names) have separate shapes. NPZ can be loaded without pickle by `load_record_shard` or `np.load(..., allow_pickle=False)`. X and y are immediately types consistent with NumPy's input to PyTorch; no model code has been added.

### Verified groups of persons

Added Versjonal file **`metadata/patient_groups.json`** and its copy in export. Sources: [official description of PhysioNet](https://physionet.org/content/mitdb/1.0.0/) and [original description of MIT-BIH](https://archive.physionet.org/physiobank/database/html/mitdbdir/intro.htm). They give 48 recordings from 47 people and a joint patient of 201/202.

201 and 202 have `mitdb_group_201_202`; other records — separate technical group tokens. It's not an imaginary actual patient ID. The separation of the other groups is due to the documented number of people and the public repetition of the pair, with one patient per record. The file distinguishes the relationship directly described (`explicit_same_subject_201_202`) from the `distinct_by_documented_cardinality`), it provides sources and limitations to this database. We don't know the real identities or connections outside of MIT-BIH.

Grouping is ready for Anna; split remains her job. Historical phase reports 7–9 correctly describe earlier lack of map. Final patient_groups are not unresolved. We do not create patient divisions or validation.

### Unchanged preprocessing and channel audit

Exporter calls existing `load_recording` → `segment_recording` (filtration, Z-score, windows) → `map_segments` → existing descriptive analysis → recording. No algorithms were duplicated and no default settings were changed. The exact configuration at each shard contains Butterworth parameters 0.5–45 Hz / order 4 / SOS / zero-phase / notch off, Z-score per recording and per channel after filtering (epsilon 1e-8, mean/std), window 90+162, shore policy and map version `mitdb-aami-style-v1`.

Per-recording normalization is offline and uses the complete recording. A global training-only strategy would require an explicit split and separate fitting. It was not used here. New recordings require compatible filtering context, settings, sampling rate and leads. A short real-time window supplies a different context. This phase did not implement model inference.

All names from unrelabelled headers are retained: MLII/V1 — 40 recordings; MLII/V5 — 2; V5/V2 — 2; MLII/V2 — 2; V5/MLII — 1; MLII/V4 — 1. Details are in `lead_configuration.csv`, JSON and NPZ. Record 114 has an inverted order against typical MLII on index 0. Channel indexes do not have uniform anatomic semantics throughout the base. The decision to handle differences in the future CNN belongs to Anna, without the silent overslip of channels by preprocessing.

### New files and reproduction

`src/prepare_dataset.py`, `tests/test_prepare_dataset.py`, `metadata/patient_groups.json` and [`DATASET_FOR_ANNA.md`](../datasets/mit-bih/DATASET_FOR_ANNA.md) have been created; this README has not been modified.

```bash
cd ~/Pulpit/ECG-APP
# Control of existing exports — does not record data:
.venv/bin/python -m src.prepare_dataset --verify-only

# Reproduction for the new catalog:
.venv/bin/python -m src.prepare_dataset \
  --output-dir data/processed/ecg_dataset_reproduced

.venv/bin/python -m pytest
```

The default export requires a full 48 recordings, a consistent grouping and a phase 9 abundance; the discrepancy stops it with an error, without inventing or removing segments for matching the sum. The API also allows outright small control exports `record_ids=["100"]` — the manifesto means then `scope="explicit_subset"` and does not declare compliance with the entire phase 9.

The existing output directory, even empty, is rejected. We do not overwrite it and do not delete partial files after failure: you should view it and indicate a new path. `dataset_metadata.json` is saved as last, with `status="complete"`. Hard track paths are relative to the export folder, so you can move it together with the manifest and metadata. The database or packages are not taken during export.

The manifest records Python and dependency versions, code and output hashes and SHA-256 for **676 source files** across the dataset tree. There are 206 files directly in the main source directory. Sources were hashed before and after export and stayed unchanged. `verify-only` rechecks shards, labels, groups, WFDB annotations, headers and source hashes. Git excludes datasets and exports. The small patient map and documentation are versioned.

### Final verification

Full `.venv/bin/python -m pytest`: **342 passed, 132 Warnings in 72.49s** — 321 previous and 21 new tests. Warnings come from outdated use of pandas inside WFDB; no errors occurred.

Phase 10 tests include dtypes and shapes, the finiteness of all shards, the common length of fields per beat, the required metadata, the preservation of original annotations and preprocessing values after the float32 conversion, the correct classes, configuration, the compatibility of abundance with phase 9, the common group 201/202, the reading and channel exceptions, the protection against overwriting, the deterministic repetition of exports in the same environment and the invariability of the entire database.

The independent CLI control was successful: 109452 segments / 48 recordings / 47 groups and compatible classes. The working read example for Anna was tested: X for 100 has `(2271, 2, 252)` float32, y `(2271,)` int64. The compatibility of the re-export concerns the identical entry and version of the environment; new versions of libraries can introduce small numerical differences. The float64 → float32 conversion is a conscious final format.

### Summary of phases 1-10 and limit of responsibility

| Phase | Completed scope |
| --- | --- |
| 1 | Inspection of the project, environment and local base |
| 2 | WFDB signal and annotation reading, data validation |
| 3 | Charts of channels and original annotations |
| 4 | Configurable offline filtering with optional notch |
| 5 | Z-score/Min-Max and saving and playing parameters |
| 6 | Synchronized comparisons of stages and statistics |
| 7 | Impact windows according to experts with metadata and border report |
| 8 | Public AAMI-style map and unordered symbol control |
| 9 | Complete class analysis and optional utilities only for training |
| 10 | Verified groups of persons, channel audit, full export and handoff |

The Data Engineering & ECG Preprocessing range of Magdalene in phases 1–10 is completed and tested. There are public data limitations: offline/per-recording standardization, various discharges, noise and artifacts, possible shore effects, imbalance and a small variety of certain classes, technical range of population groupings, and lack of clinical guarantee. These restrictions are not hidden by export. Anna is further responsible for model integration decisions, patient-separated division, training, balance only training, evaluation and Streamlit. None of these components have been implemented.


### Phase 10 re-verification of MIT-BIH

The existing export was preserved. Re-verification confirmed 109452 segments from 48 recordings and 47 groups with class counts matching phase 9. The 676 source hashes matched. Following verification, the existing loader and documented data interface remained available. Code hashes also matched the manifest. The historical suite recorded **342 passed, 132 warnings in 64.10s**, with warnings from pandas inside WFDB. The X/y and metadata readback example succeeded.

[`DATASET_FOR_ANNA.md`](../datasets/mit-bih/DATASET_FOR_ANNA.md) is supplemented by the range of MIT-BIH heartbeat classification only and the public field names corresponding to the specification. Export does not contain PTB-XL or rhythm classification labels; future extensions require separate data contracts and have not been implemented. Validated configurations have not been changed. The final report is written in [`FINAL_MITBIH_EXPORT_REPORT.md`](../datasets/mit-bih/FINAL_MITBIH_EXPORT_REPORT.md).
