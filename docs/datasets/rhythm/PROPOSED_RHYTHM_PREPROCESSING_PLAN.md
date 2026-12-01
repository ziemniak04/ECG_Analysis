# Proposed rhythm preprocessing — plan, without signal implementation

## Preserved baseline

The existing `data/processed/ecg_dataset_v1/` remains the MIT-BIH heartbeat dataset with 109452 `[2,252]` windows at 360 Hz, per-recording Z-score and five AAMI groups. Keep the beat labels distinct from AF, tachycardia and bradycardia. Existing modules, maps and reports were preserved. This document proposes future work.

## Technical compatibility audit

| Property | Local MIT-BIH | PTB-XL 1.0.3 documentation and header | Implication |
| --- | --- | --- | --- |
| fs | 360 Hz | 500 Hz and 100 Hz version | A common sampler requires explicit resampling; the same index must not be treated as the same time |
| Longitude | 650000 samples per record, approx. 30 min | 10 s per record | MIT has a long context, PTB short record; do not move statistics and filtering without border effects control |
| Channels | 2, variables MLII/V1/V2/V4/V5, reversed order in 114 | 12 standard removals, example heading I, II, III, AVR, AVL, AVF, V1–V6 | MLII is not physically identical to standard II; do not resemble semantics by transforming |
| Units | Physical mV from WFDB headers | Header 00001_hr: gain 1000/mV, with documented 1 µV/LSB resolution | Use the scale in the header. Normalized amplitudes cannot be interpreted as mV |
| Annotations | Aux + markers delimit states. Beat labels carry sample positions | Recording-level SCP labels, often multilabel, with likelihood and validation fields | A recording label does not establish exact episode boundaries |
| People | 47 groups, including the documented 201/202 pair | patient_id and official strat_fold | Keep dataset-specific ID namespaces. Cross-dataset identities are unknown |
| Conditions | Long ambulatory tape recordings with artifacts and possible channel changes | Short resting 12-lead clinical ECG | Resampling and normalization cannot remove the domain difference |

The values from this column are verified in documentation and one header, not from measurements of all signals. Each future file must be checked, not to assume order on the basis of the table itself.

## Is a common module possible?

**Yes, as shared pure numerical operations and separate base adapters; not as automatic label merge.** Existing filters and ECGNormalizer accept fs and arrays `[samples, channels]`, so their mathematics can also be used for other channels after conscious selection of configurations. The current loader is specific to local three-digit MIT-BIH records; PTB needs its own path adapter and metadata. It has not been implemented here.

Separate future configurations `heartbeat-mitdb-v1` and `rhythm-proposed-v1`; keep source recording, base, original channels, physical units, original times, provenance labels and public types of missing/uncertain. Do not create default classification names from the heart rate thresholds themselves.

## Proposed order of the future data phase

1. Check the version and completeness of the full PTB-XL CSVs, SCP codes, patient_id, recommended folds, quality and validation fields, and co-labels. Establish class feasibility before reviewing signals.
2. Agree with Anna the unit of observation and label policy. For PTB, the natural starting point is a full record of 10 s with multiple entries. The final list of classes and their indexes requires full metadata; now remains the proposal.
3. Only after the approval of a small signal pilot: the correct WFDB scale, channels and quality, no clipping, length and NaN/Inf. Without full download in phase 11.
4. A separate implementation of the rhythm adapter, alignment tests and future exports. Do not change the pipeline’s heartbeat. Anna later sets the model and division of patients.

## Windows and Rhythm Limits — Proposal

For MIT-BIH, consider 10-second excerpts entirely within explicitly annotated rhythm states. Do not cross UNKNOWN or a state boundary. The proposal still requires a safety margin around boundaries. Keep shorter episodes in the audit and consider a separate short-event target. Avoid padding their labels to 10 s with a different rhythm. The final state is right-censored at EOF. Repeated or overlapping windows from one patient are dependent. This phase did not generate those windows.

PTB: A single full record of 10 s has no rhythm boundaries. Keep the label as a statement-level/weak temporal label. Do not pretend to be sure that each sample contains the same rhythm. Records with multiple rhythms require a clear multi-label policy or review and documented exclusion in a future, separate variant. Do not select the label solely on the basis of the maximum likelihood when 0 means unknown.

## Fs, channels and filters — parameters for approval, not change defaults

- For a simple future PTB baseline you can consider the available version of 100 Hz and keep all 12 withdrawals in this task. 500 Hz version is an alternative if you need greater detail; this has not been resolved with an experiment.
- For a possible common task with MIT, you need to clearly determine the target fs and anti-aliasing resampling and time coordinates. It is not enough to shorten the vector or duplicate the sample. No resampling has now been implemented.
- Do not reduce 12 channels to two after the index position itself. Selection of drop-offs and limitations of MLII vs II should be discussed, not masked by their name. Maintaining two entry contracts is easier than forcing one model.
- The current 0.5–45 Hz is technically verified for heartbeat MIT, not as an optimal set for all PTB tasks. For rhythm you need to watch the P, QRS and RR behavior and artifacts at a 10-second record. Filter can suppress important details of morphology; this requires control, without a clinical declaration of correctness.
- At 100 Hz, Nyquist is 50 Hz. Check the spectrum and consider aliasing before selecting a filter. Do not add a 50/60 Hz notch after downsampling. The existing filter rejects a notch at or above Nyquist. Reassess settings designed for 360/500 Hz before using them at 100 Hz.
- Zero-phase filtering is offline. Short recordings have different boundary effects from long Holter recordings. MIT-BIH can use the permitted full context before displaying or cutting a snippet. PTB-XL provides 10 s. Keep the filter context within each independent recording or future partition.

## Normalization

The current heartbeat dataset remains unchanged: a separate mean/std full of about 30 minutes of record and channel. Simple application of an identical function to the PTB will give statistics from 10 s rather than 30 min — formally the same transformation does not mean the same domain.

A separate future rhythm workflow could use Z-score per 10-second observation and per channel as an offline baseline. This proposal preserves existing preprocessing. Use the same context at validation and inference and fit pooled statistics only on training data if that option is chosen.

Each future export must clearly describe fs, units, channels, range of statistics, filtering context, window limits and label semantics. Thus, the new procedure can be consistently reconstructed without the secret use of future samples not available in the target use.

## Data gate before next phase

For each proposed class, establish the actual PTB-XL record and patient counts, label quality, co-occurrence and signal duration or coverage. Padding, oversampling and heart rate thresholds do not add patients or missing rhythms. Unreported episodes remain unknown. In MIT-BIH the scarcity of independent patients for SBR and 10 s VT limits feasibility and cannot be corrected with a random split.

The next step should remain PTB-XL metadata; full preprocessing and model require separate consent. After access, only two CSV files can be downloaded into the new directory, without signals:

```bash
cd ~/Pulpit/ECG-APP
.venv/bin/python - <<'PY'
from pathlib import Path
from urllib.request import urlopen
folder = Path('results/preprocessing/phase11_ptb_metadata_download')
folder.mkdir(parents=True, exist_ok=False)
for name in ('ptbxl_database.csv', 'scp_statements.csv'):
    with urlopen('https://physionet.org/files/ptb-xl/1.0.3/' + name, timeout=60) as response:
        content = response.read(10 * 1024 * 1024 + 1)
    if len(content) > 10 * 1024 * 1024:
        raise ValueError('Unexpected metadata size; refusing to download more')
    with (folder / name).open('xb') as output:
        output.write(content)
PY
.venv/bin/python -m examples.audit_rhythm_datasets \
  --ptb-database results/preprocessing/phase11_ptb_metadata_download/ptbxl_database.csv \
  --scp-statements results/preprocessing/phase11_ptb_metadata_download/scp_statements.csv \
  --output-dir results/preprocessing/phase11_rhythm_audit_with_metadata
```

These instructions describe future work. DNS blocked the download in the audit environment. The CSV audit does not train models or process waveforms. Verify dataset counts and file hashes once the original files are available.

## Sources

- https://physionet.org/content/ptb-xl/1.0.3/
- https://physionet.org/content/ptb-xl/1.0.3/scp_statements.csv
- https://physionet.org/content/ptb-xl/1.0.3/records500/00000/00001_hr.hea
- https://archive.physionet.org/physiobank/database/html/mitdbdir/intro.htm
- https://archive.physionet.org/physiobank/annotations.shtml
- Local WFDB annotation audit in `results/preprocessing/phase11_rhythm_audit/`.
