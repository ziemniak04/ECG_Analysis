# Phase 14 full PTB-XL export plan

At the time of writing, the phase 13 pilot had read zero waveforms because DNS
was unavailable. The full export required separate approval after completion of
the original-data pilot. Passing tests with temporary data did not satisfy that
condition.

1. Download only the 16 files in the phase 13 manifest. Run the adapter in a
   fresh directory and check eight valid exports, four plots, and coverage of
   SR, AFIB, STACH and SBRAD. Verify units, lead order, boundary effects, finite
   values, normalization statistics, and agreement with patient IDs and folds
   from the CSVs. Document any replacement of an unsuccessful recording.
2. Freeze the configuration and record hashes for the code and metadata.
   Version and justify filter changes. Preserve MIT-BIH behavior. Examine
   0.5–45 Hz filtering at 100 Hz with the 50/60 Hz notch disabled.
3. Establish waveform download scope after phase 14 approval. Before waveform
   checks, the phase 12 cohort included 19,605 recordings from 17,223 patients
   with exactly one of the 12 rhythm codes, drawn from the four target classes.
   Record the reason for each missing, corrupt or excluded record and reconcile
   the final counts.
4. Use a separate versioned directory and stream one recording or a small
   shard at a time. Store float32 `X` of shape `[n,12,1000]`, int64 `y` of
   shape `[n]`, aligned IDs and original SCP statements, full configuration,
   quality metadata and source hashes. Record successes and failures in a
   manifest. Support readback without pickle and protect the earlier exports.
5. Keep complete 10-second recordings from `records100` at 100 Hz. Apply
   Z-score independently per recording and lead after filtering. Future
   recordings require the same offline procedure. Keep AAMI beat segmentation
   separate and avoid fitting normalization across patients.
6. Retain `patient_id`, `ecg_id`, `strat_fold`, original codes and likelihoods.
   A missing label or zero likelihood does not confirm absence. Verify
   patient/fold consistency without creating additional splits. Training,
   fold usage and training balance are modeling decisions.
7. Verify dtypes, dimensions, counts, leads, units, finite values, deterministic
   output, readback and source preservation. After export, report the actual
   distributions and document the data interface for Anna. CNN training or
   evaluation is outside the scope.

## Limitations

Rhythm labels describe a complete 10-second window and can be uncertain. The
exclusive cohort limits representativeness, and a short pilot can miss rare
failures. Normalization removes the original amplitude scale. The 100 Hz
signals have limited bandwidth, and offline filtering requires the entire
window. Resting 12-lead PTB-XL and ambulatory MIT-BIH differ in recording
conditions and task. Visual checks do not establish clinical or model
performance.

See the phase 12 reports, the [phase 13 pilot report](PTBXL_PREPROCESSING_PILOT_REPORT.md),
the [pilot configuration and manifest](../../../results/dataset_audits/ptb-xl/)
and [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/).
