# Performance of rhythm classification — decision after phase 11 audit

## Recommendation

Select **option B: separate rhythm classifier and existing stroke classifier in one ECG-APP framework**. This is a design recommendation based on a data audit, not the result of an experiment comparing models. The main rhythmic task to develop further on PTB-XL only after counting full metadata; keep completed MIT-BIH heartbeat dataset as a separate, unchanged product. Audit of MIT-BIH rhythms can be used for a limited AF pilot or subsequent external analysis, without promising a sufficient number of patients for all classes.

The AF/sinus tachycardia/sinus bradycardia/normal classes cannot currently be approved as sufficiently numerous in PTB-XL: their definitions are confirmed, but the full frequency and number of people are unknown. In MIT-BIH, sine tachycardia has no verified tag of its own, SBR has one patient, and at 10 s only one group provides sufficiently long VT fragments. These restrictions do not remove oversampling.

## Comparison of three options

| Option | Benefits | Barriers identified in the audit | Feasibility for the two-person project |
| --- | --- | --- | --- |
| A. One rhythm model from the combined windows of both bases | Potentially more data for truly common concepts | Incomplete code compatibility, other channels, context lengths and registration conditions, compartmental notes vs record, unknown PTB frequency, extremely few MIT patients in part of the target | Not as the first step. A common concept does not mean a ready-made common dataset |
| B. Separate rhythm and beat tasks in one framework | Preserves the completed AAMI export, keeps label units separate and reduces harmonization risk | Requires explicit input/output contracts and task-specific datasets | Most feasible staged option. Model design is outside this audit |
| C. PTB-XL pretraining and transfer to MIT-BIH | Could be a later experiment using a larger set. | Other targets and label resolution, 12 vs 2 drain variables, other windows and domains; necessary adaptation and evaluation belonging to Anna | Extended after reliable baseline; not justified as mandatory first step |

Option C does not have a confirmed advantage and does not solve the small number of people with SBR or long VT on its own. A common model could use base identity instead of rhythm characteristics if some classes would only occur in one domain. It is a design risk, not a found result of the model.

## Proposed ontology — public concepts, not new training targets

Keep the source code, database and unit of annotation as the basis. Do not overwrite AAMI N/S/V/F/Q. Names below is a proposal of the `rhythm-ontology-proposed-v1` version; no final class indexes were assigned or no new dataset generated.

- `atrial_fibrillation`: MIT aux AFIB / PTB SCP AFIB — concept compatibility, different granularity and certainty of annotation.
- `atrial_flutter`: MIT AFL / PTB AFLT — concept compatibility, do not merge with AF; MIT only three people.
- `sinus_bradycardia`: MIT SBR / PTB SBRAD — the concept's compatibility, but MIT single-member; the absence of a feasible independent distribution of patients of this class in the base itself.
- `sinus_rhythm_explicit`: MIT N / PTB SR — conditional compatibility with the importance of overt sinus rhythm. This is not a healthy patient or normal ECG. Do not transfer STACH/SBRAD/SARRH to this category without an explicit hierarchical rule.
- `sinus_tachycardia`: directly PTB STACH; no confirmed equivalent of MIT. SVTA and VT tag cannot replace it.
- `sinus_arrhythmia`: directly PTB SARRH; do not automatically exit MIT N or RR variables.

Further source codes to hold separately, e.g. `mitdb:VT`, `mitdb:SVTA`, `mitdb:VFL`, `ptbxl:SVTAC`, `ptbxl:PSVT`, `ptbxl:SVARR`. Do not identify general supraventricular arrhythmia with supraventricular tachycardia or sinus tachycardia. BIGU and TRIGU in PTB have an unspecified origin and are not automatically chamber B/T with MIT. PACE emphasizes the proper functioning of the stimulant, MIT P only stimulated rhythm — their consolidation would require a conscious wider goal of "pacing present", with a loss of detail. This integration has not been implemented.

BII and 2AVB can serve a separate task of AV block, but are not labels of sinus bradycardia. WPW/PREX is a separate pre-excitation axis. Form statements PAC/PVC in PTB describe the presence of wakes in the record, and the A/V symbols in MIT indicate individual samples — they are not a ready common target of rhythm.

### Public uncertainty and co-existence

For each future observation keep `label_source`, `source_code`, `granularity`, original score, validation status and `label_status`. UNKNOWN is a status of lack of knowledge, not a normal and non-negative AF class. Unsolved states and transition boundaries remain marked.

The PTB SCP can be multi-ethical; the current audited examples include even jointly AFIB/AFLT. Do not force softmax mutual exclusivity by arbitrary choice of the first label. When you get a full CSV, you have to decide: keep the multi-label, whether to openly create a subset with a clear single rhythm and report rejections. It's a decision to define a target, requiring justification with Anna and the guardian. The lack of a key in the incomplete report is not an automatically confirmed negative. Score 0 is an unknown likelihood, not a zero probability of code occurrence.

## What can truly be harmonized?

AFIB, AFL/AFLT and SBR/SBRAD have a direct conformity of the description of the concept. N/SR is only possible with a clear definition of open sinus rhythm and without identifying with normal healthy ECG. None of these compliances confirms the uniformity of the entire 10 s PTB or guarantees a sufficient number of different persons. There is no confirmed MIT tag for STACH. For VT there is no dedicated code among the 12 rhythm-flagged SCP; this does not mean a zero clinical frequency throughout PTB.

Therefore, the answer is: ** the possible common dictionary of a part of concepts, but no basis to automatically merge the two bases into one complete set of proposed classes**. The Matrix of accurate compliance and deficiencies is in [`RHYTHM_LABEL_COMPATIBILITY.csv`](../../../results/dataset_audits/rhythm/RHYTHM_LABEL_COMPATIBILITY.csv).

## The closest practical step — only after approval

1. Obtain the complete `ptbxl_database.csv` and `scp_statements.csv` for version 1.0.3 and record their provenance and hashes.
2. Recalculate the presence of codes, destinations patient_id, their coexistence, the distribution of likelihood, human validation, and the coverage of folds. Do not divide data or choose a model.
3. Confirm the feasibility of AFIB/STACH/SBRAD/SR at the level of various patients, not only the number of records.
4. In a separate approved phase, prepare a small audit of the PTB-XL signals and the versified pipeline rhythm; only then full preprocessing/export. The model and all divisions still belong to Anna.

At this stage we stop after the audit, without performing the above extensions.

## Sources

- https://physionet.org/content/ptb-xl/1.0.3/
- https://physionet.org/content/ptb-xl/1.0.3/scp_statements.csv
- https://physionet.org/content/ptb-xl/1.0.3/ptbxl_database.csv — only partial preview, without full counting.
- https://archive.physionet.org/physiobank/annotations.shtml
- Local WFDB results in `results/preprocessing/phase11_rhythm_audit/`.
