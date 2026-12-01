# Proposal for PTB-XL rhythm labels after audit of actual metadata

> **Historical phase document.** See the [final ECG data validation report](../../preprocessing/FINAL_ECG_DATA_VALIDATION_REPORT.md) for the completed export.

## Recommended initial target

For a feasible university project, I propose four named record labels:

- **SR — sine rhythm**: Comparative class of overt sinus rhythm, not "healthy patient" or NORM.
- **AFIB — atrial fibrillation**: atrial fibrillation.
- **STACH — sine tachycardia**: sinus tachycardia, without identification with SVTAC/PSVT/SVARR or VT.
- **SBRAD — sine bradycardia**: sinus bradycardia, without being identified with AV block or any other free rhythm.

The metadata have sufficient patient diversity and non-zero coverage of all folds to consider teaching these classes. There was no universal arbitrary threshold for the number of patients. We set rules and scope before modeling, without Accuracy/F1 results or selection of hyperparameters on the test.

## Multilabel or mutually exclusive multiclass labels?

**The entire original PTB-XL should be considered as multilabel.** In 143 ECG there are many rhythm codes, including 17 common AFIB/AFLT. There is no basis for a global attribution of each ECG to one class or to choose the largest likelihood. Score 0 means unknown certaints and is standard present in many rhythm entries.

**For the first, clearly limited task, I recommend the optionally exclusive multi-class to an openly audited cohort of unambiguous codes.** The rule of the proposal: exactly one code among ALL 12 rhythm-flagged SCPs, belonging to four objectives. It is not enough exactly one code of four targets if the record includes an additional PACE, AFLT or another rhythm. Diagnostic/form and quality are preserved, are not the basis for exclusion in this proposal.

A full multilabel approach follows the original dataset structure. It would require explicit policies for negative and missing labels and for label semantics when the class set is narrowed. It would also require separate training and evaluation. The initial named-rhythm task can proceed under the exclusive contract. Agree the contract with Anna and the supervisor. This phase implemented no architecture, loss function or split.

“Unanimity” means a single code written here, not confirmation of a uniform rhythm in each sample or clinically flawless annotation. Many heart recognitions can still coexist in selected records. We do not change all patient records to one type of rhythm.

## Counts before and after the proposed selection

| Code | Recordings before | Patients before | Recordings after | Patients after | Patients after in folds 9 / 10 |
| --- | ---: | ---: | ---: | ---: | ---: |
| SR | 16748 | 15035 | 16687 | 14986 | 1532 / 1500 |
| AFIB | 1514 | 1245 | 1484 | 1220 | 119 / 128 |
| STACH | 826 | 782 | 805 | 763 | 79 / 77 |
| SBRAD | 637 | 616 | 629 | 608 | 59 / 60 |

After the proposal: **19605 records of 17223 people**. Sums of people per class may be larger than the number of different people in the cohort: the same person may have different rhythms in other ECGs. 346 such people were detected for four selected labels. These are not co-occurring labels in one selected record or a leak between folds.

The reasons for ineligible for the proposal are separate and preserved for all 21799 records:

| Reason | Recordings |
| --- | ---: |
| No rhythm code | 769 |
| More than one rhythm code | 143 |
| Single rhythm code outside the proposed four | 1282 |
| Proposed eligibility | 19605 |

No actual records have been removed from the metadata, their labels have been rewritten, or the construction of the final dataset. `proposed_cohort_audit.csv` retains every record, patient_id, original codes, and proposed status. No thresholds were used for likelihood, quality, or demographic filters. No lack of code was considered to be a confirmed normal rhythm. Original entries and values are also in `original_statements_and_quality.jsonl`.

## AFLT — an important objective, but not in the first mandatory version

AFLT appears in **73 recordings from 56 patients**. Original folds 9 and 10 contain only 3 and 6 distinct patients respectively. The same exclusivity rule as for the core classes leaves **36 recordings from 30 patients**, with **2 patients in fold 9 and 2 in fold 10**. This illustrates limited patient diversity. The analysis did not impose a threshold of 100 patients or claim that a few patients suffice for a reliable generalization estimate.

The `core_plus_aflt` alternative contains 19641 recordings from 17243 distinct patients. Other class counts are as above. The JSON reports this counterfactual cohort without constructing a training set. AFLT could be a separate future target with more compatible data or a different design agreed with Anna and the supervisor. Keep AFLT distinct from AFIB, and distinguish numbers of windows from numbers of patients.

## Other codes

- **SARRH:** 772 records / 757 people; after a clear rule of 765 / 750. The variant with this class has 20370 records and 17828 people, with 75/76 SARRH patients in folds 9/10. The data allows consideration of fifth grade, but sinus arrhythmia can be physiological, so it should not be automatically treated as “heart disease”. I recommend as an optional extension after a four-class goal.
- **PACE ** 294 / 237 — the condition of a properly functioning stimulator, except for the initial objective of AF/tachy/brady ; it is not a missing normal class.
- **SVARR:** 157 / 148 — broad supraventrical arrhythmia, too unspecific to be called specific sinus tachycardia or PSVT.
- **BIGU:** 82 / 79 — undetermined bigemina; it is not automatically attributable to ventricular meaning.
- **SVTAC:** 27 / 27, **PSVT:** 24 / 24, **TRIGU:** 20 / 20 — few people and usually 2–3 in folds 9/10; I do not propose them as mandatory separate classes in the first version. Their postponement does not imply clinical insignificance or absence of such states.

We do not choose classes solely on the basis of the number of records. Definitions, possible heterogeneity and number of patients and coverage of folds are public in the main CSV. All original codes remain available for further decisions.

## Certificates and quality

The value of 0 occurs at all 16748 SR, 637 SBRAD and 772 SARRH, as well as 1466 of 1514 AFIB. Score filter>0 would remove the relevant labels and is not used. PACE and AFLT have a different score distribution, so one threshold should not be treated as a comparable criterion between rhythms. Likelihood is not a probability of the model output nor a verified measure of the certificate of all codes.

In phase 13, it is worth to watch a small piloting of signals with the preservation of validation/quality fields and evaluate clipping, channels and artifacts. At this stage, no records were rejected based on quality and no diagnosis was prescribed from the report text. It is not possible to remove or correct cases based on later model test errors without an explicit, separate data protocol.

## Folds and responsibilities of Anna

All 18869 patients have one consistent strat_fold each. Keep this metadata and the official recommendation of folds 1–8 for training, 9 for validation and 10 for testing. This phase did not create split arrays or lists.

## Sources and artifacts

- [PTB-XL 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) and [SCP definitions](https://physionet.org/content/ptb-xl/1.0.3/scp_statements.csv).
- Original local CSVs, with hashes and validation in [`PTBXL_METADATA_AUDIT.md`](PTBXL_METADATA_AUDIT.md).
- [`PTBXL_RHYTHM_CLASS_COUNTS.csv`](../../../results/dataset_audits/ptb-xl/PTBXL_RHYTHM_CLASS_COUNTS.csv), [`PTBXL_RHYTHM_PATIENT_COUNTS.csv`](../../../results/dataset_audits/ptb-xl/PTBXL_RHYTHM_PATIENT_COUNTS.csv) and [`PTBXL_LABEL_COOCCURRENCE.csv`](../../../results/dataset_audits/ptb-xl/PTBXL_LABEL_COOCCURRENCE.csv).
- Full results of both extension and fold variants in `results/preprocessing/phase12_ptbxl_metadata_audit/`.

The earlier MIT-BIH AAMI and the phase 11 audit remain unchanged; we do not mix the impact and rhythm labels.
