"""Reference-based rhythm evaluation for existing PTB-XL predictions."""

import json
from collections import Counter
from dataclasses import dataclass
from numbers import Integral
from pathlib import Path

import numpy as np

from src.ptbxl_metadata import load_ptb_metadata, propose_exclusive_cohort
from src.ptbxl_rhythm import CLASS_NAMES, EXPECTED_LEADS, load_rhythm_record

TEST_BLOCKED = "Held-out PTB-XL test recordings are blocked in this panel."


def development_split(fold):
    if not isinstance(fold, Integral) or isinstance(fold, bool) or not 1 <= fold <= 10:
        raise ValueError("Invalid PTB-XL strat_fold.")
    if fold == 10:
        raise ValueError(TEST_BLOCKED)
    return "val" if fold == 9 else "train"


@dataclass(frozen=True)
class RhythmOutcome:
    ecg_id: int
    split: str
    reference: str
    prediction: str
    binary_outcome: str

    @property
    def exact_match(self):
        return self.reference == self.prediction


def evaluate_rhythm(ecg_id, fold, reference, prediction):
    split = development_split(fold)
    if reference not in CLASS_NAMES or prediction not in CLASS_NAMES:
        raise ValueError("Evaluation requires a single supported reference and prediction.")
    outcome = {
        (False, False): "TN", (False, True): "FP",
        (True, False): "FN", (True, True): "TP",
    }[reference != "SR", prediction != "SR"]
    return RhythmOutcome(ecg_id, split, reference, prediction, outcome)


def aggregate_rhythms(outcomes):
    """Summarize distinct ECGs within one development split."""
    rows = list(outcomes)
    if len(rows) < 2:
        raise ValueError("Aggregate metrics require at least two recordings.")
    if len({row.ecg_id for row in rows}) != len(rows):
        raise ValueError("Aggregate metrics require distinct recordings.")
    if len({row.split for row in rows}) != 1 or rows[0].split not in ("train", "val"):
        raise ValueError("Aggregate metrics require a single development split.")
    counts = Counter(row.binary_outcome for row in rows)
    tp, fp, tn, fn = (counts[key] for key in ("TP", "FP", "TN", "FN"))

    def ratio(numerator, denominator):
        return numerator / denominator if denominator else None

    fp_classes = Counter(row.prediction for row in rows if row.binary_outcome == "FP")
    return {
        "split": rows[0].split, "n_recordings": len(rows),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
        "specificity": ratio(tn, tn + fp), "fpr": ratio(fp, tn + fp),
        "fdr": ratio(fp, tp + fp),
        "false_positives_by_rhythm": {label: fp_classes[label] for label in CLASS_NAMES if label != "SR"},
        "exact_matches": sum(row.exact_match for row in rows),
    }


def load_reference_index(metadata_dir, manifest_path):
    """Read the original labels and bind them to a complete export manifest."""
    metadata = load_ptb_metadata(metadata_dir)
    manifest = json.loads(Path(manifest_path).read_text(encoding="utf-8"))
    if (manifest["status"] != "complete"
            or manifest["dataset"]["metadata_provenance"]["files"] != metadata.provenance["files"]):
        raise ValueError("The PTB-XL export manifest does not match the original metadata.")
    records = {row["ecg_id"]: row for row in manifest["records"]}
    audit = propose_exclusive_cohort(metadata)
    if len(records) != len(manifest["records"]) or set(records) != {
        row["ecg_id"] for row in audit["record_audit"] if row["proposed_label"] is not None
    }:
        raise ValueError("The PTB-XL export manifest has an inconsistent record inventory.")
    references = {}
    for path, row in zip(metadata.records["filename_lr"], audit["record_audit"]):
        entry = records.get(row["ecg_id"])
        if entry is not None and (
            entry["strat_fold"], entry["patient_id"], entry["label"]
        ) != (row["strat_fold"], row["patient_id"], row["proposed_label"]):
            raise ValueError("A PTB-XL manifest entry conflicts with the original metadata.")
        references[path + ".hea"] = (row, entry)
    return metadata, references


def evaluate_recording(analysis, header, waveform_root, metadata, references):
    """Score only the existing prediction for a checksum-verified source window."""
    header = Path(header)
    relative = header.relative_to(waveform_root).as_posix()
    if relative not in references:
        raise ValueError("The selected recording has no verified PTB-XL identity.")
    row, entry = references[relative]
    development_split(row["strat_fold"])
    if entry is None:
        reasons = {
            "no_rhythm_statement": "No reference rhythm is available.",
            "multiple_rhythm_statements": "The reference contains multiple rhythm labels.",
            "single_rhythm_outside_proposed_targets": "The reference rhythm is outside the four supported classes.",
        }
        raise ValueError(reasons[row["proposal_status"]])

    result = analysis["result"]
    predictions = np.asarray(result["pred"])
    raw = np.asarray(analysis["raw"])
    if (analysis["fs"] != 100 or raw.shape != (1000, 12)
            or tuple(analysis["lead_names"]) != EXPECTED_LEADS
            or not np.array_equal(result["starts"], [0]) or result["unused_samples"] != 0
            or predictions.shape != (1,) or predictions.dtype.kind not in "iu"
            or not 0 <= predictions[0] < len(CLASS_NAMES)):
        raise ValueError("Evaluation requires one complete native PTB-XL rhythm window.")
    source = load_rhythm_record(metadata, row["ecg_id"], waveform_root)
    if source.source_hashes != entry["source_hashes"] or not np.array_equal(raw, source.raw):
        raise ValueError("The analyzed signal does not match the verified PTB-XL recording.")
    return evaluate_rhythm(row["ecg_id"], row["strat_fold"], row["proposed_label"],
                           CLASS_NAMES[predictions[0]])
