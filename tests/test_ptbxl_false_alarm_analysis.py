"""Tests for recording-level PTB-XL false indications."""

from pathlib import Path
from unittest.mock import Mock

import numpy as np
import pytest

from src import ptbxl_false_alarm_analysis as evaluation
from src.ptbxl_rhythm import EXPECTED_LEADS, LoadedRhythmRecord


@pytest.mark.parametrize(("reference", "prediction", "outcome", "exact"), [
    ("SR", "SR", "TN", True),
    ("SR", "AFIB", "FP", False),
    ("SR", "STACH", "FP", False),
    ("SR", "SBRAD", "FP", False),
    ("AFIB", "SR", "FN", False),
    ("SBRAD", "SBRAD", "TP", True),
    ("AFIB", "STACH", "TP", False),
])
def test_record_outcomes(reference, prediction, outcome, exact):
    result = evaluation.evaluate_rhythm(1, 9, reference, prediction)
    assert (result.binary_outcome, result.exact_match, result.split) == (outcome, exact, "val")


def test_aggregate_is_split_specific_and_uses_recordings():
    pairs = [("SR", "SR"), ("SR", "AFIB"), ("SR", "STACH"), ("SR", "SBRAD"),
             ("AFIB", "SR"), ("AFIB", "STACH"), ("AFIB", "AFIB")]
    rows = [evaluation.evaluate_rhythm(i, 1, *pair) for i, pair in enumerate(pairs)]
    assert evaluation.aggregate_rhythms(rows) == {
        "split": "train", "n_recordings": 7, "tp": 2, "fp": 3, "tn": 1, "fn": 1,
        "precision": 2 / 5, "recall": 2 / 3, "specificity": 1 / 4,
        "fpr": 3 / 4, "fdr": 3 / 5, "false_positives_by_rhythm": {"AFIB": 1, "STACH": 1, "SBRAD": 1},
        "exact_matches": 2,
    }
    undefined = evaluation.aggregate_rhythms([
        evaluation.evaluate_rhythm(i, 9, "SR", "SR") for i in range(2)
    ])
    assert all(undefined[key] is None for key in ("precision", "recall", "fdr"))
    with pytest.raises(ValueError, match="at least two"):
        evaluation.aggregate_rhythms(rows[:1])
    with pytest.raises(ValueError, match="distinct"):
        evaluation.aggregate_rhythms([rows[0], rows[0]])
    with pytest.raises(ValueError, match="single development split"):
        evaluation.aggregate_rhythms([rows[0], evaluation.evaluate_rhythm(8, 9, "SR", "SR")])


@pytest.mark.parametrize(("status", "fold", "expected"), [
    ("no_rhythm_statement", 9, "No reference rhythm"),
    ("multiple_rhythm_statements", 9, "multiple rhythm"),
    ("single_rhythm_outside_proposed_targets", 9, "outside the four"),
    ("proposed_eligible", 10, "Held-out PTB-XL"),
])
def test_ineligible_references_are_rejected_before_waveform_read(monkeypatch, status, fold, expected):
    read = Mock()
    monkeypatch.setattr(evaluation, "load_rhythm_record", read)
    root = Path("data/ptbxl")
    relative = "records100/00000/00001_lr.hea"
    references = {
        relative: ({"strat_fold": fold, "proposal_status": status},
                   {} if status == "proposed_eligible" else None),
    }
    with pytest.raises(ValueError, match=expected):
        evaluation.evaluate_recording({}, root / relative, root, None, references)
    read.assert_not_called()


@pytest.mark.parametrize("mismatch", [None, "signal", "hash", "window", "leads"])
def test_verification_binds_existing_prediction_to_complete_window(monkeypatch, mismatch):
    raw = np.ones((1000, 12))
    hashes = {"00001_lr.hea": "header", "00001_lr.dat": "data"}
    read = Mock(return_value=LoadedRhythmRecord(
        identity={}, channel_names=EXPECTED_LEADS, sampling_frequency=100,
        source_hashes={} if mismatch == "hash" else hashes,
        raw=np.zeros_like(raw) if mismatch == "signal" else raw,
    ))
    monkeypatch.setattr(evaluation, "load_rhythm_record", read)
    root = Path("data/ptbxl")
    relative = "records100/00000/00001_lr.hea"
    metadata = object()
    references = {relative: ({"ecg_id": 1, "strat_fold": 9, "proposed_label": "AFIB"},
                             {"source_hashes": hashes})}
    analysis = {
        "fs": 100, "raw": raw, "lead_names": EXPECTED_LEADS[::-1] if mismatch == "leads" else EXPECTED_LEADS,
        "result": {"starts": [2 if mismatch == "window" else 0], "pred": [2], "unused_samples": 0},
    }
    if mismatch:
        with pytest.raises(ValueError, match="complete native|does not match"):
            evaluation.evaluate_recording(analysis, root / relative, root, metadata, references)
        assert read.call_count == (0 if mismatch in {"window", "leads"} else 1)
    else:
        out = evaluation.evaluate_recording(analysis, root / relative, root, metadata, references)
        assert (out.reference, out.prediction, out.binary_outcome, out.exact_match) == (
            "AFIB", "STACH", "TP", False,
        )
        read.assert_called_once_with(metadata, 1, root)
