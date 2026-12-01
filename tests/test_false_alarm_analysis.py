"""Synthetic evaluation cases, independent of patient recordings."""

import csv
import json

import pytest

from src.false_alarm_analysis import aggregate, evaluate_beats, match_peaks, write_reports


def score(detections=(), predictions=(), positions=(), symbols=(), **options):
    return evaluate_beats(**{
        "detected_peaks": detections,
        "classified_peaks": detections,
        "predicted_classes": predictions,
        "annotation_positions": positions,
        "annotation_symbols": symbols,
        "sample_count": 3600,
        "fs": 1000,
        **options,
    })


def test_matching_prioritizes_cardinality_then_distance():
    assert match_peaks([90, 100], [95, 101], 5) == [(0, 0), (1, 1)]
    assert match_peaks([80, 96], [100], 20) == [(1, 0)]
    assert match_peaks([150, 250], [100, 300], 50) == [(0, 0), (1, 1)]
    assert match_peaks([151], [100], 50) == []


def test_duplicate_detections_are_matched_only_once():
    result = score([100, 100], ["N", "V"], [100], ["N"])
    assert result["counts"]["matched_beats"] == 1
    assert result["counts"]["tn"] == 1
    assert result["counts"]["fp"] == 0
    assert result["extra_by_predicted_class"] == {"V": 1}


def test_binary_metrics_class_errors_and_unverified_alerts():
    positions = [300, 600, 900, 1200, 1500, 1800, 2100, 2400]
    result = score(
        [*positions[:-1], 3000], ["N", "V", "V", "N", "F", "Q", "V", "S"],
        [*positions, 2700], ["N", "N", "A", "V", "/", "V", "r", "V", "+"],
    )
    counts = result["counts"]
    assert [counts[key] for key in ("tp", "fp", "tn", "fn")] == [1, 1, 1, 1]
    assert counts["excluded_q_pairs"] == 2
    assert counts["predicted_q"] == counts["reference_q"] == 1
    assert counts["missed_abnormal_beats"] == counts["unmatched_alert_indications"] == 1
    assert counts["excluded_unmapped_pairs"] == 1
    assert result["matched_confusion"]["S"]["V"] == 1
    assert result["ignored_nonbeat_symbols"] == {"+": 1}
    assert result["unmapped_beat_symbols"] == {"r": 1}
    assert result["metrics"] == {
        "precision": 0.5, "recall": 0.5, "specificity": 0.5, "fpr": 0.5, "fdr": 0.5,
        "false_positive_indications_per_hour": 1000, "end_to_end_alert_recall": 0.25,
    }


def test_no_abnormal_beats_or_predicted_alerts():
    result = score([300], ["N"], [300], ["N"])
    assert result["counts"]["tn"] == 1
    assert result["metrics"]["precision"] is None
    assert result["metrics"]["recall"] is None
    assert result["metrics"]["fdr"] is None
    assert result["metrics"]["fpr"] == 0


def test_missing_and_unclassified_peaks_have_separate_counts():
    result = score([20, 500], ["N"], [20, 500, 900], ["V", "N", "A"], classified_peaks=[500])
    assert result["counts"]["matched_beats"] == 2
    assert result["counts"]["missed_beats"] == 1
    assert result["counts"]["unclassified_detections"] == 1
    assert result["matched_confusion"]["V"]["NO_PREDICTION"] == 1
    assert result["metrics"]["end_to_end_alert_recall"] == 0
    result = score(positions=[300], symbols=["V"])
    assert result["counts"]["detected_beats"] == 0
    assert result["missed_by_class"] == {"V": 1}


@pytest.mark.parametrize("options", [
    {"sample_count": 0}, {"fs": float("nan")}, {"tolerance_ms": -1},
    {"detected_peaks": [3600]}, {"detected_peaks": [400, 300]},
    {"annotation_positions": [300]}, {"classified_peaks": [300], "predicted_classes": ["Q"]},
])
def test_invalid_inputs(options):
    with pytest.raises(ValueError):
        score(**options)


def test_aggregation_and_reports(tmp_path):
    fp = score([300], ["V"], [300], ["N"])
    tn = score([300, 600], ["N", "N"], [300, 600], ["N", "N"], sample_count=7200)
    pooled = aggregate([fp, tn])
    assert pooled["counts"]["fp"] == 1
    assert pooled["metrics"]["fpr"] == pytest.approx(1 / 3)
    assert pooled["metrics"]["false_positive_indications_per_hour"] == pytest.approx(1000 / 3)
    report = {"recordings": [{"record_id": "100", "model": "mitbih", **fp}]}
    output = tmp_path / "reports"
    write_reports(report, output)
    assert json.loads((output / "summary.json").read_text()) == report
    with (output / "per_recording.csv").open(newline="") as file:
        row = next(csv.DictReader(file))
        assert [row[key] for key in ("fp", "fp_s", "fp_v", "fp_f")] == ["1", "0", "1", "0"]
    with pytest.raises(FileExistsError):
        write_reports(report, output)


def test_comparison_reads_wfdb_and_reuses_detected_peaks(tmp_path, monkeypatch):
    from unittest.mock import Mock

    import numpy as np
    import wfdb

    from src import false_alarm_analysis as analysis
    from src.ml import inference

    fs = 360
    rng = np.random.default_rng(4)
    samples = rng.normal(0, 0.1, (2000, 2))
    peaks = np.array([20, 400, 800, 1200, 1950])
    wfdb.wrsamp("100", fs=fs, units=["mV"] * 2, sig_name=["MLII", "V5"], p_signal=samples,
                fmt=["16"] * 2, write_dir=str(tmp_path))
    wfdb.wrann("100", "atr", sample=peaks, symbol=["N", "N", "V", "A", "N"],
               write_dir=str(tmp_path))
    monkeypatch.setattr(analysis, "validation_records", lambda *_, **__: ["100"])
    detector = Mock(return_value=peaks)
    monkeypatch.setattr(inference, "detect_peaks", detector)

    report = analysis.compare_validation(tmp_path, tmp_path / "unused-cache.npz")
    detector.assert_called_once()
    assert list(report["models"]) == ["mitbih", "mitbih_rr"]
    for row in report["recordings"]:
        assert row["counts"]["detected_beats"] == 5
        assert row["counts"]["matched_beats"] == 5
        assert row["counts"]["classified_beats"] == 3
        assert row["counts"]["unclassified_detections"] == 2


@pytest.mark.parametrize("fault", [None, "missing_shard", "bad_checksum", "wrong_group"])
def test_recover_validation_from_export(tmp_path, monkeypatch, fault):
    import numpy as np

    from src.false_alarm_analysis import recording_splits, validation_records
    from src.ml import data
    from src.prepare_dataset import load_patient_groups, sha256_file

    directory = tmp_path / "recordings"
    directory.mkdir()
    metadata = load_patient_groups()["recordings"]
    validation = {"102", "116", "118", "203", "208", "214", "230"}
    test = {"107", "124", "201", "202", "209", "223", "233", "234"}
    shards = []
    split_rows = {part: [] for part in ("train", "val", "test")}
    offset = 0
    for record_id, group in sorted(metadata.items()):
        part = "val" if record_id in validation else "test" if record_id in test else "train"
        support = {
            "102": [12928, 101, 1822, 374, 2091],
            "107": [14816, 727, 1630, 33, 2078],
        }.get(record_id, [1, 0, 0, 0, 0])
        labels = np.repeat(np.arange(5), support)
        patient = "wrong" if fault == "wrong_group" and record_id == "102" else group["patient_group"]
        path = directory / f"{record_id}.npz"
        np.savez(path, y=labels, record_ids=np.repeat(record_id, len(labels)),
                 patient_groups=np.repeat(patient, len(labels)))
        shards.append({"record_id": record_id, "count": len(labels), "sha256": sha256_file(path)})
        split_rows[part].extend(range(offset, offset + len(labels)))
        offset += len(labels)

    if fault == "bad_checksum":
        shards[0]["sha256"] = "invalid"
    if fault == "missing_shard":
        (directory / "100.npz").unlink()
    manifest = {"status": "complete", "scope": "all_48_records", "shards": shards}
    (tmp_path / "dataset_metadata.json").write_text(json.dumps(manifest), encoding="utf-8")
    monkeypatch.setattr(data, "mitbih_group_split", lambda *_: {
        part: np.array(rows) for part, rows in split_rows.items()
    })

    if fault is None:
        assert validation_records(split_export=directory) == sorted(validation)
        memberships = recording_splits(split_export=directory)
        assert {record for record, part in memberships.items() if part == "test"} == test
        assert {record for record, part in memberships.items() if part == "train"} == set(metadata) - validation - test
        assert set(p.name for p in tmp_path.iterdir()) == {"recordings", "dataset_metadata.json"}
    else:
        message = {"missing_shard": "original MIT-BIH shards", "bad_checksum": "checksum mismatch",
                   "wrong_group": "inconsistent patient grouping"}[fault]
        with pytest.raises(ValueError, match=message):
            validation_records(split_export=directory)



def test_q_only_pairs_have_undefined_binary_ratios():
    result = score([300, 600], ["Q", "Q"], [300, 600], ["N", "V"])
    assert result["counts"]["scored_pairs"] == 0
    assert result["counts"]["excluded_q_pairs"] == 2
    assert all(result["metrics"][name] is None
               for name in ("precision", "recall", "specificity", "fpr", "fdr"))
    assert result["metrics"]["end_to_end_alert_recall"] == 0


def test_standalone_comparison_stops_before_touching_held_out_record(monkeypatch, tmp_path):
    from src import false_alarm_analysis as analysis

    monkeypatch.setattr(analysis, "validation_records", lambda *args, **kwargs: ["107"])
    with pytest.raises(ValueError, match="blocked"):
        analysis.compare_validation(tmp_path, tmp_path / "unused.npz")
