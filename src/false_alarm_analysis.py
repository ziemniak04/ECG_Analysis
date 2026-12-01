"""Evaluate MIT-BIH beat indications on continuous, expertly annotated ECG."""

import argparse
import csv
import json
from bisect import bisect_left, bisect_right
from collections import Counter
from math import floor, isfinite
from numbers import Integral
from pathlib import Path

from src.label_mapping import DEFAULT_MAPPING
from src.visualization import BEAT_SYMBOLS

ALERT_CLASSES = frozenset(("S", "V", "F"))
TOLERANCE_MS = 150
MODELS = ("mitbih", "mitbih_rr")
VALIDATION_IDS = frozenset(("102", "116", "118", "203", "208", "214", "230"))
TEST_IDS = frozenset(("107", "124", "201", "202", "209", "223", "233", "234"))
CONFUSION_LABELS = ("N", "S", "V", "F", "Q", "UNMAPPED", "NO_PREDICTION")


def match_peaks(detected, reference, tolerance_samples):
    """Return index pairs maximizing matches, then minimizing total absolute error.

    For sorted positions an optimal assignment can be chosen in time order.
    A Fenwick tree tracks the best chain ending before each reference index.
    Updates for one detection are deferred so it cannot extend its own chain.
    """
    if not isinstance(tolerance_samples, Integral) or tolerance_samples < 0:
        raise ValueError("Tolerance must be a nonnegative integer sample count")
    for positions in (detected, reference):
        if any(a > b for a, b in zip(positions, positions[1:])):
            raise ValueError("Peak positions must be in time order")

    scores = [(0, 0)]
    links = [None]
    tree = [0] * (len(reference) + 1)

    def best_before(index):
        best = 0
        while index:
            candidate = tree[index]
            if (*scores[candidate], -candidate) > (*scores[best], -best):
                best = candidate
            index -= index & -index
        return best

    for i, sample in enumerate(detected):
        start = bisect_left(reference, sample - tolerance_samples)
        stop = bisect_right(reference, sample + tolerance_samples)
        pending = []
        for j in range(start, stop):
            previous = best_before(j)
            count, negative_error = scores[previous]
            scores.append((count + 1, negative_error - abs(sample - reference[j])))
            links.append((i, j, previous))
            pending.append((j + 1, len(links) - 1))
        for index, candidate in pending:
            while index < len(tree):
                if scores[candidate] > scores[tree[index]]:
                    tree[index] = candidate
                index += index & -index

    pairs = []
    end = best_before(len(reference))
    while end:
        i, j, end = links[end]
        pairs.append((i, j))
    return pairs[::-1]


def _ratio(numerator, denominator):
    return numerator / denominator if denominator else None


def _metrics(counts, seconds):
    tp, fp, tn, fn = (counts[k] for k in ("tp", "fp", "tn", "fn"))
    return {
        "precision": _ratio(tp, tp + fp),
        "recall": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "fpr": _ratio(fp, tn + fp),
        "fdr": _ratio(fp, tp + fp),
        "false_positive_indications_per_hour": _ratio(fp, seconds / 3600),
        "end_to_end_alert_recall": _ratio(tp, counts["reference_alert_beats"]),
    }


def _positions(values, sample_count):
    positions = list(values)
    if any(not isinstance(p, Integral) or not 0 <= p < sample_count for p in positions):
        raise ValueError("Peak and annotation positions must be in-range integer samples")
    return [int(p) for p in positions]


def evaluate_beats(
    *, detected_peaks, classified_peaks, predicted_classes, annotation_positions,
    annotation_symbols, sample_count, fs, tolerance_ms=TOLERANCE_MS,
):
    """Score existing predictions without loading a model or modifying its results.

    Classified peaks must be a subsequence of detected peaks. If equal sample
    positions are supplied, each prediction is assigned to the first unused
    detection at that sample. The production detector returns unique positions.
    """
    if not isinstance(sample_count, Integral) or sample_count <= 0 or not isfinite(fs) or fs <= 0:
        raise ValueError("Recording requires a positive sample count and sampling rate")
    if not isfinite(tolerance_ms) or tolerance_ms < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    detected = _positions(detected_peaks, sample_count)
    classified = _positions(classified_peaks, sample_count)
    positions = _positions(annotation_positions, sample_count)
    predictions = list(predicted_classes)
    symbols = list(annotation_symbols)
    if len(positions) != len(symbols) or len(classified) != len(predictions):
        raise ValueError("Positions and labels must have matching lengths")
    if any(label not in CONFUSION_LABELS[:5] for label in predictions):
        raise ValueError("Unexpected prediction class")
    if any(a > b for a, b in zip(positions, positions[1:])):
        raise ValueError("Annotations must be in time order")

    if any(a > b for a, b in zip(detected, detected[1:])):
        raise ValueError("Detections must be in time order")
    labels = ["NO_PREDICTION"] * len(detected)
    start = 0
    for peak, label in zip(classified, predictions):
        index = bisect_left(detected, peak, lo=start)
        if index == len(detected) or detected[index] != peak:
            raise ValueError("Classified peaks must be a subsequence of detections")
        labels[index] = label
        start = index + 1

    reference = []
    truth = []
    ignored = Counter()
    unmapped = Counter()
    for position, symbol in zip(positions, symbols):
        if symbol not in BEAT_SYMBOLS:
            ignored[symbol] += 1
            continue
        label = DEFAULT_MAPPING.get(symbol, "UNMAPPED")
        if label == "UNMAPPED":
            unmapped[symbol] += 1
        reference.append(position)
        truth.append(label)

    tolerance_samples = floor(tolerance_ms * fs / 1000)
    pairs = match_peaks(detected, reference, tolerance_samples)
    matched_detected = {i for i, _ in pairs}
    matched_reference = {j for _, j in pairs}
    missed = Counter(label for j, label in enumerate(truth) if j not in matched_reference)
    extra = Counter(label for i, label in enumerate(labels) if i not in matched_detected)
    confusion = {label: dict.fromkeys(CONFUSION_LABELS, 0) for label in CONFUSION_LABELS[:-1]}
    counts = dict.fromkeys(("tp", "fp", "tn", "fn", "excluded_q_pairs", "excluded_unmapped_pairs",
                           "excluded_no_prediction_pairs"), 0)
    for i, j in pairs:
        expected, predicted = truth[j], labels[i]
        confusion[expected][predicted] += 1
        if expected == "UNMAPPED":
            counts["excluded_unmapped_pairs"] += 1
        elif expected == "Q" or predicted == "Q":
            counts["excluded_q_pairs"] += 1
        elif predicted == "NO_PREDICTION":
            counts["excluded_no_prediction_pairs"] += 1
        elif expected in ALERT_CLASSES:
            counts["tp" if predicted in ALERT_CLASSES else "fn"] += 1
        else:
            counts["fp" if predicted in ALERT_CLASSES else "tn"] += 1

    counts.update(
        detected_beats=len(detected), classified_beats=len(classified),
        unclassified_detections=len(detected) - len(classified),
        reference_beats=len(reference), matched_beats=len(pairs),
        missed_beats=sum(missed.values()), extra_peaks=sum(extra.values()),
        reference_alert_beats=sum(label in ALERT_CLASSES for label in truth),
        missed_abnormal_beats=sum(missed[label] for label in ALERT_CLASSES),
        unmatched_alert_indications=sum(extra[label] for label in ALERT_CLASSES),
        predicted_q=predictions.count("Q"), reference_q=truth.count("Q"),
        fp_s=confusion["N"]["S"], fp_v=confusion["N"]["V"], fp_f=confusion["N"]["F"],
        scored_pairs=sum(counts[k] for k in ("tp", "fp", "tn", "fn")),
    )
    seconds = float(sample_count / fs)
    return {
        "duration_seconds": seconds,
        "counts": counts,
        "metrics": _metrics(counts, seconds),
        "matched_confusion": confusion,
        "missed_by_class": dict(missed),
        "extra_by_predicted_class": dict(extra),
        "ignored_nonbeat_symbols": dict(ignored),
        "unmapped_beat_symbols": dict(unmapped),
    }


def aggregate(rows):
    """Pool numerators and time across records evaluated by the same model."""
    if not rows:
        raise ValueError("No evaluated recordings")
    seconds = sum(row["duration_seconds"] for row in rows)
    counts = {key: sum(row["counts"][key] for row in rows) for key in rows[0]["counts"]}
    result = {"duration_seconds": seconds, "counts": counts, "metrics": _metrics(counts, seconds)}
    result["matched_confusion"] = {
        expected: {predicted: sum(row["matched_confusion"][expected][predicted] for row in rows)
                   for predicted in CONFUSION_LABELS}
        for expected in CONFUSION_LABELS[:-1]
    }
    for key in ("missed_by_class", "extra_by_predicted_class", "ignored_nonbeat_symbols",
                "unmapped_beat_symbols"):
        totals = Counter()
        for row in rows:
            totals.update(row[key])
        result[key] = dict(totals)
    return result


def _read_export_split_arrays(recordings_dir, record_ids):
    """Read only split metadata from the original, checksummed export shards."""
    import numpy as np

    from src.prepare_dataset import sha256_file

    directory = Path(recordings_dir)
    manifest = json.loads((directory.parent / "dataset_metadata.json").read_text(encoding="utf-8"))
    entries = {row["record_id"]: row for row in manifest["shards"]}
    if (manifest["status"] != "complete" or manifest["scope"] != "all_48_records"
            or set(entries) != record_ids or len(manifest["shards"]) != len(record_ids)
            or {p.stem for p in directory.glob("*.npz")} != record_ids):
        raise ValueError("Expected all original MIT-BIH shards and their complete export manifest")
    arrays = []
    for record_id, entry in sorted(entries.items()):
        path = directory / f"{record_id}.npz"
        if sha256_file(path) != entry["sha256"]:
            raise ValueError(f"Export checksum mismatch for record {record_id}")
        with np.load(path, allow_pickle=False) as shard:
            y, groups, records = (shard[key] for key in ("y", "patient_groups", "record_ids"))
        if (y.shape != (entry["count"],) or groups.shape != y.shape or records.shape != y.shape
                or set(records) != {record_id}):
            raise ValueError(f"Invalid split arrays for export record {record_id}")
        arrays.append((y, groups, records))
    return tuple(np.concatenate(column) for column in zip(*arrays))


def recording_splits(split_cache=None, *, split_export=None):
    """Reconstruct record membership without scoring any recordings."""
    import numpy as np

    from src.ml.data import assert_no_leakage, mitbih_group_split
    from src.prepare_dataset import load_patient_groups

    if (split_cache is None) == (split_export is None):
        raise ValueError("Provide exactly one split source")
    original_groups = {
        record_id: entry["patient_group"]
        for record_id, entry in load_patient_groups()["recordings"].items()
    }
    if split_export is None:
        with np.load(split_cache, allow_pickle=False) as cache:
            y, groups, records = (cache[key] for key in ("y", "groups", "record_ids"))
    else:
        y, groups, records = _read_export_split_arrays(split_export, set(original_groups))
    if (y.ndim != 1 or groups.shape != y.shape or records.shape != y.shape
            or y.dtype.kind not in "iu" or np.any((y < 0) | (y > 4))):
        raise ValueError("Invalid split arrays or MIT-BIH labels")
    for record in np.unique(records):
        if set(groups[records == record]) != {original_groups.get(str(record))}:
            raise ValueError(f"Split source has inconsistent patient grouping for record {record}")
    if set(records) != set(original_groups):
        raise ValueError("Split source must contain the full original MIT-BIH record set")
    split = mitbih_group_split(y, groups)
    assert_no_leakage(split, groups)
    parts = {part: set(records[idx].tolist()) for part, idx in split.items()}
    if {part: len(ids) for part, ids in parts.items()} != {"train": 33, "val": 7, "test": 8}:
        raise ValueError("Split source does not reproduce the documented record counts")
    if set(parts["test"]) != TEST_IDS:
        raise ValueError("Split source does not reproduce the documented test records")
    if parts["val"] != VALIDATION_IDS:
        raise ValueError("Split source does not reproduce the verified validation records")
    for part, expected in (("val", [12934, 101, 1822, 374, 2091]),
                           ("test", [14823, 727, 1630, 33, 2078])):
        if np.bincount(y[split[part]], minlength=5).tolist() != expected:
            raise ValueError(f"Split source does not reproduce the saved {part} class counts")
    memberships = {record: part for part, ids in parts.items() for record in ids}
    if len(memberships) != sum(map(len, parts.values())):
        raise ValueError("A recording appears in multiple splits")
    return memberships


def validation_records(split_cache=None, *, split_export=None):
    """Return the original validation cohort for the standalone comparison."""
    return sorted(record for record, part in recording_splits(
        split_cache, split_export=split_export,
    ).items() if part == "val")


def compare_validation(data_root, split_cache=None, tolerance_ms=TOLERANCE_MS, *, split_export=None):
    """Run both pretrained beat models on the same verified validation inputs."""
    import numpy as np

    from src.data_loader import inspect_recordings, load_recording, locate_data_dir
    from src.ml import inference as inf

    if not isfinite(tolerance_ms) or tolerance_ms < 0:
        raise ValueError("Tolerance must be finite and nonnegative")
    ids = validation_records(split_cache, split_export=split_export)
    if TEST_IDS.intersection(ids):
        raise ValueError("Held-out MIT-BIH records are blocked in validation comparison")
    directory = locate_data_dir(data_root)
    inventory = inspect_recordings(directory)
    unavailable = [record_id for record_id in ids if inventory.get(record_id, True)]
    if unavailable:
        raise ValueError(f"Missing WFDB companions for validation records: {', '.join(unavailable)}")
    models = {name: inf.load_model(name) for name in MODELS}
    if any(tuple(model.class_names) != CONFUSION_LABELS[:5] or model.in_channels != 2
           for model in models.values()):
        raise ValueError("Expected two-channel checkpoints with the MIT-BIH class order")
    if any(model.thresholds is None or len(model.thresholds) != len(model.class_names)
           or not np.isfinite(model.thresholds).all() or np.any(model.thresholds <= 0)
           for model in models.values()):
        raise ValueError("Both models require valid saved thresholds")

    rows = []
    for record_id in ids:
        record = load_recording(record_id, directory)
        if record.sampling_frequency != inf.MITBIH_FS or record.signals.shape[1] != 2:
            raise ValueError(f"Expected native 360 Hz two-channel MIT-BIH data for {record_id}")
        if not any(symbol in DEFAULT_MAPPING for symbol in record.annotation_symbols):
            raise ValueError(f"No mapped expert beat annotations for {record_id}")
        _, normalized = inf.prepare(record.signals, record.sampling_frequency)
        try:
            peaks = inf.detect_peaks(normalized, record.sampling_frequency)
        except ValueError as exc:
            raise ValueError(f"Detector could not process validation record {record_id}: {exc}") from exc
        eligible = (peaks >= inf.BEFORE) & (peaks + inf.AFTER <= len(normalized))
        for name, model in models.items():
            classes = []
            classified = []
            if eligible.any():
                prediction = inf.classify_beats(model, normalized, peaks)
                classified = prediction["peaks"]
                classes = [model.class_names[index] for index in prediction["pred"]]
            metrics = evaluate_beats(
                detected_peaks=peaks, classified_peaks=classified, predicted_classes=classes,
                annotation_positions=record.annotation_positions, annotation_symbols=record.annotation_symbols,
                sample_count=len(record.signals), fs=record.sampling_frequency, tolerance_ms=tolerance_ms,
            )
            rows.append({"record_id": record_id, "model": name, **metrics})

    return {
        "split": "val",
        "split_source": "verified_npz_export" if split_export is not None else "original_cache",
        "record_ids": ids,
        "tolerance_ms": tolerance_ms,
        "sampling_frequency_hz": inf.MITBIH_FS,
        "tolerance_samples": floor(tolerance_ms * inf.MITBIH_FS / 1000),
        "detector": "Existing MIT-BIH XQRS pipeline on the first channel.",
        "definitions": {
            "alert_classes": sorted(ALERT_CLASSES),
            "non_alert_class": "N",
            "binary_population": "Matched pairs with mapped, non-Q truth and prediction only.",
            "matching": "One-to-one, maximum cardinality then minimum total sample distance.",
            "fp_per_hour": "Matched N-to-alert indications divided by full recording hours.",
            "end_to_end_alert_recall": "Matched alert-to-alert pairs divided by all reference alert beats.",
            "undefined_rate": "null",
        },
        "models": {
            name: {
                "epoch": model.epoch,
                "thresholds": dict(zip(model.class_names, model.thresholds.tolist())),
                "aggregate": aggregate([row for row in rows if row["model"] == name]),
            }
            for name, model in models.items()
        },
        "recordings": rows,
    }


def write_reports(report, output_dir):
    """Write standalone reports in a new directory, refusing existing destinations."""
    destination = Path(output_dir).resolve()
    legacy = (Path(__file__).resolve().parents[1] / "results/ml").resolve()
    if destination == legacy or legacy in destination.parents:
        raise ValueError("The existing ML reports directory is reserved")
    rows = [
        {"record_id": row["record_id"], "model": row["model"],
         "duration_seconds": row["duration_seconds"], **row["counts"], **row["metrics"]}
        for row in report["recordings"]
    ]
    if not rows:
        raise ValueError("No evaluated recordings to report")
    summary = json.dumps(report, indent=2, allow_nan=False) + "\n"
    destination.mkdir(parents=True, exist_ok=False)
    with (destination / "per_recording.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (destination / "summary.json").write_text(summary, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True, type=Path)
    split = parser.add_mutually_exclusive_group(required=True)
    split.add_argument("--split-cache", type=Path)
    split.add_argument("--split-export", type=Path, help="Original export's recordings directory")
    parser.add_argument("--output-dir", default=Path("results/false_alarm_analysis"), type=Path)
    parser.add_argument("--tolerance-ms", default=TOLERANCE_MS, type=float)
    args = parser.parse_args()
    try:
        report = compare_validation(
            args.data_root, args.split_cache, args.tolerance_ms, split_export=args.split_export,
        )
        write_reports(report, args.output_dir)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.exit(1, f"{exc}\n")


if __name__ == "__main__":
    main()
