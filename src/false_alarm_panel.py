"""Streamlit display for reference-based ECG beat and rhythm evaluation."""

import csv
import json
from bisect import bisect_left
from hashlib import sha256
from io import StringIO
from math import isclose, isfinite
from pathlib import Path
from struct import error as StructError
from tempfile import TemporaryDirectory
from zipfile import BadZipFile

import numpy as np
import streamlit as st
import wfdb

from src.false_alarm_analysis import (
    DEFAULT_MAPPING, MODELS, TEST_IDS, VALIDATION_IDS, evaluate_beats, match_peaks, recording_splits,
)
from src.data_loader import locate_data_dir
from src.ml import data as ml_data
from src.prepare_dataset import sha256_file
from src.ptbxl_false_alarm_analysis import evaluate_recording, load_reference_index
from src.visualization import BEAT_SYMBOLS

NO_REFERENCE = "False indications cannot be verified without matching expert annotations."
VERIFIED_REFERENCE = "Verified MIT-BIH"
USER_REFERENCE = "User-supplied (expert provenance unverified)"
DOWNLOAD_LABEL = "Download evaluation report (CSV)"
SPLIT_LABELS = {"train": "Training", "val": "Validation"}
METRIC_HELP = {
    "tp": "True positives are matched reference S, V or F beats predicted as S, V or F.",
    "fp": "False positives are matched reference N beats predicted as S, V or F.",
    "tn": "True negatives are matched reference N beats predicted as N.",
    "fn": "False negatives are matched reference S, V or F beats predicted as N.",
    "precision": "Of scored predictions of S, V or F, the fraction with an S, V or F reference. TP / (TP + FP).",
    "recall": "Also called sensitivity. Of scored reference S, V or F beats, the fraction predicted as S, V or F. TP / (TP + FN).",
    "specificity": "Of scored reference N beats, the fraction predicted as N. TN / (TN + FP).",
    "fpr": "False positive rate is the fraction of scored reference N beats predicted as S, V or F. FP / (TN + FP).",
    "fdr": "False discovery rate is the fraction of scored S, V or F predictions with an N reference. FP / (TP + FP).",
    "false_positive_indications_per_hour": "False-positive beat indications divided by analyzed hours.",
    "end_to_end_alert_recall": "TP divided by all reference S, V or F beats in the analyzed interval, "
    "including missed beats and beats excluded from binary scoring.",
}
SAVED_RESULTS_TITLE = "Saved validation results — seven full MIT-BIH recordings"
SAVED_COUNT_FIELDS = (
    "tp", "fp", "fn", "missed_beats", "extra_peaks", "missed_abnormal_beats",
    "predicted_q", "reference_q",
)


def _file_key(path):
    info = path.stat()
    return str(path), info.st_size, info.st_mtime_ns, info.st_ctime_ns


REFERENCE_ERRORS = (OSError, ValueError, KeyError, IndexError, TypeError, RuntimeError,
                    EOFError, BadZipFile, StructError, OverflowError)
TEST_BLOCKED = "Held-out MIT-BIH test recordings are blocked in this panel."
MAX_ATR_BYTES = 5 * 1024 * 1024
MIN_UPLOAD_SAMPLES = 360 * 5


@st.cache_data(max_entries=4, show_spinner=False)
def _export_metadata(manifest_key, shard_keys):
    manifest = Path(manifest_key[0])
    splits = recording_splits(split_export=manifest.parent / "recordings")
    return splits, json.loads(manifest.read_text(encoding="utf-8"))["source_files_sha256"]


def _local_export(root):
    for base in (root / "data", (root / "data/mitdb").resolve().parent):
        directory = base / "processed/ecg_dataset_v1"
        manifest = directory / "dataset_metadata.json"
        if manifest.is_file():
            return _export_metadata(
                _file_key(manifest),
                tuple(_file_key(path) for path in sorted((directory / "recordings").glob("*.npz"))),
            )
    raise ValueError("The original verified MIT-BIH NPZ export is unavailable.")


@st.cache_data(max_entries=160, show_spinner=False)
def _verify_source(key, expected_hash):
    if sha256_file(key[0]) != expected_hash:
        raise ValueError("MIT-BIH source checksum mismatch.")


def _verified_file(directory, name, hashes):
    path = directory / name
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"Missing original MIT-BIH source file: {name}.")
    key = _file_key(path)
    _verify_source(key, hashes[name])
    return key


def _annotation_data(annotation, fs, sample_count):
    positions = tuple(map(int, annotation.sample))
    symbols = tuple(annotation.symbol)
    if annotation.fs is not None and not isclose(annotation.fs, fs):
        raise ValueError("The annotation sampling frequency differs from the original recording.")
    if (len(positions) != len(symbols)
            or any(not 0 <= position < sample_count for position in positions)
            or any(left > right for left, right in zip(positions, positions[1:]))):
        raise ValueError("Annotation samples are unordered or outside the original recording.")
    if not any(symbol in DEFAULT_MAPPING for symbol in symbols):
        raise ValueError("The file contains no mapped expert beat annotations.")
    return positions, symbols


@st.cache_data(max_entries=64, show_spinner=False)
def _read_annotations(header_key, annotation_key, fs, sample_count):
    base = str(Path(header_key[0]).with_suffix(""))
    header = wfdb.rdheader(base)
    if header.fs != fs or header.sig_len < sample_count:
        raise ValueError("The original MIT-BIH header does not match the analyzed interval.")
    annotation = wfdb.rdann(str(Path(annotation_key[0]).with_suffix("")), "atr")
    return _annotation_data(annotation, header.fs, header.sig_len)


@st.cache_data(max_entries=16, show_spinner=False)
def _read_uploaded_annotations(payload, fs, sample_count):
    if not 2 <= len(payload) <= MAX_ATR_BYTES or not payload.endswith(b"\x00\x00"):
        raise ValueError("The ATR file is incomplete or exceeds the 5 MiB limit.")
    with TemporaryDirectory() as directory:
        base = Path(directory) / "reference"
        base.with_suffix(".atr").write_bytes(payload)
        annotation = wfdb.rdann(str(base), "atr")
    return _annotation_data(annotation, fs, sample_count)


@st.cache_resource(max_entries=48, show_spinner=False)
def _original_signal(header_key, data_key):
    record = wfdb.rdrecord(str(Path(header_key[0]).with_suffix("")))
    if record.fs != 360 or record.p_signal is None or record.p_signal.shape[1] != 2:
        raise ValueError("Unexpected original MIT-BIH signal format.")
    return record.p_signal


def _signal_keys(directory, record, hashes):
    return tuple(_verified_file(directory, f"{record}.{ext}", hashes) for ext in ("hea", "dat"))


def _contains_test_excerpt(signal, original):
    """Check both lead orders and allow offset, gain, polarity and sample shifts."""
    from scipy.signal import correlate

    window = MIN_UPLOAD_SAMPLES
    for start in {0, (len(signal) - window) // 2, len(signal) - window}:
        for query in signal[start:start + window].T:
            query = query - query.mean()
            energy = np.linalg.norm(query)
            if energy == 0:
                continue
            for lead in original.T:
                correlation = correlate(lead, query, mode="valid", method="fft")
                sums = np.r_[0, np.cumsum(lead)]
                squares = np.r_[0, np.cumsum(lead * lead)]
                window_sum = sums[window:] - sums[:-window]
                window_energy = squares[window:] - squares[:-window] - window_sum**2 / window
                if np.any((window_energy > 0) & (
                    correlation**2 >= 0.995**2 * energy**2 * window_energy
                )):
                    return True
    return False


@st.cache_data(max_entries=32, show_spinner=False)
def _test_signal_match(signal_digest, test_keys, _signal):
    return any(_contains_test_excerpt(_signal, _original_signal(*keys)) for keys in test_keys)


def _identify_upload(uploaded_record, directory, splits, hashes):
    signal = np.asarray(uploaded_record["signal"])
    name = uploaded_record["source"]
    if name in TEST_IDS:
        raise ValueError(TEST_BLOCKED)
    if (uploaded_record["fs"] != 360 or signal.ndim != 2 or signal.shape[1] != 2
            or len(signal) < MIN_UPLOAD_SAMPLES or not np.isfinite(signal).all()
            or np.any(np.ptp(signal, axis=0) == 0)):
        raise ValueError("Upload scoring requires a native 360 Hz two-lead WFDB signal "
                         "with at least five seconds and variation in both leads.")
    test_keys = tuple(_signal_keys(directory, record, hashes) for record in sorted(TEST_IDS))
    if _test_signal_match(sha256(signal.tobytes()).hexdigest(), test_keys, signal):
        raise ValueError(TEST_BLOCKED)
    for record, part in splits.items():
        if part == "test":
            continue
        keys = _signal_keys(directory, record, hashes)
        original = _original_signal(*keys)
        if signal.shape == original.shape and np.array_equal(signal, original):
            return record, part
    if name in splits:
        raise ValueError("The uploaded signal does not match the original MIT-BIH record named in its header.")
    return None, None


def _window_reference(reference, sample_count):
    positions, symbols = reference
    end = bisect_left(positions, sample_count)
    if not any(symbol in DEFAULT_MAPPING for symbol in symbols[:end]):
        raise ValueError("There are no mapped expert beats in the analyzed interval.")
    return positions[:end], symbols[:end]


def _check_uploaded_alignment(detected, positions, symbols, fs):
    beats = [position for position, symbol in zip(positions, symbols) if symbol in BEAT_SYMBOLS]
    matches = len(match_peaks(detected, beats, int(0.150 * fs)))
    if matches < 3 or matches < 0.5 * max(len(detected), len(beats)):
        raise ValueError("Too few detected peaks align with uploaded annotations in the analyzed interval.")


@st.cache_data(max_entries=64, show_spinner=False)
def _score(detected, classified, predictions, positions, symbols, sample_count, fs):
    return evaluate_beats(
        detected_peaks=detected, classified_peaks=classified, predicted_classes=predictions,
        annotation_positions=positions, annotation_symbols=symbols, sample_count=sample_count, fs=fs,
    )


def _format_metric(value, *, percent=False):
    if value is None:
        return "N/A"
    return f"{value:.1%}" if percent else f"{value:.2f}"


def _checked_saved_metrics(result):
    counts = result["counts"]
    seconds = result["duration_seconds"]
    if (any(type(counts[key]) is not int or counts[key] < 0 for key in SAVED_COUNT_FIELDS)
            or type(seconds) not in (int, float) or not isfinite(seconds) or seconds <= 0):
        raise ValueError("Invalid recorded counts or duration")
    tp, fp, fn = (counts[key] for key in ("tp", "fp", "fn"))
    metrics = result["metrics"]
    for key, numerator, denominator in (
        ("precision", tp, tp + fp),
        ("recall", tp, tp + fn),
        ("false_positive_indications_per_hour", fp, seconds / 3600),
    ):
        value = metrics[key]
        if denominator:
            if type(value) not in (int, float) or not isclose(value, numerator / denominator):
                raise ValueError(f"Inconsistent saved metric: {key}")
        elif value is not None:
            raise ValueError(f"Expected an undefined saved metric: {key}")
    return counts, metrics


@st.cache_data(max_entries=4, show_spinner=False)
def _saved_validation_rows(report_key):
    report = json.loads(Path(report_key[0]).read_text(encoding="utf-8"))
    ids, models, records = report["record_ids"], report["models"], report["recordings"]
    if (report["split"] != "val" or len(ids) != len(VALIDATION_IDS) or set(ids) != VALIDATION_IDS
            or set(models) != set(MODELS) or len(records) != len(MODELS) * len(VALIDATION_IDS)
            or {(row["model"], row["record_id"]) for row in records}
            != {(model, record_id) for model in MODELS for record_id in VALIDATION_IDS}):
        raise ValueError("Unexpected validation report cohort or models")
    rows = []
    for model in MODELS:
        result = models[model]["aggregate"]
        counts, metrics = _checked_saved_metrics(result)
        model_records = [row for row in records if row["model"] == model]
        record_counts = [_checked_saved_metrics(row)[0] for row in model_records]
        if (any(counts[key] != sum(row[key] for row in record_counts) for key in SAVED_COUNT_FIELDS)
                or not isclose(result["duration_seconds"], sum(
                    row["duration_seconds"] for row in model_records
                ))):
            raise ValueError("Saved aggregate does not match the recordings")
        rows.append({
            "Model": model,
            "FP": counts["fp"],
            "FP/hour": _format_metric(metrics["false_positive_indications_per_hour"]),
            "Precision": _format_metric(metrics["precision"], percent=True),
            "Recall": _format_metric(metrics["recall"], percent=True),
            "Missed beats": counts["missed_beats"],
            "Extra peaks": counts["extra_peaks"],
            "Missed S/V/F": counts["missed_abnormal_beats"],
            "Q predictions": counts["predicted_q"],
            "Expert Q": counts["reference_q"],
        })
    return rows


def _record_reference(analysis, local_record_path, uploaded_record, upload, confirmed):
    fs = analysis["fs"]
    sample_count = len(analysis["raw"])
    root = ml_data.ROOT
    if local_record_path is None and (uploaded_record is None or upload is None):
        raise ValueError(NO_REFERENCE)

    header = Path(local_record_path).resolve() if local_record_path is not None else None
    if header is not None:
        if not header.is_relative_to((root / "data/mitdb").resolve()):
            raise ValueError(NO_REFERENCE)
        if header.stem in TEST_IDS:
            raise ValueError(TEST_BLOCKED)

    splits, hashes = _local_export(root)
    directory = locate_data_dir(root / "data/mitdb").resolve()
    if header is not None:
        record = header.stem
        split = splits.get(record)
        if split == "test":
            raise ValueError(TEST_BLOCKED)
        if split not in ("train", "val") or header != directory / f"{record}.hea":
            raise ValueError(NO_REFERENCE)
        header_key, data_key = _signal_keys(directory, record, hashes)
        original = _original_signal(header_key, data_key)
        if not np.array_equal(analysis["raw"], original[:sample_count]):
            raise ValueError("The analyzed signal does not match the verified MIT-BIH recording.")
        annotation_key = _verified_file(directory, f"{record}.atr", hashes)
        reference = _read_annotations(header_key, annotation_key, fs, sample_count)
        return _window_reference(reference, sample_count), split, VERIFIED_REFERENCE, record

    record, split = _identify_upload(uploaded_record, directory, splits, hashes)
    if fs != uploaded_record["fs"] or sample_count > len(uploaded_record["signal"]):
        raise ValueError("The analyzed interval does not match the original uploaded sample grid.")
    if Path(upload.name).suffix.lower() != ".atr" or Path(upload.name).stem not in (
        uploaded_record["source"], record,
    ):
        raise ValueError("The ATR filename must match the WFDB record or its verified MIT-BIH ID.")
    payload = upload.getvalue()
    if record is not None and sha256(payload).hexdigest() == hashes[f"{record}.atr"]:
        source = VERIFIED_REFERENCE
    elif confirmed:
        source = USER_REFERENCE
    else:
        raise ValueError("Confirm that the uploaded reference was expert-reviewed for this recording.")
    reference = _window_reference(
        _read_uploaded_annotations(payload, uploaded_record["fs"], len(uploaded_record["signal"])),
        sample_count,
    )
    _check_uploaded_alignment(
        analysis["result"]["all_peaks"].tolist(), *reference, fs,
    )
    return reference, split, source, record or uploaded_record["source"]


def _evaluation_csv(result, record, split, source, model_name):
    counts, metrics = result["counts"], result["metrics"]
    # Protect spreadsheet readers from formula-like identifiers in uploads.
    record = record or ""
    if record.lstrip().startswith(("=", "+", "-", "@")) or record.startswith(("\t", "\r", "\n")):
        record = "'" + record
    row = {
        "recording_id": record,
        "dataset_split": SPLIT_LABELS.get(split, "Unknown"),
        "reference_source": source,
        "reference_verification_status": (
            "Verified against MIT-BIH export" if source == VERIFIED_REFERENCE
            else "Compatibility checked; expert provenance unverified"
        ),
        "model": model_name,
        "analyzed_duration_seconds": result["duration_seconds"],
        **{key: counts[key] for key in ("tp", "fp", "tn", "fn")},
        **metrics,
        **{key: counts[key] for key in (
            "fp_s", "fp_v", "fp_f", "predicted_q", "reference_q",
            "detected_beats", "matched_beats", "missed_beats", "extra_peaks",
            "scored_pairs", "reference_beats",
        )},
        "binary_scoring_coverage": counts["scored_pairs"] / counts["reference_beats"],
    }
    if not counts["scored_pairs"]:
        row["false_positive_indications_per_hour"] = None
    output = StringIO(newline="")
    writer = csv.DictWriter(output, fieldnames=list(row))
    writer.writeheader()
    writer.writerow(row)
    return output.getvalue()


def _render_current(result, split, source):
    counts, metrics = result["counts"], result["metrics"]
    reference = counts["reference_beats"]
    matched = counts["matched_beats"]
    scored = counts["scored_pairs"]
    unscored = reference - scored
    coverage = scored / reference
    split_label = SPLIT_LABELS.get(split, "External upload")
    st.caption(
        f"Split: {split_label} · Reference: {source} · "
        f"{result['duration_seconds'] / 60:.2f} min analyzed"
    )
    st.caption(
        f"Expert annotation coverage: {matched}/{reference} reference beats matched "
        f"({matched / reference:.1%}). Binary scoring coverage: {scored}/{reference} "
        f"reference beats included "
        f"({coverage:.1%}), {unscored}/{reference} unscored ({unscored / reference:.1%})."
    )
    if coverage < 0.8:
        st.warning("Low binary scoring coverage. Precision and recall describe scored pairs only.")
    for column, key in zip(st.columns(4), ("tp", "fp", "tn", "fn")):
        column.metric(key.upper(), str(counts[key]) if scored else f"{counts[key]} (unscored)",
                      help=METRIC_HELP[key])
    for column, (label, key) in zip(st.columns(5), (
        ("Precision", "precision"), ("Recall", "recall"), ("Specificity", "specificity"),
        ("FPR", "fpr"), ("FDR", "fdr"),
    )):
        column.metric(label, _format_metric(metrics[key], percent=True), help=METRIC_HELP[key])
    rate, sensitivity = st.columns(2)
    rate.metric("False-positive indications/hour", _format_metric(
        metrics["false_positive_indications_per_hour"] if scored else None,
    ), help=METRIC_HELP["false_positive_indications_per_hour"])
    sensitivity.metric("End-to-end sensitivity", _format_metric(
        metrics["end_to_end_alert_recall"], percent=True,
    ), help=METRIC_HELP["end_to_end_alert_recall"])
    st.caption("Binary scoring compares N with S/V/F on matched beats. Q is reported separately.")
    st.caption(
        f"False-positive S / V / F: {counts['fp_s']} / {counts['fp_v']} / {counts['fp_f']}. "
        f"Q predictions: {counts['predicted_q']}. Expert Q beats: {counts['reference_q']}. "
        f"Matched exclusions (Q / unmapped / no prediction): {counts['excluded_q_pairs']} / "
        f"{counts['excluded_unmapped_pairs']} / {counts['excluded_no_prediction_pairs']}."
    )
    st.caption(
        f"Detected / matched peaks: {counts['detected_beats']} / {matched}. "
        f"Missed expert beats: {counts['missed_beats']} "
        f"({counts['missed_abnormal_beats']} S/V/F). Extra peaks: {counts['extra_peaks']} "
        f"({counts['unmatched_alert_indications']} with S/V/F predictions)."
    )


@st.cache_data(max_entries=4, show_spinner=False)
def _ptbxl_reference_index(database_key, statements_key, manifest_key):
    return load_reference_index(Path(database_key[0]).parent, manifest_key[0])


@st.cache_data(max_entries=8, show_spinner=False)
def _ptbxl_manifest_is_complete(manifest_key):
    return json.loads(Path(manifest_key[0]).read_text(encoding="utf-8")).get("status") == "complete"


def _ptbxl_manifest(root, header):
    # Individual waveform symlinks may point into the original download tree.
    source = header.resolve()
    waveform_root = root / "data/ptbxl"
    data_roots = [root / "data"]
    relative = header.relative_to(waveform_root)
    if len(relative.parts) == 3 and source.parts[-3:] == relative.parts:
        data_roots.append(source.parents[3])
    for data_root in dict.fromkeys(data_roots):
        runs = data_root / "processed/ptbxl_rhythm_v1/runs"
        for manifest in sorted(runs.glob("*/PTBXL_DOWNLOAD_MANIFEST.json")):
            if _ptbxl_manifest_is_complete(_file_key(manifest)):
                return manifest
    raise ValueError("The complete PTB-XL export manifest is unavailable.")


def _render_ptbxl(analysis, local_record_path):
    st.markdown(
        "**PTB-XL rhythm evaluation**\n\n"
        "Each verified 10-second recording contributes one outcome. SR is non-alert. "
        "AFIB, STACH and SBRAD are alert rhythms. Results are for model validation and research. "
        "An alert indication is a recording-level result."
    )
    if local_record_path is None:
        st.info("A verified local PTB-XL reference is required. Uploads are shown without false-positive or false-negative claims.")
        return
    root = ml_data.ROOT
    waveform_root = root / "data/ptbxl"
    header = Path(local_record_path).absolute()
    try:
        metadata_dir = waveform_root / "metadata"
        metadata, references = _ptbxl_reference_index(
            _file_key(metadata_dir / "ptbxl_database.csv"),
            _file_key(metadata_dir / "scp_statements.csv"),
            _file_key(_ptbxl_manifest(root, header)),
        )
        outcome = evaluate_recording(analysis, header, waveform_root, metadata, references)
    except REFERENCE_ERRORS as exc:
        st.info(str(exc) if isinstance(exc, ValueError) else "The PTB-XL reference could not be verified.")
        return
    explanation = {
        "TP": "The reference and prediction are both alert rhythms.",
        "FP": "The reference is SR and the prediction is an alert rhythm.",
        "TN": "The reference and prediction are both SR.",
        "FN": "The reference is an alert rhythm and the prediction is SR.",
    }[outcome.binary_outcome]
    st.caption(f"PTB-XL {outcome.ecg_id:05d} · {SPLIT_LABELS[outcome.split]} · 10 seconds")
    st.write(f"Reference rhythm: **{outcome.reference}** · Model prediction: **{outcome.prediction}**")
    exact = "Correct" if outcome.exact_match else "Incorrect"
    st.write(f"Exact rhythm classification: **{exact}**")
    st.write(f"Binary outcome: **{outcome.binary_outcome}**. {explanation}")


def render_false_alarm_panel(*, analysis, model_name, local_record_path=None, uploaded_record=None):
    """Display reference-based scores from the existing Streamlit analysis."""
    with st.expander("False Alarm Analysis", expanded=False):
        if analysis["task"] == "rhythm" and model_name == "ptbxl":
            _render_ptbxl(analysis, local_record_path)
            return
        st.markdown(
            "**Methodology and limitations**\n\n"
            "False Alarm Analysis evaluates model predictions against reference ECG annotations "
            "for model validation and research. It does not provide a clinical diagnosis. "
            "False-positive beat indications are not equivalent to independent clinical alarms.\n\n"
            "Verified false-positive metrics require compatible reference annotations. "
            "User-supplied annotations have unverified expert provenance unless independently "
            "confirmed. Training scores do not measure independent generalization. Validation "
            "scores are development results. Held-out test results require a separate evaluation.\n\n"
            "Q predictions and excluded beats reduce binary scoring coverage. Coverage is the "
            "fraction of all reference beats included in binary scoring. At low coverage, "
            "even high precision or recall can give a misleading picture of overall performance."
        )
        if analysis["task"] == "beats" and model_name in MODELS:
            upload = confirmed = None
            if uploaded_record is not None:
                upload = st.file_uploader("Expert beat annotations (.atr)", type=["atr"],
                                          key="false_alarm_expert_atr")
                if upload is not None:
                    reference_key = sha256(
                        upload.getvalue() + sha256(uploaded_record["signal"].tobytes()).digest()
                    ).hexdigest()
                    confirmed = st.checkbox(
                        "I confirm this reference was expert-reviewed for this recording.",
                        key=f"false_alarm_review_{reference_key}",
                    )
            try:
                reference, split, source, record = _record_reference(
                    analysis, local_record_path, uploaded_record, upload, confirmed,
                )
                events = analysis["events"]
                result = _score(
                    tuple(analysis["result"]["all_peaks"].tolist()),
                    tuple(events["sample"].tolist()), tuple(events["class"]),
                    *reference, len(analysis["raw"]), analysis["fs"],
                )
            except REFERENCE_ERRORS as exc:
                st.info(str(exc) if isinstance(exc, ValueError) else NO_REFERENCE)
            else:
                _render_current(result, split, source)
                st.download_button(
                    DOWNLOAD_LABEL, _evaluation_csv(result, record, split, source, model_name),
                    file_name="false_alarm_evaluation.csv", mime="text/csv", on_click="ignore",
                )
        else:
            st.info(NO_REFERENCE)

        report = ml_data.ROOT / "results/false_alarm_analysis/summary.json"
        try:
            rows = _saved_validation_rows(_file_key(report))
        except (OSError, ValueError, KeyError, TypeError, OverflowError):
            rows = []
        if rows:
            st.markdown(f"**{SAVED_RESULTS_TITLE}**")
            st.table(rows)
