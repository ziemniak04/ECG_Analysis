"""Regression coverage for the existing beat viewer and its analysis cache."""

import csv
import json
from io import StringIO
import shutil
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import wfdb

from src.ml import data as ml_data
from src.ml import inference
from src.ptbxl_rhythm import LoadedRhythmRecord

streamlit_testing = pytest.importorskip("streamlit.testing.v1")
from src import false_alarm_panel

APP = Path(__file__).resolve().parents[1] / "streamlit_app.py"
SAVED_REPORT = APP.parent / "results/false_alarm_analysis/summary.json"


def _download_row(download):
    label, payload = download.call_args.args
    assert label == "Download evaluation report (CSV)"
    assert download.call_args.kwargs["mime"] == "text/csv"
    assert download.call_args.kwargs["on_click"] == "ignore"
    row, = csv.DictReader(StringIO(payload))
    return row


def test_app_starts_without_selected_recording():
    app = streamlit_testing.AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert any(title.value == "ECG analysis" for title in app.title)


@pytest.mark.parametrize(
    "reference", ["missing", "training", "validation", "held_out", "invalid", "invalid_report"],
)
def test_existing_beat_viewer_and_cached_navigation(tmp_path, monkeypatch, reference):
    false_alarm_panel.st.cache_data.clear()
    recording_dir = tmp_path / "data/mitdb"
    recording_dir.mkdir(parents=True)
    record_id = "107" if reference == "held_out" else "100"
    (recording_dir / f"{record_id}.hea").touch()
    reports = tmp_path / "results/ml"
    reports.mkdir(parents=True)
    shutil.copyfile(APP.parent / "results/ml/mitbih_rr_test_metrics.json",
                    reports / "mitbih_rr_test_metrics.json")
    sample_count = 7200
    peaks = np.array([400, 1000, 4800])
    probabilities = np.eye(5)[[0, 2, 4]]
    prediction = Mock(return_value={"peaks": peaks, "pred": np.array([0, 2, 4]),
                                    "proba": probabilities})
    monkeypatch.setattr(ml_data, "ROOT", tmp_path)
    monkeypatch.setattr(inference, "list_models", lambda: {"mitbih_rr": 2})
    monkeypatch.setattr(inference, "load_model", lambda _: SimpleNamespace(epoch=7, n_extra=5))
    monkeypatch.setattr(inference, "read_wfdb_path", lambda _: {
        "signal": np.zeros((sample_count, 2)), "fs": 360, "names": ["I", "II"], "source": "100",
    })
    prepare = Mock(side_effect=lambda signal, _: (signal, signal))
    detect = Mock(return_value=peaks)
    monkeypatch.setattr(inference, "prepare", prepare)
    monkeypatch.setattr(inference, "detect_peaks", detect)
    monkeypatch.setattr(inference, "classify_beats", prediction)
    verified = reference in ("training", "validation", "invalid_report")
    if reference in ("validation", "invalid_report"):
        report_path = tmp_path / "results/false_alarm_analysis/summary.json"
        report_path.parent.mkdir()
        report = json.loads(SAVED_REPORT.read_text())
        if reference == "invalid_report":
            del report["models"]["mitbih"]["aggregate"]["metrics"]["recall"]
        report_path.write_text(json.dumps(report), encoding="utf-8")
    if reference != "missing":
        export = tmp_path / "data/processed/ecg_dataset_v1"
        shards = export / "recordings"
        shards.mkdir(parents=True)
        split_reader = Mock(return_value={record_id: "train" if reference == "training" else "val"})
        monkeypatch.setattr(false_alarm_panel, "recording_splits", split_reader)
        reference_fs = 250 if reference == "invalid" else 360
        wfdb.wrsamp(
            record_id, fs=reference_fs, units=["mV"] * 2, sig_name=["I", "II"],
            p_signal=np.zeros((9000, 2)), fmt=["16"] * 2, write_dir=str(recording_dir),
        )
        wfdb.wrann(
            record_id, "atr", sample=np.array([400, 1000, 4800, 8000]),
            symbol=["N", "N", "/", "V"], fs=reference_fs, write_dir=str(recording_dir),
        )
        hashes = {path.name: false_alarm_panel.sha256_file(path)
                  for path in recording_dir.iterdir()}
        (export / "dataset_metadata.json").write_text(json.dumps({"source_files_sha256": hashes}))
    read_annotations = Mock(wraps=wfdb.rdann)
    monkeypatch.setattr(wfdb, "rdann", read_annotations)
    score = Mock(wraps=false_alarm_panel.evaluate_beats)
    monkeypatch.setattr(false_alarm_panel, "evaluate_beats", score)
    download = Mock(wraps=false_alarm_panel.st.download_button)
    monkeypatch.setattr(false_alarm_panel.st, "download_button", download)

    app = streamlit_testing.AppTest.from_file(str(APP)).run()
    assert not app.exception
    assert any(title.value == "ECG analysis" for title in app.title)
    next(widget for widget in app.radio if widget.label == "Source").set_value("Local record")
    app.run()
    assert not app.exception
    assert [metric.label for metric in app.metric[:3]] == ["Beats", "Median heart rate", "Flagged beats"]
    assert app.metric[2].value == "2  (67 %)"
    assert set(app.multiselect[0].value) == {"V", "Q"}
    assert set(app.dataframe[0].value["class"]) == {"V", "Q"}
    assert len(app.get("plotly_chart")) == 2
    assert any(element.label == "About the model" for element in app.expander)
    assert any("Test split (19291 samples)" in element.value for element in app.markdown)
    panel = next(element for element in app.expander if element.label == "False Alarm Analysis")
    assert panel.proto.expanded is False
    if verified:
        assert any("Q predictions: 1." in caption.value for caption in panel.caption)
        assert any("Missed expert beats: 0" in caption.value for caption in panel.caption)
        assert any(f"Split: {'Training' if reference == 'training' else 'Validation'}"
                   in caption.value for caption in panel.caption)
        assert any("66.7%" in caption.value for caption in panel.caption)
        assert panel.warning
        metrics = {metric.label: metric.value for metric in panel.metric}
        expected = {
            "FP": "1", "FPR": "50.0%", "Precision": "0.0%", "Recall": "N/A",
            "False-positive indications/hour": "180.00",
        }
        assert {name: metrics[name] for name in expected} == expected
        tips = {metric.label: metric.proto.help for metric in panel.metric}
        definitions = {
            "TP": "reference S, V or F beats predicted as S, V or F",
            "FP": "reference N beats predicted as S, V or F",
            "TN": "reference N beats predicted as N",
            "FN": "reference S, V or F beats predicted as N",
            "Precision": "TP / (TP + FP)",
            "Recall": "TP / (TP + FN)",
            "Specificity": "TN / (TN + FP)",
            "FPR": "FP / (TN + FP)",
            "FDR": "FP / (TP + FP)",
            "False-positive indications/hour": "divided by analyzed hours",
            "End-to-end sensitivity": "including missed beats",
        }
        assert all(definition in tips[label] for label, definition in definitions.items())
        assert any("Binary scoring coverage: 2/3" in caption.value for caption in panel.caption)
        assert any("fraction of all reference beats included" in m.value for m in panel.markdown)
        assert len(panel.get("download_button")) == 1
        assert _download_row(download) == {
            "recording_id": record_id,
            "dataset_split": "Training" if reference == "training" else "Validation",
            "reference_source": "Verified MIT-BIH",
            "reference_verification_status": "Verified against MIT-BIH export",
            "model": "mitbih_rr",
            "analyzed_duration_seconds": "20.0",
            "tp": "0", "fp": "1", "tn": "1", "fn": "0",
            "precision": "0.0", "recall": "", "specificity": "0.5",
            "fpr": "0.5", "fdr": "1.0", "false_positive_indications_per_hour": "180.0",
            "end_to_end_alert_recall": "",
            "fp_s": "0", "fp_v": "1", "fp_f": "0",
            "predicted_q": "1", "reference_q": "1",
            "detected_beats": "3", "matched_beats": "3",
            "missed_beats": "0", "extra_peaks": "0",
            "scored_pairs": "2", "reference_beats": "3", "binary_scoring_coverage": str(2 / 3),
        }
        assert not panel.info
    else:
        assert not panel.metric
        assert not panel.caption
        assert not panel.get("download_button")
        assert panel.info
        if reference == "held_out":
            assert panel.info[0].value == false_alarm_panel.TEST_BLOCKED
    title = f"**{false_alarm_panel.SAVED_RESULTS_TITLE}**"
    assert any(text.value == title for text in panel.markdown) == (reference == "validation")
    assert len(panel.get("table")) == (1 if reference == "validation" else 0)
    prediction.assert_called_once()

    next(widget for widget in app.slider if widget.label == "Position (s)").set_value(3.0)
    app.run()
    next(button for button in app.button if button.label == "Next flagged").click()
    app.run()
    assert not app.exception
    assert app.session_state["pos"] > 3.0
    next(widget for widget in app.selectbox if widget.label == "Lead").select("II")
    app.run()
    assert not app.exception
    prediction.assert_called_once()
    assert score.call_count == (1 if verified else 0)
    assert read_annotations.call_count == (1 if verified else 0)
    prepare.assert_called_once()
    detect.assert_called_once()
    if reference == "validation":
        split_reader.assert_called_once_with(split_export=shards)


def test_uploaded_ecg_has_no_verified_metrics():
    app = streamlit_testing.AppTest.from_string("""
import pandas as pd
from src.false_alarm_panel import render_false_alarm_panel

render_false_alarm_panel(
    analysis={"task": "beats", "events": pd.DataFrame({"class": ["V", "Q"]}),
              "raw": [0], "fs": 360},
    model_name="mitbih",
)
""").run()
    assert not app.exception
    assert not app.metric
    assert app.info[0].value == false_alarm_panel.NO_REFERENCE
    assert not app.caption
    assert app.get("table")


@pytest.mark.parametrize("fault", ["split", "record_ids", "models", "recordings", "aggregate"])
def test_rejects_inconsistent_saved_report(tmp_path, fault):
    report = json.loads(SAVED_REPORT.read_text())
    if fault == "split":
        report["split"] = "test"
    elif fault == "record_ids":
        report["record_ids"][0] = "100"
    elif fault == "models":
        report["models"]["other"] = report["models"].pop("mitbih")
    elif fault == "recordings":
        report["recordings"].pop()
    else:
        report["models"]["mitbih"]["aggregate"]["counts"]["predicted_q"] += 1
    path = tmp_path / "summary.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    with pytest.raises(ValueError):
        false_alarm_panel._saved_validation_rows(false_alarm_panel._file_key(path))



@pytest.mark.parametrize("case", ["valid", "bad_file", "wrong_name", "wrong_fs", "misaligned",
                                  "out_of_range", "unconfirmed", "all_q"])
def test_wfdb_upload_reuses_app_predictions(tmp_path, monkeypatch, case):
    if not hasattr(streamlit_testing.element_tree, "FileUploader"):
        pytest.skip("This Streamlit version does not expose file upload in AppTest")
    rng = np.random.default_rng(42)
    signal = rng.normal(0, 0.1, (7200, 2))
    peaks = np.array([400, 1800, 4500])
    prediction = Mock(return_value={
        "peaks": peaks, "pred": np.array([4, 4, 4] if case == "all_q" else [0, 2, 4]),
        "proba": np.eye(5)[[4, 4, 4] if case == "all_q" else [0, 2, 4]],
    })
    monkeypatch.setattr(inference, "list_models", lambda: {"mitbih_rr": 2})
    monkeypatch.setattr(inference, "load_model", lambda _: SimpleNamespace(epoch=7, n_extra=5))
    monkeypatch.setattr(inference, "prepare", lambda data, _: (data, data))
    monkeypatch.setattr(inference, "detect_peaks", lambda *_: peaks)
    monkeypatch.setattr(inference, "classify_beats", prediction)
    download = Mock(wraps=false_alarm_panel.st.download_button)
    monkeypatch.setattr(false_alarm_panel.st, "download_button", download)

    recording_dir = tmp_path / "data/mitdb"
    recording_dir.mkdir(parents=True)
    corpus = rng.normal(0, 0.1, (8000, 2))
    for record in sorted(false_alarm_panel.TEST_IDS):
        wfdb.wrsamp(record, fs=360, units=["mV"] * 2, sig_name=["I", "II"],
                    p_signal=corpus, fmt=["16"] * 2, write_dir=str(recording_dir))
    hashes = {path.name: false_alarm_panel.sha256_file(path) for path in recording_dir.iterdir()}
    monkeypatch.setattr(ml_data, "ROOT", tmp_path)
    monkeypatch.setattr(false_alarm_panel, "_local_export", lambda _: (
        dict.fromkeys(false_alarm_panel.TEST_IDS, "test"), hashes,
    ))
    wfdb.wrsamp("external", fs=360, units=["mV"] * 2, sig_name=["I", "II"],
                p_signal=signal, fmt=["16"] * 2, write_dir=str(tmp_path))
    annotation_samples = peaks + 200 if case == "misaligned" else peaks.copy()
    if case == "out_of_range":
        annotation_samples[-1] = len(signal)
    wfdb.wrann("external", "atr", sample=annotation_samples, symbol=["N", "N", "V"],
               fs=250 if case == "wrong_fs" else 360, write_dir=str(tmp_path))

    app = streamlit_testing.AppTest.from_file(str(APP)).run()
    app.file_uploader[0].set_value([
        (f"external.{ext}", (tmp_path / f"external.{ext}").read_bytes(),
         "application/octet-stream") for ext in ("hea", "dat")
    ])
    app.run()
    assert not app.exception
    panel = next(element for element in app.expander if element.label == "False Alarm Analysis")
    assert not panel.metric
    filename = "different.atr" if case == "wrong_name" else "external.atr"
    content = b"invalid" if case == "bad_file" else (tmp_path / "external.atr").read_bytes()
    panel.file_uploader[0].set_value((filename, content, "application/octet-stream"))
    app.run()
    assert not app.exception
    panel = next(element for element in app.expander if element.label == "False Alarm Analysis")
    assert not panel.metric
    if case != "unconfirmed":
        next(widget for widget in app.checkbox if "expert-reviewed" in widget.label).check()
        app.run()
    assert not app.exception
    panel = next(element for element in app.expander if element.label == "False Alarm Analysis")
    if case in ("valid", "all_q"):
        metrics = {metric.label: metric.value for metric in panel.metric}
        assert any("External upload" in cap.value and "expert provenance unverified" in cap.value
                   for cap in panel.caption)
        assert panel.warning
        assert metrics["FP"] == ("1" if case == "valid" else "0 (unscored)")
        assert metrics["Precision"] == ("0.0%" if case == "valid" else "N/A")
        row = _download_row(download)
        assert row["recording_id"] == "external"
        assert row["dataset_split"] == "Unknown"
        assert row["reference_source"] == "User-supplied (expert provenance unverified)"
        assert row["reference_verification_status"] == (
            "Compatibility checked; expert provenance unverified"
        )
        if case == "all_q":
            assert row["binary_scoring_coverage"] == "0.0"
            assert row["end_to_end_alert_recall"] == "0.0"
            for key in ("precision", "recall", "specificity", "fpr", "fdr",
                        "false_positive_indications_per_hour"):
                assert row[key] == ""
    else:
        expected = {
            "wrong_name": "filename", "bad_file": "ATR file", "wrong_fs": "sampling frequency",
            "misaligned": "align", "out_of_range": "outside", "unconfirmed": "expert-reviewed",
        }
        assert not panel.metric
        assert not panel.get("download_button")
        assert expected[case] in panel.info[0].value
    prediction.assert_called_once()


def test_held_out_matching_uses_waveform_and_handles_cropped_renamed_copy(monkeypatch):
    original = np.random.default_rng(21).normal(size=(9000, 2))
    upload = {"source": "renamed", "fs": 360, "signal": 2 - 3 * original[700:4200, ::-1]}
    monkeypatch.setattr(false_alarm_panel, "_signal_keys", lambda *_: ("header", "dat"))
    monkeypatch.setattr(false_alarm_panel, "_original_signal", lambda *_: original)
    with pytest.raises(ValueError, match="Held-out"):
        false_alarm_panel._identify_upload(upload, None, {}, {})


def test_upload_fails_closed_when_test_waveforms_are_unavailable(tmp_path):
    upload = {"source": "external", "fs": 360,
              "signal": np.random.default_rng(4).normal(size=(3600, 2))}
    with pytest.raises(ValueError, match="Missing original"):
        false_alarm_panel._identify_upload(upload, tmp_path, {}, {})


def test_ptbxl_panel_reuses_existing_rhythm_prediction(tmp_path, monkeypatch):
    false_alarm_panel.st.cache_data.clear()
    root = tmp_path / "data/ptbxl"
    header = root / "records100/00000/00001_lr.hea"
    header.parent.mkdir(parents=True)
    header.touch()
    metadata_dir = root / "metadata"
    metadata_dir.mkdir()
    for name in ("ptbxl_database.csv", "scp_statements.csv"):
        (metadata_dir / name).touch()
    manifest = tmp_path / "data/processed/ptbxl_rhythm_v1/runs/complete/PTBXL_DOWNLOAD_MANIFEST.json"
    manifest.parent.mkdir(parents=True)
    manifest.write_text('{"status":"complete"}')
    signal = np.zeros((1000, 12))
    hashes = {"00001_lr.hea": "header", "00001_lr.dat": "data"}
    metadata = object()
    monkeypatch.setattr(ml_data, "ROOT", tmp_path)
    monkeypatch.setattr(inference, "list_models", lambda: {"ptbxl": 12})
    monkeypatch.setattr(inference, "load_model", lambda _: SimpleNamespace(epoch=7, n_extra=0))
    monkeypatch.setattr(inference, "read_wfdb_path", lambda _: {
        "signal": signal, "fs": 100, "names": inference.PTBXL_LEADS, "source": "00001_lr",
    })
    prepare = Mock(return_value=(signal, signal))
    predict = Mock(return_value={
        "starts": np.array([0]), "pred": np.array([2]), "unused_samples": 0,
        "proba": np.array([[0.7, 0.1, 0.15, 0.05]]), "mean_proba": np.array([0.7, 0.1, 0.15, 0.05]),
    })
    monkeypatch.setattr(inference, "prepare", prepare)
    monkeypatch.setattr(inference, "classify_rhythm", predict)
    monkeypatch.setattr(false_alarm_panel, "_ptbxl_reference_index", lambda *_: (
        metadata, {"records100/00000/00001_lr.hea": (
            {"ecg_id": 1, "strat_fold": 9, "proposed_label": "AFIB"}, {"source_hashes": hashes},
        )},
    ))
    from src import ptbxl_false_alarm_analysis
    monkeypatch.setattr(ptbxl_false_alarm_analysis, "load_rhythm_record",
                        lambda *_: LoadedRhythmRecord({}, signal, inference.PTBXL_LEADS, 100, hashes))

    app = streamlit_testing.AppTest.from_file(str(APP)).run()
    next(widget for widget in app.radio if widget.label == "Source").set_value("Local record")
    app.run()
    assert not app.exception
    assert not app.error
    panel = next(element for element in app.expander if element.label == "False Alarm Analysis")
    assert not panel.proto.expanded
    content = [item.value for item in panel.markdown]
    assert "Reference rhythm: **AFIB** · Model prediction: **STACH**" in content
    assert "Exact rhythm classification: **Incorrect**" in content
    assert any("Binary outcome: **TP**" in value for value in content)
    assert not panel.metric
    assert not panel.get("table")
    assert next(metric for metric in app.metric if metric.label == "Most likely rhythm").value == "SR"
    app.run()
    assert not app.exception
    predict.assert_called_once()
    prepare.assert_called_once()


def test_ptbxl_upload_without_verified_reference_shows_no_outcome():
    app = streamlit_testing.AppTest.from_string("""
from src.false_alarm_panel import render_false_alarm_panel

render_false_alarm_panel(analysis={"task": "rhythm"}, model_name="ptbxl")
""").run()
    assert not app.exception
    assert "A verified local PTB-XL reference is required" in app.info[0].value
    assert not any("Binary outcome" in element.value for element in app.markdown)
