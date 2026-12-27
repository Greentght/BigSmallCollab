"""Single-subject, calibration-only CSP+LDA runner for the paper suite."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import platform
import re
import sys
import time
from pathlib import Path


def _digest_bytes(data):
    return hashlib.sha256(data).hexdigest()


def _array_sha256(value):
    import numpy as np

    array = np.asarray(value)
    return _digest_bytes(
        str(array.dtype).encode("utf-8")
        + str(array.shape).encode("utf-8")
        + np.ascontiguousarray(array).tobytes()
    )


def _uid_sha256(values):
    return _digest_bytes(
        json.dumps(list(values), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    )


def _write_json(path, value):
    Path(path).write_text(
        json.dumps(value, ensure_ascii=False, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def run(plan, run_id):
    """Fit CSP and LDA on one explicit calibration split and record held-out predictions."""
    from . import records
    from .records import ARTIFACTS, REPORTS
    from .registry import require
    from .storage import require_external_output, require_report_output

    require(os.environ.get("TMUX"), "run requires a named tmux session")
    require(re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,99}", run_id), "invalid run id")
    require(plan.get("method") == "csp_lda" and plan.get("paper_method") == "CSP+LDA",
            "invalid CSP+LDA resolved plan")
    dataset = plan["dataset"]
    subject = int(plan["subject"])
    folder = require_external_output(ARTIFACTS / "runs" / run_id)
    report_path = require_report_output(REPORTS / "runs" / (run_id + ".json"))
    require(not folder.exists() and not report_path.exists(), "run or report already exists")
    folder.mkdir(parents=True, exist_ok=False)

    started_at = records.utc_now()
    started_clock = time.monotonic()
    record = records.new_run_record(
        run_id, plan, folder, report_path, started_at, records.git_identity()
    )
    records.write_run_record(folder, record, create=True)
    try:
        import numpy as np
        import mne
        from scipy.signal import butter, filtfilt
        from mne.decoding import CSP
        from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
        from sklearn.metrics import accuracy_score, balanced_accuracy_score
        from threadpoolctl import threadpool_limits

        from data.mi_source import load_dataset_subjects
        from data.split import split_indices_by_label_ordered

        _write_json(folder / "plan.json", plan)
        code = records.identity()
        source_archive = records.archive_sources(code)
        sources = dict(code, source_archive=source_archive)
        _write_json(folder / "sources.json", sources)
        record["source"] = {
            "source_sha256": code["source_sha256"],
            "archive_manifest_sha256": source_archive["manifest_sha256"],
            "archive_path": source_archive["path"],
            "archive_relative_path": source_archive["relative_path"],
            "archive_sha256": source_archive["sha256"],
            "source_file_count": len(code["files"]),
        }
        records.write_run_record(folder, record)

        with threadpool_limits(limits=1):
            source = load_dataset_subjects(dataset, [subject - 1])
            x = np.asarray(source.x, dtype=np.float32)
            y = np.asarray(source.y, dtype=np.int64)
            source_subjects = np.asarray(source.subjects, dtype=np.int64)
            uids = np.asarray(source.trial_uid).astype(str)
            rows = np.flatnonzero(source_subjects == subject - 1)
            calibration, test = split_indices_by_label_ordered(rows, y[rows], 0.3)
            calibration = np.asarray(calibration, dtype=np.int64)
            test = np.asarray(test, dtype=np.int64)
            if x.ndim != 3 or x.shape[-1] != 1000 or not np.isfinite(x).all():
                raise ValueError(f"invalid source signal shape or values: {x.shape}")
            if len(calibration) == 0 or len(test) == 0 or set(calibration) & set(test):
                raise ValueError("invalid ordered calibration/test split")
            if set(calibration) | set(test) != set(rows):
                raise ValueError("ordered split does not cover selected subject")
            calibration_uids = uids[calibration].tolist()
            test_uids = uids[test].tolist()
            if len(set(calibration_uids + test_uids)) != len(rows):
                raise ValueError("duplicate trial UID in source split")

            b, a = butter(4, [8, 32], btype="bandpass", fs=250)
            x_cal = filtfilt(b, a, np.asarray(x[calibration], dtype=np.float64), axis=-1)
            x_test = filtfilt(b, a, np.asarray(x[test], dtype=np.float64), axis=-1)
            channels = x_cal.shape[1]
            covariance = np.cov(x_cal.transpose(1, 0, 2).reshape(channels, -1))
            rank = int(np.linalg.matrix_rank(covariance))
            components = min(10, channels, rank)
            if components < 1:
                raise ValueError("calibration data has zero spatial rank")
            csp = CSP(n_components=components)
            features_cal = csp.fit_transform(x_cal, y[calibration])
            features_test = csp.transform(x_test)
            lda = LinearDiscriminantAnalysis().fit(features_cal, y[calibration])
            prediction = lda.predict(features_test).astype(np.int64)
            test_y = y[test].astype(np.int64)
            accuracy = float(accuracy_score(test_y, prediction) * 100.0)
            balanced_accuracy = float(balanced_accuracy_score(test_y, prediction) * 100.0)

        arrays = {
            "source_x": _array_sha256(x),
            "calibration_x": _array_sha256(x[calibration]),
            "test_x": _array_sha256(x[test]),
            "filtered_calibration_x": _array_sha256(x_cal),
            "filtered_test_x": _array_sha256(x_test),
        }
        trace = {
            "source": source.source_manifest_sha256,
            "arrays": arrays,
            "calibration_uids": calibration_uids,
            "test_uids": test_uids,
            "calibration_uid_sha256": _uid_sha256(calibration_uids),
            "test_uid_sha256": _uid_sha256(test_uids),
            "subject": subject,
            "rank": rank,
            "csp_components": components,
            "filter": {"type": "butter_bandpass", "order": 4, "hz": [8, 32], "zero_phase": True},
        }
        data = records.data_record(trace, plan)
        _write_json(folder / "split.json", trace)
        _write_json(folder / "trace.json", trace)
        np.savez_compressed(
            folder / "predictions.npz",
            trial_uid=np.asarray(test_uids, dtype="U"),
            y=test_y,
            csp_lda=prediction,
        )
        env = {
            "python": sys.version,
            "platform": platform.platform(),
            "packages": {
                name: importlib.metadata.version(name)
                for name in ("mne", "scipy", "numpy", "scikit-learn", "threadpoolctl")
            },
            "cuda": None,
            "cudnn": None,
            "gpu": "CPU",
            "cpu_threads": 1,
            "interop_threads": 1,
            "workers": 0,
        }
        _write_json(folder / "runtime.json", dict(env, device="cpu", scheduling={}))
        completed = {
            "run_id": run_id,
            "status": "succeeded",
            "method": "csp_lda",
            "paper_method": "CSP+LDA",
            "dataset": dataset,
            "subject": subject,
            "seed": None,
            "config_sha256": plan["config_sha256"],
            "metric": "accuracy",
            "metrics": {
                "accuracy": accuracy,
                "balanced_accuracy": balanced_accuracy,
            },
            "data_sha256": records.digest(arrays),
            "prediction_sha256": _array_sha256(prediction),
            "calibration_trial_count": int(len(calibration)),
            "test_trial_count": int(len(test)),
            "test_uid_sha256": _uid_sha256(test_uids),
        }
        _write_json(folder / "completed.json", completed)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        with report_path.open("x", encoding="utf-8") as stream:
            stream.write(json.dumps(completed, ensure_ascii=False, indent=2, sort_keys=True) + "\n")
        record["data"] = data
        record["runtime"] = records.runtime_record(env, "cpu")
        record["runtime"]["training_runtime_sha256"] = records.digest(
            {"source": code["source_sha256"], "env": env, "weights": {}}
        )
        record["status"] = "succeeded"
        record["finished_at_utc"] = records.utc_now()
        record["duration_seconds"] = round(time.monotonic() - started_clock, 6)
        record["artifacts"] = records.artifact_manifest(folder)
        report_artifact = records.external_artifact(report_path)
        record["external_artifacts"] = {"report": report_artifact}
        records.write_run_record(folder, record)
        return completed
    except BaseException as error:
        failure = {
            "run_id": run_id,
            "error_type": type(error).__name__,
            "error": str(error),
        }
        _write_json(folder / "failure.json", failure)
        record["status"] = "failed"
        record["finished_at_utc"] = records.utc_now()
        record["duration_seconds"] = round(time.monotonic() - started_clock, 6)
        record["artifacts"] = records.artifact_manifest(folder)
        records.write_run_record(folder, record)
        raise
