"""Audit and summarize the three-arm LOSO multihead comparison.

This report reader consumes immutable queue snapshots/progress and the
single-head KD completion manifest. It never starts training or modifies
training artifacts. Incomplete or nonmatching cells remain blank in aggregate
tables and are listed in the validation sheet.
"""
from __future__ import annotations

import argparse
import csv
from contextlib import redirect_stdout
from datetime import datetime
import hashlib
import io
import json
import math
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np

from experiments.storage import (LOSO_CACHE_ROOT, REPORTS_ROOT,
                                 require_report_output)


DATASETS = {
    "BNCI2014004": 9,
    "BNCI2014001": 9,
    "BNCI2014001-4": 9,
    "BNCI2015001": 12,
    "AlexMI": 8,
}
SEEDS = (666, 667, 668)
TEACHERS = ("mirepnet", "cbramod")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
ARMS = ("single_head_kd", "multihead_ce", "multihead_kd")
ARM_LABELS = {
    "single_head_kd": "A: Single-head KD",
    "multihead_ce": "B: Multi-head CE",
    "multihead_kd": "C: Multi-head KD",
}
METHOD_TO_ARM = {
    "kd_all": "single_head_kd",
    "kd": "single_head_kd",
    "multihead_ce": "multihead_ce",
    "multihead_kd": "multihead_kd",
}
METRICS = {
    "Accuracy (%)": ("acc", "test_accuracy", "accuracy"),
    "Balanced Accuracy (%)": (
        "test_balanced_accuracy", "balanced_accuracy", "ba",
    ),
    "Kappa": ("test_kappa", "kappa"),
}
CONTRASTS = (
    ("C-B", "multihead_kd", "multihead_ce", "primary"),
    ("C-A", "multihead_kd", "single_head_kd", "secondary"),
    ("B-A", "multihead_ce", "single_head_kd", "context"),
)
BASE = Path(__file__).resolve().parents[2]
DEFAULT_A_MANIFEST = (
    REPORTS_ROOT / "loso/distill/kd_completion_20261019_v1/experiment_manifest.json"
)
DEFAULT_QUEUE = REPORTS_ROOT / "loso/distill/queue"


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default


def _read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def _number(value: Any) -> float | None:
    if value is None or str(value).strip() == "":
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _first_number(row: dict[str, Any], candidates: tuple[str, ...]) -> float | None:
    for name in candidates:
        value = _number(row.get(name))
        if value is not None:
            return value
    return None


def _plan_params(teacher: str, student: str) -> dict[str, float | int]:
    if student == "ifnet":
        batch, decay = 16, 0.01
    else:
        batch, decay = 32, 0.0001
    if teacher == "mirepnet":
        kd = {"ifnet": (0.5, 2.0), "eegnet": (0.3, 3.0),
              "adfcnn": (0.4, 2.0)}[student]
    else:
        kd = (0.25, 1.0)
    return {
        "epochs": 100, "lr": 0.001, "weight_decay": decay,
        "batch_size": batch, "lam_kd": kd[0], "temperature": kd[1],
    }


def _matches_number(actual: Any, expected: Any) -> bool:
    value = _number(actual)
    if value is None:
        return True
    return math.isclose(value, float(expected), rel_tol=1e-8, abs_tol=1e-10)


def _exact_number(actual: Any, expected: Any) -> bool:
    value = _number(actual)
    if value is None or expected is None:
        return False
    return math.isclose(value, float(expected), rel_tol=1e-8, abs_tol=1e-10)


def _row_params_match(row: dict[str, Any], expected: dict[str, Any]) -> bool:
    fields = {
        "lam_kd": ("lam_kd",),
        "temperature": ("temperature", "T"),
        "epochs": ("student_epochs", "epochs"),
        "lr": ("student_lr", "lr"),
        "weight_decay": ("student_weight_decay", "weight_decay"),
        "batch_size": ("student_batch_size", "batch_size"),
    }
    for name, candidates in fields.items():
        raw = next((row.get(key) for key in candidates
                    if row.get(key) is not None and str(row.get(key)).strip() != ""), None)
        if raw is not None and not _matches_number(raw, expected[name]):
            return False
    return True


def _normalize(raw: dict[str, Any], *, dataset: str, teacher: str,
               student: str, arm: str, source: str, source_kind: str,
               job_status: str = "", params_source: str = "",
               params: dict[str, Any] | None = None,
               protocol: str = "") -> dict[str, Any] | None:
    method = str(raw.get("method", "")).strip().lower()
    if method and method not in METHOD_TO_ARM:
        return None
    seed = _number(raw.get("seed"))
    subject = _number(raw.get("subject"))
    if subject is None:
        key = _number(raw.get("key"))
        subject = key + 1 if key is not None else None
    if seed is None or subject is None:
        return None
    seed, subject = int(seed), int(subject)
    values = {
        name: _first_number(raw, keys) for name, keys in METRICS.items()
    }
    params = params or {}

    def resolved_number(names, expected=None):
        for name in names:
            value = _number(raw.get(name))
            if value is not None:
                return value
        return _number(expected)

    row = {
        "dataset": dataset,
        "teacher": teacher.lower(),
        "student": student.lower(),
        "arm": arm,
        "arm_label": ARM_LABELS[arm],
        "seed": seed,
        "subject": subject,
        "method": str(raw.get("method") or ""),
        "accuracy_pct": values["Accuracy (%)"],
        "balanced_accuracy_pct": values["Balanced Accuracy (%)"],
        "kappa": values["Kappa"],
        "n_test": int(_number(raw.get("n_test", raw.get("test_count"))) or 0),
        "source_manifest_sha256": str(raw.get("source_manifest_sha256") or ""),
        "student_input_manifest_sha256": str(
            raw.get("student_input_manifest_sha256") or ""),
        "test_uid_hash": str(raw.get("test_uid_hash") or raw.get("test_uid_sha256") or ""),
        "recorded_test_uid_hash": str(
            raw.get("test_uid_hash") or raw.get("test_uid_sha256") or ""),
        "test_uid_resolution": "pending",
        "protocol": str(raw.get("protocol") or protocol or "").lower(),
        "student_input_policy_sha256": str(raw.get("student_input_policy_sha256") or ""),
        "teacher_checkpoint_sha256": str(raw.get("teacher_checkpoint_sha256") or ""),
        "teacher_target_manifest_sha256": str(
            raw.get("teacher_target_manifest_sha256") or ""),
        "teacher_seed": str(raw.get("teacher_seed") or ""),
        "teacher_used": str(raw.get("teacher_used") or ""),
        "prediction_head": str(raw.get("prediction_head") or ""),
        "training_device": str(raw.get("training_device") or ""),
        "epochs": resolved_number(("student_epochs", "epochs"), params.get("epochs")),
        "lr": resolved_number(("student_lr", "lr"), params.get("lr")),
        "weight_decay": resolved_number(
            ("student_weight_decay", "weight_decay"), params.get("weight_decay")),
        "batch_size": resolved_number(
            ("student_batch_size", "batch_size"), params.get("batch_size")),
        "lam_kd": (None if arm == "multihead_ce" else
                   resolved_number(("lam_kd",), params.get("lam_kd"))),
        "temperature": (None if arm == "multihead_ce" else
                        resolved_number(("temperature", "T"), params.get("temperature"))),
        "warmup_epochs": resolved_number(("warmup_epochs",), params.get("warmup_epochs", 0)),
        "optimizer": str(raw.get("optimizer") or params.get("optimizer") or "adamw"),
        "scheduler": str(raw.get("scheduler") or params.get("scheduler")
                         or "CosineAnnealingLR"),
        "sampler": str(raw.get("sampler") or ""),
        "initial_state_hash": str(raw.get("initial_state_hash") or
                                  raw.get("initial_hash") or ""),
        "initial_backbone_hash": str(raw.get("initial_backbone_hash") or ""),
        "batch_order_hash": str(raw.get("batch_order_hash") or ""),
        "train_uid_hash": str(raw.get("train_uid_hash") or ""),
        "failure_status": str(raw.get("failure_status") or ""),
        "source_path": source,
        "source_kind": source_kind,
        "job_status": job_status,
        "params_source": params_source,
    }
    return row


def _run_distill_uid_hash(values: np.ndarray) -> str:
    """Hash format used by the existing single-head LOSO runner."""
    array = np.asarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("utf-8"))
    digest.update(str(tuple(array.shape)).encode("utf-8"))
    digest.update(np.ascontiguousarray(array).tobytes())
    return digest.hexdigest()


def _multihead_uid_hash(values: np.ndarray) -> str:
    """Hash format emitted by the queued multihead trainer."""
    array = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode("ascii"))
    digest.update(np.asarray(array.shape, dtype=np.int64).tobytes())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _canonical_uid_set_hash(values: np.ndarray) -> str:
    """Order-independent identity for a LOSO held-out sample UID set."""
    array = np.asarray(values, dtype=np.int64)
    if array.ndim != 2 or array.shape[1] != 2:
        raise ValueError(f"sample UIDs must have shape (N, 2), got {array.shape}")
    order = np.lexsort((array[:, 1], array[:, 0]))
    ordered = np.ascontiguousarray(array[order], dtype=np.int64)
    digest = hashlib.sha256()
    digest.update(b"loso-sample-uid-set-v1\\0")
    digest.update(np.asarray(ordered.shape, dtype=np.int64).tobytes())
    digest.update(ordered.tobytes())
    return digest.hexdigest()


def _verify_uid_identities(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Validate every result's split identity against the current verified input.

    Historical A CSVs predate per-row test UID hashes. Their missing hash is
    reconstructed only from the exact current model-input UID map after the
    recorded source manifest, preprocessing policy, input manifest, LOSO
    protocol, held-out subject, and test count all agree. Hashes from the two
    training implementations are checked using their respective encodings,
    then normalized to one order-independent UID-set hash for pairing.
    """
    from data.loso_source import load_dataset

    loaded: dict[tuple[str, str], Any] = {}
    valid: list[dict[str, Any]] = []
    rejects: list[dict[str, Any]] = []
    for row in records:
        dataset, student = row["dataset"], row["student"]
        subject = int(row["subject"])
        context = {
            "source": row.get("source_path", ""), "dataset": dataset,
            "teacher": row["teacher"], "student": student,
            "seed": row["seed"], "subject": subject, "arm": row["arm"],
        }
        try:
            if row.get("protocol") != "loso":
                raise ValueError(f"result protocol is not verified LOSO: {row.get('protocol')!r}")
            key = (dataset, student)
            if key not in loaded:
                # This is read-only identity validation. load_dataset verifies
                # source/input manifests and never writes or rebuilds caches.
                with redirect_stdout(io.StringIO()):
                    loaded[key] = load_dataset(
                        dataset, student, cache_root=LOSO_CACHE_ROOT)
            data = loaded[key]
            if row.get("source_manifest_sha256") != data.source_manifest_sha256:
                raise ValueError("source manifest SHA does not match the current LOSO source")
            current_policy = str(data.identity.get("input_policy_sha256") or "")
            if not current_policy or row.get("student_input_policy_sha256") != current_policy:
                raise ValueError("student input policy SHA does not match the current model policy")
            current_input_manifest = str(data.input_manifest_sha256 or "")
            if row.get("student_input_manifest_sha256", "") != current_input_manifest:
                raise ValueError("student input manifest SHA does not match the current input")
            if not 1 <= subject <= DATASETS[dataset]:
                raise ValueError("held-out subject is outside the declared dataset")
            test_uids = np.asarray(data.sample_uid[data.subjects == subject - 1], dtype=np.int64)
            if not len(test_uids) or int(row.get("n_test") or 0) != len(test_uids):
                raise ValueError("test count does not match the held-out subject UID set")

            recorded = row.get("recorded_test_uid_hash", "")
            if recorded:
                expected_raw_hash = (
                    _run_distill_uid_hash(test_uids)
                    if row["arm"] == "single_head_kd"
                    else _multihead_uid_hash(test_uids)
                )
                if recorded != expected_raw_hash:
                    raise ValueError("recorded test UID hash does not match the verified source split")
                resolution = "recorded_hash_verified_against_source"
            elif row["arm"] == "single_head_kd":
                resolution = "derived_from_verified_source_policy_and_loso_subject"
            else:
                raise ValueError("multihead result is missing its required recorded test UID hash")

            row["test_uid_hash"] = _canonical_uid_set_hash(test_uids)
            row["test_uid_hash_scheme"] = "loso-sample-uid-set-v1"
            row["test_uid_resolution"] = resolution
            valid.append(row)
        except Exception as exc:  # noqa: BLE001 - preserve the issue in validation output
            rejects.append({**context, "reason": "UID/split provenance: " +
                            f"{type(exc).__name__}: {exc}"})
    return valid, rejects


def _row_reasons(row: dict[str, Any], arm: str) -> list[str]:
    reasons = []
    if row["failure_status"] not in {"", "complete"}:
        reasons.append("row failure_status is " + row["failure_status"])
    if row["dataset"] not in DATASETS:
        reasons.append("unexpected dataset")
    if row["teacher"] not in TEACHERS or row["student"] not in STUDENTS:
        reasons.append("unexpected teacher/student")
    if row["seed"] not in SEEDS:
        reasons.append("seed outside 666/667/668")
    if not 1 <= row["subject"] <= DATASETS.get(row["dataset"], 0):
        reasons.append("subject outside expected LOSO folds")
    if row["accuracy_pct"] is None:
        reasons.append("missing/nonfinite Accuracy")
    if row["n_test"] <= 0:
        reasons.append("missing test count")
    if not row["source_manifest_sha256"]:
        reasons.append("missing source manifest identity")
    if not row["student_input_policy_sha256"]:
        reasons.append("missing student input policy identity")
    if arm == "single_head_kd":
        if not row["teacher_checkpoint_sha256"]:
            reasons.append("missing teacher checkpoint identity")
        if not row["teacher_target_manifest_sha256"]:
            reasons.append("missing teacher target manifest identity")
        if row["teacher_seed"] and row["teacher_seed"] != str(row["seed"]):
            reasons.append("teacher seed differs from student seed")
        if not row["test_uid_hash"] or not row["test_uid_resolution"].startswith(
                ("recorded_hash_verified", "derived_from_verified")):
            reasons.append("test UID set was not verified")
    elif arm == "multihead_ce":
        if row["teacher_used"].lower() in {"true", "1"}:
            reasons.append("CE row unexpectedly used a teacher")
        if row["prediction_head"] and row["prediction_head"] != "deep_original_classifier":
            reasons.append("CE prediction was not from the declared deep head")
        if not row["test_uid_hash"]:
            reasons.append("missing explicit test UID hash")
        if row["sampler"] != "ClassSubjectBalancedSampler":
            reasons.append("unexpected/missing class-subject sampler")
        if not row["initial_state_hash"] or not row["initial_backbone_hash"]:
            reasons.append("missing initial state/backbone hashes")
        if not row["batch_order_hash"] or not row["train_uid_hash"]:
            reasons.append("missing batch-order/source-train hashes")
        if not row["training_device"].startswith("cuda:"):
            reasons.append("multihead CE was not verified as a CUDA run")
    elif arm == "multihead_kd":
        if row["teacher_used"].lower() not in {"true", "1"}:
            reasons.append("KD row does not confirm teacher use")
        if not row["teacher_checkpoint_sha256"]:
            reasons.append("missing teacher checkpoint identity")
        if not row["teacher_target_manifest_sha256"]:
            reasons.append("missing teacher target manifest identity")
        if row["prediction_head"] and row["prediction_head"] != "deep_original_classifier":
            reasons.append("KD prediction was not from the declared deep head")
        if not row["test_uid_hash"]:
            reasons.append("missing explicit test UID hash")
        if row["sampler"] != "ClassSubjectBalancedSampler":
            reasons.append("unexpected/missing class-subject sampler")
        if not row["initial_state_hash"] or not row["initial_backbone_hash"]:
            reasons.append("missing initial state/backbone hashes")
        if not row["batch_order_hash"] or not row["train_uid_hash"]:
            reasons.append("missing batch-order/source-train hashes")
        if not row["training_device"].startswith("cuda:"):
            reasons.append("multihead KD was not verified as a CUDA run")
    return reasons


def _record_rows_from_progress(progress: dict[str, Any]) -> list[dict[str, Any]]:
    records = progress.get("records", [])
    if isinstance(records, dict):
        records = list(records.values())
    rows = []
    for record in records if isinstance(records, list) else []:
        if isinstance(record, dict) and isinstance(record.get("row"), dict):
            rows.append(record["row"])
    return rows


def _snapshot_expected_params(args: dict[str, Any]) -> dict[str, Any]:
    return {
        "epochs": args.get("epochs"),
        "lr": args.get("lr"),
        "weight_decay": args.get("weight_decay"),
        "batch_size": args.get("batch_size"),
        "lam_kd": args.get("lam_kd"),
        "temperature": args.get("temperature"),
    }


def _snapshot_matches_a(args: dict[str, Any], dataset: str, teacher: str,
                        student: str) -> bool:
    if args.get("protocol") != "loso":
        return False
    if str(args.get("dataset", "")).lower() != dataset.lower():
        return False
    if str(args.get("teacher", "")).lower() != teacher:
        return False
    if str(args.get("student", "")).lower() != student:
        return False
    methods = {str(method).lower() for method in args.get("methods", [])}
    if methods != {"kd_all"}:
        return False
    expected = _plan_params(teacher, student)
    actual = _snapshot_expected_params(args)
    return all(_exact_number(actual.get(key), value)
               for key, value in expected.items())


def _snapshot_matches_multihead(args: dict[str, Any], exp: dict[str, Any],
                                arm: str, dataset: str, teacher: str,
                                student: str) -> bool:
    if args.get("protocol") != "loso":
        return False
    if str(args.get("dataset", "")).lower() != dataset.lower():
        return False
    if str(args.get("teacher", "")).lower() != teacher:
        return False
    if str(args.get("student", "")).lower() != student:
        return False
    expected_method = "MultiHead_CE" if arm == "multihead_ce" else "MultiHead_KD"
    if args.get("methods") != [expected_method]:
        return False
    if sorted(int(seed) for seed in args.get("seeds", [])) != list(SEEDS):
        return False
    if sorted(int(key) for key in args.get("keys", [])) != list(range(DATASETS[dataset])):
        return False
    training = exp.get("training") or {}
    kd_params = exp.get("params") or {}
    expected = _plan_params(teacher, student)
    for name in ("epochs", "lr", "weight_decay", "batch_size"):
        if not _exact_number(args.get(name), expected[name]):
            return False
        if not _exact_number(training.get(name), expected[name]):
            return False
    if arm == "multihead_kd":
        if (not _exact_number(args.get("lam_kd"), expected["lam_kd"])
                or not _exact_number(args.get("temperature"), expected["temperature"])
                or not _exact_number(kd_params.get("lam_kd"), expected["lam_kd"])
                or not _exact_number(kd_params.get("temperature"), expected["temperature"])):
            return False
    return True


def collect(manifest_path: Path, queue_root: Path):
    records: list[dict[str, Any]] = []
    rejects: list[dict[str, Any]] = []
    source_inventory: list[dict[str, Any]] = []
    a_sources: dict[tuple[str, str, str], dict[str, Any]] = {}

    manifest = _read_json(manifest_path, {})
    manifest_protocol = str(manifest.get("protocol") or "").lower()
    for section in ("reused_existing_pair_dataset_cells", "new_pair_dataset_cells"):
        for entry in manifest.get(section, []):
            dataset = str(entry.get("dataset", ""))
            teacher = str(entry.get("teacher", "")).lower()
            student = str(entry.get("student", "")).lower()
            if dataset not in DATASETS or teacher not in TEACHERS or student not in STUDENTS:
                continue
            expected = _plan_params(teacher, student)
            for name in ("epochs", "lr", "weight_decay", "batch_size",
                         "lam_kd", "temperature"):
                if entry.get(name) is not None:
                    expected[name] = entry[name]
            csv_path = Path(entry.get("csv", ""))
            meta = {
                "dataset": dataset, "teacher": teacher, "student": student,
                "expected_params": expected,
                "params_source": str(entry.get("parameter_source") or section),
                "manifest_section": section,
            }
            a_sources[(dataset, teacher, student)] = meta
            rows = _read_csv(csv_path)
            source_inventory.append({
                "arm": "single_head_kd", "dataset": dataset, "teacher": teacher,
                "student": student, "source": str(csv_path), "source_kind": "A manifest CSV",
                "rows_seen": len(rows), "exists": csv_path.is_file(),
                "params_source": meta["params_source"],
            })
            for raw in rows:
                if not _row_params_match(raw, expected):
                    rejects.append({"source": str(csv_path), "reason": "A row parameter mismatch",
                                    "dataset": dataset, "teacher": teacher,
                                    "student": student, "seed": raw.get("seed"),
                                    "subject": raw.get("subject")})
                    continue
                row = _normalize(raw, dataset=dataset, teacher=teacher, student=student,
                                 arm="single_head_kd", source=str(csv_path),
                                 source_kind="A manifest CSV",
                                 params_source=meta["params_source"], params=expected,
                                 protocol=manifest_protocol)
                if row is not None:
                    records.append(row)

    jobs_root = queue_root / "jobs"
    for spec_path in sorted(jobs_root.glob("*/spec.json")):
        job_dir = spec_path.parent
        state = _read_json(job_dir / "state.json", {})
        spec_file = _read_json(spec_path, {})
        snapshot = spec_file.get("snapshot", {})
        args = snapshot.get("args", {})
        exp = snapshot.get("experiment_config", {})
        methods = {str(method).lower() for method in args.get("methods", [])}
        dataset = str(args.get("dataset", ""))
        teacher = str(args.get("teacher", "")).lower()
        student = str(args.get("student", "")).lower()
        variant = str(exp.get("variant") or "")
        if variant in {"multihead_ce", "multihead_kd"}:
            arm = variant
            expected = _snapshot_expected_params(args)
            if not _snapshot_matches_multihead(
                    args, exp, arm, dataset, teacher, student):
                rejects.append({
                    "source": str(spec_path),
                    "reason": "multihead frozen snapshot differs from the approved protocol",
                    "dataset": dataset, "teacher": teacher, "student": student,
                    "arm": arm, "job_id": state.get("id"),
                })
                continue
        elif (dataset in DATASETS and teacher in TEACHERS and student in STUDENTS
              and _snapshot_matches_a(args, dataset, teacher, student)):
            arm = "single_head_kd"
            expected = _plan_params(teacher, student)
        else:
            continue

        status = str(state.get("status") or "")
        progress = _read_json(job_dir / "progress.json", {})
        raw_rows = _record_rows_from_progress(progress)
        if not raw_rows:
            raw_rows = _read_csv(job_dir / "results.csv")
        source_inventory.append({
            "arm": arm, "dataset": dataset, "teacher": teacher, "student": student,
            "source": str(job_dir), "source_kind": "queue progress",
            "rows_seen": len(raw_rows), "exists": True, "job_id": state.get("id"),
            "job_status": status, "params_source": str(exp.get("path") or "frozen queue snapshot"),
        })
        for raw in raw_rows:
            if not _row_params_match(raw, expected):
                rejects.append({"source": str(job_dir), "reason": "queue row parameter mismatch",
                                "dataset": dataset, "teacher": teacher,
                                "student": student, "seed": raw.get("seed"),
                                "subject": raw.get("subject")})
                continue
            row = _normalize(raw, dataset=dataset, teacher=teacher, student=student,
                             arm=arm, source=str(job_dir / "progress.json"),
                             source_kind="queue progress", job_status=status,
                             params_source="frozen queue snapshot", params=expected,
                             protocol=str(args.get("protocol") or ""))
            if row is not None:
                records.append(row)

    records, uid_rejects = _verify_uid_identities(records)
    rejects.extend(uid_rejects)

    valid: list[dict[str, Any]] = []
    for row in records:
        reasons = _row_reasons(row, row["arm"])
        if reasons:
            rejects.append({
                "source": row["source_path"], "reason": "; ".join(reasons),
                "dataset": row["dataset"], "teacher": row["teacher"],
                "student": row["student"], "arm": row["arm"],
                "seed": row["seed"], "subject": row["subject"],
            })
        else:
            valid.append(row)

    merged, duplicate_issues = _deduplicate(valid)
    rejects.extend(duplicate_issues)

    # CE never depends on the teacher. The single trained CE result is mirrored
    # into both teacher sections only after its teacher-free provenance passes.
    ce_rows = [row for row in merged if row["arm"] == "multihead_ce"]
    for row in ce_rows:
        for teacher in TEACHERS:
            if row["teacher"] == teacher:
                continue
            clone = dict(row)
            clone["teacher"] = teacher
            clone["source_kind"] = "teacher-independent CE shared result"
            merged.append(clone)

    return merged, rejects, source_inventory


def _same_value(a: Any, b: Any) -> bool:
    if a is None or b is None:
        return a is b
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return math.isclose(float(a), float(b), rel_tol=1e-8, abs_tol=1e-8)
    return str(a) == str(b)


def _deduplicate(rows: list[dict[str, Any]]):
    grouped: dict[tuple[Any, ...], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["dataset"], row["teacher"], row["student"], row["arm"],
               row["seed"], row["subject"])
        grouped.setdefault(key, []).append(row)
    merged = []
    issues = []
    compare_fields = (
        "accuracy_pct", "balanced_accuracy_pct", "kappa",
        "source_manifest_sha256", "test_uid_hash",
        "student_input_policy_sha256", "teacher_checkpoint_sha256",
        "teacher_target_manifest_sha256",
    )
    for key, values in grouped.items():
        primary = dict(values[0])
        conflicts = []
        for other in values[1:]:
            for field in compare_fields:
                left, right = primary.get(field), other.get(field)
                if left in (None, ""):
                    primary[field] = right
                elif right not in (None, "") and not _same_value(left, right):
                    conflicts.append(field)
            if other.get("n_test") and not primary.get("n_test"):
                primary["n_test"] = other["n_test"]
        if conflicts:
            issues.append({
                "source": " | ".join(sorted({row["source_path"] for row in values})),
                "reason": "conflicting duplicate fold records: " + ",".join(sorted(set(conflicts))),
                "dataset": key[0], "teacher": key[1], "student": key[2],
                "arm": key[3], "seed": key[4], "subject": key[5],
            })
            continue
        primary["source_path"] = " | ".join(sorted({row["source_path"] for row in values}))
        primary["source_kind"] = " | ".join(sorted({row["source_kind"] for row in values}))
        merged.append(primary)
    return merged, issues


def _identity_match(left: dict[str, Any], right: dict[str, Any], *,
                    compare_teacher: bool, compare_training: bool):
    reasons = []
    for field in ("source_manifest_sha256", "student_input_policy_sha256"):
        if not left.get(field) or left.get(field) != right.get(field):
            reasons.append(field + " mismatch/missing")
    left_uid, right_uid = left.get("test_uid_hash"), right.get("test_uid_hash")
    if left_uid and right_uid:
        if left_uid != right_uid:
            reasons.append("canonical test UID set hash mismatch")
    else:
        reasons.append("verified test UID set hash missing")
    if compare_teacher:
        for field in ("teacher_checkpoint_sha256", "teacher_target_manifest_sha256"):
            if not left.get(field) or left.get(field) != right.get(field):
                reasons.append(field + " mismatch/missing")
    if compare_training:
        for field in ("initial_state_hash", "initial_backbone_hash",
                      "batch_order_hash", "train_uid_hash"):
            if not left.get(field) or left.get(field) != right.get(field):
                reasons.append(field + " mismatch/missing")
    return not reasons, reasons


def _expected_fold_keys(dataset: str):
    return {(seed, subject) for seed in SEEDS
            for subject in range(1, DATASETS[dataset] + 1)}


def _index_records(rows):
    return {
        (row["dataset"], row["teacher"], row["student"], row["arm"],
         row["seed"], row["subject"]): row
        for row in rows
    }


def _group_status(index, dataset, teacher, student, arm):
    expected = _expected_fold_keys(dataset)
    present = {
        (seed, subject)
        for (ds, tch, stu, method, seed, subject) in index
        if (ds, tch, stu, method) == (dataset, teacher, student, arm)
    }
    return {
        "dataset": dataset, "teacher": teacher, "student": student, "arm": arm,
        "expected_folds": len(expected), "present_folds": len(present),
        "complete": present == expected,
        "missing_folds": sorted(expected - present),
        "unexpected_folds": sorted(present - expected),
    }


def _metric_value(row, metric):
    return row.get({
        "Accuracy (%)": "accuracy_pct",
        "Balanced Accuracy (%)": "balanced_accuracy_pct",
        "Kappa": "kappa",
    }[metric])


def _aggregate(index, dataset, teacher, student, arm, metric):
    status = _group_status(index, dataset, teacher, student, arm)
    row = {
        "dataset": dataset, "teacher": teacher, "student": student,
        "arm": arm, "method": ARM_LABELS[arm], "metric": metric,
        "expected_folds": status["expected_folds"],
        "present_folds": status["present_folds"],
        "complete": status["complete"],
        "mean": None,
    }
    seed_means = {}
    missing_metric = []
    for seed in SEEDS:
        values = []
        for subject in range(1, DATASETS[dataset] + 1):
            record = index.get((dataset, teacher, student, arm, seed, subject))
            value = _metric_value(record, metric) if record else None
            if value is None:
                missing_metric.append((seed, subject))
            else:
                values.append(value)
        seed_means[seed] = (statistics.mean(values)
                            if len(values) == DATASETS[dataset] else None)
    row["seed_666"] = seed_means[666]
    row["seed_667"] = seed_means[667]
    row["seed_668"] = seed_means[668]
    row["missing_metric_folds"] = missing_metric
    if status["complete"] and not missing_metric:
        row["mean"] = statistics.mean(seed_means.values())
    return row


def _paired(index, dataset, teacher, student, contrast, metric):
    label, arm_a, arm_b, role = contrast
    differences_by_seed: dict[int, dict[int, float]] = {seed: {} for seed in SEEDS}
    identity_errors = []
    metric_missing = []
    for seed in SEEDS:
        for subject in range(1, DATASETS[dataset] + 1):
            a = index.get((dataset, teacher, student, arm_a, seed, subject))
            b = index.get((dataset, teacher, student, arm_b, seed, subject))
            if a is None or b is None:
                identity_errors.append(f"missing {seed}/S{subject:02d}")
                continue
            same, reasons = _identity_match(
                a, b, compare_teacher=(label == "C-A"),
                compare_training=(label == "C-B"))
            if not same:
                identity_errors.append(f"{seed}/S{subject:02d}: " + ", ".join(reasons))
                continue
            a_value, b_value = _metric_value(a, metric), _metric_value(b, metric)
            if a_value is None or b_value is None:
                metric_missing.append(f"{seed}/S{subject:02d}")
                continue
            differences_by_seed[seed][subject] = a_value - b_value

    all_subjects = set(range(1, DATASETS[dataset] + 1))
    complete = (
        not identity_errors and not metric_missing
        and all(set(differences_by_seed[seed]) == all_subjects for seed in SEEDS)
    )
    result = {
        "dataset": dataset, "teacher": teacher, "student": student,
        "contrast": label, "role": role, "metric": metric,
        "arm_a": ARM_LABELS[arm_a], "arm_b": ARM_LABELS[arm_b],
        "expected_subjects": DATASETS[dataset], "paired_subjects": 0,
        "complete": complete, "mean_difference": None,
        "ci95_low": None, "ci95_high": None,
        "wins": None, "ties": None, "losses": None,
        "seed_666_difference": None, "seed_667_difference": None,
        "seed_668_difference": None,
        "identity_or_missing_reason": "",
    }
    common = set.intersection(*(set(differences_by_seed[seed]) for seed in SEEDS))
    result["paired_subjects"] = len(common)
    for seed in SEEDS:
        vals = [differences_by_seed[seed][subject]
                for subject in common if subject in differences_by_seed[seed]]
        if len(vals) == DATASETS[dataset]:
            result[f"seed_{seed}_difference"] = statistics.mean(vals)
    if complete:
        per_subject = np.asarray([
            statistics.mean(differences_by_seed[seed][subject] for seed in SEEDS)
            for subject in sorted(all_subjects)
        ], dtype=np.float64)
        result["mean_difference"] = float(per_subject.mean())
        rng = np.random.default_rng(666668)
        sample = rng.integers(0, len(per_subject),
                              size=(10000, len(per_subject)))
        bootstrap_means = per_subject[sample].mean(axis=1)
        result["ci95_low"] = float(np.quantile(bootstrap_means, 0.025))
        result["ci95_high"] = float(np.quantile(bootstrap_means, 0.975))
        result["wins"] = int(np.sum(per_subject > 1e-12))
        result["ties"] = int(np.sum(np.abs(per_subject) <= 1e-12))
        result["losses"] = int(np.sum(per_subject < -1e-12))
    else:
        reasons = sorted(set(identity_errors + metric_missing))
        result["identity_or_missing_reason"] = "; ".join(reasons[:20])
    return result


def build_tables(rows, rejects, source_inventory, manifest_path, queue_root):
    index = _index_records(rows)
    group_summaries = []
    paired = []
    seed_rows = []
    for dataset in DATASETS:
        for teacher in TEACHERS:
            for student in STUDENTS:
                for arm in ARMS:
                    for metric in METRICS:
                        summary = _aggregate(index, dataset, teacher, student, arm, metric)
                        group_summaries.append(summary)
                        for seed in SEEDS:
                            seed_rows.append({
                                "dataset": dataset, "teacher": teacher, "student": student,
                                "arm": arm, "method": ARM_LABELS[arm], "metric": metric,
                                "seed": seed,
                                "mean": summary[f"seed_{seed}"],
                                "expected_subjects": DATASETS[dataset],
                                "present_folds": summary["present_folds"],
                            })
                for contrast in CONTRASTS:
                    for metric in METRICS:
                        paired.append(_paired(index, dataset, teacher, student, contrast, metric))

    subject_rows = []
    for dataset in DATASETS:
        for teacher in TEACHERS:
            for student in STUDENTS:
                for seed in SEEDS:
                    for subject in range(1, DATASETS[dataset] + 1):
                        row = {
                            "dataset": dataset, "teacher": teacher, "student": student,
                            "seed": seed, "subject": subject,
                        }
                        for arm in ARMS:
                            record = index.get((dataset, teacher, student, arm, seed, subject), {})
                            for metric, field in (
                                ("accuracy_pct", "accuracy_pct"),
                                ("balanced_accuracy_pct", "balanced_accuracy_pct"),
                                ("kappa", "kappa"),
                            ):
                                row[f"{arm}_{metric}"] = record.get(field)
                        subject_rows.append(row)
    full_validation = {
        "generated_at_local": datetime.now().astimezone().isoformat(),
        "protocol": "LOSO",
        "datasets": DATASETS,
        "seeds": list(SEEDS),
        "teacher_order": list(TEACHERS),
        "student_order": list(STUDENTS),
        "arms": list(ARMS),
        "aggregation": (
            "For each seed, equal-weight mean across held-out subjects; "
            "then equal-weight mean over seeds 666, 667 and 668."
        ),
        "primary_contrast": "C-B: multihead KD minus multihead CE",
        "secondary_contrast": "C-A: multihead KD minus reused single-head KD",
        "context_contrast": "B-A: multihead CE minus reused single-head KD",
        "ci": "95% bootstrap over subject-level differences averaged equally over seeds",
        "bootstrap_resamples": 10000,
        "manifest_path": str(manifest_path),
        "queue_root": str(queue_root),
        "valid_fold_rows": len(rows),
        "rejected_or_conflicting_records": len(rejects),
        "uid_recorded_and_verified_rows": sum(
            1 for row in rows
            if row.get("test_uid_resolution") == "recorded_hash_verified_against_source"
        ),
        "uid_derived_from_verified_loso_rows": sum(
            1 for row in rows
            if row.get("test_uid_resolution") ==
            "derived_from_verified_source_policy_and_loso_subject"
        ),
        "source_inventory": source_inventory,
        "issues": rejects,
    }
    return index, group_summaries, seed_rows, paired, subject_rows, full_validation


def _csv_write(path: Path, rows: list[dict[str, Any]]):
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = list(rows)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _style_sheet(ws, widths=None):
    from openpyxl.styles import Alignment, Font, PatternFill

    ws.sheet_view.showGridLines = False
    ws.freeze_panes = "A2"
    if ws.max_row >= 1:
        ws.auto_filter.ref = ws.dimensions
    header_fill = PatternFill("solid", fgColor="1F4E78")
    for cell in ws[1]:
        cell.fill = header_fill
        cell.font = Font(name="Arial", bold=True, color="FFFFFF")
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in ws.iter_rows(min_row=2):
        for cell in row:
            cell.alignment = Alignment(horizontal="center", vertical="center")
            if isinstance(cell.value, float):
                cell.number_format = "0.00"
    for column, width in (widths or {}).items():
        ws.column_dimensions[column].width = width
    ws.row_dimensions[1].height = 32


def _add_table_sheet(workbook, name, rows, widths=None):
    ws = workbook.create_sheet(name)
    if rows:
        fields = list(rows[0])
        ws.append(fields)
        for row in rows:
            ws.append([row.get(field) for field in fields])
    else:
        ws.append(["status"])
        ws.append(["no valid records yet"])
    _style_sheet(ws, widths)
    return ws


def _write_workbook(path: Path, group_summaries, seed_rows, paired,
                    subject_rows, rows, validation):
    try:
        from openpyxl import Workbook
    except ImportError as exc:
        raise RuntimeError("openpyxl is required to write the summary workbook") from exc

    wb = Workbook()
    initial = wb.active
    wb.remove(initial)
    metric_sheets = (
        ("Accuracy (%)", "Accuracy"),
        ("Balanced Accuracy (%)", "BA"),
        ("Kappa", "Kappa"),
    )
    for metric, suffix in metric_sheets:
        subset = [r for r in group_summaries if r["metric"] == metric]
        # A teacher-specific sheet keeps student/method as the first two
        # columns, followed only by dataset/task result columns.
        for teacher in TEACHERS:
            matrix = []
            keys = {}
            for row in subset:
                if row["teacher"] != teacher:
                    continue
                key = (row["student"], row["arm"])
                keys.setdefault(key, {
                    "student": row["student"],
                    "method": ARM_LABELS[row["arm"]],
                })
                keys[key][row["dataset"]] = row["mean"]
            for key in sorted(keys, key=lambda k: (
                    STUDENTS.index(k[0]), ARMS.index(k[1]))):
                matrix.append(keys[key])
            teacher_label = "MIRepNet" if teacher == "mirepnet" else "CbraMod"
            ws = wb.create_sheet(f"{teacher_label} {suffix}")
            fields = ["student", "method", *DATASETS.keys()]
            ws.append(fields)
            for row in matrix:
                ws.append([row.get(field) for field in fields])
            _style_sheet(ws, {"A": 14, "B": 28,
                              **{chr(67 + i): 15 for i in range(len(DATASETS))}})
            ws.freeze_panes = "C2"
            ws.sheet_view.showGridLines = False
            ws.auto_filter.ref = ws.dimensions

    _add_table_sheet(wb, "Seed Means", seed_rows)
    _add_table_sheet(wb, "Paired Comparisons", paired)
    _add_table_sheet(wb, "Per Subject Seed", subject_rows)
    _add_table_sheet(wb, "Per Fold", rows)
    _add_table_sheet(wb, "Validation Issues", validation["issues"])
    notes = [
        {"item": "Arms", "value": "A existing single-head KD; B multi-head CE; C multi-head KD."},
        {"item": "Prediction", "value": "All new methods evaluate only the original/deep head; no head ensemble."},
        {"item": "Primary comparison", "value": "C-B isolates KD added to the same three-head supervision."},
        {"item": "Secondary comparison", "value": "C-A compares multi-head KD with reusable single-head KD."},
        {"item": "Context comparison", "value": "B-A changes both supervision placement and teacher use."},
        {"item": "Aggregation", "value": validation["aggregation"]},
        {"item": "Confidence interval", "value": validation["ci"]},
        {"item": "Missing results", "value": "Incomplete seed/fold groups and unavailable metrics remain blank."},
        {"item": "A-arm validation", "value": "A rows require exact 666/667/668 folds, source and preprocessing identity, teacher checkpoint/target provenance, and a verified test UID set. Missing historical UID hashes are derived only when the recorded LOSO source, input policy/cache, subject and test count match the current verified input."},
        {"item": "Parameters", "value": "See queue snapshots and source manifest; no parameters were selected from target results."},
    ]
    _add_table_sheet(wb, "Notes", notes, {"A": 28, "B": 110})
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"preserving existing workbook: {path}")
    wb.save(path)


def _audit_summary(group_summaries, rows, rejects):
    counts = {
        "valid_fold_rows": len(rows),
        "issues": len(rejects),
        "uid_recorded_and_verified_rows": sum(
            1 for row in rows
            if row.get("test_uid_resolution") == "recorded_hash_verified_against_source"
        ),
        "uid_derived_from_verified_loso_rows": sum(
            1 for row in rows
            if row.get("test_uid_resolution") ==
            "derived_from_verified_source_policy_and_loso_subject"
        ),
        "accuracy_complete_groups": sum(
            1 for row in group_summaries
            if row["metric"] == "Accuracy (%)" and row["complete"] and row["mean"] is not None
        ),
        "balanced_accuracy_complete_groups": sum(
            1 for row in group_summaries
            if row["metric"] == "Balanced Accuracy (%)"
            and row["complete"] and row["mean"] is not None
        ),
        "groups_expected": len(DATASETS) * len(TEACHERS) * len(STUDENTS) * len(ARMS),
    }
    return counts


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Audit/summarize multihead CE, multihead KD and reusable single-head KD LOSO results.")
    parser.add_argument("--a-manifest", type=Path, default=DEFAULT_A_MANIFEST)
    parser.add_argument("--queue-root", type=Path, default=DEFAULT_QUEUE)
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--write", action="store_true",
                        help="write CSV/XLSX reports under the checkout results directory")
    args = parser.parse_args(argv)

    rows, rejects, inventory = collect(args.a_manifest, args.queue_root)
    _, summaries, seeds, paired, subjects, validation = build_tables(
        rows, rejects, inventory, args.a_manifest, args.queue_root)
    audit = _audit_summary(summaries, rows, rejects)
    validation["audit_summary"] = audit

    if not args.write:
        print(json.dumps({
            "audit_summary": audit,
            "source_inventory": inventory,
            "issues": rejects,
        }, ensure_ascii=False, indent=2, default=str))
        return 0

    stamp = datetime.now().astimezone().strftime("%Y%m%dT%H%M%S")
    out_dir = args.out_dir or (
        REPORTS_ROOT / "loso/distill" / f"multihead_three_arm_{stamp}"
    )
    # Check every output using the central report-path policy.
    out_dir = require_report_output(Path(out_dir) / "placeholder.csv").parent
    out_dir.mkdir(parents=True, exist_ok=True)
    outputs = {
        "per_fold": out_dir / "per_fold.csv",
        "group_summary": out_dir / "group_summary.csv",
        "seed_means": out_dir / "seed_means.csv",
        "paired_comparisons": out_dir / "paired_comparisons.csv",
        "validation": out_dir / "validation.json",
        "workbook": out_dir / "multihead_three_arm_summary.xlsx",
    }
    existing = [str(path) for path in outputs.values() if path.exists()]
    if existing:
        raise FileExistsError("preserving existing report outputs: " + ", ".join(existing))
    _csv_write(outputs["per_fold"], rows)
    _csv_write(outputs["group_summary"], summaries)
    _csv_write(outputs["seed_means"], seeds)
    _csv_write(outputs["paired_comparisons"], paired)
    validation["outputs"] = {key: str(path) for key, path in outputs.items()}
    validation_path = require_report_output(outputs["validation"])
    validation_path.write_text(
        json.dumps(validation, ensure_ascii=False, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    _write_workbook(outputs["workbook"], summaries, seeds, paired,
                    subjects, rows, validation)
    print(json.dumps({
        "audit_summary": audit,
        "outputs": {key: str(path) for key, path in outputs.items()},
    }, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
