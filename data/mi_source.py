"""Verified broadband trial sources for the five retained MI tasks."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.signal import resample as scipy_resample

import config
from data.channels import AlexMI_chn_names
from experiments.storage import resolve_local_file


@dataclass(frozen=True)
class MITrialSource:
    x: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    trial_uid: np.ndarray
    sample_uid: np.ndarray
    class_mapping: dict[str, int]
    source_path: Path
    source_manifest_sha256: str
    source_manifest: dict[str, Any]


def _sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(resolve_local_file(path)).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _read_manifest(path: Path) -> dict[str, Any]:
    import json

    with Path(resolve_local_file(path)).open(encoding="utf-8") as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"expected a JSON object in source manifest: {path}")
    return value


def _verify_source_files(
    root: Path, manifest: dict[str, Any], names: tuple[str, ...], context: str,
    *, require_bytes: bool = True,
) -> None:
    files = manifest.get("files")
    if not isinstance(files, dict):
        raise ValueError(f"{context}: manifest is missing a files mapping")
    for name in names:
        record = files.get(name)
        if not isinstance(record, dict) or "sha256" not in record or (require_bytes and "bytes" not in record):
            raise ValueError(f"{context}: manifest is missing required size/hash for {name}")
        path = Path(resolve_local_file(root / name))
        if not path.is_file():
            raise FileNotFoundError(f"{context}: required file is missing: {path}")
        if require_bytes and path.stat().st_size != int(record["bytes"]):
            raise ValueError(f"{context}: byte-size mismatch for {path}")
        if _sha256_file(path) != str(record["sha256"]):
            raise ValueError(f"{context}: SHA-256 mismatch for {path}")


def _canonical_session(dataset: str, configured: str | None) -> str:
    aliases = {
        "BNCI2014001": {"session_T": "0train", "0train": "0train"},
        "BNCI2014001-4": {"session_T": "0train", "0train": "0train"},
        "BNCI2014004": {"session_3": "3test", "3test": "3test"},
        "BNCI2015001": {"session_A": "0A", "0A": "0A"},
    }
    if configured is None:
        raise ValueError(f"{dataset}: selected source session is not configured")
    return aliases.get(dataset, {}).get(str(configured), str(configured))


def _task_mapping(dataset: str, settings: dict[str, Any]) -> dict[str, int]:
    mapping = settings.get("class_mapping")
    if not isinstance(mapping, dict) or not mapping:
        raise ValueError(f"{dataset}: class_mapping is missing from dataset configuration")
    return {str(name): int(label) for name, label in mapping.items()}


def _load_source_index(dataset: str, settings: dict[str, Any], source_dir: Path):
    manifest_path = Path(resolve_local_file(source_dir / "manifest.json"))
    if not manifest_path.is_file():
        raise FileNotFoundError(f"{dataset}: broadband source manifest is missing: {manifest_path}")
    manifest = _read_manifest(manifest_path)
    manifest_sha = _sha256_file(manifest_path)
    named_dataset = str(manifest.get("source_dataset", manifest.get("dataset", dataset)))
    expected_name = "BNCI2014001" if dataset == "BNCI2014001-4" else dataset
    if named_dataset not in {dataset, expected_name}:
        raise ValueError(f"{dataset}: source manifest names another dataset")
    _verify_source_files(
        source_dir, manifest, ("X.npy", "labels.npy", "trials.csv"), f"{dataset} broadband source"
    )

    labels = np.asarray(
        np.load(resolve_local_file(source_dir / "labels.npy"), allow_pickle=False)
    ).astype(str)
    trials = pd.read_csv(resolve_local_file(source_dir / "trials.csv"), dtype={"trial_uid": str})
    required = {"subject", "session", "class_name", "trial_uid"}
    missing = sorted(required - set(trials.columns))
    if missing:
        raise ValueError(f"{dataset}: source trials.csv lacks {missing}")
    if len(labels) != len(trials):
        raise ValueError(f"{dataset}: labels.npy and trials.csv row counts differ")
    if not np.array_equal(labels, trials["class_name"].astype(str).to_numpy()):
        raise ValueError(f"{dataset}: labels.npy and trials.csv class names differ")
    if trials["trial_uid"].astype(str).duplicated().any():
        raise ValueError(f"{dataset}: source trial_uid values are not unique")

    source_map = manifest.get("class_map", manifest.get("class_mapping"))
    if not isinstance(source_map, dict):
        raise ValueError(f"{dataset}: source manifest has no class mapping")
    task_map = _task_mapping(dataset, settings)
    for name, label in task_map.items():
        if name not in source_map or int(source_map[name]) != label:
            raise ValueError(f"{dataset}: configured class mapping for {name!r} differs from source")
    if "label_id" in trials:
        expected_ids = np.asarray([int(source_map[name]) for name in labels], dtype=np.int64)
        if not np.array_equal(expected_ids, trials["label_id"].to_numpy(dtype=np.int64)):
            raise ValueError(f"{dataset}: trials.csv label_id differs from source class mapping")

    session = _canonical_session(dataset, settings.get("selected_session"))
    keep = trials["session"].astype(str).eq(session).to_numpy()
    keep &= trials["class_name"].astype(str).isin(task_map).to_numpy()
    selected = trials.loc[keep].copy()
    source_rows = np.flatnonzero(keep)
    if selected.empty:
        raise ValueError(f"{dataset}: no trials match session {session!r} and configured classes")
    selected["label_id"] = np.asarray(
        [task_map[str(name)] for name in selected["class_name"]], dtype=np.int64
    )

    mapping_path = source_dir / "legacy_row_mapping.csv"
    if mapping_path.is_file():
        row_map = pd.read_csv(resolve_local_file(mapping_path))
        row_column = next((name for name in ("source_row", "rebuilt_row") if name in row_map), None)
        if row_column is None or "legacy_raw_row" not in row_map:
            raise ValueError(f"{dataset}: legacy_row_mapping.csv has an unsupported schema")
        row_map = row_map[[row_column, "legacy_raw_row"]].copy()
        if row_map[row_column].duplicated().any():
            raise ValueError(f"{dataset}: legacy row mapping is not one-to-one")
        legacy_rows = row_map.set_index(row_column)["legacy_raw_row"].reindex(source_rows)
        if legacy_rows.isna().any():
            raise ValueError(f"{dataset}: selected rows are absent from legacy row mapping")
        order = np.argsort(legacy_rows.to_numpy(dtype=np.int64), kind="stable")
        selected = selected.iloc[order].reset_index(drop=True)
        source_rows = source_rows[order]
    elif "source_row" in selected.columns:
        order = np.argsort(selected["source_row"].to_numpy(dtype=np.int64), kind="stable")
        selected = selected.iloc[order].reset_index(drop=True)
        source_rows = source_rows[order]

    subject_column = "subject_zero_based" if "subject_zero_based" in selected else "subject"
    subject_values = selected[subject_column].to_numpy(dtype=np.int64)
    num_subjects = int(config.load_dataset_config(dataset)["num_subjects"])
    subjects = subject_values if subject_column == "subject_zero_based" or int(subject_values.min()) == 0 else subject_values - 1
    if np.any(subjects < 0) or np.any(subjects >= num_subjects):
        raise ValueError(f"{dataset}: source subject IDs are outside [0, {num_subjects})")

    counts: dict[int, int] = {}
    sample_uids = np.empty((len(subjects), 2), dtype=np.int64)
    for row, subject in enumerate(subjects.tolist()):
        local = counts.get(int(subject), 0)
        sample_uids[row] = (int(subject), local)
        counts[int(subject)] = local + 1
    return {
        "manifest_path": manifest_path,
        "manifest_sha256": manifest_sha,
        "manifest": manifest,
        "source_dir": source_dir,
        "source_rows": source_rows,
        "trials": selected,
        "subjects": subjects.astype(np.int64),
        "y": selected["label_id"].to_numpy(dtype=np.int64),
        "trial_uid": selected["trial_uid"].astype(str).to_numpy(),
        "sample_uid": sample_uids,
        "class_mapping": task_map,
    }


def _canonical_window(x: np.ndarray, fs_hz: int) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"expected broadband trials shaped [trials, channels, samples], got {x.shape}")
    if fs_hz == 250:
        x = x[..., :1000]
    elif fs_hz == 512:
        x = scipy_resample(x, int(round(x.shape[-1] * 250 / fs_hz)), axis=-1)[..., :1000]
    else:
        raise ValueError(f"unsupported native sampling rate: {fs_hz}")
    if x.shape[-1] != 1000:
        raise ValueError(f"expected a 4 s/250 Hz window, got {x.shape}")
    return x.astype(np.float32)


def load_dataset_subjects(
    dataset: str, subjects: list[int] | tuple[int, ...]
) -> MITrialSource:
    """Load verified broadband BNCI trials for requested zero-based subjects."""
    dataset = str(dataset)
    if dataset not in {"BNCI2014001", "BNCI2014001-4", "BNCI2014004", "BNCI2015001"}:
        raise ValueError(f"{dataset}: use the AlexMI broadband reader for this task")
    num_subjects = int(config.load_dataset_config(dataset)["num_subjects"])
    requested = sorted({int(subject) for subject in subjects})
    if not requested or any(subject < 0 or subject >= num_subjects for subject in requested):
        raise ValueError(f"{dataset}: requested subjects must be zero-based IDs in [0,{num_subjects})")

    settings = config.load_loso_dataset_config(dataset)
    source_dir = Path(settings["source_directory"])
    source_index = _load_source_index(dataset, settings, source_dir)
    all_subjects = source_index["subjects"]
    selected_indices = np.flatnonzero(np.isin(all_subjects, np.asarray(requested, dtype=np.int64)))
    selected_subjects = set(all_subjects[selected_indices].tolist())
    if selected_subjects != set(requested):
        raise ValueError(f"{dataset}: requested subjects have no trials: {sorted(set(requested) - selected_subjects)}")

    source_x_path = Path(resolve_local_file(source_dir / "X.npy"))
    source_x = np.load(source_x_path, mmap_mode="r", allow_pickle=False)
    fs_hz = int(settings["native_sampling_rate_hz"])
    rows = np.asarray(source_index["source_rows"], dtype=np.int64)[selected_indices]
    windows = [
        _canonical_window(source_x[rows[start : start + 128]], fs_hz)
        for start in range(0, len(rows), 128)
    ]
    x = np.concatenate(windows, axis=0)
    if len(x) != len(selected_indices):
        raise ValueError(f"{dataset}: selected source rows and loaded trials differ")
    return MITrialSource(
        x=x,
        y=source_index["y"][selected_indices],
        subjects=all_subjects[selected_indices],
        trial_uid=source_index["trial_uid"][selected_indices],
        sample_uid=source_index["sample_uid"][selected_indices],
        class_mapping=source_index["class_mapping"],
        source_path=source_dir,
        source_manifest_sha256=source_index["manifest_sha256"],
        source_manifest=source_index["manifest"],
    )


def _alexmi_source_root() -> Path:
    import os

    data_root = os.environ.get("BSC_DATA_ROOT")
    if not data_root:
        raise ValueError("Set BSC_DATA_ROOT to the parent directory containing the AlexMI dataset")
    return Path(data_root).expanduser() / "AlexMI/wide_fre_band"


def load_alexmi_broadband() -> MITrialSource:
    """Read the verified AlexMI broadband source and select feet/right-hand trials."""
    source_root = _alexmi_source_root()
    manifest_path = Path(resolve_local_file(source_root / "manifest.json"))
    manifest = _read_manifest(manifest_path)
    _verify_source_files(
        source_root, manifest, ("X.npy", "labels.npy", "trials.csv"),
        "AlexMI broadband source", require_bytes=False,
    )
    source_x = np.load(resolve_local_file(source_root / "X.npy"), mmap_mode="r", allow_pickle=False)
    labels = np.asarray(
        np.load(resolve_local_file(source_root / "labels.npy"), allow_pickle=False)
    ).astype(str)
    trials = pd.read_csv(resolve_local_file(source_root / "trials.csv"), dtype={"trial_uid": str})
    if source_x.ndim != 3 or tuple(source_x.shape) != (480, 16, 1537):
        raise ValueError(f"AlexMI broadband source has unexpected shape {source_x.shape}")
    if len(labels) != len(source_x) or len(trials) != len(source_x):
        raise ValueError("AlexMI broadband source arrays and trial metadata have different lengths")
    if "source_row" not in trials or not np.array_equal(
        trials["source_row"].to_numpy(), np.arange(len(source_x))
    ):
        raise ValueError("AlexMI broadband trial rows are out of order")
    if not np.array_equal(labels, trials["class_name"].astype(str).to_numpy()):
        raise ValueError("AlexMI broadband labels do not match trial metadata")
    if trials["trial_uid"].astype(str).duplicated().any():
        raise ValueError("AlexMI broadband trial UIDs must be unique")
    channels = manifest.get("channels")
    if channels is not None and [str(name).upper() for name in channels] != list(AlexMI_chn_names):
        raise ValueError("AlexMI broadband channel order differs from the configured montage")
    selected = np.flatnonzero(np.isin(labels, ("feet", "right_hand")))
    selected_trials = trials.iloc[selected].reset_index(drop=True)
    selected_labels = labels[selected]
    if "subject" not in selected_trials or "session" not in selected_trials:
        raise ValueError("AlexMI trials.csv must include subject and session")
    subject_values = selected_trials["subject"].to_numpy(dtype=np.int64)
    subjects = subject_values - 1 if int(subject_values.min()) == 1 else subject_values
    if set(subjects.tolist()) != set(range(8)):
        raise ValueError("AlexMI broadband subject IDs are incomplete")
    if set(selected_trials["session"].astype(str)) != {"0"}:
        raise ValueError("AlexMI broadband session identity is unexpected")
    y = np.where(selected_labels == "feet", 0, 1).astype(np.int64)
    sample_uids = np.empty((len(selected), 2), dtype=np.int64)
    for subject in range(8):
        indices = np.flatnonzero(subjects == subject)
        counts = np.bincount(y[indices], minlength=2)
        if counts.tolist() != [20, 20]:
            raise ValueError(f"AlexMI subject {subject + 1} has unexpected class coverage")
        sample_uids[indices, 0] = subject
        sample_uids[indices, 1] = np.arange(len(indices))
    return MITrialSource(
        x=np.asarray(source_x[selected]),
        y=y,
        subjects=subjects,
        trial_uid=selected_trials["trial_uid"].astype(str).to_numpy(),
        sample_uid=sample_uids,
        class_mapping={"feet": 0, "right_hand": 1},
        source_path=source_root,
        source_manifest_sha256=_sha256_file(manifest_path),
        source_manifest=manifest,
    )
