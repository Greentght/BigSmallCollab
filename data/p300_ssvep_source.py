"""Verified broadband P300/SSVEP sources and EEG-FM-Compass index splits.

No MI reader, cache or training protocol is changed. Native session keys stay
intact; the documented benchmark alias ``0train`` resolves to native session 0
for MOABB releases which name these P300 sessions numerically.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from experiments.storage import (
    BNCI14008_SOURCE_ROOT, BNCI14009_SOURCE_ROOT, NAKANISHI2015_SOURCE_ROOT,
    PROJECT_ROOT,
)

SOURCE_ROOTS = {"BNCI2014008": BNCI14008_SOURCE_ROOT,
                "BNCI2014009": BNCI14009_SOURCE_ROOT,
                "Nakanishi2015": NAKANISHI2015_SOURCE_ROOT}
REQUIRED_FILES = {"X.npy", "y.npy", "labels.npy", "trials.csv", "meta.csv",
                  "verification.json"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def file_record(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": sha256(path)}


def load_dataset_config(dataset: str) -> dict:
    if dataset not in SOURCE_ROOTS:
        raise ValueError(f"Unsupported dataset: {dataset}")
    return yaml.safe_load((PROJECT_ROOT / "configs/datasets" / f"{dataset}.yaml").read_text())


def verify_manifest(root: Path, dataset: str) -> dict:
    root = Path(root).resolve()
    if root.is_relative_to(PROJECT_ROOT):
        raise ValueError("Dataset storage inside the checkout is forbidden")
    manifest = json.loads((root / "manifest.json").read_text())
    if manifest.get("dataset") != dataset or manifest.get("schema_version") != 1:
        raise ValueError("Unexpected manifest identity/schema")
    records = manifest.get("files", {})
    if not REQUIRED_FILES.issubset(records) or not manifest.get("raw_files"):
        raise ValueError("Manifest is missing required file records")
    for name, record in list(records.items()) + [
            (r["path"], r) for r in manifest["raw_files"]]:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f"Missing/escaping manifest file: {name}")
        if path.stat().st_size != record["bytes"] or sha256(path) != record["sha256"]:
            raise ValueError(f"SHA-256/size mismatch: {name}")
    layout = root.parent / "DATA_LAYOUT.md"
    record = manifest.get("data_layout")
    if (not record or not layout.is_file() or layout.resolve().parent != root.parent
            or layout.stat().st_size != record["bytes"] or sha256(layout) != record["sha256"]):
        raise ValueError("DATA_LAYOUT.md SHA-256/size mismatch or missing record")
    return manifest


@dataclass
class BroadbandSource:
    dataset_name: str
    eeg_data: np.ndarray
    labels: np.ndarray
    label_strings: np.ndarray
    metadata: pd.DataFrame
    manifest: dict
    manifest_sha256: str
    selected_session: str | None

    @property
    def subject_ids(self):
        return self.metadata.subject.to_numpy()

    @property
    def channel_names(self):
        return self.manifest["channels"]

    @property
    def sampling_rate(self):
        return self.manifest["native_fs_hz"]


def load_source(dataset: str, *, selected_session: str | None = None,
                root: Path | None = None) -> BroadbandSource:
    """Hash every exported/raw file before loading; retain original row order.

    X is memory mapped for the all-session source. A session selection returns
    only that session's array; metadata.source_row retains its global identity.
    """
    config = load_dataset_config(dataset)
    root = Path(root) if root is not None else SOURCE_ROOTS[dataset]
    manifest = verify_manifest(root, dataset)
    X = np.load(root / "X.npy", mmap_mode="r", allow_pickle=False)
    y = np.load(root / "y.npy", allow_pickle=False)
    strings = np.load(root / "labels.npy", allow_pickle=False)
    # SSVEP frequency labels such as "10.25" must remain strings, exactly as
    # MOABB returned them; pandas otherwise infers floating-point class names.
    csv_types = {"session": str, "native_session": str, "run": str, "class_name": str}
    meta = pd.read_csv(root / "trials.csv", dtype=csv_types)
    other = pd.read_csv(root / "meta.csv", dtype=csv_types)
    if not meta.equals(other):
        raise ValueError("trials.csv and meta.csv disagree")
    if (list(X.shape) != manifest["shape"] or X.dtype.name != manifest["dtype"]
            or X.ndim != 3 or len(X) != len(y) or len(y) != len(meta)
            or y.shape != strings.shape or y.ndim != 1):
        raise ValueError("Array/metadata shape or dtype mismatch")
    if (manifest["channels"] != config["channel_names"]
            or X.shape[1] != config["channels"]
            or manifest["class_map"] != config["class_mapping"]
            or manifest["native_fs_hz"] != config["sample_rate"]):
        raise ValueError("Config/manifest identity mismatch")
    expected = np.array([manifest["class_map"][s] for s in strings])
    if (not np.array_equal(y, expected) or not np.array_equal(y, meta.label_id)
            or not np.array_equal(strings, meta.class_name)
            or meta.trial_uid.duplicated().any()
            or not np.array_equal(meta.source_row, np.arange(len(meta)))
            or meta.subject.nunique() != config["num_subjects"]
            or set(y) != set(range(config["num_classes"]))):
        raise ValueError("Label, subject or trial identity mismatch")
    for block in range(0, len(X), 256):
        if not np.isfinite(X[block:block + 256]).all():
            raise ValueError("Non-finite EEG samples")
    if selected_session is not None:
        native = manifest.get("benchmark_session_aliases", {}).get(selected_session,
                                                                   selected_session)
        mask = meta.session == native
        if not mask.any():
            raise ValueError(f"Unavailable session: {selected_session}")
        X, y, strings = X[mask], y[mask], strings[mask]
        meta = meta[mask].reset_index(drop=True)
    return BroadbandSource(dataset, X, y, strings, meta, manifest,
                           sha256(root / "manifest.json"), selected_session)


def split_dataset_cross(eeg_data, split_method="LOSO", shuffle=False):
    """Exact classification LOSO semantics of utils/dataset_split.py.

    ``shuffle`` is unused by the reference LOSO implementation, too.
    """
    if not split_method.startswith("LOSO"):
        raise ValueError("This reader implements the requested LOSO protocol only")
    ids = eeg_data.subject_ids
    return [{"train_mask": ids != s, "test_mask": ids == s, "test_subject": s}
            for s in sorted(np.unique(ids), key=float)]


def split_dataset_fewshot(eeg_data, train_percentage=None):
    """First max(1, floor(n * fraction)) trials per subject/class; no shuffle."""
    if train_percentage is None:
        train_percentage = load_dataset_config(eeg_data.dataset_name)["fewshot_train_fraction"]
    if not 0 < train_percentage < 1:
        raise ValueError("train_percentage must be strictly between zero and one")
    ids = eeg_data.subject_ids
    splits = []
    for fold, subject in enumerate(np.unique(ids)):
        train, test = np.zeros(len(ids), bool), np.zeros(len(ids), bool)
        indices = np.flatnonzero(ids == subject)
        for label in np.unique(eeg_data.labels[indices]):
            group = indices[eeg_data.labels[indices] == label]
            count = max(1, int(len(group) * train_percentage))
            if count >= len(group):
                raise ValueError("Few-shot class has no held-out trials")
            train[group[:count]], test[group[count:]] = True, True
        splits.append({"train_mask": train, "test_mask": test,
                       "split_method": f"Fewshot-{train_percentage*100:.0f}%",
                       "subject_id": subject, "fold_idx": fold})
    return splits
