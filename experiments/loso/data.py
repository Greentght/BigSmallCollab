"""Read the already verified WCC-P v1 LOSO trial split for new main-table runs.

This adapter deliberately does not call mi.data_for(): that function creates a
within-subject 30/70 split. Here each dataset fold trains on all subjects except
the held-out subject and tests on every trial from the held-out subject.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from experiments.storage import DATA_CACHE_ROOT, PROJECT_DATA_ROOT
from experiments.registry import require

CACHE_ROOT = DATA_CACHE_ROOT / "wcc_p_loso_v1"
PREP_SOURCE = PROJECT_DATA_ROOT / "migrations" / "wcc_p_loso_v1" / "prep.py"
SUBJECTS = {
    "BNCI2014001": 9,
    "BNCI2014001-4": 9,
    "BNCI2014004": 9,
    "BNCI2015001": 12,
    "AlexMI": 8,
}
SEEDS = (666, 667, 668)


def file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def uid_sha(values) -> str:
    payload = json.dumps(list(values), ensure_ascii=False).encode()
    return hashlib.sha256(payload).hexdigest()


def load_split(dataset: str, heldout_subject0: int, seed: int):
    """Return the v1 LOSO split, source identity, and cached CSP fold metadata.

    `heldout_subject0` is zero based (the runner plan is 1 based). The train
    side contains all trials from the remaining subjects; the test side
    contains all trials from the held-out subject. All arrays retain v1 order.
    """
    require(dataset in SUBJECTS, f"unsupported LOSO dataset: {dataset}")
    n_subjects = SUBJECTS[dataset]
    require(type(heldout_subject0) is int and 0 <= heldout_subject0 < n_subjects,
            "invalid zero-based held-out subject")
    require(type(seed) is int and seed in SEEDS, "invalid LOSO seed")

    fold_dir = CACHE_ROOT / dataset / f"{heldout_subject0}_{seed}"
    split_path = fold_dir / "split.json"
    input_path = fold_dir / "input.npz"
    raw_path = fold_dir.parent / "raw.npz"
    raw_meta_path = fold_dir.parent / "raw.json"
    for path in (split_path, input_path, raw_path, raw_meta_path, PREP_SOURCE):
        require(path.is_file(), f"missing verified LOSO input: {path}")

    info = json.loads(split_path.read_text(encoding="utf-8"))
    raw_meta = json.loads(raw_meta_path.read_text(encoding="utf-8"))
    require((info.get("ds"), info.get("s"), info.get("z")) ==
            (dataset, heldout_subject0, seed), "LOSO split identity mismatch")
    require(info.get("raw") == file_sha(raw_meta_path), "LOSO raw-manifest fingerprint mismatch")
    require(raw_meta.get("sha") == file_sha(raw_path), "LOSO raw-data fingerprint mismatch")
    require(info.get("builder") == file_sha(PREP_SOURCE), "LOSO split builder changed")
    require(info.get("sha") == file_sha(input_path), "LOSO input-cache fingerprint mismatch")

    with np.load(raw_path, allow_pickle=False) as raw:
        x, y, uids, subjects = (raw[k].copy() for k in ("x", "y", "uid", "subject"))
    with np.load(input_path, allow_pickle=False) as cached:
        train_index, test_index = (cached[k].copy() for k in ("tr", "te"))
        csp_prob, csp_fold = cached["prob"].copy(), cached["fold"].copy()

    require(x.ndim == 3 and x.shape[-1] == 1000, "unexpected 4-second/250-Hz raw shape")
    require(y.ndim == 1 and uids.ndim == 1 and subjects.ndim == 1,
            "malformed LOSO raw arrays")
    require(len(x) == len(y) == len(uids) == len(subjects), "raw trial arrays disagree")
    require(np.isfinite(x).all(), "nonfinite LOSO raw EEG")
    require(len(set(str(v) for v in uids)) == len(uids), "duplicate raw trial UID")
    require(set(subjects.tolist()) == set(range(n_subjects)), "unexpected source subject IDs")

    expected_train = np.flatnonzero(subjects != heldout_subject0)
    expected_test = np.flatnonzero(subjects == heldout_subject0)
    require(np.array_equal(train_index, expected_train), "LOSO train indices do not exclude only held-out subject")
    require(np.array_equal(test_index, expected_test), "LOSO test indices are not all held-out trials")
    require(not np.intersect1d(train_index, test_index).size, "LOSO train/test overlap")
    require(len(train_index) == int(info["n_train"]) and len(test_index) == int(info["n_test"]),
            "LOSO trial-count receipt mismatch")
    require(set(subjects[train_index].tolist()) == set(range(n_subjects)) - {heldout_subject0},
            "LOSO training subject coverage mismatch")
    require(np.all(subjects[test_index] == heldout_subject0), "LOSO test contains another subject")
    train_uids = [str(v) for v in uids[train_index].tolist()]
    test_uids = [str(v) for v in uids[test_index].tolist()]
    require(uid_sha(train_uids) == info["train"] and uid_sha(test_uids) == info["test"],
            "LOSO ordered trial-UID receipt mismatch")
    require(csp_prob.shape == (len(train_index), 4) and np.isfinite(csp_prob).all(),
            "cached LOSO CSP support shape/value mismatch")
    require(np.all((csp_prob >= 0) & (csp_prob <= 1)), "cached CSP support outside [0, 1]")
    require(csp_fold.shape == (len(train_index),) and set(csp_fold.tolist()) == {0, 1, 2},
            "cached LOSO CSP fold receipt mismatch")

    split = {
        "x_cal_raw": x[train_index],
        "x_test_raw": x[test_index],
        "y_cal": y[train_index],
        "y_test": y[test_index],
        "train": train_uids,
        "val": test_uids,
        "train_subject_ids": subjects[train_index].copy(),
        "test_subject_ids": subjects[test_index].copy(),
        "csp_prob": csp_prob,
        "csp_fold": csp_fold,
    }
    source_identity = {
        "dataset": dataset,
        "heldout_subject0": heldout_subject0,
        "seed": seed,
        "source_manifest_sha256": raw_meta.get("source"),
        "raw_sha256": file_sha(raw_path),
        "split_json_sha256": file_sha(split_path),
        "input_cache_sha256": file_sha(input_path),
        "builder_sha256": info["builder"],
        "n_subjects": n_subjects,
        "train_subjects": sorted(set(int(v) for v in subjects[train_index].tolist())),
        "test_subjects": sorted(set(int(v) for v in subjects[test_index].tolist())),
        "n_train": len(train_index),
        "n_test": len(test_index),
        "train_uid_sha256": info["train"],
        "test_uid_sha256": info["test"],
    }
    return split, source_identity
