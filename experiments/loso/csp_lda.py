"""CSP + LDA single-fold reference using the verified v1 LOSO split."""
from __future__ import annotations

import hashlib
import json

import numpy as np
from scipy.signal import butter, filtfilt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from threadpoolctl import threadpool_limits

from experiments.registry import require
from experiments.storage import RESULTS_ROOT


def _sha(path):
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def run(task):
    try:
        import mne
        from mne.decoding import CSP
    except ImportError as error:
        raise RuntimeError(
            "CSP+LDA requires the MNE package in the active Python interpreter"
        ) from error

    dataset = task.d
    subject0 = int(task.plan["subject"]) - 1
    reference = (
        RESULTS_ROOT
        / "bidir"
        / "wcc_p_loso_v1"
        / "runs"
        / dataset
        / f"{subject0}_666"
        / "cbramod"
        / "eegnet"
        / "wcc"
        / "scores.npz"
    )
    require(reference.is_file(), f"missing verified v1 held-out reference: {reference}")
    with np.load(reference, allow_pickle=False) as archive:
        expected_uids = np.asarray(archive["val"], dtype=str)
        expected_labels = np.asarray(archive["y_val"], dtype=np.int64)

    uids = np.asarray(task.trace["test_uids"], dtype=str)
    labels = np.asarray(task.split["y_test"], dtype=np.int64).reshape(-1)
    require(np.array_equal(expected_uids, uids), "held-out UID order differs from v1")
    require(np.array_equal(expected_labels, labels), "held-out labels differ from v1")
    x_train = np.asarray(task.split["x_cal_raw"], dtype=np.float64)
    x_test = np.asarray(task.split["x_test_raw"], dtype=np.float64)
    y_train = np.asarray(task.split["y_cal"], dtype=np.int64).reshape(-1)
    require(
        x_train.ndim == x_test.ndim == 3
        and x_train.shape[1:] == x_test.shape[1:]
        and x_train.shape[-1] == 1000
        and np.isfinite(x_train).all()
        and np.isfinite(x_test).all(),
        "CSP+LDA requires finite 4-second 250-Hz raw EEG",
    )
    b, a = butter(4, [8, 32], btype="bandpass", fs=250)
    filtered_train = filtfilt(b, a, x_train, axis=-1)
    filtered_test = filtfilt(b, a, x_test, axis=-1)
    mne.set_log_level("ERROR")
    with threadpool_limits(limits=1):
        estimator = CSP()
        features_train = estimator.fit_transform(filtered_train, y_train)
        features_test = estimator.transform(filtered_test)
        classifier = LinearDiscriminantAnalysis()
        classifier.fit(features_train, y_train)
        class_probabilities = classifier.predict_proba(features_test)
    probabilities = np.zeros((len(labels), task.classes), dtype=np.float64)
    classes = np.asarray(classifier.classes_, dtype=np.int64)
    require(
        np.array_equal(np.sort(classes), np.arange(task.classes)),
        "CSP+LDA class labels are not zero-based contiguous classes",
    )
    probabilities[:, classes] = class_probabilities
    require(
        probabilities.shape == (len(labels), task.classes)
        and np.isfinite(probabilities).all(),
        "CSP+LDA produced an invalid probability matrix",
    )
    task.trace["csp_lda"] = {
        "training_scope": "source subjects only",
        "filter": "4th-order Butterworth 8-32 Hz, scipy filtfilt",
        "sampling_rate_hz": 250,
        "csp": "mne.decoding.CSP defaults",
        "lda": "sklearn LinearDiscriminantAnalysis defaults",
        "n_components_requested": int(estimator.n_components),
        "n_components_actual": int(features_train.shape[1]),
        "class_order": classes.tolist(),
        "reference_path": str(reference),
        "reference_sha256": _sha(reference),
        "v1_heldout_uid_order_match": True,
        "v1_heldout_labels_match": True,
    }
    return {"lda": probabilities}
