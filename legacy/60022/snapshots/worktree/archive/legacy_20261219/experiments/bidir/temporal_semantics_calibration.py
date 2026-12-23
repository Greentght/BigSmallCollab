#!/usr/bin/env python3
"""Calibration-only temporal semantics probes over retained NeuroGPT/IFNet features."""
from __future__ import annotations

import os
for _key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from scipy.stats import t as student_t
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.channels import BNCI2014001_chn_names
from experiments.bidir import wcc_head_controls as controls
from experiments.storage import (
    RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output,
)

REPO = Path(__file__).resolve().parents[2]
DATASET = "BNCI2014001"
SEED = 666
MODELS = ("neurogpt", "ifnet")
PHASES = ("init", "ce")
RIDGE_ALPHA = 1.0
N_PERMUTATIONS = 50
COMMON_PERMUTATION = np.asarray([2, 0, 3, 1], dtype=np.int64)
FREQ_ROOT = require_external_output(
    RESULTS_ROOT / "bidir" / "frequency_semantics_calibration_v1"
)
OUT_DIR = require_external_output(
    RESULTS_ROOT / "bidir" / "temporal_semantics_calibration_v1"
)
REPORT_DIR = require_report_output(
    REPORTS_ROOT / "temporal_semantics_calibration_v1" / "report.md"
).parent
BANDS = (("mu_8_13", 8.0, 13.0), ("beta_13_30", 13.0, 30.0))
N_WINDOWS = 4
SAMPLES_PER_WINDOW = 250


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, obj: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    tmp.replace(path)


def metric_from_pred(y, pred) -> dict:
    return {
        "ba": float(100 * balanced_accuracy_score(y, pred)),
        "accuracy": float(100 * accuracy_score(y, pred)),
    }


def fit_classifier(x_train, x_val, y_train, y_val, alpha: float = RIDGE_ALPHA) -> dict:
    clf = make_pipeline(StandardScaler(), RidgeClassifier(alpha=alpha))
    clf.fit(x_train, y_train)
    return metric_from_pred(y_val, clf.predict(x_val))


def feature_sequence(flat: np.ndarray, model: str) -> np.ndarray:
    """Restore time axis from the exact flatten order in the two model forwards.

    NeuroGPT: [B, chunks=2, tokens=27, width=40] -> four equal temporal groups.
    IFNet: [B, width=64, patches=8] -> four groups by averaging adjacent patches.
    """
    n = len(flat)
    if model == "neurogpt":
        if flat.shape[1] != 2 * 27 * 40:
            raise ValueError(f"Unexpected NeuroGPT pre-head width: {flat.shape}")
        x = flat.reshape(n, 2, 27, 40)
        groups = []
        for chunk in range(2):
            tokens = x[:, chunk]
            # Split each 27-token, 2s chunk into equal 13.5-token halves.
            # The midpoint token is shared at half weight, avoiding padding.
            first = (tokens[:, :13].sum(axis=1) + 0.5 * tokens[:, 13]) / 13.5
            second = (0.5 * tokens[:, 13] + tokens[:, 14:].sum(axis=1)) / 13.5
            groups.extend((first, second))
        seq = np.stack(groups, axis=1)
        if seq.shape != (n, 4, 40):
            raise AssertionError(f"NeuroGPT grouping failed: {seq.shape}")
        return seq.astype(np.float64, copy=False)
    if model == "ifnet":
        if flat.shape[1] != 64 * 8:
            raise ValueError(f"Unexpected IFNet pre-head width: {flat.shape}")
        # IFNet forward flattens [B, 64 channels, 8 ordered 0.5s patches].
        patches = flat.reshape(n, 64, 8).transpose(0, 2, 1)
        seq = patches.reshape(n, 4, 2, 64).mean(axis=2)
        if seq.shape != (n, 4, 64):
            raise AssertionError(f"IFNet grouping failed: {seq.shape}")
        return seq.astype(np.float64, copy=False)
    raise ValueError(model)


def permute_trials(seq: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Independently permute each trial's temporal groups, without using labels."""
    order = np.argsort(rng.random((len(seq), seq.shape[1])), axis=1)
    return np.take_along_axis(seq, order[:, :, None], axis=1)


def physical_window_features(x_raw: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Filter each full trial first; then compute four non-overlapping 1s windows."""
    x = np.asarray(x_raw, dtype=np.float64)
    channels = [str(c).strip().upper() for c in BNCI2014001_chn_names]
    i3, i4 = channels.index("C3"), channels.index("C4")
    if x.ndim != 3 or x.shape[1:] != (len(channels), 1000):
        raise ValueError(f"Unexpected calibration raw shape {x.shape}")
    by_band = []
    names = []
    for name, low, high in BANDS:
        sos = butter(4, (low, high), btype="bandpass", fs=250.0, output="sos")
        filtered = sosfiltfilt(sos, x[:, [i3, i4], :], axis=-1)
        windows = filtered.reshape(len(x), 2, N_WINDOWS, SAMPLES_PER_WINDOW)
        logp = np.log(np.mean(windows * windows, axis=-1) + 1e-12)
        logp = logp.transpose(0, 2, 1)
        by_band.append(np.stack(
            (logp[:, :, 0], logp[:, :, 1], logp[:, :, 0] - logp[:, :, 1]),
            axis=-1,
        ))
        names.extend((name + "_C3", name + "_C4", name + "_C3_minus_C4"))
    windows = np.concatenate(by_band, axis=-1)
    dynamics = windows - windows.mean(axis=1, keepdims=True)
    if not np.allclose(dynamics.mean(axis=1), 0.0, atol=1e-10):
        raise AssertionError("Per-trial window demeaning failed")
    return dynamics.astype(np.float64), names


def physical_full_trial_features(x_raw: np.ndarray) -> np.ndarray:
    """Reproduce the prior cached whole-trial physical reference for integrity checks."""
    x = np.asarray(x_raw, dtype=np.float64)
    channels = [str(c).strip().upper() for c in BNCI2014001_chn_names]
    i3, i4 = channels.index("C3"), channels.index("C4")
    feats = []
    for _, low, high in BANDS:
        sos = butter(4, (low, high), btype="bandpass", fs=250.0, output="sos")
        filtered = sosfiltfilt(sos, x[:, [i3, i4], :], axis=-1)
        lp = np.log(np.mean(filtered * filtered, axis=-1) + 1e-12)
        feats.extend((lp[:, 0], lp[:, 1], lp[:, 0] - lp[:, 1]))
    return np.column_stack(feats)


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    yt = y_true.reshape(len(y_true), -1)
    yp = y_pred.reshape(len(y_pred), -1)
    rs = []
    for j in range(yt.shape[1]):
        if np.std(yt[:, j]) > 1e-12 and np.std(yp[:, j]) > 1e-12:
            rs.append(float(np.corrcoef(yt[:, j], yp[:, j])[0, 1]))
    return {
        "mean_feature_r": float(np.mean(rs)) if rs else None,
        "r2_uniform_average": float(r2_score(yt, yp, multioutput="uniform_average")),
    }


def fit_dynamic_decoder(h_train, h_val, d_train, d_val) -> tuple[np.ndarray, dict]:
    hx = StandardScaler().fit(h_train)
    dy = StandardScaler().fit(d_train.reshape(len(d_train), -1))
    reg = Ridge(alpha=RIDGE_ALPHA)
    reg.fit(hx.transform(h_train), dy.transform(d_train.reshape(len(d_train), -1)))
    pred = dy.inverse_transform(reg.predict(hx.transform(h_val))).reshape(d_val.shape)
    return pred, regression_metrics(d_val, pred)


def run_dynamic_regression(h_train, h_val, d_train, d_val, seed: int) -> tuple[np.ndarray, dict]:
    pred, observed = fit_dynamic_decoder(h_train, h_val, d_train, d_val)
    rng = np.random.default_rng(seed)
    null_r, null_r2 = [], []
    for _ in range(N_PERMUTATIONS):
        shuffled = permute_trials(d_train, rng)
        _, m = fit_dynamic_decoder(h_train, h_val, shuffled, d_val)
        null_r.append(m["mean_feature_r"])
        null_r2.append(m["r2_uniform_average"])
    observed["independent_train_trial_window_shuffle_null"] = {
        "permutations": N_PERMUTATIONS,
        "mean_r": float(np.mean(null_r)),
        "sd_r": float(np.std(null_r, ddof=1)),
        "mean_r2": float(np.mean(null_r2)),
        "sd_r2": float(np.std(null_r2, ddof=1)),
    }
    return pred, observed


def sequence_probe_summary(seq_train, seq_val, y_train, y_val, seed: int) -> dict:
    ordered = fit_classifier(
        seq_train.reshape(len(seq_train), -1),
        seq_val.reshape(len(seq_val), -1), y_train, y_val,
    )
    fixed_train = seq_train[:, COMMON_PERMUTATION, :]
    fixed_val = seq_val[:, COMMON_PERMUTATION, :]
    fixed = fit_classifier(
        fixed_train.reshape(len(fixed_train), -1),
        fixed_val.reshape(len(fixed_val), -1), y_train, y_val,
    )
    mean = fit_classifier(seq_train.mean(axis=1), seq_val.mean(axis=1), y_train, y_val)

    rng = np.random.default_rng(seed)
    shuffle_ba, shuffle_acc = [], []
    for _ in range(N_PERMUTATIONS):
        tr = permute_trials(seq_train, rng)
        va = permute_trials(seq_val, rng)
        m = fit_classifier(
            tr.reshape(len(tr), -1), va.reshape(len(va), -1), y_train, y_val,
        )
        shuffle_ba.append(m["ba"])
        shuffle_acc.append(m["accuracy"])
    return {
        "n_temporal_groups": int(seq_train.shape[1]),
        "features_per_group": int(seq_train.shape[2]),
        "ordered": ordered,
        "fixed_common_permutation": fixed,
        "fixed_common_permutation_order": COMMON_PERMUTATION.tolist(),
        "fixed_permutation_minus_ordered_ba_pp": float(fixed["ba"] - ordered["ba"]),
        "time_mean": mean,
        "independent_per_trial_shuffle": {
            "permutations": N_PERMUTATIONS,
            "mean_ba": float(np.mean(shuffle_ba)),
            "sd_ba": float(np.std(shuffle_ba, ddof=1)),
            "mean_accuracy": float(np.mean(shuffle_acc)),
            "sd_accuracy": float(np.std(shuffle_acc, ddof=1)),
        },
        "ordered_minus_shuffle_mean_ba_pp": float(ordered["ba"] - np.mean(shuffle_ba)),
        "ordered_minus_time_mean_ba_pp": float(ordered["ba"] - mean["ba"]),
        "same_features_and_alpha_for_order_and_shuffled": True,
        "shuffle_uses_validation_labels_as_input": False,
    }


def mean_ci(values) -> dict:
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    n = len(x)
    if not n:
        return {"n": 0, "mean": None, "sd": None, "ci95": [None, None]}
    m = float(np.mean(x))
    sd = float(np.std(x, ddof=1)) if n > 1 else None
    if n > 1:
        half = float(student_t.ppf(0.975, n - 1) * sd / np.sqrt(n))
        ci = [m - half, m + half]
    else:
        ci = [None, None]
    return {"n": n, "mean": m, "sd": sd, "ci95": ci}


def paired_summary(values: dict[int, float]) -> dict:
    ordered = sorted(values.items())
    raw = np.asarray([v for _, v in ordered], dtype=np.float64)
    result = mean_ci(raw)
    result.update({
        "positive_subjects": int(np.sum(raw > 1e-9)),
        "negative_subjects": int(np.sum(raw < -1e-9)),
        "zero_subjects": int(np.sum(np.abs(raw) <= 1e-9)),
        "per_subject": {str(k): float(v) for k, v in ordered},
    })
    return result


def run_subject(sub: int, frozen_m: dict) -> dict:
    cache_json = FREQ_ROOT / f"subject_{sub:02d}_seed{SEED}.json"
    cache_npz = FREQ_ROOT / f"subject_{sub:02d}_seed{SEED}.npz"
    rec = json.loads(cache_json.read_text())
    npz_hash = sha256_bytes(cache_npz.read_bytes())
    if npz_hash != rec["feature_artifact_sha256"]:
        raise ValueError(f"Feature cache SHA mismatch for subject {sub}")
    if rec["outer_test_accessed"] or rec["scope"] != "calibration_inner_validation_only":
        raise ValueError(f"Unexpected cache scope for subject {sub}")
    z = np.load(cache_npz, allow_pickle=False)
    split = controls.inputs((DATASET, sub, SEED), frozen_m, None)
    if list(z["train_uids"]) != split["train"] or list(z["val_uids"]) != split["val"]:
        raise ValueError(f"UID order mismatch for subject {sub}")
    if not np.array_equal(z["y_train"], split["y_cal"]) or not np.array_equal(z["y_val"], split["y_test"]):
        raise ValueError(f"Label alignment mismatch for subject {sub}")
    if split["source"] != rec["source_manifest_sha256"]:
        raise ValueError(f"Calibration source hash mismatch for subject {sub}")

    raw_tr, raw_va = split["x_cal_raw"], split["x_test_raw"]
    d_tr, feature_names = physical_window_features(raw_tr)
    d_va, feature_names_val = physical_window_features(raw_va)
    if feature_names != feature_names_val:
        raise AssertionError("Physical feature names differ")
    cached_static_tr, cached_static_va = z["x_phys_train"], z["x_phys_val"]
    if not np.allclose(physical_full_trial_features(raw_tr), cached_static_tr, rtol=1e-7, atol=1e-8):
        raise ValueError(f"Recomputed full-trial features mismatch cache for subject {sub} train")
    if not np.allclose(physical_full_trial_features(raw_va), cached_static_va, rtol=1e-7, atol=1e-8):
        raise ValueError(f"Recomputed full-trial features mismatch cache for subject {sub} val")

    y_tr, y_va = z["y_train"], z["y_val"]
    static = fit_classifier(cached_static_tr, cached_static_va, y_tr, y_va)
    true_dynamic_clf = make_pipeline(StandardScaler(), RidgeClassifier(alpha=RIDGE_ALPHA))
    true_dynamic_clf.fit(d_tr.reshape(len(d_tr), -1), y_tr)
    true_dynamic = metric_from_pred(
        y_va, true_dynamic_clf.predict(d_va.reshape(len(d_va), -1))
    )

    temporal, dynamic_decode = {}, {}
    seqs = {}
    for model_id, model in enumerate(MODELS):
        temporal[model], dynamic_decode[model] = {}, {}
        seqs[model] = {}
        for phase_id, phase in enumerate(PHASES):
            h_tr = z[f"{model}_{phase}_train"]
            h_va = z[f"{model}_{phase}_val"]
            seq_tr = feature_sequence(h_tr, model)
            seq_va = feature_sequence(h_va, model)
            seqs[model][phase] = (seq_tr, seq_va)
            temporal[model][phase] = sequence_probe_summary(
                seq_tr, seq_va, y_tr, y_va,
                SEED + sub * 1000 + model_id * 100 + phase_id * 17,
            )
            pred_dynamic, rmetrics = run_dynamic_regression(
                h_tr, h_va, d_tr, d_va,
                SEED + 900000 + sub * 1000 + model_id * 100 + phase_id * 17,
            )
            decoded_metric = metric_from_pred(
                y_va, true_dynamic_clf.predict(pred_dynamic.reshape(len(pred_dynamic), -1))
            )
            dynamic_decode[model][phase] = {
                **rmetrics,
                "decoded_dynamic_classifier": decoded_metric,
                "validation_labels_used_as_decoder_or_classifier_input": False,
            }

    uid_digest = hashlib.sha256(
        json.dumps({"train": split["train"], "val": split["val"]},
                   sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()
    artifact = OUT_DIR / f"subject_{sub:02d}_seed{SEED}.npz"
    arrays = {
        "y_train": y_tr,
        "y_val": y_va,
        "train_uids": np.asarray(split["train"], dtype="U"),
        "val_uids": np.asarray(split["val"], dtype="U"),
        "dynamic_physical_train": d_tr,
        "dynamic_physical_val": d_va,
    }
    for model in MODELS:
        for phase in PHASES:
            tr, va = seqs[model][phase]
            arrays[f"{model}_{phase}_sequence_train"] = tr.astype(np.float32)
            arrays[f"{model}_{phase}_sequence_val"] = va.astype(np.float32)
    np.savez_compressed(artifact, **arrays)

    return {
        "subject": sub,
        "seed": SEED,
        "dataset": DATASET,
        "scope": "calibration_inner_validation_only",
        "outer_test_accessed": False,
        "n_train": int(len(y_tr)),
        "n_val": int(len(y_va)),
        "class_counts_train": {str(int(c)): int(np.sum(y_tr == c)) for c in np.unique(y_tr)},
        "class_counts_val": {str(int(c)): int(np.sum(y_va == c)) for c in np.unique(y_va)},
        "uid_digest": uid_digest,
        "frequency_cache_npz_sha256": npz_hash,
        "source_manifest_sha256": split["source"],
        "feature_artifact": str(artifact),
        "feature_artifact_sha256": sha256_bytes(artifact.read_bytes()),
        "static_whole_trial_physical_classifier": static,
        "true_dynamic_physical_classifier": true_dynamic,
        "temporal_feature_order_probes": temporal,
        "hidden_to_dynamic_physical": dynamic_decode,
        "dynamic_feature_definition": {
            "bands_hz": {name: [low, high] for name, low, high in BANDS},
            "channels": ["C3", "C4"],
            "window_edges_seconds": [0, 1, 2, 3, 4],
            "sample_rate_hz": 250,
            "filter": "Butterworth order 4 SOS bandpass, applied to whole trial before windowing; scipy sosfiltfilt",
            "per_window_feature_order": feature_names,
            "per_trial_window_demeaned": True,
            "global_per_trial_log_power_removed": True,
            "n_dynamic_dimensions": int(d_tr.shape[1] * d_tr.shape[2]),
        },
        "sequence_feature_definition": {
            "neurogpt_original_shape": [2, 27, 40],
            "neurogpt_groups": "two 2s chunks; each chunk's 27 ordered tokens split into equal 13.5-token halves by sharing the midpoint token at half weight; average to four 1s-like groups of 40",
            "ifnet_original_shape": [64, 8],
            "ifnet_groups": "reshape channel-major [64, 8] to eight ordered 0.5s patches, then average adjacent pairs into four 1s groups of 64",
            "fixed_common_permutation": COMMON_PERMUTATION.tolist(),
            "independent_shuffle_repetitions": N_PERMUTATIONS,
            "cached_feature_order": "reuse exact init/CE pre-head feature vectors from previous NPZ; no new model forward or training",
        },
    }


def summarize(records: list[dict]) -> dict:
    summary = {
        "dataset": DATASET,
        "seed": SEED,
        "scope": "calibration_inner_validation_only",
        "subjects_completed": [r["subject"] for r in records],
        "n_subjects": len(records),
        "outer_test_accessed": False,
        "aggregation": "equal-weight subject mean; 95% two-sided paired t interval across 9 subjects, df=8",
        "alpha": RIDGE_ALPHA,
        "permutation_repetitions": N_PERMUTATIONS,
        "mean_ba": {},
        "mean_dynamic_r_and_r2": {},
        "paired_contrasts_ba_pp": {},
        "fixed_shuffle_equivalence": {},
    }
    for model in MODELS:
        for phase in PHASES:
            key = f"{model}_{phase}"
            for cond, field in (
                ("ordered", "ordered"),
                ("independent_shuffle", "independent_per_trial_shuffle"),
                ("time_mean", "time_mean"),
                ("fixed_common_shuffle", "fixed_common_permutation"),
            ):
                vals = []
                for r in records:
                    v = r["temporal_feature_order_probes"][model][phase][field]
                    vals.append(v["ba"] if cond != "independent_shuffle" else v["mean_ba"])
                summary["mean_ba"][key + "_" + cond] = mean_ci(vals)
            summary["mean_dynamic_r_and_r2"][key] = {
                metric: mean_ci([
                    r["hidden_to_dynamic_physical"][model][phase][metric]
                    for r in records
                ])
                for metric in ("mean_feature_r", "r2_uniform_average")
            }
            summary["mean_dynamic_r_and_r2"][key]["window_shuffle_null"] = {
                metric: mean_ci([
                    r["hidden_to_dynamic_physical"][model][phase][
                        "independent_train_trial_window_shuffle_null"
                    ]["mean_" + metric]
                    for r in records
                ])
                for metric in ("r", "r2")
            }
            summary["mean_ba"][key + "_decoded_dynamic_classifier"] = mean_ci([
                r["hidden_to_dynamic_physical"][model][phase]["decoded_dynamic_classifier"]["ba"]
                for r in records
            ])
    summary["mean_ba"]["static_whole_trial_physical"] = mean_ci([
        r["static_whole_trial_physical_classifier"]["ba"] for r in records
    ])
    summary["mean_ba"]["true_dynamic_physical"] = mean_ci([
        r["true_dynamic_physical_classifier"]["ba"] for r in records
    ])

    for model in MODELS:
        for phase in PHASES:
            for contrast, get in (
                ("ordered_minus_independent_shuffle", lambda r, m=model, p=phase:
                    r["temporal_feature_order_probes"][m][p]["ordered"]["ba"]
                    - r["temporal_feature_order_probes"][m][p]["independent_per_trial_shuffle"]["mean_ba"]),
                ("ordered_minus_time_mean", lambda r, m=model, p=phase:
                    r["temporal_feature_order_probes"][m][p]["ordered"]["ba"]
                    - r["temporal_feature_order_probes"][m][p]["time_mean"]["ba"]),
            ):
                summary["paired_contrasts_ba_pp"][f"{model}_{phase}_{contrast}"] = paired_summary(
                    {r["subject"]: float(get(r)) for r in records}
                )
    for phase in PHASES:
        summary["paired_contrasts_ba_pp"][f"neurogpt_minus_ifnet_ordered_{phase}"] = paired_summary({
            r["subject"]:
                r["temporal_feature_order_probes"]["neurogpt"][phase]["ordered"]["ba"]
                - r["temporal_feature_order_probes"]["ifnet"][phase]["ordered"]["ba"]
            for r in records
        })
        summary["paired_contrasts_ba_pp"][f"neurogpt_minus_ifnet_order_advantage_{phase}"] = paired_summary({
            r["subject"]:
                r["temporal_feature_order_probes"]["neurogpt"][phase]["ordered_minus_shuffle_mean_ba_pp"]
                - r["temporal_feature_order_probes"]["ifnet"][phase]["ordered_minus_shuffle_mean_ba_pp"]
            for r in records
        })
        summary["paired_contrasts_ba_pp"][f"neurogpt_minus_ifnet_dynamic_decoded_ba_{phase}"] = paired_summary({
            r["subject"]:
                r["hidden_to_dynamic_physical"]["neurogpt"][phase]["decoded_dynamic_classifier"]["ba"]
                - r["hidden_to_dynamic_physical"]["ifnet"][phase]["decoded_dynamic_classifier"]["ba"]
            for r in records
        })
    for model in MODELS:
        summary["paired_contrasts_ba_pp"][f"{model}_ce_minus_init_ordered"] = paired_summary({
            r["subject"]:
                r["temporal_feature_order_probes"][model]["ce"]["ordered"]["ba"]
                - r["temporal_feature_order_probes"][model]["init"]["ordered"]["ba"]
            for r in records
        })
        summary["paired_contrasts_ba_pp"][f"{model}_ce_minus_init_dynamic_decoded"] = paired_summary({
            r["subject"]:
                r["hidden_to_dynamic_physical"][model]["ce"]["decoded_dynamic_classifier"]["ba"]
                - r["hidden_to_dynamic_physical"][model]["init"]["decoded_dynamic_classifier"]["ba"]
            for r in records
        })
    for model in MODELS:
        for phase in PHASES:
            summary["paired_contrasts_ba_pp"][f"{model}_{phase}_decoded_dynamic_minus_true_dynamic"] = paired_summary({
                r["subject"]:
                    r["hidden_to_dynamic_physical"][model][phase]["decoded_dynamic_classifier"]["ba"]
                    - r["true_dynamic_physical_classifier"]["ba"]
                for r in records
            })
    fixed_deltas = [
        abs(r["temporal_feature_order_probes"][m][p]["fixed_permutation_minus_ordered_ba_pp"])
        for r in records for m in MODELS for p in PHASES
    ]
    summary["fixed_shuffle_equivalence"] = {
        "n_checks": len(fixed_deltas),
        "max_abs_ba_delta_pp": float(np.max(fixed_deltas)) if fixed_deltas else None,
        "all_abs_delta_below_1e-8": bool(np.all(np.asarray(fixed_deltas) < 1e-8)),
    }
    summary["subjects"] = records
    return summary


def report_text(records: list[dict], summary: dict) -> str:
    lines = [
        "# Temporal semantics calibration pilot",
        "",
        "Scope: BNCI2014001, NeuroGPT × IFNet, seed 666; nine subjects, calibration trials only. The inner validation split reuses the exact ordered trial UIDs and labels in the saved frequency-semantics NPZs. The frozen MI source manifest and source hash were checked per subject; outer-test data and labels were never accessed.",
        "",
        "The prior NPZ stores exact initial and CE-trained classification pre-head vectors. Their time axes are recoverable from model forward definitions: NeuroGPT returns chunk features flattened in chunk/token/width order (2×27×40); IFNet returns 64 channels × 8 ordered 0.5s temporal patches. For the primary matched-position probe, both are mapped to four 1s-like groups: NeuroGPT's 27 tokens in each 2s chunk are split into equal 13.5-token halves by sharing the midpoint token at half weight; IFNet averages adjacent 0.5s patches. Per-group widths remain architecture-specific (40 vs 64), so cross-model absolute BA is descriptive; paired within-model order advantages are the primary comparison.",
        "",
        "For each frozen feature, a StandardScaler + RidgeClassifier (alpha=1) is fit on the inner training fold. Ordered and independently shuffled conditions have identical feature dimensions and regularization. The shuffle independently permutes four temporal groups for every train and validation trial, with 50 independent draws and refitting each time. The positive control applies one common fixed permutation to all train and validation trials; its BA should equal ordered BA. The time-mean control averages the four groups before fitting the same probe and has fewer dimensions.",
        "",
        "Separately, physical dynamic features are C3/C4 log power and C3−C4 lateralization in μ 8–13 Hz and β 13–30 Hz, after order-4 Butterworth SOS sosfiltfilt on each full 4s trial, then four non-overlapping 1s windows. For each trial, the four-window mean is subtracted separately from each of the six descriptors, removing global per-trial frequency/channel power. A training-only Ridge decoder maps the full cached hidden vector to these 24 dynamic values. Its validation r/R² is compared with 50 train-only per-trial window-order-shuffle null fits. One training-fold physical-feature RidgeClassifier is then applied to true and hidden-decoded validation dynamics; validation labels are used only for final metrics.",
        "",
        "This is an exploratory one-seed, one-inner-split probe, not a new model-training result. It measures linear readout of the saved pre-head features. IFNet's feature stem mixes its broad filter-bank branches before power pooling, so μ/β-specific conclusions come from the physical target definition, not explicit IFNet μ/β channels.",
        "",
        "## Per-subject temporal order classification BA (%)",
        "",
        "Each cell is ordered / independently shuffled mean / time-mean / common fixed shuffle. Independent shuffle means average 50 blind train-and-validation per-trial permutations.",
        "",
        "| Subject | NeuroGPT init | NeuroGPT CE | IFNet init | IFNet CE |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        sub = r["subject"]
        cells = []
        for m in MODELS:
            for p in PHASES:
                d = r["temporal_feature_order_probes"][m][p]
                cells.append(
                    f"{d['ordered']['ba']:.2f} / {d['independent_per_trial_shuffle']['mean_ba']:.2f} / "
                    f"{d['time_mean']['ba']:.2f} / {d['fixed_common_permutation']['ba']:.2f}"
                )
        lines.append(f"| {sub} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    lines += [
        "",
        "## Paired contrasts (BA percentage points)",
        "",
        "Each interval is a two-sided paired t 95% interval across subjects (n=9, df=8); positive/negative counts are subject-wise directions.",
        "",
        "| Contrast | Mean Δ | 95% CI | + / − / 0 subjects |",
        "|---|---:|---:|---:|",
    ]
    for key, d in summary["paired_contrasts_ba_pp"].items():
        if isinstance(d, dict) and "mean" in d:
            lo, hi = d["ci95"]
            lines.append(
                f"| {key} | {d['mean']:.2f} | [{lo:.2f}, {hi:.2f}] | "
                f"{d['positive_subjects']} / {d['negative_subjects']} / {d['zero_subjects']} |"
            )
    lines += [
        "",
        "## Dynamic physical feature decoding",
        "",
        "Per-subject hidden→dynamic correlation / R², within-trial window-shuffled train null mean R², and decoded-dynamics BA using the same true-dynamics classifier:",
        "",
        "| Subject | NeuroGPT init r/R²/null R²/BA | NeuroGPT CE r/R²/null R²/BA | IFNet init r/R²/null R²/BA | IFNet CE r/R²/null R²/BA |",
        "|---:|---:|---:|---:|---:|",
    ]
    for r in records:
        cells = []
        for m in MODELS:
            for p in PHASES:
                d = r["hidden_to_dynamic_physical"][m][p]
                n = d["independent_train_trial_window_shuffle_null"]
                ba = d["decoded_dynamic_classifier"]["ba"]
                cells.append(
                    f"{d['mean_feature_r']:.3f}/{d['r2_uniform_average']:.3f}/"
                    f"{n['mean_r2']:.3f}/{ba:.2f}"
                )
        lines.append(f"| {r['subject']} | {cells[0]} | {cells[1]} | {cells[2]} | {cells[3]} |")
    lines += [
        "",
        "## Equal-subject summaries",
        "",
        "Mean BA and 95% t interval: " + json.dumps(summary["mean_ba"], ensure_ascii=False, sort_keys=True),
        "",
        "Mean dynamic r/R² and train-window-shuffle null, each with subject-level 95% t interval: "
        + json.dumps(summary["mean_dynamic_r_and_r2"], ensure_ascii=False, sort_keys=True),
        "",
        "Common fixed-permutation positive-control check: "
        + json.dumps(summary["fixed_shuffle_equivalence"], ensure_ascii=False, sort_keys=True),
        "",
        "UID/source hashes, class counts, per-subject metrics, and small dynamic-feature NPZs are retained in the new result directory. The source freeze was read directly and controls.inputs was used for each subject; the broader controls.context() was not used because its current file-hash list references an archived source file that is absent.",
    ]
    return "\n".join(lines) + "\n"


def main() -> None:
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frozen_path = controls.mi.ROOT / "frozen.json"
    frozen_m = json.loads(frozen_path.read_text())
    records = []
    start = time.monotonic()
    for sub in range(1, 10):
        print(f"start cached temporal probes subject={sub}", flush=True)
        record = run_subject(sub, frozen_m)
        records.append(record)
        write_json(REPORT_DIR / f"subject_{sub:02d}_seed{SEED}.json", record)
        print(
            f"done subject={sub} order BA NeuroGPT init/CE="
            f"{record['temporal_feature_order_probes']['neurogpt']['init']['ordered']['ba']:.2f}/"
            f"{record['temporal_feature_order_probes']['neurogpt']['ce']['ordered']['ba']:.2f}, "
            f"IFNet init/CE="
            f"{record['temporal_feature_order_probes']['ifnet']['init']['ordered']['ba']:.2f}/"
            f"{record['temporal_feature_order_probes']['ifnet']['ce']['ordered']['ba']:.2f}",
            flush=True,
        )
    summary = summarize(records)
    summary["elapsed_seconds"] = time.monotonic() - start
    write_json(REPORT_DIR / "summary.json", summary)
    write_json(OUT_DIR / "summary.json", summary)
    manifest = {
        "dataset": DATASET,
        "seed": SEED,
        "subjects": list(range(1, 10)),
        "scope": "calibration_inner_validation_only",
        "outer_test_accessed": False,
        "frequency_cache_root": str(FREQ_ROOT),
        "source_frozen_path": str(frozen_path),
        "source_frozen_sha256": sha256_bytes(frozen_path.read_bytes()),
        "feature_code_sha256": {
            rel: sha256_bytes((REPO / rel).read_bytes())
            for rel in (
                "models/neurogpt/neurogpt.py",
                "models/ifnet/ifnet.py",
                "experiments/bidir/wcc_head_controls.py",
            )
        },
        "alpha": RIDGE_ALPHA,
        "permutations": N_PERMUTATIONS,
        "uid_verified": True,
        "raw_calibration_source_verified_per_subject": True,
        "notes": [
            "No model training or forward pass; reuse retained initial/CE features.",
            "No outer-test data or labels accessed.",
            "Exact previous cache NPZ hashes and per-trial UIDs/labels verified.",
            "Feature temporal axes reconstructed only from current model forward flatten order.",
        ],
    }
    write_json(REPORT_DIR / "manifest.json", manifest)
    write_json(OUT_DIR / "manifest.json", manifest)
    (REPORT_DIR / "report.md").write_text(report_text(records, summary), encoding="utf-8")
    print(f"summary written to {REPORT_DIR} and {OUT_DIR}", flush=True)


if __name__ == "__main__":
    main()
