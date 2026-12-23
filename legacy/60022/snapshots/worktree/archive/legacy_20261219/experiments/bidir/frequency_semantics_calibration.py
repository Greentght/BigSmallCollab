#!/usr/bin/env python
"""Leakage-safe calibration-only frequency/representation pilot."""
from __future__ import annotations

import os
for key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from sklearn.linear_model import Ridge, RidgeClassifier
from sklearn.metrics import balanced_accuracy_score, accuracy_score, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from data.channels import BNCI2014001_chn_names
from experiments.bidir import ce_rng_replay as replay
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import wcc_head_controls as controls
from experiments.storage import (
    RESULTS_ROOT, REPORTS_ROOT, require_external_output, require_report_output,
)

DATASET, TEACHER, STUDENT, SEED = "BNCI2014001", "neurogpt", "ifnet", 666
OUT_DIR = require_external_output(RESULTS_ROOT / "bidir" / "frequency_semantics_calibration_v1")
REPORT_DIR = require_report_output(
    REPORTS_ROOT / "frequency_semantics_calibration_v1" / "summary.json"
).parent
BANDS = {"mu_8_13": (8.0, 13.0), "beta_13_30": (13.0, 30.0)}
N_PERMUTATIONS, RIDGE_ALPHA = 50, 1.0


def digest(value):
    payload = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=False) + "\n")
    temp.replace(path)


def extract(adapter, model, x, batch_size, device):
    model.eval()
    features, logits_all = [], []
    with torch.no_grad():
        for xb in x.split(batch_size):
            feat, logits = adapter.forward(model, xb.to(device))
            if feat.ndim > 2:
                feat = feat.flatten(1)
            features.append(feat.detach().float().cpu().numpy())
            logits_all.append(logits.detach().float().cpu().numpy())
    return np.concatenate(features), np.concatenate(logits_all)


def physio_features(x_raw):
    x = np.asarray(x_raw, dtype=np.float64)
    channel_names = [str(n).strip().upper() for n in BNCI2014001_chn_names]
    if "C3" not in channel_names or "C4" not in channel_names:
        raise ValueError(f"C3/C4 missing from {BNCI2014001_chn_names}")
    i3, i4 = channel_names.index("C3"), channel_names.index("C4")
    if x.ndim != 3 or max(i3, i4) >= x.shape[1]:
        raise ValueError(f"Unexpected raw shape {x.shape}")
    feats, names = [], []
    for label, (low, high) in BANDS.items():
        sos = butter(4, (low, high), btype="bandpass", fs=250.0, output="sos")
        filtered = sosfiltfilt(sos, x[:, [i3, i4], :], axis=-1)
        lp = np.log(np.mean(filtered * filtered, axis=-1) + 1e-12)
        feats.extend((lp[:, 0], lp[:, 1], lp[:, 0] - lp[:, 1]))
        names.extend((label + "_C3", label + "_C4", label + "_C3_minus_C4"))
    return np.column_stack(feats).astype(np.float64), names


def probe_ba(x_train, x_val, y_train, y_val):
    clf = make_pipeline(StandardScaler(), RidgeClassifier(alpha=RIDGE_ALPHA))
    clf.fit(x_train, y_train)
    pred = clf.predict(x_val)
    return {
        "ba": float(100 * balanced_accuracy_score(y_val, pred)),
        "accuracy": float(100 * accuracy_score(y_val, pred)),
    }


def native_ba(logits, y):
    pred = np.asarray(logits).argmax(1)
    return {
        "ba": float(100 * balanced_accuracy_score(y, pred)),
        "accuracy": float(100 * accuracy_score(y, pred)),
    }



def decoded_physical_label_metrics(xphys_train, xphys_val, outputs, y_train, y_val):
    # One fixed physical-feature classifier is fitted on the training fold and
    # evaluated on true and decoded validation physical features. Validation
    # labels are used only for the final metrics.
    clf = make_pipeline(StandardScaler(), RidgeClassifier(alpha=RIDGE_ALPHA))
    clf.fit(xphys_train, y_train)
    true_pred = clf.predict(xphys_val)

    def metrics(pred):
        return {
            "ba": float(100 * balanced_accuracy_score(y_val, pred)),
            "accuracy": float(100 * accuracy_score(y_val, pred)),
        }

    result = {
        "true_physical": metrics(true_pred),
        "decoded_from_hidden": {},
        "validation_labels_used_as_classifier_input": False,
        "physical_label_classifier_fit_on_training_fold_only": True,
    }
    for name in (TEACHER, STUDENT):
        for phase in ("init", "ce"):
            h_train = outputs[name][phase + "_train"]
            h_val = outputs[name][phase + "_val"]
            scaler = StandardScaler().fit(h_train)
            ht, hv = scaler.transform(h_train), scaler.transform(h_val)
            decoder = Ridge(alpha=RIDGE_ALPHA).fit(ht, xphys_train)
            decoded_xphys_val = decoder.predict(hv)
            pred = clf.predict(decoded_xphys_val)
            result["decoded_from_hidden"][name + "_" + phase] = metrics(pred)
    return result

def class_center(train, y_train, val, y_val):
    means = {c: train[y_train == c].mean(axis=0) for c in np.unique(y_train)}
    train_c = np.stack([train[i] - means[c] for i, c in enumerate(y_train)])
    val_c = np.stack([val[i] - means[c] for i, c in enumerate(y_val)])
    return train_c, val_c


def mean_corr(y, pred):
    values = []
    for j in range(y.shape[1]):
        if np.std(y[:, j]) > 1e-12 and np.std(pred[:, j]) > 1e-12:
            values.append(float(np.corrcoef(y[:, j], pred[:, j])[0, 1]))
    return float(np.mean(values)) if values else None


def hidden_to_physical(h_train, h_val, x_train, x_val, y_train, y_val, rng_seed):
    # Validation labels are used only to residualize this within-class diagnostic,
    # never to fit any label classifier, feature probe, CE model, or fusion.
    ht, hv = class_center(h_train, y_train, h_val, y_val)
    xt, xv = class_center(x_train, y_train, x_val, y_val)
    scaler = StandardScaler().fit(ht)
    ht, hv = scaler.transform(ht), scaler.transform(hv)
    model = Ridge(alpha=RIDGE_ALPHA).fit(ht, xt)
    pred = model.predict(hv)
    observed = float(r2_score(xv, pred, multioutput="uniform_average"))
    rng = np.random.default_rng(rng_seed)
    null = []
    for _ in range(N_PERMUTATIONS):
        perm = np.arange(len(y_train))
        for c in np.unique(y_train):
            rows = np.flatnonzero(y_train == c)
            perm[rows] = rng.permutation(rows)
        shuffled = Ridge(alpha=RIDGE_ALPHA).fit(ht, xt[perm])
        null.append(float(r2_score(xv, shuffled.predict(hv), multioutput="uniform_average")))
    return {
        "val_class_centered_r2": observed,
        "val_class_centered_mean_feature_corr": mean_corr(xv, pred),
        "within_class_shuffle_r2_mean": float(np.mean(null)),
        "within_class_shuffle_r2_sd": float(np.std(null, ddof=1)),
        "permutation_p_upper": float((1 + np.sum(np.asarray(null) >= observed)) / (1 + len(null))),
        "n_permutations": len(null),
        "validation_labels_used_only_for_this_class_centered_diagnostic": True,
    }


def train_ce(name, ref, protocol, split, recipe, x_train, x_val, orders, epochs, device):
    classes = int(len(np.unique(split["y_cal"])))
    adapter, model, stream, trace = replay.build(
        name, DATASET, split, classes, SEED, device, ref, protocol
    )
    init_hash = trace.get("initial_model_sha256")
    init_train, init_score_train = extract(adapter, model, x_train, recipe["batch_size"], device)
    init_val, init_score_val = extract(adapter, model, x_val, recipe["batch_size"], device)

    optimizer = controls.optimizer(model, recipe)
    y_train = torch.as_tensor(split["y_cal"], dtype=torch.long)
    start = time.monotonic()
    for ep, order in enumerate(orders):
        model.train()
        for rows in order.split(int(recipe["batch_size"])):
            optimizer.zero_grad(set_to_none=True)
            with stream.use(len(rows)):
                _, logits = adapter.forward(model, x_train[rows].to(device))
            loss = torch.nn.functional.cross_entropy(
                logits, y_train[rows].to(device),
                label_smoothing=float(recipe["label_smoothing"]),
            )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(recipe["clip_grad_norm"]), error_if_nonfinite=True
            )
            optimizer.step()
        controls.cross.cosine(optimizer, ep + 1, epochs)

    ce_train, ce_score_train = extract(adapter, model, x_train, recipe["batch_size"], device)
    ce_val, ce_score_val = extract(adapter, model, x_val, recipe["batch_size"], device)
    out = {
        "init_train": init_train, "init_val": init_val,
        "init_score_train": init_score_train, "init_score_val": init_score_val,
        "ce_train": ce_train, "ce_val": ce_val,
        "ce_score_train": ce_score_train, "ce_score_val": ce_score_val,
        "initial_sha256": init_hash,
        "trace": trace,
        "train_seconds": time.monotonic() - start,
    }
    del model, adapter
    return out


def summarize_subject(sub, split, outputs, feature_names, xphys_train, xphys_val):
    y_train = np.asarray(split["y_cal"], dtype=np.int64)
    y_val = np.asarray(split["y_test"], dtype=np.int64)
    result = {
        "subject": int(sub),
        "seed": SEED,
        "n_train": int(len(y_train)),
        "n_val": int(len(y_val)),
        "class_counts_train": {str(int(c)): int(np.sum(y_train == c)) for c in np.unique(y_train)},
        "class_counts_val": {str(int(c)): int(np.sum(y_val == c)) for c in np.unique(y_val)},
        "physical_feature_names": feature_names,
        "physical_to_label": probe_ba(xphys_train, xphys_val, y_train, y_val),
        "decoded_physical_to_label": decoded_physical_label_metrics(
            xphys_train, xphys_val, outputs, y_train, y_val
        ),
        "models": {},
        "feature_fusions_ce": {},
    }
    for name in (TEACHER, STUDENT):
        record = {"feature_probe": {}, "feature_to_physical": {}}
        for phase in ("init", "ce"):
            h_train, h_val = outputs[name][phase + "_train"], outputs[name][phase + "_val"]
            record["feature_probe"][phase] = probe_ba(h_train, h_val, y_train, y_val)
            record["feature_to_physical"][phase] = hidden_to_physical(
                h_train, h_val, xphys_train, xphys_val, y_train, y_val,
                SEED + 1000 * sub + (0 if name == TEACHER else 1) + (0 if phase == "init" else 17),
            )
        record["native_ce_logits"] = native_ba(outputs[name]["ce_score_val"], y_val)
        result["models"][name] = record

    ht, htv = outputs[TEACHER]["ce_train"], outputs[TEACHER]["ce_val"]
    hs, hsv = outputs[STUDENT]["ce_train"], outputs[STUDENT]["ce_val"]
    result["feature_fusions_ce"]["teacher_plus_student"] = probe_ba(
        np.concatenate([ht, hs], axis=1), np.concatenate([htv, hsv], axis=1), y_train, y_val
    )
    result["feature_fusions_ce"]["teacher_plus_physical"] = probe_ba(
        np.concatenate([ht, xphys_train], axis=1), np.concatenate([htv, xphys_val], axis=1), y_train, y_val
    )
    result["feature_fusions_ce"]["student_plus_physical"] = probe_ba(
        np.concatenate([hs, xphys_train], axis=1), np.concatenate([hsv, xphys_val], axis=1), y_train, y_val
    )

    t_train = outputs[TEACHER]["ce_score_train"][:, 1] - outputs[TEACHER]["ce_score_train"][:, 0]
    t_val = outputs[TEACHER]["ce_score_val"][:, 1] - outputs[TEACHER]["ce_score_val"][:, 0]
    s_train = outputs[STUDENT]["ce_score_train"][:, 1] - outputs[STUDENT]["ce_score_train"][:, 0]
    s_val = outputs[STUDENT]["ce_score_val"][:, 1] - outputs[STUDENT]["ce_score_val"][:, 0]
    t_sd, s_sd = max(float(t_train.std()), 1e-12), max(float(s_train.std()), 1e-12)
    fused = 0.5 * ((t_val - float(t_train.mean())) / t_sd + (s_val - float(s_train.mean())) / s_sd)
    result["fixed_score_fusion_ce"] = {
        "rule": "equal mean of teacher and student signed logits, z-scaled by training-fold scores; threshold 0",
        "ba": float(100 * balanced_accuracy_score(y_val, fused >= 0)),
        "accuracy": float(100 * accuracy_score(y_val, fused >= 0)),
    }
    return result


def one_subject(sub, frozen_m, frozen_x, cfg, device):
    job = (DATASET, int(sub), SEED)
    split = controls.inputs(job, frozen_m, frozen_x)
    y_train = np.asarray(split["y_cal"], dtype=np.int64)
    y_val = np.asarray(split["y_test"], dtype=np.int64)
    if len(np.unique(y_train)) != 2:
        raise ValueError("Expected binary MI labels")
    xphys_train, feature_names = physio_features(split["x_cal_raw"])
    xphys_val, _ = physio_features(split["x_test_raw"])

    protocol = frozen_m["protocol"]
    pair = f"{TEACHER}_{STUDENT}"
    ref_key = controls.mi.ref_key(pair, DATASET, int(sub) - 1, SEED)
    anchor = frozen_m["references"][ref_key]["ce"]
    student_entry = cfg["tasks"][DATASET][STUDENT]["native"]
    recipes = {
        TEACHER: student_entry["teacher"],
        STUDENT: student_entry["student"],
    }
    generator = torch.Generator().manual_seed(SEED + int(protocol["shuffle_seed_offset"]))
    orders = [torch.randperm(len(y_train), generator=generator) for _ in range(int(cfg["epochs"]))]

    outputs, traces = {}, {}
    for name in (TEACHER, STUDENT):
        ref = anchor[name]
        adapter, model, _, init_trace = replay.build(
            name, DATASET, split, 2, SEED, device, ref, protocol
        )
        x_train, x_val, preproc = fixed.prepare_input(name, DATASET, split, adapter)
        expected = (ref["identity"].get("initial_hashes") or {}).get(name)
        actual = init_trace.get("initial_model_sha256")
        if expected is not None and actual != expected:
            raise ValueError(f"Initial model hash mismatch: {name}, subject {sub}")
        del model, adapter
        outputs[name] = train_ce(
            name, ref, protocol, split, recipes[name], x_train, x_val, orders, int(cfg["epochs"]), device
        )
        traces[name] = {
            "initial_model_sha256": outputs[name]["initial_sha256"],
            "reference_identity": ref["identity"],
            "reference_parameters": ref["parameters"],
            "preprocessing": preproc,
            "train_seconds": outputs[name]["train_seconds"],
        }

    metrics = summarize_subject(sub, split, outputs, feature_names, xphys_train, xphys_val)
    train_uids, val_uids = split["train"], split["val"]
    artifact = OUT_DIR / f"subject_{int(sub):02d}_seed{SEED}.npz"
    arrays = {
        "y_train": y_train, "y_val": y_val,
        "x_phys_train": xphys_train, "x_phys_val": xphys_val,
        "train_uids": np.asarray(train_uids, dtype="U"),
        "val_uids": np.asarray(val_uids, dtype="U"),
    }
    for name in (TEACHER, STUDENT):
        for key in ("init_train", "init_val", "init_score_train", "init_score_val",
                    "ce_train", "ce_val", "ce_score_train", "ce_score_val"):
            arrays[name + "_" + key] = outputs[name][key]
    np.savez_compressed(artifact, **arrays)
    record = {
        **metrics,
        "dataset": DATASET,
        "model_names": [TEACHER, STUDENT],
        "scope": "calibration_inner_validation_only",
        "inner_split": "wcc_head_controls.inputs: last floor-third of each class held out",
        "outer_test_accessed": False,
        "uid_digest": digest({"train": train_uids, "val": val_uids}),
        "source_manifest_sha256": frozen_m["splits"][f"{DATASET}:{int(sub)-1}:{SEED}"]["source_manifest_sha256"],
        "preprocessing_and_ce_traces": traces,
        "feature_artifact": str(artifact),
        "feature_artifact_sha256": hashlib.sha256(artifact.read_bytes()).hexdigest(),
        "training_epochs": int(cfg["epochs"]),
        "loss": "independent native CE only; no distillation or outer-test selection",
        "physical_reference": {
            "bands_hz": BANDS,
            "channels": ["C3", "C4"],
            "feature_names": feature_names,
            "sample_rate_hz": 250,
            "time_window": "whole 1000-sample calibration epoch; trial-local fixed filter",
        },
    }
    write_json(OUT_DIR / f"subject_{int(sub):02d}_seed{SEED}.json", record)
    return record



def cached_record(sub):
    record_path = OUT_DIR / f"subject_{int(sub):02d}_seed{SEED}.json"
    artifact = OUT_DIR / f"subject_{int(sub):02d}_seed{SEED}.npz"
    old = json.loads(record_path.read_text())
    if not artifact.exists():
        raise FileNotFoundError(f"Cached feature artifact missing: {artifact}")
    raw = artifact.read_bytes()
    if hashlib.sha256(raw).hexdigest() != old.get("feature_artifact_sha256"):
        raise ValueError(f"Cached feature artifact hash mismatch: subject {sub}")
    with np.load(artifact, allow_pickle=False) as z:
        split = {"y_cal": z["y_train"], "y_test": z["y_val"]}
        outputs = {}
        keys = (
            "init_train", "init_val", "init_score_train", "init_score_val",
            "ce_train", "ce_val", "ce_score_train", "ce_score_val",
        )
        for name in (TEACHER, STUDENT):
            outputs[name] = {key: z[name + "_" + key] for key in keys}
        metrics = summarize_subject(
            sub, split, outputs, old["physical_feature_names"],
            z["x_phys_train"], z["x_phys_val"],
        )
    old.update(metrics)
    old["model_names"] = [TEACHER, STUDENT]
    write_json(record_path, old)
    return old

def aggregate(records):
    records = sorted(records, key=lambda r: r["subject"])
    metric_getters = {
        "physical_to_label": lambda r: r["physical_to_label"]["ba"],
        "neurogpt_native_ce": lambda r: r["models"][TEACHER]["native_ce_logits"]["ba"],
        "neurogpt_initial_feature_probe": lambda r: r["models"][TEACHER]["feature_probe"]["init"]["ba"],
        "neurogpt_ce_feature_probe": lambda r: r["models"][TEACHER]["feature_probe"]["ce"]["ba"],
        "ifnet_native_ce": lambda r: r["models"][STUDENT]["native_ce_logits"]["ba"],
        "ifnet_initial_feature_probe": lambda r: r["models"][STUDENT]["feature_probe"]["init"]["ba"],
        "ifnet_ce_feature_probe": lambda r: r["models"][STUDENT]["feature_probe"]["ce"]["ba"],
        "ce_teacher_student_feature_fusion": lambda r: r["feature_fusions_ce"]["teacher_plus_student"]["ba"],
        "ce_teacher_plus_physical": lambda r: r["feature_fusions_ce"]["teacher_plus_physical"]["ba"],
        "ce_student_plus_physical": lambda r: r["feature_fusions_ce"]["student_plus_physical"]["ba"],
        "ce_fixed_score_fusion": lambda r: r["fixed_score_fusion_ce"]["ba"],
    }
    paired_getters = {
        "joint_feature_minus_neurogpt_feature_probe": lambda r: (
            r["feature_fusions_ce"]["teacher_plus_student"]["ba"]
            - r["models"][TEACHER]["feature_probe"]["ce"]["ba"]
        ),
        "joint_feature_minus_ifnet_feature_probe": lambda r: (
            r["feature_fusions_ce"]["teacher_plus_student"]["ba"]
            - r["models"][STUDENT]["feature_probe"]["ce"]["ba"]
        ),
        "teacher_plus_physical_minus_neurogpt_probe": lambda r: (
            r["feature_fusions_ce"]["teacher_plus_physical"]["ba"]
            - r["models"][TEACHER]["feature_probe"]["ce"]["ba"]
        ),
        "student_plus_physical_minus_ifnet_probe": lambda r: (
            r["feature_fusions_ce"]["student_plus_physical"]["ba"]
            - r["models"][STUDENT]["feature_probe"]["ce"]["ba"]
        ),
        "score_fusion_minus_neurogpt_native_ce": lambda r: (
            r["fixed_score_fusion_ce"]["ba"]
            - r["models"][TEACHER]["native_ce_logits"]["ba"]
        ),
        "score_fusion_minus_ifnet_native_ce": lambda r: (
            r["fixed_score_fusion_ce"]["ba"]
            - r["models"][STUDENT]["native_ce_logits"]["ba"]
        ),
    }
    paired = {}
    for key, get in paired_getters.items():
        values = [float(get(r)) for r in records]
        paired[key] = {
            "mean_delta_ba_pp": float(np.mean(values)) if values else None,
            "positive_subjects": int(np.sum(np.asarray(values) > 0)) if values else 0,
            "negative_subjects": int(np.sum(np.asarray(values) < 0)) if values else 0,
            "zero_subjects": int(np.sum(np.asarray(values) == 0)) if values else 0,
            "per_subject_delta_ba_pp": {
                str(r["subject"]): float(get(r)) for r in records
            },
        }
    diagnostic_getters = {}
    for model in (TEACHER, STUDENT):
        for phase in ("init", "ce"):
            diagnostic_getters[f"{model}_{phase}_h_to_physical_r2"] = (
                lambda r, model=model, phase=phase:
                    r["models"][model]["feature_to_physical"][phase]["val_class_centered_r2"]
            )
            diagnostic_getters[f"{model}_{phase}_h_to_physical_shuffle_r2"] = (
                lambda r, model=model, phase=phase:
                    r["models"][model]["feature_to_physical"][phase]["within_class_shuffle_r2_mean"]
            )
            diagnostic_getters[f"{model}_{phase}_h_to_physical_corr"] = (
                lambda r, model=model, phase=phase:
                    r["models"][model]["feature_to_physical"][phase]["val_class_centered_mean_feature_corr"]
            )
    return {
        "dataset": DATASET,
        "pair": [TEACHER, STUDENT],
        "seed": SEED,
        "scope": "calibration_inner_validation_only",
        "subjects_completed": [r["subject"] for r in records],
        "n_subjects": len(records),
        "metric_aggregation": "equal-weight mean of subject held-out BA; one seed and one split, exploratory",
        "subject_mean_ba": {
            key: float(np.mean([get(r) for r in records])) if records else None
            for key, get in metric_getters.items()
        },
        "paired_subject_deltas_ba_pp": paired,
        "subject_mean_decoded_physical_ba": {
            key: float(np.mean([
                r["decoded_physical_to_label"]["true_physical"]["ba"]
                if key == "true_physical"
                else r["decoded_physical_to_label"]["decoded_from_hidden"][key]["ba"]
                for r in records
            ])) if records else None
            for key in (
                "true_physical", "neurogpt_init", "neurogpt_ce",
                "ifnet_init", "ifnet_ce",
            )
        },
        "subject_mean_diagnostics": {
            key: float(np.mean([get(r) for r in records])) if records else None
            for key, get in diagnostic_getters.items()
        },
        "subjects": records,
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--subjects", type=int, nargs="+", default=list(range(1, 10)))
    parser.add_argument("--skip-done", action="store_true")
    args = parser.parse_args()

    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    device = torch.device(f"cuda:{args.gpu}" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    frozen_m, frozen_x, cfg, doc = controls.context()
    if doc.get("scope") != "inner_validation":
        raise ValueError("Expected the existing inner-validation protocol")
    manifest = {
        "dataset": DATASET, "teacher": TEACHER, "student": STUDENT, "seed": SEED,
        "scope": "calibration_inner_validation_only",
        "split_source": "experiments/bidir/wcc_head_controls.py::inputs",
        "preprocessing_source": "experiments/bidir/fixed_fewshot.py::prepare_input",
        "initialization_source": "experiments/bidir/ce_rng_replay.py::build",
        "source_frozen_sha256": doc["source_frozen_sha256"],
        "subjects": list(range(1, 10)),
        "epochs": int(cfg["epochs"]),
        "physical_bands_hz": BANDS,
        "physical_channels": ["C3", "C4"],
        "ridge_alpha": RIDGE_ALPHA,
        "same_class_shuffle_permutations": N_PERMUTATIONS,
        "outer_test_accessed": False,
        "no_full_calibration_model_used_for_validation": True,
        "notes": [
            "Only calibration trials are split; no outer-test data or labels are passed to feature/probe code.",
            "Each model is independently initialized/replayed and trained on the inner training fold with native CE only.",
            "Validation labels are used only for held-out metrics and class-centered H-to-physical diagnostic residualization.",
            "Feature concatenation and fixed score averaging are diagnostic controls, not distillation.",
        ],
    }
    write_json(OUT_DIR / "manifest.json", manifest)
    write_json(REPORT_DIR / "manifest.json", manifest)

    records = []
    for sub in args.subjects:
        path = OUT_DIR / f"subject_{int(sub):02d}_seed{SEED}.json"
        if args.skip_done and path.exists():
            rec = cached_record(sub)
            records.append(rec)
            summary = aggregate(records)
            write_json(OUT_DIR / "summary.json", summary)
            write_json(REPORT_DIR / "summary.json", summary)
            print(f"reused subject={sub} cached model features", flush=True)
            continue
        print(f"start subject={sub} dataset={DATASET} pair={TEACHER}x{STUDENT}", flush=True)
        rec = one_subject(sub, frozen_m, frozen_x, cfg, device)
        records.append(rec)
        summary = aggregate(records)
        write_json(OUT_DIR / "summary.json", summary)
        write_json(REPORT_DIR / "summary.json", summary)
        print(
            f"done subject={sub} physics_BA={rec['physical_to_label']['ba']:.2f} "
            f"teacher_CE_H_BA={rec['models'][TEACHER]['feature_probe']['ce']['ba']:.2f} "
            f"student_CE_H_BA={rec['models'][STUDENT]['feature_probe']['ce']['ba']:.2f}",
            flush=True,
        )

    summary = aggregate(records)
    write_json(OUT_DIR / "summary.json", summary)
    write_json(REPORT_DIR / "summary.json", summary)
    rows = []
    for rec in sorted(records, key=lambda r: r["subject"]):
        rows.append(
            f"| {rec['subject']} | {rec['n_train']}/{rec['n_val']} | "
            f"{rec['physical_to_label']['ba']:.2f} | "
            f"{rec['models'][TEACHER]['native_ce_logits']['ba']:.2f} | "
            f"{rec['models'][TEACHER]['feature_probe']['init']['ba']:.2f} | "
            f"{rec['models'][TEACHER]['feature_probe']['ce']['ba']:.2f} | "
            f"{rec['models'][STUDENT]['native_ce_logits']['ba']:.2f} | "
            f"{rec['models'][STUDENT]['feature_probe']['init']['ba']:.2f} | "
            f"{rec['models'][STUDENT]['feature_probe']['ce']['ba']:.2f} | "
            f"{rec['feature_fusions_ce']['teacher_plus_student']['ba']:.2f} | "
            f"{rec['fixed_score_fusion_ce']['ba']:.2f} |"
        )
    report = "\n".join([
        "# Frequency semantics calibration pilot",
        "",
        "Scope: BNCI2014001, NeuroGPT × IFNet, seed 666. Subjects are one-based 1–9 and map to frozen source indices 0–8. Each subject contributes only calibration trials, split by the existing inner holdout. Outer-test data and labels were not accessed.",
        "",
        "Native preprocessing and CE initialization are replayed from the existing WCC calibration-control pipeline. Each CE model is trained only on the inner training fold. Native CE BA below comes from each trained model's validation logits; feature-probe BA is separately fitted ridge classification on initial or CE-trained features.",
        "",
        "Physical reference: C3/C4 log power in 8–13 Hz and 13–30 Hz, plus C3−C4 lateralization, over the full 1000-sample epoch. Ridge probes are fitted on the training fold. H-to-physical class-centering uses validation labels only for this diagnostic; no validation label enters any classifier fit or fusion.",
        "",
        "Feature concatenation and score averaging are linear diagnostic controls, not distillation. Values are subject-level held-out balanced accuracy (BA, %); one seed and one split, so aggregate means are exploratory. Per-subject paired deltas and within-class shuffled H-to-physical controls are in summary.json.",
        "",
        "| Subject | Train/val n | Physical BA | NeuroGPT native CE BA | NeuroGPT initial H probe BA | NeuroGPT CE H probe BA | IFNet native CE BA | IFNet initial H probe BA | IFNet CE H probe BA | Joint CE H probe BA | Fixed score fusion BA |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
        *rows,
        "",
        "Equal-subject mean BA: " + json.dumps(summary["subject_mean_ba"], ensure_ascii=False, sort_keys=True),
        "",
        "Paired subject deltas in BA percentage points: " + json.dumps(summary["paired_subject_deltas_ba_pp"], ensure_ascii=False, sort_keys=True),
        "",
        "Mean class-centered hidden-to-physical diagnostics: " + json.dumps(summary["subject_mean_diagnostics"], ensure_ascii=False, sort_keys=True),
        "",
        "Each subject record contains UIDs and hashes, model initialization identities, preprocessing and CE traces, native CE logits BA/accuracy, feature-probe BA/accuracy, physical-reference metrics, and H-to-physical R²/correlations plus within-class shuffle nulls. Feature tensors remain in the external NPZ artifacts.",
    ])
    r2_rows = []
    decoded_rows = []
    for rec in sorted(records, key=lambda r: r["subject"]):
        r2_cells = []
        for model in (TEACHER, STUDENT):
            for phase in ("init", "ce"):
                d = rec["models"][model]["feature_to_physical"][phase]
                r2_cells.append(f"{d['val_class_centered_mean_feature_corr']:.3f} / {d['val_class_centered_r2']:.3f}")
        r2_rows.append("| " + str(rec["subject"]) + " | " + " | ".join(r2_cells) + " |")
        decoded = rec["decoded_physical_to_label"]
        decoded_rows.append(
            f"| {rec['subject']} | {decoded['true_physical']['ba']:.2f} | "
            f"{decoded['decoded_from_hidden']['neurogpt_init']['ba']:.2f} | "
            f"{decoded['decoded_from_hidden']['neurogpt_ce']['ba']:.2f} | "
            f"{decoded['decoded_from_hidden']['ifnet_init']['ba']:.2f} | "
            f"{decoded['decoded_from_hidden']['ifnet_ce']['ba']:.2f} |"
        )
    report += "\n\n## Class-centered hidden-to-physical prediction\n\n"
    report += "Each cell is mean feature correlation / held-out R² after subtracting class means computed on the training fold. A validation label selects the corresponding training class mean for residualizing that held-out feature; this is a supervised continuous diagnostic, not classifier BA. The within-class shuffled train-pair nulls are retained per subject in summary.json.\n\n"
    report += "| Subject | NeuroGPT init r / R² | NeuroGPT CE r / R² | IFNet init r / R² | IFNet CE r / R² |\n|---:|---:|---:|---:|---:|\n"
    report += "\n".join(r2_rows)
    report += "\n\n## Decoded physical features with a fixed classifier\n\n"
    report += "A ridge decoder maps each model representation to the six μ/β physical features using training-fold pairs only. One physical-to-label RidgeClassifier is fit on true training-fold physical features and evaluated on true or decoded validation physical features; no validation label enters a classifier or decoder input.\n\n"
    report += "| Subject | True physical BA | NeuroGPT init decoded BA | NeuroGPT CE decoded BA | IFNet init decoded BA | IFNet CE decoded BA |\n|---:|---:|---:|---:|---:|---:|\n"
    report += "\n".join(decoded_rows)
    report += "\n\nEqual-subject mean BA: " + json.dumps(summary["subject_mean_decoded_physical_ba"], ensure_ascii=False, sort_keys=True) + "\n"
    (REPORT_DIR / "report.md").write_text(report + "\n")
    print(f"summary written to {OUT_DIR} and {REPORT_DIR}", flush=True)


if __name__ == "__main__":
    main()

