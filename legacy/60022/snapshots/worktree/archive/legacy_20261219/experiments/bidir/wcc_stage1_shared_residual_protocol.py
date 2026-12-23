"""Strict calibration-only protocol for the Shared+Residual WCC Stage 1.

Only the source-calibration rows are materialized as EEG. For MI, the frozen
30/70 calibration assignment is reconstructed from labels/UIDs before reading
the selected rows. The inner 75/25 split is the only evaluation split used by
the runner.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil

for _key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import StratifiedShuffleSplit

import config
from data import split as split_utils
from data.loso_source import _canonical_window, _load_source_index
from data.p300_ssvep_source import SOURCE_ROOTS, load_dataset_config, verify_manifest
from experiments.storage import (
    PROJECT_ROOT, REPORTS_ROOT, RESULTS_ROOT, require_external_output, require_report_output,
)


ARTIFACT_ROOT = require_external_output(
    RESULTS_ROOT / "bidir/wcc_stage1_shared_residual_v1"
)
REPORT_ROOT = require_report_output(
    REPORTS_ROOT / "wcc_stage1_shared_residual_v1/summary.json"
).parent
SEEDS = (666, 667, 668)
SUBJECTS = {
    "BNCI2014001": 9,
    "BNCI2014004": 9,
    "BNCI2014008": 8,
    "Nakanishi2015": 10,
}
DATASET_CLASSES = {"BNCI2014001": 2, "BNCI2014004": 2, "BNCI2014008": 2, "Nakanishi2015": 12}
MI_TEACHERS = ("cbramod", "mirepnet", "neurogpt")
P300_TEACHERS = ("cbramod", "neurogpt", "labram")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
TEACHERS_BY_DATASET = {
    "BNCI2014001": MI_TEACHERS,
    "BNCI2014004": MI_TEACHERS,
    "BNCI2014008": P300_TEACHERS,
    "Nakanishi2015": P300_TEACHERS,
}
REV1_STRICT_TIE_SHA256 = "cb2ed375ecd3d677991f80f83d9967e7e7eff5f98ef8d7c8ed424e397079515f"
REV1_STRICT_TIE_DIR = ARTIFACT_ROOT / "revisions/rev1_strict_tie"
VALIDATION_ONLY_CODE_PATHS = {
    "experiments/bidir/wcc_stage1_shared_residual_protocol.py",
    "experiments/bidir/run_wcc_stage1_shared_residual.py",
    "experiments/bidir/queue_wcc_stage1_shared_residual.py",
    "experiments/bidir/report_wcc_stage1_shared_residual.py",
}

# These explicit entries make the controlled training identity independent of
# the historical WCC recipes. Native optimizer/batch choices match their
# dataset/model protocol; only the declared readout and loss terms vary.
RECIPE = {
    "epochs": 100,
    "seeds": list(SEEDS),
    "inner_train_fraction": 0.75,
    "inner_validation_fraction": 0.25,
    "inner_split": "StratifiedShuffleSplit(seed*1000+zero_based_subject)",
    "target_steps": 4,
    "kd_weight": 0.5,
    "temperature": 4.0,
    "warmup_epochs": 5,
    "ramp_epochs": 5,
    "use_entropy_gate": True,
    "alpha": 0.5,
    "probe_lr": 3e-4,
    "probe_weight_decay": 0.1,
    "probe_gradient_clip": 1.0,
    "student_gradient_clip": 1.0,
    "optimizer_eps": 1e-8,
    "optimizer_betas": [0.9, 0.999],
    "cosine_schedule": "epoch_cosine",
    "num_workers": 0,
    "cpu_threads": 1,
    "allow_tf32": False,
    "teacher_probe_residual_lambdas": {"r0": 0.0, "r1e2": 1e-2, "r1e1": 1e-1},
    "head_lr_multipliers": [1.0, 5.0, 10.0, 20.0],
    "shared_w_orig_ref_multiplier": {"ifnet": 0.4, "eegnet": 20.0, "adfcnn": 20.0},
    "shared_w_disjoint_multipliers": [5.0, 20.0],
    "factorized_control_multiplier": 5.0,
    "student_model_seed_offsets": {"ifnet": 1009, "eegnet": 2017, "adfcnn": 3019},
    "p300_token_slicing": "4tok_zeropad",
    "p300_inverse_frequency_weights_fit_on": "inner_train_only",
    "mi_source": "wcc_final_all45_v1 broadband source and calibration identity",
    "mi_preprocessing": "wcc_final_preprocessing; MIRepNet EA fitted on inner_train only",
    "p300_source": "p300_ssvep_wcc_perwin_27cell_v1 verified broadband source and calibration split",
    "outer_test_access": "forbidden",
}


def digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False).encode()
    ).hexdigest()


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def classify_folding_disagreements(margins, diff, output_diff):
    """Classify changed argmaxes as tie flips or non-tie folding failures."""
    margins = np.asarray(margins, dtype=np.float64).reshape(-1)
    if not np.isfinite(margins).all() or not np.isfinite([diff, output_diff]).all():
        raise ValueError("Folding differences and margins must be finite")
    tolerance = 2.0 * max(float(diff), float(output_diff))
    non_tie = (margins > tolerance) | (margins > 2e-4)
    tie_flip = (
        (margins <= tolerance)
        & (float(diff) < 1e-4)
        & (float(output_diff) < 1e-4)
    )
    tie_margins = margins[tie_flip]
    return {
        "non_tie_differing_predictions": int(np.count_nonzero(non_tie)),
        "tie_flipped_predictions": int(np.count_nonzero(tie_flip)),
        "max_tie_flip_margin": float(tie_margins.max()) if tie_margins.size else None,
    }


def make_folding_record(
    folded_z, avg_z, *, max_abs_native_output_diff, extra_parameters,
    extra_inference_flops, hooks, same_native_module_types,
    same_native_parameter_shapes,
):
    folded_z = np.asarray(folded_z)
    avg_z = np.asarray(avg_z)
    if (folded_z.ndim != 2 or avg_z.shape != folded_z.shape
            or folded_z.shape[1] < 2 or not np.isfinite(folded_z).all()
            or not np.isfinite(avg_z).all()):
        raise ValueError("Folded and averaged logits must be finite matching [N, K>=2] arrays")
    diff = float(np.max(np.abs(folded_z - avg_z)))
    output_diff = float(max_abs_native_output_diff)
    differing = folded_z.argmax(axis=-1) != avg_z.argmax(axis=-1)
    if np.any(differing):
        ordered = np.partition(avg_z[differing], -2, axis=1)
        margins = ordered[:, -1] - ordered[:, -2]
    else:
        margins = np.empty(0, dtype=np.float64)
    return {
        "max_abs_logit_diff": diff,
        "max_abs_native_output_diff": output_diff,
        "differing_predictions": int(np.count_nonzero(differing)),
        **classify_folding_disagreements(margins, diff, output_diff),
        "extra_parameters": int(extra_parameters),
        "extra_inference_flops": extra_inference_flops,
        "hooks": int(hooks),
        "same_native_module_types": bool(same_native_module_types),
        "same_native_parameter_shapes": bool(same_native_parameter_shapes),
    }


def folding_gate_errors(folding, allow_legacy_zero_disagreements=True):
    """Return validation errors for a folding record, including legacy rev1 records."""
    errors = []
    required = {
        "max_abs_logit_diff", "max_abs_native_output_diff", "differing_predictions",
        "extra_parameters", "extra_inference_flops", "hooks",
        "same_native_module_types", "same_native_parameter_shapes",
    }
    if not isinstance(folding, dict) or not required.issubset(folding):
        return ["missing folding fields"]
    for name in ("max_abs_logit_diff", "max_abs_native_output_diff"):
        try:
            value = float(folding[name])
        except (TypeError, ValueError):
            errors.append(f"{name} is not numeric")
            continue
        if not np.isfinite(value) or value >= 1e-4:
            errors.append(f"{name} must be finite and < 1e-4")
    if folding.get("non_tie_differing_predictions", 0) != 0:
        errors.append("non-tie argmax differences are present")
    for name in ("extra_parameters", "extra_inference_flops", "hooks"):
        if folding.get(name) != 0:
            errors.append(f"{name} must be zero")
    for name in ("same_native_module_types", "same_native_parameter_shapes"):
        if folding.get(name) is not True:
            errors.append(f"{name} must be true")
    differing = folding.get("differing_predictions")
    if not isinstance(differing, int) or differing < 0:
        errors.append("differing_predictions must be a nonnegative integer")
        differing = None
    new_fields = {
        "non_tie_differing_predictions", "tie_flipped_predictions", "max_tie_flip_margin",
    }
    if not new_fields.issubset(folding):
        if not (allow_legacy_zero_disagreements and differing == 0):
            errors.append("tie accounting fields are missing")
        return errors
    non_tie = folding["non_tie_differing_predictions"]
    tie_flip = folding["tie_flipped_predictions"]
    if not isinstance(non_tie, int) or non_tie < 0:
        errors.append("non_tie_differing_predictions must be a nonnegative integer")
    if not isinstance(tie_flip, int) or tie_flip < 0:
        errors.append("tie_flipped_predictions must be a nonnegative integer")
    if (isinstance(non_tie, int) and isinstance(tie_flip, int)
            and differing is not None and non_tie + tie_flip != differing):
        errors.append("argmax difference counts do not match differing_predictions")
    max_margin = folding["max_tie_flip_margin"]
    if tie_flip == 0:
        if max_margin is not None:
            errors.append("max_tie_flip_margin must be null when no ties flipped")
    else:
        try:
            margin = float(max_margin)
        except (TypeError, ValueError):
            margin = float("nan")
        if not np.isfinite(margin) or margin < 0:
            errors.append("max_tie_flip_margin must be finite and nonnegative")
    return errors


def validate_group_summary(summary):
    for key, result in summary.get("student_results", {}).items():
        folding = result.get("folding")
        if folding is None:
            continue
        errors = folding_gate_errors(folding)
        if errors:
            raise ValueError(f"Invalid folding record for {key}: {errors}")
    return True


def _expected_manifest(frozen_sha256):
    return {
        "frozen_sha256": frozen_sha256, "groups": groups(),
        "group_count": len(groups()), "seed_count": len(SEEDS),
        "outer_test_access": False, "result_scope": "inner_validation_only",
    }


def _validation_only_successor(prior, current):
    prior_identity = {key: value for key, value in prior.items() if key != "code_sha256"}
    current_identity = {key: value for key, value in current.items() if key != "code_sha256"}
    if digest(prior_identity) != digest(current_identity):
        return False
    prior_code, current_code = prior.get("code_sha256"), current.get("code_sha256")
    if not isinstance(prior_code, dict) or not isinstance(current_code, dict):
        return False
    if set(prior_code) != set(current_code):
        return False
    changed = {name for name in prior_code if prior_code[name] != current_code[name]}
    return bool(changed) and changed.issubset(VALIDATION_ONLY_CODE_PATHS)


def _revision_proof(
    frozen_path, manifest_path, current, previous_frozen_sha256,
    previous_manifest_frozen_sha256,
):
    prior = read_json(frozen_path)
    changed = sorted(
        name for name in prior["code_sha256"]
        if prior["code_sha256"][name] != current["code_sha256"][name]
    )
    identity = {key: value for key, value in prior.items() if key != "code_sha256"}
    non_validation_code = {
        name: value for name, value in prior["code_sha256"].items()
        if name not in VALIDATION_ONLY_CODE_PATHS
    }
    return {
        "revision": "rev1_strict_tie",
        "frozen_sha256": digest(prior),
        "manifest_frozen_sha256": read_json(manifest_path).get("frozen_sha256"),
        "frozen_file_sha256": sha256(frozen_path),
        "manifest_file_sha256": sha256(manifest_path),
        "current_frozen_sha256": digest(current),
        "previous_frozen_sha256": previous_frozen_sha256,
        "previous_manifest_frozen_sha256": previous_manifest_frozen_sha256,
        "non_validation_identity_sha256": digest(identity),
        "non_validation_code_sha256": digest(non_validation_code),
        "validation_only_code_paths_changed": changed,
    }


def _archive_rev1(prior, prior_manifest, current, previous_manifest_hash):
    if digest(prior) != REV1_STRICT_TIE_SHA256:
        raise ValueError("Existing Stage 1 identity is not the registered rev1_strict_tie revision")
    if prior_manifest != _expected_manifest(REV1_STRICT_TIE_SHA256):
        raise ValueError("Existing rev1 manifest does not match the frozen Stage 1 matrix")
    if not _validation_only_successor(prior, current):
        raise ValueError("Stage 1 changes are not a validation-only successor of rev1_strict_tie")

    REV1_STRICT_TIE_DIR.mkdir(parents=True, exist_ok=True)
    source_frozen = ARTIFACT_ROOT / "frozen.json"
    source_manifest = ARTIFACT_ROOT / "manifest.json"
    for source, name in ((source_frozen, "frozen.json"), (source_manifest, "manifest.json")):
        archived = REV1_STRICT_TIE_DIR / name
        if archived.exists():
            if archived.read_bytes() != source.read_bytes():
                raise ValueError(f"Existing rev1 archive differs byte-for-byte: {archived}")
        else:
            shutil.copy2(source, archived)
    proof_path = REV1_STRICT_TIE_DIR / "revision.json"
    proof = _revision_proof(
        REV1_STRICT_TIE_DIR / "frozen.json", REV1_STRICT_TIE_DIR / "manifest.json",
        current, REV1_STRICT_TIE_SHA256, previous_manifest_hash,
    )
    if proof_path.exists() and read_json(proof_path) != proof:
        raise ValueError("Existing rev1 archive proof does not match the archived files")
    if not proof_path.exists():
        write_json(proof_path, proof)
    _load_verified_rev1(current, required=True)


def _load_verified_rev1(current, required=False):
    paths = (REV1_STRICT_TIE_DIR / "frozen.json", REV1_STRICT_TIE_DIR / "manifest.json")
    if not all(path.is_file() for path in paths):
        if required:
            raise ValueError("The registered rev1_strict_tie archive is incomplete")
        return None
    prior_path, manifest_path = paths
    prior, prior_manifest = read_json(prior_path), read_json(manifest_path)
    if digest(prior) != REV1_STRICT_TIE_SHA256:
        raise ValueError("The archived rev1 frozen identity failed its pinned SHA-256 check")
    if prior_manifest != _expected_manifest(REV1_STRICT_TIE_SHA256):
        raise ValueError("The archived rev1 manifest failed Stage 1 matrix validation")
    proof_path = REV1_STRICT_TIE_DIR / "revision.json"
    proof = read_json(proof_path) if proof_path.is_file() else None
    previous_hash = proof.get("previous_frozen_sha256") if isinstance(proof, dict) else None
    previous_manifest_hash = proof.get("previous_manifest_frozen_sha256") if isinstance(proof, dict) else None
    if isinstance(proof, dict) and (previous_hash is None or previous_manifest_hash is None):
        # Upgrade proof records created before both predecessor hashes were recorded.
        previous_hash = previous_hash or REV1_STRICT_TIE_SHA256
        previous_manifest_hash = previous_manifest_hash or previous_hash
        upgraded = _revision_proof(
            prior_path, manifest_path, current, previous_hash, previous_manifest_hash,
        )
        legacy = dict(upgraded)
        if "previous_frozen_sha256" not in proof:
            legacy.pop("previous_frozen_sha256")
        if "previous_manifest_frozen_sha256" not in proof:
            legacy.pop("previous_manifest_frozen_sha256")
        if proof == legacy:
            proof = upgraded
            write_json(proof_path, proof)
    if (not isinstance(previous_hash, str) or len(previous_hash) != 64
            or not isinstance(previous_manifest_hash, str) or len(previous_manifest_hash) != 64
            or proof != _revision_proof(
                prior_path, manifest_path, current, previous_hash, previous_manifest_hash,
            )):
        raise ValueError("The archived rev1 revision proof is missing or invalid")
    if not _validation_only_successor(prior, current):
        raise ValueError("Current Stage 1 identity is not a validation-only successor of rev1")
    return prior, prior_manifest


def accepted_frozen_hashes(current):
    """Hashes allowed for verified group records under the current identity."""
    accepted = {digest(current)}
    prior = _load_verified_rev1(current)
    if prior is not None:
        accepted.add(REV1_STRICT_TIE_SHA256)
    return accepted


def groups():
    return [
        {"dataset": dataset, "subject": subject, "seed": seed}
        for dataset, count in SUBJECTS.items()
        for subject in range(count)
        for seed in SEEDS
    ]


def group_folder(spec):
    if spec not in groups():
        raise ValueError(f"Outside frozen Stage 1 matrix: {spec}")
    return require_external_output(
        ARTIFACT_ROOT / "runs" / spec["dataset"] / f"s{spec['subject']:02d}_seed{spec['seed']}"
    )


def inner_split(calibration):
    """Split only already-selected calibration arrays into training and validation."""
    x = np.asarray(calibration["x_cal"], dtype=np.float32)
    y = np.asarray(calibration["y_cal"], dtype=np.int64)
    uids = np.asarray(calibration["uids_cal"], dtype=str)
    if x.ndim != 3 or len(x) != len(y) or len(y) != len(uids):
        raise ValueError("Calibration arrays, labels, and UIDs disagree")
    split = StratifiedShuffleSplit(
        n_splits=1, test_size=RECIPE["inner_validation_fraction"],
        random_state=int(calibration["seed"] * 1000 + calibration["subject"]),
    )
    train, val = next(split.split(np.zeros(len(y)), y))
    return {
        "x_train_raw": x[train], "y_train": y[train], "uids_train": uids[train],
        "x_val_raw": x[val], "y_val": y[val], "uids_val": uids[val],
        "source_manifest_sha256": calibration["source_manifest_sha256"],
        "source_split_sha256": calibration["source_split_sha256"],
        "dataset": calibration["dataset"], "subject": calibration["subject"],
        "seed": calibration["seed"],
    }


def _load_mi_calibration(spec):
    dataset, subject, seed = spec["dataset"], spec["subject"], spec["seed"]
    loso_cfg = config.load_loso_dataset_config(dataset)
    source_index = _load_source_index(dataset, loso_cfg, Path(loso_cfg["source_directory"]))
    subject_rows = np.flatnonzero(np.asarray(source_index["subjects"]) == subject)
    if not len(subject_rows):
        raise ValueError(f"No source trials for {dataset} subject index {subject}")
    y_subject = np.asarray(source_index["y"], dtype=np.int64)[subject_rows]
    selected_local, _remaining_local = split_utils.split_indices_with_val_ratio(
        np.arange(len(subject_rows)), y_subject, 0.7, int(seed)
    )
    selected = subject_rows[np.asarray(selected_local, dtype=np.int64)]
    source_rows = np.asarray(source_index["source_rows"], dtype=np.int64)[selected]
    source_x = np.load(Path(source_index["source_dir"]) / "X.npy", mmap_mode="r", allow_pickle=False)
    raw = np.asarray(source_x[source_rows], dtype=np.float32)
    fs = int(loso_cfg["native_sampling_rate_hz"])
    raw = _canonical_window(raw, fs)
    labels = np.asarray(source_index["y"], dtype=np.int64)[selected]
    uids = np.asarray(source_index["trial_uid"], dtype=str)[selected]
    return {
        "dataset": dataset, "subject": subject, "seed": seed,
        "x_cal": raw, "y_cal": labels, "uids_cal": uids,
        "source_manifest_sha256": source_index["manifest_sha256"],
        "source_split_sha256": digest({"uids": uids.tolist(), "labels": labels.tolist()}),
        "source_type": "verified_wide_loso_source",
        "source_manifest": source_index["manifest"],
    }


def _load_p300_calibration(spec, verify_source=False, expected_manifest_sha256=None):
    dataset, subject, seed = spec["dataset"], spec["subject"], spec["seed"]
    root = SOURCE_ROOTS[dataset]
    if verify_source:
        manifest = verify_manifest(root, dataset)
    else:
        manifest = json.loads((root / "manifest.json").read_text())
        actual_manifest_sha256 = sha256(root / "manifest.json")
        if expected_manifest_sha256 and actual_manifest_sha256 != expected_manifest_sha256:
            raise ValueError("P300/SSVEP source manifest differs from frozen identity")
    cfg = load_dataset_config(dataset)
    meta = pd.read_csv(root / "trials.csv", dtype={
        "session": str, "native_session": str, "run": str, "class_name": str,
    })
    selected_session = cfg.get("selected_session", cfg.get("loso", {}).get("selected_session"))
    native_session = manifest.get("benchmark_session_aliases", {}).get(selected_session, selected_session)
    if native_session is not None:
        meta = meta.loc[meta.session.astype(str) == str(native_session)].copy()
    subjects = sorted(pd.unique(meta.subject).tolist(), key=lambda value: int(value))
    if subject >= len(subjects):
        raise ValueError(f"No P300/SSVEP source subject index {subject}")
    actual_subject = subjects[subject]
    subject_rows = meta.loc[meta.subject == actual_subject]
    label_map = manifest["class_map"]
    labels_all = np.asarray([label_map[str(value)] for value in subject_rows.class_name], dtype=np.int64)
    ordered_indices = subject_rows.index.to_numpy(dtype=np.int64)
    fraction = float(cfg["fewshot_fraction"] if "fewshot_fraction" in cfg else cfg["fewshot_train_fraction"])
    selected = []
    for label in sorted(np.unique(labels_all).tolist()):
        rows = ordered_indices[labels_all == label]
        count = max(1, int(len(rows) * fraction))
        if count >= len(rows):
            raise ValueError("Calibration fraction leaves no source remainder")
        selected.extend(rows[:count].tolist())
    selected = np.asarray(sorted(selected), dtype=np.int64)
    calibration_meta = meta.loc[selected]
    source_rows = calibration_meta.source_row.to_numpy(dtype=np.int64)
    source_x = np.load(root / "X.npy", mmap_mode="r", allow_pickle=False)
    raw = np.asarray(source_x[source_rows], dtype=np.float32)
    labels = np.asarray([label_map[str(value)] for value in calibration_meta.class_name], dtype=np.int64)
    uids = calibration_meta.trial_uid.astype(str).to_numpy()
    return {
        "dataset": dataset, "subject": subject, "seed": seed,
        "x_cal": raw, "y_cal": labels, "uids_cal": uids,
        "source_manifest_sha256": sha256(root / "manifest.json"),
        "source_split_sha256": digest({"uids": uids.tolist(), "labels": labels.tolist()}),
        "source_type": "verified_p300_ssvep_broadband_source",
        "source_manifest": manifest,
    }


def load_calibration_group(spec, verify_source=False, expected_manifest_sha256=None):
    if spec not in groups():
        raise ValueError(f"Outside Stage 1 matrix: {spec}")
    if spec["dataset"] in ("BNCI2014001", "BNCI2014004"):
        data = _load_mi_calibration(spec)
    else:
        data = _load_p300_calibration(spec, verify_source, expected_manifest_sha256)
    if expected_manifest_sha256 and data["source_manifest_sha256"] != expected_manifest_sha256:
        raise ValueError("Source manifest differs from frozen identity")
    if set(np.unique(data["y_cal"]).tolist()) != set(range(DATASET_CLASSES[spec["dataset"]])):
        raise ValueError(f"Calibration does not contain all task classes: {spec}")
    data["calibration_uid_sha256"] = digest(data["uids_cal"].tolist())
    data["n_calibration"] = int(len(data["y_cal"]))
    return data


def class_weights(y_train, dataset):
    if dataset != "BNCI2014008":
        return None
    counts = np.bincount(np.asarray(y_train, dtype=np.int64), minlength=2)
    if np.any(counts == 0):
        raise ValueError("P300 inner_train must contain both classes")
    return (len(y_train) / (2.0 * counts)).astype(np.float32)


def source_inventory(verify_p300=True):
    inventory = {}
    for dataset in SUBJECTS:
        if dataset in ("BNCI2014001", "BNCI2014004"):
            loso_cfg = config.load_loso_dataset_config(dataset)
            path = Path(loso_cfg["source_directory"])
            manifest = json.loads((path / "manifest.json").read_text())
            inventory[dataset] = {
                "root": str(path), "manifest_sha256": sha256(path / "manifest.json"),
                "source_manifest": manifest,
            }
        else:
            root = SOURCE_ROOTS[dataset]
            manifest = (verify_manifest(root, dataset) if verify_p300
                        else json.loads((root / "manifest.json").read_text()))
            inventory[dataset] = {
                "root": str(root), "manifest_sha256": sha256(root / "manifest.json"),
                "source_manifest": manifest,
            }
    return inventory


def code_records():
    names = [
        "collab/wcc_shared_residual.py",
        "collab/wcc_per_window_head.py",
        "collab/unified_pack4_probe.py",
        "collab/wcc_class_weighted_kd.py",
        "experiments/bidir/wcc_stage1_shared_residual_protocol.py",
        "experiments/bidir/run_wcc_stage1_shared_residual.py",
        "experiments/bidir/queue_wcc_stage1_shared_residual.py",
        "experiments/bidir/report_wcc_stage1_shared_residual.py",
        "experiments/bidir/wcc_final_preprocessing.py",
        "configs/methods/wcc_final_all45.yaml",
        "experiments/bidir/fixed_fewshot.py",
        "experiments/bidir/p300_ssvep_wcc_perwin_protocol.py",
        "experiments/bidir/run_p300_ssvep_wcc_perwin.py",
        "data/loso_source.py", "data/p300_ssvep_source.py", "data/split.py",
        "data/preproc.py", "data/channels.py", "experiments/distill/run_fewshot_structure_kd.py",
        "config.py",
        "experiments/storage.py", "configs/protocols/fewshot_fixed.yaml",
        "configs/methods/p300_ssvep_wcc_perwin_27cell.yaml",
    ]
    for model in ("cbramod", "mirepnet", "neurogpt", "labram", *STUDENTS):
        names.extend(str(path.relative_to(PROJECT_ROOT)) for path in
                     sorted((PROJECT_ROOT / "models" / model).rglob("*.py")))
    return {name: sha256(PROJECT_ROOT / name) for name in sorted(set(names))}


def native_recipes():
    """Resolve the matched native CE optimizer, batch, and update recipes."""
    result = {}
    name_map = {"CBraMod": "cbramod", "MIRepNet": "mirepnet", "NeuroGPT": "neurogpt",
                "LaBraM": "labram", "IFNet": "ifnet", "EEGNet": "eegnet", "ADFCNN": "adfcnn"}
    final_cfg = yaml.safe_load((PROJECT_ROOT / "configs/methods/wcc_final_all45.yaml").read_text())
    for dataset in ("BNCI2014001", "BNCI2014004"):
        by_model = {}
        for pair_entry in final_cfg[dataset].values():
            wcc = pair_entry["wcc_final_folded"]
            if int(wcc["epochs"]) != 100:
                raise ValueError("WCC-Final native reference must use 100 epochs")
            for role in ("teacher", "student"):
                native = wcc[role]
                name = name_map[native["model_name"]]
                recipe = {
                    "optimizer": native["optimizer_type"], "lr": float(native["lr"]),
                    "weight_decay": float(native["weight_decay"]), "batch_size": int(native["batch_size"]),
                    "optimizer_eps": float(native["optimizer_eps"]),
                    "optimizer_betas": [float(value) for value in native["optimizer_betas"]],
                    "clip_grad_norm": float(native["clip_grad_norm"]),
                    "label_smoothing": float(native["label_smoothing"]),
                    "source_config": "configs/methods/wcc_final_all45.yaml",
                }
                previous = by_model.setdefault(name, recipe)
                if previous != recipe:
                    raise ValueError(f"Matched WCC-Final CE recipe differs across pairs: {dataset}/{name}")
        result[dataset] = by_model
    p300_cfg = __import__("experiments.bidir.p300_ssvep_wcc_perwin_protocol", fromlist=["settings"]).settings()
    for dataset in ("BNCI2014008", "Nakanishi2015"):
        methods = p300_cfg["methods"]
        result[dataset] = {}
        for role, arm in (("teacher", "teacher_ce"), ("student", "student_ce")):
            for name, native in methods[arm]["models"].items():
                result[dataset][name] = {
                    "optimizer": native["optimizer"], "lr": float(native["lr"]),
                    "weight_decay": float(native["weight_decay"]), "batch_size": int(native["batch_size"]),
                    "optimizer_eps": float(p300_cfg["optimizer_eps"]),
                    "optimizer_betas": [float(value) for value in p300_cfg["optimizer_betas"]],
                    "clip_grad_norm": float(p300_cfg["clip_grad_norm"]),
                    "label_smoothing": float(p300_cfg["label_smoothing"]),
                    "source_config": "configs/methods/p300_ssvep_wcc_perwin_27cell.yaml",
                }
    return result


def pretrained_weights():
    result = {}
    for name in sorted(set(teacher for values in TEACHERS_BY_DATASET.values() for teacher in values)):
        path = Path(config.weight_path(name))
        result[name] = {"path": str(path), "sha256": sha256(path), "bytes": path.stat().st_size}
    return result


def prepare():
    ARTIFACT_ROOT.mkdir(parents=True, exist_ok=True)
    REPORT_ROOT.mkdir(parents=True, exist_ok=True)
    sources = source_inventory(verify_p300=True)
    split_rows = {}
    for spec in groups():
        calibration = load_calibration_group(
            spec, verify_source=False,
            expected_manifest_sha256=sources[spec["dataset"]]["manifest_sha256"],
        )
        inner = inner_split(calibration)
        split_rows[f"{spec['dataset']}:{spec['subject']}:{spec['seed']}"] = {
            "source_manifest_sha256": calibration["source_manifest_sha256"],
            "source_split_sha256": calibration["source_split_sha256"],
            "calibration_uid_sha256": calibration["calibration_uid_sha256"],
            "inner_train_uid_sha256": digest(inner["uids_train"].tolist()),
            "inner_val_uid_sha256": digest(inner["uids_val"].tolist()),
            "n_calibration": len(calibration["y_cal"]),
            "n_inner_train": len(inner["y_train"]),
            "n_inner_val": len(inner["y_val"]),
            "class_weights": None if class_weights(inner["y_train"], spec["dataset"]) is None
                else class_weights(inner["y_train"], spec["dataset"]).tolist(),
        }
    frozen = {
        "schema": 1, "experiment": "wcc_stage1_shared_residual_v1",
        "recipe": RECIPE, "subjects": SUBJECTS, "dataset_classes": DATASET_CLASSES,
        "teachers_by_dataset": {key: list(value) for key, value in TEACHERS_BY_DATASET.items()},
        "students": list(STUDENTS), "sources": sources, "splits": split_rows,
        "code_sha256": code_records(), "pretrained_weights": pretrained_weights(),
        "native_recipes": native_recipes(),
        "environment": {
            "python": os.sys.version.split()[0], "torch": torch.__version__,
            "cuda": torch.version.cuda, "CPU_threads": 1, "interop_threads": 1,
            "dataloader_workers": 0, "allow_tf32": False,
        },
        "zero_outer_test_access": True,
    }
    target = ARTIFACT_ROOT / "frozen.json"
    manifest_path = ARTIFACT_ROOT / "manifest.json"
    prior_root_hash = None
    prior_manifest_hash = None
    if target.exists():
        old = read_json(target)
        prior_root_hash = digest(old)
        if not manifest_path.is_file():
            raise ValueError("Cannot revise Stage 1 identity without its prior manifest")
        old_manifest = read_json(manifest_path)
        prior_manifest_hash = old_manifest.get("frozen_sha256")
        if old != frozen:
            if prior_root_hash == REV1_STRICT_TIE_SHA256:
                _archive_rev1(old, old_manifest, frozen, prior_manifest_hash)
            else:
                prior_revision = _load_verified_rev1(old, required=True)
                proof = read_json(REV1_STRICT_TIE_DIR / "revision.json")
                if (old_manifest != _expected_manifest(prior_manifest_hash)
                        or proof.get("current_frozen_sha256") != prior_root_hash
                        or prior_manifest_hash not in {
                            prior_root_hash, proof.get("previous_manifest_frozen_sha256"),
                        }):
                    raise ValueError("Existing Stage 1 manifest does not match its verified revision chain")
                prior = prior_revision[0]
                if not _validation_only_successor(prior, frozen):
                    raise ValueError("Stage 1 changes are not a validation-only successor of rev1_strict_tie")
                write_json(REV1_STRICT_TIE_DIR / "revision.json", _revision_proof(
                    REV1_STRICT_TIE_DIR / "frozen.json",
                    REV1_STRICT_TIE_DIR / "manifest.json", frozen,
                    prior_root_hash, prior_manifest_hash,
                ))
                _load_verified_rev1(frozen, required=True)
            write_json(target, frozen)
        elif (REV1_STRICT_TIE_DIR / "frozen.json").is_file():
            _load_verified_rev1(frozen, required=True)
    else:
        write_json(target, frozen)
    manifest = _expected_manifest(digest(frozen))
    if manifest_path.exists() and read_json(manifest_path) != manifest:
        old_manifest = read_json(manifest_path)
        proof = read_json(REV1_STRICT_TIE_DIR / "revision.json") if (REV1_STRICT_TIE_DIR / "revision.json").is_file() else {}
        allowed_previous_hashes = {
            REV1_STRICT_TIE_SHA256, prior_root_hash, prior_manifest_hash,
            proof.get("previous_frozen_sha256"), proof.get("previous_manifest_frozen_sha256"),
        }
        if (not any(old_manifest == _expected_manifest(value) for value in allowed_previous_hashes if value)
                or _load_verified_rev1(frozen) is None):
            raise ValueError("Existing Stage 1 manifest differs from the verified rev1 predecessor")
        write_json(manifest_path, manifest)
    elif not manifest_path.exists():
        write_json(manifest_path, manifest)
    return frozen


def verify_frozen(frozen):
    if frozen.get("recipe") != RECIPE or frozen.get("code_sha256") != code_records():
        raise ValueError("Frozen Stage 1 recipe or source code changed")
    _load_verified_rev1(frozen)
    for record in frozen.get("pretrained_weights", {}).values():
        if sha256(record["path"]) != record["sha256"]:
            raise ValueError("Official pretrained teacher weight differs from frozen identity")
    if frozen.get("native_recipes") != native_recipes():
        raise ValueError("Resolved native CE recipes differ from frozen Stage 1 identity")
    if frozen.get("zero_outer_test_access") is not True:
        raise ValueError("Outer-test isolation is absent from frozen identity")


if __name__ == "__main__":
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    frozen = prepare()
    print(json.dumps({"frozen_sha256": digest(frozen), "groups": len(groups()),
                      "artifact_root": str(ARTIFACT_ROOT)}, sort_keys=True))
