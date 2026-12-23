"""Source-only warmup-10 KD tuning on the canonical five-dataset LOSO."""
from __future__ import annotations

import argparse
import csv
import gc
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
import yaml
import config as project_config
from sklearn.metrics import balanced_accuracy_score

from experiments.distill import run_sample_utility_c_metric_loso as c_runner
from experiments.distill import run_sample_utility_adaptive_rl_loso as trainer
from experiments.storage import (REPORTS_ROOT, require_external_output,
                                 require_report_output, resolve_local_file)


DEFAULT_CONFIG = ROOT / "configs/experiments/loso/kd_hparam_tune_warmup10_loso_3seeds.yaml"
CONDITION = "DELAYED_KD_ALL"
BASELINE_ID = "lambda_0p5_tau_2p0"
PROTOCOL_ID = "kd_hparam_tune_warmup10_loso_five_datasets_v1"
TUNING_SEED = 666
DATASET_NAMES = ("BNCI2014001", "BNCI2014001-4", "BNCI2014004",
                 "BNCI2015001", "AlexMI")


def _config_hash(raw):
    return trainer.protocol.hash_json(
        {key: value for key, value in raw.items() if not key.startswith("_")})


def _report_root(raw):
    return REPORTS_ROOT / "distill" / PROTOCOL_ID / raw["_active_dataset"]


def _report_csv(path, rows):
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def _report_json(path, value):
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n",
                         encoding="utf-8")
    os.replace(temporary, path)


def _read_csv_rows(path):
    with resolve_local_file(path).open("r", newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--stage", choices=("preflight", "tune", "select",
                                             "replicate", "evaluate", "all"),
                        default="all")
    parser.add_argument("--datasets", nargs="+", choices=DATASET_NAMES, default=None,
                        help="datasets from the config; default: all five")
    parser.add_argument("--seeds", nargs="+", type=int, default=None,
                        help="student seeds to replicate/evaluate; tuning always uses seed 666")
    parser.add_argument("--folds", nargs="+", type=int, default=None,
                        help="zero-based target subject indices; default: all subjects")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def _load_config(path):
    path = Path(path)
    if not path.is_absolute():
        path = ROOT / path
    raw = yaml.safe_load(resolve_local_file(path).read_text())
    if raw.get("protocol_id") != PROTOCOL_ID:
        raise ValueError("unexpected tuning protocol_id")
    if set(raw.get("datasets", {})) != set(DATASET_NAMES):
        raise ValueError(f"config datasets must be exactly {list(DATASET_NAMES)}")
    if raw.get("total_epochs") != 100 or raw.get("warmup_epochs") != 10:
        raise ValueError("the tuning run is fixed at 100 epochs with 10 CE warm-up epochs")
    if raw.get("seeds") != [666, 667, 668] or raw.get("tuning_seed") != TUNING_SEED:
        raise ValueError("the protocol is fixed to tune on 666 with student seeds 666, 667, 668")
    if raw.get("training_conditions") != [CONDITION]:
        raise ValueError("only the ordinary delayed all-sample KD condition is supported")
    if raw.get("split") != "target_t_feedback_next_subject_train_remaining":
        raise ValueError("the source split must hold out target and next-source feedback subjects")
    teacher_source = raw.get("teacher_source", {})
    if (teacher_source.get("policy") != "refit_excluding_feedback_and_target"
            or teacher_source.get("initial_weights") != "official_mirepnet_pretrained"
            or teacher_source.get("fit_epochs") != "canonical_dataset_profile"
            or int(teacher_source.get("seed", -1)) != TUNING_SEED):
        raise ValueError("Teacher must be refit without the feedback and target subjects")
    if raw.get("selection") != {
            "validation_partition": "source_feedback_subject",
            "metric": "balanced_accuracy", "epoch": 100,
            "scope": "per_outer_fold",
            "tie_break": "prefer_lambda_0p5_temperature_2p0"}:
        raise ValueError("source-feedback candidate selection settings changed")
    candidates = raw.get("candidates")
    if not isinstance(candidates, list) or len(candidates) < 2:
        raise ValueError("at least two tuning candidates are required")
    ids = [str(item.get("id", "")) for item in candidates]
    if len(set(ids)) != len(ids) or BASELINE_ID not in ids:
        raise ValueError("candidate IDs must be unique and include the fixed KD baseline")
    for item in candidates:
        if float(item["lambda_kd"]) < 0 or float(item["temperature"]) <= 0:
            raise ValueError(f"invalid candidate values: {item}")
    return raw


def _roots(raw):
    outputs = raw["outputs"]
    dataset = raw["_active_dataset"]
    return tuple(require_external_output(Path(outputs[key]) / dataset) for key in
                 ("results_root", "cache_root", "weights_root"))


def _seed_roots(raw, seed):
    return tuple(require_external_output(root / f"seed_{int(seed)}")
                 for root in _roots(raw))


def _resolve_base_config(raw, dataset, dataset_spec, spec, snapshot,
                         source_hashes, device):
    student_cfg = trainer.small_baselines._config_for("ifnet", dataset, dataset_spec)
    teacher_cfg = c_runner.canonical._config("mirepnet", dataset, "main",
                                             dataset_spec, spec)
    if (int(student_cfg["epochs"]) != 100
            or int(student_cfg["batch_size"]) != 16
            or float(student_cfg["lr"]) != 0.001
            or float(student_cfg["weight_decay"]) != 0.01):
        raise RuntimeError(f"{dataset}: canonical IFNet profile differs from warmup-10 KD protocol")
    checkpoint = Path(project_config.weight_path("mirepnet")).resolve()
    checkpoint_sha = trainer.protocol.sha256_file(checkpoint)
    frozen_sha = snapshot.get("pretrained_weights", {}).get("mirepnet", {}).get("sha256")
    if frozen_sha and checkpoint_sha != frozen_sha:
        raise RuntimeError("MIRepNet pretrained checkpoint differs from the canonical source snapshot")
    resolved = {
        "protocol_id": PROTOCOL_ID, "dataset": dataset,
        "seed": TUNING_SEED, "epochs": 100, "warmup_epochs": 10,
        "num_classes": len(dataset_spec["classes"]),
        "student": "ifnet", "teacher": "mirepnet",
        "student_config": student_cfg, "teacher_config": teacher_cfg,
        "optimizer_defaults": {
            "student": {"betas": (0.9, 0.999), "eps": 1e-8,
                         "amsgrad": False, "foreach": False, "fused": False},
            "controller": {"betas": (0.9, 0.999), "eps": 1e-8,
                           "amsgrad": False},
        },
        "controller": {"feedback_batch_size": 16},
        "rl": {"baseline_initial": 0.0},
        "loss": {"ce_weight": 1.0, "lam_kd": 0.5,
                 "temperature": 2.0, "lam_feature": 0.0,
                 "kd_denominator": "actual_batch_size"},
        "source_hashes": source_hashes,
        "canonical_spec_sha256": trainer.protocol.sha256_file(
            c_runner.canonical.SPEC_PATH),
        "canonical_snapshot_sha256": trainer.protocol.sha256_file(
            c_runner.canonical.SNAPSHOT_PATH),
        "trial_manifest_sha256": trainer.protocol.sha256_file(
            c_runner.canonical.TRIALS_PATH),
        "pretrained_checkpoint": {"path": str(checkpoint),
                                  "sha256": checkpoint_sha},
        "runtime_device": str(device),
    }
    resolved["resolved_config_sha256"] = trainer.protocol.hash_json(resolved)
    return resolved


def _load_setup(raw, device):
    canonical = c_runner.canonical
    if (raw.get("canonical_spec") != str(canonical.SPEC_PATH.relative_to(ROOT))
            or raw.get("canonical_trial_manifest")
            != str(canonical.TRIALS_PATH.relative_to(ROOT))):
        raise RuntimeError("tuning config must reference the canonical LOSO spec and trial manifest")
    spec = yaml.safe_load(resolve_local_file(canonical.SPEC_PATH).read_text())
    snapshot = json.loads(resolve_local_file(canonical.SNAPSHOT_PATH).read_text())
    dataset = raw["_active_dataset"]
    profile = raw["datasets"][dataset]
    dataset_spec = spec["datasets"][dataset]
    observed = {"session": dataset_spec["selected_session"],
                "subjects": int(dataset_spec["subjects"]),
                "num_classes": len(dataset_spec["classes"])}
    if profile != observed:
        raise RuntimeError(f"{dataset}: config profile {profile} differs from canonical {observed}")
    source_hashes = canonical._verify_source_files(dataset, spec, snapshot)
    x, y, subjects, uids, local_uids, records, meta, raw_labels = \
        canonical._load_trials(dataset, spec)
    if (x.shape[0] != len(y) or not np.isfinite(x).all()
            or set(np.unique(y).tolist()) != set(range(observed["num_classes"]))):
        raise RuntimeError(f"{dataset}: canonical source trials failed shape/label checks")
    source = {"dataset": dataset, "dataset_spec": dataset_spec,
              "source_hashes": source_hashes, "x": x, "y": y,
              "subjects": subjects, "uids": uids, "local_uids": local_uids,
              "records": records, "meta": meta, "raw_labels": raw_labels}
    base_resolved = _resolve_base_config(raw, dataset, dataset_spec, spec,
                                         snapshot, source_hashes, device)
    return base_resolved, spec, snapshot, source


def _split_fold(source, fold, *, include_target_data=False):
    dataset_spec = source["dataset_spec"]
    n_subjects = int(dataset_spec["subjects"])
    if not 0 <= int(fold) < n_subjects:
        raise ValueError(f"{source['dataset']}: fold must be in [0,{n_subjects - 1}]")
    feedback = (int(fold) + 1) % n_subjects
    subjects = source["subjects"]
    masks = {"test": subjects == int(fold), "feedback": subjects == feedback}
    masks["train"] = ~(masks["test"] | masks["feedback"])
    pieces = {}
    for name, mask in masks.items():
        if name == "test" and not include_target_data:
            # During tuning, keep only target subject IDs and UIDs for split
            # provenance. Target signals and labels are loaded only to score
            # the locked selection in the final evaluation stage.
            pieces[name] = {"uids": source["uids"][mask],
                            "subjects": source["subjects"][mask],
                            "n_trials": int(mask.sum())}
        else:
            pieces[name] = {key: source[source_key][mask]
                            for key, source_key in (("x", "x"), ("y", "y"),
                                                    ("uids", "uids"),
                                                    ("local_uids", "local_uids"),
                                                    ("subjects", "subjects"))}
    uid_sets = {name: {tuple(row) for row in part["uids"].tolist()}
                for name, part in pieces.items()}
    if (uid_sets["train"] & uid_sets["feedback"]
            or uid_sets["train"] & uid_sets["test"]
            or uid_sets["feedback"] & uid_sets["test"]
            or set.union(*uid_sets.values()) !=
            {tuple(row) for row in source["uids"].tolist()}):
        raise RuntimeError("source train/feedback/target UID partitions overlap or are incomplete")
    return feedback, pieces


def _fold_info(raw, base_resolved, source, fold, roots, *, create_paths,
               include_target_data=False):
    dataset = raw["_active_dataset"]
    feedback, split = _split_fold(source, fold,
                                  include_target_data=include_target_data)
    train_subjects = sorted(np.unique(split["train"]["subjects"]).astype(int).tolist())
    payload = {
        "protocol_id": PROTOCOL_ID, "dataset": dataset,
        "target_subject_index_zero_based": int(fold),
        "target_subject_id": int(fold) + 1,
        "feedback_subject_index_zero_based": feedback,
        "feedback_subject_id": feedback + 1,
        "train_subject_ids": train_subjects,
        "selected_session": source["dataset_spec"]["selected_session"],
        "class_mapping": source["dataset_spec"]["classes"],
        "source_hashes": source["source_hashes"],
        "trial_manifest_sha256": base_resolved["trial_manifest_sha256"],
        "split_counts": {name: (len(part["y"]) if "y" in part else part["n_trials"])
                         for name, part in split.items()},
        "split_uid_sha256": {name: trainer.protocol.hash_uids(part["uids"])
                             for name, part in split.items()},
        "resolved_config_sha256": base_resolved["resolved_config_sha256"],
        "feedback_rule": "next subject cyclically; outer target excluded",
    }
    split_sha = trainer.protocol.hash_json(payload)
    key = (f"{dataset}_target_{int(fold) + 1:02d}_feedback_{feedback + 1:02d}_"
           f"{split_sha[:16]}")
    out_root, cache_root, weight_root = roots
    old_paths = {"key": key,
                 "results": require_external_output(out_root / "folds" / key),
                 "cache": require_external_output(cache_root / "folds" / key),
                 "weights": require_external_output(weight_root / "teacher_folds" / key)}
    context = {"fold": int(fold), "feedback": feedback, "split": split,
               "split_manifest": dict(payload, split_sha256=split_sha),
               "old_paths": old_paths, "num_classes": base_resolved["num_classes"],
               "teacher_cache": None, "teacher_bundle": None}
    if create_paths:
        for path in old_paths.values():
            if isinstance(path, Path):
                path.mkdir(parents=True, exist_ok=True)
        for path in (old_paths["results"] / "split_manifest.json",
                     old_paths["cache"] / "split_manifest.json"):
            if path.is_file():
                previous = json.loads(resolve_local_file(path).read_text())
                if previous.get("split_sha256") != split_sha:
                    raise RuntimeError(f"split manifest mismatch: {path}")
            else:
                trainer.protocol.atomic_json(path, context["split_manifest"])
    return context


def _ensure_teacher(context, base_resolved, spec, device):
    paths, split = context["old_paths"], context["split"]
    classes = int(context["num_classes"])
    teacher = trainer.protocol.validate_teacher(
        paths["weights"], split["train"]["uids"], split["train"]["y"],
        num_classes=classes)
    if teacher is None:
        trainer.seed_everything(TUNING_SEED, device)
        model, cache, provenance = trainer.protocol.make_teacher(
            split, base_resolved, spec, device)
        provenance.update({
            "protocol_id": PROTOCOL_ID,
            "dataset": base_resolved["dataset"],
            "num_classes": classes,
            "selection_teacher_policy": "refit_excluding_feedback_and_target",
            "split_sha256": context["split_manifest"]["split_sha256"],
        })
        trainer.protocol.save_teacher(paths["weights"], model, cache, provenance)
        del model
        teacher = trainer.protocol.validate_teacher(
            paths["weights"], split["train"]["uids"], split["train"]["y"],
            num_classes=classes)
    cache, provenance, checkpoint = teacher
    expected = {
        "protocol_id": PROTOCOL_ID,
        "dataset": base_resolved["dataset"],
        "feedback_subject_id": context["feedback"] + 1,
        "target_subject_id": context["fold"] + 1,
        "train_uid_sha256": trainer.protocol.hash_uids(split["train"]["uids"]),
        "train_subject_ids": sorted(
            np.unique(split["train"]["subjects"]).astype(int).tolist()),
        "num_classes": classes,
        "selection_teacher_policy": "refit_excluding_feedback_and_target",
        "split_sha256": context["split_manifest"]["split_sha256"],
    }
    for key, value in expected.items():
        if provenance.get(key) != value:
            raise RuntimeError(f"strict Teacher provenance mismatch for {key}: {provenance.get(key)!r}")
    if checkpoint.get("provenance") != provenance:
        raise RuntimeError("Teacher checkpoint and provenance sidecar disagree")
    context["teacher_cache"] = cache
    context["teacher_bundle"] = (cache, provenance, checkpoint)
    print(f"[teacher-ready] {base_resolved['dataset']} target=S{context['fold'] + 1:02d} "
          f"feedback=S{context['feedback'] + 1:02d} train_subjects={len(provenance['train_subject_ids'])}",
          flush=True)


def _candidate_paths(context, candidate, roots):
    out_root, cache_root, weight_root = roots
    candidate_root = require_external_output(out_root / "candidates" / candidate["id"])
    paths = c_runner._make_fold_paths(context["old_paths"], candidate_root,
                                      cache_root, weight_root)
    fold_key = context["old_paths"]["key"]
    # Candidate runs within a seed/fold share the same warm-up, inputs,
    # reference features, and schedules. Their trained checkpoints and logs
    # remain isolated by candidate under results/.
    paths["cache"] = require_external_output(cache_root / "shared" / fold_key)
    paths["weights"] = require_external_output(weight_root / "shared_warmups" / fold_key)
    paths["cache"].mkdir(parents=True, exist_ok=True)
    paths["weights"].mkdir(parents=True, exist_ok=True)
    return paths


def _teacher_prediction_cache(context, base_resolved, device, raw):
    fold_key = context["old_paths"]["key"]
    cache_dir = require_external_output(
        _roots(raw)[1] / "teacher_targets" / fold_key)
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "teacher_predictions.npz"
    if not path.is_file():
        c_runner._teacher_probabilities(
            context["old_paths"], context["split"], context["teacher_cache"],
            context["teacher_bundle"], base_resolved, device, cache_dir)
    with np.load(resolve_local_file(path), allow_pickle=False) as saved:
        expected_sha = trainer.protocol.sha256_file(
            context["old_paths"]["weights"] / "teacher_final.pt")
        if (saved["teacher_checkpoint_sha256"].item() != expected_sha
                or json.loads(saved["provenance_json"].item())
                != context["teacher_bundle"][1]):
            raise RuntimeError(f"cached Teacher predictions have wrong provenance: {path}")
        for part in ("train", "feedback"):
            if (not np.array_equal(saved[f"{part}_uids"], context["split"][part]["uids"])
                    or not np.array_equal(saved[f"{part}_y"], context["split"][part]["y"])):
                raise RuntimeError(f"cached Teacher {part} UIDs/labels mismatch: {path}")
            probabilities = np.asarray(saved[f"{part}_probabilities"], dtype=np.float64)
            if (probabilities.shape != (len(context["split"][part]["y"]),
                                        context["num_classes"])
                    or not np.isfinite(probabilities).all()
                    or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)):
                raise RuntimeError(f"cached Teacher {part} probabilities are invalid: {path}")
    return path


def _train_candidate_fold(context, candidate, base_resolved, device, roots,
                          *, seed, resume, raw):
    split = context["split"]
    train_data = context["train_data"]
    paths = _candidate_paths(context, candidate, roots)
    lock = trainer._lock_fold(roots[0] / ".fold_locks" / context["old_paths"]["key"])
    try:
        cell = paths["results"] / CONDITION
        manifest_path = cell / "manifest.json"
        cleanup_marker_path = _roots(raw)[0] / "student_checkpoint_cleanup.json"
        cleanup_completed_for_fold = False
        if cleanup_marker_path.is_file():
            cleanup_marker = json.loads(
                resolve_local_file(cleanup_marker_path).read_text())
            if (cleanup_marker.get("protocol_id") != PROTOCOL_ID
                    or cleanup_marker.get("dataset") != base_resolved["dataset"]
                    or cleanup_marker.get("config_sha256") != _config_hash(raw)):
                raise RuntimeError(
                    f"checkpoint-cleanup provenance mismatch: {cleanup_marker_path}")
            if cleanup_marker.get("status") != "complete":
                raise RuntimeError(
                    f"checkpoint cleanup is incomplete; refusing training: {cleanup_marker_path}")
            marker_seeds = set(map(int, cleanup_marker.get("seeds", [])))
            marker_folds = set(map(int, cleanup_marker.get("folds", [])))
            expected_marker_folds = set(range(
                int(raw["datasets"][base_resolved["dataset"]]["subjects"])))
            if (marker_seeds != set(map(int, raw["seeds"]))
                    or marker_folds != expected_marker_folds):
                raise RuntimeError(
                    f"checkpoint-cleanup marker does not cover the complete run: {cleanup_marker_path}")
            cleanup_completed_for_fold = (
                int(seed) in marker_seeds and int(context["fold"]) in marker_folds)
        if manifest_path.is_file():
            prior = json.loads(resolve_local_file(manifest_path).read_text())
            expected = (float(candidate["lambda_kd"]),
                        float(candidate["temperature"]))
            actual = (float(prior.get("lam_kd", -1)),
                      float(prior.get("temperature", -1)))
            if (prior.get("status") == "complete"
                    and int(prior.get("final_epoch", -1)) == 100
                    and int(prior.get("student_seed", -1)) == int(seed)
                    and actual == expected):
                print(f"[candidate-already-complete] {base_resolved['dataset']} "
                      f"target=S{context['fold'] + 1:02d} seed={seed} {candidate['id']}",
                      flush=True)
                return
        if cleanup_completed_for_fold:
            raise RuntimeError(
                f"cleanup record exists but candidate identity is incomplete; "
                f"refusing to retrain or recreate pruned weights: {manifest_path}")
        teacher_prediction_path = _teacher_prediction_cache(
            context, base_resolved, device, raw)
        warmup = trainer.create_warmup(
            paths, split, train_data["arrays"]["train_x"], split["train"]["uids"],
            base_resolved, device, resume=resume, seed=seed)
        trainer.protocol.atomic_json(
            paths["results"] / "warmup_audit.json",
            {"student_seed": int(seed),
             "reused_state_sha256": warmup["warmup_state_sha256"],
             "reused_train_uid_sha256": warmup["train_uid_sha256"],
             "reused_resolved_config_sha256": warmup["resolved_config_sha256"],
             "reused_schedule_seed": warmup["schedule_seed"],
             "teacher_prediction_cache": str(teacher_prediction_path),
             "teacher_prediction_cache_sha256": trainer.protocol.sha256_file(
                 teacher_prediction_path),
             "warmup_origin": "fresh 10-epoch CE warm-up"})
        warmup["train_schedule"] = trainer.protocol.epoch_schedule(
            len(split["train"]["y"]), trainer.BATCH_SIZE, trainer.TOTAL_EPOCHS, seed)
        warmup["fold"] = context["fold"]
        reference = trainer._export_reference_features(
            paths, warmup, train_data["arrays"]["train_x"], split["train"]["y"],
            split["train"]["uids"], device)
        resume_path = cell / "checkpoint_resume.pt"
        if resume_path.is_file() and not resume:
            raise RuntimeError(f"partial candidate exists; rerun with --resume: {resume_path}")
        if resume_path.is_file():
            saved = torch.load(resolve_local_file(resume_path), map_location="cpu")
            completed = int(saved["completed_epoch"])
            missing = [epoch for epoch in range(11, completed + 1)
                       if not (cell / "prediction_dynamics"
                               / f"epoch_{epoch:03d}.npz").is_file()]
            if missing:
                raise RuntimeError(f"resume state lacks saved predictions for epochs {missing}")
        capture = lambda epoch, adapter, model: c_runner._capture_student_epoch(
            paths, epoch, adapter, model, train_data, split, device,
            condition=CONDITION)
        manifest = trainer.train_condition(
            CONDITION, paths, context["fold"], context["feedback"], split,
            train_data, context["teacher_cache"], reference, warmup,
            base_resolved, device, resume=resume_path.is_file(),
            continuation_epochs=90, epoch_callback=capture,
            lam_kd=float(candidate["lambda_kd"]),
            temperature=float(candidate["temperature"]), seed=seed)
        if (manifest.get("status") != "complete"
                or int(manifest.get("final_epoch", -1)) != 100
                or int(manifest.get("student_seed", 666)) != int(seed)
                or float(manifest.get("lam_kd", -1)) != float(candidate["lambda_kd"])
                or float(manifest.get("temperature", -1)) != float(candidate["temperature"])):
            raise RuntimeError(f"candidate did not complete with requested settings: {cell}")
        resume_path.unlink(missing_ok=True)
    finally:
        import fcntl
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
        lock.close()
    print(f"[candidate-complete] {base_resolved['dataset']} "
          f"target=S{context['fold'] + 1:02d} "
          f"seed={seed} {candidate['id']} lambda={candidate['lambda_kd']} "
          f"tau={candidate['temperature']}", flush=True)


def _feedback_score(context, candidate, roots):
    paths = _candidate_paths(context, candidate, roots)
    capture_path = (paths["results"] / CONDITION / "prediction_dynamics"
                    / "epoch_100.npz")
    if not capture_path.is_file():
        raise FileNotFoundError(capture_path)
    with np.load(resolve_local_file(capture_path), allow_pickle=False) as saved:
        if (int(saved["epoch"].item()) != 100
                or not np.array_equal(saved["feedback_uids"], context["split"]["feedback"]["uids"])
                or not np.array_equal(saved["feedback_y"], context["split"]["feedback"]["y"])):
            raise RuntimeError(f"validation UID/label mismatch: {capture_path}")
        probabilities = np.asarray(saved["feedback_probabilities"], dtype=np.float64)
    if (probabilities.shape != (len(context["split"]["feedback"]["y"]),
                                context["num_classes"])
            or not np.isfinite(probabilities).all()
            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)):
        raise RuntimeError(f"invalid validation probabilities: {capture_path}")
    y = context["split"]["feedback"]["y"]
    return float(balanced_accuracy_score(y, probabilities.argmax(axis=1)))


def _select(raw, source, folds, base_resolved, roots):
    candidates = raw["candidates"]
    all_rows, chosen = [], []
    for fold in folds:
        context = _fold_info(raw, base_resolved, source, fold, _roots(raw),
                             create_paths=False)
        fold_rows = []
        for candidate in candidates:
            score = _feedback_score(context, candidate, roots)
            row = {"target_subject": context["fold"] + 1,
                   "validation_subject": context["feedback"] + 1,
                   "candidate": candidate["id"],
                   "lambda_kd": float(candidate["lambda_kd"]),
                   "temperature": float(candidate["temperature"]),
                   "validation_balanced_accuracy_pct": score * 100}
            all_rows.append(row)
            fold_rows.append((candidate, score))
        # Prefer the previously used setting on exact validation ties.
        best_candidate, best_score = max(
            fold_rows,
            key=lambda item: (item[1], item[0]["id"] == BASELINE_ID))
        chosen.append({"target_subject": context["fold"] + 1,
                       "validation_subject": context["feedback"] + 1,
                       "candidate": best_candidate["id"],
                       "lambda_kd": float(best_candidate["lambda_kd"]),
                       "temperature": float(best_candidate["temperature"]),
                       "validation_balanced_accuracy_pct": best_score * 100})
    out_root = _roots(raw)[0]
    trainer.protocol.atomic_csv(out_root / "feedback_tuning_scores_seed_666.csv", all_rows)
    _report_csv(_report_root(raw) / "feedback_tuning_scores_seed_666.csv", all_rows)
    selection = {
        "protocol_id": PROTOCOL_ID,
        "config_sha256": _config_hash(raw),
        "tuning_seed": TUNING_SEED,
        "frozen_for_student_seeds": raw["seeds"],
        "selection_metric": "Balanced Accuracy (%) at epoch 100 on the fold's source feedback subject",
        "target_used_for_selection": False,
        "scope": "per-fold settings selected once on seed 666 and frozen across the configured student seeds",
        "candidates": candidates,
        "selected_by_fold": chosen,
    }
    selection_path = out_root / "selection.json"
    if selection_path.is_file():
        old_selection = json.loads(resolve_local_file(selection_path).read_text())
        if trainer.protocol.hash_json(old_selection) != trainer.protocol.hash_json(selection):
            raise RuntimeError(f"refusing to replace a previously locked selection: {selection_path}")
        selection = old_selection
    else:
        trainer.protocol.atomic_json(selection_path, selection)
    _report_json(_report_root(raw) / "selection.json", selection)
    print(f"[selection-locked] {out_root / 'selection.json'}", flush=True)
    return selection


def _load_selection(raw):
    selection_path = _roots(raw)[0] / "selection.json"
    if not selection_path.is_file():
        raise FileNotFoundError(f"run --stage select after seed-666 tuning: {selection_path}")
    selection = json.loads(resolve_local_file(selection_path).read_text())
    if (selection.get("protocol_id") != PROTOCOL_ID
            or selection.get("config_sha256") != _config_hash(raw)
            or selection.get("tuning_seed") != TUNING_SEED
            or selection.get("target_used_for_selection") is not False):
        raise RuntimeError("source-only selection does not match this frozen multi-dataset config")
    return selection


def _replicate_selected(raw, source, folds, base_resolved, spec, device,
                        *, resume, selection):
    candidates = {item["id"]: item for item in raw["candidates"]}
    selected = {int(row["target_subject"]) - 1: row
                for row in selection["selected_by_fold"]}
    if set(selected) != set(folds):
        raise RuntimeError("locked selection does not cover exactly the requested folds")
    selection_sha256 = trainer.protocol.hash_json(selection)
    for seed in raw["_selected_seeds"]:
        if int(seed) == TUNING_SEED:
            continue
        roots = _seed_roots(raw, seed)
        audit = {"student_seed": int(seed), "hyperparameter_source_seed": TUNING_SEED,
                 "selection_sha256": selection_sha256,
                 "selected_by_fold": selection["selected_by_fold"],
                 "target_used_for_selection": False}
        audit_path = roots[0] / "frozen_selection.json"
        if audit_path.is_file():
            previous = json.loads(resolve_local_file(audit_path).read_text())
            if trainer.protocol.hash_json(previous) != trainer.protocol.hash_json(audit):
                raise RuntimeError(f"seed {seed} already has another frozen selection: {audit_path}")
        else:
            trainer.protocol.atomic_json(audit_path, audit)
        for fold in folds:
            context = _fold_info(raw, base_resolved, source, fold, _roots(raw),
                                 create_paths=True)
            _ensure_teacher(context, base_resolved, spec, device)
            shared_paths = _candidate_paths(context, candidates[BASELINE_ID], roots)
            adapter, arrays = trainer._load_or_make_student_inputs(
                shared_paths, context["split"], base_resolved, device)
            context["train_data"] = {"adapter": adapter, "arrays": arrays}
            fold_row = selected[context["fold"]]
            # Train the fixed baseline and the seed-666-selected candidate.
            # When both are the same candidate, train it once.
            candidate_ids = list(dict.fromkeys((fold_row["candidate"], BASELINE_ID)))
            for candidate_id in candidate_ids:
                _train_candidate_fold(
                    context, candidates[candidate_id], base_resolved, device,
                    roots, seed=int(seed), resume=resume, raw=raw)
            del context, adapter, arrays, shared_paths
            gc.collect()


def _assert_all_training_complete(raw, source, folds, base_resolved, selection):
    selected = {int(row["target_subject"]) - 1: row
                for row in selection["selected_by_fold"]}
    if set(selected) != set(folds):
        raise RuntimeError("selection manifest does not cover exactly the requested folds")
    candidates = {item["id"]: item for item in raw["candidates"]}
    for seed in raw["_selected_seeds"]:
        roots = _seed_roots(raw, seed)
        for fold in folds:
            context = _fold_info(raw, base_resolved, source, fold, _roots(raw),
                                 create_paths=False)
            fold_row = selected[context["fold"]]
            candidate_ids = list(dict.fromkeys((fold_row["candidate"], BASELINE_ID)))
            for candidate_id in candidate_ids:
                candidate = candidates[candidate_id]
                paths = _candidate_paths(context, candidate, roots)
                manifest_path = paths["results"] / CONDITION / "manifest.json"
                if not manifest_path.is_file():
                    raise FileNotFoundError(
                        f"target evaluation is blocked until training completes: {manifest_path}")
                manifest = json.loads(resolve_local_file(manifest_path).read_text())
                expected = (float(candidate["lambda_kd"]), float(candidate["temperature"]))
                actual = (float(manifest.get("lam_kd", -1)),
                          float(manifest.get("temperature", -1)))
                if (manifest.get("status") != "complete"
                        or int(manifest.get("final_epoch", -1)) != 100
                        or int(manifest.get("student_seed", 666)) != int(seed)
                        or actual != expected):
                    raise RuntimeError(f"incomplete or mismatched seed-{seed} model: {manifest_path}")


def _evaluate(raw, source, folds, base_resolved, device, selection):
    _assert_all_training_complete(raw, source, folds, base_resolved, selection)
    selected = {int(row["target_subject"]) - 1: row
                for row in selection["selected_by_fold"]}
    candidates = {item["id"]: item for item in raw["candidates"]}
    selection_sha256 = trainer.protocol.hash_json(selection)
    all_rows, seed_summaries = [], []
    for seed in raw["_selected_seeds"]:
        roots = _seed_roots(raw, seed)
        rows = []
        for fold in folds:
            context = _fold_info(raw, base_resolved, source, fold, _roots(raw),
                                 create_paths=False, include_target_data=True)
            selection_row = selected[fold]
            chosen_candidate = candidates[selection_row["candidate"]]
            fold_outputs = []
            probabilities_by_candidate = {}
            for label, candidate in (("TUNED_BY_FEEDBACK", chosen_candidate),
                                     ("FIXED_KD_LAMBDA_0P5_TAU_2", candidates[BASELINE_ID])):
                prediction_path = (roots[0] / "target_predictions" /
                                   f"target_{fold + 1:02d}_{label.lower()}.npz")
                if prediction_path.is_file():
                    with np.load(resolve_local_file(prediction_path), allow_pickle=False) as saved:
                        if (saved["selection_sha256"].item() != selection_sha256
                                or saved["candidate_id"].item() != candidate["id"]
                                or not np.array_equal(saved["target_uids"],
                                                      context["split"]["test"]["uids"])
                                or not np.array_equal(saved["target_y"],
                                                      context["split"]["test"]["y"])):
                            raise RuntimeError(
                                f"saved target prediction is detached from selection: {prediction_path}")
                        row = json.loads(saved["metrics_json"].item())
                        probabilities_by_candidate[candidate["id"]] = np.asarray(
                            saved["probabilities"], dtype=np.float32)
                    rows.append(row)
                    fold_outputs.append(row)
                    continue
                if candidate["id"] in probabilities_by_candidate:
                    probabilities = probabilities_by_candidate[candidate["id"]]
                else:
                    paths = _candidate_paths(context, candidate, roots)
                    model = trainer._load_final_model(paths, CONDITION, base_resolved, device)
                    adapter = trainer._student_adapter(device, base_resolved)
                    test_x = adapter.preprocess(context["split"]["test"]["x"])
                    test_x = test_x.cpu().numpy().astype(np.float32)
                    probabilities = c_runner._student_probabilities(adapter, model, test_x, device)
                    probabilities_by_candidate[candidate["id"]] = probabilities
                    del model
                metric = c_runner._metric_row(
                    context["split"]["test"]["y"], probabilities,
                    fold=fold, role="test", condition=label, subject_id=fold + 1)
                row = {
                    "dataset": raw["_active_dataset"], "seed": int(seed),
                    "target_subject": fold + 1,
                    "validation_subject": context["feedback"] + 1,
                    "condition": label,
                    "selected_candidate": selection_row["candidate"],
                    "candidate_evaluated": candidate["id"],
                    "lambda_kd": float(candidate["lambda_kd"]),
                    "temperature": float(candidate["temperature"]),
                    "validation_balanced_accuracy_pct": float(
                        selection_row["validation_balanced_accuracy_pct"]),
                    "target_balanced_accuracy_pct": float(metric["balanced_accuracy"] * 100),
                    "target_accuracy_pct": float(metric["accuracy"] * 100),
                    "target_kappa": float(metric["kappa"]),
                    "n_target_trials": len(context["split"]["test"]["y"]),
                }
                rows.append(row)
                fold_outputs.append(row)
                trainer.protocol.atomic_npz(
                    prediction_path,
                    target_uids=np.asarray(context["split"]["test"]["uids"], dtype=np.int64),
                    target_y=np.asarray(context["split"]["test"]["y"], dtype=np.int64),
                    probabilities=probabilities.astype(np.float32),
                    candidate_id=np.asarray(candidate["id"]),
                    selection_sha256=np.asarray(selection_sha256),
                    metrics_json=np.asarray(json.dumps(row, sort_keys=True)))
            print(f"[target-evaluated] {raw['_active_dataset']} seed={seed} S{fold + 1:02d} "
                  f"tuned={fold_outputs[0]['target_balanced_accuracy_pct']:.2f}% "
                  f"fixed={fold_outputs[1]['target_balanced_accuracy_pct']:.2f}%", flush=True)
        trainer.protocol.atomic_csv(roots[0] / "target_results.csv", rows)
        selected_rows = [row for row in rows if row["condition"] == "TUNED_BY_FEEDBACK"]
        baseline_rows = [row for row in rows
                         if row["condition"] == "FIXED_KD_LAMBDA_0P5_TAU_2"]
        baseline_by_subject = {row["target_subject"]: row for row in baseline_rows}
        deltas = [row["target_balanced_accuracy_pct"]
                  - baseline_by_subject[row["target_subject"]]["target_balanced_accuracy_pct"]
                  for row in selected_rows]
        seed_summary = {
            "dataset": raw["_active_dataset"], "seed": int(seed),
            "n_outer_folds": len(selected_rows),
            "selected_mean_target_balanced_accuracy_pct": float(np.mean([
                row["target_balanced_accuracy_pct"] for row in selected_rows])),
            "fixed_lambda_0p5_tau_2_mean_target_balanced_accuracy_pct": float(np.mean([
                row["target_balanced_accuracy_pct"] for row in baseline_rows])),
            "paired_tuned_minus_fixed_mean_delta_pp": float(np.mean(deltas)),
            "paired_deltas_pp": [float(value) for value in deltas],
            "wins_ties_losses": [int(sum(x > 0 for x in deltas)),
                                 int(sum(x == 0 for x in deltas)),
                                 int(sum(x < 0 for x in deltas))],
        }
        seed_summaries.append(seed_summary)
        all_rows.extend(rows)
        trainer.protocol.atomic_json(roots[0] / "summary.json", seed_summary)

    out_root = _roots(raw)[0]
    trainer.protocol.atomic_csv(out_root / "target_results_selected_seeds.csv", all_rows)
    _report_csv(_report_root(raw) / "target_results_selected_seeds.csv", all_rows)
    seed_mean_deltas = [row["paired_tuned_minus_fixed_mean_delta_pp"]
                        for row in seed_summaries]
    summary = {
        "protocol_id": PROTOCOL_ID,
        "dataset": raw["_active_dataset"],
        "seeds": [int(seed) for seed in raw["_selected_seeds"]],
        "tuning_seed": TUNING_SEED,
        "hyperparameters_frozen_from_seed_666": True,
        "n_outer_folds_per_seed": len(folds),
        "primary_metric": "Balanced Accuracy (%)",
        "paired_delta_unit": "percentage points",
        "aggregation": "equal-weight mean over outer subjects within each seed, then descriptive mean across selected student seeds",
        "seed_summaries": seed_summaries,
        "mean_of_seed_paired_delta_pp": float(np.mean(seed_mean_deltas)),
        "sd_of_seed_paired_delta_pp": (float(np.std(seed_mean_deltas, ddof=1))
                                        if len(seed_mean_deltas) > 1 else None),
        "range_of_seed_paired_delta_pp": [float(min(seed_mean_deltas)),
                                          float(max(seed_mean_deltas))],
        "target_used_for_selection": False,
    }
    trainer.protocol.atomic_json(out_root / "summary_selected_seeds.json", summary)
    _report_json(_report_root(raw) / "summary_selected_seeds.json", summary)
    _prune_student_checkpoints_after_evaluation(
        raw, source, folds, base_resolved, selection)
    return summary


def _prune_student_checkpoints_after_evaluation(raw, source, folds,
                                                base_resolved, selection):
    """Remove only this protocol's student weights after a complete evaluation."""
    configured_seeds = [int(seed) for seed in raw["seeds"]]
    selected_seeds = [int(seed) for seed in raw["_selected_seeds"]]
    dataset = raw["_active_dataset"]
    full_folds = list(range(int(raw["datasets"][dataset]["subjects"])))
    if (set(selected_seeds) != set(configured_seeds)
            or set(folds) != set(full_folds)
            or len(folds) != len(full_folds)):
        print(f"[checkpoint-cleanup-skipped] {dataset}: evaluation did not cover "
              "every configured seed and target fold", flush=True)
        return

    out_root, _cache_root, _weight_root = _roots(raw)
    report_root = _report_root(raw)
    identity_path = out_root / "run_identity.json"
    if not identity_path.is_file():
        raise RuntimeError(f"run identity is missing; refusing checkpoint cleanup: {identity_path}")
    identity = json.loads(resolve_local_file(identity_path).read_text())
    expected_config_hash = _config_hash(raw)
    if (identity.get("protocol_id") != PROTOCOL_ID
            or identity.get("dataset") != dataset
            or identity.get("config_sha256") != expected_config_hash
            or identity.get("configured_seeds") != configured_seeds):
        raise RuntimeError(f"run identity does not match this cleanup request: {identity_path}")

    aggregate_csv = out_root / "target_results_selected_seeds.csv"
    aggregate_json = out_root / "summary_selected_seeds.json"
    report_csv = report_root / "target_results_selected_seeds.csv"
    report_json = report_root / "summary_selected_seeds.json"
    for path in (aggregate_csv, aggregate_json, report_csv, report_json):
        if not path.is_file():
            raise RuntimeError(f"evaluation output is missing; refusing checkpoint cleanup: {path}")
    aggregate_summary = json.loads(resolve_local_file(aggregate_json).read_text())
    if (aggregate_summary.get("protocol_id") != PROTOCOL_ID
            or aggregate_summary.get("dataset") != dataset
            or set(map(int, aggregate_summary.get("seeds", []))) != set(configured_seeds)
            or int(aggregate_summary.get("n_outer_folds_per_seed", -1)) != len(full_folds)
            or aggregate_summary.get("target_used_for_selection") is not False):
        raise RuntimeError(f"aggregate summary is incomplete or mismatched: {aggregate_json}")
    report_summary = json.loads(resolve_local_file(report_json).read_text())
    if report_summary != aggregate_summary:
        raise RuntimeError(f"checkout report and external summary disagree: {report_json}")

    aggregate_rows = _read_csv_rows(aggregate_csv)
    report_rows = _read_csv_rows(report_csv)
    expected_row_count = len(configured_seeds) * len(full_folds) * 2
    if len(aggregate_rows) != expected_row_count or report_rows != aggregate_rows:
        raise RuntimeError("aggregate target results are incomplete or differ from the report copy")
    expected_conditions = {"TUNED_BY_FEEDBACK", "FIXED_KD_LAMBDA_0P5_TAU_2"}
    aggregate_keys = {(int(row["seed"]), int(row["target_subject"]), row["condition"])
                      for row in aggregate_rows}
    expected_keys = {(seed, fold + 1, condition)
                     for seed in configured_seeds for fold in full_folds
                     for condition in expected_conditions}
    if aggregate_keys != expected_keys:
        raise RuntimeError("aggregate target results do not contain each seed/fold/method exactly once")

    selected_by_fold = {int(row["target_subject"]) - 1: row
                        for row in selection["selected_by_fold"]}
    if set(selected_by_fold) != set(full_folds):
        raise RuntimeError("frozen selection does not cover all folds; refusing checkpoint cleanup")
    selection_sha256 = trainer.protocol.hash_json(selection)
    candidate_by_id = {item["id"]: item for item in raw["candidates"]}
    contexts = {}
    for fold in full_folds:
        context = _fold_info(raw, base_resolved, source, fold, _roots(raw),
                             create_paths=False, include_target_data=True)
        contexts[fold] = context
        chosen_id = selected_by_fold[fold]["candidate"]
        if chosen_id not in candidate_by_id:
            raise RuntimeError(f"selection references unknown candidate {chosen_id!r}")
        expected_candidates = {
            "tuned_by_feedback": chosen_id,
            "fixed_kd_lambda_0p5_tau_2": BASELINE_ID,
        }
        for seed in configured_seeds:
            seed_results, _seed_cache, _seed_weights = _seed_roots(raw, seed)
            per_seed_csv = seed_results / "target_results.csv"
            per_seed_json = seed_results / "summary.json"
            if not per_seed_csv.is_file() or not per_seed_json.is_file():
                raise RuntimeError(f"per-seed target summary is missing for seed {seed}")
            seed_summary = json.loads(resolve_local_file(per_seed_json).read_text())
            if (seed_summary.get("dataset") != dataset
                    or int(seed_summary.get("seed", -1)) != seed
                    or int(seed_summary.get("n_outer_folds", -1)) != len(full_folds)):
                raise RuntimeError(f"per-seed summary is incomplete or mismatched: {per_seed_json}")
            seed_rows = _read_csv_rows(per_seed_csv)
            if len(seed_rows) != len(full_folds) * 2:
                raise RuntimeError(f"per-seed target results are incomplete: {per_seed_csv}")
            expected_seed_keys = {(fold + 1, condition)
                                  for fold in full_folds
                                  for condition in expected_conditions}
            seed_keys = {(int(row["target_subject"]), row["condition"])
                         for row in seed_rows}
            aggregate_seed_rows = [row for row in aggregate_rows
                                   if int(row["seed"]) == seed]
            if seed_keys != expected_seed_keys or seed_rows != aggregate_seed_rows:
                raise RuntimeError(
                    f"per-seed target results disagree with aggregate: {per_seed_csv}")
            for label, candidate_id in expected_candidates.items():
                prediction_path = (seed_results / "target_predictions" /
                                   f"target_{fold + 1:02d}_{label}.npz")
                if not prediction_path.is_file():
                    raise RuntimeError(f"target prediction is missing: {prediction_path}")
                context = contexts[fold]
                target = context["split"]["test"]
                with np.load(resolve_local_file(prediction_path), allow_pickle=False) as saved:
                    probabilities = np.asarray(saved["probabilities"], dtype=np.float64)
                    if (saved["selection_sha256"].item() != selection_sha256
                            or saved["candidate_id"].item() != candidate_id
                            or not np.array_equal(saved["target_uids"], target["uids"])
                            or not np.array_equal(saved["target_y"], target["y"])
                            or probabilities.shape != (len(target["y"]), context["num_classes"])
                            or not np.isfinite(probabilities).all()
                            or not np.allclose(probabilities.sum(axis=1), 1.0, atol=1e-5)):
                        raise RuntimeError(f"target prediction failed provenance checks: {prediction_path}")
                    metrics = json.loads(saved["metrics_json"].item())
                    if (metrics.get("dataset") != dataset
                            or int(metrics.get("seed", -1)) != seed
                            or int(metrics.get("target_subject", -1)) != fold + 1
                            or metrics.get("condition") != ("TUNED_BY_FEEDBACK"
                                if label == "tuned_by_feedback"
                                else "FIXED_KD_LAMBDA_0P5_TAU_2")
                            or metrics.get("candidate_evaluated") != candidate_id):
                        raise RuntimeError(f"target metric provenance mismatch: {prediction_path}")

    # Lock every seed/fold while validating and removing checkpoints. The
    # runner's training path uses the same lock locations.
    import fcntl
    locks = []
    try:
        lock_requests = []
        for seed in configured_seeds:
            seed_results, _seed_cache, _seed_weights = _seed_roots(raw, seed)
            for fold in full_folds:
                fold_key = contexts[fold]["old_paths"]["key"]
                lock_requests.append((str(seed_results / ".fold_locks" / fold_key),
                                     seed_results, fold_key))
        for lock_name, seed_results, fold_key in sorted(lock_requests):
            try:
                locks.append(trainer._lock_fold(seed_results / ".fold_locks" / fold_key))
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"active training lock for seed/fold {lock_name}; refusing checkpoint cleanup") from exc

        marker_path = out_root / "student_checkpoint_cleanup.json"
        previous_entries = []
        if marker_path.is_file():
            previous = json.loads(resolve_local_file(marker_path).read_text())
            expected_marker = {
                "protocol_id": PROTOCOL_ID, "dataset": dataset,
                "config_sha256": expected_config_hash,
                "seeds": sorted(configured_seeds), "folds": full_folds,
            }
            for key, value in expected_marker.items():
                if previous.get(key) != value:
                    raise RuntimeError(f"cleanup marker belongs to another run: {marker_path}")
            previous_entries = list(previous.get("removed_files", []))
        previously_removed = {(entry["root"], entry["path"])
                              for entry in previous_entries}

        deletion_plan = []
        for seed in configured_seeds:
            seed_results, _seed_cache, seed_weights = _seed_roots(raw, seed)
            for fold in full_folds:
                context = contexts[fold]
                selection_row = selected_by_fold[fold]
                needed_ids = ([item["id"] for item in raw["candidates"]]
                              if seed == TUNING_SEED else
                              list(dict.fromkeys((selection_row["candidate"], BASELINE_ID))))
                warmup_hashes = set()
                for candidate_id in needed_ids:
                    candidate = candidate_by_id[candidate_id]
                    cell = (seed_results / "candidates" / candidate_id / "folds"
                            / context["old_paths"]["key"] / CONDITION)
                    manifest_path = cell / "manifest.json"
                    if not manifest_path.is_file():
                        raise RuntimeError(f"completed candidate manifest is missing: {manifest_path}")
                    manifest = json.loads(resolve_local_file(manifest_path).read_text())
                    expected_manifest = {
                        "status": "complete", "condition": CONDITION,
                        "target_subject_id": fold + 1,
                        "feedback_subject_id": context["feedback"] + 1,
                        "student_seed": seed, "final_epoch": 100,
                        "lam_kd": float(candidate["lambda_kd"]),
                        "temperature": float(candidate["temperature"]),
                        "train_uid_sha256": trainer.protocol.hash_uids(
                            context["split"]["train"]["uids"]),
                        "resolved_config_sha256": base_resolved["resolved_config_sha256"],
                    }
                    for key, value in expected_manifest.items():
                        if manifest.get(key) != value:
                            raise RuntimeError(
                                f"candidate manifest mismatch for {key}: {manifest_path}")
                    warmup_hashes.add(manifest.get("warmup_state_sha256"))
                    checkpoint = cell / "checkpoint_final.pt"
                    checkpoint_key = ("results", str(checkpoint.relative_to(seed_results)))
                    if checkpoint.is_symlink():
                        raise RuntimeError(f"refusing to remove symlink checkpoint: {checkpoint}")
                    if checkpoint.is_file():
                        try:
                            checkpoint.parent.resolve().relative_to(seed_results.resolve())
                        except ValueError as exc:
                            raise RuntimeError(f"checkpoint escapes its protocol root: {checkpoint}") from exc
                        saved = torch.load(resolve_local_file(checkpoint), map_location="cpu")
                        if (saved.get("condition") != CONDITION
                                or int(saved.get("final_epoch", -1)) != 100
                                or int(saved.get("student_seed", -1)) != seed
                                or float(saved.get("lam_kd", -1)) != float(candidate["lambda_kd"])
                                or float(saved.get("temperature", -1)) != float(candidate["temperature"])
                                or saved.get("run_fingerprint") != manifest.get("run_fingerprint")
                                or saved.get("final_model_sha256") != manifest.get("final_model_sha256")
                                or trainer.state_hash(saved.get("model", {}))
                                != manifest.get("final_model_sha256")):
                            raise RuntimeError(f"student checkpoint disagrees with manifest: {checkpoint}")
                        deletion_plan.append(("results", seed_results, checkpoint))
                    elif checkpoint_key not in previously_removed:
                        raise RuntimeError(f"student checkpoint is unexpectedly missing: {checkpoint}")

                if len(warmup_hashes) != 1 or None in warmup_hashes:
                    raise RuntimeError(f"candidate warm-up provenance disagrees for seed {seed}, fold {fold + 1}")
                warmup_path = (seed_weights / "shared_warmups"
                               / context["old_paths"]["key"] / "warmup_epoch10.pt")
                warmup_key = ("weights", str(warmup_path.relative_to(seed_weights)))
                if warmup_path.is_symlink():
                    raise RuntimeError(f"refusing to remove symlink warm-up checkpoint: {warmup_path}")
                if warmup_path.is_file():
                    try:
                        warmup_path.parent.resolve().relative_to(seed_weights.resolve())
                    except ValueError as exc:
                        raise RuntimeError(f"warm-up checkpoint escapes its protocol root: {warmup_path}") from exc
                    warmup_state = torch.load(resolve_local_file(warmup_path), map_location="cpu")
                    if (int(warmup_state.get("epoch", -1)) != 10
                            or int(warmup_state.get("seed", -1)) != seed
                            or warmup_state.get("train_uid_sha256")
                            != trainer.protocol.hash_uids(context["split"]["train"]["uids"])
                            or warmup_state.get("resolved_config_sha256")
                            != base_resolved["resolved_config_sha256"]
                            or warmup_state.get("warmup_state_sha256")
                            != next(iter(warmup_hashes))
                            or trainer.state_hash(warmup_state.get("model", {}))
                            != next(iter(warmup_hashes))):
                        raise RuntimeError(f"warm-up checkpoint provenance mismatch: {warmup_path}")
                    deletion_plan.append(("weights", seed_weights, warmup_path))
                elif warmup_key not in previously_removed:
                    raise RuntimeError(f"warm-up checkpoint is unexpectedly missing: {warmup_path}")

        new_entries = []
        for root_kind, root, path in deletion_plan:
            new_entries.append({
                "root": root_kind,
                "path": str(path.relative_to(root)),
                "sha256": trainer.protocol.sha256_file(path),
                "size_bytes": int(path.stat().st_size),
            })
        all_entries = {(entry["root"], entry["path"]): entry
                       for entry in previous_entries}
        all_entries.update({(entry["root"], entry["path"]): entry for entry in new_entries})
        marker = {
            "protocol_id": PROTOCOL_ID, "dataset": dataset,
            "config_sha256": expected_config_hash,
            "seeds": sorted(configured_seeds), "folds": full_folds,
            "status": "in_progress", "cleanup_scope": [
                "student checkpoint_final.pt", "shared warmup_epoch10.pt"],
            "removed_files": list(all_entries.values()),
            "preserved": [
                "Teacher checkpoints and targets", "model-input and feature caches",
                "per-epoch candidate prediction trajectories", "selection and manifests",
                "target predictions", "metrics, summaries, and provenance"],
        }
        trainer.protocol.atomic_json(marker_path, marker)
        for _root_kind, _root, path in deletion_plan:
            path.unlink()
        marker["status"] = "complete"
        marker["removed_in_this_pass"] = len(deletion_plan)
        trainer.protocol.atomic_json(marker_path, marker)
        print(f"[checkpoint-cleanup-complete] {dataset} seeds={len(configured_seeds)} "
              f"folds={len(full_folds)} removed={len(deletion_plan)} "
              f"record={marker_path}", flush=True)
    finally:
        for handle in reversed(locks):
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
            handle.close()


def main():
    args = parse_args()
    raw = _load_config(args.config)
    datasets = list(DATASET_NAMES if args.datasets is None else args.datasets)
    if not datasets or len(set(datasets)) != len(datasets):
        raise ValueError("--datasets must be non-empty and unique")
    seeds = list(raw["seeds"] if args.seeds is None else args.seeds)
    if not seeds or len(set(seeds)) != len(seeds) or any(seed not in raw["seeds"] for seed in seeds):
        raise ValueError(f"--seeds must be unique values from {raw['seeds']}")
    # FP32 on CPU preserves the established student-training execution path.
    device = torch.device("cpu")
    for dataset in datasets:
        run = dict(raw, _active_dataset=dataset, _selected_seeds=seeds)
        n_subjects = int(raw["datasets"][dataset]["subjects"])
        folds = list(range(n_subjects)) if args.folds is None else list(args.folds)
        if (not folds or len(set(folds)) != len(folds)
                or any(fold < 0 or fold >= n_subjects for fold in folds)):
            raise ValueError(f"{dataset}: --folds must be unique indices in [0,{n_subjects - 1}]")
        if args.stage in ("select", "replicate", "evaluate", "all") \
                and sorted(folds) != list(range(n_subjects)):
            raise ValueError(f"{args.stage} requires all {n_subjects} folds for {dataset}")
        roots = _roots(run)
        if args.stage != "preflight":
            for root in roots:
                root.mkdir(parents=True, exist_ok=True)
        run_identity = {
            "protocol_id": PROTOCOL_ID, "dataset": dataset,
            "config_sha256": _config_hash(run),
            "device": str(device), "configured_seeds": raw["seeds"],
            "tuning_seed": TUNING_SEED,
            "total_epochs": int(raw["total_epochs"]),
            "warmup_epochs": int(raw["warmup_epochs"]),
            "candidates": raw["candidates"],
            "teacher_policy": raw["teacher_source"]["policy"],
            "target_evaluation_policy": "after source-feedback selection is frozen and selected student seeds complete",
            "git": trainer.git_snapshot(),
        }
        identity_path = roots[0] / "run_identity.json"
        if args.stage != "preflight":
            if identity_path.is_file():
                previous = json.loads(resolve_local_file(identity_path).read_text())
                if previous.get("config_sha256") != run_identity["config_sha256"]:
                    raise RuntimeError(f"output root belongs to another tuning config: {identity_path}")
            else:
                trainer.protocol.atomic_json(identity_path, run_identity)
        base_resolved, spec, snapshot, source = _load_setup(run, device)
        if args.stage == "preflight":
            for fold in folds:
                context = _fold_info(run, base_resolved, source, fold, roots,
                                     create_paths=False)
                print(f"[preflight-ok] {dataset} target=S{fold + 1:02d} "
                      f"feedback=S{context['feedback'] + 1:02d} "
                      f"train_trials={len(context['split']['train']['y'])} "
                      f"feedback_trials={len(context['split']['feedback']['y'])} "
                      f"target_trials={context['split']['test']['n_trials']}", flush=True)
            continue

        if args.stage in ("tune", "all"):
            tuning_roots = _seed_roots(run, TUNING_SEED)
            for fold in folds:
                context = _fold_info(run, base_resolved, source, fold, roots,
                                     create_paths=True)
                _ensure_teacher(context, base_resolved, spec, device)
                shared_paths = _candidate_paths(context, raw["candidates"][0], tuning_roots)
                adapter, arrays = trainer._load_or_make_student_inputs(
                    shared_paths, context["split"], base_resolved, device)
                context["train_data"] = {"adapter": adapter, "arrays": arrays}
                for candidate in raw["candidates"]:
                    _train_candidate_fold(context, candidate, base_resolved, device,
                                          tuning_roots, seed=TUNING_SEED,
                                          resume=args.resume, raw=run)
                del context, adapter, arrays, shared_paths
                gc.collect()
        if args.stage in ("select", "all"):
            selection = _select(run, source, folds, base_resolved,
                                _seed_roots(run, TUNING_SEED))
        elif args.stage in ("replicate", "evaluate"):
            selection = _load_selection(run)
        else:
            selection = None
        if args.stage in ("replicate", "all"):
            if selection is None:
                selection = _load_selection(run)
            _replicate_selected(run, source, folds, base_resolved, spec, device,
                                resume=args.resume, selection=selection)
        if args.stage in ("evaluate", "all"):
            if selection is None:
                selection = _load_selection(run)
            summary = _evaluate(run, source, folds, base_resolved, device, selection)
            print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
