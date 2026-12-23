"""Prediction and metric helpers for the retained warmup-KD tuner."""
from __future__ import annotations

import copy
import json

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             cohen_kappa_score, confusion_matrix)

from experiments.distill import warmup_kd_engine as trainer
from experiments.distill import warmup_kd_protocol as protocol
from experiments.finetune import run_loso_five_datasets as canonical
from experiments.storage import require_external_output, resolve_local_file
from models import get_adapter


def _make_fold_paths(old_paths, out_root, cache_root, weight_root):
    key = old_paths["key"]
    paths = dict(old_paths)
    paths["results"] = require_external_output(out_root / "folds" / key)
    paths["cache"] = require_external_output(cache_root / "folds" / key)
    paths["weights"] = require_external_output(weight_root / "folds" / key)
    for name in ("results", "cache", "weights"):
        paths[name].mkdir(parents=True, exist_ok=True)
    return paths


def _student_probabilities(adapter, model, x, device, batch_size=64):
    """Evaluate on a model copy while preserving the live state and RNG."""
    x = np.asarray(x, dtype=np.float32)
    before_rng = trainer.rng_state(device)
    before_model = trainer.state_hash(model.state_dict())
    # IFNet's constrained linear layer projects fc.weight.data in forward().
    evaluation_model = copy.deepcopy(model)
    parts = []
    try:
        evaluation_model.eval()
        with trainer.preserve_torch_rng(device), torch.inference_mode():
            for start in range(0, len(x), int(batch_size)):
                xb = torch.as_tensor(x[start:start + batch_size], dtype=torch.float32,
                                     device=device)
                _, logits = adapter.forward(evaluation_model, xb)
                parts.append(F.softmax(logits.float(), dim=1).cpu().numpy())
    finally:
        trainer.restore_rng(before_rng, device)
        del evaluation_model
    if trainer.state_hash(model.state_dict()) != before_model:
        raise RuntimeError("eval prediction changed the live Student model state")
    after_rng = trainer.rng_state(device)
    if before_rng["python"] != after_rng["python"]:
        raise RuntimeError("eval prediction changed Python RNG state")
    if (before_rng["numpy"][0] != after_rng["numpy"][0]
            or not np.array_equal(before_rng["numpy"][1], after_rng["numpy"][1])
            or before_rng["numpy"][2:] != after_rng["numpy"][2:]):
        raise RuntimeError("eval prediction changed NumPy RNG state")
    if not torch.equal(before_rng["torch_cpu"], after_rng["torch_cpu"]):
        raise RuntimeError("eval prediction changed the Student CPU RNG stream")
    if (device.type == "cuda"
            and not torch.equal(before_rng["torch_cuda"], after_rng["torch_cuda"])):
        raise RuntimeError("eval prediction changed the Student CUDA RNG stream")
    output = np.concatenate(parts).astype(np.float32) if parts else np.empty((0, 0),
                                                                           dtype=np.float32)
    if (output.ndim != 2 or output.shape[0] != len(x) or output.shape[1] < 2
            or not np.isfinite(output).all()):
        raise RuntimeError("eval prediction has invalid shape or non-finite values")
    return output


def _capture_student_epoch(paths, epoch, adapter, model, train_data, split, device,
                           *, condition=None):
    train_prob = _student_probabilities(
        adapter, model, train_data["arrays"]["train_x"], device)
    feedback_prob = _student_probabilities(
        adapter, model, train_data["arrays"]["feedback_x"], device)
    if condition is None:
        destination = paths["results"] / "shared_warmup" / f"epoch_{epoch:03d}.npz"
    else:
        destination = (paths["results"] / condition / "prediction_dynamics"
                       / f"epoch_{epoch:03d}.npz")
    protocol.atomic_npz(
        destination, epoch=np.asarray(epoch, dtype=np.int32),
        train_uids=np.asarray(split["train"]["uids"], dtype=np.int64),
        train_y=np.asarray(split["train"]["y"], dtype=np.int64),
        train_subjects=np.asarray(split["train"]["subjects"], dtype=np.int64),
        train_probabilities=train_prob,
        feedback_uids=np.asarray(split["feedback"]["uids"], dtype=np.int64),
        feedback_y=np.asarray(split["feedback"]["y"], dtype=np.int64),
        feedback_subjects=np.asarray(split["feedback"]["subjects"], dtype=np.int64),
        feedback_probabilities=feedback_prob,
    )


def _teacher_probabilities(old_paths, split, teacher_cache, teacher_bundle,
                           resolved, device, output_dir):
    provenance = teacher_bundle[1]
    expected_train = sorted(np.unique(
        split["train"]["subjects"]).astype(int).tolist())
    expected_feedback = int(np.unique(split["feedback"]["subjects"])[0]) + 1
    expected_target = int(np.unique(split["test"]["subjects"])[0]) + 1
    checks = {
        "train_uid_sha256": protocol.hash_uids(split["train"]["uids"]),
        "train_subject_ids": expected_train,
        "feedback_subject_id": expected_feedback,
        "target_subject_id": expected_target,
    }
    for key, expected in checks.items():
        if provenance.get(key) != expected:
            raise RuntimeError(f"Teacher provenance mismatch for {key}: "
                               f"{provenance.get(key)!r} != {expected!r}")
    adapter = get_adapter("mirepnet", device=device, **resolved["teacher_config"])
    model = adapter.build(int(resolved.get("num_classes", 2)))
    model.load_state_dict(teacher_bundle[2]["model"], strict=True)
    model.eval()
    model.requires_grad_(False)
    before = trainer.state_hash(model.state_dict())
    feedback_raw = canonical._prepare_mirepnet(
        split["feedback"]["x"], split["feedback"]["subjects"], adapter)
    feedback_x = adapter.preprocess(feedback_raw).cpu().numpy().astype(np.float32)
    feedback_prob = _student_probabilities(adapter, model, feedback_x, device)
    train_prob = F.softmax(torch.as_tensor(
        teacher_cache["logits"], dtype=torch.float32), dim=1).numpy()
    if trainer.state_hash(model.state_dict()) != before:
        raise RuntimeError("frozen Teacher parameters or BatchNorm buffers changed")
    if any(parameter.grad is not None for parameter in model.parameters()):
        raise RuntimeError("frozen Teacher unexpectedly accumulated gradients")
    output = output_dir / "teacher_predictions.npz"
    protocol.atomic_npz(
        output,
        train_uids=np.asarray(split["train"]["uids"], dtype=np.int64),
        train_y=np.asarray(split["train"]["y"], dtype=np.int64),
        train_subjects=np.asarray(split["train"]["subjects"], dtype=np.int64),
        train_probabilities=np.asarray(train_prob, dtype=np.float32),
        feedback_uids=np.asarray(split["feedback"]["uids"], dtype=np.int64),
        feedback_y=np.asarray(split["feedback"]["y"], dtype=np.int64),
        feedback_subjects=np.asarray(split["feedback"]["subjects"], dtype=np.int64),
        feedback_probabilities=feedback_prob,
        teacher_checkpoint_sha256=np.asarray(protocol.sha256_file(
            old_paths["weights"] / "teacher_final.pt")),
        provenance_json=np.asarray(json.dumps(provenance, sort_keys=True)),
    )
    return output


def _metric_row(y, probabilities, *, fold, role, condition, subject_id):
    prediction = np.asarray(probabilities).argmax(axis=1)
    y = np.asarray(y, dtype=np.int64)
    num_classes = int(np.asarray(probabilities).shape[1])
    counts = np.bincount(prediction, minlength=num_classes)
    return {
        "target_fold": int(fold) + 1, "data_role": role,
        "subject_id": int(subject_id) if isinstance(subject_id, (int, np.integer))
        else str(subject_id),
        "condition": condition, "n_samples": int(len(y)),
        "accuracy": float(accuracy_score(y, prediction)),
        "balanced_accuracy": float(balanced_accuracy_score(y, prediction)),
        "kappa": float(cohen_kappa_score(y, prediction)),
        **{f"prediction_count_class_{index}": int(counts[index])
           for index in range(num_classes)},
        "collapse": bool(np.count_nonzero(counts) == 1),
        "confusion_matrix": confusion_matrix(
            y, prediction, labels=np.arange(num_classes)).tolist(),
    }
