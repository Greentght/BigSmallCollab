"""Distill fold-trained NeuroGPT encoder teachers into IFNet in LOSO.

Each queue cell trains the NeuroGPT teacher on source subjects only, caches its
source-train logits under artifact-loso, then trains and evaluates IFNet with
vanilla CE + logits KD. Target subjects are loaded for prediction only after
both source-side training stages finish.
"""
from __future__ import annotations

import os

for _name in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "TORCH_NUM_THREADS", "TORCH_NUM_INTEROP_THREADS",
):
    os.environ[_name] = "1"

import argparse
import csv
from dataclasses import replace
import fcntl
import hashlib
import json
import math
import random
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import torch
import torch.nn as nn
import yaml
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

torch.set_num_threads(1)

import config
from collab.distill import distill_student
from data import loso_source
from data.loso_source import load_dataset_subjects
from experiments.distill import loso_target_cache
from experiments.distill.loso_target_cache import load_or_prepare_loso_dataset
from experiments.finetune import run_neurogpt_loso as neurogpt_loso
from experiments.storage import (
    LOSO_CACHE_ROOT,
    PROJECT_DATA_ROOT,
    REPORTS_ROOT,
    require_external_output,
    require_report_output,
    resolve_local_file,
)
from models import get_adapter

DEFAULT_CONFIG = PROJECT_ROOT / "configs/experiments/loso/neurogpt_ifnet_kd_loso.yaml"
DEFAULT_NG_CONFIG = PROJECT_ROOT / "configs/experiments/loso/neurogpt.yaml"
ARTIFACT_ROOT = PROJECT_DATA_ROOT / "results/neurogpt_ifnet_kd_loso"
WEIGHT_ROOT = PROJECT_DATA_ROOT / "weights/neurogpt_ifnet_kd_loso"
TEACHER_CACHE_ROOT = LOSO_CACHE_ROOT / "teacher_targets"
DATASETS = ("BNCI2014004", "BNCI2014001", "BNCI2014001-4", "BNCI2015001", "AlexMI")
SEEDS = (666, 667, 668)


def _file_sha(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(resolve_local_file(path)).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _array_sha(value) -> str:
    array = np.ascontiguousarray(value)
    digest = hashlib.sha256()
    digest.update(str(array.dtype).encode())
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def _json_sha(value) -> str:
    return hashlib.sha256(json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        default=str, allow_nan=False).encode()).hexdigest()


def _implementation_sha() -> str:
    files = (
        Path(__file__).resolve(),
        PROJECT_ROOT / "experiments/finetune/run_neurogpt_loso.py",
        PROJECT_ROOT / "models/neurogpt/neurogpt.py",
        PROJECT_ROOT / "models/neurogpt/adapter.py",
        PROJECT_ROOT / "models/ifnet/adapter.py",
        PROJECT_ROOT / "collab/distill.py",
        PROJECT_ROOT / "data/loso_source.py",
    )
    return _json_sha({str(path.relative_to(PROJECT_ROOT)): _file_sha(path)
                      for path in files})


def _atomic_json(path: Path, value: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                                    sort_keys=True, default=str) + "\n")
    os.replace(temporary, path)


def _atomic_npz(path: Path, **arrays):
    path.parent.mkdir(parents=True, exist_ok=True)
    require_external_output(path)
    temporary = require_external_output(path.with_name(path.name + f".{os.getpid()}.tmp"))
    try:
        with temporary.open("wb") as stream:
            np.savez_compressed(stream, **arrays)
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def _device(args):
    if args.device:
        return torch.device(args.device)
    if args.gpu is not None:
        if not torch.cuda.is_available() or args.gpu >= torch.cuda.device_count():
            raise RuntimeError(f"requested GPU {args.gpu} is unavailable")
        torch.cuda.set_device(args.gpu)
        return torch.device(f"cuda:{args.gpu}")
    return torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def _read_configs(config_path: Path, dataset: str):
    exp = yaml.safe_load(Path(resolve_local_file(config_path)).read_text())
    if exp.get("teacher") != "neurogpt" or exp.get("student") != "ifnet":
        raise ValueError("this runner is fixed to NeuroGPT -> IFNet")
    if dataset not in exp.get("datasets", []):
        raise ValueError(f"{dataset} is not enabled in {config_path}")
    ng_path = PROJECT_ROOT / exp.get("teacher_config", DEFAULT_NG_CONFIG.relative_to(PROJECT_ROOT))
    ng_cfg = yaml.safe_load(ng_path.read_text())
    model_yaml = PROJECT_ROOT / exp["teacher_model_config"]
    ng_model_cfg = yaml.safe_load(model_yaml.read_text())
    student_model_yaml = PROJECT_ROOT / exp["student_model_config"]
    student_cfg_raw = yaml.safe_load(student_model_yaml.read_text())
    dcfg = config.load_dataset_config(dataset)
    if dataset != "AlexMI":
        loso_cfg = config.load_loso_dataset_config(dataset)
        if Path(loso_cfg["source_directory"]).name != "wide_fre_band":
            raise RuntimeError(f"{dataset}: LOSO source is not wide_fre_band")
    return exp, ng_cfg, ng_model_cfg, student_cfg_raw, dcfg, ng_path, model_yaml, student_model_yaml


def _teacher_identity(dataset, fold, seed, source, exp, ng_cfg, ng_model_cfg,
                      adapter_cfg, weight_sha, steps, config_sha, model_sha,
                      dataset_sha):
    return {
        "dataset": dataset,
        "protocol": "LOSO",
        "fold_index_base": 0,
        "test_subject_zero_based": int(fold),
        "seed": int(seed),
        "train_uids_sha256": _array_sha(np.asarray(source.trial_uid, dtype=str)),
        "train_sample_uid_sha256": _array_sha(np.asarray(source.sample_uid, dtype=np.int64)),
        "train_labels_sha256": _array_sha(np.asarray(source.y, dtype=np.int64)),
        "source_manifest_sha256": source.source_manifest_sha256,
        "source_identity": source.identity,
        "input_shape": list(np.asarray(source.x).shape[1:]),
        "class_mapping": source.class_mapping,
        "teacher_experiment_config_sha256": config_sha,
        "teacher_model_config_sha256": model_sha,
        "dataset_config_sha256": dataset_sha,
        "teacher_training_config": dict(exp["training"]),
        "teacher_model_config": ng_model_cfg,
        "adapter_config": adapter_cfg,
        "pretrained_checkpoint_sha256": weight_sha,
        "max_steps": int(steps),
        "normalization": "per_trial_per_channel_zscore_over_1000_timepoints",
        "target_policy": "source_train_logits_only; held_out_target_not_used_for_teacher_training_or_KD",
        "teacher_implementation_sha256": neurogpt_loso._implementation_hash(),
    }


def _teacher_cache_paths(dataset, seed, fold):
    cell = (TEACHER_CACHE_ROOT / dataset / "neurogpt_loso_kd"
            / f"seed_{int(seed)}" / f"subject_{int(fold) + 1:02d}")
    cell = require_external_output(cell)
    return cell, cell / "teacher_targets.npz", cell / "manifest.json", cell / ".lock"


def _load_teacher_cache(dataset, seed, fold, identity):
    cell, archive_path, manifest_path, lock_path = _teacher_cache_paths(dataset, seed, fold)
    if not archive_path.is_file() or not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text())
        if manifest.get("teacher_identity_sha256") != _json_sha(identity):
            print(f"[teacher-cache] mismatch; will regenerate {dataset}/S{fold + 1:02d}/seed={seed}",
                  flush=True)
            return None
        if manifest.get("artifact_sha256") != _file_sha(archive_path):
            print(f"[teacher-cache] artifact checksum mismatch; will regenerate {dataset}/S{fold + 1:02d}/seed={seed}",
                  flush=True)
            return None
        with np.load(archive_path, allow_pickle=False) as data:
            result = {key: np.asarray(data[key]) for key in data.files}
        expected_uids = np.asarray(identity["train_uids_sha256"])
        del expected_uids
        if (len(result.get("trial_uid", [])) != len(result.get("y", []))
                or len(result.get("logits", [])) != len(result.get("y", []))
                or len(result.get("features", [])) != len(result.get("y", []))
                or _array_sha(result["trial_uid"].astype(str)) != manifest.get("train_uids_sha256")
                or _array_sha(result["y"].astype(np.int64)) != manifest.get("train_labels_sha256")
                or not np.isfinite(result["logits"]).all()
                or not np.isfinite(result["features"]).all()):
            raise ValueError("cache arrays do not match their manifest")
        return result, manifest, archive_path, manifest_path
    except Exception as exc:
        print(f"[teacher-cache] invalid cache ({type(exc).__name__}: {exc}); will regenerate "
              f"{dataset}/S{fold + 1:02d}/seed={seed}", flush=True)
        return None


def _save_teacher_cache(dataset, seed, fold, identity, identity_sha, source,
                        logits, features, checkpoint_sha):
    cell, archive_path, manifest_path, lock_path = _teacher_cache_paths(dataset, seed, fold)
    cell.mkdir(parents=True, exist_ok=True)
    require_external_output(lock_path)
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        _atomic_npz(archive_path,
                    trial_uid=np.asarray(source.trial_uid, dtype=str),
                    sample_uid=np.asarray(source.sample_uid, dtype=np.int64),
                    y=np.asarray(source.y, dtype=np.int64),
                    logits=np.asarray(logits, dtype=np.float32),
                    features=np.asarray(features, dtype=np.float32))
        manifest = {
            "status": "complete",
            "cache_kind": "neurogpt_loso_kd_source_train_targets",
            "dataset": dataset, "teacher": "neurogpt", "seed": int(seed),
            "fold_zero_based": int(fold), "test_subject": int(fold) + 1,
            "source_manifest_sha256": source.source_manifest_sha256,
            "source_identity": source.identity,
            "train_uids_sha256": _array_sha(np.asarray(source.trial_uid, dtype=str)),
            "train_sample_uid_sha256": _array_sha(np.asarray(source.sample_uid, dtype=np.int64)),
            "train_labels_sha256": _array_sha(np.asarray(source.y, dtype=np.int64)),
            "teacher_identity": identity,
            "teacher_identity_sha256": identity_sha,
            "teacher_checkpoint_sha256": checkpoint_sha,
            "target_data_policy": "source_train_only_no_target_logits_or_labels",
            "artifact_path": str(archive_path),
            "artifact_sha256": _file_sha(archive_path),
            "n_train": int(len(source.y)),
            "num_classes": int(len(source.class_mapping)),
            "features_shape": list(features.shape),
            "logits_shape": list(logits.shape),
        }
        _atomic_json(manifest_path, manifest)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    return {"trial_uid": np.asarray(source.trial_uid, dtype=str),
            "sample_uid": np.asarray(source.sample_uid, dtype=np.int64),
            "y": np.asarray(source.y, dtype=np.int64),
            "logits": np.asarray(logits, dtype=np.float32),
            "features": np.asarray(features, dtype=np.float32)}, manifest, archive_path, manifest_path


def _model_state_sha(model):
    digest = hashlib.sha256()
    for name, tensor in sorted(model.state_dict().items()):
        array = tensor.detach().cpu().contiguous().numpy()
        digest.update(name.encode())
        digest.update(str(array.dtype).encode())
        digest.update(json.dumps(list(array.shape)).encode())
        digest.update(array.tobytes())
    return digest.hexdigest()


def _train_teacher(dataset, fold, seed, source, exp, ng_cfg, ng_model_cfg,
                   teacher_adapter, teacher_adapter_cfg, teacher_identity,
                   training_steps, device, checkpoint_path, progress_path,
                   stop_file, *, smoke=False, resume=True):
    train_x = np.asarray(source.x, dtype=np.float32)
    train_y = np.asarray(source.y, dtype=np.int64)
    x_train = teacher_adapter.preprocess(train_x)
    y_tensor = torch.as_tensor(train_y, dtype=torch.long)
    tcfg = dict(exp["training"])
    tcfg["max_steps"] = int(training_steps)
    _set_seed = neurogpt_loso._set_seed
    _set_seed(seed)
    model = teacher_adapter.build(len(source.class_mapping))
    if not teacher_adapter.pretrained_report or int(
            teacher_adapter.pretrained_report.get("loaded_encoder_tensors", 0)) < 1:
        raise RuntimeError("official NeuroGPT encoder weights were not loaded")
    schedule = neurogpt_loso._BatchSchedule(len(y_tensor), int(tcfg["batch_size"]), seed)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(tcfg["learning_rate"]),
        betas=tuple(float(x) for x in tcfg["betas"]), eps=float(tcfg["epsilon"]),
        weight_decay=float(tcfg["weight_decay"]), foreach=False, fused=False)
    identity = {
        "teacher_identity_sha256": _json_sha(teacher_identity),
        "teacher_identity": teacher_identity,
        "training_steps": int(training_steps),
        "optimizer": "AdamW",
        "training_config": tcfg,
    }
    first_step = 0
    if not smoke and resume and checkpoint_path.is_file():
        first_step = neurogpt_loso._restore_training_state(
            checkpoint_path, model=model, optimizer=optimizer, schedule=schedule,
            identity=identity, device=device)
        print(f"[resume] teacher {dataset} S{fold + 1:02d} seed={seed} next_step={first_step}",
              flush=True)
    elif not smoke and checkpoint_path.exists():
        raise RuntimeError(f"teacher resume state exists but resume is disabled: {checkpoint_path}")
    criterion = nn.CrossEntropyLoss()
    model.train()
    started = time.time()
    completed = first_step
    running_loss = 0.0
    checkpoint_interval = int(tcfg.get("checkpoint_interval_steps", 500))
    for step in range(first_step, training_steps):
        if stop_file and Path(stop_file).exists() and not smoke:
            neurogpt_loso._save_training_state(
                checkpoint_path, model=model, optimizer=optimizer,
                next_step=step, schedule=schedule, identity=identity, device=device)
            raise InterruptedError("queue stop requested; teacher checkpoint saved")
        indices = schedule.next()
        xb = x_train[indices].to(device)
        yb = y_tensor[indices].to(device)
        lr = neurogpt_loso._lr_at_step(step, tcfg)
        for group in optimizer.param_groups:
            group["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        _, logits = teacher_adapter.forward(model, xb)
        loss = criterion(logits, yb)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"NeuroGPT teacher CE is non-finite at step {step + 1}")
        loss.backward()
        grad_norm = torch.nn.utils.clip_grad_norm_(
            model.parameters(), float(tcfg["gradient_clip_norm"]))
        if not torch.isfinite(torch.as_tensor(grad_norm)):
            raise FloatingPointError(f"NeuroGPT teacher gradient is non-finite at step {step + 1}")
        optimizer.step()
        running_loss += float(loss.detach().cpu())
        completed = step + 1
        if progress_path and (completed % 100 == 0 or completed == training_steps):
            _atomic_json(Path(progress_path), {
                "status": "running", "phase": "neurogpt_teacher",
                "dataset": dataset, "fold": int(fold), "seed": int(seed),
                "step": completed, "steps": int(training_steps),
                "last_loss": float(loss.detach().cpu()),
                "mean_loss_since_start": running_loss / max(1, completed - first_step),
                "elapsed_sec": round(time.time() - started, 2),
                "total_cells": 1, "records": [],
            })
        if not smoke and (completed % checkpoint_interval == 0 or completed == training_steps):
            neurogpt_loso._save_training_state(
                checkpoint_path, model=model, optimizer=optimizer,
                next_step=completed, schedule=schedule, identity=identity, device=device)
        if completed % 1000 == 0 or completed == training_steps:
            print(f"[teacher] {dataset} S{fold + 1:02d} seed={seed} "
                  f"step={completed}/{training_steps} loss={float(loss):.5f}", flush=True)
    if smoke:
        if not all(p.grad is None or bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
            raise FloatingPointError("non-finite NeuroGPT teacher gradients in smoke")
    return model, _model_state_sha(model), round(time.time() - started, 3), float(loss.detach().cpu())


def _teacher_targets_for_cell(dataset, fold, seed, source, exp, ng_cfg, ng_model_cfg,
                              teacher_adapter, teacher_adapter_cfg, teacher_identity,
                              training_steps, device, checkpoint_path, progress_path,
                              stop_file, *, smoke=False, resume=True):
    identity_sha = _json_sha(teacher_identity)
    if not smoke:
        cached = _load_teacher_cache(dataset, seed, fold, teacher_identity)
        if cached is not None:
            arrays, manifest, artifact, manifest_path = cached
            print(f"[teacher-cache] reuse {dataset}/S{fold + 1:02d}/seed={seed} "
                  f"identity={identity_sha[:12]}", flush=True)
            checkpoint_path.unlink(missing_ok=True)
            return arrays, manifest, artifact, manifest_path, 0.0, "reused"
        print(f"[teacher-cache] missing or mismatched; train/export NeuroGPT teacher "
              f"{dataset}/S{fold + 1:02d}/seed={seed}", flush=True)
    model, model_sha, elapsed, last_loss = _train_teacher(
        dataset, fold, seed, source, exp, ng_cfg, ng_model_cfg,
        teacher_adapter, teacher_adapter_cfg, teacher_identity,
        training_steps, device, checkpoint_path, progress_path, stop_file,
        smoke=smoke, resume=resume)
    model.eval()
    x_eval = teacher_adapter.preprocess(np.asarray(source.x, dtype=np.float32))
    feature_parts, logit_parts = [], []
    batch_size = int(exp["training"]["batch_size"])
    with torch.inference_mode():
        for start in range(0, len(source.y), batch_size):
            xb = x_eval[start:start + batch_size].to(device)
            feature, logits = teacher_adapter.forward(model, xb)
            feature_parts.append(feature.detach().cpu().numpy().astype(np.float32, copy=False))
            logit_parts.append(logits.detach().cpu().numpy().astype(np.float32, copy=False))
    features = np.concatenate(feature_parts, axis=0)
    logits = np.concatenate(logit_parts, axis=0)
    if (not np.isfinite(features).all() or not np.isfinite(logits).all()
            or len(logits) != len(source.y) or logits.shape[1] != len(source.class_mapping)):
        raise ValueError("NeuroGPT teacher target export has invalid values or dimensions")
    if smoke:
        checkpoint_path.unlink(missing_ok=True)
        return ({"trial_uid": np.asarray(source.trial_uid, dtype=str),
                 "sample_uid": np.asarray(source.sample_uid, dtype=np.int64),
                 "y": np.asarray(source.y, dtype=np.int64),
                 "logits": logits, "features": features},
                {"teacher_identity_sha256": identity_sha,
                 "teacher_checkpoint_sha256": model_sha,
                 "cache_kind": "smoke_only"}, None, None, elapsed, "generated_smoke")
    arrays, manifest, artifact, manifest_path = _save_teacher_cache(
        dataset, seed, fold, teacher_identity, identity_sha, source,
        logits, features, model_sha)
    checkpoint_path.unlink(missing_ok=True)
    del model, x_eval
    if device.type == "cuda":
        torch.cuda.empty_cache()
    print(f"[teacher-cache] exported {len(source.y)} source UIDs; "
          f"checkpoint_sha256={model_sha[:16]}", flush=True)
    return arrays, manifest, artifact, manifest_path, elapsed, "generated"


def _smoke_rows(source, seed):
    rng = np.random.RandomState(int(seed))
    selected = []
    subjects = np.asarray(source.subjects, dtype=np.int64)
    labels = np.asarray(source.y, dtype=np.int64)
    per_group = 4
    for cls in sorted(np.unique(labels).tolist()):
        for subject in sorted(np.unique(subjects).tolist()):
            indices = np.flatnonzero((labels == cls) & (subjects == subject))
            if len(indices):
                count = min(per_group, len(indices))
                selected.extend(rng.choice(indices, size=count, replace=False).tolist())
    return np.asarray(sorted(set(selected)), dtype=np.int64)


def _cell_paths(run_id, dataset, fold, seed):
    cell = Path(f"subject_{int(fold) + 1:02d}/seed_{int(seed)}")
    artifact = require_external_output(ARTIFACT_ROOT / run_id / dataset / cell)
    weight = require_external_output(WEIGHT_ROOT / run_id / dataset / cell)
    return artifact, weight / "neurogpt_teacher_training_state.pt"


def _identity_and_models(args, dataset, fold, seed, device, source, student_data,
                          exp, ng_exp, ng_model_cfg, student_cfg_raw,
                          dcfg, config_path, ng_path, ng_model_path,
                          student_model_path):
    weight_path = Path(config.weight_path("neurogpt"))
    official_sha = _file_sha(weight_path)
    expected_official_sha = ng_exp["official_reference"]["weight_sha256"]
    if official_sha != expected_official_sha:
        raise RuntimeError("official NeuroGPT checkpoint SHA-256 differs from the pinned revision")
    source_subjects = sorted(set(range(int(dcfg["num_subjects"]))) - {int(fold)})
    teacher_source = load_dataset_subjects(dataset, source_subjects)
    if (set(np.unique(teacher_source.subjects).tolist()) != set(source_subjects)
            or np.any(np.asarray(teacher_source.subjects) == int(fold))):
        raise RuntimeError("held-out subject entered the NeuroGPT teacher source data")
    teacher_uid = np.asarray(teacher_source.trial_uid, dtype=str)
    if len(set(teacher_uid.tolist())) != len(teacher_uid):
        raise RuntimeError("duplicate NeuroGPT teacher source UIDs")
    student_uid = np.asarray(student_data.trial_uid, dtype=str)
    train_mask = np.asarray(student_data.subjects) != int(fold)
    test_mask = ~train_mask
    student_train_uids = student_uid[train_mask]
    if (set(teacher_uid.tolist()) != set(student_train_uids.tolist())
            or len(set(student_uid.tolist())) != len(student_uid)):
        raise RuntimeError("NeuroGPT and IFNet source training UID sets differ")
    # Validate source labels by UID without touching held-out target labels.
    student_row = {student_uid[row]: int(row) for row in np.flatnonzero(train_mask)}
    label_by_uid = {uid: int(student_data.y[row]) for uid, row in student_row.items()}
    if any(label_by_uid[uid] != int(y) for uid, y in zip(teacher_uid, teacher_source.y)):
        raise RuntimeError("NeuroGPT and IFNet source labels disagree by trial UID")
    expected_uid = np.asarray(student_uid[train_mask], dtype=str)
    if set(np.unique(np.asarray(student_data.subjects)[test_mask]).tolist()) != {int(fold)}:
        raise RuntimeError("target subject rows do not match requested LOSO fold")
    train_rows = np.flatnonzero(train_mask)
    test_rows = np.flatnonzero(test_mask)
    source_by_uid = {uid: i for i, uid in enumerate(teacher_uid.tolist())}
    target_order = np.asarray([source_by_uid[uid] for uid in expected_uid.tolist()], dtype=np.int64)
    source_labels = np.asarray(student_data.y[train_rows], dtype=np.int64)
    source_x = np.asarray(student_data.x[train_rows], dtype=np.float32)
    source_subjects_actual = np.asarray(student_data.subjects[train_rows], dtype=np.int64)
    source_sample_uid = np.asarray(student_data.sample_uid[train_rows], dtype=np.int64)
    teacher_adapter, teacher_adapter_cfg = neurogpt_loso._adapter_for(
        dataset, teacher_source.x.shape[1], device, ng_exp, ng_model_cfg)
    student_cfg = config.load_model_config("ifnet", dataset, "loso")
    student_training = dict(exp["student_training"])
    for key in ("epochs", "lr", "weight_decay", "batch_size"):
        student_cfg[key] = student_training[key]
    student_cfg.update(in_channels=int(source_x.shape[1]),
                       samples=int(source_x.shape[2]), dataset_name=dataset)
    student_adapter = get_adapter("ifnet", device=device, **student_cfg)
    teacher_cfg_sha = _file_sha(ng_path)
    teacher_model_sha = _file_sha(ng_model_path)
    dataset_yaml = PROJECT_ROOT / f"configs/datasets/{dataset}.yaml"
    dataset_sha = _file_sha(dataset_yaml)
    source_identity = _teacher_identity(
        dataset, fold, seed, teacher_source, ng_exp, ng_exp, ng_model_cfg,
        teacher_adapter_cfg, official_sha, int(ng_exp["training"]["max_steps"]),
        teacher_cfg_sha, teacher_model_sha, dataset_sha)
    kd_identity = {
        "run_id": args.run_id or exp["run_id"],
        "dataset": dataset, "fold": int(fold), "seed": int(seed),
        "experiment_config_sha256": _file_sha(config_path),
        "teacher_experiment_config_sha256": _file_sha(ng_path),
        "teacher_model_config_sha256": _file_sha(ng_model_path),
        "teacher_identity_sha256": _json_sha(source_identity),
        "student_model_config_sha256": _file_sha(student_model_path),
        "dataset_config_sha256": _file_sha(PROJECT_ROOT / f"configs/datasets/{dataset}.yaml"),
        "student_config": student_cfg,
        "student_training": student_training,
        "kd": dict(exp["kd"]),
        "source_manifest_sha256": student_data.source_manifest_sha256,
        "train_uid_sha256": _array_sha(expected_uid),
        "train_sample_uid_sha256": _array_sha(source_sample_uid),
        "train_labels_sha256": _array_sha(source_labels),
        "test_uid_sha256": _array_sha(np.asarray(student_uid[test_mask], dtype=str)),
        "test_sample_uid_sha256": _array_sha(np.asarray(student_data.sample_uid[test_mask], dtype=np.int64)),
        "input_policy_sha256": student_data.identity.get("input_policy_sha256", ""),
        "implementation_sha256": _implementation_sha(),
        "target_policy": "target_signal_and_label_used_only_for_final_prediction_and_metrics",
    }
    return (teacher_source, teacher_adapter, teacher_adapter_cfg,
            student_adapter, student_cfg, source_identity, kd_identity,
            source_x, source_labels, source_subjects_actual, source_sample_uid,
            train_rows, test_rows, expected_uid, target_order)


def _metric_summary(y, logits):
    metric, probs, pred = neurogpt_loso._metrics(y, logits)
    return metric, probs, pred


def _completed_manifest_matches(manifest_path, pred_path, identity_sha, dataset, fold, seed, run_id):
    if not manifest_path.is_file() or not pred_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text())
        if (manifest.get("status") != "complete"
                or manifest.get("identity_sha256") != identity_sha
                or manifest.get("run_id") != run_id
                or manifest.get("dataset") != dataset
                or int(manifest.get("fold_zero_based", -1)) != int(fold)
                or int(manifest.get("seed", -1)) != int(seed)
                or manifest.get("prediction_sha256") != _file_sha(pred_path)):
            return False
        return True
    except Exception:
        return False


def _train_one(args):
    dataset, fold, seed = args.dataset, int(args.fold), int(args.seed)
    device = _device(args)
    config_path = Path(args.config).expanduser().resolve()
    exp, ng_exp, ng_model_cfg, student_cfg_raw, dcfg, ng_path, ng_model_path, student_model_path = _read_configs(
        config_path, dataset)
    run_id = args.run_id or exp["run_id"]
    if seed not in [int(x) for x in exp["seeds"]]:
        raise ValueError(f"seed {seed} is not configured")
    if args.expected_config_sha256 and _file_sha(config_path) != args.expected_config_sha256:
        raise RuntimeError("KD experiment YAML changed after queue submission")
    if args.expected_teacher_config_sha256 and _file_sha(ng_path) != args.expected_teacher_config_sha256:
        raise RuntimeError("NeuroGPT teacher experiment YAML changed after queue submission")
    if args.expected_teacher_model_sha256 and _file_sha(ng_model_path) != args.expected_teacher_model_sha256:
        raise RuntimeError("NeuroGPT model YAML changed after queue submission")
    if args.expected_student_model_sha256 and _file_sha(student_model_path) != args.expected_student_model_sha256:
        raise RuntimeError("IFNet model YAML changed after queue submission")
    dataset_yaml = PROJECT_ROOT / f"configs/datasets/{dataset}.yaml"
    if args.expected_dataset_sha256 and _file_sha(dataset_yaml) != args.expected_dataset_sha256:
        raise RuntimeError("dataset YAML changed after queue submission")
    if args.expected_implementation_sha256 and _implementation_sha() != args.expected_implementation_sha256:
        raise RuntimeError("NeuroGPT->IFNet KD implementation changed after queue submission")
    n_subjects = int(dcfg["num_subjects"])
    if fold < 0 or fold >= n_subjects:
        raise ValueError(f"fold must be zero-based in [0,{n_subjects - 1}]")
    run_id = run_id.replace("/", "_")
    artifact_dir, teacher_checkpoint = _cell_paths(run_id, dataset, fold, seed)
    manifest_path = artifact_dir / "manifest.json"
    predictions_path = artifact_dir / "student_target_predictions.npz"
    progress_path = Path(args.progress) if args.progress else None
    stop_file = args.stop_file

    # Registered recipes are validated/rebuilt automatically; IFNet cache stores
    # canonical source windows and its adapter applies the two-band filter bank.
    cache_root = LOSO_CACHE_ROOT
    student_data = load_or_prepare_loso_dataset(
        dataset, "ifnet", cache_root=cache_root, auto_prepare=True)
    if (loso_target_cache._has_registered_input_recipe(dataset, "ifnet")
            and student_data.input_manifest is None):
        raise RuntimeError(f"{dataset}/ifnet source input did not resolve to a verified cache")
    (teacher_source, teacher_adapter, teacher_adapter_cfg,
     student_adapter, student_cfg, teacher_identity, kd_identity,
     X_train, y_train, subj_train, uid_train, train_rows, test_rows,
     uid_train_str, teacher_order) = _identity_and_models(
        args, dataset, fold, seed, device, None, student_data,
        exp, ng_exp, ng_model_cfg, student_cfg_raw, dcfg,
        config_path, ng_path, ng_model_path, student_model_path)
    teacher_identity["max_steps"] = int(ng_exp["training"]["max_steps"])
    teacher_identity["smoke_steps"] = 2 if args.smoke else None
    if args.smoke:
        selected = _smoke_rows(teacher_source, seed)
        teacher_source = replace(
            teacher_source,
            x=np.asarray(teacher_source.x)[selected],
            y=np.asarray(teacher_source.y)[selected],
            subjects=np.asarray(teacher_source.subjects)[selected],
            trial_uid=np.asarray(teacher_source.trial_uid)[selected],
            sample_uid=np.asarray(teacher_source.sample_uid)[selected],
        )
        source_uid_order = {uid: i for i, uid in enumerate(teacher_source.trial_uid.tolist())}
        kept = np.asarray([uid in source_uid_order for uid in uid_train_str.tolist()])
        uid_train_str = uid_train_str[kept]
        X_train = X_train[kept]
        y_train = y_train[kept]
        subj_train = subj_train[kept]
        uid_train = uid_train[kept]
        teacher_order = np.asarray([source_uid_order[uid] for uid in uid_train_str.tolist()], dtype=np.int64)
        if len(uid_train_str) < 8 or len(np.unique(y_train)) < 2:
            raise RuntimeError("source-only smoke subset lacks enough classes/samples")
    teacher_steps = 2 if args.smoke else int(ng_exp["training"]["max_steps"])
    student_epochs = 2 if args.smoke else int(student_cfg["epochs"])
    teacher_identity["max_steps"] = int(teacher_steps)
    teacher_identity["train_uids_sha256"] = _array_sha(np.asarray(teacher_source.trial_uid, dtype=str))
    teacher_identity["train_sample_uid_sha256"] = _array_sha(np.asarray(teacher_source.sample_uid, dtype=np.int64))
    teacher_identity["train_labels_sha256"] = _array_sha(np.asarray(teacher_source.y, dtype=np.int64))
    teacher_identity["input_shape"] = list(np.asarray(teacher_source.x).shape[1:])
    teacher_identity_sha = _json_sha(teacher_identity)
    kd_identity.update({
        "teacher_identity_sha256": teacher_identity_sha,
        "train_uid_sha256": _array_sha(np.asarray(uid_train_str, dtype=str)),
        "train_sample_uid_sha256": _array_sha(uid_train),
        "train_labels_sha256": _array_sha(y_train),
        "student_epochs_actual": int(student_epochs),
    })
    identity_sha = _json_sha(kd_identity)
    if not args.smoke and _completed_manifest_matches(
            manifest_path, predictions_path, identity_sha, dataset, fold, seed, run_id):
        print(f"[reuse] complete {dataset} S{fold + 1:02d} seed={seed}", flush=True)
        if progress_path:
            _atomic_json(progress_path, {"status": "completed", "total_cells": 1,
                                         "records": [{"dataset": dataset, "fold": fold, "seed": seed}]})
        return 0
    if manifest_path.exists() and not args.smoke:
        raise RuntimeError(f"completed result exists with a different identity: {manifest_path}")

    teacher_targets, teacher_manifest, teacher_target_path, teacher_manifest_path, teacher_elapsed, cache_action = (
        _teacher_targets_for_cell(
            dataset, fold, seed, teacher_source, ng_exp, ng_exp, ng_model_cfg,
            teacher_adapter, teacher_adapter_cfg, teacher_identity,
            teacher_steps, device, teacher_checkpoint, progress_path,
            stop_file, smoke=args.smoke, resume=args.resume))
    # The standard student row order may differ from the raw source reader.
    teacher_rows = {uid: idx for idx, uid in enumerate(teacher_targets["trial_uid"].astype(str).tolist())}
    if set(teacher_rows) != set(uid_train_str.tolist()):
        raise RuntimeError("cached NeuroGPT teacher target UIDs do not exactly match IFNet source UIDs")
    aligned = np.asarray([teacher_rows[uid] for uid in uid_train_str.tolist()], dtype=np.int64)
    target_logits = np.asarray(teacher_targets["logits"][aligned], dtype=np.float32)
    target_labels = np.asarray(teacher_targets["y"][aligned], dtype=np.int64)
    if not np.array_equal(target_labels, y_train):
        raise RuntimeError("NeuroGPT teacher cache labels differ after UID alignment")
    sample_uid_by_uid = {uid: np.asarray(student_data.sample_uid[row], dtype=np.int64)
                         for uid, row in zip(student_data.trial_uid.tolist(), range(len(student_data.y)))}
    uid_train = np.asarray([sample_uid_by_uid[uid] for uid in uid_train_str.tolist()], dtype=np.int64)
    if len({tuple(x) for x in uid_train.tolist()}) != len(uid_train):
        raise RuntimeError("IFNet source sample UIDs are not unique")
    if (not args.smoke
            and np.asarray(student_data.y)[train_rows].tolist() != y_train.tolist()):
        raise RuntimeError("IFNet source labels changed while aligning teacher targets")

    if args.smoke:
        rng_state = torch.get_rng_state().clone()
        _set_seed = neurogpt_loso._set_seed
        _set_seed(seed)
        student_preds, details = distill_student(
            student_adapter, len(student_data.class_mapping),
            X_train, y_train, None, target_logits,
            X_train[:max(1, min(16, len(X_train)))],
            lam_kd=float(exp["kd"]["lambda_kd"]), lam_feat=0.0,
            temperature=float(exp["kd"]["temperature"]),
            epochs=student_epochs, lr=float(student_cfg["lr"]),
            weight_decay=float(student_cfg["weight_decay"]),
            batch_size=int(student_cfg["batch_size"]),
            teacher_correct_only=False, seed=seed,
            subject_ids=subj_train, balanced_batch=True,
            sample_uid=uid_train, return_training_details=True,
            check_gradients=True,
        )
        if (not details["gradient_checks_passed"] or len(student_preds) == 0
                or not np.isfinite(details["test_logits"]).all()
                or not np.isfinite(details["training_history"][-1]["total_loss"])):
            raise FloatingPointError("IFNet KD source-only smoke failed finite loss/gradient checks")
        _atomic_json(Path("/tmp") / f"{run_id}_{dataset}_s{fold + 1:02d}_{seed}_smoke.json", {
            "status": "passed", "source_only": True,
            "dataset": dataset, "fold_zero_based": fold, "seed": seed,
            "teacher_steps": teacher_steps, "student_epochs": student_epochs,
            "teacher_targets": len(target_logits),
            "teacher_cache_action": cache_action,
            "last_teacher_loss": None,
            "last_student_loss": details["training_history"][-1]["total_loss"],
            "gradient_checks_passed": details["gradient_checks_passed"],
            "gradient_batches_checked": details["gradient_batches_checked"],
            "target_data_used": False,
        })
        print(f"[smoke] passed source-only teacher steps={teacher_steps}, "
              f"student epochs={student_epochs}; target unused", flush=True)
        return 0

    # Test signals, labels and UIDs are first selected after both training stages.
    if progress_path:
        _atomic_json(progress_path, {
            "status": "running", "phase": "ifnet_student_kd",
            "dataset": dataset, "fold": fold, "seed": seed,
            "step": 0, "steps": int(student_epochs),
            "teacher_cache_action": cache_action,
            "total_cells": 1, "records": [],
        })
    X_test = np.asarray(student_data.x[test_rows], dtype=np.float32)
    y_test = np.asarray(student_data.y[test_rows], dtype=np.int64)
    uid_test = np.asarray(student_data.trial_uid[test_rows], dtype=str)
    sample_uid_test = np.asarray(student_data.sample_uid[test_rows], dtype=np.int64)
    if set(np.unique(student_data.subjects[test_rows]).tolist()) != {fold}:
        raise RuntimeError("final test rows do not contain exactly the held-out subject")
    _, details = distill_student(
        student_adapter, len(student_data.class_mapping),
        X_train, y_train, None, target_logits, X_test,
        lam_kd=float(exp["kd"]["lambda_kd"]), lam_feat=0.0,
        temperature=float(exp["kd"]["temperature"]),
        epochs=student_epochs, lr=float(student_cfg["lr"]),
        weight_decay=float(student_cfg["weight_decay"]),
        batch_size=int(student_cfg["batch_size"]),
        teacher_correct_only=False, seed=seed,
        subject_ids=subj_train, balanced_batch=True,
        sample_uid=uid_train, return_training_details=True,
        check_gradients=False,
    )
    logits_test = np.asarray(details["test_logits"], dtype=np.float32)
    metrics, probs, pred = _metric_summary(y_test, logits_test)
    if len(pred) != len(y_test) or not np.isfinite(logits_test).all():
        raise RuntimeError("IFNet final target predictions are invalid")
    teacher_train_acc = float(np.mean(target_logits.argmax(axis=1) == y_train))
    result = {
        "status": "complete", "run_id": run_id, "dataset": dataset,
        "protocol": "LOSO", "teacher": "neurogpt", "student": "ifnet",
        "method": "KD_all", "fold_zero_based": fold, "test_subject": fold + 1,
        "seed": seed, "n_train": int(len(y_train)), "n_test": int(len(y_test)),
        "num_classes": int(len(student_data.class_mapping)),
        "class_mapping": student_data.class_mapping,
        "source_manifest_sha256": student_data.source_manifest_sha256,
        "teacher_source_manifest_sha256": teacher_source.source_manifest_sha256,
        "train_uid_sha256": _array_sha(np.asarray(uid_train_str, dtype=str)),
        "test_uid_sha256": _array_sha(uid_test),
        "train_sample_uid_sha256": _array_sha(uid_train),
        "test_sample_uid_sha256": _array_sha(sample_uid_test),
        "teacher_identity_sha256": teacher_identity_sha,
        "teacher_target_manifest": str(teacher_manifest_path) if teacher_manifest_path else "",
        "teacher_target_manifest_sha256": _file_sha(teacher_manifest_path) if teacher_manifest_path else "",
        "teacher_target_artifact": str(teacher_target_path) if teacher_target_path else "",
        "teacher_target_artifact_sha256": _file_sha(teacher_target_path) if teacher_target_path else "",
        "teacher_cache_action": cache_action,
        "teacher_checkpoint_sha256": teacher_manifest.get("teacher_checkpoint_sha256", ""),
        "teacher_train_accuracy": teacher_train_acc,
        "teacher_training_steps": int(ng_exp["training"]["max_steps"]),
        "teacher_elapsed_sec": float(teacher_elapsed),
        "student_config": student_cfg,
        "student_training": {**dict(exp["student_training"]),
                             "optimizer": "AdamW", "scheduler": "CosineAnnealingLR",
                             "schedule_update": "epoch_end", "sampling": "class_subject_balanced",
                             "worker_threads": 1, "dataloader_workers": 0},
        "kd": dict(exp["kd"]),
        "student_training_history": details["training_history"],
        "batch_order_hashes": details["batch_order_hashes"],
        "student_metrics": metrics,
        "student_prediction_artifact": str(predictions_path),
        "identity": kd_identity, "identity_sha256": identity_sha,
        "elapsed_sec": float(teacher_elapsed + sum(
            float(x["total_loss"] >= 0) * 0 for x in details["training_history"])),
    }
    # Store elapsed timing for student separately; teacher time is available in
    # its cache/provenance. Use the end-to-end worker duration as the cell time.
    result["elapsed_sec"] = float(time.time() - started_all)
    artifact_dir.mkdir(parents=True, exist_ok=True)
    _atomic_npz(predictions_path,
                trial_uid=uid_test, sample_uid=sample_uid_test,
                y=y_test, pred=np.asarray(pred, dtype=np.int64),
                logits=logits_test, probs=np.asarray(probs, dtype=np.float32))
    result["prediction_sha256"] = _file_sha(predictions_path)
    _atomic_json(manifest_path, result)
    completed = {
        "status": "complete", "run_id": run_id, "dataset": dataset,
        "fold_zero_based": fold, "seed": seed,
        "identity_sha256": identity_sha,
        "teacher_target_manifest_sha256": result["teacher_target_manifest_sha256"],
        "prediction_sha256": result["prediction_sha256"],
        "terminal_torch_rng_sha256": _array_sha(torch.get_rng_state().cpu().numpy()),
    }
    if dataset in {"BNCI2014001", "BNCI2014001-4"}:
        state_path = artifact_dir / "completed_state.pt"
        require_external_output(state_path)
        tmp = require_external_output(state_path.with_name(state_path.name + f".{os.getpid()}.tmp"))
        torch.save({"completed_state": completed,
                    "torch_rng": torch.get_rng_state(),
                    "numpy_rng": np.random.get_state(),
                    "python_rng": random.getstate()}, tmp)
        os.replace(tmp, state_path)
    else:
        _atomic_json(artifact_dir / "completed_state.json", completed)
    teacher_checkpoint.unlink(missing_ok=True)
    if progress_path:
        _atomic_json(progress_path, {
            "status": "completed", "phase": "complete", "total_cells": 1,
            "records": [{"dataset": dataset, "fold": fold, "seed": seed,
                         "identity_sha256": identity_sha}],
            "step": int(exp["student_training"]["epochs"]),
            "steps": int(exp["student_training"]["epochs"]),
            "metrics": metrics,
        })
    print(f"[done] NeuroGPT->IFNet KD {dataset} S{fold + 1:02d} seed={seed} "
          f"acc={metrics['accuracy'] * 100:.2f}% BA={metrics['balanced_accuracy'] * 100:.2f}% "
          f"kappa={metrics['kappa']:.4f} cache={cache_action}", flush=True)
    return 0


def _run_smoke(args):
    if not args.device:
        args.device = "cpu"
    args.smoke = True
    return _train_one(args)


def _summary_rows(run_id):
    root = ARTIFACT_ROOT / run_id
    rows = []
    for path in sorted(root.glob("*/subject_*/seed_*/manifest.json")):
        try:
            manifest = json.loads(path.read_text())
            if manifest.get("status") != "complete" or manifest.get("run_id") != run_id:
                continue
            metrics = manifest["student_metrics"]
            rows.append({
                "dataset": manifest["dataset"], "subject": manifest["test_subject"],
                "seed": manifest["seed"], "n_train": manifest["n_train"],
                "n_test": manifest["n_test"], "accuracy": metrics["accuracy"],
                "balanced_accuracy": metrics["balanced_accuracy"],
                "kappa": metrics["kappa"],
                "teacher_train_accuracy": manifest["teacher_train_accuracy"],
                "teacher_cache_action": manifest["teacher_cache_action"],
                "training_steps": manifest["teacher_training_steps"],
                "elapsed_sec": manifest["elapsed_sec"],
            })
        except Exception as exc:
            print(f"[summary] skip invalid manifest {path}: {exc}", flush=True)
    return rows


def _write_summary(run_id, config_path=DEFAULT_CONFIG):
    rows = _summary_rows(run_id)
    # The guard accepts report files, not a directory path. Validate each
    # output file below and create the directory under the canonical reports
    # root.
    report_dir = REPORTS_ROOT / "loso/distill/neurogpt_ifnet_kd" / run_id
    report_dir.mkdir(parents=True, exist_ok=True)
    csv_path = require_report_output(report_dir / "per_subject.csv")
    xlsx_path = require_report_output(report_dir / "summary.xlsx")
    cfg_path = require_report_output(report_dir / "resolved_config.json")
    lock_path = report_dir / ".summary.lock"
    with lock_path.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        columns = ["dataset", "subject", "seed", "n_train", "n_test", "accuracy",
                   "balanced_accuracy", "kappa", "teacher_train_accuracy",
                   "teacher_cache_action", "training_steps", "elapsed_sec"]
        tmp_csv = csv_path.with_name(csv_path.name + f".{os.getpid()}.tmp")
        with tmp_csv.open("w", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            writer.writerows(sorted(rows, key=lambda row: (
                row["dataset"], row["seed"], row["subject"])))
        os.replace(tmp_csv, csv_path)
        manifest_root = ARTIFACT_ROOT / run_id
        manifests = list(manifest_root.glob("*/subject_*/seed_*/manifest.json"))
        complete = len(rows)
        expected = sum(config.load_dataset_config(ds)["num_subjects"] for ds in DATASETS) * len(SEEDS)
        status = "complete" if complete == expected else "running"
        training_implementation_hashes = sorted({
            manifest.get("identity", {}).get("implementation_sha256")
            for manifest in (json.loads(path.read_text()) for path in manifests)
            if manifest.get("status") == "complete"
            and manifest.get("identity", {}).get("implementation_sha256")
        })
        implementation_groups = {}
        for manifest in (json.loads(path.read_text()) for path in manifests):
            if manifest.get("status") != "complete":
                continue
            implementation_hash = manifest.get("identity", {}).get(
                "implementation_sha256", "unknown")
            group = implementation_groups.setdefault(
                implementation_hash, {"cells": 0, "datasets": set()})
            group["cells"] += 1
            group["datasets"].add(manifest.get("dataset", "unknown"))
        implementation_versions = [
            {"sha256": digest, "cells": info["cells"],
             "datasets": sorted(info["datasets"])}
            for digest, info in sorted(implementation_groups.items())
        ]
        protocol_caveats = []
        legacy_target_read_sha = (
            "6890c14bbcebde8f862058b1f1c749e94b0ce99a6b2a563073c76b70a287e76c")
        if legacy_target_read_sha in implementation_groups:
            legacy_cells = implementation_groups[legacy_target_read_sha]["cells"]
            corrected_cells = complete - legacy_cells
            protocol_caveats.append(
                f"The {legacy_cells} BNCI2014004 cells with implementation SHA-256 "
                f"{legacy_target_read_sha} read held-out target labels before training "
                "for a UID/label consistency check. The labels did not enter "
                "teacher/student optimization, checkpoint selection, or tuning, but "
                "this is a target-access protocol deviation. The other "
                f"{corrected_cells} cells "
                "used the corrected implementation and first selected target labels "
                "after training for final evaluation.")
        source_config = yaml.safe_load(Path(resolve_local_file(config_path)).read_text())
        acc_summary = {}
        for ds in DATASETS:
            ds_rows = [r for r in rows if r["dataset"] == ds]
            if not ds_rows:
                continue
            acc_summary[ds] = {}
            for seed in SEEDS:
                values = [r["accuracy"] for r in ds_rows if int(r["seed"]) == seed]
                if values:
                    acc_summary[ds][str(seed)] = float(np.mean(values))
            all_seed_means = [acc_summary[ds][str(s)] for s in SEEDS if str(s) in acc_summary[ds]]
            if all_seed_means:
                acc_summary[ds]["equal_seed_mean"] = float(np.mean(all_seed_means))
        resolved = {
            "run_id": run_id, "status": status, "protocol": "LOSO",
            "teacher": "NeuroGPT encoder-only full fine-tuning",
            "student": "IFNet", "method": "CE + vanilla logits KD",
            "datasets": list(DATASETS), "seeds": list(SEEDS),
            "completed_cells": complete, "expected_cells": expected,
            "teacher_training_cells": sum(
                1 for m in (json.loads(p.read_text()) for p in manifests)
                if m.get("teacher_cache_action") == "generated"),
            "teacher_target_cache_reuse_cells": sum(
                1 for m in (json.loads(p.read_text()) for p in manifests)
                if m.get("teacher_cache_action") == "reused"),
            "kd": source_config["kd"],
            "teacher_config": source_config["teacher_config"],
            "student_training": source_config["student_training"],
            "aggregation": "equal subject mean within seed, then equal mean over seeds 666/667/668",
            "accuracy_by_dataset": acc_summary,
            "results_csv": str(csv_path), "results_xlsx": str(xlsx_path),
            "artifact_root": str(manifest_root),
            "teacher_target_cache_root": str(TEACHER_CACHE_ROOT / "<dataset>/neurogpt_loso_kd"),
            "implementation_sha256": (training_implementation_hashes[0]
                                       if len(training_implementation_hashes) == 1
                                       else training_implementation_hashes),
            "implementation_versions": implementation_versions,
            "protocol_caveats": protocol_caveats,
            "summary_generator_sha256": _implementation_sha(),
        }
        tmp_cfg = cfg_path.with_name(cfg_path.name + f".{os.getpid()}.tmp")
        tmp_cfg.write_text(json.dumps(resolved, ensure_ascii=False, indent=2) + "\n")
        os.replace(tmp_cfg, cfg_path)
        fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
    _write_xlsx(rows, xlsx_path, protocol_caveats)
    print(f"[summary] {complete}/{expected} rows; csv={csv_path} xlsx={xlsx_path}", flush=True)
    return csv_path, xlsx_path, status


def _write_xlsx(rows, path, protocol_caveats=()):
    workbook = Workbook()
    navy = PatternFill("solid", fgColor="1F4E78")
    header_font = Font(color="FFFFFF", bold=True)
    summary = workbook.active
    summary.title = "Summary"
    summary.sheet_view.showGridLines = False
    summary.merge_cells("A1:F1")
    summary["A1"] = "NeuroGPT → IFNet LOSO vanilla KD"
    summary["A1"].fill = navy
    summary["A1"].font = Font(color="FFFFFF", bold=True, size=14)
    summary["A1"].alignment = Alignment(horizontal="center")
    summary.append([])
    summary.append(["Accuracy (%)", "Subjects", "Seed 666", "Seed 667", "Seed 668", "Equal-seed mean"])
    for cell in summary[3]:
        cell.fill = navy; cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for dataset in DATASETS:
        drows = [row for row in rows if row["dataset"] == dataset]
        n_subjects = config.load_dataset_config(dataset)["num_subjects"]
        values = []
        for seed in SEEDS:
            seed_rows = [row["accuracy"] for row in drows if int(row["seed"]) == seed]
            values.append(float(np.mean(seed_rows) * 100) if seed_rows else None)
        present = [value / 100 for value in values if value is not None]
        mean = float(np.mean(present) * 100) if len(present) == len(SEEDS) else None
        summary.append([dataset, n_subjects, *values, mean])
        for cell in summary[summary.max_row]:
            cell.alignment = Alignment(horizontal="center")
        for col in range(3, 7):
            summary.cell(summary.max_row, col).number_format = "0.00"
    for col, width in enumerate([22, 12, 15, 15, 15, 20], 1):
        summary.column_dimensions[get_column_letter(col)].width = width
    summary.freeze_panes = "A4"
    subject = workbook.create_sheet("Subject Means")
    subject.sheet_view.showGridLines = False
    subject.append(["Dataset", "Target subject", "Accuracy 666 (%)", "Accuracy 667 (%)",
                    "Accuracy 668 (%)", "3-seed mean (%)", "BA 3-seed mean (%)", "Kappa 3-seed mean"])
    for cell in subject[1]:
        cell.fill = navy; cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for dataset in DATASETS:
        n_subjects = config.load_dataset_config(dataset)["num_subjects"]
        for sub in range(1, n_subjects + 1):
            sub_rows = [r for r in rows if r["dataset"] == dataset and int(r["subject"]) == sub]
            by_seed = {int(r["seed"]): r for r in sub_rows}
            acc = [float(by_seed[s]["accuracy"]) * 100 if s in by_seed else None for s in SEEDS]
            ba = [float(by_seed[s]["balanced_accuracy"]) for s in SEEDS if s in by_seed]
            kap = [float(by_seed[s]["kappa"]) for s in SEEDS if s in by_seed]
            subject.append([dataset, f"S{sub:02d}", *acc,
                            float(np.mean([x for x in acc if x is not None]))
                            if all(x is not None for x in acc) else None,
                            float(np.mean(ba) * 100) if len(ba) == 3 else None,
                            float(np.mean(kap)) if len(kap) == 3 else None])
            for col in range(3, 8): subject.cell(subject.max_row, col).number_format = "0.00"
            subject.cell(subject.max_row, 8).number_format = "0.000"
            for cell in subject[subject.max_row]: cell.alignment = Alignment(horizontal="center")
    for col, width in enumerate([20, 16, 20, 20, 20, 22, 26, 22], 1):
        subject.column_dimensions[get_column_letter(col)].width = width
    subject.freeze_panes = "A2"
    details = workbook.create_sheet("LOSO Results")
    details.sheet_view.showGridLines = False
    columns = ["dataset", "target_subject", "seed", "n_train", "n_test",
               "Accuracy (%)", "Balanced Accuracy (%)", "Kappa",
               "teacher_train_accuracy (%)", "teacher_cache_action", "teacher_steps", "elapsed_sec"]
    details.append(columns)
    for cell in details[1]:
        cell.fill = navy; cell.font = header_font
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    for row in sorted(rows, key=lambda r: (r["dataset"], r["seed"], r["subject"])):
        details.append([row["dataset"], row["subject"], row["seed"], row["n_train"], row["n_test"],
                        row["accuracy"] * 100, row["balanced_accuracy"] * 100, row["kappa"],
                        row["teacher_train_accuracy"] * 100, row["teacher_cache_action"],
                        row["training_steps"], row["elapsed_sec"]])
        for col in (6, 7, 9): details.cell(details.max_row, col).number_format = "0.00"
        details.cell(details.max_row, 8).number_format = "0.000"
        for cell in details[details.max_row]: cell.alignment = Alignment(horizontal="center")
    for col, width in enumerate([20, 15, 12, 12, 12, 16, 24, 12, 26, 22, 15, 15], 1):
        details.column_dimensions[get_column_letter(col)].width = width
    details.freeze_panes = "A2"
    notes = workbook.create_sheet("Notes")
    notes.sheet_view.showGridLines = False
    notes.append(["Item", "Definition"])
    notes.append(["Aggregation", "Equal-weight LOSO subject mean within each seed, then equal-weight mean over seeds 666, 667, 668."])
    notes.append(["Teacher", "NeuroGPT author encoder checkpoint fine-tuned on source subjects for 10,000 steps; source-train logits only are cached."])
    notes.append(["Student", "IFNet trained with CE + 0.5 × T² × KL(teacher || student), T=2, KD from epoch 1; prediction uses the original IFNet head."])
    notes.append(["Data use", "Source subjects provide teacher/student training data. Target labels do not enter optimization or tuning; see the protocol caveat below for the 27 BNCI2014004 cells that read held-out labels before training for a consistency check."])
    notes.append(["Teacher cache", "A missing or identity-mismatched cache triggers source-only teacher retraining and export; matching source logits are reused."])
    notes.append(["Implementation versions", "See resolved_config.json for per-version SHA-256 and cell counts."])
    for caveat in protocol_caveats:
        notes.append(["Protocol caveat", caveat])
    for cell in notes[1]: cell.fill = navy; cell.font = header_font
    notes.column_dimensions["A"].width = 20; notes.column_dimensions["B"].width = 120
    for row in notes.iter_rows():
        for cell in row: cell.alignment = Alignment(vertical="top", wrap_text=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    workbook.save(temporary)
    os.replace(temporary, path)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("--run-id")
    parser.add_argument("--dataset")
    parser.add_argument("--fold", type=int, help="zero-based held-out subject index")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--device")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--progress")
    parser.add_argument("--stop-file")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--expected-config-sha256")
    parser.add_argument("--expected-teacher-config-sha256")
    parser.add_argument("--expected-teacher-model-sha256")
    parser.add_argument("--expected-student-model-sha256")
    parser.add_argument("--expected-dataset-sha256")
    parser.add_argument("--expected-implementation-sha256")
    args = parser.parse_args(argv)
    if not args.summarize and (args.dataset is None or args.fold is None or args.seed is None):
        parser.error("--dataset, --fold, and --seed are required unless --summarize is used")
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.summarize:
        _write_summary(args.run_id or "neurogpt_ifnet_kd_wideband_v1", Path(args.config))
        return 0
    global started_all
    started_all = time.time()
    try:
        return _run_smoke(args) if args.smoke else _train_one(args)
    except InterruptedError as exc:
        if args.progress:
            _atomic_json(Path(args.progress), {
                "status": "paused", "phase": "neurogpt_teacher",
                "dataset": args.dataset, "fold": args.fold, "seed": args.seed,
                "total_cells": 1, "records": [], "message": str(exc),
            })
        print(f"[paused] {exc}", flush=True)
        return 75


if __name__ == "__main__":
    raise SystemExit(main())
