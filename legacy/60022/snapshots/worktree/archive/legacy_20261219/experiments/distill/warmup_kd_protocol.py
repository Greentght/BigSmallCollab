"""Shared storage and teacher-fit utilities for the retained warmup-KD tuner.

This module contains the generic LOSO teacher and artifact protocol formerly
embedded in the retired sample-utility pilot. It has no sample-utility or
adaptive-controller dependencies.
"""
from __future__ import annotations

import csv
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from experiments.finetune import run_loso_five_datasets as canonical
from experiments.storage import require_external_output, resolve_local_file
from models import get_adapter


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(resolve_local_file(path)).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def hash_json(value) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(payload.encode()).hexdigest()


def hash_uids(uids) -> str:
    array = np.ascontiguousarray(np.asarray(uids, dtype=np.int64))
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode())
    digest.update(array.tobytes())
    return digest.hexdigest()


def atomic_json(path: str | Path, value) -> None:
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True,
                                    ensure_ascii=False, default=str,
                                    allow_nan=True) + "\n")
    os.replace(temporary, path)


def atomic_torch(path: str | Path, value) -> None:
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    torch.save(value, temporary)
    os.replace(temporary, path)


def atomic_npz(path: str | Path, **arrays) -> None:
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.stem}.tmp-{os.getpid()}{path.suffix}")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **arrays)
    os.replace(temporary, path)


def atomic_csv(path: str | Path, rows: list[dict]) -> None:
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with temporary.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    os.replace(temporary, path)


def epoch_schedule(n: int, batch_size: int, epochs: int, seed: int):
    generator = np.random.default_rng(int(seed))
    schedule = []
    for _ in range(epochs):
        order = generator.permutation(n).astype(np.int64)
        schedule.append([order[start:start + batch_size]
                         for start in range(0, n, batch_size)])
    return schedule


def seed_everything(seed: int, device: torch.device) -> None:
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def make_teacher(split, resolved, spec, device):
    """Fit the canonical MIRepNet source teacher with the historical recipe."""
    cfg = dict(resolved["teacher_config"])
    adapter = get_adapter("mirepnet", device=device, **cfg)
    x_prepared = canonical._prepare_mirepnet(
        split["train"]["x"], split["train"]["subjects"], adapter)
    x_tensor = adapter.preprocess(x_prepared)
    y_tensor = torch.as_tensor(split["train"]["y"], dtype=torch.long)
    teacher_seed = int(resolved["seed"])
    torch_gen = torch.Generator().manual_seed(teacher_seed)
    loader = DataLoader(TensorDataset(x_tensor, y_tensor),
                        batch_size=int(cfg["batch_size"]),
                        shuffle=True, generator=torch_gen, num_workers=0,
                        drop_last=False)
    model = adapter.build(int(resolved.get("num_classes", 2)))
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=float(cfg["lr"]),
                                 weight_decay=float(cfg["weight_decay"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(cfg["epochs"]))
    history, started = [], time.monotonic()
    for epoch in range(int(cfg["epochs"])):
        model.train()
        losses, seen = 0.0, 0
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = adapter.forward(model, xb)[1]
            loss = torch.nn.functional.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            losses += float(loss.detach()) * len(yb)
            seen += len(yb)
        scheduler.step()
        history.append({"epoch": epoch + 1, "loss": losses / seen,
                        "lr_next": optimizer.param_groups[0]["lr"]})
    model.eval()
    features, logits = [], []
    with torch.no_grad():
        for start in range(0, len(x_tensor), 16):
            feature, prediction = adapter.forward(
                model, x_tensor[start:start + 16].to(device))
            features.append(feature.cpu().numpy())
            logits.append(prediction.cpu().numpy())
    cache = {"feats": np.concatenate(features).astype(np.float32),
             "logits": np.concatenate(logits).astype(np.float32),
             "y": np.asarray(split["train"]["y"], dtype=np.int64),
             "uids": np.asarray(split["train"]["uids"], dtype=np.int64)}
    if cache["feats"].shape[0] != len(cache["uids"]):
        raise RuntimeError("Teacher train cache has invalid feature shape")
    if not np.isfinite(cache["logits"]).all():
        raise RuntimeError("Teacher train cache has non-finite logits")
    provenance = {
        "model": "mirepnet", "seed": teacher_seed,
        "epochs": int(cfg["epochs"]), "config": cfg,
        "initial_checkpoint_sha256": resolved["pretrained_checkpoint"]["sha256"],
        "train_uid_sha256": hash_uids(cache["uids"]),
        "train_subject_ids": sorted(np.unique(
            split["train"]["subjects"]).astype(int).tolist()),
        "feedback_subject_id": int(np.unique(
            split["feedback"]["subjects"])[0]) + 1,
        "target_subject_id": int(np.unique(split["test"]["subjects"])[0]) + 1,
        "training_history": history,
        "elapsed_seconds": time.monotonic() - started,
        "feature_dim": int(cache["feats"].shape[1]),
        "logit_dim": int(cache["logits"].shape[1]),
    }
    return model, cache, provenance


def save_teacher(path: Path, model, cache, provenance) -> None:
    atomic_torch(path / "teacher_final.pt", {
        "model": model.state_dict(), "provenance": provenance})
    atomic_npz(path / "teacher_train.npz", **cache)
    atomic_json(path / "teacher_provenance.json", provenance)


def validate_teacher(path: Path, train_uids, train_labels=None, *, num_classes=2):
    checkpoint = path / "teacher_final.pt"
    cache_path = path / "teacher_train.npz"
    provenance_path = path / "teacher_provenance.json"
    if not all(item.is_file() for item in
               (checkpoint, cache_path, provenance_path)):
        return None
    provenance = json.loads(resolve_local_file(provenance_path).read_text())
    if provenance.get("train_uid_sha256") != hash_uids(train_uids):
        raise RuntimeError(f"Teacher cache belongs to another source split: {path}")
    with np.load(resolve_local_file(cache_path), allow_pickle=False) as data:
        cached = {key: np.asarray(data[key]) for key in data.files}
    if not np.array_equal(cached["uids"], train_uids):
        raise RuntimeError(f"Teacher cache UID order mismatch: {path}")
    if train_labels is not None and not np.array_equal(cached["y"], train_labels):
        raise RuntimeError(f"Teacher cache labels do not match its train UIDs: {path}")
    if (cached["feats"].shape[0] != len(train_uids)
            or cached["logits"].shape != (len(train_uids), int(num_classes))):
        raise RuntimeError(f"Teacher cache shape does not match D_train: {path}")
    if not np.isfinite(cached["feats"]).all() or not np.isfinite(cached["logits"]).all():
        raise RuntimeError(f"Teacher cache contains NaN/Inf: {path}")
    bundle = torch.load(resolve_local_file(checkpoint), map_location="cpu")
    return cached, provenance, bundle
