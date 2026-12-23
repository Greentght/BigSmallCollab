"""Retained CE warm-up and ordinary all-sample KD training engine.

The engine holds only the reusable control path used by the offline KD tuner;
adaptive weighting, RL gating, lookahead, and sample-utility controllers stay
in the archive.
"""
from __future__ import annotations

import copy
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import time

import numpy as np
import torch
from torch.nn import functional as F

from experiments.distill import warmup_kd_protocol as protocol
from experiments.finetune import run_loso_small_baselines as small_baselines
from experiments.storage import require_external_output, resolve_local_file
from models import get_adapter


BATCH_SIZE = 16
TOTAL_EPOCHS = 100
WARMUP_EPOCHS = 10
LAMBDA_KD = 0.5
TEMPERATURE = 2.0
OFFSET = {"action": 20000, "feedback": 30000}


def seed_everything(seed, device):
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if device.type == "cuda":
        torch.cuda.manual_seed_all(int(seed))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def rng_state(device):
    return {"python": random.getstate(), "numpy": np.random.get_state(),
            "torch_cpu": torch.get_rng_state(),
            "torch_cuda": torch.cuda.get_rng_state(device)
            if device.type == "cuda" else None}


def restore_rng(state, device):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch_cpu"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["torch_cuda"], device)


def preserve_torch_rng(device):
    devices = [device.index] if device.type == "cuda" else []
    return torch.random.fork_rng(devices=devices, enabled=True)


def state_hash(state):
    digest = hashlib.sha256()
    for key, value in sorted(state.items()):
        digest.update(key.encode())
        tensor = value.detach().cpu().contiguous()
        digest.update(str((tensor.dtype, tuple(tensor.shape))).encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _to_cpu(value):
    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: _to_cpu(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_to_cpu(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_to_cpu(item) for item in value)
    return copy.deepcopy(value)


def git_snapshot():
    root = Path(__file__).resolve().parents[2]
    return {"commit": subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=root, text=True).strip(),
            "tracked_changes": subprocess.check_output(
                ["git", "diff", "--name-only", "HEAD"], cwd=root,
                text=True).splitlines()}


def _lock_fold(path):
    path = require_external_output(path)
    path.mkdir(parents=True, exist_ok=True)
    handle = (path / ".fold.lock").open("a+")
    fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    return handle


def _student_adapter(device, cfg):
    return get_adapter("ifnet", device=device, **dict(cfg["student_config"]))


def _new_student(device, cfg, seed=666):
    adapter = _student_adapter(device, cfg)
    seed_everything(seed, device)
    model = adapter.build(int(cfg.get("num_classes", 2)))
    model.train()
    opt_cfg = cfg["optimizer_defaults"]["student"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(cfg["student_config"]["lr"]),
        weight_decay=float(cfg["student_config"]["weight_decay"]),
        betas=tuple(opt_cfg["betas"]), eps=float(opt_cfg["eps"]),
        amsgrad=bool(opt_cfg["amsgrad"]),
        foreach=bool(opt_cfg["foreach"]), fused=bool(opt_cfg["fused"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(cfg["student_config"]["epochs"]))
    return adapter, model, optimizer, scheduler


def _schedule_hash(schedule, uids):
    digest = hashlib.sha256()
    for epoch, batches in enumerate(schedule, start=1):
        digest.update(np.asarray([epoch], dtype=np.int64).tobytes())
        for batch in batches:
            digest.update(np.asarray(
                uids[np.asarray(batch, dtype=np.int64)], dtype=np.int64).tobytes())
    return digest.hexdigest()


def _store_train_schedule(path, schedule, uids):
    flat, batch_offsets, epoch_offsets = [], [0], [0]
    uid_hash = hashlib.sha256()
    for epoch in schedule:
        for batch in epoch:
            row = np.asarray(uids[np.asarray(batch, dtype=np.int64)], dtype=np.int64)
            flat.extend(np.asarray(batch, dtype=np.int64).tolist())
            batch_offsets.append(len(flat))
            uid_hash.update(row.tobytes())
        epoch_offsets.append(len(batch_offsets) - 1)
    protocol.atomic_npz(
        path, indices=np.asarray(flat, dtype=np.int64),
        batch_offsets=np.asarray(batch_offsets, dtype=np.int64),
        epoch_offsets=np.asarray(epoch_offsets, dtype=np.int64),
        uid_schedule_sha256=np.asarray(uid_hash.hexdigest()))


def _load_or_make_student_inputs(paths, split, cfg, device):
    adapter = _student_adapter(device, cfg)
    cache_path = paths["cache"] / "student_inputs.npz"
    if cache_path.is_file():
        with np.load(resolve_local_file(cache_path), allow_pickle=False) as source:
            cached = {key: np.asarray(source[key]) for key in source.files}
        for name in ("train", "feedback"):
            if not np.array_equal(cached[f"{name}_uids"], split[name]["uids"]):
                raise RuntimeError(f"preprocessed {name} UID mismatch at {cache_path}")
            if not np.array_equal(cached[f"{name}_y"], split[name]["y"]):
                raise RuntimeError(f"preprocessed {name} labels mismatch at {cache_path}")
        return adapter, cached
    arrays = {}
    for name in ("train", "feedback"):
        arrays[f"{name}_x"] = adapter.preprocess(split[name]["x"]).cpu().numpy().astype(
            np.float32)
        arrays[f"{name}_y"] = np.asarray(split[name]["y"], dtype=np.int64)
        arrays[f"{name}_uids"] = np.asarray(split[name]["uids"], dtype=np.int64)
        arrays[f"{name}_local_uids"] = np.asarray(
            split[name]["local_uids"], dtype=np.int64)
        arrays[f"{name}_subjects"] = np.asarray(
            split[name]["subjects"], dtype=np.int64)
    protocol.atomic_npz(cache_path, **arrays)
    return adapter, arrays


def create_warmup(paths, split, train_x, train_uids, cfg, device, *, resume,
                  epoch_callback=None, seed=666):
    """Train or validate the shared 10-epoch CE prefix."""
    checkpoint = paths["weights"] / f"warmup_epoch{WARMUP_EPOCHS}.pt"
    if checkpoint.is_file():
        if epoch_callback is not None:
            expected = [0, *range(1, WARMUP_EPOCHS + 1)]
            missing = [epoch for epoch in expected
                       if not (paths["results"] / "shared_warmup"
                               / f"epoch_{epoch:03d}.npz").is_file()]
            if missing:
                raise RuntimeError(
                    "warm-up checkpoint exists but requested epoch predictions are "
                    f"missing: {missing}; use a fresh weight/output namespace")
        state = torch.load(resolve_local_file(checkpoint), map_location="cpu")
        saved_seed = int(state.get("seed", state.get("schedule_seed", 666)))
        if saved_seed != int(seed):
            raise RuntimeError(f"warm-up checkpoint seed {saved_seed} does not match "
                               f"requested seed {seed}: {checkpoint}")
        if state["train_uid_sha256"] != protocol.hash_uids(train_uids):
            raise RuntimeError(f"warm-up checkpoint has the wrong D_train: {checkpoint}")
        if state["resolved_config_sha256"] != cfg["resolved_config_sha256"]:
            raise RuntimeError(f"warm-up checkpoint config mismatch: {checkpoint}")
        return state
    adapter, model, optimizer, scheduler = _new_student(device, cfg, seed=seed)
    generator_seed = int(seed)
    schedule = protocol.epoch_schedule(len(train_uids), BATCH_SIZE,
                                       TOTAL_EPOCHS, generator_seed)
    schedule_hash = _schedule_hash(schedule, train_uids)
    _store_train_schedule(paths["cache"] / "train_schedule.npz", schedule, train_uids)
    x = torch.as_tensor(train_x, dtype=torch.float32, device=device)
    y = torch.as_tensor(split["train"]["y"], dtype=torch.long, device=device)
    history, started = [], time.monotonic()
    if epoch_callback is not None:
        epoch_callback(0, adapter, model)
    for epoch in range(WARMUP_EPOCHS):
        model.train()
        loss_sum, seen = 0.0, 0
        for ids in schedule[epoch]:
            xb, yb = x[ids], y[ids]
            optimizer.zero_grad(set_to_none=True)
            _, logits = adapter.forward(model, xb)
            loss = F.cross_entropy(logits, yb)
            loss.backward()
            optimizer.step()
            loss_sum += float(loss.detach()) * len(ids)
            seen += len(ids)
        lr_used = float(optimizer.param_groups[0]["lr"])
        scheduler.step()
        if epoch_callback is not None:
            epoch_callback(epoch + 1, adapter, model)
        history.append({"epoch": epoch + 1, "ce_loss": loss_sum / seen,
                        "lr_used": lr_used,
                        "lr_next": float(scheduler.get_last_lr()[0])})
    payload = {
        "epoch": WARMUP_EPOCHS, "seed": int(seed),
        "model": _to_cpu(model.state_dict()),
        "optimizer": _to_cpu(optimizer.state_dict()),
        "scheduler": _to_cpu(scheduler.state_dict()), "rng": rng_state(device),
        "train_uid_sha256": protocol.hash_uids(train_uids),
        "schedule_sha256": schedule_hash, "schedule_seed": generator_seed,
        "resolved_config_sha256": cfg["resolved_config_sha256"],
        "student_config": cfg["student_config"],
        "optimizer_defaults": cfg["optimizer_defaults"], "history": history,
        "num_classes": int(cfg.get("num_classes", 2)),
        "elapsed_seconds": time.monotonic() - started,
    }
    payload["warmup_state_sha256"] = state_hash(payload["model"])
    protocol.atomic_torch(checkpoint, payload)
    protocol.atomic_csv(paths["results"] / "warmup_history.csv", history)
    return payload


def _condition_fingerprint(paths, condition, warmup, schedule_sha,
                           lam_kd=LAMBDA_KD, temperature=TEMPERATURE, seed=666):
    payload = {
        "condition": condition, "warmup_sha256": warmup["warmup_state_sha256"],
        "schedule_sha256": schedule_sha, "split_key": paths["key"],
        "config_sha256": warmup["resolved_config_sha256"],
        "controller_input_dim": warmup.get("controller_input_dim"),
    }
    if float(lam_kd) != float(LAMBDA_KD) or float(temperature) != float(TEMPERATURE):
        payload["loss_override"] = {"lam_kd": float(lam_kd),
                                    "temperature": float(temperature)}
    if int(seed) != 666:
        payload["student_seed"] = int(seed)
    return protocol.hash_json(payload)


def _make_student_optimizer(model, warmup):
    opt_cfg = warmup["optimizer_defaults"]["student"]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=float(warmup["student_config"]["lr"]),
        weight_decay=float(warmup["student_config"]["weight_decay"]),
        betas=tuple(opt_cfg["betas"]), eps=float(opt_cfg["eps"]),
        amsgrad=bool(opt_cfg["amsgrad"]), foreach=bool(opt_cfg["foreach"]),
        fused=bool(opt_cfg["fused"]))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=int(warmup["student_config"]["epochs"]))
    optimizer.load_state_dict(warmup["optimizer"])
    scheduler.load_state_dict(warmup["scheduler"])
    return optimizer, scheduler


def _apply_real_step(adapter, model, optimizer, xb, yb, teacher_logits, weights,
                     *, ce_weight=1.0, lam_kd=LAMBDA_KD,
                     temperature=TEMPERATURE):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    _, logits = adapter.forward(model, xb)
    ce_rows = F.cross_entropy(logits, yb, reduction="none")
    ce = ce_rows.mean()
    teacher_prob = F.softmax(teacher_logits.detach() / temperature, dim=1)
    student_log_prob = F.log_softmax(logits / temperature, dim=1)
    kd_rows = F.kl_div(student_log_prob, teacher_prob, reduction="none").sum(dim=1)
    kd_rows = kd_rows * temperature ** 2
    kd = (weights.to(device=kd_rows.device, dtype=kd_rows.dtype) * kd_rows).sum() / len(yb)
    loss = float(ce_weight) * ce + float(lam_kd) * kd
    loss.backward()
    optimizer.step()
    return {"loss": float(loss.detach()), "ce": float(ce.detach()),
            "kd": float(kd.detach()), "raw_kd_mean": float(kd_rows.mean().detach())}


def _write_step_file(path, records):
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    with gzip.open(temporary, "wt", encoding="utf-8") as stream:
        for row in records:
            stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _save_replay(path, uids, weights, probabilities, actions, rewards,
                 baselines, batch_indices):
    protocol.atomic_npz(
        path, uids=np.asarray(uids, dtype=np.int64),
        weights=np.asarray(weights, dtype=np.float32),
        probabilities=np.asarray(probabilities, dtype=np.float32),
        actions=np.asarray(actions, dtype=np.float32),
        rewards=np.asarray(rewards, dtype=np.float32),
        baselines=np.asarray(baselines, dtype=np.float32),
        batch_index=np.asarray(batch_indices, dtype=np.int32))


def train_condition(condition, paths, fold, feedback, split, train_data,
                    teacher_cache, reference_cache, warmup, cfg, device,
                    *, resume, continuation_epochs=90, epoch_callback=None,
                    ce_weight=1.0, lam_kd=LAMBDA_KD,
                    temperature=TEMPERATURE, seed=666):
    """Train the retained CE or ordinary all-sample KD control condition."""
    if condition not in {"BASE_CE", "DELAYED_KD_ALL"}:
        raise ValueError(f"unsupported retained KD control: {condition}")
    cell = require_external_output(paths["results"] / condition)
    cell.mkdir(parents=True, exist_ok=True)
    fingerprint = protocol.hash_json({
        "base": _condition_fingerprint(paths, condition, warmup,
                                       warmup["schedule_sha256"], lam_kd,
                                       temperature, seed),
        "continuation_epochs": int(continuation_epochs),
    })
    final_manifest = cell / "manifest.json"
    if final_manifest.is_file():
        old = json.loads(resolve_local_file(final_manifest).read_text())
        if old.get("status") == "complete" and old.get("run_fingerprint") == fingerprint:
            return old
        raise RuntimeError(f"condition directory belongs to another or incomplete run: {cell}")

    adapter, model, _, _ = _new_student(device, cfg, seed=seed)
    model.load_state_dict(warmup["model"], strict=True)
    optimizer, scheduler = _make_student_optimizer(model, warmup)
    student_x = torch.as_tensor(train_data["arrays"]["train_x"],
                                dtype=torch.float32, device=device)
    student_y = torch.as_tensor(split["train"]["y"], dtype=torch.long, device=device)
    teacher_logits = torch.as_tensor(teacher_cache["logits"],
                                     dtype=torch.float32, device=device)
    steps_per_epoch = len(warmup["train_schedule"][WARMUP_EPOCHS])
    total_steps = int(continuation_epochs) * steps_per_epoch
    feedback_seed = int(seed) + OFFSET["feedback"] + 100 * int(fold)
    feedback_batch_size = int(cfg["controller"]["feedback_batch_size"])
    # Preserve the historical feedback permutation stream and signature even
    # though the retained ordinary KD control does not consume feedback labels.
    rng = np.random.default_rng(feedback_seed)
    feedback_batches = []
    while len(feedback_batches) < total_steps:
        order = rng.permutation(len(split["feedback"]["y"])).astype(np.int64)
        feedback_batches.extend(order[start:start + feedback_batch_size]
                                for start in range(0, len(order), feedback_batch_size))
    feedback_batches = feedback_batches[:total_steps]
    feedback_digest = hashlib.sha256()
    for batch in feedback_batches:
        feedback_digest.update(np.asarray(batch, dtype=np.int64).tobytes())
    feedback_schedule_hash = feedback_digest.hexdigest()
    feedback_uid_digest = hashlib.sha256()
    for batch in feedback_batches:
        feedback_uid_digest.update(np.asarray(
            split["feedback"]["uids"][batch], dtype=np.int64).tobytes())
    protocol.atomic_npz(
        paths["cache"] / "feedback_schedule.npz",
        indices=np.concatenate(feedback_batches) if feedback_batches else
        np.asarray([], dtype=np.int64),
        offsets=np.asarray([0, *np.cumsum([len(row) for row in feedback_batches])],
                           dtype=np.int64),
        uid_schedule_sha256=np.asarray(feedback_uid_digest.hexdigest()))

    action_generator = torch.Generator(device=device)
    action_generator.manual_seed(int(seed) + OFFSET["action"] + 100 * int(fold))
    state_path = cell / "checkpoint_resume.pt"
    start_epoch = WARMUP_EPOCHS
    history = []
    if state_path.is_file():
        if not resume:
            raise RuntimeError(f"partial run exists; use --resume: {state_path}")
        saved = torch.load(resolve_local_file(state_path), map_location="cpu")
        if saved["run_fingerprint"] != fingerprint:
            raise RuntimeError(f"resume fingerprint mismatch: {state_path}")
        model.load_state_dict(saved["model"], strict=True)
        optimizer.load_state_dict(saved["optimizer"])
        scheduler.load_state_dict(saved["scheduler"])
        action_generator.set_state(saved["action_generator_state"])
        if saved.get("feedback_schedule_sha256") != feedback_schedule_hash:
            raise RuntimeError("feedback schedule differs from the saved checkpoint")
        restore_rng(saved["rng"], device)
        start_epoch = int(saved["completed_epoch"])
        if not WARMUP_EPOCHS <= start_epoch <= WARMUP_EPOCHS + continuation_epochs:
            raise RuntimeError("invalid resumed epoch")
        history = list(saved["history"])
    else:
        restore_rng(warmup["rng"], device)
    if len(history) != start_epoch - WARMUP_EPOCHS:
        raise RuntimeError("checkpoint history length differs from resume epoch")
    if state_path.is_file():
        protocol.atomic_json(cell / "history.json", history)
        protocol.atomic_csv(cell / "history.csv", history)

    train_uids = np.asarray(split["train"]["uids"], dtype=np.int64)
    output_offset = (start_epoch - WARMUP_EPOCHS) * steps_per_epoch
    started = time.monotonic()
    for epoch in range(start_epoch, WARMUP_EPOCHS + continuation_epochs):
        epoch_started = time.monotonic()
        model.train()
        batch_records, replay_weights, replay_probs, replay_actions = [], [], [], []
        replay_rewards, replay_baselines, replay_batch_ids, replay_uids = [], [], [], []
        sums = {"loss": 0.0, "ce": 0.0, "kd": 0.0, "raw_kd_mean": 0.0}
        seen = 0
        lr_used = float(optimizer.param_groups[0]["lr"])
        for batch_no, batch_ids in enumerate(warmup["train_schedule"][epoch]):
            batch_ids = np.asarray(batch_ids, dtype=np.int64)
            xb, yb = student_x[batch_ids], student_y[batch_ids]
            tlogits = teacher_logits[batch_ids]
            student_rng = rng_state(device)
            weights = torch.ones(len(batch_ids), device=device)
            if condition == "BASE_CE":
                weights.zero_()
            q = torch.ones(len(batch_ids), device=device)
            actions = q.clone()
            restore_rng(student_rng, device)
            metrics = _apply_real_step(
                adapter, model, optimizer, xb, yb, tlogits, weights,
                ce_weight=ce_weight, lam_kd=lam_kd, temperature=temperature)
            count = len(batch_ids)
            seen += count
            for key in sums:
                sums[key] += metrics[key] * count
            weight_values = weights.detach().cpu().numpy().astype(np.float32)
            q_values = q.detach().cpu().numpy().astype(np.float32)
            action_values = actions.detach().cpu().numpy().astype(np.float32)
            replay_uids.append(train_uids[batch_ids])
            replay_weights.append(weight_values)
            replay_probs.append(q_values)
            replay_actions.append(action_values)
            replay_rewards.append(np.zeros(count, dtype=np.float32))
            replay_baselines.append(np.zeros(count, dtype=np.float32))
            replay_batch_ids.extend([batch_no] * count)
            batch_records.append({
                "epoch": epoch + 1, "step_in_epoch": batch_no,
                "global_postwarmup_step": (epoch - WARMUP_EPOCHS) * steps_per_epoch + batch_no,
                "train_uids": train_uids[batch_ids].tolist(),
                "weights": weight_values.tolist(), "probabilities": q_values.tolist(),
                "actions": action_values.tolist(), "reward": 0.0,
                "baseline_before_action": 0.0,
                "feedback_ce_loss": None, "feedback_action_loss": None,
                "controller_grad_norm": 0.0, **metrics, "lr": lr_used,
            })
        scheduler.step()
        if epoch_callback is not None:
            epoch_callback(epoch + 1, adapter, model)
        means = {key: value / seen for key, value in sums.items()}
        epoch_weights = np.concatenate(replay_weights)
        epoch_actions = np.concatenate(replay_actions)
        entry = {
            "epoch": epoch + 1, **means, "n_train": seen,
            "lr_used": lr_used, "lr_next": float(scheduler.get_last_lr()[0]),
            "epoch_elapsed_sec": time.monotonic() - epoch_started,
            "controller_steps": len(batch_records), "temporary_student_steps": 0,
            "feedback_queries": 0, "feedback_query_trials": 0,
            "effective_lam_kd": float(lam_kd) * float(epoch_weights.mean()),
            "rl_keep_rate": None, "feedback_loss_mean": None,
            "reward_mean": None, "reward_std": None,
        }
        history.append(entry)
        _write_step_file(cell / f"step_metrics_epoch_{epoch + 1:03d}.jsonl.gz",
                         batch_records)
        _save_replay(cell / f"replay_epoch_{epoch + 1:03d}.npz",
                     np.concatenate(replay_uids), epoch_weights,
                     np.concatenate(replay_probs), epoch_actions,
                     np.concatenate(replay_rewards), np.concatenate(replay_baselines),
                     replay_batch_ids)
        checkpoint_payload = {
            "run_fingerprint": fingerprint, "condition": condition,
            "completed_epoch": epoch + 1,
            "model": _to_cpu(model.state_dict()),
            "optimizer": _to_cpu(optimizer.state_dict()),
            "scheduler": _to_cpu(scheduler.state_dict()),
            "controller": None, "controller_optimizer": None,
            "reward_baseline": 0.0,
            "action_generator_state": action_generator.get_state(),
            "rng": rng_state(device), "history": history,
            "resolved_config_sha256": cfg["resolved_config_sha256"],
            "student_seed": int(seed), "lam_kd": float(lam_kd),
            "temperature": float(temperature),
            "train_uid_sha256": protocol.hash_uids(train_uids),
            "warmup_state_sha256": warmup["warmup_state_sha256"],
            "schedule_sha256": warmup["schedule_sha256"],
            "feedback_schedule_sha256": feedback_schedule_hash,
            "feedback_schedule_seed": feedback_seed,
        }
        protocol.atomic_torch(state_path, _to_cpu(checkpoint_payload))
        protocol.atomic_json(cell / "history.json", history)
        protocol.atomic_csv(cell / "history.csv", history)
        output_offset += steps_per_epoch
        print(f"[{condition}] {paths['key']} epoch={epoch + 1:03d}/"
              f"{WARMUP_EPOCHS + continuation_epochs} ce={means['ce']:.5f} "
              f"kd={means['kd']:.5f} sec={entry['epoch_elapsed_sec']:.1f}",
              flush=True)

    final_model_hash = state_hash(model.state_dict())
    protocol.atomic_torch(cell / "checkpoint_final.pt", {
        "model": _to_cpu(model.state_dict()), "condition": condition,
        "final_epoch": WARMUP_EPOCHS + continuation_epochs,
        "run_fingerprint": fingerprint, "student_seed": int(seed),
        "lam_kd": float(lam_kd), "temperature": float(temperature),
        "warmup_state_sha256": warmup["warmup_state_sha256"],
        "final_model_sha256": final_model_hash,
    })
    manifest = {
        "status": "complete", "condition": condition,
        "run_fingerprint": fingerprint, "target_subject_id": int(fold) + 1,
        "feedback_subject_id": int(feedback) + 1,
        "train_uid_sha256": protocol.hash_uids(train_uids),
        "warmup_state_sha256": warmup["warmup_state_sha256"],
        "schedule_sha256": warmup["schedule_sha256"],
        "feedback_schedule_sha256": feedback_schedule_hash,
        "final_model_sha256": final_model_hash,
        "final_epoch": WARMUP_EPOCHS + continuation_epochs,
        "student_seed": int(seed), "lam_kd": float(lam_kd),
        "temperature": float(temperature),
        "elapsed_seconds": time.monotonic() - started,
        "resolved_config_sha256": cfg["resolved_config_sha256"],
        "controller_initial_sha256": None,
    }
    protocol.atomic_json(final_manifest, manifest)
    return manifest


def _load_final_model(paths, condition, cfg, device):
    checkpoint = paths["results"] / condition / "checkpoint_final.pt"
    manifest = paths["results"] / condition / "manifest.json"
    if not checkpoint.is_file() or not manifest.is_file():
        raise FileNotFoundError(f"final condition missing: {checkpoint}")
    info = json.loads(resolve_local_file(manifest).read_text())
    if info.get("status") != "complete" or info.get("final_epoch") != 100:
        raise RuntimeError(f"condition is not a complete epoch100 run: {manifest}")
    saved = torch.load(resolve_local_file(checkpoint), map_location="cpu")
    if saved["run_fingerprint"] != info["run_fingerprint"]:
        raise RuntimeError(f"checkpoint/manifest mismatch: {checkpoint}")
    seed_everything(int(cfg["seed"]), device)
    adapter = _student_adapter(device, cfg)
    model = adapter.build(int(cfg.get("num_classes", 2)))
    model.load_state_dict(saved["model"], strict=True)
    model.eval()
    return model
