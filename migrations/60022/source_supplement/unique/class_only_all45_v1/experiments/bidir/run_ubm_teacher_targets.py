"""Stage 1 (`universal_brain` env): run Universal Brain AP-FT + dual detached WCC probes and cache targets."""
from __future__ import annotations

import os
for _key in (
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
    "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_key] = "1"

import argparse
import fcntl
import json
import random
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import config
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from experiments.bidir import fixed_fewshot as f
from experiments.bidir import wcc_unified_pack4_universal_brain_protocol as p
from models.universal_brain.adapter import UniversalBrainAdapter, class_weights, enforce_threads, make_schedule


def seed_all(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def apply_cosine_lr(opt: torch.optim.Optimizer, epoch_1based: int, total_epochs: int) -> None:
    factor = 0.5 * (1.0 + float(np.cos(np.pi * epoch_1based / total_epochs)))
    for group in opt.param_groups:
        group["lr"] = float(group["base_lr"]) * factor


def run_group(frozen: dict, dataset: str, subject: int, seed: int, gpu: int) -> dict:
    existing = p.validate_target(frozen, dataset, subject, seed)
    if existing is not None:
        return existing

    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError(f"Expected nice >= 10, got {os.getpriority(os.PRIO_PROCESS, 0)}")
    enforce_threads()
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)

    started = time.monotonic()
    params = frozen["parameters"]
    t_cfg = params["teacher"]
    protocol = frozen["protocol"]

    # Load exact canonical broadband split shared with Student CE & existing 45-cell benchmark.
    source, split, cal_uids, test_uids = f.data_for(dataset, subject, seed, protocol)
    ref_ifnet = frozen["student_ce_refs"][p.ref_key("ifnet", dataset, subject, seed)]
    if (
        source.source_manifest_sha256 != ref_ifnet["identity"]["source_manifest_sha256"]
        or p.uid_hash(cal_uids) != ref_ifnet["identity"]["train_uid_sha256"]
        or p.uid_hash(test_uids) != ref_ifnet["identity"]["test_uid_sha256"]
    ):
        raise ValueError(f"Canonical split/source mismatch for {dataset} s{subject} seed{seed}")

    classes = int(config.load_dataset_config(dataset)["num_classes"])
    channels = int(split["x_cal_raw"].shape[1])
    ds_prep = t_cfg["per_dataset_preprocessing"][dataset]
    bandpass = tuple(float(v) for v in ds_prep["bandpass_hz"])
    reference = ds_prep["reference"]

    adapter_cfg = dict(
        dataset_name=dataset,
        protocol="fewshot",
        epochs=int(t_cfg["epochs"]),
        probe_epochs=int(t_cfg["probe_epochs"]),
        probe_lr=float(t_cfg["probe_lr"]),
        probe_weight_decay=float(t_cfg["probe_weight_decay"]),
        lr=float(t_cfg["lr"]),
        weight_decay=float(t_cfg["weight_decay"]),
        label_smoothing=float(t_cfg["label_smoothing"]),
        batch_size=int(t_cfg["batch_size"]),
        class_weights=bool(t_cfg["class_weights"]),
        grad_clip=float(t_cfg["grad_clip"]),
        sample_rate=int(t_cfg["sample_rate"]),
        duration=float(t_cfg["duration"]),
        source_band=tuple(float(v) for v in t_cfg["source_band"]),
        reference=reference,
        bandpass_hz=bandpass,
        seed=int(seed),
    )

    seed_all(seed)
    adapter = UniversalBrainAdapter(device=device, **adapter_cfg)
    # Fit RobustScaler strictly on calibration split only (zero test leakage).
    x_cal = adapter.fit_preprocess(split["x_cal_raw"])
    x_test = adapter.preprocess(split["x_test_raw"])
    y_cal = torch.as_tensor(split["y_cal"], dtype=torch.long)
    n_cal = len(y_cal)
    epochs = int(t_cfg["epochs"])
    probe_epochs = int(t_cfg["probe_epochs"])
    bs = int(t_cfg["batch_size"])

    model = adapter.build(classes)

    # Strictly detached dual probes initialized under fork_rng so teacher RNG is byte-untouched.
    cpu_before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone()

    v4_cfg = params["arms"]["wcc_unified_pack4_v4_folded"]
    def_cfg = params["arms"]["wcc_default_folded"]

    probe_v4 = UnifiedPack4TeacherProbe(
        model,
        "universal_brain",
        classes,
        channels,
        seed + int(v4_cfg["probe_head_seed_offset"]),
        target_steps=int(v4_cfg["target_steps"]),
        seq_tokens=int(t_cfg["seq_tokens"]),
    ).to(device)
    v4_lr = float(v4_cfg["probe_lr"]) * max(1.0, float(v4_cfg["low_shot_lr_ref_trials"]) / float(n_cal))
    probe_v4_opt = torch.optim.AdamW(probe_v4.parameters(), lr=v4_lr, weight_decay=float(v4_cfg["probe_wd"]))
    for g in probe_v4_opt.param_groups:
        g["base_lr"] = v4_lr

    probe_def = UnifiedPack4TeacherProbe(
        model,
        "universal_brain",
        classes,
        channels,
        seed + int(def_cfg["probe_head_seed_offset"]),
        target_steps=int(def_cfg["target_steps"]),
        seq_tokens=int(t_cfg["seq_tokens"]),
    ).to(device)
    def_lr = float(def_cfg["probe_lr"])
    probe_def_opt = torch.optim.AdamW(probe_def.parameters(), lr=def_lr, weight_decay=float(def_cfg["probe_wd"]))
    for g in probe_def_opt.param_groups:
        g["base_lr"] = def_lr

    if not (torch.equal(cpu_before, torch.get_rng_state()) and torch.equal(cuda_before, torch.cuda.get_rng_state(device))):
        raise ValueError("Detached probe initialization altered teacher RNG")

    generator = torch.Generator().manual_seed(int(seed) + 100003)
    loader = DataLoader(
        TensorDataset(x_cal, y_cal, torch.arange(n_cal, dtype=torch.long)),
        batch_size=bs,
        shuffle=True,
        generator=generator,
        num_workers=0,
        drop_last=False,
    )
    weights = class_weights(y_cal.numpy(), classes).to(device) if adapter_cfg["class_weights"] else None
    criterion = nn.CrossEntropyLoss(weight=weights, label_smoothing=float(adapter_cfg["label_smoothing"]))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(adapter_cfg["lr"]),
        weight_decay=float(adapter_cfg["probe_weight_decay"]),
    )
    scheduler = make_schedule(optimizer, epochs, len(loader), probe_epochs, float(adapter_cfg["probe_lr"]))
    if probe_epochs == 0:
        model.unfreeze_encoder()
    else:
        model.freeze_encoder()

    target_steps = int(v4_cfg["target_steps"])
    trial_series = np.empty((epochs, n_cal, classes), dtype=np.float32)
    maps_v4_series = np.empty((epochs, n_cal, classes, target_steps), dtype=np.float32)
    maps_def_series = np.empty((epochs, n_cal, classes, target_steps), dtype=np.float32)

    last_v4_correct = 0
    last_def_correct = 0

    for ep in range(epochs):
        if ep >= probe_epochs:
            model.unfreeze_encoder()
        wd = float(adapter_cfg["weight_decay"] if ep >= probe_epochs else adapter_cfg["probe_weight_decay"])
        for g in optimizer.param_groups:
            g["weight_decay"] = wd
        model.train()
        probe_v4.train()
        probe_def.train()
        v4_correct = 0
        def_correct = 0

        for xb, yb, idx in loader:
            rows = idx.numpy()
            xb_dev = xb.to(device)
            yb_dev = yb.to(device)

            optimizer.zero_grad(set_to_none=True)
            with adapter._autocast():
                _, logits = adapter.forward(model, xb_dev)
                loss = criterion(logits, yb_dev)
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite UBM teacher loss at epoch {ep + 1}")

            # Capture detached teacher logits & probe targets BEFORE optimizer update.
            trial_series[ep, rows] = logits.detach().float().cpu().numpy()
            p_v4_logits, p_v4_maps = probe_v4.take(len(rows))
            p_def_logits, p_def_maps = probe_def.take(len(rows))
            maps_v4_series[ep, rows] = F.adaptive_avg_pool1d(p_v4_maps.detach().float(), target_steps).cpu().numpy()
            maps_def_series[ep, rows] = F.adaptive_avg_pool1d(p_def_maps.detach().float(), target_steps).cpu().numpy()

            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), float(adapter_cfg["grad_clip"]))
            optimizer.step()
            scheduler.step()

            # Update both strictly detached linear probes independently.
            probe_v4_opt.zero_grad(set_to_none=True)
            p_v4_loss = F.cross_entropy(p_v4_logits, yb_dev)
            if not torch.isfinite(p_v4_loss):
                raise FloatingPointError(f"Non-finite probe_v4 loss at epoch {ep + 1}")
            p_v4_loss.backward()
            nn.utils.clip_grad_norm_(probe_v4.parameters(), float(v4_cfg["probe_clip"]))
            probe_v4_opt.step()
            v4_correct += int((p_v4_logits.detach().argmax(-1) == yb_dev).sum())

            probe_def_opt.zero_grad(set_to_none=True)
            p_def_loss = F.cross_entropy(p_def_logits, yb_dev)
            if not torch.isfinite(p_def_loss):
                raise FloatingPointError(f"Non-finite probe_default loss at epoch {ep + 1}")
            p_def_loss.backward()
            nn.utils.clip_grad_norm_(probe_def.parameters(), float(def_cfg["probe_clip"]))
            probe_def_opt.step()
            def_correct += int((p_def_logits.detach().argmax(-1) == yb_dev).sum())

        apply_cosine_lr(probe_v4_opt, ep + 1, epochs)
        apply_cosine_lr(probe_def_opt, ep + 1, epochs)
        last_v4_correct = v4_correct
        last_def_correct = def_correct

    probe_v4.close()
    probe_def.close()

    # Evaluate final epoch teacher on test split.
    _, test_logits = adapter.predict_preprocessed(model, x_test)
    test_pred = test_logits.argmax(axis=1).astype(np.int64)
    y_test = np.asarray(split["y_test"], dtype=np.int64)
    t_metrics = p.metrics(y_test, test_pred)

    for name, arr in (("trial", trial_series), ("maps_v4", maps_v4_series), ("maps_default", maps_def_series), ("test_logits", test_logits)):
        if not np.isfinite(arr).all():
            raise FloatingPointError(f"Non-finite values in {name}")

    npath = p.target_npz(dataset, subject, seed)
    npath.parent.mkdir(parents=True, exist_ok=True)
    tmp_npz = npath.with_name(npath.stem + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(
        tmp_npz,
        trial=trial_series,
        maps_v4=maps_v4_series,
        maps_default=maps_def_series,
        test_logits=test_logits.astype(np.float32),
        test_pred=test_pred,
        y_cal=np.asarray(split["y_cal"], dtype=np.int64),
        y_test=y_test,
        uids_cal=np.asarray(cal_uids, dtype=str),
        uids_test=np.asarray(test_uids, dtype=str),
    )
    tmp_npz.replace(npath)

    elapsed = time.monotonic() - started
    manifest = dict(
        tag=p.TAG,
        frozen_sha256=p.digest(frozen),
        dataset=dataset,
        subject=subject,
        seed=seed,
        classes=classes,
        channels=channels,
        n_cal=n_cal,
        n_test=len(y_test),
        teacher_epochs=epochs,
        preprocessing=dict(reference=reference, bandpass_hz=list(bandpass), provenance=adapter.preprocessor.provenance()),
        source_manifest_sha256=source.source_manifest_sha256,
        cal_uid_sha256=p.uid_hash(cal_uids),
        test_uid_sha256=p.uid_hash(test_uids),
        npz_path=str(npath),
        npz_sha256=p.sha(npath),
        teacher_metrics=t_metrics,
        probe_v4_final_train_acc=float(last_v4_correct / n_cal * 100.0),
        probe_default_final_train_acc=float(last_def_correct / n_cal * 100.0),
        elapsed_seconds=elapsed,
        environment=dict(torch=torch.__version__, cuda=torch.version.cuda, gpu=gpu, nice=os.getpriority(os.PRIO_PROCESS, 0)),
    )
    p.write_json(p.target_manifest(dataset, subject, seed), manifest)

    del model, probe_v4, probe_def, optimizer, probe_v4_opt, probe_def_opt, scheduler
    torch.cuda.empty_cache()
    print(
        json.dumps(
            dict(
                stage="teacher",
                dataset=dataset,
                subject=subject,
                seed=seed,
                teacher_acc=round(t_metrics["accuracy"], 2),
                probe_v4_tr=round(manifest["probe_v4_final_train_acc"], 1),
                probe_def_tr=round(manifest["probe_default_final_train_acc"], 1),
                seconds=round(elapsed, 1),
            )
        ),
        flush=True,
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("single", "worker"), required=True)
    parser.add_argument("--dataset", choices=tuple(p.DATASETS.keys()))
    parser.add_argument("--subject", type=int)
    parser.add_argument("--seed", type=int, choices=p.SEEDS)
    parser.add_argument("--worker-index", type=int, default=0)
    parser.add_argument("--worker-count", type=int, default=1)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--folder")
    args = parser.parse_args()

    frozen = p.freeze()
    if args.mode == "single":
        if args.dataset is None or args.subject is None or args.seed is None:
            raise ValueError("--dataset, --subject, and --seed are required for single mode")
        run_group(frozen, args.dataset, args.subject, args.seed, args.gpu)
        return

    all_groups = p.groups()
    mine = [g for idx, g in enumerate(all_groups) if idx % args.worker_count == args.worker_index]
    for g in mine:
        lock_path = p.target_base(g["dataset"], g["subject"], g["seed"]).with_suffix(".lock")
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        with lock_path.open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run_group(frozen, g["dataset"], g["subject"], g["seed"], args.gpu)


if __name__ == "__main__":
    main()
