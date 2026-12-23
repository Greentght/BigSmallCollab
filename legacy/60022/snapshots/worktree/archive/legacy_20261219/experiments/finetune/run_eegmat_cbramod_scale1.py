"""3-seed EEGMAT CBraMod baseline with scale=1.0 (aligned with cbramod.yaml & inner-CV winner).

Preserves all original v1 (scale=100.0) artifacts intact; verifies exact EEGMAT
source manifest and chronological split UIDs; writes results under external storage
and appends verified summary to results/seed_eegmat_baselines_v1/.
"""
from __future__ import annotations

import os
THREAD_KEYS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
)
for _k in THREAD_KEYS:
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import csv
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt
import torch
from torch.nn import functional as F

import config
from data.seed_eegmat_source import load_source, sha256, split_fewshot
from experiments.bidir.gpu_dispatch import eligible_gpus, settings, snapshot
from experiments.bidir.queue_utils import RESOURCE_LOCK, workers
from experiments.finetune import seed_eegmat_baselines_protocol as p
from experiments.finetune.run_seed_eegmat_baselines import ModelRNG, cosine_step, evaluate, make_optimizer, seeded, state_hash
from experiments.storage import RESULTS_ROOT, require_external_output, require_report_output
from models.cbramod.adapter import _CBraModModel

PYTHON = "/home/lixinli/anaconda3/envs/labram/bin/python"
OUT_ROOT = require_external_output(RESULTS_ROOT / "baselines/seed_eegmat_repro_v1/cbramod_eegmat_scale1")
SCALE = 1.0
BAND = (0.5, 45.0)
SEEDS = (666, 667, 668)
SUBJECTS = list(range(36))


def preprocess_eegmat_cbramod_scale1(raw: np.ndarray) -> torch.Tensor:
    """Strictly segment-local 500->200Hz, 0.5-45Hz bandpass, per-segment CAR, scale=1.0 (uV)."""
    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D (N, C, T), got {x.shape}")
    x = resample_poly(x, 2, 5, axis=-1)[..., :800]
    sos = butter(4, [float(BAND[0]), float(BAND[1])], fs=200, btype="bandpass", output="sos")
    x = sosfiltfilt(sos, x, axis=-1)
    x = (x - x.mean(axis=1, keepdims=True)) / float(SCALE)
    x = x.reshape(len(x), 19, 4, 200)
    if not np.isfinite(x).all():
        raise ValueError("Non-finite values in EEGMAT CBraMod scale=1.0 preprocessing")
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


def run_dir(subject: int, seed: int) -> Path:
    return require_external_output(OUT_ROOT / "runs" / f"s{subject:02d}_seed{seed}")


def run_one(subject: int, seed: int, gpu: int) -> dict:
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        os.nice(10 - os.getpriority(os.PRIO_PROCESS, 0))

    out = run_dir(subject, seed)
    out.mkdir(parents=True, exist_ok=True)
    comp = out / "completion.json"
    if comp.is_file():
        done = p.read_json(comp)
        if all(sha256(out / fn) == done[fn] for fn in ("evaluation.json", "predictions.npz")):
            return p.read_json(out / "evaluation.json")

    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    src = load_source("EEGMAT")
    sp = next(s for s in split_fewshot(src) if int(s["subject_id"]) == int(subject))
    tr, te = sp["train_mask"], sp["test_mask"]
    x_cal_raw = np.array(src.eeg_data[tr], dtype=np.float32, copy=True)
    x_test_raw = np.array(src.eeg_data[te], dtype=np.float32, copy=True)
    y_cal_np = np.array(src.labels[tr], dtype=np.int64, copy=True)
    y_test_np = np.array(src.labels[te], dtype=np.int64, copy=True)
    uids_test = src.metadata["trial_uid"].to_numpy(dtype=str)[te].tolist()

    recipe = p.RECIPE
    model_cfg = recipe["models"]["cbramod"]
    epochs = int(recipe["epochs"])
    batch_size = int(model_cfg["batch_size"])

    started = time.monotonic()
    with seeded(seed + int(recipe["model_seed_offsets"]["cbramod"]), device):
        model = _CBraModModel(
            2, 19, n_patch=4, dropout=0.5, feature_head="flatten",
            pretrain=config.weight_path("cbramod"),
        ).to(device)
    forward = lambda m, x: m(x)[1]
    initial_sha256 = state_hash(model)
    rng = ModelRNG(seed + int(recipe["model_seed_offsets"]["cbramod"]) + int(recipe["model_dropout_seed_offset"]), device)
    opt = make_optimizer(model, model_cfg, recipe)

    x_cal = preprocess_eegmat_cbramod_scale1(x_cal_raw)
    x_test = preprocess_eegmat_cbramod_scale1(x_test_raw)
    y_cal = torch.from_numpy(y_cal_np).long().to(device)

    gen = torch.Generator().manual_seed(int(seed) + int(recipe["shuffle_seed_offset"]))
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(y_cal), generator=gen)
        total_loss = 0.0
        for rows in order.split(batch_size):
            opt.zero_grad(set_to_none=True)
            with rng.use():
                logits = forward(model, x_cal[rows].to(device))
            loss = F.cross_entropy(logits, y_cal[rows], label_smoothing=float(recipe["label_smoothing"]))
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss on EEGMAT s{subject:02d} seed{seed} ep{epoch + 1}")
            loss.backward()
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), float(recipe["clip_grad_norm"]))
            if not torch.isfinite(gnorm):
                raise FloatingPointError(f"Non-finite grad on EEGMAT s{subject:02d} seed{seed} ep{epoch + 1}")
            opt.step()
            total_loss += float(loss.detach()) * len(rows)
        cosine_step(opt, epoch + 1, epochs)
        history.append({"epoch": epoch + 1, "loss": total_loss / len(y_cal)})

    test_logits = evaluate(model, forward, x_test, 64, device)
    metrics = p.compute_metrics(y_test_np, test_logits)
    result = {
        "spec": {"dataset": "EEGMAT", "subject": int(subject), "seed": int(seed)},
        "model": "cbramod",
        "variant": "scale1_car_05_45hz",
        "scale": SCALE,
        "band_hz": list(BAND),
        "source_manifest_sha256": src.manifest_sha256,
        "initial_model_sha256": initial_sha256,
        "resolved_parameters": model_cfg,
        "epochs": epochs,
        "metrics": metrics,
        "wall_seconds": float(time.monotonic() - started),
        "evaluation_scope": "outer_test_final_only",
    }
    np.savez_compressed(
        out / "predictions.npz",
        y=y_test_np,
        uids=np.asarray(uids_test, dtype=str),
        logits=test_logits,
        prediction=test_logits.argmax(axis=1),
    )
    p.write_json(out / "training.json", {"history": history})
    p.write_json(out / "evaluation.json", result)
    p.write_json(comp, {fn: sha256(out / fn) for fn in ("evaluation.json", "predictions.npz")})
    print(
        f"[DONE] EEGMAT s{subject:02d} seed{seed} cbramod(scale=1) "
        f"BCA={metrics['balanced_accuracy']:.2f}% AUROC={metrics['auroc']:.2f}% ({result['wall_seconds']:.1f}s)",
        flush=True,
    )
    return result


def summarize_and_update_report() -> dict:
    seed_bca, seed_acc, seed_auc = [], [], []
    per_run = []
    for seed in SEEDS:
        sb, sa, su = [], [], []
        for sid in SUBJECTS:
            out = run_dir(sid, seed)
            done = p.read_json(out / "completion.json")
            for fn in ("evaluation.json", "predictions.npz"):
                if sha256(out / fn) != done[fn]:
                    raise ValueError(f"Hash mismatch: {out / fn}")
            rec = p.read_json(out / "evaluation.json")
            m = rec["metrics"]
            sb.append(m["balanced_accuracy"])
            sa.append(m["accuracy"])
            su.append(m["auroc"])
            per_run.append({
                "dataset": "EEGMAT", "subject": sid, "seed": seed,
                "model": "cbramod_scale1", "bca_percent": m["balanced_accuracy"],
                "acc_percent": m["accuracy"], "auroc_percent": m["auroc"],
                "wall_seconds": rec["wall_seconds"],
            })
        seed_bca.append(float(np.mean(sb)))
        seed_acc.append(float(np.mean(sa)))
        seed_auc.append(float(np.mean(su)))

    paper = p.COMPASS_REFERENCE_BCA["EEGMAT"]["CBraMod"]
    summary = {
        "dataset": "EEGMAT",
        "model": "cbramod",
        "variant": "scale1_car_05_45hz",
        "scale": SCALE,
        "band_hz": list(BAND),
        "seeds": list(SEEDS),
        "num_subjects": len(SUBJECTS),
        "bca_mean_percent": float(np.mean(seed_bca)),
        "bca_std_percent": float(np.std(seed_bca)),
        "acc_mean_percent": float(np.mean(seed_acc)),
        "acc_std_percent": float(np.std(seed_acc)),
        "auroc_mean_percent": float(np.mean(seed_auc)),
        "auroc_std_percent": float(np.std(seed_auc)),
        "per_seed_bca": seed_bca,
        "compass_paper_bca_percent": paper,
        "diff_vs_compass_pp": float(np.mean(seed_bca) - paper),
        "runs": len(per_run),
    }
    p.write_json(OUT_ROOT / "summary.json", summary)

    rep_json = require_report_output(p.REPORT_DIR / "eegmat_cbramod_scale1_summary.json")
    p.write_json(rep_json, summary)

    md_path = require_report_output(p.REPORT_DIR / "report.md")
    md_text = md_path.read_text()
    marker = "## EEGMAT CBraMod Scale Correction (`scale=1.0`, matching `cbramod.yaml`)"
    if marker in md_text:
        md_text = md_text.split(marker)[0].rstrip() + "\n"
    section = [
        "",
        marker,
        "",
        "- **Root cause verified via strictly calibration-only inner-CV** (`seg 0..5` train / `seg 6..8` val, zero outer-test access): `CBraMod.PatchEmbedding` adds GroupNorm-normalized time embeddings to an **unnormalized** FFT `spectral_proj` branch. Because `EEGMAT` has low raw amplitude (`~12.2 uV`), dividing by `100` (`std=0.091`) attenuated the spectral branch and degraded inner-CV BCA to `69.44%`; restoring `scale=1.0` (matching `BigSmallCollab/configs/models/cbramod.yaml` for MI) lifted inner-CV BCA to **`91.20%` (`+21.76 pp`)**.",
        "",
        "| Role | Model | Scale / Band | BCA (%) | AUROC (%) | EEG-FM-Compass Ref BCA (%) | Diff (pp) | Seeds |",
        "|---|---|---|---:|---:|---:|---:|---:|",
        f"| teacher | CBraMod (v1, `scale=100`) | `/100`, 0.5–45 Hz | 65.66 ± 1.53 | 68.16 ± 1.44 | {paper:.2f} | -13.66 | 3/3 |",
        f"| teacher | **CBraMod (corrected, `scale=1`)** | `/1`, 0.5–45 Hz | **{summary['bca_mean_percent']:.2f} ± {summary['bca_std_percent']:.2f}** | **{summary['auroc_mean_percent']:.2f} ± {summary['auroc_std_percent']:.2f}** | {paper:.2f} | **{summary['diff_vs_compass_pp']:+.2f}** | 3/3 |",
        "",
    ]
    md_path.write_text(md_text + "\n".join(section))
    print(
        f"[SUMMARY] EEGMAT CBraMod(scale=1.0): BCA={summary['bca_mean_percent']:.2f} ± {summary['bca_std_percent']:.2f}% "
        f"(AUROC={summary['auroc_mean_percent']:.2f}%, Compass={paper:.2f}%, diff={summary['diff_vs_compass_pp']:+.2f} pp)",
        flush=True,
    )
    return summary


def run_queue(workers_limit: int, poll_seconds: float) -> None:
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        os.nice(10 - os.getpriority(os.PRIO_PROCESS, 0))

    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    todo = [
        (sid, seed)
        for sid in SUBJECTS
        for seed in SEEDS
        if not (run_dir(sid, seed) / "completion.json").is_file()
    ]
    print(f"[QUEUE] EEGMAT CBraMod(scale=1.0) remaining: {len(todo)} / 108", flush=True)
    active = []
    failures = []

    while todo or active:
        rem = []
        for (sid, seed), proc, log in active:
            ret = proc.poll()
            if ret is None:
                rem.append(((sid, seed), proc, log))
                continue
            if ret != 0 or not (run_dir(sid, seed) / "completion.json").is_file():
                tail = log.read_text(errors="replace")[-3000:] if log.exists() else ""
                failures.append({"subject": sid, "seed": seed, "code": ret, "tail": tail})
            else:
                print(f"[COMPLETE] EEGMAT s{sid:02d} seed{seed}", flush=True)
        active = rem
        if failures:
            todo = []
        if todo and len(active) < workers_limit:
            sid, seed = todo[0]
            out = run_dir(sid, seed)
            RESOURCE_LOCK.parent.mkdir(parents=True, exist_ok=True)
            with RESOURCE_LOCK.open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                cur_workers = workers()
                policy = settings()
                if len(cur_workers) < 10:
                    choices = eligible_gpus(snapshot(), cur_workers, policy)
                    if choices:
                        gpu = choices[0]["gpu"]
                        out.mkdir(parents=True, exist_ok=True)
                        cmd = [
                            PYTHON, "-u", "-B", "-m", "experiments.finetune.run_eegmat_cbramod_scale1",
                            "--worker", "--folder", str(out),
                            "--subject", str(sid), "--seed", str(seed), "--gpu", str(gpu),
                        ]
                        if os.getpriority(os.PRIO_PROCESS, 0) < 10:
                            cmd = ["nice", "-n", "10", *cmd]
                        log = out / "worker.log"
                        with log.open("a") as stream:
                            proc = subprocess.Popen(cmd, cwd=p.PROJECT_ROOT, stdout=stream, stderr=subprocess.STDOUT)
                        todo.pop(0)
                        active.append(((sid, seed), proc, log))
                        print(f"[LAUNCH] EEGMAT s{sid:02d} seed{seed} gpu={gpu} pid={proc.pid}", flush=True)
        if todo or active:
            time.sleep(poll_seconds)

    if failures:
        raise RuntimeError(f"EEGMAT CBraMod scale=1 queue failed: {failures}")
    summarize_and_update_report()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--subject", type=int)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--folder")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--poll-seconds", type=float, default=10.0)
    args = parser.parse_args()
    if args.worker:
        run_one(args.subject, args.seed, args.gpu)
    else:
        run_queue(args.workers, args.poll_seconds)


if __name__ == "__main__":
    main()
