"""Frozen protocol for SEED and EEGMAT standalone baseline reproduction.

Teachers: CBraMod and NeuroGPT only (no LaBraM; zero pretraining leakage on
both SEED and EEGMAT per EEG-FM-Compass Table 3).
Students: IFNet, EEGNet (ResidualEEGNet), ADFCNN.
Traditional ML parity check: CSP+LDA (EEG-FM-Compass reference baseline).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

THREAD_KEYS = (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    "NUMBA_NUM_THREADS", "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
)
for _k in THREAD_KEYS:
    os.environ[_k] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import torch
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

import config
from data.seed_eegmat_source import load_source, sha256, split_fewshot
from experiments.storage import (
    PROJECT_ROOT, REPORTS_ROOT, RESULTS_ROOT,
    require_external_output, require_report_output,
)

ROOT = require_external_output(RESULTS_ROOT / "baselines/seed_eegmat_repro_v1")
REPORT_DIR = require_report_output(REPORTS_ROOT / "seed_eegmat_baselines_v1/report.md").parent

TEACHERS = ("cbramod", "neurogpt")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
MODELS = TEACHERS + STUDENTS
NAMES = {
    "cbramod": "CBraMod",
    "neurogpt": "NeuroGPT",
    "ifnet": "IFNet",
    "eegnet": "EEGNet",
    "adfcnn": "ADFCNN",
}
SEEDS = (666, 667, 668)

# Exact EEG-FM-Compass Table 3 within-subject few-shot full-FT reference numbers (BCA %)
COMPASS_REFERENCE_BCA = {
    "SEED": {
        "CSP_LDA": 53.38,
        "EEGNet": 52.12,
        "CBraMod": 55.82,
        "NeuroGPT": 55.90,
    },
    "EEGMAT": {
        "CSP_LDA": 95.60,
        "EEGNet": 60.57,
        "CBraMod": 79.32,
        "NeuroGPT": 71.22,
    },
}

DATASET_SPECS = {
    "SEED": {
        "subjects": list(range(1, 16)),   # 1..15
        "channels": 62,
        "classes": 3,
        "native_fs": 200,
        "duration_seconds": 1.0,
        "samples_200": 200,
        "samples_250": 250,
        "cbramod_n_patch": 1,
        "ifnet_patch_size": 25,
        "broadband_hz": [0.5, 75.0],
        "student_band_hz": [4.0, 40.0],
        "ifnet_bands_hz": [[4.0, 16.0], [16.0, 40.0]],
        "weighted_ce": False,
        "primary_metric": "balanced_accuracy",
    },
    "EEGMAT": {
        "subjects": list(range(0, 36)),   # 0..35
        "channels": 19,
        "classes": 2,
        "native_fs": 500,
        "duration_seconds": 4.0,
        "samples_200": 800,
        "samples_250": 1000,
        "cbramod_n_patch": 4,
        "ifnet_patch_size": 125,
        "broadband_hz": [0.5, 45.0],
        "student_band_hz": [4.0, 40.0],
        "ifnet_bands_hz": [[4.0, 16.0], [16.0, 40.0]],
        "weighted_ce": False,
        "primary_metric": "balanced_accuracy",
    },
}

# Exact locked BigSmallCollab native CE recipes (identical to p300_ssvep_wcc_v4_27cell.yaml)
RECIPE = {
    "epochs": 100,
    "seeds": list(SEEDS),
    "scheduler": "epoch_cosine",
    "optimizer_eps": 1e-8,
    "optimizer_betas": [0.9, 0.999],
    "clip_grad_norm": 1.0,
    "label_smoothing": 0.0,
    "numerics": {"matmul_allow_tf32": False, "cudnn_allow_tf32": False},
    "model_dropout_seed_offset": 40001,
    "shuffle_seed_offset": 100003,
    "model_seed_offsets": {
        "cbramod": 0,
        "neurogpt": 0,
        "ifnet": 1009,
        "eegnet": 2017,
        "adfcnn": 3019,
    },
    "architecture": {
        "cbramod": {"dropout": 0.5, "feature_head": "flatten", "scale": 100.0, "normalization": "per_trial_car"},
        "neurogpt": {"head_dropout": 0.5, "normalization": "per_trial_channel_zscore"},
        "ifnet": {"use_filter_bank": True},
        "eegnet": {},
        "adfcnn": {},
    },
    "models": {
        "cbramod": {"optimizer": "adamw", "lr": 0.0003, "weight_decay": 0.1, "batch_size": 16},
        "neurogpt": {"optimizer": "adamw", "lr": 0.0005, "weight_decay": 0.01, "batch_size": 16},
        "ifnet": {"optimizer": "adamw", "lr": 0.001, "weight_decay": 0.01, "batch_size": 16},
        "eegnet": {"optimizer": "adam", "lr": 0.001, "weight_decay": 0.0001, "batch_size": 32},
        "adfcnn": {"optimizer": "adam", "lr": 0.001, "weight_decay": 0.0001, "batch_size": 32},
    },
    "datasets": DATASET_SPECS,
}


def digest(value) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def read_json(path: Path) -> dict:
    return json.loads(Path(path).read_text())


def write_json(path: Path, value: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(
        json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n"
    )
    tmp.replace(path)


def groups(datasets: tuple[str, ...] = ("SEED", "EEGMAT")) -> list[dict]:
    out = []
    for ds in datasets:
        for sid in DATASET_SPECS[ds]["subjects"]:
            for seed in SEEDS:
                out.append({"dataset": ds, "subject": int(sid), "seed": int(seed)})
    return out


def group_folder(spec: dict) -> Path:
    ds = spec["dataset"]
    if ds not in DATASET_SPECS or spec["subject"] not in DATASET_SPECS[ds]["subjects"] or spec["seed"] not in SEEDS:
        raise ValueError(f"Spec outside frozen matrix: {spec}")
    return require_external_output(ROOT / "runs" / ds / f"s{spec['subject']:02d}_seed{spec['seed']}")


def run_folder(spec: dict, model: str) -> Path:
    if model not in MODELS:
        raise ValueError(f"Unsupported model: {model}")
    return group_folder(spec) / model


def load_split(spec: dict):
    source = load_source(spec["dataset"])
    split = next(sp for sp in split_fewshot(source) if int(sp["subject_id"]) == int(spec["subject"]))
    tr, te = split["train_mask"], split["test_mask"]
    return source, {
        "x_cal": np.array(source.eeg_data[tr], dtype=np.float32, copy=True),
        "x_test": np.array(source.eeg_data[te], dtype=np.float32, copy=True),
        "y_cal": np.array(source.labels[tr], dtype=np.int64, copy=True),
        "y_test": np.array(source.labels[te], dtype=np.int64, copy=True),
        "uids_cal": source.metadata["trial_uid"].to_numpy(dtype=str)[tr].tolist(),
        "uids_test": source.metadata["trial_uid"].to_numpy(dtype=str)[te].tolist(),
        "leakage_audit": split["leakage_audit"],
    }


def preprocess(raw: np.ndarray, model: str, dataset: str) -> torch.Tensor:
    """Strictly segment-local preprocessing along time or single-segment channels.

    ZERO statistics ever cross segment boundaries (immune to train/test leakage).
    """
    spec = DATASET_SPECS[dataset]
    native_fs = int(spec["native_fs"])
    target_fs = 200 if model == "cbramod" else 250
    target_len = int(spec["samples_200"] if target_fs == 200 else spec["samples_250"])

    x = np.asarray(raw, dtype=np.float64)
    if x.ndim != 3:
        raise ValueError(f"Expected 3D (N, C, T), got {x.shape}")

    if target_fs != native_fs:
        g = int(np.gcd(target_fs, native_fs))
        x = resample_poly(x, target_fs // g, native_fs // g, axis=-1)
    if x.shape[-1] < target_len:
        raise ValueError(f"Resampled length {x.shape[-1]} < required {target_len}")
    x = x[..., :target_len]

    if model == "ifnet":
        bands = [tuple(b) for b in spec["ifnet_bands_hz"]]
        order = 5
    elif model in ("eegnet", "adfcnn"):
        bands = [tuple(spec["student_band_hz"])]
        order = 4
    else:
        bands = [tuple(spec["broadband_hz"])]
        order = 4

    filtered = []
    nyq = target_fs / 2.0
    for low, high in bands:
        high_eff = min(float(high), nyq - 1.0)
        sos = butter(order, [float(low), high_eff], fs=target_fs, btype="bandpass", output="sos")
        filtered.append(sosfiltfilt(sos, x, axis=-1))
    x = np.concatenate(filtered, axis=1)

    if model == "cbramod":
        x = (x - x.mean(axis=1, keepdims=True)) / 100.0
        x = x.reshape(len(x), x.shape[1], int(spec["cbramod_n_patch"]), 200)
    elif model == "neurogpt":
        mean = x.mean(axis=-1, keepdims=True)
        std = np.maximum(x.std(axis=-1, keepdims=True), 1e-6)
        x = (x - mean) / std

    if not np.isfinite(x).all():
        raise ValueError(f"Non-finite values after preprocessing {dataset}/{model}")
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))


def compute_metrics(y: np.ndarray, logits: np.ndarray) -> dict:
    if logits.ndim != 2 or len(y) != len(logits) or not np.isfinite(logits).all():
        raise ValueError("Invalid logits for metric computation")
    pred = logits.argmax(axis=1)
    out = {
        "balanced_accuracy": float(100.0 * balanced_accuracy_score(y, pred)),
        "accuracy": float(100.0 * accuracy_score(y, pred)),
        "auroc": None,
    }
    if logits.shape[1] == 2:
        out["auroc"] = float(100.0 * roc_auc_score(y == 1, logits[:, 1] - logits[:, 0]))
    return out


def code_records() -> dict:
    files = {
        Path(__file__),
        PROJECT_ROOT / "data/seed_eegmat_source.py",
        PROJECT_ROOT / "experiments/finetune/run_seed_eegmat_baselines.py",
        PROJECT_ROOT / "experiments/storage.py",
        PROJECT_ROOT / "config.py",
        PROJECT_ROOT / "models/base.py",
    }
    for name in MODELS:
        files.update((PROJECT_ROOT / "models" / name).rglob("*.py"))
    return {str(fp.relative_to(PROJECT_ROOT)): sha256(fp) for fp in sorted(files)}


def prepare() -> dict:
    sources = {}
    splits_meta = {}
    for ds in ("SEED", "EEGMAT"):
        src = load_source(ds)
        sources[ds] = {"manifest_sha256": src.manifest_sha256, "manifest": src.manifest}
        for sp in split_fewshot(src):
            tr, te = sp["train_mask"], sp["test_mask"]
            splits_meta[f"{ds}:{int(sp['subject_id'])}"] = {
                "cal_uid_sha256": digest(src.metadata["trial_uid"].to_numpy(dtype=str)[tr].tolist()),
                "test_uid_sha256": digest(src.metadata["trial_uid"].to_numpy(dtype=str)[te].tolist()),
                "n_cal": int(tr.sum()),
                "n_test": int(te.sum()),
                "leakage_audit": sp["leakage_audit"],
            }
    weights = {
        t: {"path": str(config.weight_path(t)), "sha256": sha256(Path(config.weight_path(t)))}
        for t in TEACHERS
    }
    frozen = {
        "schema": 1,
        "recipe": RECIPE,
        "code": code_records(),
        "sources": sources,
        "splits": splits_meta,
        "weights": weights,
    }
    ROOT.mkdir(parents=True, exist_ok=True)
    frozen_path = ROOT / "frozen.json"
    if frozen_path.exists():
        if read_json(frozen_path) != frozen:
            raise ValueError("Frozen baseline experiment changed; preserve old results and investigate")
    else:
        write_json(frozen_path, frozen)
    write_json(
        ROOT / "manifest.json",
        {
            "frozen_sha256": digest(frozen),
            "groups": groups(),
            "models": list(MODELS),
            "seeds": list(SEEDS),
            "total_groups": len(groups()),
            "total_trainings": len(groups()) * len(MODELS),
            "no_outer_test_selection": True,
        },
    )
    return frozen


def verify_frozen(frozen: dict) -> None:
    if frozen["recipe"] != RECIPE or frozen["code"] != code_records():
        raise ValueError("Frozen recipe or source code changed")
    for rec in frozen["weights"].values():
        if sha256(Path(rec["path"])) != rec["sha256"]:
            raise ValueError("Official pretrained teacher checkpoint changed")


def validate_run(path: Path, frozen: dict, spec: dict, model: str) -> dict | None:
    path = Path(path)
    if not (path / "completion.json").exists():
        if (path / "evaluation.json").exists():
            raise ValueError(f"Incomplete run artifact without completion.json: {path}")
        return None
    done = read_json(path / "completion.json")
    for name in ("evaluation.json", "predictions.npz"):
        if sha256(path / name) != done[name]:
            raise ValueError(f"Hash mismatch in {path / name}")
    result = read_json(path / "evaluation.json")
    if (
        result["spec"] != spec
        or result["model"] != model
        or result["frozen_sha256"] != digest(frozen)
    ):
        raise ValueError(f"Result identity mismatch at {path}")
    split_rec = frozen["splits"][f"{spec['dataset']}:{spec['subject']}"]
    with np.load(path / "predictions.npz", allow_pickle=False) as arr:
        if digest(arr["uids"].tolist()) != split_rec["test_uid_sha256"] or len(arr["y"]) != split_rec["n_test"]:
            raise ValueError(f"Test UID identity mismatch at {path}")
        if compute_metrics(arr["y"], arr["logits"]) != result["metrics"]:
            raise ValueError(f"Metrics disagree with saved logits at {path}")
    return result


def group_complete(spec: dict, frozen: dict) -> bool:
    return all(validate_run(run_folder(spec, m), frozen, spec, m) is not None for m in MODELS)


if __name__ == "__main__":
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    frozen = prepare()
    print(json.dumps({
        "frozen_sha256": digest(frozen),
        "total_groups": len(groups()),
        "total_trainings": len(groups()) * len(MODELS),
    }))
