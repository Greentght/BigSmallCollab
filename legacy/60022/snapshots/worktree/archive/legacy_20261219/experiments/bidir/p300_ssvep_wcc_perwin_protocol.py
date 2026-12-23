"""Frozen protocol for 27-cell P300/SSVEP Per-Window Independent 4-Block WCC + Class-Weighted KD."""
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
for _key in THREAD_KEYS:
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import numpy as np
import torch
from torch.nn import functional as F
import yaml
from scipy.signal import butter, resample_poly, sosfiltfilt
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

import config
from data.p300_ssvep_source import load_source, sha256, split_dataset_fewshot
from experiments.storage import (
    DATA_CACHE_ROOT, PROJECT_ROOT, REPORTS_ROOT,
    RESULTS_ROOT, require_external_output, require_report_output,
)

ROOT = require_external_output(RESULTS_ROOT / "bidir/p300_ssvep_wcc_perwin_27cell_v1")
CACHE = require_external_output(DATA_CACHE_ROOT / "p300_ssvep_wcc_perwin_27cell_v1/teacher_targets")
REPORT = require_report_output(REPORTS_ROOT / "p300_ssvep_wcc_perwin_27cell_v1/report.md").parent
PARAMETERS = PROJECT_ROOT / "configs/methods/p300_ssvep_wcc_perwin_27cell.yaml"
TEACHERS = ("cbramod", "neurogpt", "labram")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
NAMES = dict(
    cbramod="CBraMod", neurogpt="NeuroGPT", labram="LaBraM",
    ifnet="IFNet", eegnet="EEGNet", adfcnn="ADFCNN",
)
DATASETS = dict(BNCI2014008=8, BNCI2014009=10, Nakanishi2015=10)
SEEDS = (666, 667, 668)
ARMS = ("direct_fc_kd", "aux_fc_folded", "wcc_perwin_pack_folded")
OFFSETS = dict(cbramod=0, neurogpt=0, labram=0, ifnet=1009, eegnet=2017, adfcnn=3019)
DATASET_HEAD_LR = dict(BNCI2014008=1.0, BNCI2014009=5.0, Nakanishi2015=5.0)
MODULE = dict(
    kd_weight=0.5, temperature=4.0, warmup_epochs=5, ramp_epochs=5,
    use_entropy_gate=True, aux_ce_weight=0.0, alpha=0.5, target_steps=4,
    head_mode="pack", per_window_independent=True, p300_token_slicing="4tok_zeropad",
    class_weighted_kd=True, probe_lr=0.0003, probe_wd=0.1, probe_clip=1.0,
    head_seed_offset=910007, probe_head_seed_offset=920003,
)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def settings():
    cfg = yaml.safe_load(PARAMETERS.read_text())
    if cfg["optimizer_eps"] != 1e-8 or cfg["optimizer_betas"] != [0.9, 0.999]:
        raise ValueError("Optimizer epsilon/betas mismatch")
    if cfg["numerics"] != dict(matmul_allow_tf32=False, cudnn_allow_tf32=False):
        raise ValueError("Literal folding requires full-FP32 deterministic numerics")
    if cfg["epochs"] != 100 or cfg["seeds"] != list(SEEDS) or cfg["module"] != MODULE:
        raise ValueError("Locked per-window WCC recipe changed")
    if cfg["dataset_head_lr_mult"] != DATASET_HEAD_LR or cfg["model_seed_offsets"] != OFFSETS:
        raise ValueError("Dataset head learning rate multipliers or model seed offsets changed")
    native = {
        "cbramod": dict(optimizer="adamw", lr=0.0003, weight_decay=0.1, batch_size=16),
        "neurogpt": dict(optimizer="adamw", lr=0.0005, weight_decay=0.01, batch_size=16),
        "labram": dict(optimizer="adamw", lr=0.0003, weight_decay=0.1, batch_size=16),
        "ifnet": dict(optimizer="adamw", lr=0.001, weight_decay=0.01, batch_size=16),
        "eegnet": dict(optimizer="adam", lr=0.001, weight_decay=0.0001, batch_size=32),
        "adfcnn": dict(optimizer="adam", lr=0.001, weight_decay=0.0001, batch_size=32),
    }
    for arm in ("teacher_ce", "student_ce", *ARMS):
        names = TEACHERS if arm == "teacher_ce" else STUDENTS
        if cfg["methods"][arm]["models"] != {n: native[n] for n in names}:
            raise ValueError(f"Native model recipe changed: {arm}")
    if cfg["methods"][ARMS[-1]]["module"] != MODULE:
        raise ValueError("WCC method must own its complete locked module entry")
    for arm in ARMS[:2]:
        expected = {k: MODULE[k] for k in ("kd_weight", "temperature", "warmup_epochs", "ramp_epochs", "use_entropy_gate", "class_weighted_kd")}
        if arm == "aux_fc_folded":
            expected.update(alpha=0.5, head_lr_mult=1.0)
        if cfg["methods"][arm]["module"] != expected:
            raise ValueError(f"KD control recipe changed: {arm}")
    for ds, (fraction, samples, channels, classes) in {
        "BNCI2014008": (0.05, 250, 8, 2),
        "BNCI2014009": (0.10, 200, 16, 2),
        "Nakanishi2015": (0.8, 1000, 8, 12),
    }.items():
        expected = dict(
            fraction=fraction, samples_250=samples, channels=channels, classes=classes,
            selected_session="0train" if classes == 2 else None, weighted_ce=(classes == 2),
        )
        if cfg["datasets"][ds] != expected:
            raise ValueError(f"Dataset protocol changed: {ds}")
    return cfg


def groups():
    return [
        dict(dataset=ds, subject=s, seed=z)
        for ds, count in DATASETS.items()
        for s in range(1, count + 1)
        for z in SEEDS
    ]


def group_folder(spec):
    if spec not in groups():
        raise ValueError(f"Outside frozen matrix: {spec}")
    return require_external_output(ROOT / "runs" / spec["dataset"] / f"s{spec['subject']}_seed{spec['seed']}")


def run_folder(spec, model, arm, teacher=None):
    return group_folder(spec) / (teacher + "_" + model if teacher else model) / arm


def records(spec):
    return (
        [(t, "teacher_ce", None) for t in TEACHERS]
        + [(s, "student_ce", None) for s in STUDENTS]
        + [(s, a, t) for t in TEACHERS for s in STUDENTS for a in ARMS]
    )


def load_split(spec, cfg):
    entry = cfg["datasets"][spec["dataset"]]
    source = load_source(spec["dataset"], selected_session=entry["selected_session"])
    split = next(
        x for x in split_dataset_fewshot(source, entry["fraction"])
        if int(x["subject_id"]) == spec["subject"]
    )
    cal, test = split["train_mask"], split["test_mask"]
    return source, dict(
        x_cal=source.eeg_data[cal], x_test=source.eeg_data[test],
        y_cal=source.labels[cal], y_test=source.labels[test],
        uids_cal=source.metadata.trial_uid[cal].tolist(),
        uids_test=source.metadata.trial_uid[test].tolist(),
    )


def class_weights(labels, classes, weighted):
    count = np.bincount(labels, minlength=classes)
    if len(count) != classes or np.any(count == 0):
        raise ValueError("Calibration must contain all and only task classes")
    return len(labels) / (classes * count.astype(np.float64)) if weighted else None


def preprocess(raw, model, dataset, cfg):
    """Trial-local preprocessing; CBraMod/LaBraM always receive 4 chronological 200-pt patches."""
    entry = cfg["datasets"][dataset]
    fs = 200 if model in ("cbramod", "labram") else 250
    length = entry["samples_250"] * fs // 250
    x = resample_poly(np.asarray(raw, dtype=np.float64), fs, 256, axis=-1)[..., :length]
    if x.shape[-1] != length:
        raise ValueError("Source too short for declared physical crop")
    bands = None
    if model in STUDENTS:
        bands = (
            [(0.5, 8), (8, 24)] if entry["classes"] == 2 else [(4, 16), (16, 40)]
        ) if model == "ifnet" else (
            [(0.5, 24)] if entry["classes"] == 2 else [(4, 40)]
        )
    elif entry["classes"] == 2:
        bands = [(0.5, 40)]
    if bands:
        order = 5 if model == "ifnet" else 4
        x = np.concatenate(
            [sosfiltfilt(butter(order, band, fs=fs, btype="bandpass", output="sos"), x, axis=-1) for band in bands],
            axis=1,
        )
    if model == "cbramod":
        x = (x - x.mean(axis=1, keepdims=True)) / 100.0
    elif model == "labram":
        x = x / 100.0
    elif model == "neurogpt":
        x = (x - x.mean(axis=-1, keepdims=True)) / np.maximum(x.std(axis=-1, keepdims=True), 1e-6)
    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    if fs == 200:
        if entry["classes"] == 2:
            # 4tok_zeropad: partition 1.0s (200) or 0.8s (160) into 4 equal chronological quarters,
            # right-pad each quarter to 200 pts -> preserves exact 200 Hz physical time scale.
            q = length // 4
            if q * 4 != length:
                raise ValueError(f"Expected 200Hz length divisible by 4, got {length}")
            t = F.pad(t.reshape(len(t), t.shape[1], 4, q), (0, 200 - q))
        else:
            t = t.reshape(len(t), t.shape[1], 4, 200)
    if not torch.isfinite(t).all():
        raise ValueError("Nonfinite model input")
    return t.contiguous()


def metrics(y, logits):
    if logits.ndim != 2 or len(y) != len(logits) or not np.isfinite(logits).all():
        raise ValueError("Invalid retained scores")
    pred = logits.argmax(1)
    result = dict(
        balanced_accuracy=100 * balanced_accuracy_score(y, pred),
        accuracy=100 * accuracy_score(y, pred),
        auroc=None,
    )
    if logits.shape[1] == 2:
        result["auroc"] = 100 * roc_auc_score(y == 0, logits[:, 0] - logits[:, 1])
    return result


def code_records():
    files = {PARAMETERS, Path(__file__), PROJECT_ROOT / "experiments/bidir/run_p300_ssvep_wcc_perwin.py"}
    for name in TEACHERS + STUDENTS:
        files.update((PROJECT_ROOT / "models" / name).rglob("*.py"))
    for name in (
        "collab/wcc_per_window_head.py", "collab/wcc_class_weighted_kd.py",
        "collab/unified_pack4_probe.py", "collab/all45_nocam_vs_kd.py",
        "collab/aux_fc_kd_folded.py", "collab/direct_fc_kd.py",
        "data/p300_ssvep_source.py", "data/channels.py", "models/base.py",
        "config.py", "experiments/storage.py",
    ):
        files.add(PROJECT_ROOT / name)
    files.update(PROJECT_ROOT / "configs/datasets" / f"{d}.yaml" for d in DATASETS)
    return {str(x.relative_to(PROJECT_ROOT)): sha256(x) for x in sorted(files)}


def prepare():
    cfg = settings()
    sources, splits = {}, {}
    for ds in DATASETS:
        src = load_source(ds, selected_session=cfg["datasets"][ds]["selected_session"])
        sources[ds] = dict(manifest_sha256=src.manifest_sha256, manifest=src.manifest)
        for split in split_dataset_fewshot(src, cfg["datasets"][ds]["fraction"]):
            cal, test = split["train_mask"], split["test_mask"]
            splits[f"{ds}:{int(split['subject_id'])}"] = dict(
                cal_uid_sha256=digest(src.metadata.trial_uid[cal].tolist()),
                test_uid_sha256=digest(src.metadata.trial_uid[test].tolist()),
                n_cal=int(cal.sum()), n_test=int(test.sum()),
                class_weights=(
                    class_weights(src.labels[cal], cfg["datasets"][ds]["classes"], cfg["datasets"][ds]["weighted_ce"]).tolist()
                    if cfg["datasets"][ds]["weighted_ce"] else None
                ),
            )
    weights = {t: dict(path=str(config.weight_path(t)), sha256=sha256(Path(config.weight_path(t)))) for t in TEACHERS}
    frozen = dict(schema=1, parameters=cfg, code=code_records(), sources=sources, splits=splits, weights=weights)
    path = ROOT / "frozen.json"
    if path.exists():
        if read(path) != frozen:
            raise ValueError("Frozen experiment changed; preserve old results and investigate")
    else:
        write(path, frozen)
    write(
        ROOT / "manifest.json",
        dict(
            frozen_sha256=digest(frozen), groups=groups(), cells=27, seeds=list(SEEDS),
            formal_trainings=2772, zero_kd_checks=9, no_outer_test_selection=True,
        ),
    )
    return frozen


def verify_frozen(frozen):
    if frozen["parameters"] != settings() or frozen["code"] != code_records():
        raise ValueError("Frozen training code/parameters changed")
    for record in frozen["weights"].values():
        if sha256(Path(record["path"])) != record["sha256"]:
            raise ValueError("Official pretrained checkpoint changed")


def validate_run(path, frozen, spec, model, arm, teacher=None):
    path = Path(path)
    if not (path / "completion.json").exists():
        if (path / "evaluation.json").exists():
            raise ValueError(f"Incomplete identity record: {path}")
        return None
    done = read(path / "completion.json")
    for name in ("evaluation.json", "predictions.npz"):
        if sha256(path / name) != done[name]:
            raise ValueError(f"Retained result hash mismatch: {path}/{name}")
    result = read(path / "evaluation.json")
    if (
        result["spec"] != spec or result["model"] != model or result["arm"] != arm
        or result["teacher"] != teacher or result["frozen_sha256"] != digest(frozen)
    ):
        raise ValueError("Retained result identity mismatch")
    split = frozen["splits"][f"{spec['dataset']}:{spec['subject']}"]
    with np.load(path / "predictions.npz", allow_pickle=False) as arr:
        if digest(arr["uids"].tolist()) != split["test_uid_sha256"] or len(arr["y"]) != split["n_test"]:
            raise ValueError("Retained test trial identities changed")
        if metrics(arr["y"], arr["logits"]) != result["metrics"]:
            raise ValueError("Retained prediction metrics disagree")
        if not np.array_equal(arr["prediction"], arr["logits"].argmax(1)):
            raise ValueError("Retained predictions disagree with scores")
    if arm in ARMS[1:]:
        gate = result["folding"]
        if (
            gate["max_abs_logit_diff"] >= 1e-4 or gate["max_abs_native_output_diff"] >= 1e-4
            or gate["differing_predictions"] != 0 or gate["extra_parameters"] != 0
            or gate["extra_inference_flops"] != 0 or gate["hooks"] != 0
        ):
            raise ValueError("Literal single-head folding verification failed")
    return result


def group_complete(spec, frozen):
    return all(validate_run(run_folder(spec, m, a, t), frozen, spec, m, a, t) for m, a, t in records(spec))


if __name__ == "__main__":
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    frozen = prepare()
    print(json.dumps(dict(frozen_sha256=digest(frozen), groups=len(groups()), formal_trainings=2772)))
