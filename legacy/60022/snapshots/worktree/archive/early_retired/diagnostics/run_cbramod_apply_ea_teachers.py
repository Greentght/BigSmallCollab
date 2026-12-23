#!/usr/bin/env python3
"""Train only the EA-enabled CBraMod LOSO teachers for batch B.

This diagnostic runner reuses the existing source-refresh worker, keeps its
training loop unchanged, preprocesses the current wideband source per subject
with the adapter's existing apply_EA implementation, and writes to an isolated
run directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

RUN_ID = "cbramod_apply_ea_004_15001_seed666_20261105"
EXTERNAL_ROOT = Path("/data1/llx/BigSmallcollab")
CACHE_ROOT = EXTERNAL_ROOT / "cache" / "diagnostics" / RUN_ID / "model_inputs"
RUN_ROOT = EXTERNAL_ROOT / "results" / "reproductions" / RUN_ID
REPORT_DIR = ROOT / "results" / "diagnostics" / "eeg_distill_batch_b_20261105"
REPORT_FILE = REPORT_DIR / "report.md"
BASELINE_ROOT = EXTERNAL_ROOT / "results" / "reproductions" / "loso_source_refresh_004_5001_v1"
DISTILL_CSV = EXTERNAL_ROOT / "results" / "loso" / "distill" / "distill_kd_wide_fre_band" / "results_per_run.csv"
DATASETS = ("BNCI2014004", "BNCI2015001")
SEED = 666
BOOTSTRAPS = 10_000
BOOTSTRAP_SEED = 666
MANDATORY_NOTE = (
    "L5：MIRepNet 预训练被试的参与者级重叠未能确认；L6：AlexMI 数据生成端处理未记录；"
    "MIRepNet 教师的原始 LOSO 成绩使用了目标被试无标注数据做 EA；"
    "CBraMod、NeuroGPT 教师未使用 EA；学生均为零校准。"
)
TRAINING_NOTE = (
    "训练被试数：MIRepNet：全部 N−1 源被试；CBraMod/004：7 训练被试 + 1 反馈被试；"
    "NeuroGPT：全部 N−1 源被试。"
)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def sha256_array(x) -> str:
    a = np.ascontiguousarray(x)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(json.dumps(a.shape).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def metric_pct(value) -> float:
    v = float(value)
    return v * 100.0 if abs(v) <= 1.0 else v


def atomic_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def prepare_ea_inputs(dataset: str, worker, adapter_factory, config_module):
    from data import loso_source

    raw = loso_source.load_dataset(dataset, model=None)
    base = loso_source.load_dataset(dataset, model="cbramod")
    if raw.source_manifest_sha256 != base.source_manifest_sha256:
        raise RuntimeError(f"{dataset}: raw source and CbraMod input source manifests differ")
    if not (np.array_equal(raw.trial_uid, base.trial_uid)
            and np.array_equal(raw.sample_uid, base.sample_uid)
            and np.array_equal(raw.y, base.y)
            and np.array_equal(raw.subjects, base.subjects)):
        raise RuntimeError(f"{dataset}: current raw source and model-input UID/label order differ")
    if raw.x.ndim != 3 or raw.x.shape[-1] != 1000:
        raise RuntimeError(f"{dataset}: expected current raw source (N,C,1000), got {raw.x.shape}")

    cfg = worker.model_config("cbramod", dataset, tuple(raw.x.shape[1:]))
    if int(cfg["epochs"]) != 50:
        raise RuntimeError(f"{dataset}: expected frozen T0 epochs=50, got {cfg['epochs']}")
    cfg["apply_EA"] = True
    # The transformed inputs are materialized below; the stock worker then
    # tensorizes them without applying a second preprocessing pass.
    cfg["skip_preprocess"] = True
    adapter = adapter_factory("cbramod", device="cpu", **cfg)
    started = time.time()
    x_ea = adapter.ea_pad_per_subject(np.asarray(raw.x, dtype=np.float32), raw.subjects)
    preprocess_sec = time.time() - started
    if not np.isfinite(x_ea).all():
        raise RuntimeError(f"{dataset}: EA inputs contain NaN/Inf")
    expected = (len(raw.x), int(raw.x.shape[1]), 4, 200)
    if tuple(x_ea.shape) != expected:
        raise RuntimeError(f"{dataset}: expected EA input shape {expected}, got {x_ea.shape}")

    cache_dir = CACHE_ROOT / dataset / "cbramod" / f"seed_{SEED}"
    cache_dir.mkdir(parents=True, exist_ok=True)
    arrays = {
        "X_ea.npy": np.asarray(x_ea, dtype=np.float32),
        "y.npy": np.asarray(raw.y, dtype=np.int64),
        "subjects.npy": np.asarray(raw.subjects, dtype=np.int64),
        "sample_uid.npy": np.asarray(raw.sample_uid, dtype=np.int64),
    }
    for name, arr in arrays.items():
        path = cache_dir / name
        if path.exists():
            existing = np.load(path, mmap_mode="r", allow_pickle=False)
            if existing.shape != arr.shape or existing.dtype != arr.dtype or sha256_array(existing) != sha256_array(arr):
                raise FileExistsError(f"refusing to replace mismatched diagnostic cache {path}")
        else:
            tmp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
            with tmp.open("wb") as f:
                np.save(f, arr, allow_pickle=False)
            os.replace(tmp, path)

    trials_path = cache_dir / "trials.csv"
    trials = pd.DataFrame({
        "trial_uid": np.asarray(raw.trial_uid).astype(str),
        "subject_zero_based": np.asarray(raw.subjects, dtype=np.int64),
        "label_id": np.asarray(raw.y, dtype=np.int64),
        "sample_uid_first": np.asarray(raw.sample_uid)[:, 0],
        "sample_uid_second": np.asarray(raw.sample_uid)[:, 1],
    })
    if trials_path.exists():
        old_trials = pd.read_csv(trials_path, dtype={"trial_uid": str})
        if not old_trials.equals(trials):
            raise FileExistsError(f"refusing to replace mismatched diagnostic UID cache {trials_path}")
    else:
        tmp = trials_path.with_suffix(trials_path.suffix + f".{os.getpid()}.tmp")
        trials.to_csv(tmp, index=False)
        os.replace(tmp, trials_path)

    source_cfg = config_module.load_loso_dataset_config(dataset)
    count = np.bincount(raw.subjects.astype(int), minlength=int(config_module.load_dataset_config(dataset)["num_subjects"]))
    prep = [
        "current_wide_fre_band_source_4s_250hz",
        "cbramod_resample_200hz",
        "0p3_75hz_zero_phase_bandpass",
        "60hz_notch_q30",
        "EA_per_subject_using_all_unlabeled_trials",
        "no_CAR_no_extra_normalization_scale_1",
        "reshape_native_channels_4x200",
    ]
    manifest_path = cache_dir / "manifest.json"
    manifest = {
        "run_id": RUN_ID, "dataset": dataset, "model": "cbramod", "seed": SEED,
        "source_path": str(raw.source_path), "source_manifest_path": str(raw.source_manifest_path),
        "source_manifest_sha256": raw.source_manifest_sha256,
        "source_variant": raw.source_manifest.get("source_variant", "wide_fre_band"),
        "selected_session": source_cfg["selected_session"],
        "class_mapping": raw.class_mapping,
        "subject_trial_counts": count.tolist(),
        "trial_uid_sha256": sha256_array(raw.trial_uid.astype(str)),
        "sample_uid_sha256": sha256_array(raw.sample_uid),
        "label_sha256": sha256_array(raw.y),
        "input_shape": list(x_ea.shape[1:]), "input_dtype": str(x_ea.dtype),
        "preprocessing": prep, "ea_regime": "per_subject_all_unlabeled_trials_source_fit_target_final_eval_only",
        "resolved_model_config": cfg,
        "teacher_only": True,
        "target_subject_data_use": "its EA transform is computed from that subject's unlabeled trials; excluded from source fit",
        "files": {}, "preprocess_elapsed_sec": preprocess_sec,
    }
    for name in [*arrays, "trials.csv"]:
        p = cache_dir / name
        manifest["files"][name] = {"path": str(p), "bytes": p.stat().st_size, "sha256": sha256_file(p)}
    if manifest_path.exists():
        old = json.loads(manifest_path.read_text(encoding="utf-8"))
        for key in ["dataset", "model", "seed", "source_manifest_sha256", "trial_uid_sha256", "sample_uid_sha256", "label_sha256", "preprocessing", "ea_regime", "resolved_model_config", "files"]:
            if old.get(key) != manifest.get(key):
                raise FileExistsError(f"refusing to overwrite mismatched EA input manifest field {key}: {manifest_path}")
    else:
        atomic_json(manifest_path, manifest)
    files = {name: dict(info) for name, info in manifest["files"].items()}
    files["manifest.json"] = {"path": str(manifest_path), "bytes": manifest_path.stat().st_size, "sha256": sha256_file(manifest_path)}
    teacher_manifest = {
        "dataset": dataset, "source_variant": manifest["source_variant"],
        "source_manifest_sha256": raw.source_manifest_sha256,
        "selected_session": source_cfg["selected_session"],
        "class_mapping": raw.class_mapping,
        "subject_trial_counts": count.tolist(),
        "input_shape": list(x_ea.shape[1:]), "preprocessing": prep,
        "ea_regime": manifest["ea_regime"],
    }
    return x_ea, np.asarray(raw.y), np.asarray(raw.subjects), trials, teacher_manifest, files, cfg, preprocess_sec, raw


def baseline_and_ce_rows(dataset: str, raw, distill: pd.DataFrame):
    no_ea_rows = {}
    n_subjects = int(np.max(raw.subjects)) + 1
    for fold in range(n_subjects):
        subject = fold + 1
        p = BASELINE_ROOT / dataset / "cbramod" / "source_refreshed_loso_v1" / f"seed_{SEED}" / f"subject_{subject:02d}" / "manifest.json"
        if not p.is_file():
            raise FileNotFoundError(f"missing same-config T0 baseline manifest: {p}")
        m = json.loads(p.read_text(encoding="utf-8"))
        mc = m.get("model_config", {})
        if m.get("status") != "complete" or bool(mc.get("apply_EA", False)):
            raise RuntimeError(f"not a completed no-EA baseline: {p}")
        if int(m.get("seed", -1)) != SEED or int(m.get("held_out_subject", -1)) != subject:
            raise RuntimeError(f"T0 seed/fold identity mismatch: {p}")
        if mc.get("epochs") != 50 or mc.get("lr") != 0.0001 or mc.get("batch_size") != 64:
            raise RuntimeError(f"T0 resolved training config mismatch: {p}")
        result = p.parent / "result.npz"
        with np.load(result, allow_pickle=True) as z:
            uid = z["trial_uid"].astype(str)
            expected = raw.trial_uid[raw.subjects == fold].astype(str)
            if set(uid.tolist()) != set(expected.tolist()):
                raise RuntimeError(f"T0 target UID set mismatch: {p}")
            metrics = json.loads(str(z["metrics_json"].item()))
        no_ea_rows[subject] = {"ba": metric_pct(metrics["balanced_accuracy"]), "manifest": str(p),
                               "checkpoint": str(p.parent / "final_model.pt"),
                               "checkpoint_sha256": m.get("final_model_sha256"),
                               "metrics": metrics}

    ce_rows = {}
    for subject in range(1, n_subjects + 1):
        ce_rows[subject] = {}
        for student in ("ifnet", "eegnet", "adfcnn"):
            q = distill[(distill.dataset == dataset) & (distill.subject.astype(int) == subject)
                        & (distill.seed.astype(int) == SEED) & (distill.teacher == "cbramod")
                        & (distill.student == student) & (distill.method == "Base")]
            if len(q) != 1:
                raise ValueError(f"expected one matched Base CE row: {dataset}/S{subject}/cbramod/{student}; got {len(q)}")
            r = q.iloc[0]
            test_sample_uid = raw.sample_uid[raw.subjects == subject - 1]
            train_sample_uid = raw.sample_uid[raw.subjects != subject - 1]
            from experiments.distill.run_distill import _sha256_array
            if not isinstance(r.test_uid_hash, str) or not r.test_uid_hash:
                raise RuntimeError(f"CE target UID hash missing: {dataset}/S{subject}/{student}")
            if _sha256_array(test_sample_uid) != r.test_uid_hash or _sha256_array(train_sample_uid) != r.train_uid_hash:
                raise RuntimeError(f"CE source/target UID identity mismatch: {dataset}/S{subject}/{student}")
            if student == "ifnet":
                teacher_row = distill[(distill.dataset == dataset) & (distill.subject.astype(int) == subject)
                                      & (distill.seed.astype(int) == SEED) & (distill.teacher == "cbramod")
                                      & (distill.student == "ifnet") & (distill.method == "KD_MMD")]
                if len(teacher_row) != 1:
                    raise ValueError(f"expected one CbraMod KD row to identify T0 teacher: {dataset}/S{subject}")
                teacher_manifest_path = Path(str(teacher_row.iloc[0].teacher_target_manifest_path))
                teacher_manifest = json.loads(teacher_manifest_path.read_text(encoding="utf-8"))
                if teacher_manifest.get("teacher_checkpoint_sha256") != no_ea_rows[subject]["checkpoint_sha256"]:
                    raise RuntimeError(f"distillation teacher and no-EA T0 checkpoint differ: {dataset}/S{subject}")
            ce_rows[subject][student] = {"ba": metric_pct(r.test_balanced_accuracy), "run_id": r.run_id,
                                         "prediction_path": r.prediction_path,
                                         "checkpoint_path": r.checkpoint_path,
                                         "test_uid_hash": r.test_uid_hash}
    return no_ea_rows, ce_rows


def bootstrap_mean_ci(values, seed):
    x = np.asarray(values, dtype=np.float64)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return {"n_subjects": 0, "mean_pp": np.nan, "ci_low_pp": np.nan, "ci_high_pp": np.nan}
    rng = np.random.default_rng(seed)
    take = rng.integers(0, len(x), size=(BOOTSTRAPS, len(x)))
    draws = x[take].mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return {"n_subjects": int(len(x)), "mean_pp": float(x.mean()), "ci_low_pp": float(lo), "ci_high_pp": float(hi)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gpu", type=int, default=8)
    ap.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    ap.add_argument("--folds", nargs="+", type=int, help="0-based held-out fold indices; omit for all folds")
    ap.add_argument("--preflight-only", action="store_true", help="single backward pass; no checkpoint")
    ap.add_argument("--summarize-only", action="store_true", help="read completed folds and rebuild reports without training")
    args = ap.parse_args()

    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    if args.summarize_only:
        device = torch.device("cpu")
    else:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA unavailable; refusing CPU training")
        torch.cuda.set_device(args.gpu)
        device = torch.device(f"cuda:{args.gpu}")
    import config
    from data import loso_source
    from models import get_adapter
    from experiments.finetune import run_loso_source_refresh_004_5001 as worker
    from experiments.storage import require_external_output, require_report_output

    out_root = Path(require_external_output(RUN_ROOT))
    cache_root = Path(require_external_output(CACHE_ROOT))
    report_file = Path(require_report_output(REPORT_FILE))
    report_dir = report_file.parent
    report_dir.mkdir(parents=True, exist_ok=True)
    cache_root.mkdir(parents=True, exist_ok=True)
    # The stock worker's fold trainer, optimizer, scheduler, checkpoint and
    # recovery logic remain unchanged. Only isolate its output root.
    worker.fold_output = lambda dataset, model, seed, subject: (
        out_root / dataset / model / "source_refreshed_loso_v1" / f"seed_{seed}" / f"subject_{subject + 1:02d}"
    )

    prior_resolved_path = report_dir / "resolved_run.json"
    prior_resolved = json.loads(prior_resolved_path.read_text(encoding="utf-8")) if prior_resolved_path.is_file() else {}
    expected_before = sum(int(config.load_dataset_config(d)["num_subjects"]) for d in args.datasets)
    complete_before = True
    for ds in args.datasets:
        n = int(config.load_dataset_config(ds)["num_subjects"])
        for fold in range(n):
            mp = worker.fold_output(ds, "cbramod", SEED, fold) / "manifest.json"
            if not mp.is_file() or json.loads(mp.read_text(encoding="utf-8")).get("status") != "complete":
                complete_before = False
                break
        if not complete_before:
            break

    distill = pd.read_csv(DISTILL_CSV)
    run_started = time.time()
    all_rows = []
    configs = {}
    prep_times = {}
    for dataset in args.datasets:
        x_ea, y, subjects, trials, input_manifest, file_hashes, cfg, prep_sec, raw = prepare_ea_inputs(
            dataset, worker, get_adapter, config
        )
        configs[dataset] = dict(cfg)
        prep_times[dataset] = prep_sec
        n_subjects = int(np.max(subjects)) + 1
        if n_subjects != int(config.load_dataset_config(dataset)["num_subjects"]):
            raise RuntimeError(f"{dataset}: incomplete subject coverage")
        no_ea, ce = baseline_and_ce_rows(dataset, raw, distill)
        folds = args.folds if args.folds is not None else list(range(n_subjects))
        for fold in folds:
            if not 0 <= fold < n_subjects:
                raise ValueError(f"{dataset}: fold {fold} outside [0,{n_subjects - 1}]")
            if args.summarize_only:
                out_dir = worker.fold_output(dataset, "cbramod", SEED, fold)
                manifest_path = out_dir / "manifest.json"
                if not manifest_path.is_file() or json.loads(manifest_path.read_text(encoding="utf-8")).get("status") != "complete":
                    raise RuntimeError(f"summarize-only requires a completed teacher fold: {manifest_path}")
                result = None
            else:
                print(f"[B] train cbramod+EA {dataset}/S{fold+1:02d} seed={SEED} gpu={args.gpu}", flush=True)
                result = worker.train_fold(dataset, "cbramod", SEED, fold, x_ea, y,
                                           subjects, trials, input_manifest, file_hashes,
                                           cfg, device, preflight=args.preflight_only)
            if args.preflight_only:
                print("[B] preflight passed; no teacher checkpoint was written", flush=True)
                return
            out_dir = worker.fold_output(dataset, "cbramod", SEED, fold)
            with np.load(out_dir / "result.npz", allow_pickle=True) as z:
                m = json.loads(str(z["metrics_json"].item()))
                target_uid = z["trial_uid"].astype(str)
            expected_uid = raw.trial_uid[subjects == fold].astype(str)
            if set(target_uid.tolist()) != set(expected_uid.tolist()):
                raise RuntimeError(f"{dataset}/S{fold+1}: EA teacher target UID mismatch after fit")
            no_ea_row = no_ea[fold + 1]
            new_ba = metric_pct(m["balanced_accuracy"])
            row = {
                "dataset": dataset, "target_subject": fold + 1, "seed": SEED,
                "train_subjects": int(len(np.unique(subjects[subjects != fold]))),
                "n_train": int(m["n_train"]), "n_test": int(m["n_test"]),
                "teacher_BA_no_EA_pct": no_ea_row["ba"], "teacher_BA_EA_pct": new_ba,
                "EA_minus_noEA_pp": new_ba - no_ea_row["ba"],
                "EA_teacher_checkpoint": str(out_dir / "final_model.pt"),
                "EA_teacher_manifest": str(out_dir / "manifest.json"),
                "noEA_teacher_manifest": no_ea_row["manifest"],
                "EA_training_seconds": float(m["elapsed_sec"]),
                "preprocess_seconds_dataset": prep_sec,
            }
            for student in ("ifnet", "eegnet", "adfcnn"):
                ce_ba = ce[fold + 1][student]["ba"]
                row[f"CE_{student}_BA_pct"] = ce_ba
                row[f"noEA_teacher_minus_CE_{student}_pp"] = no_ea_row["ba"] - ce_ba
                row[f"EA_teacher_minus_CE_{student}_pp"] = new_ba - ce_ba
                row[f"CE_{student}_run_id"] = ce[fold + 1][student]["run_id"]
            all_rows.append(row)
        if not args.preflight_only:
            worker.summarize_task(dataset, "cbramod", SEED, n_subjects)

    if args.preflight_only:
        return
    per = pd.DataFrame(all_rows)
    per_path = report_dir / "batch_b_per_subject.csv"
    per.to_csv(per_path, index=False)
    summary_rows = []
    for dataset, group in per.groupby("dataset"):
        measures = [
            ("teacher_BA_no_EA_pct", "BA (%)"), ("teacher_BA_EA_pct", "BA (%)"),
            ("EA_minus_noEA_pp", "pp"),
            ("noEA_teacher_minus_CE_ifnet_pp", "pp"), ("EA_teacher_minus_CE_ifnet_pp", "pp"),
            ("noEA_teacher_minus_CE_eegnet_pp", "pp"), ("EA_teacher_minus_CE_eegnet_pp", "pp"),
            ("noEA_teacher_minus_CE_adfcnn_pp", "pp"), ("EA_teacher_minus_CE_adfcnn_pp", "pp"),
        ]
        for metric, unit in measures:
            stats = bootstrap_mean_ci(group[metric], BOOTSTRAP_SEED)
            summary_rows.append({"dataset": dataset, "measure": metric, "unit": unit,
                                 "n_subjects": stats["n_subjects"], "mean": stats["mean_pp"],
                                 "ci_low": stats["ci_low_pp"], "ci_high": stats["ci_high_pp"]})
    summary = pd.DataFrame(summary_rows)
    summary_path = report_dir / "batch_b_paired_summary.csv"
    summary.to_csv(summary_path, index=False)
    resolved = {
        "run_id": RUN_ID, "seed": SEED, "datasets": list(args.datasets),
        "model": "cbramod", "teacher_only": True, "student_training": False,
        "resolved_configs_apply_EA_true": configs,
        "preprocessing_seconds_by_dataset": prep_times,
        "training_seconds_total": float(per.EA_training_seconds.sum()),
        "elapsed_seconds_total": (float(prior_resolved.get("elapsed_seconds_total"))
                                  if complete_before and prior_resolved.get("completed_folds") == expected_before
                                  else time.time() - run_started),
        "completed_folds": int(len(per)), "expected_folds_for_requested_datasets": int(sum(int(config.load_dataset_config(d)["num_subjects"]) for d in args.datasets)),
        "bootstrap": {"unit": "target_subject", "replicates": BOOTSTRAPS, "seed": BOOTSTRAP_SEED},
        "code_entry": "experiments.finetune.run_loso_source_refresh_004_5001.train_fold (unchanged)",
        "ea_implementation": "models.cbramod.adapter.CBraModAdapter.ea_pad_per_subject -> data.preproc.EA",
    }
    resolved_path = report_dir / "resolved_run.json"
    atomic_json(resolved_path, resolved)
    notes = (TRAINING_NOTE + MANDATORY_NOTE +
             " 上述固定 EA 说明描述常规 no-EA 对照；本批 CBraMod EA 教师是单独标记的 EA-enabled 条件。"
             " 本批 EA 条件使用目标被试无标注数据，仅在该被试内部计算 EA 输入并用于最终评测；该目标被试未进入教师训练拟合，属于非零校准评测。"
             " 本批教师严格跟随核验过的 T0 source-refresh LOSO 配方：每折 N−1 源被试（004=8，15001=11），未单独留反馈被试。固定通用表注中的 CBraMod/004 7 训练 + 1 反馈指带反馈集的其他诊断管线，不描述本批 T0 教师训练。"
             " 参数除 apply_EA=true 外匹配 T0：AdamW、epoch=50、lr=1e-4、batch=64、weight_decay=0.05、dropout=0.1、label_smoothing=0.1、epoch 末 CosineAnnealingLR、warmup=0、FP32、DataLoader workers=0。"
             " 结果以目标被试 BA 为单位，按目标被试配对 bootstrap 10,000 次；不将 trial 作为独立重采样单位。")
    (report_dir / "table_notes.txt").write_text(notes + "\n", encoding="utf-8")
    xlsx_path = report_dir / "batch_b_cbramod_ea_teacher.xlsx"
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        per.to_excel(writer, sheet_name="Per subject", index=False)
        summary.to_excel(writer, sheet_name="Paired CI", index=False)
        pd.DataFrame({"Table notes": notes.split("。")}).to_excel(writer, sheet_name="Notes", index=False)
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter
    wb = load_workbook(xlsx_path)
    for ws in wb.worksheets:
        ws.sheet_view.showGridLines = False
        ws.freeze_panes = "A2"
        if ws.max_row > 1 and ws.title != "Notes":
            ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.fill = PatternFill("solid", fgColor="1F4E78")
            cell.font = Font(color="FFFFFF", bold=True)
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for col in range(1, ws.max_column + 1):
            values = [str(ws.cell(r, col).value or "") for r in range(1, min(ws.max_row, 200) + 1)]
            ws.column_dimensions[get_column_letter(col)].width = min(42, max(12, max(map(len, values), default=12) + 2))
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.alignment = Alignment(vertical="top", wrap_text=True)
    wb.save(xlsx_path)
    lines = ["# B 批：CBraMod 教师侧 EA", "",
             f"- 完成折数：{len(per)}/{resolved['expected_folds_for_requested_datasets']}；seed={SEED}；datasets={','.join(args.datasets)}。",
             f"- EA teacher train GPU-seconds summed from fold histories: {resolved['training_seconds_total']:.1f}; elapsed wall seconds: {resolved['elapsed_seconds_total']:.1f}.",
             f"- Per-subject CSV: {per_path}", f"- Summary CSV: {summary_path}", f"- XLSX: {xlsx_path}", "",
             "## Paired results", "", summary.to_markdown(index=False), "", "## Notes", "", notes]
    (report_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"report_dir": str(report_dir), "completed_folds": len(per),
                      "expected_folds": resolved["expected_folds_for_requested_datasets"],
                      "training_gpu_hours": resolved["training_seconds_total"] / 3600,
                      "elapsed_seconds": resolved["elapsed_seconds_total"],
                      "summary": summary.to_dict(orient="records")}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
