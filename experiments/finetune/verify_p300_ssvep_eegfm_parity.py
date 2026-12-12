"""Run the local EEG-FM-Compass Traditional ML code on verified sources.

Imports reference files read-only by absolute path (no reference checkout writes).
The primary preset uses the model-specific preprocessor defaults. The upstream
CLI has different defaults and publishes no P300/SSVEP run configuration; an
explicit --preset cli invocation records that distinct diagnostic separately.
"""
from __future__ import annotations

from experiments.finetune.p300_ssvep_runtime import configure
configure()

import argparse
import ast
from datetime import datetime, timezone
import gc
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace
import time

import mne
import numpy as np
from threadpoolctl import threadpool_limits

from data.p300_ssvep_source import (SOURCE_ROOTS, file_record, load_dataset_config,
                                   load_source, sha256, split_dataset_cross,
                                   split_dataset_fewshot)
from experiments.finetune.export_p300_ssvep_wideband import atomic_json, reference_identity
from experiments.finetune.p300_ssvep_runtime import configure_torch, resource_record
from experiments.storage import REPORTS_ROOT, require_report_output

REFERENCE = Path("/home/lixinli/EEG-FM-Benchmark")
PAPER_URL = "https://doi.org/10.1093/nsr/nwag466"
PAPER = {"BNCI2014008": {"LOSO": 58.69, "Fewshot": 56.65},
         "BNCI2014009": {"LOSO": 65.14, "Fewshot": 54.45},
         "Nakanishi2015": {"LOSO": 94.07, "Fewshot": 98.77}}
REPORT_ROOT = REPORTS_ROOT / "p300_ssvep_dataset_repro_v1"


def reference_module(relative):
    path = REFERENCE / relative
    spec = importlib.util.spec_from_file_location("eegfm_" + path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def reference_preprocessor(name, base_class):
    """Compile the unmodified reference class with its reference parent.

    Loader files also import training frameworks through absolute `utils` and
    `models` names. Extracting just this class prevents namespace collisions
    with this project's MI framework while executing the exact reference code.
    """
    path = REFERENCE / f"models/ML/{name}/Loader_{name}.py"
    tree = ast.parse(path.read_text(), filename=str(path))
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef)
                and n.name == f"EEGPreprocessor_{name}")
    import torch
    namespace = {"Preprocessor": base_class, "np": np, "torch": torch}
    exec(compile(ast.Module(body=[node], type_ignores=[]), str(path), "exec"), namespace)
    return namespace[node.name]


def split_parity(source, reference_splits):
    ours = {"LOSO": split_dataset_cross(source),
            "Fewshot": split_dataset_fewshot(source)}
    fraction = load_dataset_config(source.dataset_name)["fewshot_train_fraction"]
    theirs = {"LOSO": reference_splits.split_dataset_cross(source, "LOSO"),
              "Fewshot": reference_splits.split_dataset_fewshot(source, fraction)}
    for mode in ours:
        if len(ours[mode]) != len(theirs[mode]):
            raise ValueError("Reference split count mismatch")
        for a, b in zip(ours[mode], theirs[mode]):
            for key in ("train_mask", "test_mask"):
                if not np.array_equal(a[key], b[key]):
                    raise ValueError(f"Reference split mismatch: {mode}/{key}")
            if np.any(a["train_mask"] & a["test_mask"]):
                raise ValueError("Train/test leakage")
    return ours


def verify_dataset(dataset, preset, modes):
    begin = time.monotonic()
    config = load_dataset_config(dataset)
    source = load_source(dataset, selected_session=config["loso"]["selected_session"])
    ref_splits = reference_module("utils/dataset_split.py")
    splits = split_parity(source, ref_splits)
    ref_metrics = reference_module("utils/metrics.py")
    model_name = "TRCA" if dataset == "Nakanishi2015" else "Xdawn_LDA"
    model_module = reference_module(f"models/ML/{model_name}/Model_{model_name}.py")
    preproc_module = reference_module("utils/preprocessing.py")
    preprocessor_type = reference_preprocessor(model_name, preproc_module.Preprocessor)
    preprocessor = (preprocessor_type() if preset == "model_defaults" else preprocessor_type(
        target_fs=200, l_freq=0.3, h_freq=75.0, notch_freq=60.0,
        normalize_method=None, time_length=5.0, apply_EA=False))
    preprocessor.n_workers = 1
    preprocessing = {k: getattr(preprocessor, k) for k in
                     ["target_fs", "l_freq", "h_freq", "notch_freq", "normalize_method",
                      "time_length", "apply_EA", "n_workers"]}
    # Reference preprocessing is performed once before all splits; EA is off.
    processed = preprocessor.preprocess(source)
    results = []
    for mode in modes:
        records = []
        for index, split in enumerate(splits[mode]):
            fold_start = time.monotonic()
            model = (model_module.TRCA(n_components=1, sampling_rate=preprocessor.target_fs)
                     if model_name == "TRCA" else model_module.Xdawn_LDA(n_components=6, sfreq=250))
            train, test = split["train_mask"], split["test_mask"]
            model.fit(processed[train], source.labels[train])
            # Match process_all_splits_traditional_method: metrics use proba.
            probabilities = model.predict_proba(processed[test])
            metrics = ref_metrics.get_metrics(probabilities, source.labels[test],
                                              metrics=["BAC"], is_binary=dataset.startswith("BNCI"))
            predictions = np.argmax(probabilities, axis=1)
            record = {"subject": int(split.get("test_subject", split.get("subject_id"))),
                      "train_count": int(train.sum()), "test_count": int(test.sum()),
                      "balanced_accuracy_percent": metrics["balanced_accuracy"] * 100,
                      "test_source_rows": source.metadata.source_row.to_numpy()[test].tolist(),
                      "truth": source.labels[test].tolist(), "prediction": predictions.tolist(),
                      "elapsed_seconds": time.monotonic() - fold_start}
            records.append(record)
            print(f"{dataset} {preset} {mode} subject {record['subject']}: "
                  f"BCA={record['balanced_accuracy_percent']:.6f}% "
                  f"({record['elapsed_seconds']:.1f}s)", flush=True)
            # Small progress records support inspection without model artifacts.
            progress = require_report_output(REPORT_ROOT / f"progress_{dataset}_{preset}_{mode}.json")
            atomic_json(progress, {"dataset": dataset, "preset": preset, "mode": mode,
                                   "manifest_sha256": source.manifest_sha256,
                                   "preprocessing": preprocessing, "folds": records})
            del model, probabilities
            gc.collect()
        score = float(np.mean([r["balanced_accuracy_percent"] for r in records]))
        paper = PAPER[dataset][mode]
        results.append({"dataset": dataset, "baseline": model_name, "preset": preset,
                        "protocol": mode, "balanced_accuracy_percent": score,
                        "paper_percent": paper, "difference_pp": score - paper,
                        "within_1pp": abs(score - paper) <= 1,
                        "preprocessing": preprocessing, "processed_shape": list(processed.shape),
                        "aggregation": "equal-weight mean of subject balanced accuracies",
                        "seed_note": "Deterministic ML; one execution (no stochastic seed averaging claimed).",
                        "reference_split_masks_exact": True, "folds": records})
    summary = {"dataset": dataset, "source_root": str(SOURCE_ROOTS[dataset]),
               "export_shape": source.manifest["shape"], "benchmark_shape": list(source.eeg_data.shape),
               "raw_moabb_shape": source.manifest["raw_moabb_shape"],
               "dtype": source.manifest["dtype"], "channels": source.channel_names,
               "manifest_sha256": source.manifest_sha256,
               "selected_session": source.selected_session,
               "native_session_counts": source.manifest["session_counts"],
               "benchmark_subject_session_class_counts": source.metadata.groupby(
                   ["subject", "session", "class_name"]).size().reset_index(name="count").to_dict("records"),
               "class_map": source.manifest["class_map"],
               "compatibility_corrections": source.manifest["compatibility_corrections"],
               "elapsed_seconds": time.monotonic() - begin}
    return summary, results


def write_report(summary):
    import csv
    require_report_output(REPORT_ROOT / "summary.json").parent.mkdir(parents=True, exist_ok=True)
    atomic_json(require_report_output(REPORT_ROOT / "summary.json"), summary)
    csv_path = require_report_output(REPORT_ROOT / "summary.csv")
    temporary = csv_path.with_suffix(".csv.tmp")
    keys = ["dataset", "baseline", "preset", "protocol", "balanced_accuracy_percent",
            "paper_percent", "difference_pp", "within_1pp"]
    with temporary.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(summary["results"])
    temporary.replace(csv_path)
    lines = ["# P300 / SSVEP EEG-FM-Compass dataset reproduction", "",
             f"Paper: [EEG-FM-Compass, nwag466]({PAPER_URL}), Tables 2 and 3. Metric: Balanced Accuracy (%).", "",
             "All native sessions are exported. P300 benchmark `0train` explicitly resolves to native `0`.",
             "The shared Nakanishi source contains all ten subjects; MOABB 1.2.0's subject-10 omission is corrected explicitly.", "",
             "| Dataset | All-session shape | Benchmark shape | Raw MOABB shape |", "|---|---|---|---|"]
    for item in summary["datasets"]:
        lines.append(f"| {item['dataset']} | {item['export_shape']} | {item['benchmark_shape']} | {item['raw_moabb_shape']} |")
    lines += ["", "| Dataset | Preset | Protocol | Reproduced BCA | Paper BCA | Delta (pp) |",
              "|---|---|---|---:|---:|---:|"]
    for row in summary["results"]:
        lines.append(f"| {row['dataset']} | {row['preset']} | {row['protocol']} | "
                     f"{row['balanced_accuracy_percent']:.4f} | {row['paper_percent']:.2f} | {row['difference_pp']:+.4f} |")
    lines += ["", "Equal-weight mean over subjects. Few-shot takes the first floor(n × fraction) "
              "trials per class (minimum one), with no shuffle. Exact reference masks are checked before fitting.",
              "ML is deterministic; one execution is reported, rather than claiming three independent stochastic repetitions.", "",
              "Primary preset: unmodified reference model-specific preprocessing defaults. The upstream CLI instead "
              "defaults to 200 Hz, 0.3–75 Hz, 60 Hz notch, 5 s repeat padding, no normalization. "
              "The reference checkout contains no P300/SSVEP published run configuration, so paper command-level "
              "parity cannot be asserted solely from its code. No parameters are selected by test score.", ""]
    for item in summary["datasets"]:
        lines += [f"## {item['dataset']}", "", f"Channels: {', '.join(item['channels'])}.",
                  f"Manifest SHA-256: `{item['manifest_sha256']}`.",
                  f"Native session trial counts: `{item['native_session_counts']}`.",
                  f"Class map: `{item['class_map']}`.", ""]
        counts = item.get("all_subject_session_class_counts", item["benchmark_subject_session_class_counts"])
        subjects = sorted({r["subject"] for r in counts})
        lines += [f"Subjects: {len(subjects)}; IDs: `{subjects}`."]
        if "all_class_counts" in item:
            lines += [f"All-session class totals: `{item['all_class_counts']}`."]
        per_class = {label: sorted({r["count"] for r in counts if r["class_name"] == label})
                     for label in sorted(item["class_map"])}
        lines += [f"Per-subject/session class counts (unique counts): `{per_class}`.", ""]
        if item["dataset"] == "Nakanishi2015" and item["raw_moabb_shape"] == item["export_shape"]:
            lines += ["This MOABB release returned 3D directly; no filter-axis squeeze was applied.", ""]
    lines += ["## Discrepancy diagnosis", "", "\n\n".join(summary["diagnosis"]), "",
              "Full subject/session/class distributions, retained predictions, resolved preprocessing, reference "
              "hashes, package versions and measured CPU thread pools are in summary.json and the source manifests.",
              "Raw files, arrays, dependencies and temporary caches are external; compact reports are unstaged checkout files."]
    path = require_report_output(REPORT_ROOT / "report.md")
    temporary = path.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", choices=list(SOURCE_ROOTS), default=list(SOURCE_ROOTS))
    parser.add_argument("--preset", choices=["model_defaults", "cli"], default="model_defaults")
    parser.add_argument("--modes", nargs="+", choices=["LOSO", "Fewshot"], default=["LOSO", "Fewshot"])
    args = parser.parse_args()
    configure_torch()
    mne.set_log_level("ERROR")
    require_report_output(REPORT_ROOT / "summary.json").parent.mkdir(parents=True, exist_ok=True)
    path = require_report_output(REPORT_ROOT / "summary.json")
    old = json.loads(path.read_text()) if path.exists() else {"datasets": [], "results": []}
    summary = {"created_utc": datetime.now(timezone.utc).isoformat(),
               "paper": PAPER_URL, "reference": reference_identity(),
               "datasets": old["datasets"], "results": old["results"],
               "diagnosis": ["Native numeric P300 session names require the explicit 0train alias; "
                             "literal upstream filtering on this MOABB version returns zero trials.",
                             "The unmodified installed MOABB Nakanishi list has nine subjects; the required "
                             "ten-subject export follows the upstream correction. A historical nine-subject "
                             "paper cohort is a possible alternative, not an established fact.",
                             "The reference FilterBankSSVEP export can retain a trailing singleton axis; "
                             "only that axis is squeezed, without changing EEG samples.",
                             "Differences above 1 pp are reported as failures of numerical paper parity. "
                             "The missing published P300/SSVEP run settings prevent attribution to a unique "
                             "cause; model-default vs CLI preprocessing, MOABB cohort/version, and "
                             "numerical library versions remain explicit alternatives."],
               "verification_script_sha256": sha256(Path(__file__)),
               "baseline_reference_files": {name: file_record(REFERENCE / name) for name in
                    [f"models/ML/{m}/{prefix}_{m}.py" for m in ["Xdawn_LDA", "TRCA"]
                     for prefix in ["Loader", "Model"]] + ["run_finetuning.py"]}}
    with threadpool_limits(limits=1):
        for dataset in args.datasets:
            info, rows = verify_dataset(dataset, args.preset, args.modes)
            summary["datasets"] = [r for r in summary["datasets"] if r["dataset"] != dataset] + [info]
            replace = {(r["dataset"], r["preset"], r["protocol"]) for r in rows}
            summary["results"] = [r for r in summary["results"] if
                                  (r["dataset"], r["preset"], r["protocol"]) not in replace] + rows
            summary["resources"] = resource_record()
            write_report(summary)


if __name__ == "__main__":
    main()
