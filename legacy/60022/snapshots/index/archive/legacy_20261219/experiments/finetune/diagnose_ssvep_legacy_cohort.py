"""Fixed provenance diagnostic: original MOABB 1.2.0 Nakanishi subjects 1–9.

This never changes the ten-subject shared export or its primary comparison.
Run once after export; --merge-only incorporates evidence into the final report
without refitting. The cohort is specified by the upstream version, not scores.
"""
from experiments.finetune.p300_ssvep_runtime import configure
configure()

import argparse
from dataclasses import replace
from datetime import datetime, timezone
import json
from pathlib import Path
import re
from types import SimpleNamespace
import time

import mne
import numpy as np
from sklearn.metrics import balanced_accuracy_score
from threadpoolctl import threadpool_limits

from data.p300_ssvep_source import SOURCE_ROOTS, file_record, load_source, sha256
from experiments.finetune.export_p300_ssvep_wideband import atomic_json
from experiments.finetune.p300_ssvep_runtime import configure_torch, resource_record
from experiments.finetune.verify_p300_ssvep_eegfm_parity import (
    PAPER, REPORT_ROOT, reference_module, reference_preprocessor, split_parity,
    write_report,
)
from experiments.storage import require_report_output


def diagnose(preset="model_defaults"):
    full = load_source("Nakanishi2015")
    mask = full.subject_ids <= 9
    source = replace(full, eeg_data=full.eeg_data[mask], labels=full.labels[mask],
                     label_strings=full.label_strings[mask],
                     metadata=full.metadata[mask].reset_index(drop=True))
    reference = reference_module("utils/dataset_split.py")
    splits = split_parity(source, reference)
    preprocessor_type = reference_preprocessor("TRCA", reference_module("utils/preprocessing.py").Preprocessor)
    preprocessor = (preprocessor_type() if preset == "model_defaults" else preprocessor_type(
        target_fs=200, l_freq=0.3, h_freq=75.0, notch_freq=60.0,
        normalize_method=None, time_length=5.0, apply_EA=False))
    preprocessor.n_workers = 1
    if preset == "source_only":
        preprocessor = SimpleNamespace(target_fs=source.sampling_rate, l_freq=None, h_freq=None,
                                       notch_freq=None, normalize_method=None, time_length=None,
                                       apply_EA=False, n_workers=1)
        X = source.eeg_data
    else:
        X = preprocessor.preprocess(source)
    TRCA = reference_module("models/ML/TRCA/Model_TRCA.py").TRCA
    metrics = reference_module("utils/metrics.py")
    results = []
    for mode in ["LOSO", "Fewshot"]:
        folds = []
        for split in splits[mode]:
            start = time.monotonic()
            train, test = split["train_mask"], split["test_mask"]
            model = TRCA(n_components=1, sampling_rate=preprocessor.target_fs)
            model.fit(X[train], source.labels[train])
            probability = model.predict_proba(X[test])
            score = metrics.get_metrics(probability, source.labels[test], metrics=["BAC"], is_binary=False)["balanced_accuracy"] * 100
            folds.append({"subject": int(split.get("test_subject", split.get("subject_id"))),
                          "train_count": int(train.sum()), "test_count": int(test.sum()),
                          "balanced_accuracy_percent": score,
                          "test_source_rows": source.metadata.source_row.to_numpy()[test].tolist(),
                          "truth": source.labels[test].tolist(),
                          "prediction": np.argmax(probability, axis=1).tolist(),
                          "elapsed_seconds": time.monotonic() - start})
            print(f"Legacy nine-subject TRCA {preset} {mode} subject {folds[-1]['subject']}: {score:.6f}%", flush=True)
        mean = float(np.mean([f["balanced_accuracy_percent"] for f in folds]))
        results.append({"protocol": mode, "balanced_accuracy_percent": mean,
                        "paper_percent": PAPER["Nakanishi2015"][mode],
                        "difference_pp": mean - PAPER["Nakanishi2015"][mode], "folds": folds})
    return {"diagnostic": "MOABB_1.2.0_native_subject_list_1_to_9", "subjects": list(range(1, 10)),
            "preset": preset,
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "full_export_manifest_sha256": full.manifest_sha256,
            "diagnostic_script_sha256": sha256(Path(__file__)),
            "canonical_export_unchanged": True, "shape": list(source.eeg_data.shape),
            "preprocessing": {k: getattr(preprocessor, k) for k in
                              ["target_fs", "l_freq", "h_freq", "notch_freq", "normalize_method",
                               "time_length", "apply_EA", "n_workers"]},
            "aggregation": "equal-weight subject balanced accuracy; deterministic single execution",
            "resources": resource_record(), "results": results}


def metric_view(row):
    """Compact metrics while predictions remain in checksummed companion files."""
    result = {k: v for k, v in row.items() if k != "prediction_report"}
    if "folds" in row:
        result["folds"] = [{k: v for k, v in fold.items()
                            if k not in {"test_source_rows", "truth", "prediction"}}
                           for fold in row["folds"]]
    return result


def compact_diagnostic(value, filename):
    compact = dict(value)
    compact["results"] = [metric_view(r) for r in value["results"]]
    compact["prediction_report"] = {"path": filename,
                                     **file_record(require_report_output(REPORT_ROOT / filename))}
    return compact


def compact_primary(summary):
    manifests = {d["dataset"]: d["manifest_sha256"] for d in summary["datasets"]}
    checked_folds = 0
    for index, row in enumerate(summary["results"]):
        filename = f"progress_{row['dataset']}_{row['preset']}_{row['protocol']}.json"
        paths = [REPORT_ROOT / filename, REPORT_ROOT / "remaining_primary" / filename]
        path = next((p for p in paths if p.exists()), None)
        if path is None:
            raise ValueError(f"Missing retained predictions: {filename}")
        path = require_report_output(path)
        payload = json.loads(path.read_text())
        if (payload["manifest_sha256"] != manifests[row["dataset"]]
                or metric_view({"folds": payload["folds"]})["folds"] != metric_view(row)["folds"]):
            raise ValueError(f"Prediction/metric provenance mismatch: {filename}")
        for fold in payload["folds"]:
            if len(fold["truth"]) != fold["test_count"] or len(fold["test_source_rows"]) != fold["test_count"]:
                raise ValueError(f"Retained test count mismatch: {filename}")
            score = 100 * balanced_accuracy_score(fold["truth"], fold["prediction"])
            if not np.isclose(score, fold["balanced_accuracy_percent"], atol=1e-10, rtol=0):
                raise ValueError(f"Retained predictions disagree with BCA: {filename}")
            checked_folds += 1
        mean = float(np.mean([f["balanced_accuracy_percent"] for f in payload["folds"]]))
        if not np.isclose(mean, row["balanced_accuracy_percent"], atol=1e-10, rtol=0):
            raise ValueError(f"Subject aggregation mismatch: {filename}")
        record = {"path": str(path.relative_to(REPORT_ROOT)), **file_record(path)}
        if "prediction_report" in row and row["prediction_report"] != record:
            raise ValueError(f"Retained predictions changed: {filename}")
        summary["results"][index] = {**metric_view(row), "prediction_report": record}
    summary["validation"]["retained_prediction_folds_verified"] = checked_folds


def merge_report(diagnostic):
    path = require_report_output(REPORT_ROOT / "summary.json")
    summary = json.loads(path.read_text())
    # Optional separate report destination for an independent one-thread worker.
    # Merge only disjoint dataset/protocol identities; never choose by score.
    remaining = require_report_output(REPORT_ROOT / "remaining_primary/summary.json")
    if remaining.exists():
        other = json.loads(remaining.read_text())
        if summary["verification_script_sha256"] != other["verification_script_sha256"]:
            raise ValueError("Primary workers executed different verifier code")
        identities = {(r["dataset"], r["preset"], r["protocol"]): r for r in summary["results"]}
        for row in other["results"]:
            key = row["dataset"], row["preset"], row["protocol"]
            if key in identities and metric_view(identities[key]) != metric_view(row):
                raise ValueError(f"Conflicting primary identity: {key}")
            if key not in identities:
                identities[key] = row
        summary["results"] = list(identities.values())
        datasets = {d["dataset"]: d for d in summary["datasets"]}
        for info in other["datasets"]:
            if info["dataset"] in datasets and datasets[info["dataset"]]["manifest_sha256"] != info["manifest_sha256"]:
                raise ValueError("Conflicting dataset source identity")
            datasets[info["dataset"]] = info
        summary["datasets"] = list(datasets.values())
    summary["historical_cohort_diagnostic"] = compact_diagnostic(diagnostic, "ssvep_legacy9_diagnostic.json")
    for info in summary["datasets"]:
        verification = json.loads((SOURCE_ROOTS[info["dataset"]] / "verification.json").read_text())
        info["all_subject_session_class_counts"] = verification["per_subject_session_class_counts"]
        info["all_class_counts"] = verification["class_counts"]
    text = "Historical-cohort diagnostic (subjects 1–9, reference TRCA model defaults): " + "; ".join(
        f"{r['protocol']} {r['balanced_accuracy_percent']:.4f}% versus paper {r['paper_percent']:.2f}% "
        f"(delta {r['difference_pp']:+.4f} pp)" for r in diagnostic["results"])
    text += (". These results remain separate from the required ten-subject primary comparison. "
             "The paper's rounded 94.07% / 98.77% are attainable on the nine-subject "
             "1620 / 324 test-trial grids, but not on the ten-subject 1800 / 360 grids "
             "under these balanced chronological splits.")
    summary["diagnosis"] = [t for t in summary["diagnosis"] if not t.startswith("Historical-cohort diagnostic")]
    summary["diagnosis"].append(text)
    cli_path = require_report_output(REPORT_ROOT / "ssvep_legacy9_cli_diagnostic.json")
    if cli_path.exists():
        cli = json.loads(cli_path.read_text())
        summary["historical_cli_diagnostic"] = compact_diagnostic(cli, "ssvep_legacy9_cli_diagnostic.json")
        cli_text = "Historical-cohort CLI-preprocessing diagnostic (subjects 1–9): " + "; ".join(
            f"{r['protocol']} {r['balanced_accuracy_percent']:.4f}% versus paper {r['paper_percent']:.2f}% "
            f"(delta {r['difference_pp']:+.4f} pp)" for r in cli["results"])
        cli_text += ". This fixed source-supported alternative is diagnostic, and is not substituted into the primary comparison."
        summary["diagnosis"] = [t for t in summary["diagnosis"] if not t.startswith("Historical-cohort CLI-preprocessing")]
        summary["diagnosis"].append(cli_text)
    native_path = require_report_output(REPORT_ROOT / "ssvep_legacy9_source_only_diagnostic.json")
    if native_path.exists():
        native = json.loads(native_path.read_text())
        summary["historical_source_only_diagnostic"] = compact_diagnostic(native, "ssvep_legacy9_source_only_diagnostic.json")
        native_text = "Historical-cohort direct-source diagnostic (subjects 1–9; native MOABB epochs, reference TRCA): " + "; ".join(
            f"{r['protocol']} {r['balanced_accuracy_percent']:.4f}% versus paper {r['paper_percent']:.2f}% "
            f"(delta {r['difference_pp']:+.4f} pp)" for r in native["results"])
        summary["diagnosis"] = [t for t in summary["diagnosis"] if not t.startswith("Historical-cohort direct-source")]
        summary["diagnosis"].append(native_text)
    channel_text = ("Verified BNCI2014009 native channel order differs from the reference's hard-coded names: "
                    "Fz, Cz, Pz, Oz, P3, P4, PO7, PO8, F3, F4, FCz, C3, C4, CP3, CPz, CP4. "
                    "Arrays retain that native order; the reference Xdawn model creates anonymous EEG names.")
    if channel_text not in summary["diagnosis"]:
        summary["diagnosis"].append(channel_text)
    cache = Path("/data1/llx/BigSmallcollab/cache")
    log = cache / "p300_ssvep_pytest.log"
    match = re.search(r"(\d+) passed", log.read_text())
    if not match or "failed" in log.read_text() or "ERROR" in log.read_text():
        raise ValueError("Requested pytest validation has not passed")
    idempotency = json.loads((cache / "p300_ssvep_idempotency.json").read_text())
    summary["validation"] = {"pytest_passed": int(match[1]),
                             "pytest_files": ["tests/test_p300_ssvep_datasets.py",
                                              "tests/test_experiment_config_loader.py"],
                             "pytest_log_sha256": sha256(log),
                             "pytest_cache_dir": "/tmp/pytest_cache_p300_ssvep",
                             "idempotency": idempotency}
    validation_text = (f"Validation: {match[1]} requested pytest tests passed; repeated export "
                       f"verified all sources and left {idempotency['file_count']} dataset files unchanged. "
                       "Alternative presets/cohorts above are post-hoc provenance diagnostics; "
                       "no preset is selected or substituted by test performance.")
    summary["diagnosis"] = [t for t in summary["diagnosis"] if not t.startswith("Validation:")]
    summary["diagnosis"].append(validation_text)
    compact_primary(summary)
    write_report(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merge-only", action="store_true")
    parser.add_argument("--preset", choices=["model_defaults", "cli", "source_only"], default="model_defaults")
    args = parser.parse_args()
    configure_torch()
    mne.set_log_level("ERROR")
    filename = "ssvep_legacy9_diagnostic.json" if args.preset == "model_defaults" else f"ssvep_legacy9_{args.preset}_diagnostic.json"
    path = require_report_output(REPORT_ROOT / filename)
    path.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        if args.merge_only:
            merge_report(json.loads(path.read_text()))
        else:
            atomic_json(path, diagnose(args.preset))


if __name__ == "__main__":
    main()
