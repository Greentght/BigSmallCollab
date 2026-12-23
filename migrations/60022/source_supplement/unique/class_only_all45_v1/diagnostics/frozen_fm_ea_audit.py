"""Matched frozen CBraMod/NeuroGPT EA supplement; see the v1 design document."""
from __future__ import annotations

import os

# Set these before importing the Stage 0 module or any numerical library.
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "TORCH_NUM_THREADS", "TORCH_NUM_INTEROP_THREADS", "BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import fcntl
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch

from diagnostics import frozen_fm_identity_audit as stage0
from diagnostics.frozen_fm_identity_audit import evaluate_features
from experiments.storage import (DATA_CACHE_ROOT, REPORTS_ROOT,
                                 require_external_output, require_report_output)

EXPERIMENT = "frozen_fm_ea_audit_v1"
CACHE_ROOT = DATA_CACHE_ROOT / EXPERIMENT
REPORT_ROOT = REPORTS_ROOT / EXPERIMENT
DATASETS = stage0.DATASETS
EA_TO_BASE = {
    "cbramod_ea_spatial_preserve": "cbramod_spatial_preserve",
    "cbramod_ea_global_mean": "cbramod_global_mean",
    "neurogpt_ea_global_mean": "neurogpt_global_mean",
    "neurogpt_ea_flatten": "neurogpt_flatten",
}
VARIANTS = tuple(EA_TO_BASE)
COMPARE_METRICS = ("subj_id_acc_5fold", "var_subj_r2", "subj_to_task_var_ratio",
                   "task_loso_acc", "task_within_acc", "fp_1nn_acc_k16")
EA_CONFIG = dict(
    placement="canonical_broadband_1000samples_250Hz_before_native_model_preprocessing",
    covariance="mean_trials(X @ X.T / T); no temporal centering or trace normalization",
    inverse_sqrt="float64_symmetric_eigh; eigenvalue_floor=epsilon_relative*trace(R)/C",
    epsilon_relative=1e-10, covariance_identity_atol=1e-4,
    fit_scope="each_subject_full_unlabeled_trials_only_including_evaluation_trials",
    preprocessing_transductive=True, output_dtype="float32",
)


def spatial_covariance(x):
    """Mean uncentered trial covariance, normalized by samples per trial."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 3 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("EA requires finite nonempty [trials, channels, samples]")
    return (x @ x.transpose(0, 2, 1)).mean(axis=0) / x.shape[-1]


def per_subject_ea(x, subjects):
    """Symmetric per-subject whitening; no task-label argument exists.

    Evaluation trials can influence their own subject's transform (transductive),
    but no trial from any other subject participates in that transform.
    """
    x = np.asarray(x)
    if x.ndim != 3 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("EA requires finite nonempty [trials, channels, samples]")
    s = stage0.aligned_labels(x, subjects)
    if s.dtype.kind not in "iu":
        raise ValueError("subject IDs must be integers")
    out = np.empty(x.shape, dtype=np.float32)
    checks = []
    for subject in np.unique(s):
        rows = np.flatnonzero(s == subject)
        block = np.asarray(x[rows], dtype=np.float64)
        covariance = spatial_covariance(block)
        covariance = (covariance + covariance.T) / 2
        eigenvalues, vectors = np.linalg.eigh(covariance)
        scale = float(np.trace(covariance) / x.shape[1])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError("EA requires positive subject covariance")
        epsilon = EA_CONFIG["epsilon_relative"] * scale
        transform = (vectors * np.maximum(eigenvalues, epsilon) ** -.5) @ vectors.T
        out[rows] = transform @ block
        if not np.isfinite(out[rows]).all():
            raise ValueError("EA output contains NaN/Inf")
        aligned_covariance = spatial_covariance(out[rows])
        error = float(np.max(np.abs(aligned_covariance - np.eye(x.shape[1]))))
        if error > EA_CONFIG["covariance_identity_atol"]:
            raise ValueError(f"subject {subject}: covariance cannot whiten to I (error={error})")
        checks.append(dict(subject=int(subject), n_trials=len(rows),
                           fit_rows_sha256=stage0.array_hash(rows),
                           input_sha256=stage0.array_hash(x[rows]),
                           covariance=covariance.tolist(), inverse_sqrt=transform.tolist(),
                           aligned_covariance=aligned_covariance.tolist(),
                           eigenvalue_min=float(eigenvalues.min()),
                           eigenvalue_max=float(eigenvalues.max()), epsilon=epsilon,
                           clipped_eigenvalues=int(np.sum(eigenvalues < epsilon)),
                           max_abs_covariance_identity_error=error))
    return out, dict(config=EA_CONFIG, subjects=checks, all_finite=True,
                     input_sha256=stage0.array_hash(x), output_sha256=stage0.array_hash(out))


def implementation_hashes():
    return {**stage0.implementation_hashes(),
            str(Path(__file__).relative_to(ROOT)): stage0.sha_file(__file__)}


def validate_stage0(hashes):
    """Fail closed on historical identity, report, metric or prediction mismatch."""
    summary_path = stage0.REPORT_ROOT / "summary.json"
    csv_path = stage0.REPORT_ROOT / "summary.csv"
    summary = json.loads(summary_path.read_text())
    base_hashes = {k: v for k, v in hashes.items() if k != str(Path(__file__).relative_to(ROOT))}
    if (summary["completed_cells"] != 24 or summary["expected_cells"] != 24
            or summary["probe"] != stage0.PROBE_CONFIG
            or summary["implementation_sha256"] != base_hashes):
        raise RuntimeError("Stage 0 is incomplete or its metric/implementation contract changed")
    records = {}
    for row in summary["results"]:
        key = row["dataset"], row["model_variant"]
        if key in records:
            raise RuntimeError("duplicate Stage 0 result")
        arrays, manifest = stage0.read_features(*key)
        folder = stage0.CACHE_ROOT / key[0] / key[1]
        evaluation = json.loads((folder / "evaluation.json").read_text())
        identity = dict(feature_manifest_sha256=stage0.sha_file(folder / "manifest.json"),
                        probe=stage0.PROBE_CONFIG, implementation_sha256=base_hashes)
        if (evaluation["identity"] != identity
                or manifest["identity"]["implementation_sha256"] != base_hashes
                or stage0.sha_file(folder / "probe_predictions.npz") != evaluation["predictions_sha256"]
                or any(row.get(k) != v for k, v in evaluation["summary"].items())):
            raise RuntimeError(f"Stage 0 evidence mismatch: {key}")
        with np.load(folder / "probe_predictions.npz", allow_pickle=False) as predictions:
            for field in ("y", "subjects", "trial_uid"):
                if not np.array_equal(predictions[field], arrays[field]):
                    raise RuntimeError(f"Stage 0 predictions misaligned: {key}/{field}")
        records[key] = dict(row=row, manifest=manifest, evaluation=evaluation,
                            labels={k: arrays[k] for k in ("y", "subjects", "trial_uid", "sample_uid")})
    if set(records) != {(d, v) for d in DATASETS for v in stage0.VARIANTS}:
        raise RuntimeError("Stage 0 cell set differs")
    with csv_path.open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    if len(csv_rows) != len(records) or len({(r["dataset"], r["model_variant"]) for r in csv_rows}) != 24:
        raise RuntimeError("Stage 0 CSV cell set differs")
    for csv_row in csv_rows:
        row = records[(csv_row["dataset"], csv_row["model_variant"])]["row"]
        for key, value in row.items():
            cell = csv_row.get(key)
            if isinstance(value, (int, float)) and not isinstance(value, bool):
                matches = cell is not None and np.isclose(float(cell), value, rtol=1e-14, atol=1e-14)
            else:
                matches = cell == ("" if value is None else str(value))
            if not matches:
                raise RuntimeError(f"Stage 0 CSV/JSON mismatch: {row['dataset']}/{key}")
    return records, dict(summary_csv=str(csv_path), summary_csv_sha256=stage0.sha_file(csv_path),
                         summary_json=str(summary_path), summary_json_sha256=stage0.sha_file(summary_path))


def validate_source(source, provenance, record):
    if provenance != record["manifest"]["identity"]["source"]:
        raise RuntimeError("EA source/order/session/window differs from Stage 0")
    for key, expected in record["labels"].items():
        actual = np.asarray(getattr(source, key), dtype=str) if key == "trial_uid" else getattr(source, key)
        if not np.array_equal(actual, expected):
            raise RuntimeError(f"EA source {key} differs from Stage 0")


def save_features(dataset, variant, features, source, identity, evidence):
    folder = require_external_output(CACHE_ROOT / dataset / variant)
    if folder.exists():
        raise FileExistsError(f"refuse to overwrite existing feature folder: {folder}")
    stage0.features_2d(features)
    path = folder / "features.npz"
    stage0.atomic_npz(path, features=np.asarray(features, dtype=np.float32), y=source.y,
                      subjects=source.subjects, trial_uid=np.asarray(source.trial_uid, dtype=str),
                      sample_uid=source.sample_uid)
    stage0.atomic_json(folder / "manifest.json", dict(
        identity=identity, evidence=evidence, feature_shape=list(features.shape), feature_dtype="float32",
        features_file_sha256=stage0.sha_file(path), created_utc=datetime.now(timezone.utc).isoformat()))


def read_features(dataset, variant, *, expected_identity=None):
    folder = require_external_output(CACHE_ROOT / dataset / variant)
    manifest = json.loads((folder / "manifest.json").read_text())
    if expected_identity is not None and manifest["identity"] != expected_identity:
        raise RuntimeError(f"EA cache identity mismatch: {folder}")
    if stage0.sha_file(folder / "features.npz") != manifest["features_file_sha256"]:
        raise RuntimeError(f"EA cache checksum mismatch: {folder}")
    with np.load(folder / "features.npz", allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    x = stage0.features_2d(arrays["features"])
    if (list(x.shape) != manifest["feature_shape"] or arrays["features"].dtype != np.float32
            or stage0.array_hash(arrays["trial_uid"]) != manifest["identity"]["source"]["trial_uid_sha256"]
            or any(len(arrays[k]) != len(x) for k in ("y", "subjects", "trial_uid", "sample_uid"))):
        raise RuntimeError("EA cache shape/dtype/row identity mismatch")
    return arrays, manifest


def extract_dataset(dataset, device, batch_size, hashes, resource, records):
    source, provenance = stage0.load_source(dataset)
    for variant in EA_TO_BASE.values():
        validate_source(source, provenance, records[(dataset, variant)])
    aligned, ea_evidence = per_subject_ea(source.x, source.subjects)
    for name, variants in (("cbramod", VARIANTS[:2]), ("neurogpt", VARIANTS[2:])):
        adapter, model, model_provenance = stage0.build_frozen(name, dataset, source.x.shape[1], device)
        before = stage0.model_state_hash(model)
        identities = {}
        for variant in variants:
            base = records[(dataset, EA_TO_BASE[variant])]["manifest"]
            if (model_provenance != base["identity"]["model"]
                    or before != base["evidence"]["state_sha256_before"]):
                raise RuntimeError("EA model/adapter/initial state differs from Stage 0")
            identities[variant] = dict(experiment=EXPERIMENT, seed=stage0.SEED,
                variant=variant, source=provenance, model=model_provenance,
                ea=EA_CONFIG, implementation_sha256=hashes,
                matched_no_ea_manifest_sha256=stage0.sha_file(
                    stage0.CACHE_ROOT / dataset / EA_TO_BASE[variant] / "manifest.json"))
        existing = [(CACHE_ROOT / dataset / v).exists() for v in variants]
        if any(existing):
            if not all(existing):
                raise RuntimeError("partial EA model-family cache; inspect instead of overwriting")
            for variant in variants:
                read_features(dataset, variant, expected_identity=identities[variant])
            print(f"verified existing EA features {dataset} {name}", flush=True)
        else:
            if name == "cbramod" and adapter._as_bool(adapter.cfg.get("apply_EA", False)):
                raise RuntimeError("native CBraMod must not apply a second EA")
            start = time.monotonic()
            inputs = adapter.preprocess(aligned)
            if not torch.isfinite(inputs).all():
                raise RuntimeError("native model preprocessing produced NaN/Inf")
            outputs = {v: [] for v in variants}
            with torch.no_grad():
                for pos in range(0, len(inputs), batch_size):
                    data = inputs[pos:pos + batch_size].to(device)
                    if name == "cbramod":
                        pooled = stage0.pool_cbramod(model.backbone(data).cpu().numpy())
                    else:
                        if model.fixed_channel_matrix is not None:
                            data = torch.einsum("oc,bct->bot", model.fixed_channel_matrix, data)
                        else:
                            data = model.channel_projection(data)
                        chunks = data.reshape(len(data), 22, 2, 500).permute(0, 2, 1, 3).reshape(-1, 22, 500)
                        tokens = model.encoder(chunks).reshape(len(data), 2, 27, 40).cpu().numpy()
                        pooled = stage0.pool_neurogpt(tokens)
                    for variant in variants:
                        outputs[variant].append(pooled[EA_TO_BASE[variant]])
            after = stage0.model_state_hash(model)
            if before != after or model.training or any(p.requires_grad for p in model.parameters()):
                raise RuntimeError("frozen model state changed")
            evidence = dict(ea=ea_evidence, native_preprocessing_config=adapter.cfg,
                            state_sha256_before=before, state_sha256_after=after,
                            extraction_seconds=time.monotonic() - start, resource=resource,
                            batch_size=batch_size, cpu_threads=1, num_workers=0,
                            preprocessing_transductive=True)
            for variant, parts in outputs.items():
                features = np.concatenate(parts)
                expected_shape = records[(dataset, EA_TO_BASE[variant])]["manifest"]["feature_shape"]
                if list(features.shape) != expected_shape:
                    raise RuntimeError("EA feature readout shape differs from Stage 0")
                save_features(dataset, variant, features, source, identities[variant], evidence)
                print(f"extracted {dataset} {variant} {features.shape}; "
                      f"max covariance error={max(s['max_abs_covariance_identity_error'] for s in ea_evidence['subjects']):.2g}",
                      flush=True)
        del adapter, model
        torch.cuda.empty_cache()


def evaluate_dataset(dataset, hashes, records):
    rows = []
    for variant in VARIANTS:
        arrays, manifest = read_features(dataset, variant)
        base = records[(dataset, EA_TO_BASE[variant])]
        for key, expected in base["labels"].items():
            if not np.array_equal(arrays[key], expected):
                raise RuntimeError(f"EA/Stage 0 probe rows differ: {key}")
        if manifest["identity"]["implementation_sha256"] != hashes:
            raise RuntimeError("implementation changed since EA extraction")
        if (manifest["identity"]["ea"] != EA_CONFIG
                or manifest["identity"]["source"] != base["manifest"]["identity"]["source"]
                or manifest["identity"]["model"] != base["manifest"]["identity"]["model"]):
            raise RuntimeError("EA evaluation contract differs from matched Stage 0")
        folder = CACHE_ROOT / dataset / variant
        evaluation_path = folder / "evaluation.json"
        predictions_path = folder / "probe_predictions.npz"
        identity = dict(feature_manifest_sha256=stage0.sha_file(folder / "manifest.json"),
                        probe=stage0.PROBE_CONFIG, implementation_sha256=hashes)
        if evaluation_path.exists():
            evaluation = json.loads(evaluation_path.read_text())
            if (evaluation["identity"] != identity
                    or stage0.sha_file(predictions_path) != evaluation["predictions_sha256"]):
                raise RuntimeError("completed EA evaluation identity/checksum differs")
        else:
            print(f"probing {dataset} {variant}", flush=True)
            start = time.monotonic()
            summary, details, predictions = evaluate_features(arrays["features"], arrays["y"], arrays["subjects"])
            for k in (8, 16):
                if details[f"fingerprint_k{k}"]["draws_sha256"] != base["evaluation"]["details"][f"fingerprint_k{k}"]["draws_sha256"]:
                    raise RuntimeError("EA fingerprint draws differ from Stage 0")
            stage0.atomic_npz(predictions_path, y=arrays["y"], subjects=arrays["subjects"],
                              trial_uid=arrays["trial_uid"], **predictions)
            evaluation = dict(identity=identity, summary=summary, details=details,
                              predictions_sha256=stage0.sha_file(predictions_path),
                              probe_seconds=time.monotonic() - start)
            stage0.atomic_json(evaluation_path, evaluation)
        row = dict(dataset=dataset, model_variant=variant, **evaluation["summary"],
                   preprocessing_transductive=True, centering_policy="transductive_subject_centering",
                   subspace_fit_policy="training_subjects_only_in_standardized_space",
                   feature_cache=str(folder / "features.npz"), manifest=str(folder / "manifest.json"),
                   evaluation=str(evaluation_path), probe_seconds=evaluation["probe_seconds"])
        rows.append(row)
        print(f"completed {dataset} {variant}: ID={row['subj_id_acc_5fold']:.2f} "
              f"LOSO={row['task_loso_acc']:.2f} within={row['task_within_acc']:.2f}", flush=True)
    return rows


def paired_loso(no_ea, with_ea):
    left = {r["subject"]: r["acc"] for r in no_ea["details"]["loso_raw"]["subjects"]}
    right = {r["subject"]: r["acc"] for r in with_ea["details"]["loso_raw"]["subjects"]}
    if left.keys() != right.keys():
        raise RuntimeError("unmatched LOSO subjects")
    differences = np.array([right[s] - left[s] for s in sorted(left)])
    rng = np.random.default_rng(stage0.SEED)
    lo, hi = np.percentile(rng.choice(differences, size=(2000, len(differences))).mean(1), [2.5, 97.5])
    return dict(subjects=sorted(left), differences_pp=differences.tolist(),
                mean_pp=float(differences.mean()), bootstrap_ci95_pp=[float(lo), float(hi)],
                improved_subjects=int(np.sum(differences > 0)), n_subjects=len(differences))


def comparison_rows(rows, records):
    compared, paired = [], []
    cells = [(r, records[(r["dataset"], EA_TO_BASE[r["model_variant"]])], "Stage0_EA_supplement") for r in rows]
    cells.extend((records[(d, "mirepnet_ea")]["row"], records[(d, "mirepnet_no_ea")],
                  "Stage0_retained_MIRepNet") for d in DATASETS)
    for ea, base, origin in cells:
        no = base["row"]
        row = dict(dataset=ea["dataset"], foundation_model=("MIRepNet" if origin.startswith("Stage0_retained")
                   else "CBraMod" if ea["model_variant"].startswith("cbramod") else "NeuroGPT"),
                   no_ea_variant=no["model_variant"], with_ea_variant=ea["model_variant"], result_origin=origin)
        for key in COMPARE_METRICS:
            a, b = no[key], ea[key]
            row[f"{key}_no_ea"] = a
            row[f"{key}_with_ea"] = b
            row[f"{key}_delta"] = None if a is None or b is None else b - a
        with_evaluation = json.loads(Path(ea["evaluation"]).read_text())
        detail = paired_loso(base["evaluation"], with_evaluation)
        row.update(task_loso_delta_ci95_low_pp=detail["bootstrap_ci95_pp"][0],
                   task_loso_delta_ci95_high_pp=detail["bootstrap_ci95_pp"][1],
                   task_loso_improved_subjects=detail["improved_subjects"], n_subjects=detail["n_subjects"],
                   no_ea_evaluation=no["evaluation"], with_ea_evaluation=ea["evaluation"],
                   preprocessing_transductive=True,
                   ea_placement=("Stage0_MIRepNet_after_8_30Hz_before_pad45" if origin.startswith("Stage0_retained")
                                 else EA_CONFIG["placement"]))
        compared.append(row)
        paired.append(dict(dataset=ea["dataset"], variant=ea["model_variant"], **detail))
    return compared, paired


def write_csv(path, rows):
    path = require_report_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(path)


def export_reports(rows, hashes, records, reference):
    compared, paired = comparison_rows(rows, records)
    notes = [
        "All accuracy deltas are percentage points; R2 and variance-ratio deltas are unitless. Exact float values are retained.",
        "16 new frozen EA cells; four MIRepNet EA comparisons reuse Stage 0, with no re-extraction or retraining.",
        "EA is fitted separately to each subject's full unlabeled canonical 250Hz broadband input before native preprocessing.",
        "preprocessing_transductive=True: evaluation covariances participate only in their own subject's EA; no task labels or cross-subject covariance pooling.",
        "One fixed seed 666; Stage 0 metric functions, probes, trial order, fingerprints and source/weight/config hashes are matched.",
        "LOSO and within-subject task accuracy weight subjects equally; subject ID averages five stratified random-trial folds.",
        "Paired LOSO intervals bootstrap subject differences 2000 times with seed 666; descriptive single-seed uncertainty.",
        "EA whitening is checked at its raw-input placement. Later CBraMod CAR/filtering and NeuroGPT z-scoring need not preserve identity covariance.",
        "CBraMod 001 retains native CAR; other native preprocessing is identical to Stage 0. No second native EA.",
        "Non-22-channel NeuroGPT retains its untrained frozen seed-666 montage convolution; 001 uses the official fixed matrix.",
        "AlexMI is the identical broadband 3-second window plus repeated first second, not four independent seconds.",
        "Fingerprint scores are conditional on full-subject EA, not a K-only acquisition protocol.",
        "MIRepNet's retained Stage 0 EA follows its 8-30Hz filter; these model-specific EA comparisons do not isolate placement across FMs.",
        "No test-driven tuning; identity suppression and decoding changes describe sensitivity, not proof of a causal identity mechanism.",
    ]
    stage0.atomic_json(require_report_output(REPORT_ROOT / "summary.json"), dict(
        experiment=EXPERIMENT, seed=stage0.SEED, completed_cells=len(rows), expected_cells=16,
        comparison_cells=len(compared), ea=EA_CONFIG, probe=stage0.PROBE_CONFIG,
        stage0_reference=reference, implementation_sha256=hashes, notes=notes,
        results=rows, comparisons=compared, paired_loso=paired))
    write_csv(REPORT_ROOT / "summary.csv", rows)
    write_csv(REPORT_ROOT / "comparison_ea_vs_no_ea.csv", compared)
    return compared


def print_comparison(rows):
    print("\nMatched EA comparison: accuracy (%), delta (pp); ID = subject-ID 5-fold", flush=True)
    print(f"{'Dataset':14} {'EA variant':29} {'ID noEA':>8} {'ID EA':>8} {'dID':>8} "
          f"{'LOSO noEA':>10} {'LOSO EA':>9} {'dLOSO':>8}")
    for row in rows:
        print(f"{row['dataset']:14} {row['with_ea_variant']:29} "
              f"{row['subj_id_acc_5fold_no_ea']:8.2f} {row['subj_id_acc_5fold_with_ea']:8.2f} "
              f"{row['subj_id_acc_5fold_delta']:+8.2f} {row['task_loso_acc_no_ea']:10.2f} "
              f"{row['task_loso_acc_with_ea']:9.2f} {row['task_loso_acc_delta']:+8.2f}")


def gpu_resource():
    # Reject disallowed visibility BEFORE any CUDA initialization or CUDA seed.
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("this supplement requires CUDA_VISIBLE_DEVICES=1 (physical GPU 1 only)")
    resource = stage0.gpu_resource()
    if resource["selected"].split(",")[0].strip() != "1":
        raise RuntimeError("selected GPU is not physical GPU 1")
    return resource


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "extract", "evaluate"), default="all")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.datasets)) != len(args.datasets):
        parser.error("positive batch size and unique datasets required")
    stage0.cpu_budget()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    root = require_external_output(CACHE_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = implementation_hashes()
        records, reference = validate_stage0(hashes)
        resource = gpu_resource() if args.phase != "evaluate" else None
        if resource is not None:
            torch.cuda.set_device(0)
            stage0.atomic_json(root / "resource.json", resource)
        rows = []
        for dataset in args.datasets:
            if args.phase != "evaluate":
                extract_dataset(dataset, torch.device("cuda:0"), args.batch_size, hashes, resource, records)
            if args.phase != "extract":
                rows.extend(evaluate_dataset(dataset, hashes, records))
                compared = export_reports(rows, hashes, records, reference)
        if args.phase == "extract":
            print("Extraction complete; run --phase evaluate for the probes.", flush=True)
        else:
            print_comparison(compared)
            print(f"\nExported {len(rows)}/16 EA cells and {len(compared)}/20 matched comparisons to {REPORT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
