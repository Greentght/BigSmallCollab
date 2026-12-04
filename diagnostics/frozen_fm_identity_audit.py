"""Frozen EEG identity/task audit; all feature/prediction caches stay external.

Run with the mirepnet environment, ``nice -n 10``, and one visible CUDA GPU.
See docs/frozen_fm_identity_audit_v1.md for definitions and interpretation limits.
"""
from __future__ import annotations

import os

# Must precede every numerical import (also applies when invoked as a module).
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "TORCH_NUM_THREADS", "TORCH_NUM_INTEROP_THREADS",
             "BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_key] = "1"

import argparse
import csv
import fcntl
import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import scipy
import sklearn
import torch
from sklearn.linear_model import RidgeClassifier
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

import config
from experiments.storage import (DATA_CACHE_ROOT, PRETRAINED_WEIGHTS_ROOT,
                                 REPORTS_ROOT, require_external_output,
                                 require_report_output)

SEED = 666
EXPERIMENT = "frozen_fm_identity_audit_v1"
CACHE_ROOT = DATA_CACHE_ROOT / "frozen_fm_audit_v1"
REPORT_ROOT = REPORTS_ROOT / EXPERIMENT
DATASETS = ("BNCI2014001", "BNCI2014004", "BNCI2015001", "AlexMI")
VARIANTS = ("cbramod_spatial_preserve", "cbramod_global_mean",
            "mirepnet_no_ea", "mirepnet_ea", "neurogpt_global_mean",
            "neurogpt_flatten")
PROBE_CONFIG = dict(classifier="RidgeClassifier", alpha=1.0, solver="lsqr",
                    tol=1e-5, max_iter=2000, fit_intercept=True,
                    class_weight=None, scaler="StandardScaler_train_fold_only",
                    pca=None, tuning="none", seed=SEED, folds=5)


def cpu_budget():
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)


def sha_file(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def array_hash(value):
    a = np.ascontiguousarray(value)
    if a.dtype.hasobject:
        raise ValueError("object arrays have unstable pointer hashes; use numeric or Unicode arrays")
    h = hashlib.sha256(str((a.dtype, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")
    tmp.replace(path)


def atomic_npz(path, **arrays):
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(tmp, **arrays)
    tmp.replace(path)


def features_2d(features):
    """Explicitly reject ambiguous higher-rank features; pooling is model-owned."""
    x = np.asarray(features, dtype=np.float64)
    if x.ndim != 2 or min(x.shape) == 0 or not np.isfinite(x).all():
        raise ValueError("features must be finite nonempty [N,D]")
    return x


def aligned_labels(x, labels):
    labels = np.asarray(labels)
    if labels.ndim != 1 or len(labels) != len(x):
        raise ValueError("labels must have one entry per feature row")
    return labels


def pool_cbramod(tokens):
    h = np.asarray(tokens)
    if h.ndim != 4 or h.shape[2:] != (4, 200):
        raise ValueError("CBraMod tokens must be [N,C,4,200]")
    return {"cbramod_spatial_preserve": h.mean(axis=2).reshape(len(h), -1),
            "cbramod_global_mean": h.mean(axis=(1, 2))}


def pool_neurogpt(tokens):
    h = np.asarray(tokens)
    if h.ndim != 4 or h.shape[1:] != (2, 27, 40):
        raise ValueError("NeuroGPT tokens must be [N,2,27,40]")
    return {"neurogpt_global_mean": h.mean(axis=(1, 2)),
            "neurogpt_flatten": h.reshape(len(h), 2160)}


def subject_center(features, subjects):
    """Transductive unlabeled mean removal; includes evaluation trials."""
    x = features_2d(features).copy()
    s = aligned_labels(x, subjects)
    for subject in np.unique(s):
        mask = s == subject
        x[mask] -= x[mask].mean(axis=0)
    return x


def _between_ss(x, labels):
    mean = x.mean(axis=0)
    return float(sum(np.sum(labels == key) * np.square(
        x[labels == key].mean(axis=0) - mean).sum() for key in np.unique(labels)))


def variance_decomposition(features, subjects, tasks, *, permutations=50, seed=SEED):
    """Descriptive trace ANOVA on globally coordinate-standardized features.

    Between SS = sum_g n_g ||mu_g-mu||²; total SS = sum_i ||z_i-mu||².
    Within-task SS = sum_s,c n_sc ||mu_sc-mu_s||², divided by within-subject SS.
    Global scaling here is descriptive only and never supplied to a probe.
    """
    x = features_2d(features)
    s, y = aligned_labels(x, subjects), aligned_labels(x, tasks)
    if permutations < 1:
        raise ValueError("at least one null permutation required")
    z = StandardScaler().fit_transform(x)
    total = float(np.square(z - z.mean(axis=0)).sum())
    if total <= np.finfo(float).eps:
        raise ValueError("variance decomposition requires nonconstant features")
    between_s, between_y = _between_ss(z, s), _between_ss(z, y)
    residual_ss = 0.0
    within_task_ss = 0.0
    for subject in np.unique(s):
        a = z[s == subject]
        residual_ss += float(np.square(a - a.mean(axis=0)).sum())
        within_task_ss += _between_ss(a, y[s == subject])
    rng = np.random.default_rng(seed)
    null = np.asarray([_between_ss(z, rng.permutation(s)) / total
                       for _ in range(permutations)])
    ratio = lambda a, b: float(a / b) if b > np.finfo(float).eps else None
    return dict(var_subj_r2=between_s / total, var_task_r2=between_y / total,
                var_task_within_subj_r2=ratio(within_task_ss, residual_ss),
                subj_to_task_var_ratio=ratio(between_s, between_y),
                null_subj_r2=float(null.mean()),
                null_subj_r2_sd=float(null.std(ddof=1)) if permutations > 1 else 0.0,
                subj_var_enrichment=ratio(between_s / total, float(null.mean())))


class InductiveSubjectErasure:
    """Train-only scaling and weighted between-subject centroid PCA projection.

    No test data argument exists in fit. Transform never refits, recenters a
    test subject, or uses its labels. Between PCA is weighted by trial counts.
    """
    def fit(self, features, subjects):
        x = features_2d(features)
        s = aligned_labels(x, subjects)
        keys, counts = np.unique(s, return_counts=True)
        if len(keys) < 2:
            raise ValueError("erasure needs at least two training subjects")
        self.scaler_ = StandardScaler().fit(x)
        z = self.scaler_.transform(x)
        centroids = np.stack([z[s == key].mean(axis=0) for key in keys])
        centered = (centroids - z.mean(axis=0)) * np.sqrt(counts[:, None])
        _, singular, vt = np.linalg.svd(centered, full_matrices=False)
        rank = int(np.sum(singular > (singular[0] * max(centered.shape)
                                     * np.finfo(float).eps)))
        self.requested_rank_ = min(len(keys) - 1, 8)
        self.basis_ = vt[:min(rank, self.requested_rank_)].T.copy()
        self.training_subjects_ = keys.copy()
        return self

    def transform(self, features):
        z = self.scaler_.transform(features_2d(features))
        return z - (z @ self.basis_) @ self.basis_.T


def fingerprint_stability(features, subjects, *, k, repeats=50, seed=SEED):
    """Raw embedding means, then L2 normalization; no task labels or scaling."""
    x = features_2d(features)
    s = aligned_labels(x, subjects)
    keys = np.unique(s)
    blocks = [np.flatnonzero(s == key) for key in keys]
    if len(keys) < 2 or k < 1 or repeats < 1 or any(len(b) < 2 * k for b in blocks):
        raise ValueError("need >=2 subjects and >=2K disjoint trials per subject")
    rng = np.random.default_rng(seed)
    same, different, accuracy = [], [], []
    draws = []
    off_diagonal = ~np.eye(len(keys), dtype=bool)
    for _ in range(repeats):
        selected = np.stack([rng.choice(block, size=2 * k, replace=False)
                             for block in blocks])
        means = [x[selected[:, offset:offset + k]].mean(axis=1) for offset in (0, k)]
        for i, mean in enumerate(means):
            norms = np.linalg.norm(mean, axis=1, keepdims=True)
            if np.any(norms <= np.finfo(float).eps):
                raise ValueError("zero-norm fingerprint is undefined")
            means[i] = mean / norms
        cosine = np.clip(means[0] @ means[1].T, -1, 1)
        same.append(float(np.diag(cosine).mean()))
        different.append(float(cosine[off_diagonal].mean()))
        accuracy.append(float(np.mean(cosine.argmax(axis=1) == np.arange(len(keys))) * 100))
        draws.append(selected)
    metrics = {f"fp_same_cos_k{k}": float(np.mean(same)),
               f"fp_diff_cos_k{k}": float(np.mean(different)),
               f"fp_1nn_acc_k{k}": float(np.mean(accuracy))}
    detail = dict(same_cos=same, different_cos=different, retrieval_acc_percent=accuracy,
                  retrieval_sd_percent=float(np.std(accuracy, ddof=1)) if repeats > 1 else 0.0,
                  draws_sha256=array_hash(np.stack(draws)), subjects=keys.tolist(),
                  seed=seed, repeats=repeats, k=k, raw_embedding_means=True)
    return metrics, detail


def _classifier():
    return RidgeClassifier(alpha=1.0, solver="lsqr", tol=1e-5, max_iter=2000,
                           fit_intercept=True, class_weight=None)


def _predict(train, labels, test, *, already_scaled=False):
    if not already_scaled:
        scale = StandardScaler().fit(train)
        train, test = scale.transform(train), scale.transform(test)
    model = _classifier().fit(train, labels)
    if model.n_iter_ is not None and np.max(model.n_iter_) >= PROBE_CONFIG["max_iter"]:
        raise RuntimeError("Ridge LSQR hit iteration cap; refuse an unconverged probe")
    return model.predict(test)


def _scores(y, prediction):
    return dict(acc=float(100 * accuracy_score(y, prediction)),
                ba=float(100 * balanced_accuracy_score(y, prediction)))


def cv_probe(features, labels):
    x = features_2d(features)
    y = aligned_labels(x, labels)
    _, counts = np.unique(y, return_counts=True)
    if counts.min() < 5:
        raise ValueError("five-fold stratification requires >=5 trials per class")
    predictions = np.empty_like(y)
    fold_ids = np.empty(len(y), dtype=np.int64)
    folds = []
    for fold, (train, test) in enumerate(StratifiedKFold(
            5, shuffle=True, random_state=SEED).split(x, y)):
        predictions[test] = _predict(x[train], y[train], x[test])
        fold_ids[test] = fold
        folds.append(_scores(y[test], predictions[test]))
    return dict(acc=float(np.mean([v["acc"] for v in folds])),
                ba=float(np.mean([v["ba"] for v in folds])), folds=folds), predictions, fold_ids


def within_probe(features, tasks, subjects):
    predictions = np.empty_like(tasks)
    fold_ids = np.empty(len(tasks), dtype=np.int64)
    details = []
    for subject in np.unique(subjects):
        mask = subjects == subject
        _, predictions[mask], fold_ids[mask] = cv_probe(features[mask], tasks[mask])
        details.append(dict(subject=int(subject), **_scores(tasks[mask], predictions[mask])))
    return dict(acc=float(np.mean([v["acc"] for v in details])),
                ba=float(np.mean([v["ba"] for v in details])), subjects=details), predictions, fold_ids


def loso_probe(features, tasks, subjects, *, erase=False):
    predictions = np.empty_like(tasks)
    details = []
    for subject in np.unique(subjects):
        test = subjects == subject
        train = ~test
        if erase:
            projection = InductiveSubjectErasure().fit(features[train], subjects[train])
            prediction = _predict(projection.transform(features[train]), tasks[train],
                                  projection.transform(features[test]), already_scaled=True)
            rank = int(projection.basis_.shape[1])
        else:
            prediction = _predict(features[train], tasks[train], features[test])
            rank = 0
        predictions[test] = prediction
        details.append(dict(subject=int(subject), n_train=int(train.sum()), n_test=int(test.sum()),
                            erasure_rank=rank, **_scores(tasks[test], prediction)))
    scores = dict(acc=float(np.mean([v["acc"] for v in details])),
                  ba=float(np.mean([v["ba"] for v in details])), subjects=details)
    values = np.asarray([v["acc"] for v in details])
    rng = np.random.default_rng(SEED)
    ci = np.percentile(rng.choice(values, size=(2000, len(values)), replace=True).mean(axis=1), [2.5, 97.5])
    scores["subject_bootstrap_acc_ci95"] = ci.tolist()
    return scores, predictions


def evaluate_features(features, tasks, subjects):
    x = features_2d(features)
    y, s = aligned_labels(x, tasks), aligned_labels(x, subjects)
    summary = dict(n_trials=len(x), n_subjects=len(np.unique(s)), n_classes=len(np.unique(y)),
                   feat_dim=x.shape[1], subject_chance_acc=100 / len(np.unique(s)),
                   task_chance_acc=100 / len(np.unique(y)))
    summary.update(variance_decomposition(x, s, y))
    predictions, details = {}, {}
    sid, predictions["subject_id"], predictions["subject_id_fold"] = cv_probe(x, s)
    summary["subj_id_acc_5fold"] = sid["acc"]
    details["subject_id"] = sid
    centered = subject_center(x, s)
    for name, data in (("raw", x), ("erased", centered)):
        pooled, predictions[f"pooled_{name}"], predictions[f"pooled_{name}_fold"] = cv_probe(data, y)
        summary[f"task_pooled_5fold_{name}"] = pooled["acc"]
        details[f"pooled_{name}"] = pooled
    for name, data in (("raw", x), ("subject_center", centered)):
        scores, predictions[f"within_{name}"], predictions[f"within_{name}_fold"] = within_probe(data, y, s)
        key = "task_within" if name == "raw" else "task_within_after_subj_center"
        summary[f"{key}_acc"] = scores["acc"]
        summary[f"{key}_ba"] = scores["ba"]
        details[f"within_{name}"] = scores
    for name, data, erase in (("raw", x, False), ("subject_center", centered, False),
                              ("subspace_erasure", x, True)):
        scores, predictions[f"loso_{name}"] = loso_probe(data, y, s, erase=erase)
        key = "task_loso" if name == "raw" else f"task_loso_after_{'subj_center' if name == 'subject_center' else name}"
        summary[f"{key}_acc"] = scores["acc"]
        summary[f"{key}_ba"] = scores["ba"]
        details[f"loso_{name}"] = scores
    for k in (8, 16):
        metrics, details[f"fingerprint_k{k}"] = fingerprint_stability(x, s, k=k)
        summary.update(metrics)
    return summary, details, predictions


def load_source(dataset):
    """Reuse the exact broadband few-shot source/window contract, without a split."""
    from data.loso_source import load_dataset_subjects
    cfg = config.load_dataset_config(dataset)
    if dataset == "AlexMI":
        from experiments.finetune.labram_alexmi_broadband import load_alexmi_broadband
        from mne.filter import resample
        source = load_alexmi_broadband()
        three = resample(source.x, up=125, down=256, axis=2)[..., :750].astype(np.float32)
        source.x = np.concatenate([three, three[..., :250]], axis=2)
        session = "0"
        window = "MNE_resample_512_to_250_take750_then_repeat_first250; 3s_plus_1s_repeat"
    else:
        loso = config.load_loso_dataset_config(dataset)
        expected = Path("/data1/llx") / dataset / "wide_fre_band"
        if Path(loso["source_directory"]).resolve() != expected.resolve():
            raise ValueError("only canonical broadband source is authorized")
        source = load_dataset_subjects(dataset, list(range(int(cfg["num_subjects"]))))
        session = {"BNCI2014001": "0train", "BNCI2014004": "3test", "BNCI2015001": "0A"}[dataset]
        window = "first1000_native" if dataset != "BNCI2015001" else "SciPy_FFT_resample_512_to_250_then_first1000"
    x, y, s = source.x, source.y, source.subjects
    if x.shape != (len(y), int(cfg["channels"]), 1000):
        raise ValueError(f"noncanonical input shape: {dataset} {x.shape}")
    if len(np.unique(s)) != cfg["num_subjects"] or len(np.unique(y)) != 2:
        raise ValueError("incomplete dataset/task")
    if len(set(source.trial_uid.tolist())) != len(y) or not np.isfinite(x).all():
        raise ValueError("duplicate trial identities or nonfinite EEG")
    counts = [int(np.sum(s == key)) for key in range(cfg["num_subjects"])]
    expected_counts = [40] * 8 if dataset == "AlexMI" else cfg["loso"]["per_subject_trials"]
    if counts != expected_counts:
        raise ValueError(f"unexpected per-subject trial counts: {counts}")
    manifest = json.loads((source.source_path / "manifest.json").read_text())
    provenance = dict(dataset=dataset, path=str(source.source_path), selected_session=session,
                      window=window, sample_rate=250, samples=1000, source_manifest=manifest,
                      source_manifest_sha256=source.source_manifest_sha256,
                      class_mapping=source.identity.get("class_mapping", cfg.get("loso", {}).get("class_mapping")),
                      trial_uid_sha256=array_hash(np.asarray(source.trial_uid, dtype=str)),
                      source_array_sha256=array_hash(x), per_subject_trials=counts,
                      class_counts_by_subject={str(key): np.bincount(y[s == key], minlength=2).tolist()
                                               for key in np.unique(s)})
    return source, provenance


def implementation_hashes():
    paths = [Path(__file__), ROOT / "config.py", ROOT / "data/loso_source.py",
             ROOT / "data/preproc.py", ROOT / "data/channels.py", ROOT / "models/base.py",
             ROOT / "models/__init__.py", ROOT / "experiments/storage.py",
             ROOT / "experiments/finetune/labram_alexmi_broadband.py"]
    for name in ("cbramod", "mirepnet", "neurogpt"):
        paths.extend(sorted((ROOT / "models" / name).glob("*.py")))
    paths.extend(ROOT / "configs/datasets" / f"{name}.yaml" for name in DATASETS)
    paths.extend(ROOT / "configs/models" / f"{name}.yaml" for name in ("cbramod", "mirepnet", "neurogpt"))
    return {str(path.relative_to(ROOT)): sha_file(path) for path in paths}


def model_state_hash(model):
    return digest({key: array_hash(value.detach().cpu().numpy())
                   for key, value in sorted(model.state_dict().items())})


def build_frozen(name, dataset, channels, device):
    from models import get_adapter
    weight = Path(config.weight_path(name)).resolve()
    if PRETRAINED_WEIGHTS_ROOT.resolve() not in weight.parents:
        raise ValueError("official weights must remain under /data1/llx/pre_weight")
    # Only this GPU is visible in the CLI; do not seed unrelated CUDA devices.
    torch.default_generator.manual_seed(SEED)
    if device.type == "cuda":
        torch.cuda.manual_seed(SEED)
    extra = {}
    if name == "cbramod":
        cfg = config.load_model_config(name, dataset, "loso")
        cfg.update(skip_preprocess=False, in_channels=channels, pretrain=str(weight))
    elif name == "mirepnet":
        # Infer the official width instead of silently using a mismatching YAML.
        state = torch.load(weight, map_location="cpu", weights_only=False)
        width = int(state["embedding.projection.0.weight"].shape[0])
        cfg = dict(emb_size=width, depth=6, pretrain=str(weight), skip_preprocess=True)
        extra["official_embedding_width"] = width
        extra["requested_128_dimension_matches_checkpoint"] = width == 128
    else:
        manifest = json.loads((Path("/data1/llx") / dataset / "wide_fre_band/manifest.json").read_text())
        verified = False
        if channels == 22:
            from data.channels import BNCI2014001_chn_names
            expected = ("FZ", "FC3", "FC1", "FCZ", "FC2", "FC4", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "CP3", "CP1", "CPZ", "CP2", "CP4", "P1", "PZ", "P2", "POZ")
            verified = (tuple(str(v).upper() for v in manifest["channels"]) == expected
                        and tuple(BNCI2014001_chn_names) == expected)
            if not verified:
                raise ValueError("NeuroGPT source electrode order not verified")
        cfg = dict(input_channels=channels, pretrain=str(weight), channel_order_verified=verified)
        matrix = PRETRAINED_WEIGHTS_ROOT / "neurogpt/tMatrix_value.npy"
        if verified:
            extra.update(channel_matrix_path=str(matrix), channel_matrix_sha256=sha_file(matrix))
        extra["channel_mapping"] = ("official_fixed_22x22_matrix" if verified else
                                    "untrained_frozen_random_C_to_22_Conv1d_maxnorm1_seed666")
    adapter = get_adapter(name, device=device, dataset_name=dataset, **cfg)
    model = adapter.build(2)
    model.eval()
    model.requires_grad_(False)
    if name == "mirepnet":
        expected = {k: v for k, v in model.state_dict().items()
                    if k.startswith(("embedding.", "transformer."))}
        missing = [k for k, v in expected.items() if k not in state or not torch.equal(v.cpu(), state[k])]
        if missing:
            raise RuntimeError(f"MIRepNet official encoder coverage failed: {missing[:8]}")
        extra["verified_encoder_tensors"] = len(expected)
    if name == "neurogpt":
        extra["native_checkpoint_loading_report"] = adapter.pretrained_report
        if model.channel_projection is not None:
            extra["random_projection_state_sha256"] = model_state_hash(model.channel_projection)
    return adapter, model, dict(name=name, checkpoint=str(weight), checkpoint_sha256=sha_file(weight),
                                adapter_config=cfg, seed=SEED, frozen=True, eval=True,
                                no_grad=True, **extra)


def save_features(dataset, variant, features, source, identity, evidence):
    folder = require_external_output(CACHE_ROOT / dataset / variant)
    path = folder / "features.npz"
    manifest_path = folder / "manifest.json"
    if path.exists() or manifest_path.exists():
        raise FileExistsError(f"refuse to overwrite an existing feature cache: {folder}")
    features_2d(features)
    atomic_npz(path, features=np.asarray(features, dtype=np.float32), y=source.y,
               subjects=source.subjects, trial_uid=np.asarray(source.trial_uid, dtype=str),
               sample_uid=source.sample_uid)
    atomic_json(manifest_path, dict(identity=identity, evidence=evidence,
                feature_shape=list(features.shape), feature_dtype="float32",
                features_file_sha256=sha_file(path), created_utc=datetime.now(timezone.utc).isoformat()))


def extract_dataset(dataset, device, batch_size, hashes, resource):
    source, provenance = load_source(dataset)
    for name, variants in (("cbramod", VARIANTS[:2]), ("mirepnet", VARIANTS[2:4]),
                           ("neurogpt", VARIANTS[4:])):
        adapter, model, model_provenance = build_frozen(name, dataset, source.x.shape[1], device)
        base_identity = dict(experiment=EXPERIMENT, seed=SEED, source=provenance,
                             model=model_provenance, implementation_sha256=hashes)
        identities = {v: dict(base_identity, variant=v) for v in variants}
        existing = [(CACHE_ROOT / dataset / v / "manifest.json").exists() for v in variants]
        if any(existing):
            if not all(existing):
                raise RuntimeError("partial model-family cache; inspect instead of overwriting")
            for v in variants:
                read_features(dataset, v, expected_identity=identities[v])
            print(f"verified existing features {dataset} {name}", flush=True)
            del model
            torch.cuda.empty_cache()
            continue
        start = time.monotonic()
        before = model_state_hash(model)
        outputs = {v: [] for v in variants}
        if name == "cbramod":
            inputs = adapter.preprocess(source.x)
            with torch.no_grad():
                for pos in range(0, len(inputs), batch_size):
                    tokens = model.backbone(inputs[pos:pos + batch_size].to(device)).cpu().numpy()
                    for v, h in pool_cbramod(tokens).items():
                        outputs[v].append(h)
            arrays = {v: np.concatenate(parts) for v, parts in outputs.items()}
            preprocessing = dict(policy="native_LOSO_CBraMod_adapter", config=adapter.cfg,
                                 pooling="backbone_before_proj_out; mean_time_then_flatten_channels / mean_channels_time")
        elif name == "mirepnet":
            from data.preproc import bandpass
            arrays = {v: np.empty((len(source.y), model_provenance["official_embedding_width"]), dtype=np.float32)
                      for v in variants}
            for subject in np.unique(source.subjects):
                rows = np.flatnonzero(source.subjects == subject)
                filtered = bandpass(source.x[rows].astype(np.float64), 250, 8, 30).astype(np.float32)
                for v in variants:
                    block = adapter._EA(filtered).astype(np.float32) if v == "mirepnet_ea" else filtered
                    padded = adapter._pad(block, adapter._template, adapter._src_channels[dataset]).astype(np.float32)
                    with torch.no_grad():
                        for pos in range(0, len(rows), batch_size):
                            data = torch.from_numpy(padded[pos:pos + batch_size]).to(device)
                            arrays[v][rows[pos:pos + batch_size]] = model(data)[0].cpu().numpy()
            preprocessing = dict(policy="order4_Butterworth_8_30Hz_filtfilt_then_optional_per_subject_EA_then_inverse_distance_pad45",
                                 ea_fit_scope="all_unlabeled_subject_trials_for_EA_variant",
                                 pooling="mlm_mask_transformer_token_mean_before_clshead",
                                 fingerprint_ea_caveat="K-trial means conditional on full-subject EA, not K-only EA estimation")
        else:
            inputs = adapter.preprocess(source.x)
            with torch.no_grad():
                for pos in range(0, len(inputs), batch_size):
                    data = inputs[pos:pos + batch_size].to(device)
                    if model.fixed_channel_matrix is not None:
                        data = torch.einsum("oc,bct->bot", model.fixed_channel_matrix, data)
                    else:
                        data = model.channel_projection(data)
                    chunks = data.reshape(len(data), 22, 2, 500).permute(0, 2, 1, 3).reshape(-1, 22, 500)
                    tokens = model.encoder(chunks).reshape(len(data), 2, 27, 40).cpu().numpy()
                    for v, h in pool_neurogpt(tokens).items():
                        outputs[v].append(h)
            arrays = {v: np.concatenate(parts) for v, parts in outputs.items()}
            preprocessing = dict(policy="native_per_trial_per_channel_time_zscore_then_channel_map_then_two_500sample_chunks",
                                 pooling="mean_2chunks_27tokens -> 40 / chunk_token_feature_flatten -> 2160")
        after = model_state_hash(model)
        if before != after or model.training or any(p.requires_grad for p in model.parameters()):
            raise RuntimeError("frozen model state changed during extraction")
        evidence = dict(preprocessing=preprocessing, state_sha256_before=before,
                        state_sha256_after=after, extraction_seconds=time.monotonic() - start,
                        resource=resource, batch_size=batch_size, cpu_threads=1, num_workers=0)
        for v in variants:
            save_features(dataset, v, arrays[v], source, identities[v], evidence)
            print(f"extracted {dataset} {v} {arrays[v].shape} family_seconds={evidence['extraction_seconds']:.1f}", flush=True)
        del model, arrays
        torch.cuda.empty_cache()


def read_features(dataset, variant, *, expected_identity=None):
    folder = require_external_output(CACHE_ROOT / dataset / variant)
    manifest = json.loads((folder / "manifest.json").read_text())
    if expected_identity is not None and manifest["identity"] != expected_identity:
        raise RuntimeError(f"feature cache identity mismatch: {folder}")
    path = folder / "features.npz"
    if sha_file(path) != manifest["features_file_sha256"]:
        raise RuntimeError(f"feature cache checksum mismatch: {folder}")
    with np.load(path, allow_pickle=False) as archive:
        arrays = {key: archive[key] for key in archive.files}
    x = features_2d(arrays["features"])
    if list(x.shape) != manifest["feature_shape"]:
        raise RuntimeError("cached feature shape mismatch")
    if array_hash(arrays["trial_uid"]) != manifest["identity"]["source"]["trial_uid_sha256"]:
        raise RuntimeError("cached trial identities differ from manifest")
    for key in ("y", "subjects", "trial_uid", "sample_uid"):
        if len(arrays[key]) != len(x):
            raise ValueError("cache row alignment mismatch")
    return arrays, manifest


def evaluate_dataset(dataset, hashes):
    rows = []
    for variant in VARIANTS:
        arrays, manifest = read_features(dataset, variant)
        if manifest["identity"]["implementation_sha256"] != hashes:
            raise RuntimeError("implementation changed since extraction; inspect provenance")
        folder = CACHE_ROOT / dataset / variant
        identity = dict(feature_manifest_sha256=sha_file(folder / "manifest.json"),
                        probe=PROBE_CONFIG, implementation_sha256=hashes)
        evaluation_path = folder / "evaluation.json"
        predictions_path = folder / "probe_predictions.npz"
        if evaluation_path.exists():
            evaluation = json.loads(evaluation_path.read_text())
            if (evaluation["identity"] != identity or
                    sha_file(predictions_path) != evaluation["predictions_sha256"]):
                raise RuntimeError("completed probe identity/checksum mismatch")
        else:
            start = time.monotonic()
            print(f"probing {dataset} {variant}", flush=True)
            summary, details, predictions = evaluate_features(arrays["features"], arrays["y"], arrays["subjects"])
            atomic_npz(predictions_path, y=arrays["y"], subjects=arrays["subjects"],
                       trial_uid=arrays["trial_uid"], **predictions)
            evaluation = dict(identity=identity, summary=summary, details=details,
                              predictions_sha256=sha_file(predictions_path),
                              probe_seconds=time.monotonic() - start)
            atomic_json(evaluation_path, evaluation)
        row = dict(dataset=dataset, model_variant=variant, **evaluation["summary"],
                   preprocessing_transductive=(variant == "mirepnet_ea"),
                   centering_policy="transductive_subject_centering",
                   subspace_fit_policy="training_subjects_only_in_standardized_space",
                   feature_cache=str(folder / "features.npz"), manifest=str(folder / "manifest.json"),
                   evaluation=str(evaluation_path), probe_seconds=evaluation["probe_seconds"])
        rows.append(row)
        print(f"completed {dataset} {variant}: ID={row['subj_id_acc_5fold']:.2f} LOSO={row['task_loso_acc']:.2f} within={row['task_within_acc']:.2f}", flush=True)
    return rows


def export_reports(rows, hashes):
    json_path = require_report_output(REPORT_ROOT / "summary.json")
    csv_path = require_report_output(REPORT_ROOT / "summary.csv")
    notes = ["All accuracies and balanced accuracies are percentages; R2 and cosines are unitless.",
             "One seed 666, no teacher finetuning or diagnostic hyperparameter selection; 24 planned cells.",
             "LOSO/within means weight subjects equally; subject-ID and pooled probes average five folds.",
             "Subject ID is random-trial CV in one session, not cross-session or unseen-subject identification.",
             "All probe scalers and inductive subspaces fit training folds only; EA uses all unlabeled subject trials.",
             "EA fingerprint stability is conditional on full-subject covariance, not a K-only acquisition result.",
             "Subject centering uses all unlabeled trials including evaluation data: transductive_subject_centering.",
             "Inductive erasure rank=min(n_train_subjects-1,8), capped by numerical rank; no refit after projection.",
             "Variance: global descriptive coordinate z-score; trace SS ratios; null averages 50 subject permutations.",
             "Fingerprints: two disjoint K-trial subsets, raw means L2-normalized, 50 repeats, no class balancing.",
             "AlexMI uses verified broadband 3-second epochs plus repeated first second, matching fixed_fewshot.",
             "MIRepNet feature width is read from official weights; no random dimension-changing encoder layers.",
             "Non-22-channel NeuroGPT projection is untrained, frozen, seeded 666; BNCI2014001 uses official matrix.",
             "These diagnostics describe associations and intervention sensitivity, not a causal identity mechanism.",
             "No test-based module or hyperparameter selection; future Stage 1 choices need calibration-only validation."]
    atomic_json(json_path, dict(experiment=EXPERIMENT, seed=SEED, completed_cells=len(rows),
                               expected_cells=len(DATASETS) * len(VARIANTS), probe=PROBE_CONFIG,
                               notes=notes, implementation_sha256=hashes, results=rows))
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = csv_path.with_name(csv_path.name + ".tmp")
    with tmp.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(csv_path)


def gpu_resource():
    # Query only; never change or terminate another process.
    snapshot = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,name,utilization.gpu,memory.free",
                                        "--format=csv,noheader,nounits"], text=True)
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "")
    if not visible or "," in visible:
        raise RuntimeError("set CUDA_VISIBLE_DEVICES to exactly one physical GPU index or UUID")
    matches = [line for line in snapshot.splitlines() if visible in (line.split(",")[0].strip(), line.split(",")[1].strip())]
    if len(matches) != 1:
        raise RuntimeError("cannot identify selected physical GPU")
    fields = [v.strip() for v in matches[0].split(",")]
    if int(fields[-1]) < 8192 or int(fields[-2]) >= 100:
        raise RuntimeError("audit requires a GPU below 100% utilization and >=8GiB free")
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError("launch the audit with nice -n 10")
    return dict(nvidia_smi=snapshot, selected=matches[0], cuda_visible_devices=visible,
                nice=os.getpriority(os.PRIO_PROCESS, 0), cpu_threads=1, num_workers=0,
                software=dict(python=platform.python_version(), numpy=np.__version__, scipy=scipy.__version__,
                              sklearn=sklearn.__version__, torch=torch.__version__),
                hostname=platform.node(), queried_utc=datetime.now(timezone.utc).isoformat())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("all", "extract", "evaluate"), default="all")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.batch_size < 1 or len(set(args.datasets)) != len(args.datasets):
        parser.error("positive batch size and unique datasets required")
    cpu_budget()
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    root = require_external_output(CACHE_ROOT)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        hashes = implementation_hashes()
        resource = gpu_resource() if args.phase != "evaluate" else None
        if resource is not None:
            torch.cuda.set_device(0)
            atomic_json(root / "resource.json", resource)
        rows = []
        for dataset in args.datasets:
            if args.phase != "evaluate":
                extract_dataset(dataset, torch.device("cuda:0"), args.batch_size, hashes, resource)
            if args.phase != "extract":
                rows.extend(evaluate_dataset(dataset, hashes))
                export_reports(rows, hashes)
        if args.phase == "extract":
            print("Extraction complete; run --phase evaluate for CPU probes.", flush=True)
        else:
            print(f"Exported {len(rows)} cells to {REPORT_ROOT}", flush=True)


if __name__ == "__main__":
    main()
