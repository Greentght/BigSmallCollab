"""Frozen-cache-only identity collaboration LOSO; see the Stage 1 design doc."""
from __future__ import annotations

import os
for _key in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
             "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
             "TORCH_NUM_THREADS", "TORCH_NUM_INTEROP_THREADS", "BIGSMALLCOLLAB_CPU_THREADS"):
    os.environ[_key] = "1"
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"

import argparse
import copy
import csv
import fcntl
import hashlib
import io
import json
from pathlib import Path
import random
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import torch
from scipy.stats import t as student_t
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.preprocessing import StandardScaler

import config
from collab.identity_collab import (FilmStudent, TrainingOnlyFingerprintPCA,
    conditional_linear_cka, cka_weight, gradient_diagnostics, l2_normalize,
    training_fingerprints)
from experiments.storage import (DATA_CACHE_ROOT, REPORTS_ROOT, RESULTS_ROOT,
    require_external_output, require_report_output)
from models import get_adapter

EXPERIMENT = "identity_collab_stage1_v1"
ARTIFACTS = RESULTS_ROOT / "loso" / EXPERIMENT
CACHE = DATA_CACHE_ROOT / EXPERIMENT
FROZEN = DATA_CACHE_ROOT / "frozen_fm_audit_v1"
REPORT = REPORTS_ROOT / EXPERIMENT
DATASETS = ("BNCI2014001", "BNCI2014004")
STUDENTS = ("ifnet", "eegnet", "adfcnn")
DISPLAY = dict(ifnet="IFNet", eegnet="EEGNet", adfcnn="ADFCNN")
SEEDS = (666, 667, 668)
TRAINED = ("ce_matched", "path2_cka_fm", "path2_ctrl_onehot", "path2_ctrl_random", "path1_film_fm")
FILM_EVALUATED = ("path1_film_transductive", "path1_film_k16", "path1_ctrl_wrong_subj", "path1_ctrl_zero_fp")
EVALUATED = TRAINED[:4] + FILM_EVALUATED
ALLOWED_GPUS = (0, 4, 8)
PROTOCOL = dict(epochs=100, seeds=list(SEEDS), source_subjects=8, target_subjects=1,
    lambda_cka=0.2, warmup_epochs=5, ramp_epochs=5, cka_reduction="macro_present_classes_n_ge_2",
    cka_estimator="biased_centered_linear_gram", pca_solver="full", pca_max_components=64,
    fingerprint_k=16, fingerprint_dropout=0.1, fingerprint_jitter=0.05,
    k16_draw_seeds=[666, 667, 668, 669, 670], random_reference_seed=666,
    diagnostics_epochs=[1, 10, 50, 100], diagnostics="fixed_source_training_subset_no_selection",
    grad_clip_norm=1.0, optimizer="AdamW", schedule="CosineAnnealingLR_epoch_end",
    num_workers=0, cpu_threads=1, batch_shuffle="CPU_torch_Generator_seed_native_randperm_per_epoch",
    dropout="native_CPU_and_current_CUDA_streams_preserved_and_checked",
    inference_teacher=False, teacher_forward_calls=0, deterministic_algorithms=True,
    film_zero_control="zero_input_to_same_trained_adapter_biases_retained")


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


def array_hash(array):
    a = np.ascontiguousarray(array)
    if a.dtype.hasobject:
        raise ValueError("object array has no stable physical identity")
    h = hashlib.sha256(str((a.dtype, a.shape)).encode())
    h.update(a.tobytes())
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
    temporary.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def atomic_npz(path, **arrays):
    path = require_external_output(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.stem + f".{os.getpid()}.tmp.npz")
    np.savez_compressed(temporary, **arrays)
    temporary.replace(path)


def implementation():
    paths = [Path(__file__), ROOT / "collab/identity_collab.py", ROOT / "config.py",
             ROOT / "data/loso_source.py", ROOT / "data/preproc.py", ROOT / "models/base.py",
             ROOT / "models/__init__.py", ROOT / "experiments/storage.py"]
    for name in STUDENTS:
        paths += sorted((ROOT / "models" / name).glob("*.py"))
        paths += [ROOT / "configs/models" / f"{name}.yaml"]
    paths += [ROOT / "configs/datasets" / f"{name}.yaml" for name in DATASETS]
    return {str(p.relative_to(ROOT)): sha_file(p) for p in paths}


def validate_alignment(source, arrays, manifest, variant):
    """Exact equality, not a set join or silent reorder, is the cache contract."""
    p = manifest["identity"]["source"]
    if len(source.y) != len(arrays["features"]) or list(arrays["features"].shape) != manifest["feature_shape"]:
        raise ValueError("feature trial count/shape mismatch")
    for key, actual in (("y", source.y), ("subjects", source.subjects),
                        ("trial_uid", np.asarray(source.trial_uid, dtype=str)),
                        ("sample_uid", source.sample_uid)):
        if not np.array_equal(arrays[key], actual):
            raise ValueError(f"frozen cache {key} ordering/identity mismatch")
    if manifest["identity"]["variant"] != variant:
        raise ValueError("wrong frozen feature variant")
    if source.source_manifest_sha256 != p["source_manifest_sha256"]:
        raise ValueError("broadband source manifest mismatch")
    if array_hash(source.x) != p["source_array_sha256"]:
        raise ValueError("broadband EEG array mismatch")
    if array_hash(np.asarray(source.trial_uid, dtype=str)) != p["trial_uid_sha256"]:
        raise ValueError("trial UID hash mismatch")
    counts = [int(np.sum(source.subjects == u)) for u in range(9)]
    classes = {str(u): np.bincount(source.y[source.subjects == u], minlength=2).tolist() for u in range(9)}
    if counts != p["per_subject_trials"] or classes != p["class_counts_by_subject"]:
        raise ValueError("subject/label counts mismatch")
    if source.class_mapping != p["class_mapping"]:
        raise ValueError("class mapping mismatch")
    features = arrays["features"]
    dimension = 200 if variant == "cbramod_global_mean" else source.x.shape[1] * 200
    if features.dtype != np.float32 or features.shape[1] != dimension or not np.isfinite(features).all():
        raise ValueError("noncanonical frozen features")
    evidence = manifest["evidence"]
    if evidence["state_sha256_before"] != evidence["state_sha256_after"]:
        raise ValueError("Stage 0 encoder was not frozen")


def resolved_config(dataset, student):
    cfg = config.load_model_config(student, dataset, "loso")
    required = dict(epochs=100, lr=0.001, batch_size=16 if student == "ifnet" else 32,
                    weight_decay=0.01 if student == "ifnet" else 0.0001,
                    optimizer="adamw", lr_schedule="epoch_cosine", schedule_update="epoch_end",
                    sample_rate=250, samples=1000, skip_preprocess=False)
    if any(cfg.get(k) != v for k, v in required.items()):
        raise ValueError(f"native recipe changed: {dataset}/{student}: {cfg}")
    if student == "ifnet":
        if not cfg["use_filter_bank"] or cfg["filter_bank_hz"] != [[4., 16.], [16., 40.]]:
            raise ValueError("IFNet requires the native two-band filterbank")
    elif any(cfg.get(k) != v for k, v in dict(l_freq=8., h_freq=32., filter_order=4,
                                              filter_phase="zero_phase").items()):
        raise ValueError("EEGNet/ADFCNN require native 8-32 Hz filtering")
    cfg.update(in_channels=22 if dataset == "BNCI2014001" else 3, dataset_name=dataset)
    return cfg


def load_npz(path):
    with np.load(path, allow_pickle=False) as archive:
        return {k: archive[k] for k in archive.files}


def cache_product(path, identity, build):
    """Never overwrite a cache whose manifest, bytes, or fit identity differ."""
    manifest_path = path.with_suffix(".json")
    if path.exists() or manifest_path.exists():
        if not path.exists() or not manifest_path.exists():
            raise RuntimeError(f"partial cache requires inspection: {path}")
        m = json.loads(manifest_path.read_text())
        if m["identity"] != identity or sha_file(path) != m["sha256"]:
            raise RuntimeError(f"cache identity/checksum mismatch: {path}")
        return m
    arrays = build()
    atomic_npz(path, **arrays)
    m = dict(identity=identity, sha256=sha_file(path))
    atomic_json(manifest_path, m)
    return m


def prepare(datasets):
    from data.loso_source import load_dataset_subjects
    from data.preproc import bandpass
    CACHE.mkdir(parents=True, exist_ok=True)
    provenance = {}
    for dataset in datasets:
        expected_source = Path("/data1/llx") / dataset / "wide_fre_band"
        if Path(config.load_loso_dataset_config(dataset)["source_directory"]).resolve() != expected_source.resolve():
            raise ValueError("only canonical broadband source is authorized")
        source = load_dataset_subjects(dataset, list(range(9)))
        expected_n = 1296 if dataset == "BNCI2014001" else 1400
        if source.x.shape != (expected_n, 22 if dataset == "BNCI2014001" else 3, 1000):
            raise ValueError("unexpected source shape")
        variants, manifests = {}, {}
        for variant in ("cbramod_global_mean", "cbramod_spatial_preserve"):
            folder = FROZEN / dataset / variant
            m = json.loads((folder / "manifest.json").read_text())
            if sha_file(folder / "features.npz") != m["features_file_sha256"]:
                raise ValueError(f"frozen cache checksum mismatch: {folder}")
            a = load_npz(folder / "features.npz")
            validate_alignment(source, a, m, variant)
            variants[variant] = a["features"]
            manifests[variant] = dict(path=str(folder), manifest_sha256=sha_file(folder / "manifest.json"),
                features_sha256=m["features_file_sha256"], identity_sha256=digest(m["identity"]))
        identity = dict(dataset=dataset, source_manifest_sha256=source.source_manifest_sha256,
            source_array_sha256=array_hash(source.x), trial_uid_sha256=array_hash(source.trial_uid),
            y_sha256=array_hash(source.y), subjects_sha256=array_hash(source.subjects), frozen=manifests)
        folder = CACHE / dataset
        folder.mkdir(parents=True, exist_ok=True)
        for name in STUDENTS:
            cfg = resolved_config(dataset, name)
            input_identity = dict(source=identity, config=cfg,
                preprocessing_implementation={str(p.relative_to(ROOT)): sha_file(p) for p in
                    (ROOT / "data/preproc.py", ROOT / "models/ifnet/ifnet.py", ROOT / "models/ifnet/adapter.py")})
            def build_inputs(name=name, cfg=cfg):
                if name == "ifnet":
                    x = get_adapter(name, **cfg).preprocess(source.x).numpy()
                else:
                    x = bandpass(source.x.astype(np.float64), 250, 8., 32.).astype(np.float32)
                return dict(x=x, y=source.y, subjects=source.subjects,
                            trial_uid=source.trial_uid, sample_uid=source.sample_uid)
            cache_product(folder / f"{name}_inputs.npz", input_identity, build_inputs)
        spatial = variants["cbramod_spatial_preserve"]
        for held_out in range(9):
            train = np.flatnonzero(source.subjects != held_out)
            fit_identity = dict(source=identity, held_out=held_out, train_indices_sha256=array_hash(train),
                scaler="StandardScaler", pca_components=min(64, len(train)-1, spatial.shape[1]),
                pca_solver="full", l2_normalize_projected_trials=True,
                implementation_sha256=sha_file(ROOT / "collab/identity_collab.py"))
            def build_pca():
                fit = TrainingOnlyFingerprintPCA().fit(spatial, source.subjects, train, held_out)
                return dict(projected=fit.transform(spatial), train_indices=train,
                    training_subjects=fit.training_subjects_, scaler_mean=fit.scaler_.mean_,
                    scaler_scale=fit.scaler_.scale_, pca_components=fit.pca_.components_,
                    pca_mean=fit.pca_.mean_, explained_variance=fit.pca_.explained_variance_ratio_)
            cache_product(folder / f"fold_{held_out}_pca.npz", fit_identity, build_pca)
        provenance[dataset] = identity
        atomic_json(folder / "verified_source.json", identity)
        print(f"VERIFIED {dataset}: N={expected_n}; exact EEG/labels/subjects/UIDs; both frozen variants; 9 train-only PCA fits", flush=True)
    return provenance


def state_hash(model):
    return digest({k: array_hash(v.detach().cpu().numpy()) for k, v in model.state_dict().items()})


def rng_state():
    return dict(cpu=torch.get_rng_state(), cuda=torch.cuda.get_rng_state())


def rng_hash():
    return {k: array_hash(v.cpu().numpy()) for k, v in rng_state().items()}


def restore_rng(states):
    torch.set_rng_state(states["cpu"])
    torch.cuda.set_rng_state(states["cuda"])


def forward(model, x, fp=None):
    return model(x, fp, return_features=True) if isinstance(model, FilmStudent) else model(x, return_features=True)


def epoch_zero(model, x, fp=None):
    """Training-mode logits and consumed RNG; restore BN, constraints, and RNG."""
    initial, states = copy.deepcopy(model.state_dict()), rng_state()
    model.train()
    with torch.no_grad():
        _, logits = forward(model, x, fp)
    result = dict(logits_sha256=array_hash(logits.cpu().numpy()), rng_after=rng_hash())
    model.load_state_dict(initial)
    restore_rng(states)
    return result


def diagnostic_indices(y, subjects):
    # Eight fixed trials per source subject/class: <=128, labels never from target.
    return np.concatenate([np.flatnonzero((subjects == u) & (y == c))[:8]
                           for u in np.unique(subjects) for c in (0, 1)])


def source_diagnostics(model, x, y, fm, onehot, fp, indices):
    initial, states = copy.deepcopy(model.state_dict()), rng_state()
    model.eval()
    with torch.no_grad():
        h, _ = forward(model, x[indices], None if fp is None else fp[indices])
        result = dict(cka_fm_val=float(conditional_linear_cka(h, fm[indices], y[indices])),
                      cka_subject_onehot_val=float(conditional_linear_cka(h, onehot[indices], y[indices])),
                      diagnostic_n=len(indices), diagnostic_scope="source_training_subset_descriptive")
    model.load_state_dict(initial)
    restore_rng(states)
    return result


def score(y, prediction):
    # Each draw/source fingerprint is evaluated individually; average scores.
    return dict(accuracy=float(np.mean([accuracy_score(y, p) for p in prediction]) * 100),
                balanced_accuracy=float(np.mean([balanced_accuracy_score(y, p) for p in prediction]) * 100))


@torch.no_grad()
def predict(model, x, batch_size, fp=None):
    # Native max-norm layers mutate weights even in eval. Every control/draw
    # starts from exactly the same trained state and leaves it unchanged.
    initial = copy.deepcopy(model.state_dict())
    model.eval()
    result = torch.cat([forward(model, x[i:i+batch_size], None if fp is None else
                     fp.expand(min(batch_size, len(x)-i), -1))[1].cpu()
                      for i in range(0, len(x), batch_size)]).numpy()
    model.load_state_dict(initial)
    return result


def fold_folder(base, dataset, name, held_out, seed, condition):
    return base / dataset / name / f"subject_{held_out}" / f"seed_{seed}" / condition


def completed(folder, identity):
    result = folder / "result.json"
    if not result.exists():
        if any((folder / p).exists() for p in ("predictions.npz", "completed_state.pt")):
            raise RuntimeError(f"partial completion requires inspection, will not silently retrain: {folder}")
        return None
    record = json.loads(result.read_text())
    if record["identity"] != identity:
        raise RuntimeError(f"completed identity mismatch; will not relabel/retrain: {folder}")
    for filename, expected in record["files_sha256"].items():
        path = folder / filename
        if not path.is_file() or sha_file(path) != expected:
            raise RuntimeError(f"missing/corrupt completion evidence; will not retrain: {path}")
    return record


def train_family(args, dataset, name, held_out, seed, hashes, resource):
    cfg = resolved_config(dataset, name)
    cfg["epochs"] = args.epochs
    folder = CACHE / dataset
    source_identity = json.loads((folder / "verified_source.json").read_text())
    inputs = load_npz(folder / f"{name}_inputs.npz")
    input_manifest = json.loads((folder / f"{name}_inputs.json").read_text())
    if (sha_file(folder / f"{name}_inputs.npz") != input_manifest["sha256"] or
            input_manifest["identity"]["source"] != source_identity):
        raise RuntimeError("input cache checksum mismatch")
    y_all, subjects = inputs["y"], inputs["subjects"]
    for key, array in (("y_sha256", y_all), ("subjects_sha256", subjects), ("trial_uid_sha256", inputs["trial_uid"])):
        if array_hash(array) != source_identity[key]:
            raise ValueError("model inputs lost their verified row identity")
    train, test = np.flatnonzero(subjects != held_out), np.flatnonzero(subjects == held_out)
    if len(np.unique(subjects[train])) != 8 or len(test) == 0:
        raise ValueError("not a strict nine-subject LOSO split")
    pca_path = folder / f"fold_{held_out}_pca.npz"
    pca_manifest = json.loads(pca_path.with_suffix(".json").read_text())
    if sha_file(pca_path) != pca_manifest["sha256"] or pca_manifest["identity"]["source"] != source_identity:
        raise ValueError("PCA cache identity mismatch")
    pca = load_npz(pca_path)
    if not np.array_equal(pca["train_indices"], train):
        raise ValueError("PCA training indices include target or omit source trials")
    projected = pca["projected"]
    frozen_path = FROZEN / dataset / "cbramod_global_mean" / "features.npz"
    if sha_file(frozen_path) != source_identity["frozen"]["cbramod_global_mean"]["features_sha256"]:
        raise ValueError("frozen cache changed after verification")
    fm = load_npz(frozen_path)["features"]
    fm = StandardScaler().fit(fm[train]).transform(fm[train]).astype(np.float32)
    random_vectors = np.random.default_rng(666).normal(size=(len(y_all), 200)).astype(np.float32)
    random_vectors = StandardScaler().fit_transform(random_vectors[train]).astype(np.float32)
    source_keys = np.unique(subjects[train])
    onehot = (subjects[train, None] == source_keys[None, :]).astype(np.float32)
    device = torch.device("cuda:0")
    x = torch.as_tensor(inputs["x"][train], device=device)
    xt = torch.as_tensor(inputs["x"][test], device=device)
    y = torch.as_tensor(y_all[train], device=device)
    z_fm, z_subject, z_random = [torch.as_tensor(a, device=device) for a in (fm, onehot, random_vectors)]
    diag_idx = torch.as_tensor(diagnostic_indices(y_all[train], subjects[train]), device=device)
    fixed_fp, _ = training_fingerprints(projected[train], subjects[train],
        np.random.default_rng(666), dropout=0., jitter=0.)
    diag_fp = torch.as_tensor(fixed_fp, device=device)
    source_fp = [l2_normalize(projected[subjects == u].mean(0)).astype(np.float32) for u in source_keys]
    base = ARTIFACTS if args.epochs == 100 else ARTIFACTS / "smoke_2epoch"
    anchor = None
    for condition in TRAINED:
        run_identity = dict(experiment=EXPERIMENT, dataset=dataset, student=name, held_out=held_out,
            seed=seed, trained_condition=condition, resolved_config=cfg, protocol=PROTOCOL,
            implementation_sha256=hashes, source=source_identity,
            input_sha256=input_manifest["sha256"], pca_sha256=pca_manifest["sha256"],
            train_indices_sha256=array_hash(train), test_indices_sha256=array_hash(test),
            smoke=args.epochs != 100)
        out = require_external_output(fold_folder(base, dataset, name, held_out, seed, condition))
        existing = completed(out, run_identity)
        if existing is not None:
            if condition == "ce_matched":
                anchor = existing["randomness"]
            elif existing["randomness"] != anchor:
                raise RuntimeError("retained matched randomness mismatch")
            print(f"REUSE {dataset}/{name}/{held_out}/{seed}/{condition}", flush=True)
            continue
        start = time.monotonic()
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed(seed)
        native = get_adapter(name, device=device, **cfg).build(2)
        initial_hash = state_hash(native)
        model = FilmStudent(native, name, projected.shape[1], seed=seed+100000).to(device) if condition == "path1_film_fm" else native
        zero = epoch_zero(model, x[:cfg["batch_size"]], diag_fp[:cfg["batch_size"]] if isinstance(model, FilmStudent) else None)
        randomness = dict(student_initial_sha256=initial_hash, epoch_zero=zero, shuffle=[], dropout_rng=[])
        if anchor is not None and (initial_hash != anchor["student_initial_sha256"] or zero != anchor["epoch_zero"]):
            raise RuntimeError("epoch-0 student weights/logits/dropout are not bit-for-bit matched")
        optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
        shuffle = torch.Generator(device="cpu").manual_seed(seed)
        fp_rng = np.random.default_rng(seed + 200000)
        history, diagnostics = [], []
        reference = {"path2_cka_fm": z_fm, "path2_ctrl_onehot": z_subject,
                     "path2_ctrl_random": z_random}.get(condition)
        for epoch in range(1, args.epochs+1):
            model.train()
            order = torch.randperm(len(train), generator=shuffle)
            randomness["shuffle"].append(array_hash(order.numpy()))
            randomness["dropout_rng"].append(dict(before=rng_hash()))
            fp = None
            if isinstance(model, FilmStudent):
                fingerprints, _ = training_fingerprints(projected[train], subjects[train], fp_rng)
                fp = torch.as_tensor(fingerprints, device=device)
            order = order.to(device)
            totals = torch.zeros(3, device=device)
            weight = cka_weight(epoch)
            gradient_info = {}
            for offset in range(0, len(train), cfg["batch_size"]):
                idx = order[offset:offset+cfg["batch_size"]]
                optimizer.zero_grad(set_to_none=True)
                h, logits = forward(model, x[idx], None if fp is None else fp[idx])
                ce = torch.nn.functional.cross_entropy(logits, y[idx])
                aux = conditional_linear_cka(h, reference[idx], y[idx]) if reference is not None else ce.new_zeros(())
                if offset == 0 and reference is not None and epoch in PROTOCOL["diagnostics_epochs"]:
                    gradient_info = gradient_diagnostics(ce, aux, model.parameters(), weight)
                loss = ce + weight * aux
                loss.backward()
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
                optimizer.step()
                totals += torch.stack((ce.detach(), aux.detach(), norm.detach())) * len(idx)
            schedule.step()
            randomness["dropout_rng"][-1]["after"] = rng_hash()
            if anchor is not None:
                if randomness["shuffle"][-1] != anchor["shuffle"][epoch-1] or randomness["dropout_rng"][-1] != anchor["dropout_rng"][epoch-1]:
                    raise RuntimeError(f"student RNG/batch order diverged from CE at epoch {epoch}")
            values = (totals / len(train)).cpu().tolist()
            history.append(dict(epoch=epoch, ce=values[0], cka=values[1], preclip_grad_norm=values[2], effective_lambda=weight))
            if epoch in PROTOCOL["diagnostics_epochs"]:
                diagnostic = source_diagnostics(model, x, y, z_fm, z_subject,
                                                diag_fp if isinstance(model, FilmStudent) else None, diag_idx)
                diagnostics.append(dict(epoch=epoch, **diagnostic, **gradient_info))
            if epoch == 1 or epoch % 25 == 0 or epoch == args.epochs:
                print(f"TRAIN {dataset}/{name}/s{held_out}/seed{seed}/{condition} epoch={epoch}/{args.epochs} CE={values[0]:.4f} CKA={values[1]:.4f}", flush=True)
        if condition == "ce_matched":
            anchor = randomness
        predictions, metrics = {}, {}
        evaluations = FILM_EVALUATED if isinstance(model, FilmStudent) else (condition,)
        for evaluated in evaluations:
            fingerprints = [None]
            if evaluated == "path1_film_transductive":
                fingerprints = [l2_normalize(projected[test].mean(0)).astype(np.float32)]
            elif evaluated == "path1_film_k16":
                draws = np.stack([np.random.default_rng(draw_seed).choice(test, 16, replace=False)
                                  for draw_seed in PROTOCOL["k16_draw_seeds"]])
                predictions["k16_trial_uids"] = inputs["trial_uid"][draws]
                fingerprints = [l2_normalize(projected[draw].mean(0)).astype(np.float32) for draw in draws]
            elif evaluated == "path1_ctrl_wrong_subj":
                predictions["wrong_source_subjects"] = source_keys
                fingerprints = source_fp
            elif evaluated == "path1_ctrl_zero_fp":
                fingerprints = [np.zeros(projected.shape[1], dtype=np.float32)]
            logits = np.stack([predict(model, xt, cfg["batch_size"], None if e is None else
                                       torch.as_tensor(e[None], device=device)) for e in fingerprints])
            prediction = logits.argmax(-1)
            predictions["prediction_"+evaluated], predictions["logits_"+evaluated] = prediction, logits
            metrics[evaluated] = score(y_all[test], prediction)
        predictions.update(y=y_all[test], trial_uid=inputs["trial_uid"][test], subjects=subjects[test], sample_uid=inputs["sample_uid"][test])
        out.mkdir(parents=True, exist_ok=True)
        atomic_npz(out / "predictions.npz", **predictions)
        temporary = out / f"completed_state.{os.getpid()}.tmp.pt"
        torch.save(dict(identity_sha256=digest(run_identity), terminal_rng=rng_state(),
                        numpy_rng=np.random.get_state(), python_rng=random.getstate()), temporary)
        temporary.replace(out / "completed_state.pt")
        record = dict(identity=run_identity, metrics=metrics, randomness=randomness,
            diagnostics=diagnostics, history=history, resource=resource,
            wall_seconds=time.monotonic()-start,
            base_student_parameters=sum(p.numel() for p in native.parameters()),
            film_parameters=sum(p.numel() for p in model.film.parameters()) if isinstance(model, FilmStudent) else 0,
            files_sha256={f: sha_file(out / f) for f in ("predictions.npz", "completed_state.pt")},
            software=dict(python=sys.version, torch=torch.__version__, numpy=np.__version__),
            evaluation_epoch=args.epochs, teacher_forward_calls=0)
        atomic_json(out / "result.json", record)
        print(f"DONE {dataset}/{name}/s{held_out}/seed{seed}/{condition} seconds={record['wall_seconds']:.1f} metrics={metrics}", flush=True)
        del optimizer, schedule, model, native
    del x, xt
    torch.cuda.empty_cache()


def paired_summary(values):
    values = np.asarray(values, dtype=np.float64)
    mean = float(values.mean())
    radius = float(student_t.ppf(.975, len(values)-1) * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, mean-radius, mean+radius


def export_reports(base=ARTIFACTS, report=REPORT, *, print_table=True):
    records, fold_scores = [], {}
    plan_path = base / "executed_plan.json"
    plan = json.loads(plan_path.read_text()) if plan_path.exists() else None
    for dataset in DATASETS:
        for name in STUDENTS:
            for subject in range(9):
                for seed in SEEDS:
                    for trained in TRAINED:
                        folder = fold_folder(base, dataset, name, subject, seed, trained)
                        path = folder / "result.json"
                        if not path.exists():
                            continue
                        r = json.loads(path.read_text())
                        i = r["identity"]
                        if (i["dataset"], i["student"], i["held_out"], i["seed"], i["trained_condition"]) != (dataset, name, subject, seed, trained):
                            raise RuntimeError("fold record path/identity mismatch")
                        if plan is None or i["implementation_sha256"] != plan["implementation_sha256"] or r["evaluation_epoch"] != plan["epochs"] or i["protocol"] != plan["protocol"]:
                            raise RuntimeError("fold result differs from frozen executed plan")
                        expected_evaluations = set(FILM_EVALUATED if trained == "path1_film_fm" else (trained,))
                        if set(r["metrics"]) != expected_evaluations:
                            raise RuntimeError("missing or extra evaluation condition")
                        for f, expected in r["files_sha256"].items():
                            if not (folder/f).exists() or sha_file(folder/f) != expected:
                                raise RuntimeError(f"completed result evidence missing/corrupt: {folder/f}")
                        a = load_npz(folder / "predictions.npz")
                        if not np.all(a["subjects"] == subject) or len(np.unique(a["trial_uid"])) != len(a["y"]):
                            raise RuntimeError("invalid held-out predictions")
                        for evaluated, m in r["metrics"].items():
                            verified = score(a["y"], a["prediction_"+evaluated])
                            if verified != m:
                                raise RuntimeError("retained metrics disagree with predictions")
                            key = (dataset, name, subject, seed, evaluated)
                            if key in fold_scores:
                                raise RuntimeError("duplicate fold result")
                            fold_scores[key] = m
                        records.append(dict(path=str(path), result_sha256=sha_file(path),
                            identity_sha256=digest(i), wall_seconds=r["wall_seconds"],
                            film_parameters=r["film_parameters"], base_student_parameters=r["base_student_parameters"]))
    rows, subject_rows = [], []
    for dataset in DATASETS:
        for name in STUDENTS:
            for condition in EVALUATED:
                keys = [(dataset, name, u, s, condition) for u in range(9) for s in SEEDS]
                row = dict(dataset=dataset, student=DISPLAY[name], condition=condition,
                           completed_seed_folds=sum(k in fold_scores for k in keys), expected_seed_folds=27)
                complete = all(k in fold_scores for k in keys) and all((dataset,name,u,s,"ce_matched") in fold_scores for u in range(9) for s in SEEDS)
                if complete:
                    for metric in ("accuracy", "balanced_accuracy"):
                        val = np.array([np.mean([fold_scores[dataset,name,u,s,condition][metric] for s in SEEDS]) for u in range(9)])
                        ce = np.array([np.mean([fold_scores[dataset,name,u,s,"ce_matched"][metric] for s in SEEDS]) for u in range(9)])
                        row[metric], row[metric+"_ci95_low"], row[metric+"_ci95_high"] = paired_summary(val)
                        row[metric+"_delta_vs_ce"], row[metric+"_delta_ci95_low"], row[metric+"_delta_ci95_high"] = paired_summary(val-ce)
                        row[metric+"_pos_subjects"] = int(np.sum(val-ce > 1e-9))
                        row[metric+"_zero_subjects"] = int(np.sum(np.abs(val-ce) <= 1e-9))
                        row[metric+"_neg_subjects"] = int(np.sum(val-ce < -1e-9))
                        for u in range(9):
                            if metric == "accuracy":
                                subject_rows.append(dict(dataset=dataset, student=DISPLAY[name], condition=condition,
                                    subject=u, seeds="666,667,668", accuracy=val[u], accuracy_delta_vs_ce=val[u]-ce[u]))
                            else:
                                subject_rows[-9+u].update(balanced_accuracy=val[u], balanced_accuracy_delta_vs_ce=val[u]-ce[u])
                rows.append(row)
    contrasts = []
    for dataset in DATASETS:
        for name in STUDENTS:
            for label, a, b in (("transductive_minus_wrong_subj", FILM_EVALUATED[0], FILM_EVALUATED[2]),
                                ("transductive_minus_zero_fp", FILM_EVALUATED[0], FILM_EVALUATED[3]),
                                ("k16_minus_wrong_subj", FILM_EVALUATED[1], FILM_EVALUATED[2])):
                if not all((dataset,name,u,s,c) in fold_scores for u in range(9) for s in SEEDS for c in (a,b)):
                    continue
                row = dict(dataset=dataset, student=DISPLAY[name], contrast=label)
                for metric in ("accuracy", "balanced_accuracy"):
                    delta = np.array([np.mean([fold_scores[dataset,name,u,s,a][metric]-fold_scores[dataset,name,u,s,b][metric] for s in SEEDS]) for u in range(9)])
                    row[metric+"_delta"], row[metric+"_ci95_low"], row[metric+"_ci95_high"] = paired_summary(delta)
                    row[metric+"_pos_subjects"] = int(np.sum(delta > 1e-9))
                    row[metric+"_zero_subjects"] = int(np.sum(np.abs(delta) <= 1e-9))
                    row[metric+"_neg_subjects"] = int(np.sum(delta < -1e-9))
                    for u in range(9):
                        matched = next((r for r in subject_rows if r["dataset"]==dataset and r["student"]==DISPLAY[name] and r["subject"]==u and r["condition"]==a), None)
                        if matched is not None:
                            matched[metric+"_"+label] = delta[u]
                contrasts.append(row)
                # Expose the prespecified causal contrasts directly in both
                # the CSV summary and JSON condition table as well.
                matched_summary = next(r for r in rows if r["dataset"] == dataset and r["student"] == DISPLAY[name] and r["condition"] == a)
                for key, value in row.items():
                    if key not in ("dataset", "student", "contrast"):
                        matched_summary[label+"_"+key] = value
    def csv_report(path, values):
        path = require_report_output(path)
        fields = list(dict.fromkeys(k for row in values for k in row)) or ["dataset", "student", "condition"]
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for row in values:
            writer.writerow({k: f"{v:.6f}" if isinstance(v, (float, np.floating)) else v for k,v in row.items()})
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + f".{os.getpid()}.tmp")
        temporary.write_text(stream.getvalue())
        temporary.replace(path)
    csv_report(report / "summary.csv", rows)
    csv_report(report / "per_subject.csv", subject_rows)
    summary = dict(experiment=EXPERIMENT, completed_training_folds=len(records), expected_training_folds=810,
        complete=len(records)==810, evaluated_conditions=list(EVALUATED), trained_conditions=list(TRAINED),
        protocol=PROTOCOL, aggregation="equal subject mean within seed, then equal mean seeds 666,667,668; subject-paired effects after seed averaging",
        uncertainty="two-sided Student-t 95% intervals across 9 seed-averaged subjects; descriptive, unadjusted for multiplicity",
        metric_scale="percent_0_to_100; differences_in_percentage_points", condition_summary=rows,
        causal_contrasts=contrasts, result_sources=records,
        limitations=["No test-based tuning or selection", "Biased small-batch CKA has a positive finite-sample null floor",
            "FiLM zero input retains learned MLP biases; it is not removal of the trained adapter",
            "Stage 0 official encoder never instantiated or forwarded", "Stage 0 pretrained-data overlap cannot be verified"])
    atomic_json(require_report_output(report / "summary.json"), summary)
    if print_table:
        print(f"COMPLETION {len(records)}/810 trained folds; {len(fold_scores)}/1296 evaluated seed-folds")
        print("dataset       student condition                      Acc(%)  BAcc(%)  deltaCE[95%CI]          +/0/-")
        for r in rows:
            value = (f"{r['accuracy']:7.2f} {r['balanced_accuracy']:8.2f} "
                f"{r['accuracy_delta_vs_ce']:+6.2f}[{r['accuracy_delta_ci95_low']:+.2f},{r['accuracy_delta_ci95_high']:+.2f}] "
                f"{r['accuracy_pos_subjects']}/{r['accuracy_zero_subjects']}/{r['accuracy_neg_subjects']}") if "accuracy" in r else f"pending {r['completed_seed_folds']}/27"
            print(f"{r['dataset']:13s} {r['student']:7s} {r['condition']:30s} {value}")
        for r in contrasts:
            print(f"CAUSAL {r['dataset']} {r['student']} {r['contrast']}: {r['accuracy_delta']:+.2f} [{r['accuracy_ci95_low']:+.2f},{r['accuracy_ci95_high']:+.2f}] pp")
    return summary


def gpu_snapshot():
    rows = subprocess.check_output(["nvidia-smi", "--query-gpu=index,uuid,utilization.gpu,memory.free", "--format=csv,noheader,nounits"], text=True)
    return {int(p[0]): dict(uuid=p[1].strip(), utilization=int(p[2]), free_mib=int(p[3]))
            for p in (row.split(",") for row in rows.strip().splitlines())}


def worker(args):
    if args.gpu not in ALLOWED_GPUS or os.environ.get("CUDA_VISIBLE_DEVICES") != str(args.gpu):
        raise ValueError("worker must expose exactly one authorized physical GPU")
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise ValueError("workers must run at nice >=10")
    snapshot = gpu_snapshot()[args.gpu]
    if snapshot["free_mib"] < 8192:
        raise RuntimeError("8 GiB GPU guard")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("exactly one visible CUDA device required")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    hashes = implementation()
    jobs = json.loads(Path(args.jobs).read_text())
    resource = dict(physical_gpu=args.gpu, snapshot=snapshot, nice=os.getpriority(os.PRIO_PROCESS,0),
                    pid=os.getpid(), cpu_threads=1, num_workers=0, cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"])
    for dataset, name, held_out, seed in jobs:
        if implementation() != hashes:
            raise RuntimeError("implementation changed during the sweep; refusing mixed identities")
        train_family(args, dataset, name, held_out, seed, hashes, resource)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("prepare", "smoke", "run", "report", "worker"), default="run")
    parser.add_argument("--datasets", nargs="+", choices=DATASETS, default=list(DATASETS))
    parser.add_argument("--students", nargs="+", choices=STUDENTS, default=list(STUDENTS))
    parser.add_argument("--seeds", nargs="+", type=int, choices=SEEDS, default=list(SEEDS))
    parser.add_argument("--subjects", nargs="+", type=int, choices=range(9), default=list(range(9)))
    parser.add_argument("--gpus", nargs="+", type=int, default=list(ALLOWED_GPUS))
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--gpu", type=int)
    parser.add_argument("--epochs", type=int, choices=(2,100), default=100)
    parser.add_argument("--jobs")
    args = parser.parse_args()
    cpu_budget()
    if args.phase == "worker":
        worker(args)
        return
    if args.phase == "report":
        export_reports()
        return
    if len(set(args.gpus)) != len(args.gpus) or not set(args.gpus).issubset(ALLOWED_GPUS) or not 1 <= args.workers <= 3:
        raise ValueError("only GPUs 0,4,8 and at most three workers are authorized")
    if args.phase == "run" and args.epochs != 100:
        raise ValueError("full sweep requires 100 epochs; use --phase smoke")
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    with (ARTIFACTS / "coordinator.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(args.datasets)
        if args.phase == "prepare":
            return
        smoke = args.phase == "smoke"
        epochs = 2 if smoke else 100
        base = ARTIFACTS / "smoke_2epoch" if smoke else ARTIFACTS
        # Complete all five conditions on one fold before the full sweep.
        jobs = [[d,n,u,s] for d in args.datasets for n in args.students for u in args.subjects for s in args.seeds]
        if smoke:
            jobs = jobs[:1]
        gpu_ids = args.gpus[:min(args.workers, len(jobs), len(args.gpus))]
        children, logs = [], []
        atomic_json(base / "executed_plan.json", dict(protocol=PROTOCOL, jobs=jobs, epochs=epochs,
            implementation_sha256=implementation(), allowed_gpus=list(ALLOWED_GPUS), workers=len(gpu_ids),
            expected_trained_folds=len(jobs)*5, expected_evaluated_seed_folds=len(jobs)*8,
            diagnostic_selection="none", test_evaluation="fixed_final_epoch_only"))
        try:
            for index, gpu in enumerate(gpu_ids):
                while True:
                    snapshot = gpu_snapshot()[gpu]
                    if snapshot["free_mib"] >= 8192 and snapshot["utilization"] < 100:
                        break
                    print(f"WAIT GPU {gpu}: {snapshot}", flush=True)
                    time.sleep(30)
                jobs_path = base / f"gpu_{gpu}_jobs.json"
                atomic_json(jobs_path, jobs[index::len(gpu_ids)])
                log = (base / f"gpu_{gpu}.log").open("a", buffering=1)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
                cmd = ["nice", "-n", "10", sys.executable, "-B", "-m", "experiments.loso.run_identity_collab_stage1",
                       "--phase", "worker", "--gpu", str(gpu), "--epochs", str(epochs), "--jobs", str(jobs_path)]
                p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
                children.append(p)
                logs.append(log)
                atomic_json(base / f"gpu_{gpu}_dispatch.json", dict(pid=p.pid, physical_gpu=gpu, snapshot=snapshot, command=cmd))
                print(f"DISPATCH gpu={gpu} pid={p.pid} families={len(jobs[index::len(gpu_ids)])} log={log.name}", flush=True)
            last_report = 0
            while any(p.poll() is None for p in children):
                failed = [p for p in children if p.poll() not in (None,0)]
                if failed:
                    raise RuntimeError(f"worker failed {[p.pid for p in failed]}; inspect GPU logs")
                if time.monotonic()-last_report > 60:
                    summary = export_reports(base, REPORT / "smoke_2epoch" if smoke else REPORT, print_table=False)
                    print(f"PROGRESS trained={summary['completed_training_folds']}/{len(jobs)*5} active={sum(p.poll() is None for p in children)}", flush=True)
                    last_report = time.monotonic()
                time.sleep(10)
            if any(p.returncode != 0 for p in children):
                raise RuntimeError("worker failed; inspect GPU logs")
            export_reports(base, REPORT / "smoke_2epoch" if smoke else REPORT)
        finally:
            # Only this coordinator's own children; never touch unrelated jobs.
            for p in children:
                if p.poll() is None:
                    p.terminate()
            for log in logs:
                log.close()


if __name__ == "__main__":
    main()
