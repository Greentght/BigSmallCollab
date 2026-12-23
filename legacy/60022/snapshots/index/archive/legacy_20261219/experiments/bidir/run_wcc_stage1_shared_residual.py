"""Train one calibration-only WCC Stage 1 dataset/subject/seed group."""
from __future__ import annotations

import os
for _key in (
    "OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS",
    "BLIS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "NUMBA_NUM_THREADS",
    "LOKY_MAX_CPU_COUNT", "BIGSMALLCOLLAB_CPU_THREADS",
):
    os.environ[_key] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"

import argparse
import hashlib
import json
import os.path
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score

from collab.all45_nocam_vs_kd import ensemble_scores
from collab.direct_fc_kd import effective_kd_weight
from collab.unified_pack4_probe import UnifiedPack4TeacherProbe
from collab.wcc_class_weighted_kd import ClassWeightedWindowClassCAMKDLoss
from collab.wcc_per_window_head import PerWindowPack4TeacherProbe, PerWindowStudentHead, fold_per_window_student
from collab.wcc_shared_residual import (
    DisjointSharedStudentHead, PooledSharedStudentHead,
    SharedResidualPack4TeacherProbe, SharedResidualStudentHead,
    fold_shared_residual_student,
)
from experiments.bidir import fixed_fewshot as fixed
from experiments.bidir import p300_ssvep_wcc_perwin_protocol as p300
from experiments.bidir import run_p300_ssvep_wcc_perwin as p300_runner
from experiments.bidir import wcc_stage1_shared_residual_protocol as protocol
from experiments.storage import require_external_output


LAMBDA_BY_PROBE = {"probe_sr_r0": 0.0, "probe_sr_r1e2": 1e-2, "probe_sr_r1e1": 1e-1}
ARM_NAMES = (
    "shared_w_orig_ref", "shared_w_disjoint_5x", "shared_w_disjoint_20x",
    "perwin_pack_1x", "perwin_pack_5x", "perwin_pack_10x", "perwin_pack_20x",
    "shared_res_r0_1x", "shared_res_r0_5x", "shared_res_r0_10x", "shared_res_r0_20x",
    "shared_res_r1e2_1x", "shared_res_r1e2_5x", "shared_res_r1e2_10x", "shared_res_r1e2_20x",
    "shared_res_r1e1_1x", "shared_res_r1e1_5x", "shared_res_r1e1_10x", "shared_res_r1e1_20x",
    "sr_student_only_r1e2_5x", "sr_teacher_only_r1e2_5x",
)
MULTIPLIER = {"1x": 1.0, "5x": 5.0, "10x": 10.0, "20x": 20.0}


def _json_hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".{os.getpid()}.tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")
    tmp.replace(path)


def _seeded(seed, device):
    devices = [device.index] if device.type == "cuda" else []
    return torch.random.fork_rng(devices=devices)


class ModelRNG:
    """Preserve one model's dropout stream independently of heads and peers."""
    def __init__(self, seed, device):
        self.device = device
        self.cpu = torch.Generator(device="cpu").manual_seed(int(seed)).get_state()
        self.cuda = torch.Generator(device=device).manual_seed(int(seed)).get_state() if device.type == "cuda" else None

    def use(self):
        from contextlib import contextmanager

        @contextmanager
        def context():
            devices = [self.device.index] if self.cuda is not None else []
            with torch.random.fork_rng(devices=devices):
                torch.set_rng_state(self.cpu)
                if self.cuda is not None:
                    torch.cuda.set_rng_state(self.cuda, self.device)
                try:
                    yield
                finally:
                    self.cpu = torch.get_rng_state()
                    if self.cuda is not None:
                        self.cuda = torch.cuda.get_rng_state(self.device)
        return context()


def _model_seed_offset(name):
    if name in protocol.RECIPE["student_model_seed_offsets"]:
        return int(protocol.RECIPE["student_model_seed_offsets"][name])
    return 0


def _build(name, spec, raw_channels, classes, device, p300_cfg, fixed_cfg):
    dataset = spec["dataset"]
    if dataset in ("BNCI2014001", "BNCI2014004"):
        adapter, model, rng, identity = fixed.build_model(
            name, dataset, raw_channels, classes, spec["seed"], device, fixed_cfg
        )
        return model, lambda m, x: adapter.forward(m, x)[1], adapter, rng, identity
    model, forward = p300_runner.build(name, dataset, spec["seed"], device, p300_cfg)
    dropout_seed = spec["seed"] + _model_seed_offset(name) + int(p300_cfg["model_dropout_seed_offset"])
    rng = ModelRNG(dropout_seed, device)
    return model, forward, None, rng, {"initial_model_sha256": _state_hash(model)}


def _state_hash(model):
    h = hashlib.sha256()
    for name, value in sorted(model.state_dict().items()):
        data = value.detach().cpu().contiguous()
        h.update(name.encode())
        h.update(str(data.dtype).encode())
        h.update(str(tuple(data.shape)).encode())
        h.update(data.numpy().tobytes())
    return h.hexdigest()


def _prepare_mi_inputs(name, dataset, raw_train, raw_val, adapter):
    if name == "mirepnet":
        from data.preproc import bandpass
        from experiments.distill.run_fewshot_structure_kd import _apply_ea, _fit_ea
        train_830 = bandpass(np.asarray(raw_train, dtype=np.float64), 250, 8, 30).astype(np.float32)
        val_830 = bandpass(np.asarray(raw_val, dtype=np.float64), 250, 8, 30).astype(np.float32)
        ea = _fit_ea(train_830)
        train_ea, val_ea = _apply_ea(train_830, ea), _apply_ea(val_830, ea)
        channels = adapter._src_channels[dataset]
        train_pad = adapter._pad(train_ea, adapter._template, channels).astype(np.float32)
        val_pad = adapter._pad(val_ea, adapter._template, channels).astype(np.float32)
        return adapter.preprocess(train_pad), adapter.preprocess(val_pad), {
            "policy": "broadband_250Hz_8_30Hz_order4_filtfilt_inner_train_EA_pad45",
            "ea_fit_uids_scope": "inner_train_only",
            "ea_sha256": hashlib.sha256(np.ascontiguousarray(ea).tobytes()).hexdigest(),
        }
    if name == "cbramod":
        from experiments.bidir.wcc_final_preprocessing import retained_filtfilt
        cfg = adapter.cfg
        def transform(raw):
            x = np.asarray(raw, dtype=np.float32)[..., :1000]
            x = adapter._resample_to_target(x, 200)
            x = retained_filtfilt(retained_filtfilt(x, "bandpass"), "notch").astype(np.float32)
            if adapter._as_bool(cfg.get("apply_EA", False)):
                raise ValueError("The frozen WCC-Final CBraMod CE input does not use EA")
            x = adapter._normalize(x)
            x = (x / float(cfg["scale"])).astype(np.float32)
            return torch.as_tensor(x.reshape(len(x), x.shape[1], 4, 200))
        return transform(raw_train), transform(raw_val), {
            "policy": "retained_wcc_final_cbramod_filtfilt_inner_train_and_validation",
            "fit_scope": "trial_local_no_fitted_statistics",
        }
    return adapter.preprocess(raw_train), adapter.preprocess(raw_val), {
        "policy": "configured_native_adapter", "config": adapter.cfg,
    }


def _prepare_inputs(name, spec, inner, adapter, p300_cfg):
    if spec["dataset"] in ("BNCI2014001", "BNCI2014004"):
        return _prepare_mi_inputs(name, spec["dataset"], inner["x_train_raw"], inner["x_val_raw"], adapter)
    x_train = p300.preprocess(inner["x_train_raw"], name, spec["dataset"], p300_cfg)
    x_val = p300.preprocess(inner["x_val_raw"], name, spec["dataset"], p300_cfg)
    return x_train, x_val, {
        "policy": "p300_ssvep_wcc_perwin_27cell_v1_trial_local_preprocess",
        "p300_token_slicing": "4tok_zeropad",
        "class_weights_fit_scope": "inner_train_only",
    }


def _optimizer(model, recipe):
    cls = {"adam": torch.optim.Adam, "adamw": torch.optim.AdamW}[recipe["optimizer"]]
    opt = cls(model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"],
              eps=protocol.RECIPE["optimizer_eps"], betas=tuple(protocol.RECIPE["optimizer_betas"]))
    for group in opt.param_groups:
        group["base_lr"] = float(group["lr"])
    return opt


def _apply_native_recipe_overrides(cfg, dataset, frozen):
    for name, recipe in frozen["native_recipes"][dataset].items():
        method = "teacher_ce" if name in protocol.TEACHERS_BY_DATASET[dataset] else "student_ce"
        cfg["methods"][method]["models"][name] = {
            "optimizer": recipe["optimizer"], "lr": recipe["lr"],
            "weight_decay": recipe["weight_decay"], "batch_size": recipe["batch_size"],
        }
    return cfg


def _cosine(opt, epoch, epochs):
    factor = 0.5 * (1.0 + float(np.cos(np.pi * epoch / epochs)))
    for group in opt.param_groups:
        group["lr"] = float(group["base_lr"]) * factor


def _metric_bundle(y, logits, dataset):
    y = np.asarray(y, dtype=np.int64)
    logits = np.asarray(logits, dtype=np.float64)
    pred = logits.argmax(1)
    result = {
        "accuracy_percent": float(100.0 * accuracy_score(y, pred)),
        "balanced_accuracy_percent": float(100.0 * balanced_accuracy_score(y, pred)),
        "primary_metric": "balanced_accuracy_percent" if dataset in ("BNCI2014008", "Nakanishi2015") else "accuracy_percent",
        "auroc_percent": None,
    }
    if dataset == "BNCI2014008" and logits.shape[1] == 2:
        result["auroc_percent"] = float(100.0 * roc_auc_score(y == 0, logits[:, 0] - logits[:, 1]))
    return result


def _teacher_tokens(name, x):
    if name == "mirepnet":
        return 61
    if name == "neurogpt":
        samples = int(x.shape[-1]) if x.ndim == 3 else 1000
        chunks = 2 if samples == 1000 else 1
        return chunks * ((samples // chunks - 25 + 1 - 75) // 15 + 1)
    return 4


def _make_teacher_probes(model, name, channels, classes, seed, x_shape):
    tokens = _teacher_tokens(name, torch.empty(x_shape))
    opts = {
        "target_steps": 4,
        "seq_tokens": tokens,
    }
    return {
        "probe_shared": (UnifiedPack4TeacherProbe(model, name, classes, channels,
                           seed + 920003, target_steps=4, seq_tokens=tokens), 0.0),
        "probe_perwin": (PerWindowPack4TeacherProbe(model, name, classes, channels,
                           seed + 920003, target_steps=4, seq_tokens=tokens), 0.0),
        "probe_sr_r0": (SharedResidualPack4TeacherProbe(model, name, classes, channels,
                           seed + 920003, **opts), 0.0),
        "probe_sr_r1e2": (SharedResidualPack4TeacherProbe(model, name, classes, channels,
                           seed + 920003, **opts), 1e-2),
        "probe_sr_r1e1": (SharedResidualPack4TeacherProbe(model, name, classes, channels,
                           seed + 920003, **opts), 1e-1),
    }


def _write_result(directory, result, y, uids, logits):
    directory = require_external_output(directory)
    directory.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(directory / "predictions.npz", y=np.asarray(y, dtype=np.int64),
                        uids=np.asarray(uids, dtype=str), logits=np.asarray(logits, dtype=np.float32),
                        prediction=np.asarray(logits).argmax(1))
    _write(directory / "evaluation.json", result)
    _write(directory / "completion.json", {
        "evaluation_sha256": _file_hash(directory / "evaluation.json"),
        "predictions_sha256": _file_hash(directory / "predictions.npz"),
        "frozen_sha256": result["frozen_sha256"], "result_identity_sha256": _json_hash(result["identity"]),
    })


def _read_complete(directory, frozen_hash, identity):
    directory = Path(directory)
    if not (directory / "completion.json").is_file():
        return None
    done = protocol.read_json(directory / "completion.json")
    accepted_hashes = {frozen_hash, protocol.REV1_STRICT_TIE_SHA256}
    if done.get("frozen_sha256") not in accepted_hashes:
        raise ValueError(f"Completed record belongs to another frozen run: {directory}")
    if (_file_hash(directory / "evaluation.json") != done["evaluation_sha256"]
            or _file_hash(directory / "predictions.npz") != done["predictions_sha256"]
            or done.get("result_identity_sha256") != _json_hash(identity)):
        raise ValueError(f"Completed record hash failure: {directory}")
    value = protocol.read_json(directory / "evaluation.json")
    if (value.get("identity") != identity
            or value.get("frozen_sha256") != done.get("frozen_sha256")):
        raise ValueError(f"Completed record identity failure: {directory}")
    return value


def _teacher_target_cache(folder, teacher, frozen_hash):
    return folder / "teacher_targets" / teacher


def _teacher_probe_norm_stats(probe):
    if hasattr(probe, "residual_norm_stats"):
        return probe.residual_norm_stats()
    if hasattr(probe, "readouts"):
        weight_sq = sum(layer.weight.detach().square().sum() for layer in probe.readouts)
        shared_norm = float(weight_sq.sqrt().cpu())
    elif hasattr(probe, "readout"):
        shared_norm = float(probe.readout.weight.detach().norm().cpu())
    else:
        raise TypeError(f"Cannot record teacher probe norms for {type(probe).__name__}")
    return {"shared_norm": shared_norm, "residual_norm": 0.0,
            "res_to_shared_ratio": 0.0, "per_window_res_norms": [0.0] * 4}


def _train_teacher(teacher, spec, inner, x_train, x_val, y_train, y_val, w_train,
                   channels, classes, device, p300_cfg, fixed_cfg, epochs, group_folder, frozen_hash):
    out = group_folder / "teachers" / teacher
    model_opt_recipe = p300_cfg["methods"]["teacher_ce"]["models"][teacher]
    identity = {"spec": spec, "teacher": teacher, "source": inner["source_manifest_sha256"],
                "train_uids_sha256": _json_hash(inner["uids_train"].tolist()), "epochs": epochs,
                "native_recipe": model_opt_recipe,
                "probe_set": ["probe_shared", "probe_perwin", "probe_sr_r0", "probe_sr_r1e2", "probe_sr_r1e1"]}
    cached = _read_complete(out, frozen_hash, identity)
    target_folder = _teacher_target_cache(group_folder, teacher, frozen_hash)
    target_file = target_folder.with_suffix(".npz")
    target_meta = target_folder.with_suffix(".json")
    if cached is not None and target_file.is_file() and target_meta.is_file():
        manifest = protocol.read_json(target_meta)
        if (manifest["frozen_sha256"] in {frozen_hash, protocol.REV1_STRICT_TIE_SHA256}
                and manifest["identity"] == identity and _file_hash(target_file) == manifest["sha256"]):
            with np.load(target_file, allow_pickle=False) as archive:
                targets = {name: torch.from_numpy(archive[name].copy()) for name in archive.files}
            return cached, targets
    model, forward, adapter, model_rng, model_identity = _build(
        teacher, spec, channels, classes, device, p300_cfg, fixed_cfg
    )
    x_train, x_val, prep = _prepare_inputs(teacher, spec, inner, adapter, p300_cfg)
    model_opt = _optimizer(model, model_opt_recipe)
    rng_cpu, rng_cuda = torch.get_rng_state().clone(), (torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None)
    probes = _make_teacher_probes(model, teacher, channels, classes,
                                  spec["seed"] + _model_seed_offset(teacher), tuple(x_train.shape))
    if not torch.equal(rng_cpu, torch.get_rng_state()) or (rng_cuda is not None and not torch.equal(rng_cuda, torch.cuda.get_rng_state(device))):
        raise RuntimeError("Teacher probe initialization changed the native model RNG stream")
    for probe, _lam in probes.values():
        probe.to(device)
    probe_opts = {}
    for name, (probe, _lam) in probes.items():
        probe_opts[name] = torch.optim.AdamW(probe.parameters(), lr=protocol.RECIPE["probe_lr"],
                                             weight_decay=protocol.RECIPE["probe_weight_decay"],
                                             eps=protocol.RECIPE["optimizer_eps"],
                                             betas=tuple(protocol.RECIPE["optimizer_betas"]))
        probe_opts[name].param_groups[0]["base_lr"] = protocol.RECIPE["probe_lr"]
    labels = torch.as_tensor(y_train, dtype=torch.long)
    class_weight = None if w_train is None else torch.as_tensor(w_train, dtype=torch.float32, device=device)
    generator = torch.Generator(device="cpu").manual_seed(spec["seed"] + 100003)
    target_series = {name: torch.empty((epochs, len(labels), classes, 4), dtype=torch.float32) for name in probes}
    final_native_ce = None
    final_probe_losses = {}
    batch_size = int(model_opt_recipe["batch_size"])
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(labels), generator=generator)
        total = 0.0
        probe_totals = {name: 0.0 for name in probes}
        for rows in order.split(batch_size):
            yb = labels[rows].to(device)
            xb = x_train[rows].to(device)
            model_opt.zero_grad(set_to_none=True)
            for opt in probe_opts.values():
                opt.zero_grad(set_to_none=True)
            with model_rng.use():
                logits = forward(model, xb)
            probe_batch = {}
            for name, (probe, lam) in probes.items():
                probe_logits, maps = probe.take(len(rows))
                target_series[name][epoch, rows] = maps.detach().cpu()
                probe_batch[name] = probe_logits
            loss_ce = F.cross_entropy(logits, yb, weight=class_weight)
            loss_ce.backward()
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), protocol.RECIPE["student_gradient_clip"])
            if not torch.isfinite(norm):
                raise FloatingPointError("Nonfinite native teacher gradient")
            model_opt.step()
            total += float(loss_ce.detach()) * len(rows)
            for name, (probe, lam) in probes.items():
                probe_logits = probe_batch[name]
                probe_loss = F.cross_entropy(probe_logits, yb, weight=class_weight)
                if lam:
                    probe_loss = probe_loss + lam * probe.residual_reg_loss()
                probe_loss.backward()
                probe_norm = torch.nn.utils.clip_grad_norm_(probe.parameters(), protocol.RECIPE["probe_gradient_clip"])
                if not torch.isfinite(probe_norm):
                    raise FloatingPointError(f"Nonfinite {name} gradient")
                probe_opts[name].step()
                probe_totals[name] += float(probe_loss.detach()) * len(rows)
        _cosine(model_opt, epoch + 1, epochs)
        for opt in probe_opts.values():
            _cosine(opt, epoch + 1, epochs)
        final_native_ce = total / len(labels)
        final_probe_losses = {name: value / len(labels) for name, value in probe_totals.items()}

    model.eval()
    val_parts = {name: [] for name in probes}
    native_val_parts = []
    with torch.no_grad():
        for start in range(0, len(y_val), batch_size):
            xb = x_val[start:start + batch_size].to(device)
            native_val_parts.append(forward(model, xb).cpu().numpy())
            for name, (probe, _lam) in probes.items():
                logits, _maps = probe.take(len(xb))
                val_parts[name].append(logits.cpu().numpy())
    probe_eval = {}
    native_logits = np.concatenate(native_val_parts)
    target_file.parent.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for name, (probe, lam) in probes.items():
        logits = np.concatenate(val_parts[name])
        probe_eval[name] = {
            "metrics": _metric_bundle(y_val, logits, spec["dataset"]),
            "lambda_residual": float(lam),
            "residual_norm_stats": _teacher_probe_norm_stats(probe),
        }
        arrays[name] = target_series[name].numpy()
        probe.close()
    np.savez_compressed(target_file, **arrays)
    target_digest = _file_hash(target_file)
    protocol.write_json(target_meta, {"identity": identity, "frozen_sha256": frozen_hash,
                                     "sha256": target_digest, "scope": "inner_train_teacher_targets"})
    eval_result = {
        "identity": identity, "frozen_sha256": frozen_hash,
        "evaluation_scope": "inner_validation", "teacher": teacher,
        "metrics": probe_eval, "native_metrics": _metric_bundle(y_val, native_logits, spec["dataset"]),
        "training": {"epochs": epochs, "final_native_ce": final_native_ce,
                     "final_probe_losses": final_probe_losses},
        "preprocessing": prep, "initial_model_sha256": model_identity.get("initial_model_sha256"),
        "CPU_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "effective_nice": os.getpriority(os.PRIO_PROCESS, 0),
        "target_cache_sha256": target_digest,
    }
    # Store all five probe validation logits in a single compact artifact.
    out.mkdir(parents=True, exist_ok=True)
    val_arrays = {"y": np.asarray(y_val), "uids": np.asarray(inner["uids_val"], dtype=str),
                  "native_logits": native_logits}
    val_arrays.update({f"{name}_logits": np.concatenate(val_parts[name]) for name in probes})
    np.savez_compressed(out / "predictions.npz", **val_arrays)
    _write(out / "evaluation.json", eval_result)
    _write(out / "completion.json", {"evaluation_sha256": _file_hash(out / "evaluation.json"),
                                    "predictions_sha256": _file_hash(out / "predictions.npz"),
                                    "frozen_sha256": frozen_hash, "result_identity_sha256": _json_hash(identity)})
    del model, model_opt, probes, probe_opts
    return eval_result, {name: target_series[name] for name in target_series}


def _arm_config(arm, student):
    if arm == "shared_w_orig_ref":
        return "probe_shared", "pooled", 0.0, protocol.RECIPE["shared_w_orig_ref_multiplier"][student]
    if arm.startswith("shared_w_disjoint_"):
        multiplier = 5.0 if arm.endswith("5x") else 20.0
        return "probe_shared", "disjoint", 0.0, multiplier
    if arm.startswith("perwin_pack_"):
        multiplier = MULTIPLIER[arm.rsplit("_", 1)[1]]
        return "probe_perwin", "perwin", 0.0, multiplier
    if arm.startswith("shared_res_r0_"):
        multiplier = MULTIPLIER[arm.rsplit("_", 1)[1]]
        return "probe_sr_r0", "residual", 0.0, multiplier
    if arm.startswith("shared_res_r1e2_"):
        multiplier = MULTIPLIER[arm.rsplit("_", 1)[1]]
        return "probe_sr_r1e2", "residual", 1e-2, multiplier
    if arm.startswith("shared_res_r1e1_"):
        multiplier = MULTIPLIER[arm.rsplit("_", 1)[1]]
        return "probe_sr_r1e1", "residual", 1e-1, multiplier
    if arm == "sr_student_only_r1e2_5x":
        return "probe_shared", "residual", 1e-2, 5.0
    if arm == "sr_teacher_only_r1e2_5x":
        return "probe_sr_r1e2", "disjoint", 0.0, 5.0
    raise ValueError(f"Unknown Stage 1 arm {arm}")


def _new_student_head(model, student, kind, classes, seed, samples):
    if kind == "pooled":
        return PooledSharedStudentHead(model, student, classes, seed, samples, target_steps=4)
    if kind == "disjoint":
        return DisjointSharedStudentHead(model, student, classes, seed, samples, target_steps=4)
    if kind == "residual":
        return SharedResidualStudentHead(model, student, classes, seed, samples, target_steps=4)
    if kind == "perwin":
        return PerWindowStudentHead(model, student, classes, seed, input_samples=samples,
                                    mode="pack", target_steps=4)
    raise ValueError(kind)


def _head_norm_stats(head):
    if hasattr(head, "residual_norm_stats"):
        return head.residual_norm_stats()
    if hasattr(head, "shared"):
        norm = float(head.shared.weight.detach().norm().cpu())
    elif hasattr(head, "readouts"):
        norm = float(torch.sqrt(sum(layer.weight.detach().square().sum() for layer in head.readouts)).cpu())
    else:
        raise TypeError(f"Cannot record readout norms for {type(head).__name__}")
    return {"shared_norm": norm, "residual_norm": 0.0, "res_to_shared_ratio": 0.0,
            "per_window_res_norms": [0.0] * 4}


def _fold(model, head, student, kind):
    if kind == "perwin":
        return fold_per_window_student(model, head, student, alpha=protocol.RECIPE["alpha"])
    return fold_shared_residual_student(model, head, student, alpha=protocol.RECIPE["alpha"])


def _evaluate_student(model, forward, x_val, y_val, uids, student, device, head=None, kind=None):
    model.eval()
    native_parts, aux_parts, expected_parts, folded_parts = [], [], [], []
    if head is not None:
        head.eval()
        folded = _fold(model, head, student, kind)
        same_modules = [type(m) for m in model.modules()] == [type(m) for m in folded.modules()]
        same_shapes = [(name, tuple(v.shape)) for name, v in model.state_dict().items()] == [
            (name, tuple(v.shape)) for name, v in folded.state_dict().items()]
        stats = _head_norm_stats(head)
        params_delta = sum(p.numel() for p in folded.parameters()) - sum(p.numel() for p in model.parameters())
        hooks = sum(len(m._forward_hooks) + len(m._forward_pre_hooks) + len(m._backward_hooks)
                    for m in folded.modules())
    else:
        folded, stats, params_delta, hooks, same_modules, same_shapes = None, None, 0, 0, True, True
    with torch.no_grad():
        for start in range(0, len(y_val), 128):
            xb = x_val[start:start + 128].to(device)
            native = forward(model, xb)
            native_parts.append(native.cpu().numpy())
            if head is not None:
                aux, _maps = head.take(len(xb))
                expected = ensemble_scores(native, aux, student, protocol.RECIPE["alpha"])
                got = forward(folded, xb)
                aux_parts.append(aux.cpu().numpy())
                expected_parts.append(expected.cpu().numpy())
                folded_parts.append(got.cpu().numpy())
    native_logits = np.concatenate(native_parts)
    if head is None:
        logits = native_logits
        folding = None
    else:
        expected = np.concatenate(expected_parts)
        logits = np.concatenate(folded_parts)
        max_diff = float(np.max(np.abs(logits - expected)))
        extra_flops = 0 if same_modules and same_shapes else None
        folding = protocol.make_folding_record(
            logits, expected, max_abs_native_output_diff=max_diff,
            extra_parameters=params_delta, extra_inference_flops=extra_flops,
            hooks=hooks, same_native_module_types=same_modules,
            same_native_parameter_shapes=same_shapes,
        )
        gate_errors = protocol.folding_gate_errors(folding, allow_legacy_zero_disagreements=False)
        if gate_errors:
            raise ValueError(f"Literal single-head folding gate failed: {folding}")
    return logits, native_logits, folding, stats


def _student_run(teacher, student, arm, spec, inner, target, x_train, x_val,
                 y_train, y_val, uids_val, w_train, raw_channels, classes, device,
                 p300_cfg, fixed_cfg, frozen_hash, epochs, group_folder):
    if arm == "student_ce":
        kind, teacher_probe, reg_lambda, head_mult = None, None, 0.0, 1.0
        target_maps = None
    else:
        teacher_probe, kind, reg_lambda, head_mult = _arm_config(arm, student)
        target_maps = target[teacher_probe]
    out = group_folder / (Path("students") / student / "student_ce" if arm == "student_ce"
                          else Path("runs") / teacher / student / arm)
    recipe = p300_cfg["methods"]["student_ce"]["models"][student]
    identity = {"spec": spec, "teacher": teacher, "student": student, "arm": arm,
                "teacher_probe": teacher_probe, "head_kind": kind, "lambda_residual": reg_lambda,
                "head_lr_multiplier": head_mult, "epochs": epochs, "native_recipe": recipe,
                "source_manifest_sha256": inner["source_manifest_sha256"],
                "inner_train_uid_sha256": _json_hash(inner["uids_train"].tolist()),
                "inner_val_uid_sha256": _json_hash(uids_val.tolist())}
    cached = _read_complete(out, frozen_hash, identity)
    if cached is not None:
        return cached
    model, forward, adapter, rng, model_identity = _build(
        student, spec, raw_channels, classes, device, p300_cfg, fixed_cfg
    )
    x_train, x_val, prep = _prepare_inputs(student, spec, inner, adapter, p300_cfg)
    opt = _optimizer(model, recipe)
    head = None
    if kind is not None:
        cpu_before = torch.get_rng_state().clone()
        cuda_before = torch.cuda.get_rng_state(device).clone() if device.type == "cuda" else None
        samples = int(p300_cfg["datasets"][spec["dataset"]]["samples_250"]) if spec["dataset"] not in ("BNCI2014001", "BNCI2014004") else int(inner["x_train_raw"].shape[-1])
        head_seed = spec["seed"] + _model_seed_offset(student) + 910007
        head = _new_student_head(model, student, kind, classes, head_seed, samples).to(device)
        if not torch.equal(cpu_before, torch.get_rng_state()) or (cuda_before is not None and not torch.equal(cuda_before, torch.cuda.get_rng_state(device))):
            raise RuntimeError("Student head initialization changed the native model RNG stream")
        lr = float(recipe["lr"]) * float(head_mult)
        opt.add_param_group({"params": list(head.parameters()), "lr": lr, "base_lr": lr})
    labels = torch.as_tensor(y_train, dtype=torch.long)
    class_weight = None if w_train is None else torch.as_tensor(w_train, dtype=torch.float32, device=device)
    sample_weights = None if class_weight is None else class_weight[labels.to(device)]
    criterion = ClassWeightedWindowClassCAMKDLoss(temperature=4, target_steps=4, use_entropy_gate=True)
    generator = torch.Generator(device="cpu").manual_seed(spec["seed"] + 100003)
    final_loss = None
    final_effective = 0.0
    batch_size = int(recipe["batch_size"])
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(labels), generator=generator)
        total = 0.0
        effective = effective_kd_weight(epoch + 1, kd_weight=0.5, warmup_epochs=5, ramp_epochs=5)
        for rows in order.split(batch_size):
            yb = labels[rows].to(device)
            opt.zero_grad(set_to_none=True)
            with rng.use():
                logits = forward(model, x_train[rows].to(device))
            ce = F.cross_entropy(logits, yb, weight=class_weight)
            loss = ce
            if head is not None:
                _aux, maps = head.take(len(rows))
                kd, _diag = criterion(
                    target_maps[epoch, rows].to(device), maps,
                    sample_weight=None if sample_weights is None else sample_weights[rows.to(device)],
                    compute_diagnostics=False,
                )
                if effective > 0:
                    loss = loss + effective * kd
                if reg_lambda > 0:
                    loss = loss + reg_lambda * head.residual_reg_loss()
            loss.backward()
            params = [param for group in opt.param_groups for param in group["params"]]
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if not torch.isfinite(norm) or not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite student loss or gradient")
            opt.step()
            total += float(loss.detach()) * len(rows)
        _cosine(opt, epoch + 1, epochs)
        final_loss = total / len(labels)
        final_effective = effective
    logits, native, folding, norm_stats = _evaluate_student(
        model, forward, x_val, y_val, uids_val, student, device, head, kind
    )
    result = {
        "identity": identity, "frozen_sha256": frozen_hash,
        "evaluation_scope": "inner_validation", "metrics": _metric_bundle(y_val, logits, spec["dataset"]),
        "native_metrics": _metric_bundle(y_val, native, spec["dataset"]),
        "folding": folding, "residual_norm_stats": norm_stats,
        "training": {"epochs": epochs, "final_loss": final_loss,
                     "final_effective_kd_weight": final_effective},
        "preprocessing": prep, "initial_model_sha256": model_identity.get("initial_model_sha256"),
        "CPU_threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "effective_nice": os.getpriority(os.PRIO_PROCESS, 0), "num_workers": 0,
        "weighted_ce_and_kd": spec["dataset"] == "BNCI2014008",
        "weighted_kd_sample_weights": spec["dataset"] == "BNCI2014008" and head is not None,
    }
    _write_result(out, result, y_val, uids_val, logits)
    if head is not None:
        head.close()
    return result


def _load_target_cache(group_folder, teacher, frozen_hash):
    prefix = group_folder / "teacher_targets" / teacher
    meta = protocol.read_json(prefix.with_suffix(".json"))
    if (meta["frozen_sha256"] not in {frozen_hash, protocol.REV1_STRICT_TIE_SHA256}
            or _file_hash(prefix.with_suffix(".npz")) != meta["sha256"]):
        raise ValueError("Teacher-target cache identity/hash mismatch")
    with np.load(prefix.with_suffix(".npz"), allow_pickle=False) as archive:
        return {name: torch.from_numpy(archive[name].copy()) for name in archive.files}


def smoke_group(spec, frozen, gpu):
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    started = time.monotonic()
    calibration = protocol.load_calibration_group(
        spec, verify_source=False,
        expected_manifest_sha256=frozen["sources"][spec["dataset"]]["manifest_sha256"],
    )
    inner = protocol.inner_split(calibration)
    classes = protocol.DATASET_CLASSES[spec["dataset"]]
    raw_channels = int(inner["x_train_raw"].shape[1])
    fixed_cfg = fixed.load_protocol()
    p300_cfg = p300.settings()
    weights = protocol.class_weights(inner["y_train"], spec["dataset"])
    checks = []
    # Smoke one teacher forward and every probe geometry, then one update/fold per student/head family.
    teacher = protocol.TEACHERS_BY_DATASET[spec["dataset"]][0]
    model, forward, adapter, rng, _ = _build(teacher, spec, raw_channels, classes, device, p300_cfg, fixed_cfg)
    x_train, x_val, _ = _prepare_inputs(teacher, spec, inner, adapter, p300_cfg)
    model.eval()
    probes = _make_teacher_probes(model, teacher, raw_channels, classes, spec["seed"], tuple(x_train.shape))
    for probe, _lam in probes.values():
        probe.to(device)
    with torch.no_grad():
        forward(model, x_train[:min(2, len(x_train))].to(device))
        for name, (probe, _lam) in probes.items():
            logits, maps = probe.take(min(2, len(x_train)))
            if tuple(maps.shape[1:]) != (classes, 4):
                raise ValueError(f"Probe shape failed: {name} {tuple(maps.shape)}")
            checks.append({"teacher_probe": name, "logits": list(logits.shape), "maps": list(maps.shape)})
            probe.close()
    for student in protocol.STUDENTS:
        model, forward, adapter, rng, _ = _build(student, spec, raw_channels, classes, device, p300_cfg, fixed_cfg)
        x_train, x_val, _ = _prepare_inputs(student, spec, inner, adapter, p300_cfg)
        model.eval()
        samples = int(x_train.shape[-1]) if spec["dataset"] in ("BNCI2014001", "BNCI2014004") else int(p300_cfg["datasets"][spec["dataset"]]["samples_250"])
        for kind in ("pooled", "disjoint", "perwin", "residual"):
            head = _new_student_head(model, student, kind, classes, spec["seed"] + 19, samples).to(device)
            n = min(2, len(x_val))
            logits, _native, folding, _stats = _evaluate_student(
                model, forward, x_val[:n], inner["y_val"][:n], inner["uids_val"][:n],
                student, device, head, kind,
            )
            if folding is None or protocol.folding_gate_errors(
                    folding, allow_legacy_zero_disagreements=False):
                raise ValueError(f"Smoke folding parity failed: {student}/{kind}/{folding}")
            checks.append({"student": student, "head": kind, "folded": True,
                           "max_abs_logit_diff": folding["max_abs_logit_diff"],
                           "max_abs_native_output_diff": folding["max_abs_native_output_diff"],
                           "differing_predictions": folding["differing_predictions"],
                           "non_tie_differing_predictions": folding["non_tie_differing_predictions"],
                           "tie_flipped_predictions": folding["tie_flipped_predictions"],
                           "max_tie_flip_margin": folding["max_tie_flip_margin"],
                           "extra_parameters": folding["extra_parameters"],
                           "extra_inference_flops": folding["extra_inference_flops"],
                           "hooks": folding["hooks"]})
            head.close()
        del model
    out = require_external_output(protocol.ARTIFACT_ROOT / "smoke" / spec["dataset"] / f"s{spec['subject']:02d}_seed{spec['seed']}")
    _write(out / "smoke.json", {"spec": spec, "frozen_sha256": protocol.digest(frozen),
                                  "checks": checks, "wall_seconds": time.monotonic() - started,
                                  "evaluation_scope": "inner_validation_only"})
    return checks


def run_group(spec, frozen, gpu, smoke=False, epochs=None):
    protocol.verify_frozen(frozen)
    torch.set_num_threads(1)
    if torch.get_num_interop_threads() != 1:
        torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if torch.__version__ != "2.1.0+cu118" or torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise RuntimeError("Expected torch 2.1.0+cu118 and allow_tf32=False")
    if os.getpriority(os.PRIO_PROCESS, 0) < 10:
        raise RuntimeError("Worker must run at nice >= 10")
    device = torch.device(f"cuda:{gpu}")
    torch.cuda.set_device(device)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    if smoke:
        return smoke_group(spec, frozen, gpu)
    if epochs is None:
        epochs = 100
    if epochs != 100:
        raise ValueError("Formal group epochs are frozen at 100")
    frozen_hash = protocol.digest(frozen)
    started = time.monotonic()
    calibration = protocol.load_calibration_group(
        spec, verify_source=False,
        expected_manifest_sha256=frozen["sources"][spec["dataset"]]["manifest_sha256"],
    )
    split_key = f"{spec['dataset']}:{spec['subject']}:{spec['seed']}"
    if (calibration["source_manifest_sha256"] != frozen["splits"][split_key]["source_manifest_sha256"]
            or calibration["calibration_uid_sha256"] != frozen["splits"][split_key]["calibration_uid_sha256"]):
        raise ValueError("Calibration source identity differs from frozen.json")
    inner = protocol.inner_split(calibration)
    reference = frozen["splits"][split_key]
    if (_json_hash(inner["uids_train"].tolist()) != reference["inner_train_uid_sha256"]
            or _json_hash(inner["uids_val"].tolist()) != reference["inner_val_uid_sha256"]):
        raise ValueError("Inner split identity differs from frozen.json")
    classes = protocol.DATASET_CLASSES[spec["dataset"]]
    raw_channels = int(inner["x_train_raw"].shape[1])
    class_weight = protocol.class_weights(inner["y_train"], spec["dataset"])
    fixed_cfg, p300_cfg = fixed.load_protocol(), _apply_native_recipe_overrides(
        p300.settings(), spec["dataset"], frozen
    )
    group_folder = protocol.group_folder(spec)
    group_folder.mkdir(parents=True, exist_ok=True)
    teacher_summary, teacher_targets = {}, {}
    for teacher in protocol.TEACHERS_BY_DATASET[spec["dataset"]]:
        result, targets = _train_teacher(
            teacher, spec, inner, None, None, inner["y_train"], inner["y_val"], class_weight,
            raw_channels, classes, device, p300_cfg, fixed_cfg, epochs, group_folder, frozen_hash,
        )
        teacher_summary[teacher] = result
        teacher_targets[teacher] = targets if targets else _load_target_cache(group_folder, teacher, frozen_hash)
    student_summary = {}
    for student in protocol.STUDENTS:
        # Prepare once for the supervised baseline; the arm runner rebuilds the model for each identity.
        model, forward, adapter, _rng, _ident = _build(student, spec, raw_channels, classes, device, p300_cfg, fixed_cfg)
        x_train, x_val, _prep = _prepare_inputs(student, spec, inner, adapter, p300_cfg)
        del model
        student_summary[student] = _student_run(
            "none", student, "student_ce", spec, inner, {}, x_train, x_val, inner["y_train"],
            inner["y_val"], inner["uids_val"], class_weight, raw_channels, classes, device,
            p300_cfg, fixed_cfg, frozen_hash, epochs, group_folder,
        )
        for teacher in protocol.TEACHERS_BY_DATASET[spec["dataset"]]:
            for arm in ARM_NAMES:
                student_summary[f"{teacher}/{student}/{arm}"] = _student_run(
                    teacher, student, arm, spec, inner, teacher_targets[teacher],
                    x_train, x_val, inner["y_train"], inner["y_val"], inner["uids_val"],
                    class_weight, raw_channels, classes, device, p300_cfg, fixed_cfg,
                    frozen_hash, epochs, group_folder,
                )
    # Target tensors are planned reuse for this group only; results retain their hashes and probe metrics.
    for teacher in protocol.TEACHERS_BY_DATASET[spec["dataset"]]:
        prefix = group_folder / "teacher_targets" / teacher
        prefix.with_suffix(".npz").unlink(missing_ok=True)
        prefix.with_suffix(".json").unlink(missing_ok=True)
    group_result = {
        "spec": spec, "frozen_sha256": frozen_hash,
        "evaluation_scope": "inner_validation_only", "teacher_probe_results": {
            name: {key: value for key, value in result.items() if key != "training"}
            for name, result in teacher_summary.items()
        },
        "student_results": {name: {
            "metrics": result["metrics"], "native_metrics": result["native_metrics"],
            "folding": result["folding"], "residual_norm_stats": result["residual_norm_stats"],
            "weighted_ce_and_kd": result["weighted_ce_and_kd"],
            "weighted_kd_sample_weights": result["weighted_kd_sample_weights"],
        } for name, result in student_summary.items()},
        "wall_seconds": time.monotonic() - started,
        "n_inner_train": len(inner["y_train"]), "n_inner_validation": len(inner["y_val"]),
        "outer_test_access": False,
    }
    _write(group_folder / "group_summary.json", group_result)
    _write(group_folder / "group_completion.json", {
        "frozen_sha256": frozen_hash,
        "group_summary_sha256": _file_hash(group_folder / "group_summary.json"),
        "teachers": list(teacher_summary), "students": list(protocol.STUDENTS),
        "arms_per_teacher_student": len(ARM_NAMES), "wall_seconds": group_result["wall_seconds"],
    })
    print(f"[COMPLETE] {spec} elapsed={group_result['wall_seconds']:.1f}s", flush=True)
    return group_result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path)
    parser.add_argument("--dataset", choices=tuple(protocol.SUBJECTS))
    parser.add_argument("--subject", type=int)
    parser.add_argument("--seed", type=int, choices=protocol.SEEDS)
    parser.add_argument("--gpu", type=int, required=True)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    spec = {"dataset": args.dataset, "subject": args.subject, "seed": args.seed}
    if spec not in protocol.groups():
        parser.error("A valid dataset/subject/seed triple is required")
    if args.folder is not None:
        require_external_output(args.folder)
    frozen_path = protocol.ARTIFACT_ROOT / "frozen.json"
    if not frozen_path.exists():
        raise FileNotFoundError("Prepare the frozen Stage 1 identity before launching workers")
    frozen = protocol.read_json(frozen_path)
    run_group(spec, frozen, args.gpu, smoke=args.smoke)


if __name__ == "__main__":
    main()
