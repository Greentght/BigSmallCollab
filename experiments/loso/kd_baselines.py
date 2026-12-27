"""LOSO external KD controls with the native 100-epoch teacher and student recipes."""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from experiments import mi as fixed
from .dlink import DLinkLoss
from experiments.native_core import Native
from experiments.optimization import make_optimizer
from experiments.registry import require
from experiments.storage import external_path, require_external_output


METHODS = ("vanilla_kd", "kd_offline", "logit_std", "fitnets", "dlink")
VANILLA_METHODS = ("vanilla_kd", "kd_offline")
TEACHER_CACHE_SCHEMA = "bsc.loso.kd_teacher_ce100.v1"


def standardize_logits(z):
    return (z - z.mean(dim=1, keepdim=True)) / (
        z.std(dim=1, correction=1, keepdim=True) + 1e-7
    )


def kd_loss(student, teacher, temperature, standardized=False):
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    if standardized:
        student = standardize_logits(student)
        teacher = standardize_logits(teacher.detach())
    else:
        teacher = teacher.detach()
    return F.kl_div(
        F.log_softmax(student / temperature, dim=1),
        F.softmax(teacher / temperature, dim=1),
        reduction="batchmean",
    ) * temperature**2


def weight_at(epoch, params):
    return params["kd_weight"] * min(
        1.0, max(0.0, (epoch - params["warmup_epochs"]) / params["ramp_epochs"])
    )


def align_hint(student, teacher, projector):
    projected = projector(student).transpose(1, 2)
    projected = F.adaptive_avg_pool1d(projected, teacher.shape[1]).transpose(1, 2)
    return F.mse_loss(projected, teacher.detach())


def teacher_layers(model, architecture):
    if architecture == "cbramod":
        return list(model.backbone.encoder.layers)
    if architecture == "mirepnet":
        return list(model.transformer.children())
    if architecture == "neurogpt":
        return list(model.encoder.transformer.children())
    raise ValueError("unsupported teacher: " + architecture)


class TeacherFeatureTap:
    def __init__(self, model, architecture, layer_indices=None):
        self.architecture = architecture
        self.layers = teacher_layers(model, architecture)
        if layer_indices is None:
            if len(self.layers) < 2:
                raise ValueError("DLink requires at least two teacher layers")
            layer_indices = range(len(self.layers))
        self.layer_indices = tuple(int(i) for i in layer_indices)
        if not self.layer_indices or any(
            i < 0 or i >= len(self.layers) for i in self.layer_indices
        ):
            raise ValueError("invalid teacher tap indices")
        self.outputs = [None] * len(self.layer_indices)
        self.handles = []

    def __enter__(self):
        if self.handles:
            raise RuntimeError("teacher tap already active")
        for slot, layer_index in enumerate(self.layer_indices):
            def capture(_module, _args, output, slot=slot):
                value = output[0] if isinstance(output, tuple) else output
                if not isinstance(value, torch.Tensor):
                    raise ValueError("teacher block did not return a tensor")
                self.outputs[slot] = value.detach()
            self.handles.append(self.layers[layer_index].register_forward_hook(capture))
        return self

    def take(self, batch):
        outputs, self.outputs = self.outputs, [None] * len(self.layer_indices)
        if any(value is None for value in outputs):
            raise ValueError("missing teacher block output")
        values = []
        for value in outputs:
            if self.architecture == "cbramod":
                if value.ndim != 4 or value.shape[0] != batch:
                    raise ValueError("expected CBraMod [B,C,P,D]")
                value = value.permute(0, 2, 1, 3).reshape(batch, value.shape[2], -1)
            elif self.architecture == "neurogpt":
                if value.ndim != 3 or value.shape[0] % batch:
                    raise ValueError("expected NeuroGPT [B*chunks,N,D]")
                value = value.reshape(batch, -1, value.shape[-1])
            elif value.ndim != 3 or value.shape[0] != batch:
                raise ValueError("expected MIRepNet [B,N,D]")
            values.append(value)
        return torch.stack(values, dim=1)

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.outputs = [None] * len(self.layer_indices)


class StudentFeatureTap:
    def __init__(self, model, architecture):
        self.architecture = architecture
        if architecture == "ifnet":
            self.layer = model.stem
        elif architecture == "eegnet":
            self.layer = model.pooling2
        elif architecture == "adfcnn":
            self.layer = model.backbone
            self.first_branch = model.backbone.spatial_1
        else:
            raise ValueError("unsupported student: " + architecture)
        self.value = self.width = None
        self.handles = []

    def __enter__(self):
        if self.handles:
            raise RuntimeError("student tap already active")
        def capture(_module, _args, value):
            self.value = value
        self.handles.append(self.layer.register_forward_hook(capture))
        if self.architecture == "adfcnn":
            def branch(_module, _args, value):
                self.width = value.shape[-1]
            self.handles.append(self.first_branch.register_forward_hook(branch))
        return self

    def take(self, batch):
        value, self.value = self.value, None
        width, self.width = self.width, None
        if value is None or value.shape[0] != batch:
            raise ValueError("missing student feature")
        if self.architecture == "ifnet":
            if value.ndim != 3:
                raise ValueError("expected IFNet [B,D,N]")
            return value.transpose(1, 2)
        if value.ndim != 4 or value.shape[2] != 1:
            raise ValueError("expected student [B,D,1,N]")
        value = value.squeeze(2)
        if self.architecture == "eegnet":
            return value.transpose(1, 2)
        if width is None or not 0 < width < value.shape[-1]:
            raise ValueError("missing ADFCNN branch boundary")
        left, right = value[..., :width], value[..., width:]
        length = max(left.shape[-1], right.shape[-1])
        left = F.interpolate(left, size=length, mode="linear", align_corners=False)
        right = F.interpolate(right, size=length, mode="linear", align_corners=False)
        return torch.cat((left, right), dim=1).transpose(1, 2)

    def __exit__(self, *_):
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.value = self.width = None


def _json_digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False,
                   separators=(",", ":"), allow_nan=False).encode("utf-8")
    ).hexdigest()


def _file_sha256(path):
    hasher = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            hasher.update(block)
    return hasher.hexdigest()


def _teacher_cache_identity(task, teacher_name, teacher):
    arrays = task.trace.get("arrays", {})
    source = (
        task.trace.get("source")
        or task.trace.get("source_manifest_sha256")
        or task.plan.get("source")
    )
    calibration_uids = task.trace.get("calibration_uids")
    if calibration_uids is None:
        calibration_uids = task.trace.get("train_uids")
    if calibration_uids is None:
        calibration_uids = task.split.get("train")
    y_cal = np.asarray(task.split["y_cal"], dtype=np.int64)
    raw_cal_hash = arrays.get("x_cal_raw")
    if raw_cal_hash is None:
        raw_cal_hash = fixed.array_sha(np.asarray(task.split["x_cal_raw"]))
    return {
        "schema": TEACHER_CACHE_SCHEMA,
        "dataset": task.d,
        "subject": int(task.plan["subject"]),
        "seed": int(task.seed),
        "teacher": teacher_name,
        "teacher_recipe": task.plan["native"][teacher_name],
        "protocol": task.protocol,
        "source_identity": source,
        "calibration_input_sha256": raw_cal_hash,
        "calibration_label_sha256": fixed.array_sha(y_cal),
        "calibration_uid_sha256": (
            _json_digest(calibration_uids) if calibration_uids is not None else None
        ),
        "prepared_calibration_sha256": teacher.trace.get("cal_sha256"),
        "preprocessing": teacher.trace.get("preprocessing"),
        "pretrained_checkpoint_sha256": teacher.trace.get("pretrained_sha256"),
    }


def _teacher_cache_path(task, teacher_name):
    relative = (
        Path("data_cache") / "artifact-loso" / "teacher_targets"
        / "native_kd_ce100_v1" / task.d / teacher_name
        / ("seed_" + str(task.seed))
        / ("subject_" + str(int(task.plan["subject"])).zfill(2))
        / "teacher_state.pt"
    )
    return require_external_output(external_path(relative))


def _load_teacher_state(path, identity):
    manifest_path = path.with_suffix(".json")
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        identity_sha256 = _json_digest(identity)
        if (
            manifest.get("schema") != TEACHER_CACHE_SCHEMA
            or manifest.get("identity_sha256") != identity_sha256
            or not path.is_file()
            or manifest.get("state_sha256") != _file_sha256(path)
        ):
            return None, None
        try:
            payload = torch.load(path, map_location="cpu", weights_only=True)
        except TypeError:
            payload = torch.load(path, map_location="cpu")
        if payload.get("identity_sha256") != identity_sha256:
            return None, None
        state = payload.get("state_dict")
        if not isinstance(state, dict) or not state:
            return None, None
        return state, manifest
    except (OSError, ValueError, TypeError, KeyError, json.JSONDecodeError):
        return None, None


def _save_teacher_state(path, identity, state_dict, teacher_trace=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    identity_sha256 = _json_digest(identity)
    fd, temp_name = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp",
                                     dir=str(path.parent))
    try:
        with os.fdopen(fd, "wb") as stream:
            torch.save({
                "identity_sha256": identity_sha256,
                "state_dict": {key: value.detach().cpu()
                               for key, value in state_dict.items()},
            }, stream)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    manifest = {
        "schema": TEACHER_CACHE_SCHEMA,
        "identity_sha256": identity_sha256,
        "identity": identity,
        "state_sha256": _file_sha256(path),
        "teacher_trace": {
            key: teacher_trace[key]
            for key in ("order_sha256", "final_sha256")
            if teacher_trace and key in teacher_trace
        },
    }
    manifest_path = path.with_suffix(".json")
    fd, temp_name = tempfile.mkstemp(prefix=manifest_path.name + ".", suffix=".tmp",
                                     dir=str(path.parent), text=True)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(manifest, stream, sort_keys=True, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_name, manifest_path)
    finally:
        if os.path.exists(temp_name):
            os.unlink(temp_name)
    return manifest


def _state_matches_model(state, model):
    expected = model.state_dict()
    if set(state) != set(expected):
        return False
    return all(tuple(state[key].shape) == tuple(expected[key].shape) for key in expected)


def _load_or_train_teacher(task):
    teacher_name = task.names[0]
    teacher = Native(task, teacher_name)
    require(teacher.epochs == 100, "external KD requires the 100-epoch teacher")
    identity = _teacher_cache_identity(task, teacher_name, teacher)
    cache_path = _teacher_cache_path(task, teacher_name)
    lock_path = cache_path.with_suffix(".lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+b") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        state, manifest = _load_teacher_state(cache_path, identity)
        cache_hit = state is not None and _state_matches_model(state, teacher.net)
        if cache_hit:
            teacher.net.load_state_dict(state, strict=True)
            teacher.trace.update(manifest.get("teacher_trace", {}))
        else:
            for epoch in range(1, teacher.epochs + 1):
                teacher.epoch(epoch)
            manifest = _save_teacher_state(
                cache_path, identity, teacher.net.state_dict(), teacher.trace
            )
        teacher.trace["teacher_state_cache"] = {
            "path": str(cache_path),
            "identity_sha256": _json_digest(identity),
            "state_sha256": manifest["state_sha256"],
            "cache_hit": bool(cache_hit),
            "schema": TEACHER_CACHE_SCHEMA,
        }
    return teacher


def _teacher_outputs(task, teacher, method):
    teacher_name = task.names[0]
    needs_features = method in ("fitnets", "dlink")
    features = []
    if not needs_features:
        logits = teacher.scores(teacher.train)[0].detach().cpu()
    else:
        if method == "fitnets":
            layers = teacher_layers(teacher.net, teacher_name)
            index = len(layers) - 2 if len(layers) > 1 else len(layers) - 1
            tap = TeacherFeatureTap(teacher.net, teacher_name, (index,))
        else:
            tap = TeacherFeatureTap(teacher.net, teacher_name)
        logits = []
        with torch.no_grad(), tap:
            for chunk in teacher.train.split(teacher.batch):
                logits.append(teacher.scores(chunk)[0].detach().cpu())
                chunk_features = tap.take(len(chunk)).detach().cpu()
                if method == "fitnets":
                    chunk_features = chunk_features[:, 0]
                features.append(chunk_features)
        logits = torch.cat(logits, dim=0)
        features = torch.cat(features, dim=0)
    test = teacher.scores(teacher.test)[0].detach().cpu()
    require(
        logits.shape == (len(task.y), task.classes)
        and torch.isfinite(logits).all() and torch.isfinite(test).all(),
        "invalid native teacher logits",
    )
    if needs_features:
        require(len(features) == len(task.y) and torch.isfinite(features).all(),
                "invalid native teacher features")
    task.trace["teacher_targets"] = {
        "source": "native_teacher_ce_100",
        "method_target": "logits_and_selected_hidden_features"
        if needs_features else "logits",
        "calibration_logits_sha256": fixed.array_sha(logits.numpy()),
        "test_logits_sha256": fixed.array_sha(test.numpy()),
        "feature_shape": list(features.shape) if needs_features else None,
        "feature_sha256": fixed.array_sha(features.numpy()) if needs_features else None,
        "teacher_state_cache": teacher.trace["teacher_state_cache"],
    }
    return logits, features if needs_features else None, test


def _target_batch(target, idx, device):
    return target.index_select(0, idx.detach().to(device="cpu", dtype=torch.long)).to(device)


def train_student(task, method, teacher_logits, teacher_features=None):
    if method not in METHODS:
        raise ValueError("unknown external KD method: " + method)
    student_name = task.names[1]
    native = Native(task, student_name)
    params = task.p
    total_epochs = native.epochs
    hint_epochs = int(params["hint_epochs"])
    require(total_epochs == 100, "external KD requires the 100-epoch student")
    require(teacher_logits.shape == (len(task.y), task.classes),
            "teacher calibration logits do not match student labels")
    require(0 < hint_epochs < total_epochs, "invalid FitNets hint budget")
    diagnostics = {
        "method": method, "teacher_epochs": 100, "student_epochs": total_epochs,
        "temperature": params["temperature"], "kd_weight": params["kd_weight"],
        "warmup_epochs": params["warmup_epochs"], "ramp_epochs": params["ramp_epochs"],
    }

    if method in VANILLA_METHODS or method == "logit_std":
        kd_values, grad_values = [], []
        for epoch in range(1, native.epochs + 1):
            values = []
            def objective(idx, z, ce):
                kd = kd_loss(
                    z, _target_batch(teacher_logits, idx, task.device),
                    params["temperature"], standardized=(method == "logit_std")
                )
                values.append(float(kd.detach()))
                if len(values) == 1:
                    grad = torch.autograd.grad(kd, z, retain_graph=True)[0]
                    grad_values.append(float(grad.norm().detach()))
                return ce + weight_at(epoch, params) * kd
            native.epoch(epoch, objective)
            kd_values.append(sum(values) / len(values))
        diagnostics.update(
            kd_first=kd_values[0], kd_last=kd_values[-1],
            kd_logit_grad_norm_first=grad_values[0],
            kd_logit_grad_norm_last=grad_values[-1],
        )

    elif method == "fitnets":
        if teacher_features is None or teacher_features.ndim != 3:
            raise ValueError("FitNets requires second-last teacher features [N,T,D]")
        if len(teacher_features) != len(task.y):
            raise ValueError("FitNets features do not match calibration trials")
        with StudentFeatureTap(native.net, student_name) as tap:
            native.scores(native.train[:min(native.batch, len(native.train))])
            sample = tap.take(min(native.batch, len(native.train)))
            require(sample.ndim == 3, "student feature must be [B,T,D]")
            with torch.random.fork_rng(
                devices=[task.device.index] if task.device.type == "cuda" else []
            ):
                torch.manual_seed(task.seed + 910007)
                projector = nn.Linear(sample.shape[-1], teacher_features.shape[-1]).to(task.device)
            native.attach(projector.parameters(), native.cfg["lr"])
            native.opt.param_groups[-1]["weight_decay"] = native.cfg["weight_decay"]
            hint_losses = []
            native.epochs = hint_epochs
            for epoch in range(1, hint_epochs + 1):
                values = []
                def hint_objective(idx, _z, _ce):
                    feature = tap.take(len(idx))
                    target = _target_batch(teacher_features, idx, task.device)
                    loss = align_hint(feature, target, projector)
                    values.append(float(loss.detach()))
                    return loss
                native.epoch(epoch, hint_objective)
                hint_losses.append(sum(values) / len(values))
            diagnostics.update(
                hint_epochs=hint_epochs, hint_layer="second_last",
                hint_mse_first=hint_losses[0], hint_mse_last=hint_losses[-1],
                projector_sha256=fixed.state_hash(projector),
            )
            native.opt = make_optimizer(
                native.net.parameters(), native.cfg, lr=native.cfg["lr"],
                weight_decay=native.cfg["weight_decay"],
                named_parameters=native.net.named_parameters(),
            )
            native.epochs = total_epochs - hint_epochs
            kd_values = []
            for epoch in range(1, native.epochs + 1):
                values = []
                def full_objective(idx, z, ce):
                    kd = kd_loss(
                        z, _target_batch(teacher_logits, idx, task.device),
                        params["temperature"]
                    )
                    values.append(float(kd.detach()))
                    return ce + weight_at(epoch, params) * kd
                native.epoch(epoch, full_objective)
                kd_values.append(sum(values) / len(values))
            diagnostics.update(
                kd_epochs=native.epochs, kd_first=kd_values[0], kd_last=kd_values[-1]
            )

    elif method == "dlink":
        if teacher_features is None or teacher_features.ndim != 4:
            raise ValueError("DLink requires teacher features [N,L,T,D]")
        if len(teacher_features) != len(task.y):
            raise ValueError("DLink features do not match calibration trials")
        with StudentFeatureTap(native.net, student_name) as tap:
            native.scores(native.train[:min(native.batch, len(native.train))])
            sample = tap.take(min(native.batch, len(native.train)))
            require(sample.ndim == 3, "student feature must be [B,T,D]")
            with torch.random.fork_rng(
                devices=[task.device.index] if task.device.type == "cuda" else []
            ):
                torch.manual_seed(task.seed + 910007)
                link = DLinkLoss(
                    student_dim=sample.shape[-1],
                    teacher_dim=teacher_features.shape[-1],
                    layers=teacher_features.shape[1],
                    teacher_steps=teacher_features.shape[2],
                    classes=task.classes,
                    spectral_weight=params["dlink_weight"],
                    temperature=params["dlink_temperature"],
                ).to(task.device)
            native.attach(link.parameters(), native.cfg["lr"])
            native.opt.param_groups[-1]["weight_decay"] = native.cfg["weight_decay"]
            losses = []
            for epoch in range(1, native.epochs + 1):
                values = []
                def link_objective(idx, _z, ce):
                    feature = tap.take(len(idx))
                    target = _target_batch(teacher_features, idx, task.device)
                    loss, _info = link(feature, target)
                    values.append(float(loss.detach()))
                    return ce + loss
                native.epoch(epoch, link_objective)
                losses.append(sum(values) / len(values))
            diagnostics.update(
                dlink_loss_first=losses[0], dlink_loss_last=losses[-1],
                dlink_state_sha256=fixed.state_hash(link),
                dlink_temperature=params["dlink_temperature"],
                dlink_weight=params["dlink_weight"],
            )
    else:
        raise ValueError("unsupported external KD method")

    task.trace["kd_baseline"] = diagnostics
    return native.scores(native.test)[0]


def run(task):
    method = task.method
    if method not in METHODS:
        raise ValueError("unsupported external KD method: " + method)
    required = {
        "temperature", "kd_weight", "warmup_epochs", "ramp_epochs",
        "hint_epochs", "dlink_temperature", "dlink_weight",
    }
    require(set(task.p) >= required, "external KD parameters are incomplete")
    teacher = _load_or_train_teacher(task)
    try:
        teacher_logits, teacher_features, teacher_test = _teacher_outputs(
            task, teacher, method
        )
    finally:
        del teacher
        if task.device.type == "cuda":
            torch.cuda.empty_cache()
    student_test = train_student(task, method, teacher_logits, teacher_features)
    return {task.names[0]: teacher_test, task.names[1]: student_test}
