"""Whole-segment KD and two-stage FitNets for the native student trainer."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from .native_core import Native
from .optimization import make_optimizer
from . import mi as fixed

METHODS = ("vanilla_kd", "logit_std", "fitnets", "dlink")


def standardize_logits(z):
    # PyTorch's default sample standard deviation, matching the cited implementation.
    return (z - z.mean(dim=1, keepdim=True)) / (z.std(dim=1, correction=1, keepdim=True) + 1e-7)


def kd_loss(student, teacher, temperature, standardized=False):
    if standardized:
        student = standardize_logits(student)
        teacher = standardize_logits(teacher.detach())
    else:
        teacher = teacher.detach()
    tau = temperature
    return F.kl_div(
        F.log_softmax(student / tau, dim=1),
        F.softmax(teacher / tau, dim=1),
        reduction="batchmean",
    ) * tau**2


def weight_at(epoch, p):
    return p["kd_weight"] * min(1.0, max(0.0, (epoch - p["warmup_epochs"]) / p["ramp_epochs"]))


def align_hint(student, teacher, projector):
    # Features are [batch, tokens, channels]. Project channels and align token axes.
    projected = projector(student).transpose(1, 2)
    projected = F.adaptive_avg_pool1d(projected, teacher.shape[1]).transpose(1, 2)
    return F.mse_loss(projected, teacher.detach())


def train_student(task, method, teacher_logits, teacher_features=None):
    from .kd3_features import student_feature_tap

    if method not in METHODS:
        raise ValueError("Unknown baseline method")
    n = Native(task, task.names[1])
    p = task.p
    total, hint_epochs = n.epochs, p["hint_epochs"]
    if not 0 < hint_epochs < total:
        raise ValueError("Invalid FitNets budget")
    if teacher_logits.shape != (len(task.y), task.classes):
        raise ValueError("Teacher calibration logits do not match student labels")
    teacher_logits = teacher_logits.detach().to(task.device)
    diagnostics = {"method": method, "temperature": p["temperature"], "weight": p["kd_weight"]}
    student_trace = {}
    if method in ("fitnets", "dlink"):
        if teacher_features is None or teacher_features.ndim != 4:
            raise ValueError("Teacher features must be [N,L,tokens,channels]")
        teacher_features = teacher_features.detach().to(task.device)
        if len(teacher_features) != len(task.y):
            raise ValueError("Teacher feature rows do not match calibration trials")
        with student_feature_tap(n.net, n.name) as tap:
            n.scores(n.train[:n.batch])
            sample = tap.take(min(n.batch, len(n.train)))
            if sample.ndim != 3:
                raise ValueError("Student feature must be [B,tokens,channels]")
            with torch.random.fork_rng(devices=[task.device.index] if task.device.type == "cuda" else []):
                torch.manual_seed(task.seed + 910007)
                if method == "fitnets":
                    extra = nn.Linear(sample.shape[-1], teacher_features.shape[-1]).to(task.device)
                else:
                    from .dlink import DLinkLoss
                    extra = DLinkLoss(
                        student_dim=sample.shape[-1],
                        teacher_dim=teacher_features.shape[-1],
                        layers=teacher_features.shape[1],
                        teacher_steps=teacher_features.shape[2],
                        classes=task.classes, spectral_weight=p["dlink_weight"],
                        temperature=p["dlink_temperature"],
                    ).to(task.device)
            if method == "fitnets":
                hint = teacher_features[:, -2 if teacher_features.shape[1] > 1 else -1]
                n.attach(extra.parameters(), n.cfg["lr"])
                n.opt.param_groups[-1]["weight_decay"] = n.cfg["weight_decay"]
                hint_losses = []
                n.epochs = hint_epochs
                for epoch in range(1, hint_epochs + 1):
                    values = []
                    def hint_objective(idx, z, ce):
                        feat = tap.take(len(idx))
                        loss = align_hint(feat, hint[idx], extra)
                        values.append(float(loss.detach()))
                        return loss
                    n.epoch(epoch, hint_objective)
                    hint_losses.append(sum(values) / len(values))
                diagnostics.update(
                    hint_epochs=hint_epochs, hint_layer=-2 if teacher_features.shape[1] > 1 else -1,
                    hint_mse_first=hint_losses[0], hint_mse_last=hint_losses[-1],
                    projector_sha256=fixed.state_hash(extra),
                )
                # Remove the temporary regressor and restart optimizer/scheduler for full KD.
                n.opt = make_optimizer(n.net.parameters(), n.cfg, lr=n.cfg["lr"],
                                       weight_decay=n.cfg["weight_decay"], named_parameters=n.net.named_parameters())
                n.epochs = total - hint_epochs
                for epoch in range(1, n.epochs + 1):
                    def full_objective(idx, z, ce):
                        return ce + weight_at(epoch, p) * kd_loss(z, teacher_logits[idx], p["temperature"])
                    n.epoch(epoch, full_objective)
            else:
                n.attach(extra.parameters(), n.cfg["lr"])
                n.opt.param_groups[-1]["weight_decay"] = n.cfg["weight_decay"]
                losses = []
                for epoch in range(1, n.epochs + 1):
                    values = []
                    def link_objective(idx, z, ce):
                        feat = tap.take(len(idx))
                        loss, info = extra(feat, teacher_features[idx])
                        values.append(float(loss.detach()))
                        return ce + loss
                    n.epoch(epoch, link_objective)
                    losses.append(sum(values) / len(values))
                diagnostics.update(dlink_loss_first=losses[0], dlink_loss_last=losses[-1],
                                   dlink_sha256=fixed.state_hash(extra))
    else:
        kd_values, grad_values = [], []
        for epoch in range(1, n.epochs + 1):
            values = []
            def objective(idx, z, ce):
                kd = kd_loss(z, teacher_logits[idx], p["temperature"], standardized=method == "logit_std")
                values.append(float(kd.detach()))
                if len(values) == 1:
                    grad = torch.autograd.grad(kd, z, retain_graph=True)[0]
                    grad_values.append(float(grad.norm().detach()))
                return ce + weight_at(epoch, p) * kd
            n.epoch(epoch, objective)
            kd_values.append(sum(values) / len(values))
        diagnostics.update(kd_first=kd_values[0], kd_last=kd_values[-1],
                           kd_logit_grad_norm_first=grad_values[0],
                           kd_logit_grad_norm_last=grad_values[-1])
    student_trace.update(diagnostics)
    task.trace["baseline"] = student_trace
    return n.scores(n.test)[0]
