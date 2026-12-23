"""Class-wise window distillation and inference folding for student CAM heads."""
from __future__ import annotations

import copy
import math

import torch
from torch import nn
from torch.nn import functional as F


def reparameterize_student_cam(model, cam_head, architecture, alpha=0.5):
    """Fold an IFNet or EEGNet temporal average-feature classifier for inference."""
    if architecture not in ("ifnet", "eegnet"):
        raise ValueError("CAM folding supports only IFNet and EEGNet")
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be finite and in [0,1]")
    if any(module.training for module in model.modules()):
        raise ValueError("CAM folding requires model.eval()")
    if cam_head.architecture != architecture:
        raise ValueError("CAM architecture differs from student")
    name = "fc" if architecture == "ifnet" else "fc1"
    classifier, readout = getattr(model, name), cam_head.readout
    if (
        not isinstance(classifier, nn.Linear)
        or not isinstance(readout, nn.Conv1d)
        or readout.kernel_size != (1,)
        or readout.groups != 1
        or readout.out_channels != classifier.out_features
        or classifier.in_features % readout.in_channels
    ):
        raise ValueError("Incompatible native classifier / temporal readout")
    merged = copy.deepcopy(model, {id(cam_head): cam_head})
    for module in merged.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()
    target = getattr(merged, name)
    classes, channels = readout.out_channels, readout.in_channels
    steps = classifier.in_features // channels
    with torch.no_grad():
        weight = classifier.weight.detach()
        if architecture == "ifnet":
            weight = torch.renorm(weight, p=2, dim=0, maxnorm=classifier.max_norm)
            target.max_norm = float("inf")
        cam_weight = readout.weight.detach().to(weight).squeeze(-1)
        target.weight.copy_(
            (
                (1.0 - alpha) * weight.reshape(classes, channels, steps)
                + (alpha / steps) * cam_weight.unsqueeze(-1)
            ).reshape(classes, channels * steps)
        )
        if target.bias is None:
            if readout.bias is not None and alpha != 0:
                raise ValueError("Native classifier has no bias to fold CAM bias into")
        else:
            cam_bias = 0.0 if readout.bias is None else readout.bias.detach().to(target.bias)
            target.bias.copy_((1.0 - alpha) * classifier.bias.detach() + alpha * cam_bias)
    return merged.eval()


class WindowClassCAMKDLoss(nn.Module):
    """Entropy-weighted T-squared KL between corresponding class windows."""

    def __init__(self, temperature=4.0, target_steps=4, use_entropy_gate=True):
        super().__init__()
        if temperature <= 0 or target_steps < 1:
            raise ValueError("Invalid temperature or target_steps")
        self.temperature = float(temperature)
        self.target_steps = int(target_steps)
        self.use_entropy_gate = bool(use_entropy_gate)

    def forward(self, teacher_maps, student_maps, compute_diagnostics=True):
        if (
            teacher_maps.ndim != 3
            or student_maps.ndim != 3
            or teacher_maps.shape[:2] != student_maps.shape[:2]
            or student_maps.shape[1] < 2
        ):
            raise ValueError("Teacher and student maps need matching [B,K>=2,time] shapes")
        teacher = F.adaptive_avg_pool1d(teacher_maps.detach(), self.target_steps)
        student = F.adaptive_avg_pool1d(student_maps, self.target_steps)
        temperature = self.temperature
        target = F.softmax(teacher / temperature, dim=1)
        target_at_one = F.softmax(teacher, dim=1)
        entropy = -(target_at_one * target_at_one.clamp_min(1e-12).log()).sum(dim=1)
        gate = (
            (1.0 - entropy / math.log(student.shape[1])).clamp(0.0, 1.0)
            if self.use_entropy_gate
            else torch.ones_like(entropy)
        )
        log_student = F.log_softmax(student / temperature, dim=1)

        def divergence(values, weights):
            bins = F.kl_div(log_student, values, reduction="none").sum(dim=1) * temperature**2
            return (weights * bins).sum() / (weights.sum() + 1e-8), bins

        loss, bins = divergence(target, gate)
        if not compute_diagnostics:
            return loss, {}
        with torch.no_grad():
            real, _ = divergence(target, gate)
            shuffled, _ = divergence(target.roll(1, 0), gate.roll(1, 0))
            student_at_one = F.softmax(student.detach(), dim=1)
            student_entropy = -(student_at_one * student_at_one.clamp_min(1e-12).log()).sum(1)
            per_bin = (gate * bins.detach()).sum(0) / (gate.sum(0) + 1e-8)
            diagnostics = dict(
                real_loss=float(real),
                shuffled_loss=float(shuffled),
                mean_gate=float(gate.mean()),
                teacher_win_entropy=float(entropy.mean()),
                student_win_entropy=float(student_entropy.mean()),
                window_kl_per_bin=per_bin.cpu().tolist(),
            )
        return loss, diagnostics
