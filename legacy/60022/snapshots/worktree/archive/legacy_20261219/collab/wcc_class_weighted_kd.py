"""Class-weighted WCC and Direct-FC KD losses (isolated from historical frozen losses).

When ``sample_weight`` is None, every calculation is mathematically and numerically
identical to ``collab.window_class_cam_kd.WindowClassCAMKDLoss`` and
``collab.direct_fc_kd.DirectFCKDLoss``. When ``sample_weight`` (shape ``[B]``) is
supplied — e.g. inverse-frequency calibration class weights ``class_weights[y]``
for imbalanced P300 — each trial's KD contribution is weighted by
``sample_weight[i] * gate[i, t]`` and normalized by ``sum(sample_weight * gate)``,
matching PyTorch's class-weighted ``F.cross_entropy(..., weight=weight)`` prior balance.
"""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

TARGET_MODES = ("window_cam_kd", "trial_to_window_kd", "shuffled_window_kd", "uniform_smooth")


class ClassWeightedWindowClassCAMKDLoss(nn.Module):
    """T^2 class-axis KL per temporal window with entropy gating and optional trial weights."""

    def __init__(
        self,
        temperature: float = 4.0,
        target_steps: int = 4,
        use_entropy_gate: bool = True,
        target_mode: str = "window_cam_kd",
    ):
        super().__init__()
        if temperature <= 0 or target_steps < 1 or target_mode not in TARGET_MODES:
            raise ValueError("Invalid temperature, target_steps or target_mode")
        self.temperature = float(temperature)
        self.target_steps = int(target_steps)
        self.use_entropy_gate = bool(use_entropy_gate)
        self.target_mode = target_mode

    def forward(
        self,
        teacher_maps: torch.Tensor | None,
        student_maps: torch.Tensor,
        teacher_logits: torch.Tensor | None = None,
        target_mode: str | None = None,
        compute_diagnostics: bool = True,
        sample_weight: torch.Tensor | None = None,
    ):
        mode = self.target_mode if target_mode is None else target_mode
        if mode not in TARGET_MODES:
            raise ValueError("Unknown target mode: " + str(mode))
        if student_maps.ndim != 3 or student_maps.shape[1] < 2:
            raise ValueError("Student maps must be [B,K>=2,time]")

        s4 = F.adaptive_avg_pool1d(student_maps, self.target_steps)
        if mode == "uniform_smooth":
            t4 = torch.zeros_like(s4).detach()
        elif mode == "trial_to_window_kd":
            if teacher_logits is None or teacher_logits.shape != s4.shape[:2]:
                raise ValueError("Trial broadcast requires teacher main logits [B,K]")
            t4 = teacher_logits.detach().unsqueeze(-1).expand_as(s4)
        else:
            if teacher_maps is None or teacher_maps.ndim != 3 or teacher_maps.shape[:2] != s4.shape[:2]:
                raise ValueError("Teacher maps must have matching [B,K,time]")
            t4 = F.adaptive_avg_pool1d(teacher_maps.detach(), self.target_steps)

        temp = self.temperature
        p = F.softmax(t4 / temp, dim=1)
        p1 = F.softmax(t4, dim=1)
        entropy = -(p1 * p1.clamp_min(1e-12).log()).sum(dim=1)
        gate = (
            (1.0 - entropy / math.log(s4.shape[1])).clamp(0.0, 1.0)
            if self.use_entropy_gate and mode != "uniform_smooth"
            else torch.ones_like(entropy)
        )
        if sample_weight is not None:
            sw = sample_weight.detach().to(device=gate.device, dtype=gate.dtype)
            if sw.ndim != 1 or sw.shape[0] != gate.shape[0] or (sw < 0).any():
                raise ValueError(f"Expected non-negative 1-D sample_weight [B], got {tuple(sw.shape)}")
            eff_weights = gate * sw[:, None]
        else:
            eff_weights = gate

        log_s = F.log_softmax(s4 / temp, dim=1)

        def divergence(target: torch.Tensor, weights: torch.Tensor):
            bins = F.kl_div(log_s, target, reduction="none").sum(dim=1) * (temp ** 2)
            return (weights * bins).sum() / (weights.sum() + 1e-8), bins

        if mode == "shuffled_window_kd":
            loss, bins = divergence(p.roll(1, 0), eff_weights.roll(1, 0))
        else:
            loss, bins = divergence(p, eff_weights)

        if not compute_diagnostics:
            return loss, {}

        with torch.no_grad():
            real, _ = divergence(p, eff_weights)
            shuffled, _ = divergence(p.roll(1, 0), eff_weights.roll(1, 0))
            student_p1 = F.softmax(s4.detach(), dim=1)
            student_entropy = -(student_p1 * student_p1.clamp_min(1e-12).log()).sum(1)
            actual_weights = eff_weights.roll(1, 0) if mode == "shuffled_window_kd" else eff_weights
            per_bin = (actual_weights * bins.detach()).sum(0) / (actual_weights.sum(0) + 1e-8)
            diag = dict(
                real_loss=float(real),
                shuffled_loss=float(shuffled),
                mean_gate=float(gate.mean()),
                mean_effective_weight=float(eff_weights.mean()),
                teacher_win_entropy=float(entropy.mean()),
                student_win_entropy=float(student_entropy.mean()),
                window_kl_per_bin=per_bin.cpu().tolist(),
            )
        return loss, diag


class ClassWeightedDirectFCKDLoss(nn.Module):
    """Trial-logit KD with entropy gating and optional per-trial class weights."""

    def __init__(self, temperature: float = 4.0, use_entropy_gate: bool = False):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError("temperature must be positive and finite")
        self.temperature = float(temperature)
        self.use_entropy_gate = bool(use_entropy_gate)

    def forward(
        self,
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        sample_weight: torch.Tensor | None = None,
    ):
        if (
            student_logits.ndim != 2
            or student_logits.shape != teacher_logits.shape
            or student_logits.shape[0] == 0
            or student_logits.shape[1] < 2
        ):
            raise ValueError("Matching nonempty [batch, classes>=2] logits required")
        teacher = teacher_logits.detach()
        t = self.temperature
        target = F.softmax(teacher / t, dim=1)
        per_trial = F.kl_div(
            F.log_softmax(student_logits / t, dim=1), target, reduction="none"
        ).sum(1) * (t ** 2)
        p1 = F.softmax(teacher, dim=1)
        entropy = -(p1 * p1.clamp_min(1e-12).log()).sum(1)
        gate = (
            (1.0 - entropy / math.log(student_logits.shape[1])).clamp(0.0, 1.0)
            if self.use_entropy_gate
            else torch.ones_like(entropy)
        )
        if sample_weight is not None:
            sw = sample_weight.detach().to(device=gate.device, dtype=gate.dtype)
            if sw.ndim != 1 or sw.shape[0] != gate.shape[0] or (sw < 0).any():
                raise ValueError(f"Expected non-negative 1-D sample_weight [B], got {tuple(sw.shape)}")
            eff_weights = gate * sw
            loss = (eff_weights * per_trial).sum() / (eff_weights.sum() + 1e-8)
        else:
            eff_weights = gate
            loss = (
                (gate * per_trial).sum() / (gate.sum() + 1e-8)
                if self.use_entropy_gate
                else per_trial.mean()
            )
        return loss, dict(
            mean_gate=float(gate.mean()),
            mean_effective_weight=float(eff_weights.mean()),
            teacher_entropy=float(entropy.mean()),
        )
