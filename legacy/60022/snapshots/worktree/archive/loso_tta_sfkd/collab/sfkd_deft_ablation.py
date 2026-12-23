"""Matched 3-FM DEFT disentanglement ablation and pure-logit SFKD helpers."""
from __future__ import annotations

import hashlib
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from collab.sfkd_deft import (
    DeftAdapter,
    UnlabeledAdapt,
    center_logits,
    deft_losses,
    sfkd_loss as reverse_kl_loss,
)

DEFT_WEIGHTS = dict(cls=1.0, tvar=0.1, scon=0.1, rec=1.0)


class FrozenLinearHead(nn.Module):
    """Minimal frozen-token linear baseline: temporal mean -> flatten -> Linear."""

    def __init__(self, channels: int, width: int, classes: int = 2):
        super().__init__()
        self.channels = int(channels)
        self.width = int(width)
        self.classifier = nn.Linear(self.channels * self.width, classes)

    def forward(self, z: torch.Tensor):
        if z.ndim != 4 or z.shape[1] != self.channels or z.shape[-1] != self.width:
            raise ValueError(f"expected [N,{self.channels},T,{self.width}], got {tuple(z.shape)}")
        feature = z.mean(dim=2).flatten(1)
        return feature, self.classifier(feature)


class FrozenResidualHead(nn.Module):
    """Capacity-matched no-DEFT control: identical content residual MLP, L_cls only.

    Has the exact same content_projection residual bottleneck and classifier
    architecture as DeftAdapter, but NO style branch, NO gated style subtraction,
    and NO temporal-variance / subject-contrastive / reconstruction losses.
    """

    def __init__(self, channels: int, width: int, hidden: int = 32, classes: int = 2):
        super().__init__()
        self.channels = int(channels)
        self.width = int(width)
        self.content_projection = nn.Sequential(
            nn.LayerNorm(self.width),
            nn.Linear(self.width, hidden),
            nn.GELU(),
            nn.Linear(hidden, self.width),
        )
        self.classifier = nn.Linear(self.channels * self.width, classes)

    def forward(self, z: torch.Tensor):
        if z.ndim != 4 or z.shape[1] != self.channels or z.shape[-1] != self.width:
            raise ValueError(f"expected [N,{self.channels},T,{self.width}], got {tuple(z.shape)}")
        content = z + self.content_projection(z)
        feature = content.mean(dim=2).flatten(1)
        return feature, self.classifier(feature)


def forward_kl_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor, temperature: float = 2.0) -> torch.Tensor:
    """Standard KD Forward KL: T^2 * KL(p_teacher || p_student).

    Teacher targets are always detached; no target labels enter this loss.
    """
    if temperature <= 0 or student_logits.shape != teacher_logits.shape:
        raise ValueError("positive temperature and matching logits required")
    log_s = F.log_softmax(student_logits / temperature, dim=-1)
    log_t = F.log_softmax(teacher_logits.detach() / temperature, dim=-1)
    p_t = log_t.exp()
    return (temperature ** 2) * (p_t * (log_t - log_s)).sum(dim=-1).mean()


def kl_distill_loss(student_logits: torch.Tensor, teacher_logits: torch.Tensor,
                    kl_mode: str = "forward", temperature: float = 2.0) -> torch.Tensor:
    if kl_mode == "forward":
        return forward_kl_loss(student_logits, teacher_logits, temperature=temperature)
    if kl_mode == "reverse":
        return reverse_kl_loss(student_logits, teacher_logits, temperature=temperature)
    raise ValueError(f"unsupported kl_mode: {kl_mode!r}")


def train_student_sfkd(model: nn.Module, adapt: UnlabeledAdapt, teacher_logits: torch.Tensor, *,
                       kl_mode: str, epochs: int, batch_size: int, lr: float,
                       weight_decay: float, seed: int, temperature: float = 2.0):
    """Pure-logit target-only SFKD training loop with matched RNG and strict privacy boundary."""
    adapt.validate()
    if teacher_logits.shape != (len(adapt.x), 2) or not torch.isfinite(teacher_logits).all():
        raise ValueError("aligned finite binary teacher targets required")
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    shuffle = torch.Generator().manual_seed(seed)
    history = []
    for epoch in range(epochs):
        model.train()
        order = torch.randperm(len(adapt.x), generator=shuffle)
        total = 0.0
        for idx in order.split(batch_size):
            idx = idx.to(adapt.x.device)
            optimizer.zero_grad(set_to_none=True)
            logits = model(adapt.x[idx], return_features=True)[1]
            loss = kl_distill_loss(logits, teacher_logits[idx], kl_mode=kl_mode, temperature=temperature)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += float(loss.detach()) * len(idx)
        schedule.step()
        history.append(total / len(adapt.x))
    return dict(final_kl=float(history[-1]), epoch1_kl=float(history[0]))


__all__ = [
    "DEFT_WEIGHTS",
    "DeftAdapter",
    "FrozenLinearHead",
    "FrozenResidualHead",
    "UnlabeledAdapt",
    "center_logits",
    "deft_losses",
    "forward_kl_loss",
    "reverse_kl_loss",
    "kl_distill_loss",
    "train_student_sfkd",
]
