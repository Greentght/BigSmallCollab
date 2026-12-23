"""Detached trial-logit KD on the student's existing classifier only."""
from __future__ import annotations

import math
import torch
from torch import nn
from torch.nn import functional as F

from collab.weighted_kd import trial_weights, weighted_mean


class DirectFCKDLoss(nn.Module):
    def __init__(self, temperature=4.0, use_entropy_gate=False):
        super().__init__()
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError('temperature must be positive and finite')
        self.temperature = float(temperature)
        self.use_entropy_gate = bool(use_entropy_gate)

    def forward(self, student_logits, teacher_logits, sample_weight=None):
        if (student_logits.ndim != 2 or student_logits.shape != teacher_logits.shape
                or student_logits.shape[0] == 0 or student_logits.shape[1] < 2):
            raise ValueError('Matching nonempty [batch, classes>=2] logits required')
        teacher = teacher_logits.detach()
        t = self.temperature
        target = F.softmax(teacher / t, dim=1)
        per_trial = F.kl_div(F.log_softmax(student_logits / t, dim=1),
                             target, reduction='none').sum(1) * t ** 2
        p1 = F.softmax(teacher, dim=1)
        entropy = -(p1 * p1.clamp_min(1e-12).log()).sum(1)
        gate = ((1 - entropy / math.log(student_logits.shape[1])).clamp(0, 1)
                if self.use_entropy_gate else torch.ones_like(entropy))
        weights = trial_weights(sample_weight, per_trial)
        if weights is not None:
            loss = weighted_mean(per_trial, gate * weights)
        else:
            loss = ((gate * per_trial).sum() / (gate.sum() + 1e-8)
                    if self.use_entropy_gate else per_trial.mean())
        return loss, dict(mean_gate=float(gate.mean()), teacher_entropy=float(entropy.mean()))


def effective_kd_weight(epoch, kd_weight=.5, warmup_epochs=10, ramp_epochs=10):
    """Same one-based flat ramp as the retained WCC runner."""
    ramp = (float(epoch > warmup_epochs) if ramp_epochs <= 0 else
            min(1., max(0., (epoch - warmup_epochs) / float(ramp_epochs))))
    return kd_weight * ramp


def student_objective(main_ce, kd, effective_weight):
    # No zero-valued KD graph: exactly the native CE backward at weight zero.
    return main_ce if effective_weight == 0 else main_ce + effective_weight * kd


def gradient_probe(main, weighted_kd, model):
    """First trainable weight tensor; diagnostic calls do not accumulate .grad."""
    name, parameter = next((n, v) for n, v in model.named_parameters()
                           if v.requires_grad and v.ndim >= 2)
    a = torch.autograd.grad(main, parameter, retain_graph=True, allow_unused=True)[0]
    b = torch.autograd.grad(weighted_kd, parameter, retain_graph=True, allow_unused=True)[0]
    if a is None or b is None:
        raise ValueError('First student weight is absent from CE/KD gradient graph')
    a, b = a.detach().flatten(), b.detach().flatten()
    an, bn = float(a.norm()), float(b.norm())
    return dict(gradient_parameter=name, main_gradient_norm=an, kd_gradient_norm=bn,
                grad_cosine=float(F.cosine_similarity(a[None], b[None])[0]) if an > 0 and bn > 0 else None,
                kd_to_main_ratio=bn / an if an > 0 else None)
