"""DLink-adapted spectral feature loss used by external KD controls."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _spectrum(x):
    return torch.fft.fft(x.float(), dim=-2, norm="ortho")


def _phase(z, eps=1e-4):
    denominator = (z.real.square() + z.imag.square() + eps**2).sqrt()
    return torch.view_as_real(z) / denominator.unsqueeze(-1)


class LayerRouter(nn.Module):
    def __init__(self, layers, cue_dim=5, hidden=64, temperature=2.0):
        super().__init__()
        if layers < 2 or temperature <= 0:
            raise ValueError("DLink requires multiple layers and positive temperature")
        self.layers = layers
        self.cue_dim = cue_dim
        self.temperature = temperature
        self.input_norm = nn.LayerNorm(2 * cue_dim)
        self.conv = nn.Conv1d(2 * cue_dim, hidden, 1)
        self.bn = nn.BatchNorm1d(hidden)
        self.transformer = nn.TransformerEncoderLayer(
            hidden, 2, dim_feedforward=2 * hidden, dropout=0.0,
            activation="gelu", batch_first=True
        )
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, layers)

    def _compact(self, x):
        batch, steps, dim = x.shape
        return F.adaptive_avg_pool1d(
            x.reshape(batch * steps, 1, dim), self.cue_dim
        ).reshape(batch, steps, self.cue_dim)

    def forward(self, projected):
        magnitude = _spectrum(projected).abs()
        cues = self.input_norm(
            torch.cat((self._compact(projected), self._compact(magnitude)), dim=-1)
        )
        x = self.conv(cues.transpose(1, 2))
        if self.training and x.shape[0] * x.shape[-1] == 1:
            x = F.batch_norm(
                x, self.bn.running_mean, self.bn.running_var, self.bn.weight,
                self.bn.bias, training=False, momentum=self.bn.momentum,
                eps=self.bn.eps
            )
        else:
            x = self.bn(x)
        x = F.gelu(x).transpose(1, 2)
        x = self.norm(self.transformer(x)).mean(dim=1)
        return F.softmax(self.head(x) / self.temperature, dim=-1)


def spectral_prior(teacher, temperature=2.0, eps=1e-8):
    if temperature <= 0:
        raise ValueError("prior temperature must be positive")
    spectrum = _spectrum(teacher)
    energy = spectrum.abs().square().sum(dim=-1)
    probability = energy / (energy.sum(dim=-1, keepdim=True) + eps)
    concentration = probability.square().sum(dim=-1)
    return F.softmax(concentration / temperature, dim=-1)


class DLinkLoss(nn.Module):
    def __init__(self, student_dim, teacher_dim, layers, teacher_steps,
                 classes=2, spectral_weight=None, temperature=2.0):
        super().__init__()
        if min(student_dim, teacher_dim, teacher_steps) < 1 or layers < 2:
            raise ValueError("invalid DLink dimensions")
        if spectral_weight is None:
            if classes not in (2, 4):
                raise ValueError("specify spectral_weight for other class counts")
            spectral_weight = 0.2 if classes == 2 else 0.8
        if spectral_weight < 0 or temperature <= 0:
            raise ValueError("invalid DLink weights or temperature")
        self.teacher_dim = teacher_dim
        self.layers = layers
        self.teacher_steps = teacher_steps
        self.spectral_weight = spectral_weight
        self.temperature = temperature
        self.project = nn.Linear(student_dim, teacher_dim)
        self.router = LayerRouter(layers, temperature=temperature)

    def forward(self, student, teacher):
        if student.ndim != 3 or teacher.ndim != 4:
            raise ValueError("expected student [B,Ns,Ds], teacher [B,L,N,D]")
        if (
            teacher.shape[0] != student.shape[0]
            or tuple(teacher.shape[1:])
            != (self.layers, self.teacher_steps, self.teacher_dim)
        ):
            raise ValueError("DLink feature shapes disagree")
        teacher = teacher.detach().float()
        student = student.float()
        if student.shape[1] != self.teacher_steps:
            student = F.interpolate(
                student.transpose(1, 2), size=self.teacher_steps,
                mode="linear", align_corners=False
            ).transpose(1, 2)
        projected = self.project(student)
        weights = self.router(projected)
        prior = spectral_prior(teacher, self.temperature)
        target = torch.einsum("bl,blnd->bnd", weights, teacher)
        student_spectrum = _spectrum(projected)
        teacher_spectrum = _spectrum(target)
        magnitude = (student_spectrum.abs() - teacher_spectrum.abs()).square().mean()
        phase = (
            _phase(student_spectrum) - _phase(teacher_spectrum)
        ).square().sum(dim=-1).mean()
        routing_prior = (
            weights * (
                weights.clamp_min(1e-8).log() - prior.clamp_min(1e-8).log()
            )
        ).sum(dim=-1).mean()
        loss = self.spectral_weight * (magnitude + phase) + routing_prior
        return loss, {
            "magnitude": magnitude.detach(),
            "phase": phase.detach(),
            "prior": routing_prior.detach(),
            "weights": weights.detach(),
        }
