"""DLink-adapted spectral loss for a fixed native student.

Based on Wang et al., arXiv:2604.15016, Eqs. 6–19 and Table C3.
The native classifier remains unchanged. A training-only projection maps
native intermediate features to the teacher layout. Unlike the paper's
project-then-compress student this projection is not on the inference path.
FFT uses orthonormal normalization and elementwise mean reductions.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def _spectrum(x):
    # FFT over ordered latent time, independently for each feature.
    return torch.fft.fft(x.float(), dim=-2, norm="ortho")


def _phase(z, eps=1e-4):
    # Smooth unit-complex encoding avoids undefined angle gradients at zero.
    denominator = (z.real.square() + z.imag.square() + eps ** 2).sqrt()
    return torch.view_as_real(z) / denominator.unsqueeze(-1)


class LayerRouter(nn.Module):
    """Input-conditioned router following the components of Table C3."""
    def __init__(self, layers, cue_dim=5, hidden=64, temperature=2.0):
        super().__init__()
        if layers < 2 or temperature <= 0:
            raise ValueError("DLink requires multiple layers and positive temperature")
        self.layers, self.cue_dim, self.temperature = layers, cue_dim, temperature
        self.input_norm = nn.LayerNorm(2 * cue_dim)
        self.conv = nn.Conv1d(2 * cue_dim, hidden, 1)
        self.bn = nn.BatchNorm1d(hidden)
        self.transformer = nn.TransformerEncoderLayer(
            hidden, 2, dim_feedforward=2 * hidden, dropout=0.0,
            activation="gelu", batch_first=True)
        self.norm = nn.LayerNorm(hidden)
        self.head = nn.Linear(hidden, layers)

    def _compact(self, x):
        b, n, d = x.shape
        return F.adaptive_avg_pool1d(x.reshape(b * n, 1, d), self.cue_dim).reshape(b, n, self.cue_dim)

    def forward(self, projected):
        magnitude = _spectrum(projected).abs()
        cues = self.input_norm(torch.cat((self._compact(projected), self._compact(magnitude)), dim=-1))
        x = self.conv(cues.transpose(1, 2))
        if self.training and x.shape[0] * x.shape[-1] == 1:
            # A singleton batch and one latent position cannot estimate variance.
            x = F.batch_norm(x, self.bn.running_mean, self.bn.running_var,
                             self.bn.weight, self.bn.bias, training=False,
                             momentum=self.bn.momentum, eps=self.bn.eps)
        else:
            x = self.bn(x)
        x = F.gelu(x).transpose(1, 2)
        x = self.norm(self.transformer(x)).mean(dim=1)
        return F.softmax(self.head(x) / self.temperature, dim=-1)


def spectral_prior(teacher, temperature=2.0, eps=1e-8):
    if temperature <= 0:
        raise ValueError("Prior temperature must be positive")
    # [B,L,N,D] -> energy over N, summed across D.
    z = _spectrum(teacher)
    energy = z.abs().square().sum(dim=-1)
    prob = energy / (energy.sum(dim=-1, keepdim=True) + eps)
    concentration = prob.square().sum(dim=-1)
    return F.softmax(concentration / temperature, dim=-1)


class DLinkLoss(nn.Module):
    """Return spectral + prior loss and detached diagnostics. Add native CE outside."""
    def __init__(self, student_dim, teacher_dim, layers, teacher_steps,
                 classes=2, spectral_weight=None, temperature=2.0):
        super().__init__()
        if min(student_dim, teacher_dim, teacher_steps) < 1 or layers < 2:
            raise ValueError("Invalid DLink dimensions")
        if spectral_weight is None:
            if classes not in (2, 4):
                raise ValueError("Specify spectral_weight for other class counts")
            spectral_weight = 0.2 if classes == 2 else 0.8
        if spectral_weight < 0 or temperature <= 0:
            raise ValueError("Invalid DLink weights or temperature")
        self.teacher_dim, self.layers, self.teacher_steps = teacher_dim, layers, teacher_steps
        self.spectral_weight, self.temperature = spectral_weight, temperature
        self.project = nn.Linear(student_dim, teacher_dim)
        self.router = LayerRouter(layers, temperature=temperature)

    def forward(self, student, teacher):
        if student.ndim != 3 or teacher.ndim != 4:
            raise ValueError("Expected student [B,Ns,Ds], teacher [B,L,N,D]")
        if (teacher.shape[0] != student.shape[0] or
                tuple(teacher.shape[1:]) != (self.layers, self.teacher_steps, self.teacher_dim)):
            raise ValueError("DLink feature shapes disagree")
        teacher = teacher.detach().float()
        student = student.float()
        if student.shape[1] != self.teacher_steps:
            student = F.interpolate(student.transpose(1, 2), size=self.teacher_steps,
                                    mode="linear", align_corners=False).transpose(1, 2)
        projected = self.project(student)
        w = self.router(projected)
        q = spectral_prior(teacher, self.temperature)
        target = torch.einsum("bl,blnd->bnd", w, teacher)
        zs, zt = _spectrum(projected), _spectrum(target)
        mag = (zs.abs() - zt.abs()).square().mean()
        phase = (_phase(zs) - _phase(zt)).square().sum(dim=-1).mean()
        prior = (w * (w.clamp_min(1e-8).log() - q.clamp_min(1e-8).log())).sum(dim=-1).mean()
        loss = self.spectral_weight * (mag + phase) + prior
        return loss, {"magnitude": mag.detach(), "phase": phase.detach(),
                      "prior": prior.detach(), "weights": w.detach()}
