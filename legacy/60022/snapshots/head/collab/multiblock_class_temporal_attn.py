"""Multi-Block Class-Specific Temporal Attention Transfer (MB-CTA).

Addresses the gradient-conflict failure observed in unsupervised MBTA by
computing *class-specific* temporal attention maps (CAM-style) across multiple
Transformer blocks of the large EEG teacher, using detached per-block linear
CAM readouts so the teacher backbone remains 100% untouched on its CE trajectory.

Student learning modes:
- ``native_logit_cam`` (default, zero extra student parameters / zero auxiliary CE):
  Decomposes the student's own real linear classifier logits along the time axis
  (exact additive decomposition of IFNet ``fc``, EEGNet ``fc1``, ADFCNN ``classifier``),
  scaled to match mean-pooled CAM logit scale, and aligns per-class temporal
  attention distributions via KL divergence.
- ``student_cam_head``: Aligns an auxiliary ``TemporalCAM`` head's per-class
  temporal maps to the teacher's multi-block class temporal attention (requires
  a matched ``cam_only`` control to measure incremental teacher transfer).
"""
from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from collab.multiblock_temporal_attn import (
    TEACHER_BLOCKS,
    TeacherBlockCapture,
    block_weights,
)


def _teacher_block_to_bdt(x: Tensor, architecture: str, preserve_spatial: bool = True) -> Tensor:
    """Convert canonical teacher block ``[B, S, T, D]`` to ``[B, C_in, T]``."""
    b, s, t, d = x.shape
    if architecture == 'cbramod' and preserve_spatial:
        return x.permute(0, 1, 3, 2).reshape(b, s * d, t)
    return x.mean(dim=1).transpose(1, 2)


class DetachedMultiBlockCAMProbes(nn.Module):
    """Detached per-block 1x1 temporal CAM readouts for a large teacher model.

    Each block receives a lightweight ``Conv1d(C_in, K, 1)`` readout trained
    strictly on ``block_output.detach()`` with trial-level label CE on the
    time-averaged logits ``maps.mean(-1)``. The teacher backbone receives zero
    gradients from these probes.
    """

    def __init__(
        self,
        teacher: nn.Module,
        architecture: str,
        num_classes: int,
        in_channels: int = 0,
        blocks: Sequence[str] | None = None,
        preserve_spatial: bool = True,
        seed: int | None = None,
    ):
        super().__init__()
        self.architecture = architecture
        self.num_classes = int(num_classes)
        self.preserve_spatial = bool(preserve_spatial)
        self.capture = TeacherBlockCapture(teacher, architecture, blocks=blocks)
        num_blocks = len(self.capture.paths)

        if architecture == 'cbramod':
            if self.preserve_spatial:
                if in_channels < 1:
                    raise ValueError('CBraMod preserve_spatial requires positive in_channels')
                feat_dim = int(in_channels) * 200
            else:
                feat_dim = 200
        elif architecture == 'mirepnet':
            feat_dim = int(teacher.clshead.in_features)
        elif architecture == 'neurogpt':
            feat_dim = 40
        else:
            raise ValueError(f'Unsupported teacher architecture for MB-CTA: {architecture}')

        if seed is not None:
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed)
                self.readouts = nn.ModuleList(
                    [nn.Conv1d(feat_dim, self.num_classes, kernel_size=1) for _ in range(num_blocks)]
                )
        else:
            self.readouts = nn.ModuleList(
                [nn.Conv1d(feat_dim, self.num_classes, kernel_size=1) for _ in range(num_blocks)]
            )

    def take_detached_maps(self, batch: int) -> tuple[list[Tensor], list[Tensor]]:
        """Return per-block ``logits [B, K]`` and ``maps [B, K, T]`` on detached blocks."""
        blocks = self.capture.take(batch)
        logits_list, maps_list = [], []
        for blk, readout in zip(blocks, self.readouts):
            feat = _teacher_block_to_bdt(blk.detach(), self.architecture, self.preserve_spatial)
            maps = readout(feat)  # [B, K, T]
            logits_list.append(maps.mean(dim=-1))
            maps_list.append(maps)
        return logits_list, maps_list

    def probe_loss(self, logits_list: Sequence[Tensor], labels: Tensor) -> tuple[Tensor, list[float]]:
        losses = [F.cross_entropy(z, labels) for z in logits_list]
        accs = [float((z.detach().argmax(dim=-1) == labels).float().mean()) for z in logits_list]
        return torch.stack(losses).mean(), accs

    def close(self) -> None:
        self.capture.close()


class NativeStudentLogitCAM:
    """Exact per-time-step class logit decomposition of a student's own classifier.

    Adds ZERO parameters and ZERO auxiliary CE to the student. The output maps
    ``[B, K, T]`` are scaled by ``T`` so ``maps.mean(-1) + bias == logits``,
    matching the exact logit scale of mean-pooled teacher CAM maps.
    """

    def __init__(self, model: nn.Module, architecture: str):
        self.model = model
        self.architecture = architecture
        self.values: dict[int, Tensor] = {}
        self.handles = []
        modules = dict(model.named_modules())
        if architecture == 'ifnet':
            paths = ('stem.power',)
        elif architecture == 'eegnet':
            paths = ('pooling3',)
        elif architecture == 'adfcnn':
            paths = ('backbone.spatial_1', 'backbone.spatial_2', 'backbone')
        else:
            raise ValueError(f'Unsupported student architecture for NativeStudentLogitCAM: {architecture}')
        for idx, path in enumerate(paths):
            if path not in modules:
                raise KeyError(f'Module path not found for {architecture}: {path}')
            self.handles.append(modules[path].register_forward_hook(self._make_hook(idx)))

    def _make_hook(self, idx: int):
        def hook(_module, _inputs, output):
            self.values[idx] = output
        return hook

    def clear(self) -> None:
        self.values.clear()

    def take_class_maps(self, batch: int) -> Tensor:
        """Return mean-scaled native per-class temporal maps ``[B, K, T]``."""
        if self.architecture == 'ifnet':
            feat = self.values[0]  # [B, D=64, T=8]
            self.clear()
            if feat.ndim != 3 or feat.shape[0] != batch:
                raise ValueError(f'Unexpected IFNet stem.power shape {tuple(feat.shape)}')
            d, t = feat.shape[1], feat.shape[2]
            w = self.model.fc.weight.reshape(self.model.num_classes, d, t)
            # Exact additive contribution per time patch, multiplied by T to match mean-CAM scale.
            return torch.einsum('bdt,kdt->bkt', feat, w) * float(t)

        if self.architecture == 'eegnet':
            feat = self.values[0]  # [B, D=16, 1, T=31]
            self.clear()
            if feat.ndim != 4 or feat.shape[0] != batch or feat.shape[2] != 1:
                raise ValueError(f'Unexpected EEGNet pooling3 shape {tuple(feat.shape)}')
            feat3 = feat.squeeze(2)  # [B, D, T]
            d, t = feat3.shape[1], feat3.shape[2]
            w = self.model.fc1.weight.reshape(self.model.num_classes, d, t)
            return torch.einsum('bdt,kdt->bkt', feat3, w) * float(t)

        if self.architecture == 'adfcnn':
            b1, b2, fused = self.values[0], self.values[1], self.values[2]
            self.clear()
            w1, w2 = b1.shape[-1], b2.shape[-1]
            if fused.shape[-1] != w1 + w2:
                raise ValueError(f'ADFCNN fused width {fused.shape[-1]} != {w1} + {w2}')
            conv_w = self.model.classifier[0].weight.squeeze(2)  # [K, F2, w1+w2]
            feat3 = fused.squeeze(2)  # [B, F2, w1+w2]
            contrib1 = torch.einsum('bdt,kdt->bkt', feat3[..., :w1], conv_w[..., :w1]) * float(w1)
            contrib2 = torch.einsum('bdt,kdt->bkt', feat3[..., w1:], conv_w[..., w1:]) * float(w2)
            target_t = min(w1, w2)
            return (
                F.adaptive_avg_pool1d(contrib1, target_t)
                + F.adaptive_avg_pool1d(contrib2, target_t)
            )

        raise ValueError(self.architecture)

    def close(self) -> None:
        for h in self.handles:
            h.remove()
        self.handles.clear()
        self.clear()


def _pool_maps(maps: Tensor, steps: int) -> Tensor:
    if maps.shape[-1] == steps:
        return maps
    return F.adaptive_avg_pool1d(maps, steps)


def aggregate_teacher_class_attention(
    teacher_maps_list: Sequence[Tensor],
    target_steps: int,
    temperature: float = 1.0,
    block_weighting: str = 'uniform',
) -> tuple[Tensor, Tensor]:
    """Aggregate per-block ``[B, K, T]`` maps into class-specific temporal attention ``[B, K, M]``."""
    if not teacher_maps_list:
        raise ValueError('teacher_maps_list cannot be empty')
    ref = teacher_maps_list[0]
    w = block_weights(len(teacher_maps_list), block_weighting, ref.device, ref.dtype)
    pooled = torch.stack([_pool_maps(m, target_steps) for m in teacher_maps_list], dim=0)  # [L, B, K, M]
    agg = torch.tensordot(w, pooled, dims=([0], [0]))  # [B, K, M]
    attn = F.softmax(agg / temperature, dim=-1)
    return attn, agg


def _class_temporal_kl(target_prob: Tensor, student_log_prob: Tensor, temperature: float) -> Tensor:
    target_log = target_prob.clamp_min(1e-12).log()
    return (target_prob * (target_log - student_log_prob)).sum(dim=-1).mean() * (temperature ** 2)


def _class_temporal_corr(a: Tensor, b: Tensor) -> float:
    va = a - a.mean(dim=-1, keepdim=True)
    vb = b - b.mean(dim=-1, keepdim=True)
    denom = (va.norm(dim=-1) * vb.norm(dim=-1)).clamp_min(1e-12)
    return float(((va * vb).sum(dim=-1) / denom).mean())


class MultiBlockClassTemporalAttentionLoss(nn.Module):
    """Class-specific multi-block temporal attention KL loss + mechanism diagnostics."""

    def __init__(
        self,
        temperature: float = 1.0,
        block_weighting: str = 'uniform',
        target_steps: int | None = None,
        target_class_only: bool = False,
    ):
        super().__init__()
        if temperature <= 0:
            raise ValueError(f'temperature must be positive, got {temperature}')
        self.temperature = float(temperature)
        self.block_weighting = block_weighting
        self.target_steps = target_steps
        self.target_class_only = bool(target_class_only)

    def forward(
        self,
        teacher_maps_list: Sequence[Tensor],
        student_maps: Tensor,
        labels: Tensor | None = None,
        compute_diagnostics: bool = True,
    ) -> tuple[Tensor, dict]:
        t_teacher = min(m.shape[-1] for m in teacher_maps_list)
        t_student = student_maps.shape[-1]
        max_common = min(t_teacher, t_student)
        steps = max_common if self.target_steps is None else min(int(self.target_steps), max_common)
        if steps < 2:
            raise ValueError(f'Class temporal attention needs >= 2 time steps, got {steps}')

        detached_teacher = [m.detach() for m in teacher_maps_list]
        target_prob, teacher_raw = aggregate_teacher_class_attention(
            detached_teacher,
            target_steps=steps,
            temperature=self.temperature,
            block_weighting=self.block_weighting,
        )
        student_raw = _pool_maps(student_maps, steps)
        student_log_p = F.log_softmax(student_raw / self.temperature, dim=-1)
        student_prob = student_log_p.exp()

        if self.target_class_only:
            if labels is None:
                raise ValueError('target_class_only=True requires ground-truth labels')
            idx = labels.view(-1, 1, 1).expand(-1, 1, steps)
            tp = target_prob.gather(1, idx)
            slp = student_log_p.gather(1, idx)
            tr = teacher_raw.gather(1, idx)
            sr = student_raw.gather(1, idx)
            sp = student_prob.gather(1, idx)
        else:
            tp, slp, tr, sr, sp = target_prob, student_log_p, teacher_raw, student_raw, student_prob

        loss = _class_temporal_kl(tp, slp, self.temperature)
        diag: dict = {
            'matched_time_steps': steps,
            'real_loss': float(loss.detach()),
            'teacher_entropy': float(-(tp.detach() * tp.detach().clamp_min(1e-12).log()).sum(-1).mean()),
            'student_entropy': float(-(sp.detach() * sp.detach().clamp_min(1e-12).log()).sum(-1).mean()),
        }
        if compute_diagnostics:
            with torch.no_grad():
                diag['sample_shuffled_loss'] = (
                    float(_class_temporal_kl(tp.roll(1, dims=0), slp, self.temperature))
                    if tp.shape[0] > 1 else None
                )
                shift = max(1, steps // 2)
                diag['time_shifted_loss'] = float(
                    _class_temporal_kl(tp.roll(shift, dims=-1), slp, self.temperature)
                )
                diag['class_temporal_corr'] = _class_temporal_corr(tr.detach(), sr.detach())
        return loss, diag
