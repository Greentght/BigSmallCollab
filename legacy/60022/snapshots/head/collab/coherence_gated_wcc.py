"""Coherence-Gated Dual-Granularity Folded WCC (CG-WCC).

Unifies rank-1 DC 4-window distillation (WCC) and native-norm-matched full-time
trial distillation (Aux-FC) under a single unsupervised physical coherence gate
rho_DC measured strictly on calibration features at the end of CE warmup, while
preserving 100% exact algebraic folding into native fc / fc1 / Conv2d with zero
extra inference parameters, FLOPs, or runtime hooks.
"""
from __future__ import annotations

import copy
import math
import torch
from torch import nn

from collab.all45_nocam_vs_kd import classifier as native_classifier, ensemble_scores
from collab.wcc_basis import (
    compute_mechanistic_summary,
    materialize_native_weight,
    student_feature_shape,
)


def temporal_coherence_ratio(features: torch.Tensor, eps: float = 1e-8) -> float:
    """Unsupervised Jensen/triangle-inequality temporal DC coherence rho_DC in [0, 1].

    Args:
        features: [N, D, T_s] pre-classifier student features on calibration split.
    """
    if features.ndim != 3 or features.shape[0] < 1 or features.shape[2] < 1:
        raise ValueError(f'Expected [N>=1, D, T_s>=1], got {tuple(features.shape)}')
    f32 = features.detach().float()
    dc_norm = f32.mean(dim=-1).norm(p=2, dim=1)
    mean_inst_norm = f32.norm(p=2, dim=1).mean(dim=-1)
    ratio = dc_norm / (mean_inst_norm + eps)
    return float(ratio.clamp(0.0, 1.0).mean())


def coherence_gate_value(rho_dc: float, midpoint: float = 0.5, scale: float = 0.1) -> float:
    """Smooth half-coherence sigmoid gate gamma in (0, 1) around constructive/destructive 0.5."""
    if not math.isfinite(rho_dc) or not math.isfinite(midpoint) or not math.isfinite(scale) or scale <= 0:
        raise ValueError('Invalid coherence gate inputs')
    z = (float(rho_dc) - float(midpoint)) / float(scale)
    if z >= 0:
        ez = math.exp(-z)
        return 1.0 / (1.0 + ez)
    ez = math.exp(z)
    return ez / (1.0 + ez)


class CoherenceGatedWCCReceiver(nn.Module):
    """Dual-granularity strictly-linear training receiver with exact native folding.

    Holds two uncorrupted linear heads operating on the exact native classifier input:
      1) wcc_head: rank-1 DC pointwise Conv1d(D, K, 1) -> 4-window teacher probe KD
      2) aux_head: full-time Linear(D*T_s, K) (with native-matched max_norm) -> trial KD

    Combined trial logit:
        z_comb = gamma * z_wcc + (1 - gamma) * z_aux
    which is strictly linear in the pre-classifier feature F_s [B, D, T_s] and
    folds algebraically into native fc / fc1 / Conv2d with zero inference overhead.
    """

    def __init__(
        self,
        model: nn.Module,
        architecture: str,
        seed: int,
        *,
        match_native_max_norm: bool = True,
        gate_midpoint: float = 0.5,
        gate_scale: float = 0.1,
    ):
        super().__init__()
        if architecture not in ('ifnet', 'eegnet', 'adfcnn'):
            raise ValueError(f'Unsupported student architecture: {architecture}')
        self.architecture = architecture
        channels, steps, classes = student_feature_shape(model, architecture)
        self.channels = channels
        self.steps = steps
        self.num_classes = classes
        self.gate_midpoint = float(gate_midpoint)
        self.gate_scale = float(gate_scale)

        head = native_classifier(model, architecture)
        has_bias = head.bias is not None
        native_max_norm = getattr(head, 'max_norm', None)
        if (match_native_max_norm and native_max_norm is not None
                and math.isfinite(float(native_max_norm))):
            self.max_norm: float | None = float(native_max_norm)
        else:
            self.max_norm = None

        # Deterministic CPU init inside fork_rng so native CPU/CUDA RNG stays untouched.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(int(seed))
            self.wcc_readout = nn.Conv1d(channels, classes, kernel_size=1, bias=has_bias)
            torch.default_generator.manual_seed(int(seed) + 17)
            self.aux_fc = nn.Linear(channels * steps, classes, bias=has_bias)

        # Gate state calibrated strictly on calibration features at end of CE warmup.
        self.register_buffer('rho_dc', torch.tensor(0.5, dtype=torch.float32))
        self.register_buffer('gamma', torch.tensor(0.5, dtype=torch.float32))
        self.gate_calibrated = False

        self._feature: torch.Tensor | None = None
        self._handle = head.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self._feature = inputs[0]

    def _as_temporal(self, value: torch.Tensor, batch: int) -> torch.Tensor:
        if self.architecture == 'adfcnn':
            if value.ndim != 4 or value.shape != (batch, self.channels, 1, self.steps):
                raise ValueError(f'Expected ADFCNN [B,{self.channels},1,{self.steps}]')
            return value.squeeze(2)
        if value.ndim != 2 or value.shape != (batch, self.channels * self.steps):
            raise ValueError(f'Expected flattened [B,{self.channels * self.steps}]')
        return value.reshape(batch, self.channels, self.steps)

    @torch.no_grad()
    def set_gate_from_features(self, cal_features: torch.Tensor) -> tuple[float, float]:
        """Set (rho_dc, gamma) once from calibration features [N_cal, D, T_s]."""
        rho = temporal_coherence_ratio(cal_features)
        g = coherence_gate_value(rho, midpoint=self.gate_midpoint, scale=self.gate_scale)
        self.rho_dc.fill_(rho)
        self.gamma.fill_(g)
        self.gate_calibrated = True
        return rho, g

    @torch.no_grad()
    def project_aux_norm(self) -> None:
        """Apply native-matched row L2 max_norm to aux_fc so it cannot explode on IFNet."""
        if self.max_norm is None or not math.isfinite(self.max_norm):
            return
        norms = self.aux_fc.weight.norm(p=2, dim=1)
        if bool((norms > self.max_norm + 1e-6).any()):
            self.aux_fc.weight.copy_(
                torch.renorm(self.aux_fc.weight, p=2, dim=0, maxnorm=self.max_norm)
            )

    def take(self, batch: int) -> dict[str, torch.Tensor]:
        """Consume captured pre-classifier feature and return all linear head outputs."""
        value, self._feature = self._feature, None
        if value is None:
            raise ValueError('CoherenceGatedWCCReceiver has no captured feature')
        feat = self._as_temporal(value, batch)
        maps = self.wcc_readout(feat)  # [B, K, T_s]
        wcc_logits = maps.mean(dim=-1)  # [B, K]
        aux_logits = self.aux_fc(feat.reshape(batch, -1))  # [B, K]
        g = float(self.gamma.item())
        comb_logits = g * wcc_logits + (1.0 - g) * aux_logits
        return dict(
            wcc_logits=wcc_logits,
            wcc_maps=maps,
            aux_logits=aux_logits,
            comb_logits=comb_logits,
        )

    def take_raw_feature(self, batch: int) -> torch.Tensor:
        """Consume captured pre-classifier feature as detached [B, D, T_s] for gate calibration."""
        value, self._feature = self._feature, None
        if value is None:
            raise ValueError('CoherenceGatedWCCReceiver has no captured feature')
        return self._as_temporal(value, batch).detach()

    def effective_components(self) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (gamma * W_wcc, (1 - gamma) * W_aux) each shaped [K, D, T_s]."""
        self.project_aux_norm()
        g = float(self.gamma.item())
        w_wcc = (
            self.wcc_readout.weight.detach().squeeze(-1).unsqueeze(-1)
            .expand(self.num_classes, self.channels, self.steps)
            / float(self.steps)
        )
        w_aux = self.aux_fc.weight.detach().reshape(self.num_classes, self.channels, self.steps)
        return g * w_wcc, (1.0 - g) * w_aux

    def effective_weight(self) -> torch.Tensor:
        w1, w2 = self.effective_components()
        return w1 + w2

    def effective_bias(self) -> torch.Tensor | None:
        if self.wcc_readout.bias is None and self.aux_fc.bias is None:
            return None
        g = float(self.gamma.item())
        b1 = 0.0 if self.wcc_readout.bias is None else self.wcc_readout.bias.detach()
        b2 = 0.0 if self.aux_fc.bias is None else self.aux_fc.bias.detach()
        return g * b1 + (1.0 - g) * b2

    def close(self) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


def fold_coherence_gated_wcc(
    model: nn.Module,
    receiver: CoherenceGatedWCCReceiver,
    architecture: str,
    alpha: float = 0.5,
) -> nn.Module:
    """Fold both gated linear heads algebraically into native fc / fc1 / Conv2d."""
    if architecture not in ('ifnet', 'eegnet', 'adfcnn'):
        raise ValueError(f'Unsupported student architecture: {architecture}')
    if receiver.architecture != architecture:
        raise ValueError('Receiver architecture differs from student')
    if any(m.training for m in model.modules()) or receiver.training:
        raise ValueError('Folding requires both model and receiver in eval()')
    if not math.isfinite(alpha) or not 0.0 <= alpha <= 1.0:
        raise ValueError('alpha must be finite and in [0, 1]')

    native = native_classifier(model, architecture)
    merged = copy.deepcopy(model, {id(receiver): receiver})
    for module in merged.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()

    target = native_classifier(merged, architecture)
    with torch.no_grad():
        w_main = materialize_native_weight(model, architecture)
        if architecture == 'ifnet':
            target.max_norm = float('inf')
        w_comb = receiver.effective_weight().detach().to(w_main)
        w_fold = (1.0 - alpha) * w_main + alpha * w_comb
        if architecture == 'adfcnn':
            target.weight.copy_(w_fold.unsqueeze(2))
        else:
            target.weight.copy_(w_fold.reshape_as(target.weight))

        b_comb = receiver.effective_bias()
        if target.bias is None:
            if b_comb is not None and alpha != 0.0:
                raise ValueError('Native classifier has no bias to fold receiver bias into')
        else:
            b_extra = 0.0 if b_comb is None else b_comb.detach().to(target.bias)
            target.bias.copy_((1.0 - alpha) * native.bias.detach() + alpha * b_extra)
    return merged.eval()


__all__ = [
    'CoherenceGatedWCCReceiver',
    'coherence_gate_value',
    'compute_mechanistic_summary',
    'ensemble_scores',
    'fold_coherence_gated_wcc',
    'materialize_native_weight',
    'temporal_coherence_ratio',
]
