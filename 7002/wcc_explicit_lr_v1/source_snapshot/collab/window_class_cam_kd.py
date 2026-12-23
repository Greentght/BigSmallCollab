"""Class-axis window CAM distillation with a strictly detached teacher probe."""
from __future__ import annotations

import math
import copy

import torch
from torch import nn
from torch.nn import functional as F

from collab.weighted_kd import trial_weights

TARGET_MODES = ('window_cam_kd', 'trial_to_window_kd', 'shuffled_window_kd', 'uniform_smooth')


def reparameterize_student_cam(model, cam_head, architecture, alpha=0.5):
    """Fold a temporal average-feature classifier into a native eval classifier.

    IFNet flattens stem [B,D,T] directly; EEGNet applies eval-identity dropout
    after pooling3 [B,D,1,T], then flattens. Channel-major flattening makes each
    CAM coefficient contribute weight/T at every temporal coordinate. The
    original model, CAM readout, hooks and RNG are left untouched.

    IFNet's LinearWithConstraint projects even during eval. Materialize its
    effective native weights once, then disable projection on the copy: the
    merged classifier need not satisfy the original head's training norm cap.
    This changes no module types, state-dict keys, parameter counts or graph
    operations. The result is an inference model; retraining is not equivalent.
    """
    if architecture not in ('ifnet', 'eegnet'):
        raise ValueError('CAM folding supports only IFNet and EEGNet')
    if not math.isfinite(alpha) or not 0. <= alpha <= 1.:
        raise ValueError('alpha must be finite and in [0,1]')
    if any(m.training for m in model.modules()):
        raise ValueError('CAM folding requires model.eval()')
    if cam_head.architecture != architecture:
        raise ValueError('CAM architecture differs from student')
    name = 'fc' if architecture == 'ifnet' else 'fc1'
    classifier, readout = getattr(model, name), cam_head.readout
    if (not isinstance(classifier, nn.Linear) or not isinstance(readout, nn.Conv1d)
            or readout.kernel_size != (1,) or readout.groups != 1
            or readout.out_channels != classifier.out_features
            or classifier.in_features % readout.in_channels):
        raise ValueError('Incompatible native classifier / temporal readout')
    # Do not deepcopy the hook's owner (which can hold non-leaf feature tensors).
    merged = copy.deepcopy(model, {id(cam_head): cam_head})
    for module in merged.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()
    target = getattr(merged, name)
    d, k = readout.in_channels, classifier.out_features
    steps = classifier.in_features // d
    with torch.no_grad():
        weight = classifier.weight.detach()
        if architecture == 'ifnet':
            weight = torch.renorm(weight, p=2, dim=0, maxnorm=classifier.max_norm)
            target.max_norm = float('inf')
        cam_weight = readout.weight.detach().to(weight).squeeze(-1)
        target.weight.copy_(((1. - alpha) * weight.reshape(k, d, steps)
                            + (alpha / steps) * cam_weight.unsqueeze(-1)).reshape(k, d * steps))
        if target.bias is None:
            if readout.bias is not None and alpha != 0:
                raise ValueError('Native classifier has no bias to fold CAM bias into')
        else:
            cam_bias = 0. if readout.bias is None else readout.bias.detach().to(target.bias)
            target.bias.copy_((1. - alpha) * classifier.bias.detach() + alpha * cam_bias)
    return merged.eval()


class DetachedSpatialCAMProbe(nn.Module):
    """Final-feature linear probe; its optimizer never owns the teacher parameters.

    CBraMod's electrodes are concatenated with embedding coordinates, preserving
    [B,C,4,200] as [B,C*200,4]. MIRepNet emits [B,61,D]. Capture detaches
    immediately, so neither probe CE nor transfer can reach the backbone.
    """
    def __init__(self, teacher, architecture, num_classes, in_channels, seed):
        super().__init__()
        self.architecture = architecture
        if architecture == 'cbramod':
            if in_channels < 1:
                raise ValueError('CBraMod requires positive spatial channels')
            channels, layer = in_channels * 200, teacher.backbone
        elif architecture == 'mirepnet':
            channels, layer = teacher.clshead.in_features, teacher.transformer
        else:
            raise ValueError('Unsupported teacher: ' + architecture)
        # Conv is initialized on CPU; preserve CPU and every CUDA RNG untouched.
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.readout = nn.Conv1d(channels, num_classes, 1)
        self._feature = None
        self._handle = layer.register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self._feature = output.detach()

    def take(self, batch):
        feature, self._feature = self._feature, None
        if feature is None or feature.shape[0] != batch:
            raise ValueError('Probe requires the current teacher batch')
        if self.architecture == 'cbramod':
            if feature.ndim != 4 or feature.shape[2:] != (4, 200):
                raise ValueError('Expected CBraMod [B,C,4,200]')
            feature = feature.permute(0, 1, 3, 2).flatten(1, 2)
        else:
            if feature.ndim != 3:
                raise ValueError('Expected MIRepNet [B,time,D]')
            feature = feature.transpose(1, 2)
        maps = self.readout(feature.detach())
        return maps.mean(-1), maps

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


class WindowClassCAMKDLoss(nn.Module):
    """T² KL over classes at each pooled window, weighted by T=1 confidence.

    Diagnostics compare the aligned target and its batch roll (including gates).
    For uniform_smooth both diagnostics use the same teacher-free target.
    Entropies are measured at T=1; KL values include the T² multiplier.
    """
    def __init__(self, temperature=4.0, target_steps=4, use_entropy_gate=True,
                 target_mode='window_cam_kd'):
        super().__init__()
        if temperature <= 0 or target_steps < 1 or target_mode not in TARGET_MODES:
            raise ValueError('Invalid temperature, target_steps or target_mode')
        self.temperature = float(temperature)
        self.target_steps = int(target_steps)
        self.use_entropy_gate = use_entropy_gate
        self.target_mode = target_mode

    def forward(self, teacher_maps, student_maps, teacher_logits=None,
                target_mode=None, compute_diagnostics=True, sample_weight=None):
        mode = self.target_mode if target_mode is None else target_mode
        if mode not in TARGET_MODES:
            raise ValueError('Unknown target mode: ' + str(mode))
        if student_maps.ndim != 3 or student_maps.shape[1] < 2:
            raise ValueError('Student maps must be [B,K>=2,time]')
        s4 = F.adaptive_avg_pool1d(student_maps, self.target_steps)
        if mode == 'uniform_smooth':
            t4 = torch.zeros_like(s4).detach()
        elif mode == 'trial_to_window_kd':
            if teacher_logits is None or teacher_logits.shape != s4.shape[:2]:
                raise ValueError('Trial broadcast requires teacher main logits [B,K]')
            t4 = teacher_logits.detach().unsqueeze(-1).expand_as(s4)
        else:
            if teacher_maps is None or teacher_maps.ndim != 3 or teacher_maps.shape[:2] != s4.shape[:2]:
                raise ValueError('Teacher maps must have matching [B,K,time]')
            t4 = F.adaptive_avg_pool1d(teacher_maps.detach(), self.target_steps)
        temp = self.temperature
        p = F.softmax(t4 / temp, dim=1)
        p1 = F.softmax(t4, dim=1)
        entropy = -(p1 * p1.clamp_min(1e-12).log()).sum(dim=1)
        gate = ((1. - entropy / math.log(s4.shape[1])).clamp(0., 1.)
                if self.use_entropy_gate and mode != 'uniform_smooth' else torch.ones_like(entropy))
        log_s = F.log_softmax(s4 / temp, dim=1)
        sample_weight = trial_weights(sample_weight, gate)
        if sample_weight is not None:
            sample_weight = sample_weight[:, None]

        def divergence(target, weights):
            bins = F.kl_div(log_s, target, reduction='none').sum(dim=1) * temp ** 2
            if sample_weight is not None:
                weights = weights * sample_weight
            return (weights * bins).sum() / (weights.sum() + 1e-8), bins

        if mode == 'shuffled_window_kd':
            loss, bins = divergence(p.roll(1, 0), gate.roll(1, 0))
        else:
            loss, bins = divergence(p, gate)
        if not compute_diagnostics:
            return loss, {}
        with torch.no_grad():
            real, _ = divergence(p, gate)
            shuffled, _ = divergence(p.roll(1, 0), gate.roll(1, 0))
            student_p1 = F.softmax(s4.detach(), dim=1)
            student_entropy = -(student_p1 * student_p1.clamp_min(1e-12).log()).sum(1)
            actual_gate = gate.roll(1, 0) if mode == 'shuffled_window_kd' else gate
            if sample_weight is not None:
                actual_gate = actual_gate * sample_weight
            per_bin = (actual_gate * bins.detach()).sum(0) / (actual_gate.sum(0) + 1e-8)
            diag = dict(real_loss=float(real), shuffled_loss=float(shuffled),
                        mean_gate=float(gate.mean()), teacher_win_entropy=float(entropy.mean()),
                        student_win_entropy=float(student_entropy.mean()),
                        window_kl_per_bin=per_bin.cpu().tolist())
        return loss, diag
