"""Isolated benchmark extensions; historical receivers and losses stay frozen."""
from __future__ import annotations
import copy
import math
import torch
from torch import nn
from torch.nn import functional as F
from collab.aux_fc_kd_folded import AuxFC as HistoricalAuxFC, fold_aux_fc
from collab.window_class_cam_kd import DetachedSpatialCAMProbe, reparameterize_student_cam
from collab.temporal_cam import TemporalCAM


def classifier(model, architecture):
    if architecture == 'adfcnn':
        head = model.classifier
        if (len(head) != 2 or type(head[0]) is not nn.Conv2d or
                type(head[1]) is not nn.LogSoftmax or head[1].dim != 1 or
                head[0].kernel_size != (1, model.time_out) or head[0].groups != 1):
            raise ValueError('ADFCNN requires its native full-time Conv2d and LogSoftmax')
        return head[0]
    return getattr(model, {'ifnet': 'fc', 'eegnet': 'fc1'}[architecture])


class NeuroGPTProbe(nn.Module):
    def __init__(self, model, classes, seed):
        super().__init__()
        self.architecture = 'neurogpt'
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.readout = nn.Conv1d(40, classes, 1)
        self._feature = None
        self._handle = model.encoder.register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, value):
        self._feature = value.detach()

    def take(self, batch):
        value, self._feature = self._feature, None
        if value is None or tuple(value.shape) != (batch * 2, 27, 40):
            raise ValueError('Expected exact native NeuroGPT [B*2,27,40] encoder chunks')
        value = value.reshape(batch, 2, 27, 40).flatten(1, 2).transpose(1, 2).detach()
        maps = self.readout(value)
        return maps.mean(-1), maps

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


def teacher_probe(model, architecture, classes, channels, seed):
    if architecture == 'neurogpt':
        return NeuroGPTProbe(model, classes, seed)
    return DetachedSpatialCAMProbe(model, architecture, classes, channels, seed)


class ADFReceiver(nn.Module):
    def __init__(self, model, kind, seed):
        super().__init__()
        self.architecture, self.kind = 'adfcnn', kind
        head = classifier(model, 'adfcnn')
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            if kind == 'cam':
                self.readout = nn.Conv1d(head.in_channels, head.out_channels, 1)
            elif kind == 'aux':
                self.aux_fc = nn.Linear(model.feat_size, head.out_channels)
            else:
                raise ValueError(kind)
        self._feature = None
        self._handle = head.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self._feature = inputs[0]

    def take(self, batch):
        value, self._feature = self._feature, None
        if value is None or value.ndim != 4 or value.shape[0] != batch or value.shape[2] != 1:
            raise ValueError('ADFCNN receiver requires native [B,D,1,T] backbone output')
        if self.kind == 'aux':
            return self.aux_fc(value.reshape(batch, -1)), None
        maps = self.readout(value.squeeze(2))
        return maps.mean(-1), maps

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


def receiver(model, architecture, kind, classes, seed):
    if architecture == 'adfcnn':
        return ADFReceiver(model, kind, seed)
    if kind == 'aux':
        return HistoricalAuxFC(model, architecture, seed)
    with torch.random.fork_rng(devices=[]):
        torch.default_generator.manual_seed(seed)
        return TemporalCAM(model, architecture, classes)


def take(head, batch):
    value = head.take(batch)
    return value if isinstance(value, tuple) else (value, None)


def ensemble_scores(main, auxiliary, architecture, alpha=.5):
    value = (1-alpha)*main + alpha*auxiliary
    # log_softmax(main_raw) differs by a class-independent constant; native
    # normalization removes it exactly. Keep the original LogSoftmax module.
    return F.log_softmax(value, dim=1) if architecture == 'adfcnn' else value


def fold(model, head, architecture, kind, alpha=.5):
    if architecture != 'adfcnn':
        return (fold_aux_fc(model, head, architecture, alpha) if kind == 'aux'
                else reparameterize_student_cam(model, head, architecture, alpha))
    if (any(m.training for m in model.modules()) or head.architecture != architecture
            or not math.isfinite(alpha) or not 0 <= alpha <= 1):
        raise ValueError('Matching eval model and alpha in [0,1] required')
    native = classifier(model, architecture)
    merged = copy.deepcopy(model, {id(head): head})
    for module in merged.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()
    target = classifier(merged, architecture)
    with torch.no_grad():
        if kind == 'aux':
            extra = head.aux_fc.weight.reshape_as(native.weight)
            bias = head.aux_fc.bias
        else:
            extra = head.readout.weight.squeeze(-1)[:, :, None, None].expand_as(native.weight) / native.kernel_size[1]
            bias = head.readout.bias
        target.weight.copy_((1-alpha)*native.weight + alpha*extra)
        target.bias.copy_((1-alpha)*native.bias + alpha*bias)
    return merged.eval()
