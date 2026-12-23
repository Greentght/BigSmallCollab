"""A detached shared linear teacher probe with four temporal target windows."""
from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def pack_4_windows(sequence, target_steps=4):
    """Pack [batch, time, features] into contiguous, right-padded windows."""
    if sequence.ndim != 3 or target_steps < 1:
        raise ValueError("Expected [batch, time, features] and positive target_steps")
    batch, time, features = sequence.shape
    width = math.ceil(time / target_steps)
    padding = width * target_steps - time
    if padding:
        sequence = F.pad(sequence, (0, 0, 0, padding))
    return sequence.reshape(batch, target_steps, width * features)


class UnifiedPack4TeacherProbe(nn.Module):
    """Capture CBraMod, MIRepNet, or NeuroGPT teacher features without backbone gradients."""

    def __init__(self, teacher, architecture, num_classes, in_channels, seed, target_steps=4):
        super().__init__()
        self.architecture = architecture
        self.num_classes = int(num_classes)
        self.in_channels = int(in_channels)
        self.target_steps = int(target_steps)

        if self.target_steps != 4:
            raise ValueError("The released teacher probe uses four windows")
        if architecture == "cbramod":
            if self.in_channels < 1:
                raise ValueError("CBraMod requires positive spatial channels")
            width = self.in_channels * 200
            layer = teacher.backbone
        elif architecture == "mirepnet":
            features = int(teacher.clshead.in_features)
            width = math.ceil(61 / self.target_steps) * features
            layer = teacher.transformer
        elif architecture == "neurogpt":
            width = math.ceil(54 / self.target_steps) * 40
            layer = teacher.encoder
        else:
            raise ValueError(f"Unsupported teacher architecture: {architecture!r}")

        self.readout = self._linear(width, self.num_classes, seed)
        self._feature = None
        self._handle = layer.register_forward_hook(self._capture)

    @staticmethod
    def _linear(in_features, out_features, seed):
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            return nn.Linear(in_features, out_features)

    def _capture(self, _module, _inputs, output):
        self._feature = output.detach()

    def _to_batch_time_features(self, feature, batch):
        value = feature.detach()
        if self.architecture == "cbramod":
            if (
                value.ndim != 4
                or value.shape[0] != batch
                or value.shape[1] != self.in_channels
                or value.shape[2] not in (1, self.target_steps)
                or value.shape[3] != 200
            ):
                raise ValueError(f"Unexpected CBraMod output shape: {tuple(value.shape)}")
            return value.permute(0, 2, 1, 3).reshape(batch, value.shape[2], -1)
        if self.architecture == "mirepnet":
            if value.ndim != 3 or value.shape[0] != batch or value.shape[1] != 61:
                raise ValueError(f"Expected MIRepNet [B,61,D], got {tuple(value.shape)}")
            return value
        if value.ndim != 3 or value.shape[0] not in (batch, batch * 2) or value.shape[1:] != (27, 40):
            raise ValueError(f"Expected NeuroGPT [B or 2*B,27,40], got {tuple(value.shape)}")
        chunks = value.shape[0] // batch
        return value.reshape(batch, chunks, 27, 40).flatten(1, 2)

    def take(self, batch):
        feature, self._feature = self._feature, None
        if feature is None:
            raise ValueError("Missing captured teacher feature")
        sequence = self._to_batch_time_features(feature, batch)
        packed = sequence if sequence.shape[1] == 1 else pack_4_windows(sequence, self.target_steps)
        maps = self.readout(packed).transpose(1, 2)
        return maps.mean(-1), maps

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None
