"""One temporal class readout for IFNet and EEGNet students."""
from __future__ import annotations

import torch
from torch import nn


class TemporalCAM(nn.Module):
    """A pointwise class readout followed by temporal averaging."""

    MODULES = {"ifnet": "stem", "eegnet": "pooling3"}

    def __init__(self, model, architecture, classes):
        super().__init__()
        if architecture == "ifnet":
            channels = model.stem.out_planes
        elif architecture == "eegnet":
            channels = 16
        else:
            raise ValueError(f"Unsupported student architecture: {architecture}")
        self.architecture = architecture
        self.readout = nn.Conv1d(channels, classes, kernel_size=1)
        self._feature = None
        layer = getattr(model, self.MODULES[architecture])
        self._handle = layer.register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self._feature = output

    def take(self, batch):
        value, self._feature = self._feature, None
        if self.architecture == "eegnet" and value is not None:
            value = value.squeeze(2)
        if value is None or value.ndim != 3 or value.shape[0] != batch:
            raise ValueError("CAM requires the current [batch, features, time] output")
        maps = self.readout(value)
        return maps.mean(-1), maps

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None
