"""A per-trial temporal class readout, supervised with one auxiliary CE."""
from __future__ import annotations

import torch
from torch import nn


def temporal_features(value, architecture, batch):
    if architecture == 'cbramod':
        value = value.mean(1).transpose(1, 2)
    elif architecture == 'mirepnet':
        value = value.transpose(1, 2)
    elif architecture == 'neurogpt':
        if value.shape[0] != batch * 2:
            raise ValueError('NeuroGPT must preserve both native chunks of each trial')
        value = value.reshape(batch, 2, value.shape[1], value.shape[2])
        value = value.flatten(1, 2).transpose(1, 2)
    elif architecture == 'eegnet':
        value = value.squeeze(2)
    if value.ndim != 3 or value.shape[0] != batch:
        raise ValueError('CAM requires the current trial batch as [B,features,time]')
    return value


class TemporalCAM(nn.Module):
    """One pointwise Conv1d readout followed by time averaging, for one model."""
    MODULES = {'cbramod': 'backbone', 'mirepnet': 'transformer',
               'neurogpt': 'encoder', 'ifnet': 'stem', 'eegnet': 'pooling3'}

    def __init__(self, model, architecture, classes):
        super().__init__()
        features = {'cbramod': 200, 'neurogpt': 40, 'eegnet': 16}
        if architecture == 'mirepnet':
            channels = model.clshead.in_features
        elif architecture == 'ifnet':
            channels = model.stem.out_planes
        else:
            channels = features[architecture]
        self.architecture = architecture
        self.readout = nn.Conv1d(channels, classes, kernel_size=1)
        self._feature = None
        self._handle = getattr(model, self.MODULES[architecture]).register_forward_hook(self._capture)

    def _capture(self, module, inputs, output):
        self._feature = output

    def take(self, batch):
        value, self._feature = self._feature, None
        if value is None:
            raise ValueError('CAM has no feature from the current forward')
        maps = self.readout(temporal_features(value, self.architecture, batch))
        return maps.mean(-1), maps

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None
