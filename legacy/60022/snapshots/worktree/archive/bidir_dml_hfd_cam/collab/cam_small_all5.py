"""Auxiliary readout heads for IFNet, EEGNet, and ADFCNN causal CAM verification.

Kept separate from collab/temporal_cam.py and collab/cam_mechanism.py so frozen
historical manifests retain exact file hashes.
"""
from __future__ import annotations

from torch import nn


class SmallCNNAuxHead(nn.Module):
    """Auxiliary head for IFNet, EEGNet, and ADFCNN supporting dual_flatten_ce and cam_ce."""

    MODULES = {
        'ifnet': 'stem',
        'eegnet': 'pooling3',
        'adfcnn': 'backbone',
    }

    def __init__(self, model, architecture: str, classes: int, condition: str):
        super().__init__()
        if architecture not in self.MODULES:
            raise ValueError(f'Unsupported small CNN architecture: {architecture!r}')
        if condition not in ('dual_flatten_ce', 'cam_ce'):
            raise ValueError(f'Unsupported auxiliary condition: {condition!r}')
        self.architecture = architecture
        self.condition = condition
        self.is_flatten = (condition == 'dual_flatten_ce')

        if self.is_flatten:
            if architecture == 'ifnet':
                feat_dim = int(model.feat_dim)
            elif architecture == 'eegnet':
                feat_dim = int(model.flatten_size)
            elif architecture == 'adfcnn':
                feat_dim = int(model.feat_size)
            else:
                raise ValueError(architecture)
            self.readout = nn.Linear(feat_dim, classes)
        else:
            if architecture == 'ifnet':
                channels = int(model.stem.out_planes)
            elif architecture == 'eegnet':
                channels = 16
            elif architecture == 'adfcnn':
                channels = int(model.backbone.w_q.in_features)
            else:
                raise ValueError(architecture)
            self.readout = nn.Conv1d(channels, classes, kernel_size=1)

        self._feature = None
        self._handle = getattr(model, self.MODULES[architecture]).register_forward_hook(self._capture)

    def _capture(self, _module, _inputs, output):
        self._feature = output

    def take(self, batch: int):
        value, self._feature = self._feature, None
        if value is None:
            raise ValueError('Auxiliary head did not capture a feature from current forward')
        if self.is_flatten:
            return self.readout(value.reshape(batch, -1)), None
        if self.architecture == 'ifnet':
            temporal = value
        elif self.architecture in ('eegnet', 'adfcnn'):
            temporal = value.squeeze(2)
        else:
            raise ValueError(self.architecture)
        if temporal.ndim != 3 or temporal.shape[0] != batch:
            raise ValueError(f'Expected [B, D, T] temporal feature, got {tuple(temporal.shape)}')
        maps = self.readout(temporal)  # [B, classes, T]
        return maps.mean(-1), maps

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None
