"""Auxiliary readout heads for Stage 1 CAM mechanism verification.

Kept separate from collab/temporal_cam.py to preserve frozen historical hashes.
"""
from __future__ import annotations

from torch import nn


VALID_CONDITIONS = (
    'ce_matched',
    'cam_spatial_mean',
    'cam_spatial_preserve',
    'dual_flatten_ce',
    'cam_ce',
)


def extract_temporal_tensor(value, architecture: str, batch: int, preserve_spatial: bool = False):
    """Return [B, D, T] temporal feature sequence from the hooked terminal module."""
    if architecture == 'cbramod':
        if value.ndim != 4 or value.shape[0] != batch:
            raise ValueError(f'CBraMod backbone feature must be [B,C,T,200], got {tuple(value.shape)}')
        if preserve_spatial:
            b, c, t, d = value.shape
            out = value.permute(0, 1, 3, 2).reshape(b, c * d, t)
        else:
            out = value.mean(1).transpose(1, 2)
    elif architecture == 'mirepnet':
        out = value.transpose(1, 2)
    elif architecture == 'neurogpt':
        if value.shape[0] != batch * 2:
            raise ValueError('NeuroGPT must preserve both native chunks of each trial')
        out = value.reshape(batch, 2, value.shape[1], value.shape[2]).flatten(1, 2).transpose(1, 2)
    elif architecture == 'ifnet':
        out = value
    elif architecture == 'eegnet':
        out = value.squeeze(2)
    else:
        raise ValueError(f'Unsupported architecture for CAM mechanism: {architecture}')
    if out.ndim != 3 or out.shape[0] != batch:
        raise ValueError(f'Expected [B, D, T] temporal tensor, got {tuple(out.shape)}')
    return out


class Stage1AuxHead(nn.Module):
    """Controlled auxiliary head supporting temporal CAM, spatial-preserving CAM, and dual-flatten control."""

    MODULES = {
        'cbramod': 'backbone',
        'mirepnet': 'transformer',
        'neurogpt': 'encoder',
        'ifnet': 'stem',
        'eegnet': 'pooling3',
    }

    def __init__(self, model, architecture: str, classes: int, condition: str, in_channels: int = 0):
        super().__init__()
        if condition not in VALID_CONDITIONS or condition == 'ce_matched':
            raise ValueError(f'Stage1AuxHead requires an auxiliary condition, got {condition!r}')
        self.architecture = architecture
        self.condition = condition
        self.preserve_spatial = (condition == 'cam_spatial_preserve')
        self.is_flatten = (condition == 'dual_flatten_ce')
        if self.preserve_spatial and architecture != 'cbramod':
            raise ValueError('cam_spatial_preserve is specifically defined for electrode-preserving CBraMod')
        if self.is_flatten and architecture not in ('ifnet', 'eegnet'):
            raise ValueError('dual_flatten_ce control is defined for IFNet and EEGNet')

        if self.is_flatten:
            if architecture == 'ifnet':
                feat_dim = int(model.feat_dim)
            elif architecture == 'eegnet':
                feat_dim = int(model.flatten_size)
            else:
                raise ValueError(architecture)
            self.readout = nn.Linear(feat_dim, classes)
        else:
            if architecture == 'cbramod':
                if self.preserve_spatial:
                    if in_channels < 1:
                        raise ValueError('CBraMod spatial-preserving CAM requires positive in_channels')
                    channels = int(in_channels) * 200
                else:
                    channels = 200
            elif architecture == 'mirepnet':
                channels = int(model.clshead.in_features)
            elif architecture == 'ifnet':
                channels = int(model.stem.out_planes)
            elif architecture == 'neurogpt':
                channels = 40
            elif architecture == 'eegnet':
                channels = 16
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
            raise ValueError('Auxiliary head has no captured feature from current forward')
        if self.is_flatten:
            flat = value.reshape(batch, -1)
            logits = self.readout(flat)
            return logits, None
        temporal = extract_temporal_tensor(value, self.architecture, batch, preserve_spatial=self.preserve_spatial)
        maps = self.readout(temporal)  # [B, classes, T]
        return maps.mean(-1), maps

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None
