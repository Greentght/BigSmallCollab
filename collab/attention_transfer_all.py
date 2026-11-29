"""Parameter-free views for the same three-level AT loss across six EEG models."""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from collab.cross_domain_features import AttentionDirection


LAYERS = {
    'cbramod': ('backbone.patch_embedding', 'backbone.encoder.layers.3', 'backbone.encoder.layers.7'),
    'mirepnet': ('embedding.pool', 'transformer.1', 'transformer.3'),
    'neurogpt': ('encoder.patch_embedding', 'encoder.transformer.1', 'encoder.transformer.3'),
    'eegnet': ('batchnorm1', 'pooling2', 'pooling3'),
    'ifnet': ('stem.sconv', 'stem.interFre', 'stem.power'),
    'adfcnn': ('backbone.spectral_1', 'backbone.spectral_2', 'backbone.spatial_1',
               'backbone.spatial_2', 'backbone'),
}


def branch_map(first, second):
    """Both ADFCNN branches cover the full trial; pool time, join channels."""
    if first.shape[:3] != second.shape[:3]: raise ValueError('ADFCNN branch layout differs')
    size = (first.shape[-2], min(first.shape[-1], second.shape[-1]))
    return torch.cat((F.adaptive_avg_pool2d(first, size), F.adaptive_avg_pool2d(second, size)), dim=1)


def canonical_maps(architecture, features, batch):
    if architecture == 'cbramod':
        maps = [x.permute(0, 3, 1, 2) for x in features]
    elif architecture == 'mirepnet':
        maps = [features[0], *[x.transpose(1, 2).unsqueeze(2) for x in features[1:]]]
    elif architecture == 'neurogpt':
        maps = []
        for x in features:
            if x.shape[0] != batch * 2: raise ValueError('NeuroGPT must retain both native chunks')
            maps.append(x.reshape(batch, 2, x.shape[1], x.shape[2]).flatten(1, 2).transpose(1, 2).unsqueeze(2))
    elif architecture == 'ifnet':
        maps = [x.unsqueeze(2) for x in features]
    elif architecture == 'eegnet':
        maps = list(features)
    elif architecture == 'adfcnn':
        a, b, c, d, fused = features
        if fused.shape[-1] != c.shape[-1] + d.shape[-1]: raise ValueError('ADFCNN fused branch order differs')
        maps = [torch.cat((a, b), dim=1), branch_map(c, d),
                branch_map(fused[..., :c.shape[-1]], fused[..., c.shape[-1]:])]
    else:
        raise ValueError(architecture)
    if len(maps) != 3 or any(x.ndim != 4 or x.shape[0] != batch for x in maps):
        raise ValueError('AT needs three full-trial [B,features,space,time] maps')
    return maps


class AttentionTransferAll(nn.Module):
    def __init__(self, big, small, big_name, small_name):
        super().__init__()
        self.architectures = (big_name, small_name)
        self.directions = nn.ModuleList([AttentionDirection(), AttentionDirection()])
        self.features = [{}, {}]
        self.handles = []
        for side, (model, name) in enumerate(zip((big, small), self.architectures)):
            modules = dict(model.named_modules())
            for index, path in enumerate(LAYERS[name]):
                self.handles.append(modules[path].register_forward_hook(self._capture(side, index)))

    def _capture(self, side, index):
        def hook(_module, _inputs, output):
            self.features[side][index] = output
        return hook

    def clear(self):
        for side in self.features: side.clear()

    def take(self, batch):
        result = []
        for name, side in zip(self.architectures, self.features):
            if set(side) != set(range(len(LAYERS[name]))): raise ValueError('Missing current-forward AT features')
            result.append(canonical_maps(name, [side[i] for i in range(len(side))], batch))
        self.clear()
        return result

    def close(self):
        for handle in self.handles: handle.remove()
        self.handles.clear(); self.clear()
