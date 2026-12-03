"""Receiving-side latent projection and within-trial position relations for EEG.

The D coordinates are learned features, not electrode identities. Reference
projections are frozen random maps so both trainable sides cannot minimize the
loss just by jointly collapsing their projectors. Relation targets are detached.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


def middle_width(name, electrodes):
    return {'cbramod': 200 * electrodes, 'mirepnet': 256, 'neurogpt': 40,
            'ifnet': 64, 'eegnet': 16, 'adfcnn': 16}[name]


def sequence(feature):
    if feature.ndim != 4:
        raise ValueError('Expected [B,features,electrodes_or_one,time]')
    # Keep all feature/electrode information for the learnable projection.
    return feature.flatten(1, 2)


def position_relation(x, center=True):
    if center:
        x = x - x.mean(-1, keepdim=True)
    x = F.normalize(x.transpose(1, 2), dim=-1, eps=1e-8)
    return x @ x.transpose(1, 2)


def off_diagonal(matrix):
    p = matrix.shape[-1]
    if p < 2:
        raise ValueError('Position relationships need at least two positions')
    keep = ~torch.eye(p, dtype=torch.bool, device=matrix.device)
    return matrix[:, keep].reshape(matrix.shape[0], p, p - 1)


class LatentAlignment(nn.Module):
    def __init__(self, names, electrodes, method, dimension=32, max_positions=8,
                 seed=666, temperature=.5):
        super().__init__()
        if method not in ('projected_dp', 'position_relation', 'position_attention'):
            raise ValueError(method)
        if dimension < 2 or max_positions < 2 or temperature <= 0:
            raise ValueError('Invalid alignment dimensions or temperature')
        self.method = method
        self.dimension = dimension
        self.max_positions = max_positions
        self.temperature = temperature
        self.widths = [middle_width(n, electrodes) for n in names]
        self.receivers = nn.ModuleList()
        if method == 'projected_dp':
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(seed + 940031)
                for side, width in enumerate(self.widths):
                    self.receivers.append(nn.Conv1d(width, dimension, 1, bias=False))
                    reference = torch.randn(dimension, width)
                    self.register_buffer(f'reference_{side}', F.normalize(reference, dim=1))

    def forward(self, maps):
        # The first pilot uses the middle layer only, avoiding layer-count changes.
        x = [sequence(side[1]) for side in maps]
        if [v.shape[1] for v in x] != self.widths:
            raise ValueError('Actual feature widths differ from the resolved projection')
        positions = min(self.max_positions, *(v.shape[-1] for v in x))
        x = [F.adaptive_avg_pool1d(v, positions) for v in x]
        result = []
        if self.method == 'projected_dp':
            for side in range(2):
                own = self.receivers[side](x[side])
                target = F.conv1d(x[1 - side].detach(),
                                 getattr(self, f'reference_{1 - side}').unsqueeze(-1))
                own = F.normalize(own.flatten(1), dim=1, eps=1e-8)
                target = F.normalize(target.flatten(1), dim=1, eps=1e-8)
                result.append((own - target).square().sum(1).mean())
        else:
            relations = [position_relation(v) for v in x]
            for side in range(2):
                own = off_diagonal(relations[side])
                target = off_diagonal(relations[1 - side].detach())
                if self.method == 'position_relation':
                    result.append((own - target).square().mean())
                else:
                    result.append(F.kl_div(F.log_softmax(own / self.temperature, dim=-1),
                        F.softmax(target / self.temperature, dim=-1), reduction='none').sum(-1).mean()
                        * self.temperature ** 2)
        return result, dict(positions=positions, feature_widths=self.widths,
            projected_dimension=self.dimension if self.method == 'projected_dp' else None,
            relation_axis='within_trial_time_positions', physical_electrode_map=False)
