"""Temporal branch coordinates; native ADFCNN and historical receivers stay intact.

Intervals describe spatial pooling on the native sample grid. Spectral convolutions
and native attention add context; these intervals do not assert causal locality.
"""
from __future__ import annotations

import copy
import math
import torch
from torch import nn
from collab.temporal_heads import classifier

VERSION = 'branch_aligned_interval_overlap_v1'


def _last(value):
    return value[-1] if isinstance(value, (tuple, list)) else value


def _branch_geometry(branch, samples):
    pools = [m for m in branch.modules() if isinstance(m, nn.AvgPool2d)]
    if len(pools) != 1:
        raise ValueError('Exactly one native spatial temporal pool per branch required')
    pool = pools[0]
    kernel, stride, padding = map(_last, (pool.kernel_size, pool.stride, pool.padding))
    if pool.ceil_mode or padding != 0:
        raise ValueError('Only native unpadded floor pooling is supported')
    for m in branch.modules():
        if isinstance(m, nn.Conv2d) and (m.kernel_size[-1] != 1 or m.stride[-1] != 1):
            raise ValueError('Spatial branch changed the native sample grid')
    length = (samples - kernel) // stride + 1
    if length <= 0:
        raise ValueError('Input shorter than pooling kernel')
    starts = torch.arange(length, dtype=torch.float64) * stride
    return torch.stack((starts, starts + kernel), dim=1)


def adfcnn_branch_alignment(model, input_samples, target_steps=4):
    if isinstance(input_samples, bool) or int(input_samples) != input_samples or input_samples < 1:
        raise ValueError('Positive integer input_samples required')
    if isinstance(target_steps, bool) or int(target_steps) != target_steps or target_steps < 1:
        raise ValueError('Positive integer target_steps required')
    input_samples, target_steps = int(input_samples), int(target_steps)
    native = classifier(model, 'adfcnn')
    spans = [_branch_geometry(getattr(model.backbone, 'spatial_' + str(i)), input_samples) for i in (1, 2)]
    lengths = tuple(len(s) for s in spans)
    if sum(lengths) != model.time_out or native.kernel_size[-1] != sum(lengths):
        raise ValueError('Branch lengths differ from native classifier time_out')
    windows = torch.linspace(0, input_samples, target_steps + 1, dtype=torch.float64)
    matrices = []
    for span in spans:
        overlap = (torch.minimum(span[None, :, 1], windows[1:, None]) -
                   torch.maximum(span[None, :, 0], windows[:-1, None])).clamp_min(0)
        mass = overlap.sum(1, keepdim=True)
        if (mass <= 0).any():
            raise ValueError('Empty alignment window')
        matrix = (overlap / mass).float()
        if (matrix < 0).any() or not torch.allclose(matrix.sum(1), torch.ones(target_steps), atol=1e-6, rtol=0):
            raise ValueError('Alignment must be nonnegative and row normalized')
        matrices.append(matrix)
    a1, a2 = matrices
    block = torch.block_diag(a1, a2)
    l1, l2 = lengths
    leakage = int(torch.count_nonzero(block[:target_steps, l1:]) + torch.count_nonzero(block[target_steps:, :l1]))
    if leakage:
        raise ValueError('Cross-branch alignment leakage')
    c1, c2 = .5 * a1.mean(0), .5 * a2.mean(0)
    c = torch.cat((c1, c2))
    if not torch.allclose(c.sum(), torch.tensor(1.), atol=1e-6, rtol=0):
        raise ValueError('Fold weights must sum to one')
    return dict(L1=l1, L2=l2, A1=a1, A2=a2, c1=c1, c2=c2, c=c,
                spans1=spans[0], spans2=spans[1], windows=windows,
                block_alignment=block, cross_branch_leakage=leakage,
                input_samples=int(input_samples), target_steps=int(target_steps))


class BranchAlignedADFReceiver(nn.Module):
    def __init__(self, model, classes, seed, input_samples, target_steps=4):
        super().__init__()
        native = classifier(model, 'adfcnn')
        if classes != native.out_channels:
            raise ValueError('Class count differs from native classifier')
        geometry = adfcnn_branch_alignment(model, input_samples, target_steps)
        self.architecture, self.receiver_version = 'adfcnn', VERSION
        self.L1, self.L2 = geometry['L1'], geometry['L2']
        self.input_samples, self.target_steps = input_samples, target_steps
        for key in ('A1', 'A2', 'c'):
            self.register_buffer(key, geometry[key])
        with torch.random.fork_rng(devices=[]):
            torch.default_generator.manual_seed(seed)
            self.readout = nn.Conv1d(native.in_channels, classes, 1)
        self._feature = None
        self._model_id = id(model)
        self._handle = native.register_forward_pre_hook(self._capture)

    def _capture(self, _module, inputs):
        self._feature = inputs[0]

    def take(self, batch):
        value, self._feature = self._feature, None
        if value is None or tuple(value.shape) != (batch, self.readout.in_channels, 1, self.L1 + self.L2):
            raise ValueError('Expected native [B,D,1,L1+L2] features')
        h = value[:, :, 0]
        features = .5 * (h[:, :, :self.L1] @ self.A1.T + h[:, :, self.L1:] @ self.A2.T)
        maps = self.readout(features)
        return maps.mean(-1), maps

    def close(self):
        if self._handle is not None:
            self._handle.remove()
            self._handle = None
        self._feature = None


def fold_branch_aligned_adfcnn(model, head, alpha=.5):
    if (not isinstance(head, BranchAlignedADFReceiver) or head._model_id != id(model) or
            any(m.training for m in model.modules()) or any(m.training for m in head.modules()) or
            not math.isfinite(alpha) or not 0 <= alpha <= 1):
        raise ValueError('Matching eval model/head and finite alpha in [0,1] required')
    native = classifier(model, 'adfcnn')
    geometry = adfcnn_branch_alignment(model, head.input_samples, head.target_steps)
    if (head.readout.in_channels != native.in_channels or head.readout.out_channels != native.out_channels or
            any(not torch.equal(getattr(head, k).cpu(), geometry[k]) for k in ('A1', 'A2', 'c'))):
        raise ValueError('Head architecture/alignment differs')
    merged = copy.deepcopy(model, {id(head): head})
    for module in merged.modules():
        module._forward_hooks.clear()
        module._forward_pre_hooks.clear()
        module._backward_hooks.clear()
    target = classifier(merged, 'adfcnn')
    with torch.no_grad():
        extra = head.readout.weight[:, :, 0, None, None] * head.c[None, None, None, :]
        target.weight.copy_((1 - alpha) * native.weight + alpha * extra)
        target.bias.copy_((1 - alpha) * native.bias + alpha * head.readout.bias)
    return merged.eval()
